// fvmcfd --?aggregation-based algebraic multigrid on HIP, single precision, default stream.
// language: HIP/C++17, target: AMD Radeon RX 9060 XT (gfx1200), ROCm 7.2
//
// See include/fvmcfd/agmg.hpp for the matrix layout, the aggregation/Galerkin formulas and
// the stopping/residual conventions. All temporary workspace (level vectors, coarse
// operators, reduction slots, Cholesky buffer) is allocated once and reused per solve.
// Coarse coefficients are re-assembled on the device from diag/aface at the start of every
// solve; the aggregation hierarchy itself is fixed after the first solve.

#include "fvmcfd/agmg.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fvmcfd {
namespace agmg_detail {

constexpr int kBlock = 256;
constexpr int kMaxReduceBlocks = 128;
constexpr int kMaxGridBlocks = 4096;
constexpr int kDenseMax = 128;          // dense coarse Cholesky/inverse limit
constexpr float kTinyDiag = 1e-30f;    // |diag| floor inside the smoother
constexpr float kTinyPivot = 1e-30f;   // floor for a non-positive Cholesky pivot

inline void check_hip(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("fvmcfd::AgmgSolver: ") + what + ": " +
                                 hipGetErrorString(err));
    }
}

inline void launch_check(const char* what) {
    check_hip(hipGetLastError(), what);
}

inline int grid_for(int n, int max_blocks) {
    if (n <= 0) return 1;
    long long blocks = (static_cast<long long>(n) + kBlock - 1) / kBlock;
    if (blocks < 1) blocks = 1;
    if (blocks > max_blocks) blocks = max_blocks;
    return static_cast<int>(blocks);
}

// ---------------------------------------------------------------- views & kernels

// Gather-only view of one level's operator:
//   (A x)[i] = diag[i]*x[i] - sum_{k in cfStart[i]..cfStart[i+1]} aface[cfFace[k]] * x[cfOther[k]]
struct LevelView {
    int n = 0;
    const int* cfStart = nullptr;
    const int* cfFace = nullptr;   // face index within the level's aface array
    const int* cfOther = nullptr;  // neighbour cell of the CSR entry
    const float* diag = nullptr;
    const float* aface = nullptr;
};

// Fused gather SpMV + damped Jacobi update. xin and xout must not alias.
__global__ void k_smooth(LevelView A, const float* __restrict__ xin, const float* __restrict__ b,
                         float* __restrict__ xout, float omega) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < A.n; i += stride) {
        const float di = A.diag[i];
        float row = di * xin[i];
        const int start = A.cfStart[i];
        const int end = A.cfStart[i + 1];
        for (int k = start; k < end; ++k) {
            row -= A.aface[A.cfFace[k]] * xin[A.cfOther[k]];
        }
        float d = di;
        if (!(fabsf(d) > kTinyDiag)) d = (d < 0.0f) ? -kTinyDiag : kTinyDiag;
        xout[i] = xin[i] + omega * (b[i] - row) / d;
    }
}

// First pre-smoothing sweep from a zero initial guess: xout = omega*b/diag.
// Folds the zero-initialisation fill into the smoother (saves one kernel per level).
__global__ void k_smooth_first(LevelView A, const float* __restrict__ b, float* __restrict__ xout,
                               float omega) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < A.n; i += stride) {
        float d = A.diag[i];
        if (!(fabsf(d) > kTinyDiag)) d = (d < 0.0f) ? -kTinyDiag : kTinyDiag;
        xout[i] = omega * b[i] / d;
    }
}

// Colored Gauss-Seidel sweep: one kernel per color; cells of a color are non-adjacent,
// so in-place updates are race-free and see the newest values from earlier colors.
__global__ void k_gs_sweep(const int* __restrict__ cells, int count, LevelView A,
                           float* __restrict__ x, const float* __restrict__ b, float omega) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); k < count; k += stride) {
        const int i = cells[k];
        const float di = A.diag[i];
        float row = di * x[i];
        const int start = A.cfStart[i];
        const int end = A.cfStart[i + 1];
        for (int q = start; q < end; ++q) {
            row -= A.aface[A.cfFace[q]] * x[A.cfOther[q]];
        }
        float d = di;
        if (!(fabsf(d) > kTinyDiag)) d = (d < 0.0f) ? -kTinyDiag : kTinyDiag;
        x[i] += omega * (b[i] - row) / d;
    }
}

// y = A x (gather SpMV).
__global__ void k_spmv(LevelView A, const float* __restrict__ x, float* __restrict__ y) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < A.n; i += stride) {
        float row = A.diag[i] * x[i];
        const int start = A.cfStart[i];
        const int end = A.cfStart[i + 1];
        for (int k = start; k < end; ++k) {
            row -= A.aface[A.cfFace[k]] * x[A.cfOther[k]];
        }
        y[i] = row;
    }
}

// r = b - A x.
__global__ void k_residual(LevelView A, const float* __restrict__ x, const float* __restrict__ b,
                           float* __restrict__ r) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < A.n; i += stride) {
        float row = A.diag[i] * x[i];
        const int start = A.cfStart[i];
        const int end = A.cfStart[i + 1];
        for (int k = start; k < end; ++k) {
            row -= A.aface[A.cfFace[k]] * x[A.cfOther[k]];
        }
        r[i] = b[i] - row;
    }
}

// bCoarse[I] = sum_{i in aggregate I} rFine[i]   (R = P^T).
__global__ void k_restrict(const int* __restrict__ cellStart, const int* __restrict__ cells,
                           const float* __restrict__ rFine, float* __restrict__ bCoarse,
                           int nCoarse) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int I = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); I < nCoarse; I += stride) {
        float sum = 0.0f;
        const int start = cellStart[I];
        const int end = cellStart[I + 1];
        for (int k = start; k < end; ++k) sum += rFine[cells[k]];
        bCoarse[I] = sum;
    }
}

// xFine[i] += xCoarse[agg[i]]   (prolongation P).
__global__ void k_prolong_add(const int* __restrict__ aggMap, const float* __restrict__ xCoarse,
                              float* __restrict__ xFine, int nFine) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < nFine; i += stride) {
        xFine[i] += xCoarse[aggMap[i]];
    }
}

// aCoarse[g] = sum_{f in group g} aFine[f].
__global__ void k_agg_face_sum(const int* __restrict__ groupStart, const int* __restrict__ groupFaces,
                               const float* __restrict__ aFine, float* __restrict__ aCoarse,
                               int nGroups) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); g < nGroups; g += stride) {
        float sum = 0.0f;
        const int start = groupStart[g];
        const int end = groupStart[g + 1];
        for (int k = start; k < end; ++k) sum += aFine[groupFaces[k]];
        aCoarse[g] = sum;
    }
}

// diagCoarse[I] = sum_{i in I} diagFine[i] - 2 * sum_{f internal to I} aFine[f].
__global__ void k_agg_diag(const int* __restrict__ cellStart, const int* __restrict__ cells,
                           const int* __restrict__ intStart, const int* __restrict__ intFaces,
                           const float* __restrict__ diagFine, const float* __restrict__ aFine,
                           float* __restrict__ diagCoarse, int nCoarse) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int I = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); I < nCoarse; I += stride) {
        float sum = 0.0f;
        for (int k = cellStart[I]; k < cellStart[I + 1]; ++k) sum += diagFine[cells[k]];
        float inner = 0.0f;
        for (int k = intStart[I]; k < intStart[I + 1]; ++k) inner += aFine[intFaces[k]];
        diagCoarse[I] = sum - 2.0f * inner;
    }
}

// One-thread dense Cholesky of the coarsest operator. chol receives the lower factor L
// (row-major n*n). info = 0 if a non-positive pivot was hit (L then holds a floored pivot).
__global__ void k_coarse_cholesky(int n, int nFaces, const int* __restrict__ owner,
                                  const int* __restrict__ neighbour, const float* __restrict__ diag,
                                  const float* __restrict__ aface, float* __restrict__ chol,
                                  int* __restrict__ info) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float* D = chol;
    for (int i = 0; i < n * n; ++i) D[i] = 0.0f;
    for (int i = 0; i < n; ++i) D[i * n + i] = diag[i];
    for (int f = 0; f < nFaces; ++f) {
        const int o = owner[f];
        const int nb = neighbour[f];
        const float v = aface[f];
        D[o * n + nb] -= v;
        D[nb * n + o] -= v;
    }
    int ok = 1;
    for (int j = 0; j < n; ++j) {
        for (int i = j; i < n; ++i) {
            float s = D[i * n + j];
            for (int k = 0; k < j; ++k) s -= D[i * n + k] * D[j * n + k];
            if (i == j) {
                if (!(s > kTinyPivot)) {
                    ok = 0;
                    s = kTinyPivot;
                }
                D[i * n + i] = sqrtf(s);
            } else {
                D[i * n + j] = s / D[j * n + j];
            }
        }
    }
    *info = ok;
}

// One-thread forward/backward substitution for L L^T x = b. b and x are distinct buffers.
__global__ void k_coarse_chol_solve(int n, const float* __restrict__ L,
                                    const float* __restrict__ b, float* __restrict__ x,
                                    const int* __restrict__ info) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (*info == 0) {
        for (int i = 0; i < n; ++i) x[i] = 0.0f;
        return;
    }
    for (int i = 0; i < n; ++i) {
        float s = b[i];
        for (int j = 0; j < i; ++j) s -= L[i * n + j] * x[j];
        x[i] = s / L[i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        float s = x[i];
        for (int j = i + 1; j < n; ++j) s -= L[j * n + i] * x[j];
        x[i] = s / L[i * n + i];
    }
}

// Shared-memory parallel Cholesky (one block, up to 128 threads). Replaces the
// single-thread O(n^3/6) factorization that dominated per-solve assembly for n ~ 100.
__global__ void k_coarse_cholesky_block(int n, int nFaces, const int* __restrict__ owner,
                                        const int* __restrict__ neighbour,
                                        const float* __restrict__ diag,
                                        const float* __restrict__ aface,
                                        float* __restrict__ chol, int* __restrict__ info) {
    extern __shared__ float S[];
    const int tid = threadIdx.x;
    const int nn = n * n;
    for (int i = tid; i < nn; i += blockDim.x) S[i] = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) S[i * n + i] = diag[i];
    for (int f = tid; f < nFaces; f += blockDim.x) {
        const int o = owner[f];
        const int nb = neighbour[f];
        const float v = aface[f];
        S[o * n + nb] -= v;
        S[nb * n + o] -= v;
    }
    __syncthreads();
    int ok = 1;
    for (int j = 0; j < n; ++j) {
        if (tid == 0) {
            float d = S[j * n + j];
            if (!(d > kTinyPivot)) {
                ok = 0;
                d = kTinyPivot;
            }
            S[j * n + j] = sqrtf(d);
        }
        __syncthreads();
        const float djj = S[j * n + j];
        for (int i = j + 1 + tid; i < n; i += blockDim.x) S[i * n + j] /= djj;
        __syncthreads();
        for (int i = j + 1 + tid; i < n; i += blockDim.x) {
            const float lij = S[i * n + j];
            if (lij == 0.0f) continue;
            for (int k = j + 1; k <= i; ++k) S[i * n + k] -= lij * S[k * n + j];
        }
        __syncthreads();
    }
    for (int i = tid; i < nn; i += blockDim.x) chol[i] = S[i];
    if (tid == 0) *info = ok;
}

// Explicit inverse of the coarsest matrix from its Cholesky factor: one thread per column.
// Runs once per solve; V-cycles then use the parallel dense matvec below instead of the
// one-thread triangular substitution (which dominated V-cycle latency for n ~ 30..64).
__global__ void k_coarse_invert(int n, const float* __restrict__ L, float* __restrict__ inv,
                                const int* __restrict__ info) {
    const int colStride = blockDim.x;
    for (int col = threadIdx.x; col < n; col += colStride) {
        if (*info == 0) {
            for (int i = 0; i < n; ++i) inv[i * n + col] = 0.0f;
            continue;
        }
        float y[kDenseMax];
        for (int i = 0; i < n; ++i) {
            float s = (i == col) ? 1.0f : 0.0f;
            for (int j = 0; j < i; ++j) s -= L[i * n + j] * y[j];
            y[i] = s / L[i * n + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            float s = y[i];
            for (int j = i + 1; j < n; ++j) s -= L[j * n + i] * y[j];
            y[i] = s / L[i * n + i];
        }
        for (int i = 0; i < n; ++i) inv[i * n + col] = y[i];
    }
}

// y = Inv * rhs, one thread per row.
__global__ void k_coarse_apply_inv(int n, const float* __restrict__ inv,
                                   const float* __restrict__ rhs, float* __restrict__ x,
                                   const int* __restrict__ info) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (*info == 0) { x[i] = 0.0f; continue; }
        const float* row = inv + static_cast<size_t>(i) * n;
        float s = 0.0f;
        for (int j = 0; j < n; ++j) s += row[j] * rhs[j];
        x[i] = s;
    }
}

// ---------------------------------------------------------------- reduction / vector kernels

__global__ void k_dot_partial(const float* __restrict__ a, const float* __restrict__ b, int n,
                              float* __restrict__ partial) {
    __shared__ float smem[kBlock];
    const int tid = threadIdx.x;
    float sum = 0.0f;
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + tid); i < n; i += stride) {
        sum += a[i] * b[i];
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = kBlock / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = smem[0];
}

__global__ void k_reduce_final(const float* __restrict__ partial, int nBlocks,
                               float* __restrict__ out) {
    __shared__ float smem[kBlock];
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < nBlocks; i += kBlock) sum += partial[i];
    smem[tid] = sum;
    __syncthreads();
    for (int s = kBlock / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (tid == 0) *out = smem[0];
}

__global__ void k_copy(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void k_fill(float* __restrict__ dst, float value, int n) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        dst[i] = value;
    }
}

// dst = a*x + b*y (safe when dst aliases x or y per element).
__global__ void k_axpby(float* __restrict__ dst, float a, const float* __restrict__ x, float b,
                        const float* __restrict__ y, int n) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        dst[i] = a * x[i] + b * y[i];
    }
}

// y += a*x (safe when y aliases x).
__global__ void k_axpy(float* __restrict__ y, float a, const float* __restrict__ x, int n) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        y[i] += a * x[i];
    }
}

// Device-scalar variants for the sync-free PCG loop (lane = one thread, state in slots).
__global__ void k_axpy_dev(float* __restrict__ y, const float* __restrict__ a_dev,
                           const float* __restrict__ x, int n) {
    const float a = *a_dev;
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        y[i] += a * x[i];
    }
}
__global__ void k_axpby_dev(float* __restrict__ dst, float a, const float* __restrict__ x,
                            const float* __restrict__ b_dev, const float* __restrict__ y, int n) {
    const float b = *b_dev;
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        dst[i] = a * x[i] + b * y[i];
    }
}
// slots: [2] rz, [0] pAp -> [3] alpha, [4] -alpha, [7] bad-pAp flag
__global__ void k_pcg_alpha(float* st) {
    if (blockIdx.x || threadIdx.x) return;
    const float rz = st[2], pAp = st[0];
    float a = 0.0f;
    if (pAp > 0.0f && isfinite(pAp) && isfinite(rz)) a = rz / pAp;
    if (!isfinite(a)) a = 0.0f;
    st[3] = a; st[4] = -a;
    st[7] = (pAp > 0.0f) ? 0.0f : 1.0f;
}
// slots: [1] rz_new, [2] rz -> [5] beta, [2] <- rz_new
__global__ void k_pcg_beta(float* st) {
    if (blockIdx.x || threadIdx.x) return;
    const float rn = st[1], ro = st[2];
    float bta = (ro != 0.0f) ? rn / ro : 0.0f;
    if (!isfinite(bta)) bta = 0.0f;
    st[5] = bta; st[2] = rn;
}

}  // namespace agmg_detail

// ---------------------------------------------------------------- Impl

struct AgmgSolver::Impl {
    
    using LevelView = agmg_detail::LevelView;

    struct Level {
        int n = 0;
        int nFaces = 0;
        std::vector<int> hOwner;       // host topology (owner[f] < neighbour[f] on coarse levels)
        std::vector<int> hNeighbour;
        // device topology
        int* dOwner = nullptr;
        int* dNeighbour = nullptr;
        int* dCfStart = nullptr;       // n + 1
        int* dCfFace = nullptr;        // nnz
        int* dCfOther = nullptr;       // nnz
        // device coefficient buffers (owned for level >= 1; level 0 uses the caller's arrays)
        float* dDiag = nullptr;
        float* dA = nullptr;
        const float* diagCur = nullptr;  // operator seen by the kernels (set each solve)
        const float* aCur = nullptr;
        // vectors
        float* vx[2] = {nullptr, nullptr};
        float* vb = nullptr;             // owned for level >= 1
        float* vr = nullptr;
        const float* bCur = nullptr;     // b of the current solve / restricted rhs
        int cur = 0;                     // which vx buffer holds x
        // graph coloring for the Gauss-Seidel smoother (built once)
        int nColors = 0;
        int* dColorStart = nullptr;      // nColors + 1
        int* dColorCells = nullptr;      // n
        std::vector<int> hColorStart;
    };

    struct Transfer {
        int nFine = 0;
        int nCoarse = 0;
        int* dAggMap = nullptr;    // nFine
        int* dCellStart = nullptr; // nCoarse + 1
        int* dCells = nullptr;     // nFine
        int* dIntStart = nullptr;  // nCoarse + 1
        int* dIntFaces = nullptr;  // fine faces internal to an aggregate
        int* dGroupStart = nullptr;// nCoarseFaces + 1
        int* dGroupFaces = nullptr;// fine faces between two different aggregates
        int nCoarseFaces = 0;
        int nInternalFaces = 0;
        std::vector<int> hAgg;     // host copy for diagnostics
    };

    int n = 0;
    int nFaces0 = 0;
    bool useGs_ = false;   // FVMCFD_AGMG_GS=1 selects the colored Gauss-Seidel smoother
    float tailRatio_ = 0.65f; // FVMCFD_AGMG_TAIL: compress coarsening when ratio > this
    std::vector<Level> levels;
    std::vector<Transfer> transfers;
    bool hierarchy_built = false;

    // fine-level CG workspace
    float* p = nullptr;
    float* v = nullptr;
    float* tmp = nullptr;
    float* rwork = nullptr;  // level-0 residual scratch inside vcycle (keeps the PCG residual intact)
    // reduction slots
    float* partial = nullptr;
    float* slots = nullptr;
    // coarsest dense factor and its explicit inverse (inverse: parallel dense matvec per V-cycle)
    float* chol = nullptr;
    float* cholInv = nullptr;
    int* cholInfo = nullptr;

    Impl(int n_, int nf_, const int* owner, const int* neighbour) : n(n_), nFaces0(nf_) {
        if (const char* e = std::getenv("FVMCFD_AGMG_GS")) useGs_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("FVMCFD_AGMG_TAIL")) tailRatio_ = static_cast<float>(std::atof(e));
        try {
            if (n < 0 || nf_ < 0) {
                throw std::runtime_error("fvmcfd::AgmgSolver: negative nCells/nIntFaces");
            }
            if (nf_ > 0 && (!owner || !neighbour)) {
                throw std::runtime_error("fvmcfd::AgmgSolver: null owner/neighbour");
            }
            agmg_detail::check_hip(hipMalloc(reinterpret_cast<void**>(&partial),
                                sizeof(float) * 2u * agmg_detail::kMaxReduceBlocks),
                      "hipMalloc partial reduction buffer");
            agmg_detail::check_hip(hipMalloc(reinterpret_cast<void**>(&slots), sizeof(float) * 8u),
                      "hipMalloc scalar slots");
            if (n == 0) return;

            Level L0;
            L0.n = n;
            L0.nFaces = nf_;
            L0.hOwner.assign(owner, owner + nf_);
            L0.hNeighbour.assign(neighbour, neighbour + nf_);
            for (int f = 0; f < nf_; ++f) {
                const int o = L0.hOwner[static_cast<size_t>(f)];
                const int nb = L0.hNeighbour[static_cast<size_t>(f)];
                if (o < 0 || o >= n || nb < 0 || nb >= n || o == nb) {
                    throw std::runtime_error("fvmcfd::AgmgSolver: invalid internal face (owner/neighbour) at f=" +
                                             std::to_string(f));
                }
            }
            levels.push_back(std::move(L0));
            Level& L = levels[0];
            std::vector<int> cfStart, cfFace, cfOther;
            build_cell_faces(n, L.hOwner, L.hNeighbour, cfStart, cfFace, cfOther);
            L.dCfStart = upload_ints(cfStart);
            L.dCfFace = upload_ints(cfFace);
            L.dCfOther = upload_ints(cfOther);
            L.dOwner = upload_ints(L.hOwner);
            L.dNeighbour = upload_ints(L.hNeighbour);
            L.vx[0] = alloc_floats(n);
            L.vx[1] = alloc_floats(n);
            L.vr = alloc_floats(n);
            p = alloc_floats(n);
            v = alloc_floats(n);
            tmp = alloc_floats(n);
            rwork = alloc_floats(n);
        } catch (...) {
            release();
            throw;
        }
    }

    ~Impl() { release(); }

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    static float* alloc_floats(size_t count) {
        if (count == 0) return nullptr;
        float* q = nullptr;
        agmg_detail::check_hip(hipMalloc(reinterpret_cast<void**>(&q), count * sizeof(float)), "hipMalloc float buffer");
        return q;
    }

    static int* alloc_ints(size_t count) {
        if (count == 0) return nullptr;
        int* q = nullptr;
        agmg_detail::check_hip(hipMalloc(reinterpret_cast<void**>(&q), count * sizeof(int)), "hipMalloc int buffer");
        return q;
    }

    static int* upload_ints(const std::vector<int>& src) {
        int* q = alloc_ints(src.size());
        if (!src.empty()) {
            agmg_detail::check_hip(hipMemcpy(q, src.data(), src.size() * sizeof(int), hipMemcpyHostToDevice),
                      "hipMemcpy int H2D");
        }
        return q;
    }

    void release() noexcept {
        for (auto& L : levels) {
            (void)hipFree(L.dOwner);
            (void)hipFree(L.dNeighbour);
            (void)hipFree(L.dCfStart);
            (void)hipFree(L.dCfFace);
            (void)hipFree(L.dCfOther);
            (void)hipFree(L.dDiag);
            (void)hipFree(L.dA);
            (void)hipFree(L.vx[0]);
            (void)hipFree(L.vx[1]);
            (void)hipFree(L.vb);
            (void)hipFree(L.vr);
            (void)hipFree(L.dColorStart);
            (void)hipFree(L.dColorCells);
        }
        for (auto& T : transfers) {
            (void)hipFree(T.dAggMap);
            (void)hipFree(T.dCellStart);
            (void)hipFree(T.dCells);
            (void)hipFree(T.dIntStart);
            (void)hipFree(T.dIntFaces);
            (void)hipFree(T.dGroupStart);
            (void)hipFree(T.dGroupFaces);
        }
        (void)hipFree(p);
        (void)hipFree(v);
        (void)hipFree(tmp);
        (void)hipFree(rwork);
        (void)hipFree(partial);
        (void)hipFree(slots);
        (void)hipFree(chol);
        (void)hipFree(cholInv);
        (void)hipFree(cholInfo);
        levels.clear();
        transfers.clear();
        p = v = tmp = nullptr;
        rwork = nullptr;
        partial = slots = nullptr;
        chol = nullptr;
        cholInv = nullptr;
        cholInfo = nullptr;
    }

    // ---- host topology helpers ----

    // Cell -> incident internal faces CSR; cfOther[k] is the other cell of entry k.
    static void build_cell_faces(int nc, const std::vector<int>& owner,
                                 const std::vector<int>& neighbour, std::vector<int>& cfStart,
                                 std::vector<int>& cfFace, std::vector<int>& cfOther) {
        const int nf = static_cast<int>(owner.size());
        cfStart.assign(static_cast<size_t>(nc) + 1, 0);
        for (int f = 0; f < nf; ++f) {
            ++cfStart[static_cast<size_t>(owner[static_cast<size_t>(f)]) + 1];
            ++cfStart[static_cast<size_t>(neighbour[static_cast<size_t>(f)]) + 1];
        }
        for (int i = 0; i < nc; ++i) cfStart[static_cast<size_t>(i) + 1] += cfStart[static_cast<size_t>(i)];
        const size_t nnz = static_cast<size_t>(cfStart[static_cast<size_t>(nc)]);
        cfFace.assign(nnz, 0);
        cfOther.assign(nnz, 0);
        std::vector<int> cursor(cfStart.begin(), cfStart.begin() + nc);
        for (int f = 0; f < nf; ++f) {
            const int o = owner[static_cast<size_t>(f)];
            const int nb = neighbour[static_cast<size_t>(f)];
            int k = cursor[static_cast<size_t>(o)]++;
            cfFace[static_cast<size_t>(k)] = f;
            cfOther[static_cast<size_t>(k)] = nb;
            k = cursor[static_cast<size_t>(nb)]++;
            cfFace[static_cast<size_t>(k)] = f;
            cfOther[static_cast<size_t>(k)] = o;
        }
    }

    static unsigned hash32(unsigned x) {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return x;
    }

    // Greedy aggregation (seed + star + absorption), driven by edge strength = |aface| at the
    // current level (sanitised: non-finite / non-positive -> weakest; ties broken by a
    // deterministic hash of the edge index, never by face order, to avoid directional bias).
    //   1. Cells are visited as seeds in a deterministic pseudo-random order. A seed absorbs up
    //      to kSeedExtra unmatched neighbours through its strongest incident faces (size <= 4).
    //   2. Cells left unmatched (every neighbour already aggregated) are absorbed into the
    //      adjacent aggregate offering the strongest connecting face, as long as that aggregate
    //      holds fewer than kAggMax cells. This prevents singleton accumulation across levels.
    //   3. Only cells with no neighbour aggregate below kAggMax stay singletons.
    // Result: aggregates of 1..kAggMax cells of the level (typically 2-5), coarsening ~3-6x per
    // level until coarseMaxCells is reached.
    static void aggregate_cells(int nc, const std::vector<int>& owner,
                                const std::vector<int>& neighbour, const std::vector<float>& strength,
                                std::vector<int>& agg, int& nAgg) {
        constexpr int kSeedExtra = 3;  // seed aggregate: 1 + 3 cells
        constexpr int kAggMax = 6;     // absorption cap per aggregate (cells of this level)
        const int nf = static_cast<int>(owner.size());
        std::vector<float> es(static_cast<size_t>(nf), 0.0f);
        for (int f = 0; f < nf; ++f) {
            const float val = f < static_cast<int>(strength.size()) ? strength[static_cast<size_t>(f)] : 0.0f;
            es[static_cast<size_t>(f)] = (std::isfinite(val) && val > 0.0f) ? val : 0.0f;
        }
        // cell -> incident edges CSR (edge e is face e)
        std::vector<int> cStart(static_cast<size_t>(nc) + 1, 0);
        for (int f = 0; f < nf; ++f) {
            ++cStart[static_cast<size_t>(owner[static_cast<size_t>(f)]) + 1];
            ++cStart[static_cast<size_t>(neighbour[static_cast<size_t>(f)]) + 1];
        }
        for (int i = 0; i < nc; ++i) cStart[static_cast<size_t>(i) + 1] += cStart[static_cast<size_t>(i)];
        std::vector<int> cEdge(static_cast<size_t>(cStart[static_cast<size_t>(nc)]), 0);
        std::vector<int> cursor(cStart.begin(), cStart.begin() + nc);
        for (int f = 0; f < nf; ++f) {
            cEdge[static_cast<size_t>(cursor[static_cast<size_t>(owner[static_cast<size_t>(f)])]++)] = f;
            cEdge[static_cast<size_t>(cursor[static_cast<size_t>(neighbour[static_cast<size_t>(f)])]++)] = f;
        }
        auto other_of = [&](int f, int c) {
            return owner[static_cast<size_t>(f)] == c ? neighbour[static_cast<size_t>(f)]
                                                      : owner[static_cast<size_t>(f)];
        };
        // seed order: sort cells by hash32(cell)
        std::vector<int> seedOrder(static_cast<size_t>(nc));
        std::iota(seedOrder.begin(), seedOrder.end(), 0);
        std::sort(seedOrder.begin(), seedOrder.end(), [](int a, int b) {
            const unsigned ha = hash32(static_cast<unsigned>(a));
            const unsigned hb = hash32(static_cast<unsigned>(b));
            if (ha != hb) return ha < hb;
            return a < b;
        });
        agg.assign(static_cast<size_t>(nc), -1);
        std::vector<int> aggSize;
        aggSize.reserve(static_cast<size_t>(nc));
        nAgg = 0;
        struct Cand {
            float s;
            unsigned h;
            int other;
        };
        std::vector<Cand> cand;
        for (int seed : seedOrder) {
            if (agg[static_cast<size_t>(seed)] >= 0) continue;
            const int k = nAgg++;
            agg[static_cast<size_t>(seed)] = k;
            int cnt = 1;
            cand.clear();
            for (int p = cStart[static_cast<size_t>(seed)]; p < cStart[static_cast<size_t>(seed) + 1]; ++p) {
                const int e = cEdge[static_cast<size_t>(p)];
                const int o = other_of(e, seed);
                if (agg[static_cast<size_t>(o)] < 0) {
                    cand.push_back({es[static_cast<size_t>(e)], hash32(static_cast<unsigned>(e)), o});
                }
            }
            std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) {
                if (a.s != b.s) return a.s > b.s;
                return a.h < b.h;
            });
            for (const Cand& c : cand) {
                if (cnt >= 1 + kSeedExtra) break;
                if (agg[static_cast<size_t>(c.other)] < 0) {
                    agg[static_cast<size_t>(c.other)] = k;
                    ++cnt;
                }
            }
            aggSize.push_back(cnt);
        }
        // absorb remaining singletons into an adjacent aggregate with room
        for (int i = 0; i < nc; ++i) {
            if (agg[static_cast<size_t>(i)] >= 0) continue;
            int bestAgg = -1;
            float bestS = -1.0f;
            unsigned bestH = 0xffffffffu;
            for (int p = cStart[static_cast<size_t>(i)]; p < cStart[static_cast<size_t>(i) + 1]; ++p) {
                const int e = cEdge[static_cast<size_t>(p)];
                const int o = other_of(e, i);
                const int ao = agg[static_cast<size_t>(o)];
                if (ao < 0 || aggSize[static_cast<size_t>(ao)] >= kAggMax) continue;
                const float s = es[static_cast<size_t>(e)];
                const unsigned h = hash32(static_cast<unsigned>(e));
                if (s > bestS || (s == bestS && h < bestH)) {
                    bestS = s;
                    bestH = h;
                    bestAgg = ao;
                }
            }
            if (bestAgg >= 0) {
                agg[static_cast<size_t>(i)] = bestAgg;
                ++aggSize[static_cast<size_t>(bestAgg)];
            } else {
                const int k = nAgg++;
                agg[static_cast<size_t>(i)] = k;
                aggSize.push_back(1);
            }
        }
    }

    // Host-side construction data for one transfer.
    struct TransferHost {
        int nCoarse = 0;
        std::vector<int> agg;
        std::vector<int> cellStart, cells;
        std::vector<int> intStart, intFaces;
        std::vector<int> groupStart, groupFaces;
        std::vector<int> cOwner, cNeighbour;
    };

    static void build_transfer_host(int nFine, const std::vector<int>& agg, int nCoarse,
                                    const std::vector<int>& owner, const std::vector<int>& neighbour,
                                    TransferHost& H) {
        H.nCoarse = nCoarse;
        H.agg = agg;
        // coarse cell -> fine cells CSR
        H.cellStart.assign(static_cast<size_t>(nCoarse) + 1, 0);
        for (int i = 0; i < nFine; ++i) ++H.cellStart[static_cast<size_t>(agg[static_cast<size_t>(i)]) + 1];
        for (int I = 0; I < nCoarse; ++I) H.cellStart[static_cast<size_t>(I) + 1] += H.cellStart[static_cast<size_t>(I)];
        H.cells.assign(static_cast<size_t>(nFine), 0);
        std::vector<int> cursor(H.cellStart.begin(), H.cellStart.begin() + nCoarse);
        for (int i = 0; i < nFine; ++i) {
            const int I = agg[static_cast<size_t>(i)];
            H.cells[static_cast<size_t>(cursor[static_cast<size_t>(I)]++)] = i;
        }
        // fine faces internal to an aggregate
        const int nf = static_cast<int>(owner.size());
        H.intStart.assign(static_cast<size_t>(nCoarse) + 1, 0);
        for (int f = 0; f < nf; ++f) {
            const int g0 = agg[static_cast<size_t>(owner[static_cast<size_t>(f)])];
            const int g1 = agg[static_cast<size_t>(neighbour[static_cast<size_t>(f)])];
            if (g0 == g1) ++H.intStart[static_cast<size_t>(g0) + 1];
        }
        for (int I = 0; I < nCoarse; ++I) H.intStart[static_cast<size_t>(I) + 1] += H.intStart[static_cast<size_t>(I)];
        const int nInt = H.intStart[static_cast<size_t>(nCoarse)];
        H.intFaces.assign(static_cast<size_t>(nInt), 0);
        std::vector<int> icursor(H.intStart.begin(), H.intStart.begin() + nCoarse);
        // coarse face groups: unique aggregate pairs, sorted by (min,max) then fine face id
        struct GroupFace {
            int a, b, f;
        };
        std::vector<GroupFace> gf;
        gf.reserve(static_cast<size_t>(nf));
        for (int f = 0; f < nf; ++f) {
            const int g0 = agg[static_cast<size_t>(owner[static_cast<size_t>(f)])];
            const int g1 = agg[static_cast<size_t>(neighbour[static_cast<size_t>(f)])];
            if (g0 == g1) {
                H.intFaces[static_cast<size_t>(icursor[static_cast<size_t>(g0)]++)] = f;
            } else {
                gf.push_back({std::min(g0, g1), std::max(g0, g1), f});
            }
        }
        std::sort(gf.begin(), gf.end(), [](const GroupFace& x, const GroupFace& y) {
            if (x.a != y.a) return x.a < y.a;
            if (x.b != y.b) return x.b < y.b;
            return x.f < y.f;
        });
        H.groupStart.clear();
        H.groupFaces.clear();
        H.cOwner.clear();
        H.cNeighbour.clear();
        H.groupStart.push_back(0);
        for (size_t k = 0; k < gf.size(); ++k) {
            if (k == 0 || gf[k].a != gf[k - 1].a || gf[k].b != gf[k - 1].b) {
                H.cOwner.push_back(gf[k].a);
                H.cNeighbour.push_back(gf[k].b);
            }
            H.groupFaces.push_back(gf[k].f);
            const bool last = (k + 1 == gf.size());
            if (last || gf[k + 1].a != gf[k].a || gf[k + 1].b != gf[k].b) {
                H.groupStart.push_back(static_cast<int>(H.groupFaces.size()));
            }
        }
    }

    static LevelView make_view(const Level& L) {
        LevelView v;
        v.n = L.n;
        v.cfStart = L.dCfStart;
        v.cfFace = L.dCfFace;
        v.cfOther = L.dCfOther;
        v.diag = L.diagCur;
        v.aface = L.aCur;
        return v;
    }

    // Greedy graph coloring (degree-descending order) + device color lists.
    static void build_coloring(Level& L) {
        const int n = L.n;
        if (n <= 0) return;
        const int nf = static_cast<int>(L.hOwner.size());
        std::vector<int> nbStart(static_cast<size_t>(n) + 1, 0);
        for (int f = 0; f < nf; ++f) {
            ++nbStart[static_cast<size_t>(L.hOwner[f]) + 1];
            ++nbStart[static_cast<size_t>(L.hNeighbour[f]) + 1];
        }
        for (int i = 0; i < n; ++i) nbStart[static_cast<size_t>(i) + 1] += nbStart[static_cast<size_t>(i)];
        std::vector<int> nbList(static_cast<size_t>(nbStart[n]), 0);
        std::vector<int> cur(nbStart.begin(), nbStart.end() - 1);
        for (int f = 0; f < nf; ++f) {
            const int o = L.hOwner[f], q = L.hNeighbour[f];
            nbList[static_cast<size_t>(cur[o]++)] = q;
            nbList[static_cast<size_t>(cur[q]++)] = o;
        }
        std::vector<int> order(static_cast<size_t>(n));
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            const int da = nbStart[static_cast<size_t>(a) + 1] - nbStart[a];
            const int db = nbStart[static_cast<size_t>(b) + 1] - nbStart[b];
            if (da != db) return da > db;
            return a < b;
        });
        std::vector<int> color(static_cast<size_t>(n), -1);
        std::vector<int> mark(static_cast<size_t>(n) + 2, -1);
        int nColors = 0;
        for (const int i : order) {
            for (int p = nbStart[static_cast<size_t>(i)]; p < nbStart[static_cast<size_t>(i) + 1]; ++p) {
                const int c = color[static_cast<size_t>(nbList[static_cast<size_t>(p)])];
                if (c >= 0) mark[static_cast<size_t>(c)] = i;
            }
            int c = 0;
            while (mark[static_cast<size_t>(c)] == i) ++c;
            color[static_cast<size_t>(i)] = c;
            if (c + 1 > nColors) nColors = c + 1;
        }
        L.hColorStart.assign(static_cast<size_t>(nColors) + 1, 0);
        for (int i = 0; i < n; ++i) ++L.hColorStart[static_cast<size_t>(color[i]) + 1];
        for (int c = 0; c < nColors; ++c) L.hColorStart[static_cast<size_t>(c) + 1] += L.hColorStart[static_cast<size_t>(c)];
        std::vector<int> cells(static_cast<size_t>(n), 0);
        std::vector<int> c2(L.hColorStart.begin(), L.hColorStart.end() - 1);
        for (int i = 0; i < n; ++i) cells[static_cast<size_t>(c2[color[i]]++)] = i;
        L.nColors = nColors;
        L.dColorStart = upload_ints(L.hColorStart);
        L.dColorCells = upload_ints(cells);
    }

    // ---- build the fixed hierarchy (first solve) ----

    void build_hierarchy(const float* aface0, int coarseMaxCells) {
        std::vector<float> strength(static_cast<size_t>(levels[0].nFaces), 0.0f);
        if (levels[0].nFaces > 0 && aface0) {
            agmg_detail::check_hip(hipMemcpy(strength.data(), aface0, strength.size() * sizeof(float),
                                hipMemcpyDeviceToHost),
                      "hipMemcpy aface strength");
        }
        for (int l = 0; l < static_cast<int>(levels.size()); ++l) {
            const int nFine = levels[l].n;
            if (nFine <= coarseMaxCells) break;
            std::vector<int> agg;
            int nCoarse = 0;
            aggregate_cells(nFine, levels[l].hOwner, levels[l].hNeighbour, strength, agg, nCoarse);
            if (nCoarse >= nFine) break;  // no edge left to coarsen on

            TransferHost H;
            build_transfer_host(nFine, agg, nCoarse, levels[l].hOwner, levels[l].hNeighbour, H);

            // Compress coarsening plateaus: when one aggregation step reduces the cell count
            // by less than 35%, aggregate the coarse graph again and COMPOSE the mappings.
            // Composition of piecewise-constant aggregations is still a piecewise-constant
            // aggregation, so the final operator remains an exact Galerkin product; the
            // plateau levels (which dominate V-cycle kernel launches) are skipped.
            for (int guard = 0; guard < 8 && nCoarse > coarseMaxCells && static_cast<float>(nCoarse) > tailRatio_ * static_cast<float>(nFine); ++guard) {
                std::vector<float> cStrength(static_cast<size_t>(H.cOwner.size()), 1.0f);
                std::vector<int> agg2;
                int nC = 0;
                aggregate_cells(nCoarse, H.cOwner, H.cNeighbour, cStrength, agg2, nC);
                if (nC >= nCoarse) break;
                std::vector<int> composed(static_cast<size_t>(nFine));
                for (int i = 0; i < nFine; ++i) composed[static_cast<size_t>(i)] = agg2[static_cast<size_t>(agg[static_cast<size_t>(i)])];
                TransferHost H2;
                build_transfer_host(nFine, composed, nC, levels[l].hOwner, levels[l].hNeighbour, H2);
                agg.swap(composed);
                nCoarse = nC;
                H = std::move(H2);
            }

            // coarse level (topology + device buffers)
            Level C;
            C.n = nCoarse;
            C.nFaces = static_cast<int>(H.cOwner.size());
            C.hOwner = H.cOwner;
            C.hNeighbour = H.cNeighbour;
            std::vector<int> cfStart, cfFace, cfOther;
            build_cell_faces(nCoarse, C.hOwner, C.hNeighbour, cfStart, cfFace, cfOther);
            levels.push_back(std::move(C));
            {
                Level& L = levels.back();
                L.dCfStart = upload_ints(cfStart);
                L.dCfFace = upload_ints(cfFace);
                L.dCfOther = upload_ints(cfOther);
                L.dOwner = upload_ints(L.hOwner);
                L.dNeighbour = upload_ints(L.hNeighbour);
                L.dDiag = alloc_floats(static_cast<size_t>(L.n));
                L.dA = alloc_floats(static_cast<size_t>(L.nFaces));
                L.diagCur = L.dDiag;
                L.aCur = L.dA;
                L.vx[0] = alloc_floats(static_cast<size_t>(L.n));
                L.vx[1] = alloc_floats(static_cast<size_t>(L.n));
                L.vr = alloc_floats(static_cast<size_t>(L.n));
                L.vb = alloc_floats(static_cast<size_t>(L.n));
                L.bCur = L.vb;
                L.cur = 0;
            }

            // transfer data (aligned with transfers[l])
            transfers.emplace_back();
            {
                Transfer& T = transfers.back();
                T.nFine = nFine;
                T.nCoarse = nCoarse;
                T.nCoarseFaces = static_cast<int>(H.cOwner.size());
                T.nInternalFaces = static_cast<int>(H.intFaces.size());
                T.hAgg = H.agg;
                T.dAggMap = upload_ints(H.agg);
                T.dCellStart = upload_ints(H.cellStart);
                T.dCells = upload_ints(H.cells);
                T.dIntStart = upload_ints(H.intStart);
                T.dIntFaces = upload_ints(H.intFaces);
                T.dGroupStart = upload_ints(H.groupStart);
                T.dGroupFaces = upload_ints(H.groupFaces);
            }

            // assemble the coarse coefficients once so the next aggregation can use them
            assemble_transfer(l);
            {
                const Level& C2 = levels.back();
                strength.assign(static_cast<size_t>(C2.nFaces), 0.0f);
                if (C2.nFaces > 0) {
                    agmg_detail::check_hip(hipMemcpy(strength.data(), C2.dA, strength.size() * sizeof(float),
                                        hipMemcpyDeviceToHost),
                              "hipMemcpy coarse aface strength");
                }
            }
        }

        // coarsest dense Cholesky workspace
        const Level& C = levels.back();
        // graph colorings for the Gauss-Seidel smoother on every level
        for (auto& L : levels) build_coloring(L);
        if (C.n > 0 && C.n <= agmg_detail::kDenseMax) {
            chol = alloc_floats(static_cast<size_t>(C.n) * static_cast<size_t>(C.n));
            cholInv = alloc_floats(static_cast<size_t>(C.n) * static_cast<size_t>(C.n));
            cholInfo = alloc_ints(1);
        }
        hierarchy_built = true;
    }

    // ---- per-solve device work ----

    void assemble_transfer(int l) {
        Level& F = levels[l];
        Level& C = levels[l + 1];
        Transfer& T = transfers[l];
        const LevelView fv = make_view(F);
        if (T.nCoarseFaces > 0) {
            agmg_detail::k_agg_face_sum<<<agmg_detail::grid_for(T.nCoarseFaces, agmg_detail::kMaxGridBlocks), agmg_detail::kBlock>>>(
                T.dGroupStart, T.dGroupFaces, fv.aface, C.dA, T.nCoarseFaces);
            agmg_detail::launch_check("agg_face_sum kernel");
        }
        agmg_detail::k_agg_diag<<<agmg_detail::grid_for(C.n, agmg_detail::kMaxGridBlocks), agmg_detail::kBlock>>>(
            T.dCellStart, T.dCells, T.dIntStart, T.dIntFaces, fv.diag, fv.aface, C.dDiag, C.n);
        agmg_detail::launch_check("agg_diag kernel");
    }

    void assemble_all() {
        for (int l = 0; l + 1 < static_cast<int>(levels.size()); ++l) assemble_transfer(l);
        Level& C = levels.back();
        if (C.n > 0 && C.n <= agmg_detail::kDenseMax) {
            if (C.n <= 100) {
                const size_t smem = static_cast<size_t>(C.n) * static_cast<size_t>(C.n) * sizeof(float);
                agmg_detail::k_coarse_cholesky_block<<<1, 128, smem>>>(C.n, C.nFaces, C.dOwner, C.dNeighbour,
                                                                       C.diagCur, C.aCur, chol, cholInfo);
            } else {
                agmg_detail::k_coarse_cholesky<<<1, 1>>>(C.n, C.nFaces, C.dOwner, C.dNeighbour, C.diagCur,
                                                    C.aCur, chol, cholInfo);
            }
            agmg_detail::launch_check("coarse cholesky kernel");
            // Explicit inverse once per solve: the per-V-cycle coarse solve then becomes a
            // parallel dense matvec instead of a one-thread triangular substitution.
            agmg_detail::k_coarse_invert<<<1, 128>>>(C.n, chol, cholInv, cholInfo);
            agmg_detail::launch_check("coarse invert kernel");
        }
    }

    void launch_fill(float* dst, float value, int count) {
        if (count <= 0) return;
        agmg_detail::k_fill<<<agmg_detail::grid_for(count, agmg_detail::kMaxGridBlocks), agmg_detail::kBlock>>>(dst, value, count);
        agmg_detail::launch_check("fill kernel");
    }

    void launch_copy(float* dst, const float* src, int count) {
        if (count <= 0) return;
        agmg_detail::k_copy<<<agmg_detail::grid_for(count, agmg_detail::kMaxGridBlocks), agmg_detail::kBlock>>>(dst, src, count);
        agmg_detail::launch_check("copy kernel");
    }

    void launch_axpy(float* y, float a, const float* x, int count) {
        if (count <= 0) return;
        agmg_detail::k_axpy<<<agmg_detail::grid_for(count, agmg_detail::kMaxGridBlocks), agmg_detail::kBlock>>>(y, a, x, count);
        agmg_detail::launch_check("axpy kernel");
    }

    void launch_axpby(float* dst, float a, const float* x, float b, const float* y, int count) {
        if (count <= 0) return;
        agmg_detail::k_axpby<<<agmg_detail::grid_for(count, agmg_detail::kMaxGridBlocks), agmg_detail::kBlock>>>(dst, a, x, b, y,
                                                                                     count);
        agmg_detail::launch_check("axpby kernel");
    }

    double dot(const float* a, const float* b) {
        if (n <= 0) return 0.0;
        const int blocks = agmg_detail::grid_for(n, agmg_detail::kMaxReduceBlocks);
        agmg_detail::k_dot_partial<<<blocks, agmg_detail::kBlock>>>(a, b, n, partial);
        agmg_detail::launch_check("dot partial kernel");
        agmg_detail::k_reduce_final<<<1, agmg_detail::kBlock>>>(partial, blocks, slots);
        agmg_detail::launch_check("dot final kernel");
        float h = 0.0f;
        agmg_detail::check_hip(hipMemcpy(&h, slots, sizeof(float), hipMemcpyDeviceToHost), "hipMemcpy dot result");
        return static_cast<double>(h);
    }

    // dot with the result left on device (out is a device pointer, e.g. a slot)
    void dot_to(const float* a, const float* b, float* out) {
        if (n <= 0) return;
        const int blocks = agmg_detail::grid_for(n, agmg_detail::kMaxReduceBlocks);
        agmg_detail::k_dot_partial<<<blocks, agmg_detail::kBlock>>>(a, b, n, partial);
        agmg_detail::launch_check("dot partial kernel");
        agmg_detail::k_reduce_final<<<1, agmg_detail::kBlock>>>(partial, blocks, out);
        agmg_detail::launch_check("dot final kernel");
    }

    void launch_axpy_dev(float* y, const float* a_dev, const float* x, int count) {
        if (count <= 0) return;
        agmg_detail::k_axpy_dev<<<agmg_detail::grid_for(count, agmg_detail::kMaxGridBlocks), agmg_detail::kBlock>>>(y, a_dev, x, count);
        agmg_detail::launch_check("axpy dev kernel");
    }

    void launch_axpby_dev(float* dst, float a, const float* x, const float* b_dev, const float* y, int count) {
        if (count <= 0) return;
        agmg_detail::k_axpby_dev<<<agmg_detail::grid_for(count, agmg_detail::kMaxGridBlocks), agmg_detail::kBlock>>>(dst, a, x, b_dev, y, count);
        agmg_detail::launch_check("axpby dev kernel");
    }

    // true residual with the result kept in rwork (does NOT clobber levels[0].vr)
    double true_residual_keep(const float* x, const float* b) {
        Level& L0 = levels[0];
        agmg_detail::k_residual<<<agmg_detail::grid_for(L0.n, agmg_detail::kMaxGridBlocks), agmg_detail::kBlock>>>(
            make_view(L0), x, b, rwork);
        agmg_detail::launch_check("fine residual (keep) kernel");
        return std::sqrt(dot(rwork, rwork));
    }

    // y = A_l x at level l
    void spmv_level(int l, const float* x, float* y) {
        Level& L = levels[l];
        agmg_detail::k_spmv<<<agmg_detail::grid_for(L.n, agmg_detail::kMaxGridBlocks), agmg_detail::kBlock>>>(make_view(L), x, y);
        agmg_detail::launch_check("spmv kernel");
    }

    // xout_pingpong: damped Jacobi sweeps (symmetric in pre/post when sweeps >= 0)
    void launch_smooth(int l, const float* rhs, int sweeps, float omega, bool zeroFirst = false) {
        Level& L = levels[l];
        for (int s = 0; s < sweeps; ++s) {
            const float* xin = L.vx[L.cur];
            float* xout = L.vx[1 - L.cur];
            if (s == 0 && zeroFirst) {
                agmg_detail::k_smooth_first<<<agmg_detail::grid_for(L.n, agmg_detail::kMaxGridBlocks), agmg_detail::kBlock>>>(
                    make_view(L), rhs, xout, omega);
                agmg_detail::launch_check("smooth_first kernel");
            } else {
                agmg_detail::k_smooth<<<agmg_detail::grid_for(L.n, agmg_detail::kMaxGridBlocks), agmg_detail::kBlock>>>(
                    make_view(L), xin, rhs, xout, omega);
                agmg_detail::launch_check("smooth kernel");
            }
            L.cur = 1 - L.cur;
        }
    }

    // Colored Gauss-Seidel sweeps. reverse=false: forward (pre), reverse=true: backward (post);
    // forward pre + backward post with the same omega is a symmetric smoother for PCG.
    void launch_gs(int l, const float* rhs, int sweeps, float omega, bool reverse) {
        Level& L = levels[l];
        if (sweeps <= 0) return;
        if (L.nColors <= 0 || !L.dColorCells || !L.dColorStart) {
            launch_smooth(l, rhs, sweeps, omega);
            return;
        }
        for (int s = 0; s < sweeps; ++s) {
            for (int cc = 0; cc < L.nColors; ++cc) {
                const int c = reverse ? (L.nColors - 1 - cc) : cc;
                const int start = L.hColorStart[static_cast<size_t>(c)];
                const int count = L.hColorStart[static_cast<size_t>(c) + 1] - start;
                if (count <= 0) continue;
                agmg_detail::k_gs_sweep<<<agmg_detail::grid_for(count, agmg_detail::kMaxGridBlocks), agmg_detail::kBlock>>>(
                    L.dColorCells + start, count, make_view(L), L.vx[L.cur], rhs, omega);
                agmg_detail::launch_check("gs sweep kernel");
            }
        }
    }

    void vcycle(int l, const float* rhs, int pre, int post, float omega, bool zero_initial, int coarseSweeps) {
        Level& L = levels[l];
        const bool coarsest = (l == static_cast<int>(levels.size()) - 1);
        if (coarsest) {
            if (L.n <= agmg_detail::kDenseMax) {
                agmg_detail::k_coarse_apply_inv<<<1, 128>>>(L.n, cholInv, rhs, L.vx[L.cur], cholInfo);
                agmg_detail::launch_check("coarse inverse matvec kernel");
            } else {
                launch_fill(L.vx[L.cur], 0.0f, L.n);
                launch_smooth(l, rhs, coarseSweeps, omega);
            }
            return;
        }
        if (zero_initial && (pre <= 0 || useGs_)) launch_fill(L.vx[L.cur], 0.0f, L.n);
        if (useGs_) launch_gs(l, rhs, pre, 1.0f, false);
        else launch_smooth(l, rhs, pre, omega, zero_initial);
        // Level 0 writes its residual into the dedicated scratch so the caller's PCG
        // residual (passed in as rhs) stays intact; deeper levels own their residual.
        float* res = (l == 0) ? rwork : L.vr;
        agmg_detail::k_residual<<<agmg_detail::grid_for(L.n, agmg_detail::kMaxGridBlocks), agmg_detail::kBlock>>>(
            make_view(L), L.vx[L.cur], rhs, res);
        agmg_detail::launch_check("residual kernel");
        Level& C = levels[l + 1];
        Transfer& T = transfers[l];
        agmg_detail::k_restrict<<<agmg_detail::grid_for(C.n, agmg_detail::kMaxGridBlocks), agmg_detail::kBlock>>>(
            T.dCellStart, T.dCells, res, C.vb, C.n);
        agmg_detail::launch_check("restrict kernel");
        vcycle(l + 1, C.vb, pre, post, omega, true, coarseSweeps);
        agmg_detail::k_prolong_add<<<agmg_detail::grid_for(L.n, agmg_detail::kMaxGridBlocks), agmg_detail::kBlock>>>(
            T.dAggMap, C.vx[C.cur], L.vx[L.cur], L.n);
        agmg_detail::launch_check("prolong kernel");
        if (useGs_) launch_gs(l, rhs, post, 1.0f, true);
        else launch_smooth(l, rhs, post, omega);
    }

    // true residual norm at the fine level; leaves r = b - A x in levels[0].vr
    double true_residual(const float* x, const float* b) {
        Level& L0 = levels[0];
        agmg_detail::k_residual<<<agmg_detail::grid_for(L0.n, agmg_detail::kMaxGridBlocks), agmg_detail::kBlock>>>(
            make_view(L0), x, b, L0.vr);
        agmg_detail::launch_check("fine residual kernel");
        return std::sqrt(dot(L0.vr, L0.vr));
    }

    // One symmetric V-cycle as a preconditioner: z = M^-1 r (zero initial guess).
    void apply_impl(const float* r, float* z, const AgmgParams& prm) {
        if (!hierarchy_built) {
            throw std::runtime_error("fvmcfd::AgmgSolver::applyPreconditioner: call solve first");
        }
        if (n == 0) return;
        if (!r || !z) {
            throw std::runtime_error("fvmcfd::AgmgSolver::applyPreconditioner: null pointer");
        }
        const int sweeps = std::max(std::max(0, prm.preSweeps), std::max(0, prm.postSweeps));
        const float omega = std::isfinite(prm.omega) ? prm.omega : 0.6f;
        const int coarse_sweeps = std::max(1, prm.coarseSweeps);
        vcycle(0, r, sweeps, sweeps, omega, true, coarse_sweeps);
        launch_copy(z, levels[0].vx[levels[0].cur], n);
    }

    AgmgResult solve_impl(float* x, const float* b, const float* diag, const float* aface,
                          const AgmgParams& prm) {
        AgmgResult res;
        if (n == 0) {
            res.converged = true;
            return res;
        }
        if (!x || !b || !diag || (!aface && nFaces0 > 0)) {
            throw std::runtime_error("fvmcfd::AgmgSolver::solve: null vector/matrix pointer");
        }
        const int max_iters = std::max(0, prm.maxCycles);
        const int preIn = std::max(0, prm.preSweeps);
        const int postIn = std::max(0, prm.postSweeps);
        const float omega = std::isfinite(prm.omega) ? prm.omega : 0.6f;
        const int coarse_sweeps = std::max(1, prm.coarseSweeps);
        const int coarse_max = std::max(1, prm.coarseMaxCells);


        levels[0].diagCur = diag;
        levels[0].aCur = aface;
        levels[0].bCur = b;
        if (!hierarchy_built) build_hierarchy(aface, coarse_max);
        // coarse level views (their coefficient buffers are owned and refreshed below)
        for (size_t l = 1; l < levels.size(); ++l) {
            levels[l].diagCur = levels[l].dDiag;
            levels[l].aCur = levels[l].dA;
            levels[l].bCur = levels[l].vb;
        }
        const bool dbg = std::getenv("FVMCFD_DEBUG_AGMG") != nullptr;
        auto dbgNow = [] { return std::chrono::steady_clock::now(); };
        if (dbg) hipDeviceSynchronize();
        const auto tAss0 = dbgNow();
        assemble_all();
        if (dbg) hipDeviceSynchronize();
        const double tAss = std::chrono::duration<double, std::milli>(dbgNow() - tAss0).count();
        const auto tAll0 = dbgNow();

        const double r0 = true_residual(x, b);
        const double threshold = std::max(prm.tolerance, prm.relTol * r0);
        res.initialResidual = r0;

        bool ok = std::isfinite(r0) && r0 <= threshold;
        double final_res = r0;
        int done = 0;
        if (ok || max_iters == 0) {
            res.cycles = 0;
            res.finalResidual = final_res;
            res.converged = ok;
            return res;
        }

        const int pre = (prm.cycleMode == 0) ? std::max(preIn, postIn) : preIn;
        const int post = (prm.cycleMode == 0) ? std::max(preIn, postIn) : postIn;

        if (prm.cycleMode == 1) {
            // plain V-cycle fixed-point iterations; level-0 x buffer holds the user's guess
            for (int iter = 1; iter <= max_iters; ++iter) {
                launch_copy(levels[0].vx[levels[0].cur], x, n);
                vcycle(0, b, pre, post, omega, false, coarse_sweeps);
                launch_copy(x, levels[0].vx[levels[0].cur], n);
                const double rn = true_residual(x, b);
                done = iter;
                if (prm.verbose > 0) {
                    std::printf("[agmg] vcycle %d: ||r||=%.6e\n", iter, rn);
                }
                if (!std::isfinite(rn)) break;
                if (rn <= threshold) {
                    ok = true;
                    final_res = rn;
                    break;
                }
                final_res = rn;
            }
            res.cycles = done;
            res.finalResidual = final_res;
            res.converged = ok;
            return res;
        }

        // ---- MG-preconditioned PCG, scalar state kept on device ----
        // alpha/beta/rz stay in slots; a host round trip happens only every kChunk
        // iterations to verify the true residual (removes ~3 syncs per iteration).
        const int kChunk = 8;
        Level& L0 = levels[0];
        vcycle(0, L0.vr, pre, post, omega, true, coarse_sweeps);
        float* z = L0.vx[L0.cur];
        launch_copy(p, z, n);
        dot_to(L0.vr, z, slots + 2);   // slots[2] = rz

        double last_tn = r0;
        int nChecks = 0;
        for (int iter = 1; iter <= max_iters; ++iter) {
            spmv_level(0, p, v);
            dot_to(p, v, slots);       // slots[0] = pAp
            agmg_detail::k_pcg_alpha<<<1, 1>>>(slots);
            agmg_detail::launch_check("pcg alpha kernel");
            launch_axpy_dev(x, slots + 3, p, n);
            launch_axpby_dev(L0.vr, 1.0f, L0.vr, slots + 4, v, n);
            vcycle(0, L0.vr, pre, post, omega, true, coarse_sweeps);
            z = L0.vx[L0.cur];
            dot_to(L0.vr, z, slots + 1);   // slots[1] = rz_new
            agmg_detail::k_pcg_beta<<<1, 1>>>(slots);
            agmg_detail::launch_check("pcg beta kernel");
            launch_axpby_dev(p, 1.0f, z, slots + 5, p, n);
            done = iter;
            if (iter % kChunk == 0) {
                const double tn = true_residual_keep(x, b);
                ++nChecks;
                if (prm.verbose > 0) {
                    std::printf("[agmg] pcg %d: true ||r||=%.6e thr=%.6e\n", iter, tn, threshold);
                }
                if (!std::isfinite(tn)) break;
                if (tn <= threshold) {
                    final_res = tn;
                    ok = true;
                    break;
                }
                if (nChecks >= 2 && !(tn < last_tn)) break;  // stalled (breakdown / float floor)
                last_tn = tn;
            }
        }
        if (!ok) {
            final_res = true_residual(x, b);
            ok = std::isfinite(final_res) && final_res <= threshold;
        }
        res.cycles = done;
        res.finalResidual = final_res;
        res.converged = ok;
        if (dbg) {
            hipDeviceSynchronize();
            const double tAll = std::chrono::duration<double, std::milli>(dbgNow() - tAll0).count();
            std::printf("[agmg-t] n=%d it=%d assemble=%.3f ms total=%.3f ms (%.3f ms/iter) levels=%zu\n",
                        n, done, tAss, tAll, done > 0 ? tAll / done : 0.0, levels.size());
        }
        return res;
    }
};

// ---------------------------------------------------------------- AgmgSolver

AgmgSolver::AgmgSolver(int nCells, int nIntFaces, const int* owner, const int* neighbour)
    : impl_(nullptr) {
    impl_ = new Impl(nCells, nIntFaces, owner, neighbour);
}

AgmgSolver::~AgmgSolver() { delete impl_; }

AgmgResult AgmgSolver::solve(float* x, const float* b, const float* diag, const float* aface,
                             const AgmgParams& prm) {
    return impl_->solve_impl(x, b, diag, aface, prm);
}

void AgmgSolver::applyPreconditioner(const float* r, float* z, const AgmgParams& p) {
    impl_->apply_impl(r, z, p);
}

int AgmgSolver::numLevels() const { return static_cast<int>(impl_->levels.size()); }

int AgmgSolver::levelCells(int level) const {
    if (level < 0 || level >= static_cast<int>(impl_->levels.size())) {
        throw std::runtime_error("fvmcfd::AgmgSolver: levelCells out of range");
    }
    return impl_->levels[static_cast<size_t>(level)].n;
}

void AgmgSolver::copyLevelOperator(int level, std::vector<float>& diag,
                                   std::vector<float>& aface) const {
    if (level < 0 || level >= static_cast<int>(impl_->levels.size())) {
        throw std::runtime_error("fvmcfd::AgmgSolver: copyLevelOperator out of range");
    }
    const Impl::Level& L = impl_->levels[static_cast<size_t>(level)];
    if (L.n > 0 && !L.diagCur) {
        throw std::runtime_error("fvmcfd::AgmgSolver: no operator yet (solve first)");
    }
    diag.assign(static_cast<size_t>(L.n), 0.0f);
    aface.assign(static_cast<size_t>(L.nFaces), 0.0f);
    if (L.n > 0) {
        agmg_detail::check_hip(
            hipMemcpy(diag.data(), L.diagCur, diag.size() * sizeof(float), hipMemcpyDeviceToHost),
            "hipMemcpy diag D2H");
    }
    if (L.nFaces > 0 && L.aCur) {
        agmg_detail::check_hip(
            hipMemcpy(aface.data(), L.aCur, aface.size() * sizeof(float), hipMemcpyDeviceToHost),
            "hipMemcpy aface D2H");
    }
}

void AgmgSolver::copyLevelTopology(int level, std::vector<int>& owner,
                                   std::vector<int>& neighbour) const {
    if (level < 0 || level >= static_cast<int>(impl_->levels.size())) {
        throw std::runtime_error("fvmcfd::AgmgSolver: copyLevelTopology out of range");
    }
    const Impl::Level& L = impl_->levels[static_cast<size_t>(level)];
    owner = L.hOwner;
    neighbour = L.hNeighbour;
}

void AgmgSolver::copyAggregateMap(int level, std::vector<int>& agg) const {
    if (level < 0 || level >= static_cast<int>(impl_->transfers.size())) {
        throw std::runtime_error("fvmcfd::AgmgSolver: copyAggregateMap out of range");
    }
    agg = impl_->transfers[static_cast<size_t>(level)].hAgg;
}

}  // namespace fvmcfd
