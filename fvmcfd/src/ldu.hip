// fvmcfd — LDU sparse linear algebra on HIP, single precision, default stream.
// language: HIP/C++17, target: AMD Radeon RX 9060 XT (gfx1200), ROCm 7.2
//
// Residual norm convention: ||r||_2 = sqrt(sum_i r_i^2), no normalisation.
// Stopping test: ||r||_2 <= max(tolerance, relTol * ||b - A x0||_2).
//   PCG      : recursive residual r (updated as r -= alpha * A p); finalResidual is this norm.
//   BiCGStab : recursive residual inside a cycle, then verified against the true residual
//              b - A x at the end of every cycle (restart from it when float drift shows up);
//              finalResidual is the verified true residual norm.
// All kernels and copies run on the default HIP stream; scalar reductions are copied to the
// host with hipMemcpy (device-to-host), which synchronises the default stream.

#include "fvmcfd/ldu.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace fvmcfd {
namespace detail {

constexpr int kBlock = 256;           // threads per block everywhere
constexpr int kMaxReduceBlocks = 128; // fixed reduction grid cap (<= 128 blocks)
constexpr int kMaxSpmvBlocks = 4096;  // grid-stride cap for elementwise / SpMV kernels
constexpr float kTinyDiag = 1e-12f;   // |diag| floor used when forming 1/diag

inline void check_hip(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("fvmcfd::LduSolver: ") + what + ": " +
                                 hipGetErrorString(err));
    }
}

// Non-blocking launch-error check (safe at every launch, no sync).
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

// ---------------------------------------------------------------- kernels

// Gather SpMV over cell->face CSR. Deterministic (no atomics); cfFaces order is irrelevant.
// Boundary faces (f >= nIntFaces) are skipped; each internal face appears once in each
// adjacent cell's list, so the face contributes exactly once to each of its two rows.
__global__ void k_spmv(LduMatrixView A, const float* x, float* y) {
    const int n = A.nCells;
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        float sum = A.diag[i] * x[i];
        const int start = A.cfStart[i];
        const int end = A.cfStart[i + 1];
        for (int k = start; k < end; ++k) {
            const int f = A.cfFaces[k];
            if (static_cast<unsigned>(f) < static_cast<unsigned>(A.nIntFaces)) {
                const int o = A.owner[f];
                const int nb = A.neighbour[f];
                const int other = (o == i) ? nb : o;
                const float coef = (o == i) ? A.upper[f] : A.lower[f];
                sum += coef * x[other];
            }
        }
        y[i] = sum;
    }
}

// Stage 1 of the two-stage reduction: per-block sum of a[i]*b[i] -> partial[blockIdx.x].
__global__ void k_dot_partial(const float* a, const float* b, int n, float* partial) {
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

// Fused two-dot variant: p1 = dot(a1,b1), p2 = dot(a2,b2).
__global__ void k_dot2_partial(const float* a1, const float* b1, const float* a2, const float* b2,
                               int n, float* p1, float* p2) {
    __shared__ float s1[kBlock];
    __shared__ float s2[kBlock];
    const int tid = threadIdx.x;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + tid); i < n; i += stride) {
        sum1 += a1[i] * b1[i];
        sum2 += a2[i] * b2[i];
    }
    s1[tid] = sum1;
    s2[tid] = sum2;
    __syncthreads();
    for (int s = kBlock / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s1[tid] += s1[tid + s];
            s2[tid] += s2[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        p1[blockIdx.x] = s1[0];
        p2[blockIdx.x] = s2[0];
    }
}

// Stage 2: single block reduces the per-block partials and writes one scalar slot.
__global__ void k_reduce_final(const float* partial, int nBlocks, float* out) {
    __shared__ float smem[kBlock];
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < nBlocks; i += kBlock) {
        sum += partial[i];
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = kBlock / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (tid == 0) *out = smem[0];
}

// invDiag = 1/diag, with |diag| floored at kTinyDiag (sign preserved). NaN also maps to +tiny.
__global__ void k_inv_diag(const float* diag, float* invDiag, int n) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        float d = diag[i];
        if (!(fabsf(d) > kTinyDiag)) {
            d = (d < 0.0f) ? -kTinyDiag : kTinyDiag;
        }
        invDiag[i] = 1.0f / d;
    }
}

__global__ void k_copy(float* dst, const float* src, int n) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void k_fill(float* dst, float value, int n) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        dst[i] = value;
    }
}

// dst = a*x + b*y (elementwise; safe when dst aliases x or y).
__global__ void k_axpby(float* dst, float a, const float* x, float b, const float* y, int n) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        dst[i] = a * x[i] + b * y[i];
    }
}

// y += a*x (safe when y aliases x).
__global__ void k_axpy(float* y, float a, const float* x, int n) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        y[i] += a * x[i];
    }
}

// z = invDiag * r  (Jacobi preconditioner apply).
__global__ void k_precond(float* z, const float* invDiag, const float* r, int n) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        z[i] = invDiag[i] * r[i];
    }
}

// BiCGStab p = r + beta*(p - omega*v).
__global__ void k_bicg_p_update(float* p, const float* r, const float* v, float beta, float omega,
                                int n) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        p[i] = r[i] + beta * (p[i] - omega * v[i]);
    }
}

// x += alpha*a + omega*b.
__global__ void k_xadd2(float* x, const float* a, float alpha, const float* b, float omega, int n) {
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        x[i] += alpha * a[i] + omega * b[i];
    }
}

// ---- device-resident scalar state for the sync-free BiCGStab inner loop ----
// slots layout: [0] rho/ts, [1] r0v/tt (dot staging); [8] rho_old, [9] alpha,
//               [10] omega, [11] beta, [12] -alpha, [13] -omega.
__global__ void k_bicg_init(float* st) {
    if (blockIdx.x || threadIdx.x) return;
    st[8] = 1.0f; st[9] = 1.0f; st[10] = 1.0f;
}
__global__ void k_bicg_beta(float* st) {
    if (blockIdx.x || threadIdx.x) return;
    const float rho = st[0], rho_old = st[8], alpha = st[9], omega = st[10];
    float beta = 0.0f;
    if (rho_old != 0.0f && omega != 0.0f) beta = (rho / rho_old) * (alpha / omega);
    st[11] = isfinite(beta) ? beta : 0.0f;
}
__global__ void k_bicg_alpha(float* st) {
    if (blockIdx.x || threadIdx.x) return;
    const float rho = st[0], r0v = st[1];
    float a = (r0v != 0.0f) ? rho / r0v : 0.0f;
    if (!isfinite(a)) a = 0.0f;
    st[8] = rho; st[9] = a; st[12] = -a;
}
__global__ void k_bicg_omega(float* st) {
    if (blockIdx.x || threadIdx.x) return;
    const float ts = st[0], tt = st[1];
    float o = (tt > 1e-30f) ? ts / tt : 0.0f;
    if (!isfinite(o)) o = 0.0f;
    st[10] = o; st[13] = -o;
}
__global__ void k_bicg_p_update_dev(float* p, const float* r, const float* v, const float* st, int n) {
    const float beta = st[11], omega = st[10];
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        p[i] = r[i] + beta * (p[i] - omega * v[i]);
    }
}
__global__ void k_axpby_dev(float* dst, float a, const float* x, const float* bs, const float* y,
                            int n) {
    const float b = *bs;
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        dst[i] = a * x[i] + b * y[i];
    }
}
__global__ void k_xadd2_dev(float* x, const float* a, const float* as, const float* b,
                            const float* bs, int n) {
    const float alpha = *as, omega = *bs;
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        x[i] += alpha * a[i] + omega * b[i];
    }
}

}  // namespace detail

// ---------------------------------------------------------------- Impl

struct LduSolver::Impl {
    int n = 0;

    float* data = nullptr;  // 10 vectors of n floats
    float* r = nullptr;     // BiCGStab: residual;            PCG: residual
    float* rhat = nullptr;  // BiCGStab: shadow residual r0;   PCG: z = M^-1 r
    float* p = nullptr;     // search direction
    float* v = nullptr;     // BiCGStab: A*phat;               PCG: A*p
    float* s = nullptr;     // BiCGStab: s
    float* t = nullptr;     // BiCGStab: A*shat
    float* phat = nullptr;  // BiCGStab: M^-1 p
    float* shat = nullptr;  // BiCGStab: M^-1 s
    float* tmp = nullptr;   // SpMV scratch / in-place spmv buffer
    float* invDiag = nullptr;

    float* partial = nullptr;  // 2 * kMaxReduceBlocks floats
    float* slots = nullptr;    // 16 scalar slots (dot staging + BiCGStab device state)

    explicit Impl(int n_) : n(n_) {
        try {
            if (n > 0) {
                const size_t count = static_cast<size_t>(n);
                detail::check_hip(hipMalloc(reinterpret_cast<void**>(&data),
                                            count * 10u * sizeof(float)),
                                  "hipMalloc workspace");
                r = data + 0 * count;
                rhat = data + 1 * count;
                p = data + 2 * count;
                v = data + 3 * count;
                s = data + 4 * count;
                t = data + 5 * count;
                phat = data + 6 * count;
                shat = data + 7 * count;
                tmp = data + 8 * count;
                invDiag = data + 9 * count;
            }
            detail::check_hip(hipMalloc(reinterpret_cast<void**>(&partial),
                                        sizeof(float) * 2u * detail::kMaxReduceBlocks),
                              "hipMalloc partial reduction buffer");
            detail::check_hip(hipMalloc(reinterpret_cast<void**>(&slots), sizeof(float) * 16u),
                              "hipMalloc scalar slots");
        } catch (...) {
            release();
            throw;
        }
    }

    ~Impl() { release(); }

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    void release() noexcept {
        if (data) (void)hipFree(data);
        if (partial) (void)hipFree(partial);
        if (slots) (void)hipFree(slots);
        data = nullptr;
        partial = nullptr;
        slots = nullptr;
        r = rhat = p = v = s = t = phat = shat = tmp = invDiag = nullptr;
    }

    void validate(const LduMatrixView& A) const {
        if (A.nCells != n) {
            throw std::runtime_error("fvmcfd::LduSolver: matrix nCells (" +
                                     std::to_string(A.nCells) + ") does not match solver size (" +
                                     std::to_string(n) + ")");
        }
        if (n == 0) return;
        if (!A.diag || !A.cfStart || !A.cfFaces) {
            throw std::runtime_error("fvmcfd::LduSolver: matrix view has null diag/cfStart/cfFaces");
        }
        if (A.nIntFaces < 0) {
            throw std::runtime_error("fvmcfd::LduSolver: negative nIntFaces");
        }
        if (A.nIntFaces > 0 &&
            (!A.owner || !A.neighbour || !A.upper || !A.lower)) {
            throw std::runtime_error("fvmcfd::LduSolver: matrix view has null face arrays");
        }
    }

    // ---- launch helpers (all on the default stream) ----

    void launch_spmv(const LduMatrixView& A, const float* x, float* y) {
        if (n <= 0) return;
        detail::k_spmv<<<detail::grid_for(n, detail::kMaxSpmvBlocks), detail::kBlock>>>(A, x, y);
        detail::launch_check("spmv kernel");
    }

    void launch_copy(float* dst, const float* src) {
        if (n <= 0) return;
        detail::k_copy<<<detail::grid_for(n, detail::kMaxSpmvBlocks), detail::kBlock>>>(dst, src, n);
        detail::launch_check("copy kernel");
    }

    void launch_fill(float* dst, float value) {
        if (n <= 0) return;
        detail::k_fill<<<detail::grid_for(n, detail::kMaxSpmvBlocks), detail::kBlock>>>(dst, value,
                                                                                        n);
        detail::launch_check("fill kernel");
    }

    void launch_axpby(float* dst, float a, const float* x, float b, const float* y) {
        if (n <= 0) return;
        detail::k_axpby<<<detail::grid_for(n, detail::kMaxSpmvBlocks), detail::kBlock>>>(dst, a, x,
                                                                                         b, y, n);
        detail::launch_check("axpby kernel");
    }

    void launch_axpy(float* y, float a, const float* x) {
        if (n <= 0) return;
        detail::k_axpy<<<detail::grid_for(n, detail::kMaxSpmvBlocks), detail::kBlock>>>(y, a, x, n);
        detail::launch_check("axpy kernel");
    }

    void launch_precond(float* z, const float* diagSrc, const float* src) {
        if (n <= 0) return;
        detail::k_precond<<<detail::grid_for(n, detail::kMaxSpmvBlocks), detail::kBlock>>>(
            z, diagSrc, src, n);
        detail::launch_check("precond kernel");
    }

    void launch_p_update(const float* rsrc, const float* vsrc, float beta, float omega) {
        if (n <= 0) return;
        detail::k_bicg_p_update<<<detail::grid_for(n, detail::kMaxSpmvBlocks), detail::kBlock>>>(
            p, rsrc, vsrc, beta, omega, n);
        detail::launch_check("bicg p update kernel");
    }

    void launch_xadd2(float* x, const float* a, float alpha, const float* b, float omega) {
        if (n <= 0) return;
        detail::k_xadd2<<<detail::grid_for(n, detail::kMaxSpmvBlocks), detail::kBlock>>>(x, a, alpha,
                                                                                          b, omega, n);
        detail::launch_check("x add2 kernel");
    }

    // ---- device-scalar launchers (no host round trip) ----
    void launch_bicg_init() {
        detail::k_bicg_init<<<1, 1>>>(slots);
        detail::launch_check("bicg init kernel");
    }
    void launch_bicg_beta() {
        detail::k_bicg_beta<<<1, 1>>>(slots);
        detail::launch_check("bicg beta kernel");
    }
    void launch_bicg_alpha() {
        detail::k_bicg_alpha<<<1, 1>>>(slots);
        detail::launch_check("bicg alpha kernel");
    }
    void launch_bicg_omega() {
        detail::k_bicg_omega<<<1, 1>>>(slots);
        detail::launch_check("bicg omega kernel");
    }
    void launch_p_update_dev() {
        detail::k_bicg_p_update_dev<<<detail::grid_for(n, detail::kMaxSpmvBlocks), detail::kBlock>>>(
            p, r, v, slots, n);
        detail::launch_check("bicg p update dev kernel");
    }
    void launch_axpby_dev(float* dst, float a, const float* x, const float* bs, const float* y) {
        detail::k_axpby_dev<<<detail::grid_for(n, detail::kMaxSpmvBlocks), detail::kBlock>>>(
            dst, a, x, bs, y, n);
        detail::launch_check("axpby dev kernel");
    }
    void launch_xadd2_dev(float* x, const float* a, const float* as, const float* b,
                          const float* bs) {
        detail::k_xadd2_dev<<<detail::grid_for(n, detail::kMaxSpmvBlocks), detail::kBlock>>>(
            x, a, as, b, bs, n);
        detail::launch_check("x add2 dev kernel");
    }
    // reductions that leave the result on device (out must be a device pointer)
    void dot_dev(const float* a, const float* b, float* out) {
        const int blocks = detail::grid_for(n, detail::kMaxReduceBlocks);
        detail::k_dot_partial<<<blocks, detail::kBlock>>>(a, b, n, partial);
        detail::launch_check("dot partial kernel");
        detail::k_reduce_final<<<1, detail::kBlock>>>(partial, blocks, out);
        detail::launch_check("dot final kernel");
    }
    void dot2_dev(const float* a1, const float* b1, const float* a2, const float* b2, float* o1,
                  float* o2) {
        const int blocks = detail::grid_for(n, detail::kMaxReduceBlocks);
        detail::k_dot2_partial<<<blocks, detail::kBlock>>>(a1, b1, a2, b2, n, partial,
                                                            partial + detail::kMaxReduceBlocks);
        detail::launch_check("dot2 partial kernel");
        detail::k_reduce_final<<<1, detail::kBlock>>>(partial, blocks, o1);
        detail::k_reduce_final<<<1, detail::kBlock>>>(partial + detail::kMaxReduceBlocks, blocks, o2);
        detail::launch_check("dot2 final kernel");
    }

    void prepare(const LduMatrixView& A) {
        if (n <= 0) return;
        detail::k_inv_diag<<<detail::grid_for(n, detail::kMaxSpmvBlocks), detail::kBlock>>>(
            A.diag, invDiag, n);
        detail::launch_check("inv_diag kernel");
    }

    // ---- two-stage reductions ----

    double dot(const float* a, const float* b) {
        if (n <= 0) return 0.0;
        const int blocks = detail::grid_for(n, detail::kMaxReduceBlocks);
        detail::k_dot_partial<<<blocks, detail::kBlock>>>(a, b, n, partial);
        detail::launch_check("dot partial kernel");
        detail::k_reduce_final<<<1, detail::kBlock>>>(partial, blocks, slots);
        detail::launch_check("dot final kernel");
        float h = 0.0f;
        detail::check_hip(hipMemcpy(&h, slots, sizeof(float), hipMemcpyDeviceToHost),
                          "hipMemcpy dot result");
        return static_cast<double>(h);
    }

    void dot2(const float* a1, const float* b1, const float* a2, const float* b2, double& out1,
              double& out2) {
        out1 = 0.0;
        out2 = 0.0;
        if (n <= 0) return;
        const int blocks = detail::grid_for(n, detail::kMaxReduceBlocks);
        detail::k_dot2_partial<<<blocks, detail::kBlock>>>(a1, b1, a2, b2, n, partial,
                                                            partial + detail::kMaxReduceBlocks);
        detail::launch_check("dot2 partial kernel");
        detail::k_reduce_final<<<1, detail::kBlock>>>(partial, blocks, slots);
        detail::k_reduce_final<<<1, detail::kBlock>>>(partial + detail::kMaxReduceBlocks, blocks,
                                                       slots + 1);
        detail::launch_check("dot2 final kernel");
        float h[2] = {0.0f, 0.0f};
        detail::check_hip(hipMemcpy(h, slots, 2 * sizeof(float), hipMemcpyDeviceToHost),
                          "hipMemcpy dot2 result");
        out1 = static_cast<double>(h[0]);
        out2 = static_cast<double>(h[1]);
    }

    // r = b - A*x0; returns ||r||_2.
    double initial_residual(const LduMatrixView& A, const float* x, const float* b) {
        launch_spmv(A, x, tmp);
        launch_axpby(r, 1.0f, b, -1.0f, tmp);
        return std::sqrt(dot(r, r));
    }

    // ---- BiCGStab (left/right preconditioned, Jacobi) ----

    LduSolveResult solve_bicgstab(const LduMatrixView& A, float* x, const float* b,
                                  const LduSolverParams& prm) {
        LduSolveResult res;
        if (n <= 0) {
            res.converged = true;
            return res;
        }
        const int max_iter = std::max(0, prm.maxIter);
        prepare(A);

        const double r0norm = initial_residual(A, x, b);
        const double threshold = std::max(prm.tolerance, prm.relTol * r0norm);
        res.initialResidual = r0norm;

        int done = 0;
        double final_res = r0norm;
        bool ok = std::isfinite(r0norm) && r0norm <= threshold;

        // The inner BiCGStab loop keeps every scalar on the device (alpha/beta/omega in
        // slots, one thread each) so a host round trip is only needed every kChunk
        // iterations to verify the true residual. This removes ~5 synchronising copies
        // per iteration that dominated small-matrix solve time.
        const int kChunk = 8;
        double last_norm = r0norm;
        while (!ok && done < max_iter) {
            // r holds the true residual b - A x here. Start a BiCGStab cycle.
            const int done_before = done;
            launch_copy(rhat, r);
            launch_fill(p, 0.0f);
            launch_fill(v, 0.0f);
            launch_bicg_init();

            int inner = 0;
            while (inner < kChunk && done < max_iter) {
                dot_dev(rhat, r, slots);                       // slots[0] = rho
                launch_bicg_beta();                            // slots[11] = beta
                launch_p_update_dev();                         // p = r + beta*(p - omega*v)
                launch_precond(phat, invDiag, p);              // phat = M^-1 p
                launch_spmv(A, phat, v);                       // v = A phat
                dot_dev(rhat, v, slots + 1);                   // slots[1] = r0v
                launch_bicg_alpha();                           // alpha, -alpha, rho_old <- rho
                launch_axpby_dev(s, 1.0f, r, slots + 12, v);   // s = r - alpha v
                launch_precond(shat, invDiag, s);              // shat = M^-1 s
                launch_spmv(A, shat, t);                       // t = A shat
                dot2_dev(t, s, t, t, slots, slots + 1);        // slots[0]=t.s, slots[1]=t.t
                launch_bicg_omega();                           // omega, -omega
                launch_xadd2_dev(x, phat, slots + 9, shat, slots + 10);
                launch_axpby_dev(r, 1.0f, s, slots + 13, t);   // r = s - omega t
                ++done;
                ++inner;
            }

            // Verify with the true residual b - A x; BiCGStab's recursive r can drift in float.
            launch_spmv(A, x, tmp);
            launch_axpby(r, 1.0f, b, -1.0f, tmp);
            final_res = std::sqrt(dot(r, r));
            if (std::isfinite(final_res) && final_res <= threshold) {
                ok = true;
                break;
            }
            if (done == done_before) break;  // breakdown with no progress; r is fresh now
            if (!std::isfinite(final_res) || !(final_res < last_norm)) break;  // stalled / breakdown
            last_norm = final_res;
        }

        res.iterations = done;
        res.finalResidual = final_res;
        res.converged = ok;
        return res;
    }

    // ---- PCG (Jacobi preconditioned, symmetric positive (semi-)definite A) ----

    LduSolveResult solve_pcg(const LduMatrixView& A, float* x, const float* b,
                             const LduSolverParams& prm) {
        LduSolveResult res;
        if (n <= 0) {
            res.converged = true;
            return res;
        }
        const int max_iter = std::max(0, prm.maxIter);
        prepare(A);

        const double r0norm = initial_residual(A, x, b);
        const double threshold = std::max(prm.tolerance, prm.relTol * r0norm);
        res.initialResidual = r0norm;

        int done = 0;
        double rnorm = r0norm;
        bool ok = std::isfinite(r0norm) && r0norm <= threshold;

        if (!ok) {
            launch_precond(rhat, invDiag, r);  // z = M^-1 r
            launch_copy(p, rhat);              // p = z
            double rz = dot(r, rhat);
            for (int iter = 1; iter <= max_iter; ++iter) {
                if (!(rz > 0.0) || !std::isfinite(rz)) break;
                launch_spmv(A, p, v);  // v = A p
                const double pAp = dot(p, v);
                if (!(pAp > 0.0) || !std::isfinite(pAp)) break;  // non-SPD / breakdown
                const double alpha = rz / pAp;
                if (!std::isfinite(alpha)) break;
                launch_axpy(x, static_cast<float>(alpha), p);                      // x += alpha p
                launch_axpby(r, 1.0f, r, static_cast<float>(-alpha), v);           // r -= alpha Ap
                rnorm = std::sqrt(dot(r, r));
                done = iter;
                if (rnorm <= threshold) {
                    ok = true;
                    break;
                }
                launch_precond(rhat, invDiag, r);  // z = M^-1 r
                const double rz_new = dot(r, rhat);
                if (!(rz_new > 0.0) || !std::isfinite(rz_new)) break;
                const double beta = rz_new / rz;
                if (!std::isfinite(beta)) break;
                launch_axpby(p, 1.0f, rhat, static_cast<float>(beta), p);  // p = z + beta p
                rz = rz_new;
            }
        }

        res.iterations = done;
        res.finalResidual = rnorm;
        res.converged = ok;
        return res;
    }
};

// ---------------------------------------------------------------- LduSolver

LduSolver::LduSolver(int nCells) : impl_(nullptr) {
    if (nCells < 0) {
        throw std::runtime_error("fvmcfd::LduSolver: nCells must be non-negative");
    }
    impl_ = new Impl(nCells);
}

LduSolver::~LduSolver() { delete impl_; }

void LduSolver::spmv(const LduMatrixView& A, const float* x, float* y) {
    impl_->validate(A);
    if (impl_->n <= 0) return;
    if (!x || !y) {
        throw std::runtime_error("fvmcfd::LduSolver::spmv: null vector pointer");
    }
    if (x == y) {
        // The gather kernel reads x while writing y; route through scratch when aliased.
        impl_->launch_spmv(A, x, impl_->tmp);
        impl_->launch_copy(y, impl_->tmp);
    } else {
        impl_->launch_spmv(A, x, y);
    }
}

LduSolveResult LduSolver::bicgstab(const LduMatrixView& A, float* x, const float* b,
                                   const LduSolverParams& p) {
    impl_->validate(A);
    if (impl_->n > 0 && (!x || !b)) {
        throw std::runtime_error("fvmcfd::LduSolver::bicgstab: null vector pointer");
    }
    return impl_->solve_bicgstab(A, x, b, p);
}

LduSolveResult LduSolver::pcg(const LduMatrixView& A, float* x, const float* b,
                              const LduSolverParams& p) {
    impl_->validate(A);
    if (impl_->n > 0 && (!x || !b)) {
        throw std::runtime_error("fvmcfd::LduSolver::pcg: null vector pointer");
    }
    return impl_->solve_pcg(A, x, b, p);
}

}  // namespace fvmcfd
