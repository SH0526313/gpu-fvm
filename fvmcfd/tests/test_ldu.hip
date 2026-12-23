// fvmcfd — GPU tests for the HIP LDU solver (src/ldu.hip).
// language: HIP/C++17, target: AMD Radeon RX 9060 XT (gfx1200), ROCm 7.2
//
// Test matrices are 1D chains of n cells: internal face f connects owner=f to neighbour=f+1.
//   diffusion (F=0)   : diag 2 interior / 3 at both ends, upper = lower = -1 (SPD, Dirichlet)
//   convection (F>0)  : diag = (D+F) + (D-F) interior, (D+F)+2D / (D-F)+2D ends,
//                       upper[f] = -(D+F), lower[f] = -(D-F)  (upwind, non-symmetric)
// Cell-face CSR includes one boundary face per end cell (index >= nIntFaces) that SpMV must skip,
// and each cell's face list is shuffled so the gather kernel cannot rely on face ordering.

#include "fvmcfd/ldu.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <utility>
#include <vector>

using fvmcfd::LduMatrixView;
using fvmcfd::LduSolveResult;
using fvmcfd::LduSolver;
using fvmcfd::LduSolverParams;

namespace {

constexpr double kPi = 3.14159265358979323846;
int g_failed = 0;

void verdict(bool pass, const char* name) {
    std::printf("%s  %s\n", pass ? "PASS" : "FAIL", name);
    if (!pass) ++g_failed;
}

void hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "FATAL HIP error (%s): %s\n", what, hipGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;

    DevBuf() = default;
    explicit DevBuf(size_t count) { alloc(count); }
    ~DevBuf() {
        if (p) (void)hipFree(p);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : p(o.p), n(o.n) {
        o.p = nullptr;
        o.n = 0;
    }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            if (p) (void)hipFree(p);
            p = o.p;
            n = o.n;
            o.p = nullptr;
            o.n = 0;
        }
        return *this;
    }

    void alloc(size_t count) {
        if (p) {
            (void)hipFree(p);
            p = nullptr;
        }
        n = count;
        if (count == 0) return;
        hip_ok(hipMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)), "hipMalloc");
    }

    void upload(const std::vector<T>& v) {
        if (v.empty()) return;
        hip_ok(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), "hipMemcpy H2D");
    }

    std::vector<T> download() const {
        std::vector<T> v(n);
        if (n) hip_ok(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost), "hipMemcpy D2H");
        return v;
    }
};

struct HostLdu {
    int n = 0;
    int nInt = 0;
    std::vector<int> cfStart;
    std::vector<int> cfFaces;
    std::vector<int> owner;
    std::vector<int> neighbour;
    std::vector<float> diag;
    std::vector<float> upper;
    std::vector<float> lower;
};

// D = 1 fixed; F = 0 gives the symmetric diffusion matrix, F > 0 the upwind convection form.
HostLdu build_chain(int n, double F, unsigned seed) {
    HostLdu H;
    H.n = n;
    H.nInt = n - 1;
    const double D = 1.0;
    const double dp = D + F;  // coefficient of the owner row from face f
    const double dm = D - F;  // coefficient of the neighbour row from face f

    H.owner.resize(static_cast<size_t>(n - 1));
    H.neighbour.resize(static_cast<size_t>(n - 1));
    H.upper.resize(static_cast<size_t>(n - 1));
    H.lower.resize(static_cast<size_t>(n - 1));
    std::vector<double> dg(static_cast<size_t>(n), 0.0);
    for (int f = 0; f < n - 1; ++f) {
        H.owner[static_cast<size_t>(f)] = f;
        H.neighbour[static_cast<size_t>(f)] = f + 1;
        H.upper[static_cast<size_t>(f)] = static_cast<float>(-dp);
        H.lower[static_cast<size_t>(f)] = static_cast<float>(-dm);
        dg[static_cast<size_t>(f)] += dp;
        dg[static_cast<size_t>(f + 1)] += dm;
    }
    dg[0] += 2.0 * D;                          // Dirichlet boundary half-cell (value 0)
    dg[static_cast<size_t>(n - 1)] += 2.0 * D; // Dirichlet boundary half-cell (value 0)
    H.diag.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) H.diag[static_cast<size_t>(i)] = static_cast<float>(dg[static_cast<size_t>(i)]);

    // Cell-face CSR: each internal face in both adjacent cells, one boundary face per end cell.
    std::vector<std::vector<int>> adj(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        if (i > 0) adj[static_cast<size_t>(i)].push_back(i - 1);
        if (i < n - 1) adj[static_cast<size_t>(i)].push_back(i);
    }
    adj[0].push_back(H.nInt);                          // left boundary face  (>= nIntFaces)
    adj[static_cast<size_t>(n - 1)].push_back(H.nInt + 1);  // right boundary face (>= nIntFaces)
    std::mt19937 rng(seed);
    for (auto& lst : adj) std::shuffle(lst.begin(), lst.end(), rng);

    H.cfStart.assign(static_cast<size_t>(n + 1), 0);
    for (int i = 0; i < n; ++i) {
        H.cfStart[static_cast<size_t>(i + 1)] =
            H.cfStart[static_cast<size_t>(i)] + static_cast<int>(adj[static_cast<size_t>(i)].size());
    }
    H.cfFaces.reserve(static_cast<size_t>(H.cfStart.back()));
    for (int i = 0; i < n; ++i) {
        for (int f : adj[static_cast<size_t>(i)]) H.cfFaces.push_back(f);
    }
    return H;
}

struct DeviceLdu {
    DevBuf<int> cfStart;
    DevBuf<int> cfFaces;
    DevBuf<int> owner;
    DevBuf<int> neighbour;
    DevBuf<float> diag;
    DevBuf<float> upper;
    DevBuf<float> lower;
    LduMatrixView view;

    explicit DeviceLdu(const HostLdu& H) {
        cfStart.alloc(H.cfStart.size());
        cfStart.upload(H.cfStart);
        cfFaces.alloc(H.cfFaces.size());
        cfFaces.upload(H.cfFaces);
        owner.alloc(H.owner.size());
        owner.upload(H.owner);
        neighbour.alloc(H.neighbour.size());
        neighbour.upload(H.neighbour);
        diag.alloc(H.diag.size());
        diag.upload(H.diag);
        upper.alloc(H.upper.size());
        upper.upload(H.upper);
        lower.alloc(H.lower.size());
        lower.upload(H.lower);

        view.nCells = H.n;
        view.nIntFaces = H.nInt;
        view.cfStart = cfStart.p;
        view.cfFaces = cfFaces.p;
        view.owner = owner.p;
        view.neighbour = neighbour.p;
        view.diag = diag.p;
        view.upper = upper.p;
        view.lower = lower.p;
    }
};

std::vector<double> host_matvec(const HostLdu& H, const std::vector<double>& x) {
    std::vector<double> y(static_cast<size_t>(H.n), 0.0);
    for (int i = 0; i < H.n; ++i) {
        double sum = static_cast<double>(H.diag[static_cast<size_t>(i)]) * x[static_cast<size_t>(i)];
        const int s = H.cfStart[static_cast<size_t>(i)];
        const int e = H.cfStart[static_cast<size_t>(i + 1)];
        for (int k = s; k < e; ++k) {
            const int f = H.cfFaces[static_cast<size_t>(k)];
            if (f >= 0 && f < H.nInt) {
                const int o = H.owner[static_cast<size_t>(f)];
                const int other = (o == i) ? H.neighbour[static_cast<size_t>(f)] : o;
                const double coef = (o == i) ? static_cast<double>(H.upper[static_cast<size_t>(f)])
                                             : static_cast<double>(H.lower[static_cast<size_t>(f)]);
                sum += coef * x[static_cast<size_t>(other)];
            }
        }
        y[static_cast<size_t>(i)] = sum;
    }
    return y;
}

double norm2(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

double relres_host(const HostLdu& H, const std::vector<float>& x, const std::vector<float>& b) {
    std::vector<double> xd(x.begin(), x.end());
    std::vector<double> ax = host_matvec(H, xd);
    std::vector<double> r(static_cast<size_t>(H.n));
    std::vector<double> bd(static_cast<size_t>(H.n));
    for (int i = 0; i < H.n; ++i) {
        r[static_cast<size_t>(i)] = static_cast<double>(b[static_cast<size_t>(i)]) - ax[static_cast<size_t>(i)];
        bd[static_cast<size_t>(i)] = static_cast<double>(b[static_cast<size_t>(i)]);
    }
    const double bn = norm2(bd);
    return bn > 0.0 ? norm2(r) / bn : norm2(r);
}

std::vector<double> dense_from_ldu(const HostLdu& H) {
    const int n = H.n;
    std::vector<double> M(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        M[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(i)] =
            static_cast<double>(H.diag[static_cast<size_t>(i)]);
        const int s = H.cfStart[static_cast<size_t>(i)];
        const int e = H.cfStart[static_cast<size_t>(i + 1)];
        for (int k = s; k < e; ++k) {
            const int f = H.cfFaces[static_cast<size_t>(k)];
            if (f >= 0 && f < H.nInt) {
                const int o = H.owner[static_cast<size_t>(f)];
                const int other = (o == i) ? H.neighbour[static_cast<size_t>(f)] : o;
                const double coef = (o == i) ? static_cast<double>(H.upper[static_cast<size_t>(f)])
                                             : static_cast<double>(H.lower[static_cast<size_t>(f)]);
                M[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(other)] += coef;
            }
        }
    }
    return M;
}

// Dense Gaussian elimination with partial pivoting (host reference, double).
std::vector<double> gauss_solve(std::vector<double> M, std::vector<double> rhs, int n) {
    for (int col = 0; col < n; ++col) {
        int piv = col;
        for (int r = col + 1; r < n; ++r) {
            if (std::fabs(M[static_cast<size_t>(r) * static_cast<size_t>(n) + static_cast<size_t>(col)]) >
                std::fabs(M[static_cast<size_t>(piv) * static_cast<size_t>(n) + static_cast<size_t>(col)])) {
                piv = r;
            }
        }
        const double pivot = M[static_cast<size_t>(piv) * static_cast<size_t>(n) + static_cast<size_t>(col)];
        if (std::fabs(pivot) < 1e-14) {
            std::fprintf(stderr, "dense reference: singular matrix\n");
            return {};
        }
        if (piv != col) {
            for (int c = 0; c < n; ++c) {
                std::swap(M[static_cast<size_t>(col) * static_cast<size_t>(n) + static_cast<size_t>(c)],
                          M[static_cast<size_t>(piv) * static_cast<size_t>(n) + static_cast<size_t>(c)]);
            }
            std::swap(rhs[static_cast<size_t>(col)], rhs[static_cast<size_t>(piv)]);
        }
        const double d = M[static_cast<size_t>(col) * static_cast<size_t>(n) + static_cast<size_t>(col)];
        for (int r = col + 1; r < n; ++r) {
            const double factor = M[static_cast<size_t>(r) * static_cast<size_t>(n) + static_cast<size_t>(col)] / d;
            if (factor == 0.0) continue;
            for (int c = col; c < n; ++c) {
                M[static_cast<size_t>(r) * static_cast<size_t>(n) + static_cast<size_t>(c)] -=
                    factor * M[static_cast<size_t>(col) * static_cast<size_t>(n) + static_cast<size_t>(c)];
            }
            rhs[static_cast<size_t>(r)] -= factor * rhs[static_cast<size_t>(col)];
        }
    }
    std::vector<double> x(static_cast<size_t>(n), 0.0);
    for (int r = n - 1; r >= 0; --r) {
        double s = rhs[static_cast<size_t>(r)];
        for (int c = r + 1; c < n; ++c) {
            s -= M[static_cast<size_t>(r) * static_cast<size_t>(n) + static_cast<size_t>(c)] *
                 x[static_cast<size_t>(c)];
        }
        x[static_cast<size_t>(r)] = s / M[static_cast<size_t>(r) * static_cast<size_t>(n) + static_cast<size_t>(r)];
    }
    return x;
}

double threshold_of(const LduSolverParams& p, double r0) {
    return std::max(p.tolerance, p.relTol * r0);
}

}  // namespace

int main() {
    hipDeviceProp_t prop;
    hip_ok(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties");
    std::printf("== fvmcfd test_ldu — device: %s (arch %s) ==\n", prop.name, prop.gcnArchName);

    // ------------------------------------------------------------------ SpMV vs host matvec
    {
        const int n = 5000;
        HostLdu H = build_chain(n, 0.5, 777);  // non-symmetric so upper and lower differ
        DeviceLdu D(H);
        LduSolver solver(n);
        std::mt19937 rng(2026);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> xh(static_cast<size_t>(n));
        for (auto& v : xh) v = dist(rng);
        std::vector<double> xd(xh.begin(), xh.end());
        std::vector<double> yd = host_matvec(H, xd);
        double maxy = 0.0;
        for (double v : yd) maxy = std::max(maxy, std::fabs(v));

        DevBuf<float> dx(static_cast<size_t>(n)), dy(static_cast<size_t>(n));
        dx.upload(xh);
        solver.spmv(D.view, dx.p, dy.p);
        hip_ok(hipDeviceSynchronize(), "sync spmv");
        std::vector<float> yg = dy.download();
        double maxdiff = 0.0;
        for (int i = 0; i < n; ++i) {
            maxdiff = std::max(maxdiff, std::fabs(static_cast<double>(yg[static_cast<size_t>(i)]) - yd[static_cast<size_t>(i)]));
        }
        std::printf("[spmv] n=%d max|y_gpu-y_host|=%.3e max|y|=%.3e\n", n, maxdiff, maxy);
        verdict(maxdiff <= 1e-5 * std::max(1.0, maxy), "spmv matches host matvec (shuffled cfFaces, boundary faces skipped)");

        DevBuf<float> din(static_cast<size_t>(n));
        din.upload(xh);
        solver.spmv(D.view, din.p, din.p);  // in-place aliasing
        std::vector<float> yin = din.download();
        double d2 = 0.0;
        for (int i = 0; i < n; ++i) {
            d2 = std::max(d2, std::fabs(static_cast<double>(yin[static_cast<size_t>(i)]) - yd[static_cast<size_t>(i)]));
        }
        verdict(d2 <= 1e-5 * std::max(1.0, maxy), "spmv in-place (x == y)");
    }

    // ------------------------------------------------------------------ PCG, 1D diffusion, n=5000
    {
        const int n = 5000;
        HostLdu H = build_chain(n, 0.0, 11);
        DeviceLdu D(H);
        LduSolver solver(n);
        std::vector<double> xt(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) xt[static_cast<size_t>(i)] = std::sin(2.0 * kPi * static_cast<double>(i) / static_cast<double>(n)) + 1.0;
        std::vector<double> bd = host_matvec(H, xt);
        std::vector<float> bh(static_cast<size_t>(n));
        double bn2 = 0.0;
        for (int i = 0; i < n; ++i) {
            bh[static_cast<size_t>(i)] = static_cast<float>(bd[static_cast<size_t>(i)]);
            bn2 += static_cast<double>(bh[static_cast<size_t>(i)]) * static_cast<double>(bh[static_cast<size_t>(i)]);
        }
        DevBuf<float> db(static_cast<size_t>(n)), dx(static_cast<size_t>(n));
        db.upload(bh);
        dx.upload(std::vector<float>(static_cast<size_t>(n), 0.0f));

        LduSolverParams prm;
        prm.maxIter = 30000;
        prm.tolerance = 1e-9;
        prm.relTol = 1e-9;
        LduSolveResult r = solver.pcg(D.view, dx.p, db.p, prm);
        std::vector<float> xg = dx.download();
        double maxerr = 0.0;
        for (int i = 0; i < n; ++i) {
            maxerr = std::max(maxerr, std::fabs(static_cast<double>(xg[static_cast<size_t>(i)]) - xt[static_cast<size_t>(i)]));
        }
        const double truerel = relres_host(H, xg, bh);
        const double thr = threshold_of(prm, r.initialResidual);
        const double bnorm = std::sqrt(bn2);
        std::printf("[pcg] n=%d it=%d initRes=%.6e (|b|=%.6e) finalRes=%.3e thr=%.3e converged=%d trueRelRes(host dbl)=%.3e maxErr=%.3e\n",
                    n, r.iterations, r.initialResidual, bnorm, r.finalResidual, thr, (int)r.converged, truerel, maxerr);
        verdict(std::fabs(r.initialResidual - bnorm) <= 1e-4 * bnorm, "pcg initialResidual == ||b - A x0||");
        verdict(r.converged && r.finalResidual <= thr && maxerr < 1e-4,
               "pcg converged, max|x - x_true| < 1e-4 (SPD tridiagonal, n=5000)");
    }

    // ------------------------------------------------------------------ BiCGStab, upwind convection-diffusion, n=5000
    {
        const int n = 5000;
        HostLdu H = build_chain(n, 0.5, 4242);
        DeviceLdu D(H);
        LduSolver solver(n);
        std::mt19937 rng(99);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        std::vector<double> xt(static_cast<size_t>(n));
        for (auto& v : xt) v = dist(rng);
        std::vector<double> bd = host_matvec(H, xt);
        std::vector<float> bh(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) bh[static_cast<size_t>(i)] = static_cast<float>(bd[static_cast<size_t>(i)]);
        DevBuf<float> db(static_cast<size_t>(n)), dx(static_cast<size_t>(n));
        db.upload(bh);
        dx.upload(std::vector<float>(static_cast<size_t>(n), 0.0f));

        LduSolverParams prm;
        prm.maxIter = 20000;
        prm.tolerance = 1e-9;
        prm.relTol = 5e-7;
        LduSolveResult r = solver.bicgstab(D.view, dx.p, db.p, prm);
        std::vector<float> xg = dx.download();
        const double truerel = relres_host(H, xg, bh);
        const double thr = threshold_of(prm, r.initialResidual);
        double maxerr = 0.0;
        for (int i = 0; i < n; ++i) {
            maxerr = std::max(maxerr, std::fabs(static_cast<double>(xg[static_cast<size_t>(i)]) - xt[static_cast<size_t>(i)]));
        }
        std::printf("[bicgstab] n=%d (D=1,F=0.5) it=%d initRes=%.6e finalRes=%.3e thr=%.3e converged=%d trueRelRes(host dbl)=%.3e maxErr=%.3e\n",
                    n, r.iterations, r.initialResidual, r.finalResidual, thr, (int)r.converged, truerel, maxerr);
        verdict(r.converged && r.finalResidual <= thr, "bicgstab converged (recursive + verified true residual)");
        verdict(truerel < 1e-6, "bicgstab true residual ||b-Ax||/||b|| < 1e-6 (n=5000)");
        verdict(maxerr < 1e-2, "bicgstab solution close to x_true (n=5000)");
    }

    // ------------------------------------------------------------------ BiCGStab, n=50 vs Gaussian elimination
    {
        const int n = 50;
        HostLdu H = build_chain(n, 0.5, 7);
        DeviceLdu D(H);
        LduSolver solver(n);
        std::vector<double> xt(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            xt[static_cast<size_t>(i)] = 1.0 + 0.5 * std::sin(0.37 * static_cast<double>(i)) -
                                         0.2 * std::cos(0.11 * static_cast<double>(i));
        }
        std::vector<double> bd = host_matvec(H, xt);
        std::vector<float> bh(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) bh[static_cast<size_t>(i)] = static_cast<float>(bd[static_cast<size_t>(i)]);
        std::vector<double> M = dense_from_ldu(H);
        std::vector<double> rhs(bh.begin(), bh.end());
        std::vector<double> xref = gauss_solve(M, rhs, n);
        if (xref.empty()) {
            verdict(false, "dense reference solve");
        } else {
            DevBuf<float> db(static_cast<size_t>(n)), dx(static_cast<size_t>(n));
            db.upload(bh);
            dx.upload(std::vector<float>(static_cast<size_t>(n), 0.0f));
            LduSolverParams prm;
            prm.maxIter = 2000;
            prm.tolerance = 1e-6;
            prm.relTol = 1e-6;
            LduSolveResult r = solver.bicgstab(D.view, dx.p, db.p, prm);
            std::vector<float> xg = dx.download();
            double maxdiff = 0.0;
            for (int i = 0; i < n; ++i) {
                maxdiff = std::max(maxdiff, std::fabs(static_cast<double>(xg[static_cast<size_t>(i)]) - xref[static_cast<size_t>(i)]));
            }
            const double truerel = relres_host(H, xg, bh);
            const double thr = threshold_of(prm, r.initialResidual);
            std::printf("[bicgstab] n=50 it=%d initRes=%.6e finalRes=%.3e thr=%.3e converged=%d trueRelRes(host dbl)=%.3e max|x_gpu-x_gauss|=%.3e\n",
                        r.iterations, r.initialResidual, r.finalResidual, thr, (int)r.converged, truerel, maxdiff);
            verdict(r.converged && r.finalResidual <= thr, "bicgstab n=50 converged");
            verdict(truerel < 1e-5 && maxdiff < 5e-4,
                   "bicgstab n=50 matches Gaussian elimination (host double reference)");
        }
    }

    // ------------------------------------------------------------------ small n=4, PCG vs direct
    {
        const int n = 4;
        HostLdu H = build_chain(n, 0.0, 3);  // SPD
        DeviceLdu D(H);
        LduSolver solver(n);
        std::vector<double> xt = {1.0, -2.0, 0.5, 3.0};
        std::vector<double> bd = host_matvec(H, xt);
        std::vector<float> bh(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) bh[static_cast<size_t>(i)] = static_cast<float>(bd[static_cast<size_t>(i)]);
        std::vector<double> xref = gauss_solve(dense_from_ldu(H), std::vector<double>(bh.begin(), bh.end()), n);
        DevBuf<float> db(static_cast<size_t>(n)), dx(static_cast<size_t>(n));
        db.upload(bh);
        dx.upload(std::vector<float>(static_cast<size_t>(n), 0.0f));
        LduSolverParams prm;
        prm.maxIter = 200;
        prm.tolerance = 1e-7;
        prm.relTol = 1e-7;
        LduSolveResult r = solver.pcg(D.view, dx.p, db.p, prm);
        std::vector<float> xg = dx.download();
        double maxdiff = 0.0;
        for (int i = 0; i < n; ++i) {
            maxdiff = std::max(maxdiff, std::fabs(static_cast<double>(xg[static_cast<size_t>(i)]) - xref[static_cast<size_t>(i)]));
        }
        std::printf("[pcg] n=4 it=%d initRes=%.3e finalRes=%.3e converged=%d max|x-x_gauss|=%.3e\n",
                    r.iterations, r.initialResidual, r.finalResidual, (int)r.converged, maxdiff);
        verdict(r.converged && maxdiff < 1e-5, "pcg n=4 SPD matches direct solve");
    }

    // ------------------------------------------------------------------ zero RHS (b = 0, x0 = 0)
    {
        const int n = 4;
        HostLdu H = build_chain(n, 0.5, 5);
        DeviceLdu D(H);
        LduSolver solver(n);
        std::vector<float> zero(static_cast<size_t>(n), 0.0f);
        DevBuf<float> db(static_cast<size_t>(n)), dx(static_cast<size_t>(n));
        db.upload(zero);
        LduSolverParams prm;
        prm.maxIter = 100;
        prm.tolerance = 1e-8;
        prm.relTol = 1e-6;

        dx.upload(zero);
        LduSolveResult rp = solver.pcg(D.view, dx.p, db.p, prm);
        std::vector<float> xp = dx.download();
        double xmaxp = 0.0;
        for (float v : xp) xmaxp = std::max(xmaxp, std::fabs(static_cast<double>(v)));
        std::printf("[zero-rhs] pcg      it=%d initRes=%.3e finalRes=%.3e converged=%d |x|=%.3e\n",
                    rp.iterations, rp.initialResidual, rp.finalResidual, (int)rp.converged, xmaxp);
        verdict(rp.converged && rp.iterations == 0 && rp.initialResidual == 0.0 &&
                    rp.finalResidual == 0.0 && xmaxp == 0.0,
                "pcg zero RHS returns immediately");

        dx.upload(zero);
        LduSolveResult rb = solver.bicgstab(D.view, dx.p, db.p, prm);
        std::vector<float> xb = dx.download();
        double xmaxb = 0.0;
        for (float v : xb) xmaxb = std::max(xmaxb, std::fabs(static_cast<double>(v)));
        std::printf("[zero-rhs] bicgstab it=%d initRes=%.3e finalRes=%.3e converged=%d |x|=%.3e\n",
                    rb.iterations, rb.initialResidual, rb.finalResidual, (int)rb.converged, xmaxb);
        verdict(rb.converged && rb.iterations == 0 && rb.initialResidual == 0.0 &&
                    rb.finalResidual == 0.0 && xmaxb == 0.0,
                "bicgstab zero RHS returns immediately");
    }

    // ------------------------------------------------------------------ workspace reuse across solves
    {
        const int n = 128;
        HostLdu H = build_chain(n, 0.5, 9);
        DeviceLdu D(H);
        LduSolver solver(n);
        std::vector<float> xt(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) xt[static_cast<size_t>(i)] = std::sin(0.3f * static_cast<float>(i));
        std::vector<double> bd = host_matvec(H, std::vector<double>(xt.begin(), xt.end()));
        std::vector<float> bh(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) bh[static_cast<size_t>(i)] = static_cast<float>(bd[static_cast<size_t>(i)]);
        DevBuf<float> db(static_cast<size_t>(n)), dx(static_cast<size_t>(n));
        db.upload(bh);
        LduSolverParams prm;
        prm.maxIter = 2000;
        prm.tolerance = 1e-6;
        prm.relTol = 1e-6;
        bool all_ok = true;
        double worst = 0.0;
        for (int rep = 0; rep < 3; ++rep) {
            std::vector<float> x0(static_cast<size_t>(n), 0.0f);
            if (rep > 0) {
                // warm start from a perturbed previous solution to exercise reuse with non-zero x0
                std::vector<float> warm = dx.download();
                for (auto& v : warm) v += 0.01f;
                x0 = warm;
            }
            dx.upload(x0);
            LduSolveResult r = solver.bicgstab(D.view, dx.p, db.p, prm);
            std::vector<float> xg = dx.download();
            const double rel = relres_host(H, xg, bh);
            worst = std::max(worst, rel);
            std::printf("[reuse] rep=%d it=%d finalRes=%.3e converged=%d trueRelRes=%.3e\n", rep,
                        r.iterations, r.finalResidual, (int)r.converged, rel);
            all_ok = all_ok && r.converged && rel < 1e-5;
        }
        std::printf("[reuse] n=%d 3 consecutive bicgstab solves worst trueRelRes=%.3e\n", n, worst);
        verdict(all_ok, "solver workspace reusable across solves (incl. warm start)");
    }

    std::printf("\n%s (%d failed)\n", g_failed == 0 ? "ALL TESTS PASSED" : "SOME TESTS FAILED", g_failed);
    return g_failed == 0 ? 0 : 1;
}
