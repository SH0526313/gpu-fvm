// fvmcfd --?GPU tests for the aggregation AMG solver (src/agmg.hip).
// language: HIP/C++17, target: AMD Radeon RX 9060 XT (gfx1200), ROCm 7.2
//
// Build (from fvmcfd):
//   hipcc --offload-arch=gfx1200 -O2 -std=c++17 -I include tests\test_agmg.hip src\agmg.hip ^
//         src\ldu.hip src\foam_io.cpp src\mesh_geom.cpp -o build\agmg\test_agmg.exe
// Run from fvmcfd (needs cases/U3_k020).
//
// Tests:
//   1. uniform 2x2x1 toy mesh vs dense Gaussian elimination (direct coarsest and forced MG)
//   2. uniform 8x8 grid, error vs host dense solution
//   3. Galerkin check: coarse operator (diag, aface) == P^T A P computed densely in double,
//      for every level of a 12x12 graded-coefficient grid, incl. symmetry
//   4. wide coefficient magnitudes (1e-4 .. 1e4): no NaN, converges
//   5. coarse operator is re-assembled per solve (A then 2A), warm-start reuse
//   6. real mesh cases/U3_k020 (18872 cells): cycles, wall time, accuracy vs Jacobi-PCG

#include "fvmcfd/agmg.hpp"
#include "fvmcfd/foam_io.hpp"
#include "fvmcfd/ldu.hpp"
#include "fvmcfd/mesh_geom.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

using fvmcfd::AgmgParams;
using fvmcfd::AgmgResult;
using fvmcfd::AgmgSolver;
using fvmcfd::FoamCase;
using fvmcfd::LduMatrixView;
using fvmcfd::LduSolveResult;
using fvmcfd::LduSolver;
using fvmcfd::LduSolverParams;
using fvmcfd::MeshGeom;
using fvmcfd::PolyMesh;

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
    explicit DevBuf(const std::vector<T>& v) {
        alloc(v.size());
        upload(v);
    }
    ~DevBuf() {
        if (p) (void)hipFree(p);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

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
        if (v.size() != n) alloc(v.size());
        if (!v.empty()) {
            hip_ok(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), "hipMemcpy H2D");
        }
    }
    std::vector<T> download() const {
        std::vector<T> v(n);
        if (n) hip_ok(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost), "hipMemcpy D2H");
        return v;
    }
};

// Host symmetric matrix: diag + one positive a per internal face (off-diagonal = -a).
struct HostSym {
    int n = 0;
    int nf = 0;
    std::vector<int> owner, neigh;
    std::vector<double> a;     // positive magnitudes
    std::vector<double> diag;  // float-cast copy is what lives on the device

    std::vector<double> matvec(const std::vector<double>& x) const {
        std::vector<double> y(static_cast<size_t>(n), 0.0);
        for (int i = 0; i < n; ++i) y[static_cast<size_t>(i)] = diag[static_cast<size_t>(i)] * x[static_cast<size_t>(i)];
        for (int f = 0; f < nf; ++f) {
            const int o = owner[static_cast<size_t>(f)];
            const int nb = neigh[static_cast<size_t>(f)];
            const double av = a[static_cast<size_t>(f)];
            y[static_cast<size_t>(o)] -= av * x[static_cast<size_t>(nb)];
            y[static_cast<size_t>(nb)] -= av * x[static_cast<size_t>(o)];
        }
        return y;
    }
    // float-rounded copy of diag/a (the operator actually solved on the device)
    std::vector<float> diag_f() const {
        std::vector<float> v(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = static_cast<float>(diag[static_cast<size_t>(i)]);
        return v;
    }
    std::vector<float> a_f() const {
        std::vector<float> v(static_cast<size_t>(nf));
        for (int f = 0; f < nf; ++f) v[static_cast<size_t>(f)] = static_cast<float>(a[static_cast<size_t>(f)]);
        return v;
    }
};

double norm2(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

// true relative residual ||b - A x|| / ||b|| using the float-rounded operator in double
double relres_host(const HostSym& M, const std::vector<float>& xf, const std::vector<float>& bf) {
    std::vector<float> df = M.diag_f();
    std::vector<float> af = M.a_f();
    std::vector<double> y(static_cast<size_t>(M.n), 0.0), r(static_cast<size_t>(M.n), 0.0), b(static_cast<size_t>(M.n), 0.0);
    for (int i = 0; i < M.n; ++i) {
        y[static_cast<size_t>(i)] = static_cast<double>(df[static_cast<size_t>(i)]) * static_cast<double>(xf[static_cast<size_t>(i)]);
        b[static_cast<size_t>(i)] = static_cast<double>(bf[static_cast<size_t>(i)]);
    }
    for (int f = 0; f < M.nf; ++f) {
        const int o = M.owner[static_cast<size_t>(f)];
        const int nb = M.neigh[static_cast<size_t>(f)];
        const double av = static_cast<double>(af[static_cast<size_t>(f)]);
        y[static_cast<size_t>(o)] -= av * static_cast<double>(xf[static_cast<size_t>(nb)]);
        y[static_cast<size_t>(nb)] -= av * static_cast<double>(xf[static_cast<size_t>(o)]);
    }
    for (int i = 0; i < M.n; ++i) r[static_cast<size_t>(i)] = b[static_cast<size_t>(i)] - y[static_cast<size_t>(i)];
    const double bn = norm2(b);
    return bn > 0.0 ? norm2(r) / bn : norm2(r);
}

std::vector<double> dense_from_sym(int n, const std::vector<float>& diag, const std::vector<float>& a,
                                   const std::vector<int>& owner, const std::vector<int>& neigh) {
    std::vector<double> D(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) D[static_cast<size_t>(i) * n + i] += static_cast<double>(diag[static_cast<size_t>(i)]);
    const int nf = static_cast<int>(owner.size());
    for (int f = 0; f < nf; ++f) {
        const int o = owner[static_cast<size_t>(f)];
        const int nb = neigh[static_cast<size_t>(f)];
        const double av = static_cast<double>(a[static_cast<size_t>(f)]);
        D[static_cast<size_t>(o) * n + nb] -= av;
        D[static_cast<size_t>(nb) * n + o] -= av;
    }
    return D;
}

// Dense Gaussian elimination with partial pivoting (host double reference).
std::vector<double> gauss_solve(std::vector<double> M, std::vector<double> rhs, int n) {
    for (int col = 0; col < n; ++col) {
        int piv = col;
        for (int r = col + 1; r < n; ++r) {
            if (std::fabs(M[static_cast<size_t>(r) * n + col]) > std::fabs(M[static_cast<size_t>(piv) * n + col])) piv = r;
        }
        const double pivot = M[static_cast<size_t>(piv) * n + col];
        if (std::fabs(pivot) < 1e-14) {
            std::fprintf(stderr, "dense reference: singular matrix\n");
            return {};
        }
        if (piv != col) {
            for (int c = 0; c < n; ++c) {
                std::swap(M[static_cast<size_t>(col) * n + c], M[static_cast<size_t>(piv) * n + c]);
            }
            std::swap(rhs[static_cast<size_t>(col)], rhs[static_cast<size_t>(piv)]);
        }
        const double d = M[static_cast<size_t>(col) * n + col];
        for (int r = col + 1; r < n; ++r) {
            const double factor = M[static_cast<size_t>(r) * n + col] / d;
            if (factor == 0.0) continue;
            for (int c = col; c < n; ++c) {
                M[static_cast<size_t>(r) * n + c] -= factor * M[static_cast<size_t>(col) * n + c];
            }
            rhs[static_cast<size_t>(r)] -= factor * rhs[static_cast<size_t>(col)];
        }
    }
    std::vector<double> x(static_cast<size_t>(n), 0.0);
    for (int r = n - 1; r >= 0; --r) {
        double s = rhs[static_cast<size_t>(r)];
        for (int c = r + 1; c < n; ++c) s -= M[static_cast<size_t>(r) * n + c] * x[static_cast<size_t>(c)];
        x[static_cast<size_t>(r)] = s / M[static_cast<size_t>(r) * n + r];
    }
    return x;
}

// Uniform rectangular grid on [0,1]^2 with Dirichlet (value 0) at the outer boundary.
// cf(u,v) is a positive face-conductivity multiplier; empty => 1.
HostSym build_grid(int nx, int ny, const std::function<double(double, double)>& cf) {
    const double hx = 1.0 / nx;
    const double hy = 1.0 / ny;
    HostSym M;
    M.n = nx * ny;
    M.diag.assign(static_cast<size_t>(M.n), 0.0);
    auto coef = [&](double u, double v) { return cf ? cf(u, v) : 1.0; };
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i + 1 < nx; ++i) {
            const int o = j * nx + i;
            const int nb = o + 1;
            const double a = coef((i + 1) * hx, (j + 0.5) * hy) * (hy / hx);
            M.owner.push_back(o);
            M.neigh.push_back(nb);
            M.a.push_back(a);
            M.diag[static_cast<size_t>(o)] += a;
            M.diag[static_cast<size_t>(nb)] += a;
        }
    }
    for (int j = 0; j + 1 < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int o = j * nx + i;
            const int nb = o + nx;
            const double a = coef((i + 0.5) * hx, (j + 1) * hy) * (hx / hy);
            M.owner.push_back(o);
            M.neigh.push_back(nb);
            M.a.push_back(a);
            M.diag[static_cast<size_t>(o)] += a;
            M.diag[static_cast<size_t>(nb)] += a;
        }
    }
    for (int j = 0; j < ny; ++j) {
        const double al = coef(0.0, (j + 0.5) * hy) * (hy / hx);
        const double ar = coef(1.0, (j + 0.5) * hy) * (hy / hx);
        M.diag[static_cast<size_t>(j * nx)] += 2.0 * al;
        M.diag[static_cast<size_t>(j * nx + nx - 1)] += 2.0 * ar;
    }
    for (int i = 0; i < nx; ++i) {
        const double ab = coef((i + 0.5) * hx, 0.0) * (hx / hy);
        const double at = coef((i + 0.5) * hx, 1.0) * (hx / hy);
        M.diag[static_cast<size_t>(i)] += 2.0 * ab;
        M.diag[static_cast<size_t>((ny - 1) * nx + i)] += 2.0 * at;
    }
    M.nf = static_cast<int>(M.owner.size());
    return M;
}

std::vector<double> smooth_x_grid(int nx, int ny, double wave) {
    std::vector<double> x(static_cast<size_t>(nx * ny));
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const double u = (i + 0.5) / nx;
            const double v = (j + 0.5) / ny;
            x[static_cast<size_t>(j * nx + i)] = std::sin(wave * kPi * u + 0.3) * std::cos(wave * kPi * v) + 0.4 * u - 0.2;
        }
    }
    return x;
}

// bf = float(A_float * x_true) computed in double
std::vector<float> rhs_from_x(const HostSym& M, const std::vector<double>& xt) {
    std::vector<float> df = M.diag_f();
    std::vector<float> af = M.a_f();
    std::vector<double> y(static_cast<size_t>(M.n), 0.0);
    for (int i = 0; i < M.n; ++i) y[static_cast<size_t>(i)] = static_cast<double>(df[static_cast<size_t>(i)]) * xt[static_cast<size_t>(i)];
    for (int f = 0; f < M.nf; ++f) {
        const int o = M.owner[static_cast<size_t>(f)];
        const int nb = M.neigh[static_cast<size_t>(f)];
        const double av = static_cast<double>(af[static_cast<size_t>(f)]);
        y[static_cast<size_t>(o)] -= av * xt[static_cast<size_t>(nb)];
        y[static_cast<size_t>(nb)] -= av * xt[static_cast<size_t>(o)];
    }
    std::vector<float> b(static_cast<size_t>(M.n));
    for (int i = 0; i < M.n; ++i) b[static_cast<size_t>(i)] = static_cast<float>(y[static_cast<size_t>(i)]);
    return b;
}

struct Timed {
    double ms = 0.0;
};

template <typename F>
auto timed(F&& f, Timed& t) -> decltype(f()) {
    hipEvent_t e0, e1;
    hip_ok(hipEventCreate(&e0), "hipEventCreate");
    hip_ok(hipEventCreate(&e1), "hipEventCreate");
    hip_ok(hipEventRecord(e0, 0), "hipEventRecord");
    auto res = f();
    hip_ok(hipEventRecord(e1, 0), "hipEventRecord");
    hip_ok(hipEventSynchronize(e1), "hipEventSynchronize");
    float ms = 0.0f;
    hip_ok(hipEventElapsedTime(&ms, e0, e1), "hipEventElapsedTime");
    t.ms = static_cast<double>(ms);
    hip_ok(hipEventDestroy(e0), "hipEventDestroy");
    hip_ok(hipEventDestroy(e1), "hipEventDestroy");
    return res;
}

// Solve M x = b on device with the MG solver (zero initial guess).
AgmgResult run_agmg(AgmgSolver& solver, const HostSym& M, const std::vector<float>& bf,
                    const AgmgParams& prm, std::vector<float>& xout) {
    DevBuf<float> d_diag(M.diag_f()), d_a(M.a_f()), d_b(bf), d_x(static_cast<size_t>(M.n));
    std::vector<float> zero(static_cast<size_t>(M.n), 0.0f);
    d_x.upload(zero);
    AgmgResult r = solver.solve(d_x.p, d_b.p, d_diag.p, d_a.p, prm);
    hip_ok(hipDeviceSynchronize(), "sync agmg");
    xout = d_x.download();
    return r;
}

int count_nan(const std::vector<float>& v) {
    int c = 0;
    for (float x : v) if (!std::isfinite(x)) ++c;
    return c;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

}  // namespace

static int run_all() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    hipDeviceProp_t prop;
    hip_ok(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties");
    std::printf("== fvmcfd test_agmg --?device: %s (arch %s) ==\n", prop.name, prop.gcnArchName);

    // ------------------------------------------------------------------ 1. 2x2x1 toy
    {
        HostSym M;
        M.n = 4;
        M.owner = {0, 2, 0, 1};
        M.neigh = {1, 3, 2, 3};
        M.a = {1.0, 1.0, 1.0, 1.0};
        M.diag = {3.0, 3.0, 3.0, 3.0};  // 2 internal faces + 1 Dirichlet
        M.nf = 4;
        const std::vector<double> xt = {1.0, -2.0, 0.5, 3.0};
        const std::vector<float> bf = [&] {
            // b = A * xt with the float-rounded operator
            std::vector<double> xd(xt);
            std::vector<float> b(4);
            const std::vector<float> df = M.diag_f(), af = M.a_f();
            std::vector<double> y(4, 0.0);
            for (int i = 0; i < 4; ++i) y[static_cast<size_t>(i)] = static_cast<double>(df[static_cast<size_t>(i)]) * xd[static_cast<size_t>(i)];
            for (int f = 0; f < 4; ++f) {
                y[static_cast<size_t>(M.owner[static_cast<size_t>(f)])] -= static_cast<double>(af[static_cast<size_t>(f)]) * xd[static_cast<size_t>(M.neigh[static_cast<size_t>(f)])];
                y[static_cast<size_t>(M.neigh[static_cast<size_t>(f)])] -= static_cast<double>(af[static_cast<size_t>(f)]) * xd[static_cast<size_t>(M.owner[static_cast<size_t>(f)])];
            }
            for (int i = 0; i < 4; ++i) b[static_cast<size_t>(i)] = static_cast<float>(y[static_cast<size_t>(i)]);
            return b;
        }();
        const std::vector<double> bd(bf.begin(), bf.end());
        const std::vector<double> xref = gauss_solve(dense_from_sym(M.n, M.diag_f(), M.a_f(), M.owner, M.neigh), bd, M.n);

        for (int cmax : {32, 2}) {
            AgmgParams prm;
            prm.maxCycles = 100;
            prm.tolerance = 1e-8;
            prm.relTol = 1e-6;
            prm.coarseMaxCells = cmax;
            AgmgSolver solver(M.n, M.nf, M.owner.data(), M.neigh.data());
            std::vector<float> xg;
            AgmgResult r = run_agmg(solver, M, bf, prm, xg);
            std::vector<double> xd(xg.begin(), xg.end());
            const double err = max_abs_diff(xd, xref);
            const double rr = relres_host(M, xg, bf);
            std::printf("[toy2x2] coarseMax=%d levels=%d cells(coarse)=%d cycles=%d init=%.3e final=%.3e converged=%d hostRelRes=%.3e maxErr=%.3e\n",
                        cmax, solver.numLevels(), solver.numLevels() > 1 ? solver.levelCells(1) : solver.levelCells(0),
                        r.cycles, r.initialResidual, r.finalResidual, (int)r.converged, rr, err);
            verdict(r.converged && rr < 1e-6 && err < 1e-5, "toy 2x2x1: converged, matches dense solve");
            if (cmax == 2) verdict(solver.numLevels() == 2 && solver.levelCells(1) == 2, "toy 2x2x1 with coarseMaxCells=2: 4 -> 2 hierarchy");
        }
    }

    // ------------------------------------------------------------------ 2. 8x8 uniform grid vs dense
    {
        HostSym M = build_grid(8, 8, nullptr);
        const std::vector<double> xt = smooth_x_grid(8, 8, 2.0);
        const std::vector<float> bf = rhs_from_x(M, xt);
        const std::vector<double> bd(bf.begin(), bf.end());
        const std::vector<double> xref = gauss_solve(dense_from_sym(M.n, M.diag_f(), M.a_f(), M.owner, M.neigh), bd, M.n);
        AgmgParams prm;
        prm.maxCycles = 100;
        prm.tolerance = 1e-9;
        prm.relTol = 1e-7;
        prm.coarseMaxCells = 8;
        AgmgSolver solver(M.n, M.nf, M.owner.data(), M.neigh.data());
        std::vector<float> xg;
        AgmgResult r = run_agmg(solver, M, bf, prm, xg);
        std::vector<double> xd(xg.begin(), xg.end());
        const double err = max_abs_diff(xd, xref);
        const double rr = relres_host(M, xg, bf);
        std::printf("[grid8x8] levels=%d sizes=", solver.numLevels());
        for (int l = 0; l < solver.numLevels(); ++l) std::printf("%s%d", l ? "->" : "", solver.levelCells(l));
        std::printf(" cycles=%d init=%.3e final=%.3e converged=%d hostRelRes=%.3e maxErr=%.3e\n", r.cycles,
                    r.initialResidual, r.finalResidual, (int)r.converged, rr, err);
        verdict(r.converged && rr < 1e-5 && err < 1e-3, "8x8 uniform grid: converged, matches dense reference");
    }

    // ------------------------------------------------------------------ 3. Galerkin check P^T A P on every level
    {
        auto cf = [](double u, double v) {
            // strictly positive: 2.0 - (0.8 + 0.5 + 0.3) = 0.4 at the worst point
            return 2.0 + 0.8 * std::sin(5.0 * u + 1.3 * v) + 0.5 * std::cos(9.0 * v) + 0.3 * std::sin(17.0 * u * v);
        };
        HostSym M = build_grid(12, 12, cf);
        const std::vector<double> xt = smooth_x_grid(12, 12, 3.0);
        const std::vector<float> bf = rhs_from_x(M, xt);
        AgmgParams prm;
        prm.maxCycles = 200;
        prm.tolerance = 1e-9;
        prm.relTol = 1e-6;
        prm.coarseMaxCells = 3;
        prm.verbose = std::getenv("AGMG_VERBOSE") ? 1 : 0;
        AgmgSolver solver(M.n, M.nf, M.owner.data(), M.neigh.data());
        std::vector<float> xg;
        AgmgResult r = run_agmg(solver, M, bf, prm, xg);
        const int nl = solver.numLevels();
        std::printf("[galerkin] 12x12 graded grid: levels=%d sizes=", nl);
        for (int l = 0; l < nl; ++l) std::printf("%s%d", l ? "->" : "", solver.levelCells(l));
        std::printf(" cycles=%d converged=%d hostRelRes=%.3e\n", r.cycles, (int)r.converged, relres_host(M, xg, bf));
        verdict(r.converged, "12x12 graded grid solve converged");

        bool all_ok = true;
        double worst = 0.0;
        bool sym_ok = true;
        for (int l = 0; l + 1 < nl; ++l) {
            std::vector<float> df, af, dc, ac;
            std::vector<int> of, nf2, oc, nc2, agg;
            // level 0 operator = the caller's device arrays, which run_agmg has already freed;
            // the float-rounded host copy is identical to what was solved on the device.
            if (l == 0) {
                df = M.diag_f();
                af = M.a_f();
            } else {
                solver.copyLevelOperator(l, df, af);
            }
            solver.copyLevelTopology(l, of, nf2);
            solver.copyAggregateMap(l, agg);
            solver.copyLevelOperator(l + 1, dc, ac);
            solver.copyLevelTopology(l + 1, oc, nc2);
            const int n = solver.levelCells(l);
            const int m = solver.levelCells(l + 1);
            // dense A_l (n x n) and P (n x m), R = P^T
            std::vector<double> A = dense_from_sym(n, df, af, of, nf2);
            std::vector<double> P(static_cast<size_t>(n) * m, 0.0);
            for (int i = 0; i < n; ++i) P[static_cast<size_t>(i) * m + agg[static_cast<size_t>(i)]] = 1.0;
            // AP = A * P
            std::vector<double> AP(static_cast<size_t>(n) * m, 0.0);
            for (int i = 0; i < n; ++i) {
                for (int k = 0; k < n; ++k) {
                    const double aik = A[static_cast<size_t>(i) * n + k];
                    if (aik == 0.0) continue;
                    for (int J = 0; J < m; ++J) AP[static_cast<size_t>(i) * m + J] += aik * P[static_cast<size_t>(k) * m + J];
                }
            }
            // RAP = P^T * AP
            std::vector<double> RAP(static_cast<size_t>(m) * m, 0.0);
            for (int I = 0; I < m; ++I) {
                for (int i = 0; i < n; ++i) {
                    const double pi = P[static_cast<size_t>(i) * m + I];
                    if (pi == 0.0) continue;
                    for (int J = 0; J < m; ++J) RAP[static_cast<size_t>(I) * m + J] += pi * AP[static_cast<size_t>(i) * m + J];
                }
            }
            // device coarse operator assembled from level l+1 (diag, aface, topology)
            const std::vector<double> C = dense_from_sym(m, dc, ac, oc, nc2);
            double maxc = 0.0, maxd = 0.0, maxs = 0.0;
            for (int I = 0; I < m; ++I) {
                for (int J = 0; J < m; ++J) {
                    const double c = C[static_cast<size_t>(I) * m + J];
                    const double ref = RAP[static_cast<size_t>(I) * m + J];
                    maxc = std::max(maxc, std::fabs(ref));
                    maxd = std::max(maxd, std::fabs(c - ref));
                }
            }
            for (int I = 0; I < m; ++I) {
                for (int J = 0; J < m; ++J) {
                    maxs = std::max(maxs, std::fabs(C[static_cast<size_t>(I) * m + J] - C[static_cast<size_t>(J) * m + I]));
                }
            }
            const double reld = maxd / std::max(1.0, maxc);
            worst = std::max(worst, reld);
            const bool ok = reld < 1e-5;
            const bool sym = maxs <= 1e-5 * std::max(1.0, maxc);
            all_ok = all_ok && ok && sym;
            sym_ok = sym_ok && sym;
            std::printf("  level %d->%d (n=%d -> %d): max|A_c - P^T A P|=%.3e rel=%.3e max|sym|=%.3e %s\n", l, l + 1, n, m,
                        maxd, reld, maxs, ok ? "OK" : "MISMATCH");
        }
        verdict(all_ok, "Galerkin coarse operators on every level match dense P^T A P");
        verdict(sym_ok, "Galerkin coarse operators are symmetric");
        std::printf("  worst relative Galerkin mismatch = %.3e\n", worst);
    }

    // ------------------------------------------------------------------ 4. wide coefficient magnitudes
    {
        auto cf = [](double u, double v) {
            // 10^-4 .. 10^4, smooth plus a sharp internal jump
            const double e = 4.0 * (2.0 * u - 1.0) * std::cos(1.5 * kPi * v);
            const double jump = (u > 0.55 && v < 0.6) ? 10.0 : 1.0;
            return std::pow(10.0, e) * jump;
        };
        HostSym M = build_grid(24, 24, cf);
        double amin = 1e300, amax = 0.0;
        for (double a : M.a) {
            amin = std::min(amin, a);
            amax = std::max(amax, a);
        }
        const std::vector<double> xt = smooth_x_grid(24, 24, 2.0);
        const std::vector<float> bf = rhs_from_x(M, xt);
        AgmgParams prm;
        prm.maxCycles = 200;
        prm.tolerance = 1e-12;
        prm.relTol = 1e-4;
        prm.coarseMaxCells = 32;
        AgmgSolver solver(M.n, M.nf, M.owner.data(), M.neigh.data());
        std::vector<float> xg;
        AgmgResult r = run_agmg(solver, M, bf, prm, xg);
        const int bad = count_nan(xg);
        const double rr = relres_host(M, xg, bf);
        std::printf("[wide-range] 24x24 aface in [%.3e, %.3e] (ratio %.1e): levels=%d cycles=%d init=%.3e final=%.3e converged=%d hostRelRes=%.3e NaNs=%d\n",
                    amin, amax, amax / amin, solver.numLevels(), r.cycles, r.initialResidual, r.finalResidual,
                    (int)r.converged, rr, bad);
        verdict(bad == 0 && std::isfinite(r.finalResidual), "wide coefficient range: no NaN/Inf");
        verdict(r.converged && rr < 1e-4, "wide coefficient range: converged to relTol 1e-4");
    }

    // ------------------------------------------------------------------ 5. per-solve coarse re-assembly + warm start
    {
        HostSym M = build_grid(16, 16, nullptr);
        const std::vector<double> xt = smooth_x_grid(16, 16, 2.0);
        const std::vector<float> bf = rhs_from_x(M, xt);
        AgmgParams prm;
        prm.maxCycles = 100;
        prm.tolerance = 1e-8;
        prm.relTol = 1e-6;
        prm.coarseMaxCells = 8;
        AgmgSolver solver(M.n, M.nf, M.owner.data(), M.neigh.data());
        std::vector<float> x1;
        AgmgResult r1 = run_agmg(solver, M, bf, prm, x1);
        std::vector<float> d1, a1;
        solver.copyLevelOperator(1, d1, a1);

        // scale the whole matrix by 2 (diag and aface) and solve again with the same solver
        HostSym M2 = M;
        for (auto& v : M2.a) v *= 2.0;
        for (auto& v : M2.diag) v *= 2.0;
        const std::vector<float> bf2 = rhs_from_x(M2, xt);
        std::vector<float> x2;
        AgmgResult r2 = run_agmg(solver, M2, bf2, prm, x2);
        std::vector<float> d2, a2;
        solver.copyLevelOperator(1, d2, a2);
        double rel = 0.0;
        for (size_t i = 0; i < d1.size(); ++i) {
            const double expect = 2.0 * static_cast<double>(d1[i]);
            rel = std::max(rel, std::fabs(static_cast<double>(d2[i]) - expect) / std::max(1e-30, std::fabs(expect)));
        }
        std::printf("[reassembly] A: cycles=%d hostRelRes=%.3e | 2A: cycles=%d hostRelRes=%.3e | level-1 diag(2A)/(2*diag(A)) maxRelDiff=%.3e\n",
                    r1.cycles, relres_host(M, x1, bf), r2.cycles, relres_host(M2, x2, bf2), rel);
        verdict(r1.converged && r2.converged && rel < 1e-5,
                "coarse operator re-assembled per solve (A then 2A) and converges both");

        // warm start: second solve of A from a perturbed previous solution
        DevBuf<float> d_diag(M.diag_f()), d_a(M.a_f()), d_b(bf), d_x(static_cast<size_t>(M.n));
        std::vector<float> warm = x1;
        for (size_t i = 0; i < warm.size(); ++i) warm[i] += 0.25f * ((i % 3 == 0) ? 1.0f : -1.0f);
        d_x.upload(warm);
        AgmgResult r3 = solver.solve(d_x.p, d_b.p, d_diag.p, d_a.p, prm);
        hip_ok(hipDeviceSynchronize(), "sync warm");
        std::vector<float> x3 = d_x.download();
        const double rr3 = relres_host(M, x3, bf);
        std::printf("[warm-start] cycles=%d init=%.3e final=%.3e converged=%d hostRelRes=%.3e\n", r3.cycles,
                    r3.initialResidual, r3.finalResidual, (int)r3.converged, rr3);
        verdict(r3.converged && rr3 < 1e-5, "warm start from perturbed solution converges, workspace reused");
    }

    // ------------------------------------------------------------------ 6. real mesh U3_k020
    {
        FoamCase fc;
        bool loaded = true;
        try {
            fc = fvmcfd::readFoamCase("cases/U3_k020", "0");
        } catch (const std::exception& e) {
            std::printf("FAIL  cannot read cases/U3_k020: %s\n", e.what());
            ++g_failed;
            loaded = false;
        }
        if (loaded) {
            const PolyMesh& mesh = fc.mesh;
            const MeshGeom geom = fvmcfd::computeMeshGeom(mesh);
            const int n = mesh.nCells;
            const int nInt = mesh.nInternalFaces;
            std::printf("[real] U3_k020: nCells=%d nFaces=%d nInternalFaces=%d patches=%zu\n", n, mesh.nFaces,
                        nInt, mesh.patches.size());
            HostSym M;
            M.n = n;
            M.nf = nInt;
            M.owner.assign(mesh.owner.begin(), mesh.owner.begin() + nInt);
            M.neigh.assign(mesh.neighbour.begin(), mesh.neighbour.begin() + nInt);
            M.a.resize(static_cast<size_t>(nInt));
            M.diag.assign(static_cast<size_t>(n), 0.0);
            for (int f = 0; f < nInt; ++f) {
                const double a = geom.magSf[static_cast<size_t>(f)] * geom.delta[static_cast<size_t>(f)];
                M.a[static_cast<size_t>(f)] = a;
                M.diag[static_cast<size_t>(M.owner[static_cast<size_t>(f)])] += a;
                M.diag[static_cast<size_t>(M.neigh[static_cast<size_t>(f)])] += a;
            }
            // Dirichlet-like boundary contribution on every non-empty patch (walls, farfield, ...)
            for (const auto& patch : mesh.patches) {
                if (patch.type == "empty") continue;
                for (int k = 0; k < patch.nFaces; ++k) {
                    const int f = patch.startFace + k;
                    const double a = geom.magSf[static_cast<size_t>(f)] * geom.delta[static_cast<size_t>(f)];
                    M.diag[static_cast<size_t>(mesh.owner[static_cast<size_t>(f)])] += a;
                }
            }
            double dmin = 1e300, dmax = 0.0, amin = 1e300, amax = 0.0;
            for (double d : M.diag) {
                dmin = std::min(dmin, d);
                dmax = std::max(dmax, d);
            }
            for (double a : M.a) {
                amin = std::min(amin, a);
                amax = std::max(amax, a);
            }

            // smooth field evaluated at cell centres (normalised bounding box)
            double xmin = 1e300, xmax = -1e300, ymin = 1e300, ymax = -1e300;
            for (int i = 0; i < n; ++i) {
                xmin = std::min(xmin, geom.cellCentre[static_cast<size_t>(i)].x);
                xmax = std::max(xmax, geom.cellCentre[static_cast<size_t>(i)].x);
                ymin = std::min(ymin, geom.cellCentre[static_cast<size_t>(i)].y);
                ymax = std::max(ymax, geom.cellCentre[static_cast<size_t>(i)].y);
            }
            std::vector<double> xt(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) {
                const double u = (geom.cellCentre[static_cast<size_t>(i)].x - xmin) / (xmax - xmin);
                const double v = (geom.cellCentre[static_cast<size_t>(i)].y - ymin) / (ymax - ymin);
                xt[static_cast<size_t>(i)] = std::sin(2.0 * kPi * u + 0.3) * std::cos(1.5 * kPi * v) + 0.4 * u - 0.2 * v;
            }
            const std::vector<float> bf = rhs_from_x(M, xt);
            double bnorm = 0.0;
            for (float b : bf) bnorm += static_cast<double>(b) * static_cast<double>(b);
            bnorm = std::sqrt(bnorm);
            std::printf("[real] aface in [%.3e, %.3e], diag in [%.3e, %.3e], ||b||=%.4e\n", amin, amax, dmin, dmax, bnorm);

            // ---- AGMG (MG-preconditioned PCG)
            AgmgParams prm;
            prm.maxCycles = 50;
            prm.tolerance = 1e-7;
            prm.relTol = 1e-5;
            prm.preSweeps = 2;
            prm.postSweeps = 2;
            prm.omega = 0.6f;
            prm.coarseMaxCells = 32;
            prm.verbose = 0;
            AgmgSolver solver(n, nInt, M.owner.data(), M.neigh.data());
            DevBuf<float> d_diag(M.diag_f()), d_a(M.a_f()), d_b(bf), d_x(static_cast<size_t>(n));
            std::vector<float> zero(static_cast<size_t>(n), 0.0f);
            d_x.upload(zero);
            AgmgResult warmup = solver.solve(d_x.p, d_b.p, d_diag.p, d_a.p, prm);
            hip_ok(hipDeviceSynchronize(), "sync warmup");
            std::printf("[real] hierarchy: levels=%d sizes=", solver.numLevels());
            for (int l = 0; l < solver.numLevels(); ++l) std::printf("%s%d", l ? "->" : "", solver.levelCells(l));
            std::printf("\n");

            d_x.upload(zero);
            Timed tmg;
            AgmgResult rmg = timed([&] { return solver.solve(d_x.p, d_b.p, d_diag.p, d_a.p, prm); }, tmg);
            hip_ok(hipDeviceSynchronize(), "sync agmg");
            std::vector<float> xmg = d_x.download();
            const double rr_mg = relres_host(M, xmg, bf);
            std::vector<double> xmgd(xmg.begin(), xmg.end());
            double e2 = 0.0, xt2 = 0.0, einf = 0.0;
            for (int i = 0; i < n; ++i) {
                const double d = xmgd[static_cast<size_t>(i)] - xt[static_cast<size_t>(i)];
                e2 += d * d;
                xt2 += xt[static_cast<size_t>(i)] * xt[static_cast<size_t>(i)];
                einf = std::max(einf, std::fabs(d));
            }
            std::printf("[real][AGMG] cycles=%d init=%.4e final=%.4e converged=%d hostRelRes=%.4e relL2err=%.3e maxAbsErr=%.3e time=%.3f ms\n",
                        rmg.cycles, rmg.initialResidual, rmg.finalResidual, (int)rmg.converged, rr_mg,
                        std::sqrt(e2 / xt2), einf, tmg.ms);
            verdict(rmg.converged && rr_mg < 2e-5 && count_nan(xmg) == 0,
                    "U3_k020: AGMG converged to relTol 1e-5 (host true residual), finite solution");
            verdict(std::fabs(rmg.finalResidual - rr_mg * bnorm) <= 2e-3 * std::max(rr_mg * bnorm, 1e-30),
                    "U3_k020: reported finalResidual matches host true residual norm");
            if (warmup.cycles != rmg.cycles || std::fabs(warmup.finalResidual - rmg.finalResidual) > 1e-12) {
                std::printf("[real][AGMG] warm-up cycles=%d final=%.4e (deterministic re-run: cycles=%d final=%.4e)\n",
                            warmup.cycles, warmup.finalResidual, rmg.cycles, rmg.finalResidual);
            }

            // ---- Jacobi-preconditioned PCG baseline (existing LduSolver)
            DevBuf<int> d_owner(mesh.owner.size()), d_neigh(mesh.neighbour.size()),
                d_cfStart(geom.cfStart.size()), d_cfFaces(geom.cfFaces.size());
            d_owner.upload(mesh.owner);
            d_neigh.upload(mesh.neighbour);
            d_cfStart.upload(geom.cfStart);
            d_cfFaces.upload(geom.cfFaces);
            std::vector<float> nega(static_cast<size_t>(nInt));
            for (int f = 0; f < nInt; ++f) nega[static_cast<size_t>(f)] = -static_cast<float>(M.a[static_cast<size_t>(f)]);
            DevBuf<float> d_nega(nega), d_xl(static_cast<size_t>(n));
            LduMatrixView view;
            view.nCells = n;
            view.nIntFaces = nInt;
            view.cfStart = d_cfStart.p;
            view.cfFaces = d_cfFaces.p;
            view.owner = d_owner.p;
            view.neighbour = d_neigh.p;
            view.diag = d_diag.p;
            view.upper = d_nega.p;
            view.lower = d_nega.p;
            LduSolver ldu(n);
            LduSolverParams lp;
            lp.maxIter = 20000;
            lp.tolerance = 1e-7;
            lp.relTol = 1e-5;
            d_xl.upload(zero);
            LduSolverParams lwarm = lp;
            lwarm.maxIter = 20;
            (void)ldu.pcg(view, d_xl.p, d_b.p, lwarm);  // warm device
            d_xl.upload(zero);
            Timed tpcg;
            LduSolveResult rpcg = timed([&] { return ldu.pcg(view, d_xl.p, d_b.p, lp); }, tpcg);
            hip_ok(hipDeviceSynchronize(), "sync jacobi pcg");
            std::vector<float> xpcg = d_xl.download();
            const double rr_pcg = relres_host(M, xpcg, bf);
            std::vector<double> xpcgd(xpcg.begin(), xpcg.end());
            double e2p = 0.0;
            for (int i = 0; i < n; ++i) {
                const double d = xpcgd[static_cast<size_t>(i)] - xt[static_cast<size_t>(i)];
                e2p += d * d;
            }
            std::printf("[real][Jacobi-PCG] iterations=%d init=%.4e final=%.4e converged=%d hostRelRes=%.4e relL2err=%.3e time=%.3f ms\n",
                        rpcg.iterations, rpcg.initialResidual, rpcg.finalResidual, (int)rpcg.converged, rr_pcg,
                        std::sqrt(e2p / xt2), tpcg.ms);
            std::printf("[real][speedup] grid-size ratio n=18872: cycles %d vs %d (%.1fx fewer iterations), time %.3f ms vs %.3f ms (%.2fx)\n",
                        rmg.cycles, rpcg.iterations,
                        rpcg.iterations > 0 ? static_cast<double>(rpcg.iterations) / std::max(1, rmg.cycles) : 0.0,
                        tmg.ms, tpcg.ms, tmg.ms > 0.0 ? tpcg.ms / tmg.ms : 0.0);
            verdict(rr_pcg < 2e-4, "U3_k020: Jacobi-PCG baseline converged (host true residual)");

            // second AGMG solve with a random-ish RHS (no smoothness), to show it is not tuned to one field
            std::vector<float> brand(static_cast<size_t>(n));
            unsigned s = 123456789u;
            for (int i = 0; i < n; ++i) {
                s = s * 1664525u + 1013904223u;
                brand[static_cast<size_t>(i)] = (static_cast<float>(s >> 8) / 16777216.0f - 0.5f) * 2.0f;
            }
            DevBuf<float> d_br(brand);
            d_x.upload(zero);
            Timed tmg2;
            AgmgResult rmg2 = timed([&] { return solver.solve(d_x.p, d_br.p, d_diag.p, d_a.p, prm); }, tmg2);
            hip_ok(hipDeviceSynchronize(), "sync agmg random");
            std::vector<float> xmg2 = d_x.download();
            const double rr_mg2 = relres_host(M, xmg2, brand);
            std::printf("[real][AGMG random RHS] cycles=%d init=%.4e final=%.4e converged=%d hostRelRes=%.4e time=%.3f ms\n",
                        rmg2.cycles, rmg2.initialResidual, rmg2.finalResidual, (int)rmg2.converged, rr_mg2, tmg2.ms);
            verdict(rmg2.converged && rr_mg2 < 2e-5 && count_nan(xmg2) == 0,
                    "U3_k020: AGMG converged on a non-smooth random RHS");
        }
    }

    std::printf("\n%s (%d failed)\n", g_failed == 0 ? "ALL TESTS PASSED" : "SOME TESTS FAILED", g_failed);
    return g_failed == 0 ? 0 : 1;
}

int main() {
    try {
        return run_all();
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\\n", e.what());
        return 3;
    }
}
