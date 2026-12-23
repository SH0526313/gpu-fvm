// fvmcfd — single-precision LDU sparse linear algebra on HIP
#pragma once

#include <cstddef>

namespace fvmcfd {

struct LduSolverParams {
    int maxIter = 100;
    double tolerance = 1e-6;  // absolute residual tolerance
    double relTol = 0.0;      // stop when ||r|| <= relTol * ||r0||
};

struct LduSolveResult {
    int iterations = 0;
    double initialResidual = 0.0;
    double finalResidual = 0.0;
    bool converged = false;
};

// Device-side view of a matrix in OpenFOAM LDU layout. All pointers are device pointers.
//   diag[nCells], upper[nInt], lower[nInt]
//   cell-face CSR adjacency: cfStart[nCells+1], cfFaces[...]
// Matrix-vector product:
//   y[i] = diag[i]*x[i]
//        + sum_{f in cellFaces(i), f < nInt} ((owner[f]==i) ? upper[f] : lower[f]) * x[other(f)]
struct LduMatrixView {
    int nCells = 0;
    int nIntFaces = 0;
    const int* cfStart = nullptr;
    const int* cfFaces = nullptr;
    const int* owner = nullptr;
    const int* neighbour = nullptr;
    const float* diag = nullptr;
    const float* upper = nullptr;
    const float* lower = nullptr;
};

// Reusable solver workspace (owns device scratch buffers).
class LduSolver {
public:
    explicit LduSolver(int nCells);
    ~LduSolver();
    LduSolver(const LduSolver&) = delete;
    LduSolver& operator=(const LduSolver&) = delete;

    // y = A*x (all device pointers, size nCells)
    void spmv(const LduMatrixView& A, const float* x, float* y);

    // Solve A*x = b (x is in/out initial guess, b is device). BiCGStab, Jacobi preconditioning.
    LduSolveResult bicgstab(const LduMatrixView& A, float* x, const float* b, const LduSolverParams& p);

    // Solve symmetric positive (semi-)definite A*x = b with PCG + Jacobi preconditioning.
    // Only the symmetric part is used (upper assumed == lower for internal faces).
    LduSolveResult pcg(const LduMatrixView& A, float* x, const float* b, const LduSolverParams& p);

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace fvmcfd
