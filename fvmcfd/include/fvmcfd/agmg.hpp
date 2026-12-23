// fvmcfd --- aggregation-based algebraic multigrid (AGMG) on HIP, single precision.
//
// Target: symmetric positive definite pressure matrices,
//   diag[nCells]     A[i][i] --- includes internal-face sums, Dirichlet/mixed boundary
//                    contributions and any pin/regularisation; device float*.
//   aface[nIntFaces] positive magnitude per internal face f; the off-diagonal entries are
//                    A[owner[f]][neighbour[f]] = A[neighbour[f]][owner[f]] = -aface[f].
//   (y = A x)  y[i] = diag[i]*x[i] - sum_{faces f incident to i} aface[f] * x[other(f)]
//
// ALGORITHM
//   Aggregation AMG with piecewise-constant prolongation P (P[i][I] = 1 iff cell i in
//   aggregate I), restriction R = P^T, and Galerkin coarse operators A_c = P^T A P:
//       aCoarse[g]      = sum_{f in group g} aFine[f]                (group = unique aggregate pair)
//       diagCoarse[I]   = sum_{i in I} diagFine[i] - 2 * sum_{f internal to I} aFine[f]
//   Hierarchy: greedy strength-aware aggregation, built once on the first solve().
//     Each aggregate holds 1..6 cells of its level (typically 2-5, coarsening ~3-6x per level).
//     Cells are visited as seeds in a deterministic pseudo-random order; a seed absorbs up to
//     three unmatched neighbours through its strongest incident faces; every cell still
//     unmatched afterwards is absorbed into the adjacent aggregate offering the strongest
//     connecting face while that aggregate holds fewer than 6 cells (singletons only occur
//     when all neighbours are full). "Strength" is |aface[f]| at hierarchy-build time
//     (topology only when aface is null / all zero); ties break on a hash of the face index,
//     not on face order, so the aggregation is not biased along mesh face ordering.
//     The topology and the coefficient-aware grouping are FIXED after the first solve; later
//     solves only re-assemble the coarse coefficients from the new diag/aface (same kernels,
//     no host round trip).
//     Coarsening continues until nCoarse <= coarseMaxCells (the value passed to the first
//     solve) or until no further coarsening happens.
//
//   Smoother: damped Jacobi (fused gather SpMV + update, two ping-pong vectors per level,
//   no atomics). Every level owns a cell->face CSR built on the host at hierarchy build.
//   V-cycle: pre-smooth -> r = b - A x -> restrict -> recurse -> prolongate-add -> post-smooth.
//   Coarsest level: dense Cholesky factorization on the device (single-thread kernel, n <= 64)
//   performed once per solve; each V-cycle does a forward/backward substitution. If the
//   coarsest level is larger than 64 (coarsening stalled early), coarseSweeps damped-Jacobi
//   sweeps are used instead.
//   Outer iteration (cycleMode == 0, default): PCG with the V-cycle as a symmetric
//   preconditioner (M^-1 = V-cycle with zero initial guess). For symmetry the solver uses
//   max(preSweeps, postSweeps) on BOTH sides. cycleMode == 1 runs plain V-cycle fixed-point
//   iterations instead (x <- Vcycle(x, b)).
//
// STOPPING (same residual convention as ldu.hpp)
//   r = b - A x, ||r||_2 = sqrt(sum_i r_i^2), no normalisation.
//   Stop when ||r||_2 <= max(tolerance, relTol * ||b - A x0||_2), or after maxCycles
//   PCG iterations / V-cycles. initialResidual = ||b - A x0||_2,
//   finalResidual = verified TRUE residual ||b - A x||_2 computed with a fine-level SpMV
//   at the end. converged == (finalResidual <= threshold).
//   AgmgResult::cycles reports the PCG iterations (cycleMode 0) or the V-cycles (cycleMode 1).
//   All device work, including reductions (two-stage shared-memory block reduction, float),
//   runs on the default HIP stream.
//
// USAGE
//   AgmgSolver solver(nCells, nInternalFaces, owner.data(), neighbour.data());
//   AgmgResult r = solver.solve(x_dev, b_dev, diag_dev, aface_dev, params);
//   // x_dev is the initial guess on input and the solution on output.
//   The solver stores only topology on the host; diag/aface/x/b stay on the device. The
//   hierarchy is built on the first solve (one device->host copy of aface, once).
//
// DIAGNOSTICS (host copies of the hierarchy produced by the last solve; for tests/tuning)
//   numLevels(), levelCells(l), copyLevelOperator(l, diag, aface),
//   copyLevelTopology(l, owner, neighbour), copyAggregateMap(l, agg)  [level l -> l+1]
//
#pragma once

#include <vector>

namespace fvmcfd {

struct AgmgParams {
    int maxCycles = 30;        // max PCG iterations (cycleMode 0) or V-cycles (cycleMode 1)
    double tolerance = 1e-7;   // absolute residual norm floor
    double relTol = 1e-5;      // stop at max(tolerance, relTol * ||b - A x0||_2)
    int preSweeps = 2;         // damped Jacobi sweeps before coarse correction
    int postSweeps = 2;        // damped Jacobi sweeps after coarse correction
    float omega = 0.6f;        // Jacobi damping (used as given; non-finite -> 0.6)
    int coarseMaxCells = 32;   // coarsen until n <= this; read on the FIRST solve only
    int coarseSweeps = 100;    // Jacobi sweeps on the coarsest level if n > 64 (no dense solve)
    int cycleMode = 0;         // 0 = MG-preconditioned PCG (recommended), 1 = plain V-cycles
    int verbose = 0;           // >0: print per-iteration residuals to stdout
};

struct AgmgResult {
    int cycles = 0;              // PCG iterations (cycleMode 0) or V-cycles (cycleMode 1)
    double initialResidual = 0.0; // ||b - A x0||_2
    double finalResidual = 0.0;   // verified true ||b - A x||_2
    bool converged = false;       // finalResidual <= max(tolerance, relTol * initialResidual)
};

class AgmgSolver {
public:
    // Builds the topology of the fine level (cell->face CSR + device buffers) from the host
    // face lists. owner/neighbour are copied; they are not referenced afterwards.
    // Requires 0 <= owner[f], neighbour[f] < nCells and owner[f] != neighbour[f].
    AgmgSolver(int nCells, int nIntFaces, const int* owner, const int* neighbour);
    ~AgmgSolver();
    AgmgSolver(const AgmgSolver&) = delete;
    AgmgSolver& operator=(const AgmgSolver&) = delete;

    // Solve A x = b. x: device initial guess / solution. b, diag, aface: device.
    // All arrays must stay alive and unchanged for the duration of the call.
    // Throws std::runtime_error on invalid arguments or HIP errors.
    AgmgResult solve(float* x, const float* b, const float* diag, const float* aface,
                     const AgmgParams& p);

    // Optional: z = M^-1 r, one symmetric V-cycle with zero initial guess (the same
    // preconditioner PCG uses). Reuses the coarse operators assembled by the most recent
    // solve() on this solver with the same matrix coefficients (call solve() at least once
    // per coefficient set before calling this). r and z are device pointers of size nCells.
    void applyPreconditioner(const float* r, float* z, const AgmgParams& p);

    // ---- diagnostics (host) ----
    int numLevels() const;
    int levelCells(int level) const;
    // Coarse/fine operator coefficients of the LAST solve (level 0 = the caller's diag/aface).
    void copyLevelOperator(int level, std::vector<float>& diag, std::vector<float>& aface) const;
    // Topology of a level: internal faces owner/neighbour (host arrays).
    void copyLevelTopology(int level, std::vector<int>& owner,
                           std::vector<int>& neighbour) const;
    // Aggregate map level -> level+1: agg[i] = coarse cell of fine cell i (host array).
    void copyAggregateMap(int level, std::vector<int>& agg) const;

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace fvmcfd
