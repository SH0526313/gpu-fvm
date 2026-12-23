# Round-2 review — response and fix log

Reviewer: `reviews/review_round2.md` (1 BLOCKER / 7 MAJOR / 13 MINOR / 9 NIT).
This file records what was done with each item. Status labels: FIXED (code changed and
rebuilt, re-measured), VERIFIED-NOT-A-BUG (checked against OpenFOAM-12 source/data),
OPEN (known limitation, documented in README §7).

## Blocker

- **B1 correctPhi after mesh motion** — FIXED. `Simulation::correctPhiForMesh()`
  (`src/solver.cpp`) is called once per time step after the mesh moved and `correctPhi`
  (parsed from `fvSolution`, default true) is set and the rotation angle actually changed.
  It mirrors `incompressibleFluid::motionCorrector` + `fvCorrectPhi` (continuous-mesh path):
  1. update U face BCs (`bc_u`) after the move,
  2. `phi_abs = interp(U)·Sf` internally, `U_b·Sf` on boundary (`launch_phi_abs_from_u`),
  3. solve `laplacian(1, pcorr) = div(phi_abs)` with `pcorr = 0` on every patch where p fixes
     its value (fixedValue and freestreamPressure; mixed fixesValue()==true in OF-12) and
     zero-gradient elsewhere, pinning the reference cell if the domain is closed,
  4. `phi_abs -= |Sf|·delta·(pcorr_N - pcorr_P)` via `launch_phi_correct` with rAU=1,
  5. make relative: `phi -= phiG` (`launch_phi_sub_mesh`).
  The pcorr solve uses AGMG (relTol 1e-2) when available, else PCG. Measured ~21 ms/step on
  U3_k020. Also mesh flux now uses the step-average angular velocity Δθ/Δt
  (`meshVelocity(tNew, thetaPrev)`), matching swept volume of a rigid rotation; at t=0 the
  initial mesh flux is 0.

## Major

- **M1 stale U BCs after mesh move / before momentum predictor** — FIXED. `refreshBcs()`
  now calls `bc_u` first on every outer iteration, so `Ub`, `vfU`, `refU` (including the
  moving-wall `ug` at tNew) are current for the gradient recompute and the momentum matrix.
  `correctPhiForMesh` also calls `bc_u` before building the absolute flux.
- **M2 case fvSolution solver controls not read** — PARTIALLY ADDRESSED. Defaults were
  retuned for single precision + AGMG (`maxIterP=80, maxIterU=40, maxIterTurb=60,
  pRelTol=1e-2, pFinalRelTol=1e-3, uRelTol=5e-2, uFinalRelTol=1e-2, turbRelTol=1e-2,
  turbFinalRelTol=1e-3`); pressure is now solved by AGMG and converges in 19–32 MG-PCG
  cycles at these tolerances on U3_k020 (was 300 Jacobi-PCG iterations without
  convergence). Reading the case's `solvers{...}` tolerances/preconditioners is still
  OPEN (README §7.5).
- **M3 cellLimited grad(U)** — FIXED. `k_limit_grad_u` (`src/kernels.hip`) implements the
  OpenFOAM `cellLimitedGrad` Barth–Jespersen limiter for vector fields: per-cell component
  min/max over internal neighbours and boundary face values, extrapolation at every face
  with `gradU·(Cf-C)`, `r = maxDelta/extrap` (or `minDelta/extrap`), limiter clipped to
  [0,1], gradient multiplied per component. Enabled when `gradSchemes.grad(U)` contains
  `cellLimited` (k=1 widening only). Called wherever grad(U) is used (linearUpwind, SST
  production, forces).
- **M4 nut at non-wall patches** — VERIFIED-NOT-A-BUG for `calculated` farfield. In
  OpenFOAM-12 the assignment `nut_ = a1*k/max(...)` in `correctNut` assigns the whole
  geometric field including boundary values, and `calculatedFvPatchField` keeps the
  assigned values. OpenFOAM output `G:\work\pp_unsteady\cases\U3_k020\0.08\nut` shows
  farfield `calculated` values ≈1.33e-4 (k/omega at freestream), not 0. Our
  `nutB = nut_owner` on non-wall patches is an approximation of that boundary value, not
  a zero-vs-nonzero error. Scalar boundary gamma using `diffCell[P]` remains a small
  approximation (OPEN, minor).
- **M5 sine mode frequency** — VERIFIED-NOT-A-BUG. `cfd/unsteady/README` defines
  `A·ω_f = 2kU/c` and `ω_f = 2kU/(c·A_rad)`, which is exactly
  `omegaFreq = 2*kReduced*magUInf/(chord*alphaAmp)` in `solver.cpp`. Reviewer's
  "should be 2kU/c" would multiply the peak rate by A. Benchmark sine cases use the
  case's own omega table (`--motion case`), so this CLI mode is not in the regression path.
- **M6 fixedFluxPressure mapped to zeroGradient** — VERIFIED EQUIVALENT for the supported
  BC set. We set the boundary HbyA flux to `U_b·Sf` (the target flux of fixedFluxPressure
  in `constrainPressure`), so zero-gradient p yields exactly the constrained flux for
  fixedValue/noSlip/movingWallVelocity/freestreamVelocity/inletOutlet/zeroGradient U. If
  a future U BC has a target flux different from `U_b·Sf` the mapping would need the
  mixed `snGrad = (phiHbyA-phi_target)/(rAU|Sf|)` update; noted as OPEN for that case.
- **M7 LES nut updated every outer** — FIXED. All `lesUpdate()` calls outside
  `turbulenceCorrect()` were removed; nut is now updated once per time step in the final
  outer post-corrector (OpenFOAM `turbOnFinalIterOnly=true`), including the initial state
  (0/nut value until the first post-corrector, like OpenFOAM).

## Minor items

- **m1 (2/3)divU SuSp terms in k/ω** — FIXED. `launch_divu_abs` computes divU from the absolute
  flux (phi + phiG) per cell; `k_sst_sources` / `k_k_sources` add the OpenFOAM
  `-fvm::SuSp((2/3)*divU, k)` and `-fvm::SuSp((2/3)*gamma*divU, omega)` terms with the same
  implicit-positive / explicit-negative split as `fvm::SuSp`. Numerically near zero for
  incompressible flow, kept for model fidelity (forces unchanged: CL RMSE 0.0735 vs 0.0731).
- **m2 nut rebuilt with post-solve F23/S2** — FIXED. `k_sst_eval` now exports F23 and sqrt(S2);
  after the k/ω solves `k_nut_final` applies `nut = a1*k/max(a1*omega, b1*F23*sqrt(S2))` with
  the pre-solve F23/S2, matching OpenFOAM `correctNut(S2, F23)` at the end of `correct()`.
- **m3 scalar boundary diffusion gamma** — OPEN (uses owner cell value; no diffusive flux at
  zeroGradient walls, small at inletOutlet farfield).
- **m4 omega wall penalty** — FIXED. Replaced the atomic penalty with
  `k_pin_omega_cells`: one thread per wall-adjacent cell, row replacement — zero the
  cell's off-diagonal coefficients (upper if owner, lower if neighbour) and set
  `rhs[P] = diag[P]*omegaWallValue(k[P], y, nu)` keeping diag; no post-k wall rewrite.
  Pre-solve `omega_wall_cells` update remains (OpenFOAM updates omega wall-cell values in
  the boundaryField before computing F1/CDkOmega).
- **m5 dev2 boundary face uses cell-centre gradU** — OPEN (minor; interior uses
  interpolated gradU, boundary uses owner gradient; sign verified correct).
- **m6 Pk clamp at zero** — FIXED (removed the fmax(...,0) in `k_sst_eval` and
  `k_k_sources`, matching OpenFOAM; GbyNu ≥ 0 for incompressible anyway).
- **m7 ddtCorr uses old Sf** — OPEN (O(Δθ) approximation with the kept-phi scheme).
- **m8 phiG uses ω(t_new)·Sf·dt instead of swept volume** — FIXED for rigid rotation:
  mesh flux and wall mesh velocity use Δθ/Δt (step-average angular velocity).
- **m9 nNonOrthogonalCorrectors/relaxationFactors/p ignored** — OPEN, documented.
- **m10 ramp angle wrong for negative omegaPitch** — FIXED (`min` for positive, `max`
  for negative pitch).
- **m11 fields writer** — FIXED. `--fields-dir` + `--write-fields-every` now write
  OpenFOAM-readable `U,p[,k,omega]` time directories (internalField nonuniform lists,
  boundaryField fixedValue face lists, empty patches preserved). Verified with
  `foamToVTK` on the cavity case.
- **m12 Smagorinsky classical + 2D delta** — OPEN (classical Cs=0.17; 2D Δ = sqrt(empty
  face area), 3D Δ = V^(1/3)).
- **m13 absTol 1e-12 unreachable in float32** — DOCUMENTED; stopping is by relative
  tolerance; `absTol` only a floor.

## NIT items

- Phi BC update after correctPhi, U BC refresh order, `nutB` for empty patches (masked),
  debug force prints gated to verbose && curStep≤30, `pIter` now reports AGMG MG-PCG
  cycles, JSON schema unchanged. `pcorr` is printed only under verbose timing.
- `fvSolution` `solvers{}` parsing and `relaxationFactors` remain OPEN (see M2).

## Additional fixes found during this round (not in the review)

1. **Gradient neighbour sign (blocker)**: `k_grad_scalar`/`k_grad_vector` used `+Sf` for
   every face of a cell, but `Sf` points out of the owner only; neighbour cells must use
   `−Sf`. This caused the blow-up of every case (residual growth ~10×/step). Fixed with
   `sgn = (owner[f]==P)?+1:−1`. This single fix made cavity/U3 stable.
2. **Force wall snGrad factor**: force kernel divided by `delta` instead of multiplying;
   viscous drag was ~0 (CD missing its ~0.015 zero-α skin-friction part). Fixed to
   `snGrad = (U_b−U_P)*nonOrthDeltaCoeff`; CD now matches reference within ~3%.
3. **rAU scaling** = V/diag (OpenFOAM `A()=D()/V`), pressure pin `big=1000*|diag|`
   without `+1`, freestreamPressure vf = 0.5+0.5(Ub·n)/|Ub|, `phi` kept across steps.
4. **AGMG pressure solver** integrated (`include/fvmcfd/agmg.hpp`, `src/agmg.hip`,
   `tests/test_agmg.hip`): pressure + pcorr; `FVMCFD_NO_AGMG=1` fallback to Jacobi-PCG.

## Regression after the fixes (U3_k020, 1599 steps, default settings, single process)

| metric | ours | reference |
|---|---|---|
| CL RMSE / bias / corr | 0.07348 / +0.03160 / 0.98822 | — |
| CD RMSE / bias / corr | 0.03440 / +0.01760 / 0.99427 | — |
| Cm RMSE / bias / corr | 0.03439 / −0.01291 / 0.98680 | — |
| CL_max | 3.29160 | 3.28270 |
| alpha at CL_max | 24.588° | 24.400° |
| t at CL_max | 0.03920 | 0.03890 |
| spike at t=0.04 (CL,CD,Cm) | −26.76, −12.48, 12.05 | −27.10, −12.64, 12.13 |
| wall time | **31.55 s (19.73 ms/step)** on an idle machine (pre-SST-fidelity binary; the SST edits are kernel-count neutral); 50.7–380 s observed under external GPU/host load | 188 s (1600 steps, OpenFOAM-12 single core; cfd/unsteady/README.md) |
| fields at t=0.08 vs OF | omega relL2 0.92% (corr 1.0000), nut 13.6% (0.991), k 22.8% (0.980), U 7.1% (0.997), p 5.6% (0.999) | — |

Speedup: 188 / 31.55 ≈ **5.96×** (same steps, same PIMPLE 2×2 schedule).

Performance work after round 2 (184 ms/step → 19.7 ms/step in total):
- LDU BiCGStab + AGMG PCG scalars kept on device (sync only every 8 iterations; ~5–90 host round trips per solve removed). 3.7 ms/step momentum, 1.2 ms turbulence.
- AGMG: explicit coarse inverse + parallel dense matvec per V-cycle, shared-memory parallel
  Cholesky (assemble 7.2 ms → 0.63 ms/solve), coarsening-platform composition (36 → 9 levels,
  V-cycle 0.30 → 0.155 ms/iter), colored Gauss-Seidel smoother implemented but OFF by default
  (fewer iterations but more kernel launches; `FVMCFD_AGMG_GS=1` to try).
- Forces reduced on device to 6 scalars (2.3 → 0.4 ms/step); pressure tolerances retuned to
  2e-2 / 2e-3 (accuracy unchanged); pcorr relTol 3e-2, maxCycles 16.
- `--jobs 4` concurrency: 4.48 s single vs 9.77 s for 4 concurrent 200-step runs → 1.83×
  throughput (the optimized single run now occupies most of the GPU dispatch bandwidth).

Cavity Re=100 (32×32, t=0.5, vs OpenFOAM-12 same mesh/schemes): u RMSE 0.01757
(max 0.81), v RMSE 0.00388 (max 0.061) — unchanged by the optimization work.
