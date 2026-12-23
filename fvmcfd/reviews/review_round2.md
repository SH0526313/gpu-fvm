# fvmcfd — review round 2 (host driver + recent fixes)

Scope: `src/solver.cpp` (whole file), `src/kernels.hip`, `include/fvmcfd/kernels.hpp`, `include/fvmcfd/sst.hpp`,
`include/fvmcfd/types.hpp`, `include/fvmcfd/solver.hpp`, `include/fvmcfd/cli.hpp`, `src/foam_io.cpp` (PIMPLE/fvSolution
parsing only), `tools/bench_compare.py`. Reference: blueCFD-Core 2024 / OpenFOAM-12 (ESI) at
`E:\blueCFD-Core\2024\OpenFOAM-12`:
`incompressibleFluid.C`, `correctPressure.C`, `momentumPredictor.C`, `moveMesh.C`, `foamRun.C`,
`constrainHbyA.C`, `constrainPressure.C`, `fvcMeshPhi.C`/`fvcMeshPhiTemplates.C`, `EulerDdtScheme.T.C`, `ddtScheme.C`,
`fvMatrix.C` (`A()`, `H()`), `kOmegaSSTBase.C`, `RASModel.T.C`, `forcesBase.C`,
`freestreamPressureFvPatchScalarField.C`, `freestreamVelocityFvPatchVectorField.C`, `rotatingMotion.C`.
Case: `cases/U3_k020` (0/U,p,k,omega,nut, system/fvSolution, fvSchemes, dynamicMeshDict, controlDict,
constant/momentumTransport). Data: `G:\workplace\paper-plane\cfd\unsteady\U3_k020.json` and the existing local run
`build/core/u3_40d.json`, `build/core/u3_40c_compare.json`. Static review; no kernels executed.

---

## Summary

The Round-1 fixes that were claimed are present and, where I could check them against the OF-12 sources, correct:
`k_bc_p` freestreamPressure, `k_phi_hbya` boundary using `U_b`, `rAU = V/diag`, the explicit dev2 term sign,
`ddtCorr` (Euler, `(U, phi)` variant with the flux-normalised limiter), force `snGrad`, turbulence on the final outer
(RAS), and the omega wall-cell penalty (functionally). The gradient-kernel neighbour sign fix is also right.

What is still wrong is concentrated in the **time-step / motion sequence** (the OF-12 solver does more per step than
this loop does: `moveMesh` → `motionCorrector` → `correctPhi` → `correctUphiBCs` → `momentumPredictor`) and in
**solver-control fidelity** (case `fvSolution` tolerances are parsed but never used; the PCG never converges).
Of the Round-1 list, `cellLimited grad(U)`, the `(2/3)divU` SuSp terms, the pre-solve `F23` nut rebuild, the patch
gamma on scalar boundaries and the LES models are all still open.

Evidence from the existing 40-step run (`u3_40d.json`, the same code that was reviewed here): p hits 300 iterations
in every step, `p_resid` = 2e-4 … 2.4e-3; vs the reference CL is −0.3% at t=1e-4, **−31.6% at t=2e-4**, −16.6% at
t=1e-3, −8.8% at t=2e-3, −4.3% at t=4e-3 (CD −3.1%, Cm +2.7% at t=4e-3). The largest deviation sits exactly in the
window where the step-0 flux projection that OpenFOAM performs (`correctPhi yes`) is absent and where the pressure
solve is least converged.

**Verdict: 1 BLOCKER, 7 MAJOR, 13 MINOR, 9 NIT.**

---

## Findings

### BLOCKER

**B1 — `correctPhi`/`motionCorrector` is not implemented; the case sets `correctPhi yes` on a moving mesh.**
`solver.cpp:1241-1249` (mesh move), `:1250-1255` (comment "Keep the pressure-corrected relative flux phi from the
previous time step (OpenFOAM does the same…)"), `:1194-1231` (init). `PimpleSettings::correctPhi` / `correctMeshPhi`
are parsed (`foam_io.cpp:1269-1270`, `types.hpp:119-120`) and never read anywhere in `solver.cpp`.

OF-12 `foamRun.C:139-149` → every outer, first iteration: `moveMesh()` → `motionCorrector()`; for `mesh.changing()`
and `correctPhi` (`moveMesh.C:50-72`):
```
phi_ = mesh.Sf() & Uf();           // absolute flux from the stored face velocity field
correctUphiBCs(U_, phi_, true);    // updates U boundary values (movingWallVelocity etc.)
fv::correctPhi(phi_, U, p, ..., pimple);   // pcorr solve: laplacian(rAU,pcorr) == div(phi)
MRF.makeRelative(phi_); fvc::makeRelative(phi_, U);
```
So OF does *not* keep the previous step's relative flux as-is across a mesh move: it rebuilds the absolute flux on
the new geometry from `Uf`, re-projects it to `div(phi)=0` with a pcorr equation (zeroGradient for non-fixedValue p
patches, fixedValue for fixedValue p patches; `CorrectPhi.T.C:56-117`), then converts back to relative. With
`dt=1e-4`, `ω=10.95 rad/s` and `nOuter=2`, the rotation per step is ~1.1e-3 rad; that is a small per-step flux error
but it is exactly the step-0 term (no previous phi, only `interpolate(U)·Sf` at the t=0 geometry, while the reference
projects it at t=dt with the wall velocity already at `ω(t=dt)`), and it costs one extra pressure solve per step.

The comment at `solver.cpp:1251-1253` is not true for this case (it would be true with `correctPhi no`).

Fix:
- keep a persistent `Uf`-equivalent (or at least `phiAbsOld`), and after `rotateTo/meshVelocity` do:
  `phi = (Sf·Uf_prev)` (absolute, using the *new* Sf) → update U BCs → one scalar Poisson solve
  `laplacian(rAU_old, pcorr) = div(phi)` with pcorr zeroGradient on non-fixedValue p patches and 0 on fixedValue
  patches → `phi -= pcorrFlux` → `phi -= phiG` (relative).
- Only do this when `fc.pimple.correctPhi && motion_.enabled` (and on topo change).
- Alternative if pcorr is deferred: don't claim parity with OF; report it as a known delta.

---

### MAJOR

**M1 — boundary coefficients and `U_b` are stale after the mesh move (no `correctUphiBCs` equivalent).**
`solver.cpp:1241-1261`: `rotateTo()` + `meshVelocity(tNew)` run, then `refreshBcs(tNew)` (`:839-847`) refreshes only
`bc_p`, k and omega. `launch_bc_u` is called only inside `pressureCorrector` (`:895`, `:941`) — i.e. after the first
`momentumSolve`. Consequences for **outer 0** of every step:
- `rfx_/rfy_/rfz_` for `movingWallVelocity` patches still hold `ug` of the previous step (`k_bc_u:93-95`), and those
  are the `refU` values baked into the momentum matrix (`k_momentum_assemble:432-440`). OF calls
  `correctUphiBCs(U_, phi_, true)` → `U.boundaryFieldRef().updateCoeffs()` right after the move (`moveMesh.C:56`).
- `Ubx_` is the previous step's patch value, so `k_grad_vector` (`:303-335`) and the first `lesUpdate()`/SST
  production use a wall value one step old.
During the ramp's last step (table drop at t≈0.039857 s) the wall velocity goes 10.95 → 0 in one step; the predictor
sees the old velocity. Effect is O(dt·dω/dt) and O(Δθ·|ug|) otherwise, but it is free to fix.

Fix: call `launch_bc_u(...)` after `meshVelocity()` and before `refreshBcs`/`gradientsAll` at the top of each step
(and keep it at `:941` for the correctors). Then `gradientsAll` and the momentum boundary coefficients use the
current `ug`.

**M2 — solver controls from `fvSolution` are ignored; p never converges and the tolerance semantics differ.**
`solver.cpp:915-918` (p) and `:874-880` (U), `:968-971` (k/ω): `prm.relTol` comes from `RunOptions` defaults
(`solver.hpp:43-52`: pRelTol 1e-3, pFinalRelTol 1e-5, uRelTol 1e-3, uFinalRelTol 1e-5, turbRelTol 1e-3,
turbFinalRelTol 1e-4, maxIterP 300, absTol 1e-12). `PimpleSettings::pSolver/uSolver/kSolver/omegaSolver`
(`types.hpp:123-126`) are never read, and the case says:

```
p        { solver GAMG; tolerance 1e-6; relTol 0.01; }     pFinal { $p; relTol 0; }
"(U|k|omega)" { solver smoothSolver; tolerance 1e-9; relTol 0.05; }  Final { relTol 0; }
```
so the reference runs p to `relTol 0.01` on intermediate correctors and `tolerance 1e-6` (with `relTol 0`) on the
final one, and U/k/ω to `1e-9` abs / `0.05` rel. The lead instead uses its own default numbers, and the PCG is
Jacobi-preconditioned (`ldu.hip:481-532`, stop `max(absTol, relTol*r0)`), which on this 500:1-aspect mesh cannot
reach `pFinalRelTol=1e-5` in 300 iterations. The local run confirms: `p_iters = 300` in all 40 steps, `p_resid`
between 2e-4 and 2.4e-3 (final/initial L2). OF's GAMG gets to the normalised 1e-6. This is a first-order candidate
for the 3-6% CL/CD/Cm offset and for the large early transient difference.
Also note `absTol=1e-12` is an *absolute* L2 residual; in float32 with p ~ O(10) and 18,872 cells the residual floor
is far above that, so the absolute tolerance is effectively dead and only `relTol` acts.

Fix: parse `solvers/p, pFinal, (U|k|omega), "(U|k|omega)Final"` tolerance/relTol/maxIter into `PimpleSettings`
(already have the fields) and use them: `relTol = final ? finalSolver.relTol : solver.relTol`,
`tolerance = final ? finalSolver.tolerance : solver.tolerance`, with a relative-residual measure on the same
normalisation (or at least document the mapping). Until AGMG lands, set `--p-final-rel-tol`/`--p-rel-tol` to the
case values and raise `maxIterP` (or use a better preconditioner) so the final residual actually drops; do not
compare at 5e-4 … 2e-3 residual levels and attribute the difference to the physics.

**M3 — `grad(U)` is still plain Gauss; the case specifies `cellLimited Gauss linear 1`. (Round-1 M3, still open.)**
`kernels.hip:303-335` (`k_grad_vector`), driver `solver.cpp:828-837` (`gradientsAll`). No limiter kernel exists.
`cases/U3_k020/system/fvSchemes:26` asks for `grad(U) cellLimited Gauss linear 1`, and the limited gradient feeds
(a) the `linearUpwind` correction (`kernels.hip:415-425`), (b) SST `gbyNu`/`G` (`k_sst_eval`), (c) the force `dev2`
(`k_force_faces`), (d) the non-orth and dev2 explicit corrections in momentum. With h0=0.0002 at the wall and the
growth ratio 1.12 the limiter is active near the leading edge and the wall on every step.

Fix: add `k_grad_vector_limited` with OF's `cellLimitedGrad<vector>`: `limited = limiter * gaussGrad`,
`limiter = min(1, (maxV - minV) / (2 * max_f |gaussGrad·(Cf - C_P)|))` per component (extrapolate=true default),
called from `gradientsAll` in place of `launch_grad_vector`. Apply it everywhere `gU_` is read (it is the same
field), including `k_force_faces`.

**M4 — `nutB` on non-wall patches uses `nut[P]`; for `calculated` patches OF uses the stored value (0 here).**
`kernels.hip:735-742` (`k_nut_boundary`), used by `updateNu()` (`solver.cpp:849-854`) and the scalar diffusion
coefficient. `buildBcHost` maps `calculated/zeroGradient/fixedValue` all to `BCN_NORMAL` (`solver.cpp:163-170`) and
the kernel writes `nut[P]`.
OF-12 `calculatedFvPatchField` is *not evaluated* (`calculatedFvPatchField.H`: "not designed to be evaluated"),
so `nut_.correctBoundaryConditions()` leaves the patch at the file value — `0/nut` has
`farfield { type calculated; value uniform 0; }` → **nut_b = 0 at the farfield** in the reference. The consequences:
- momentum boundary diffusion: `D = (nu + nutB)*magSf*delta` on the freestream patch (`kernels.hip:435-440`),
  multiplying the `vfU∈(0,1)` Dirichlet term — the lead's boundary flux is (nu+nut_P)/nu times the reference's,
  with nut_P/nu at the farfield of O(10–100).
- k/ω boundary diffusion: the scalar kernel ignores `nutB` entirely and uses `diffCell[P]` (see m3), so at the
  farfield the boundary gamma is `nu + alpha*nut_P` instead of OF's `nu + alpha*nut_b(0)` — the same direction of
  error as the momentum boundary term, double-counted through both paths.
Fix: `BCN_CALC` reading the patch value from the dictionary (already in `bcf.` arrays: `fc.nut.bc[pi].value`,
`readScalarSource`), `BCN_ZEROGRAD` → `nut[P]`, `BCN_FIXED` → patch value, wall functions → 0. Store a `nutBValue`
array per boundary face and use it in `k_nut_boundary` and in the scalar boundary diffusion.

**M5 — `--motion sine` frequency is wrong by a factor 1/α_amp.**
`solver.cpp:577-585`:
```cpp
motion_.omegaFreq = 2.0 * opt.kReduced * magUInf_ / (chord_ * motion_.alphaAmp);
```
`omegaAt(3) = alphaAmp*omegaFreq*cos(omegaFreq*t)`, `angleAt(3) = alphaMean + alphaAmp*sin(omegaFreq*t)`. The
reduced frequency is `k = ω c/(2 U∞)` → `ω = 2 k U∞ / c`; the amplitude enters only through `dα/dt = α_amp·ω`.
The extra `/alphaAmp` makes the frequency 1/α_amp (≈9.55× for a 6° amplitude, spec `omega_pitch_rad_s = 8.2105 =
2·0.15·4/0.14615`) too high. The case's `dynamicMeshDict` carries the correct ω table (so `--motion case` is
unaffected), but the generated sine mode is unusable.
Fix: `omegaFreq = 2.0*k*U/chord`; keep `angleAt = alphaMean + alphaAmp*sin(omegaFreq*t)`.

**M6 — `fixedFluxPressure` is mapped to `zeroGradient`.**
`solver.cpp:128-137` (`mapPbc`). In OF-12 this is a mixed BC with a non-zero `valueFraction`/`refGrad` updated by
`constrainPressure` from the flux (`fixedFluxPressureFvPatchScalarField::updateCoeffs((phiHbyA - U·Sf)/(magSf*rAU))`);
the wall/outlet boundary flux is then fixed at `U_b·Sf`. Mapping it to zeroGradient silently drops the boundary
flux constraint and makes `phi_correct` on those faces use the unconstrained `rAU*|Sf|*delta*(p_P - refP)` with
`refP=0`, i.e. the flux through a fixed-flux wall is whatever the pressure equation wants. For U3_k020 p walls are
`zeroGradient` so it does not fire here, but any standard OF case with `fixedFluxPressure` walls/pressure outlets
will be wrong.
Fix: a `BCP_FIXEDFLUX` code: `vf=0`, `refP = p_P + (phiHbyA_b - U_b·Sf)/(rAU*magSf*delta)`, i.e. in the assembly
`dp += a; rp += (U_b·Sf) - phiHbyA_b` with `a = rAU*magSf*delta` (the same algebra as the `vfP` boundary row with
`refP - p_P = -snGrad/delta`), and `phi_correct` returns `phiHbyA_b - a*(refP - p_P) = U_b·Sf`. The current
`mapPbc` should `throw` rather than silently downgrade if this is deferred.

**M7 — LES `nut` is still updated every outer (Round-1 M7 only half-fixed).**
`solver.cpp:1259`: `if (model_ == 2 || model_ == 3) lesUpdate();` runs at the top of **every** outer, ungated;
`turbulenceCorrect(finalOuter)` (`:1004-1006`) then calls `lesUpdate()` again on the final outer. OF-12
`postCorrector()` corrects the transport model once per time step (`incompressibleFluid.C:226-233`,
`pimple.correctTransport()` true only on the final outer by default). So for Smagorinsky/WALE the eddy viscosity is
advanced 3 times per time step with nOuter=2. Inactive for the SST benchmark, wrong for any LES case compared to
OF-12.
Fix: gate `:1259` on `finalOuter` (or delete it; `turbulenceCorrect` already calls `lesUpdate`), and only keep the
`gradientsAll` refresh.

---

### MINOR

**m1 — `(2/3)divU` SuSp terms still missing in k and ω (Round-1 m1).** `k_sst_sources:kernels.hip:708-722`,
`k_scalar_assemble:559-619` have no `divU` argument; `solver.cpp:965-990` never passes one. OF-12
`kOmegaSSTBase.C:482, 510`: `-fvm::SuSp((2/3)*alpha*rho*gamma*divU, omega_)` and
`-fvm::SuSp((2/3)*alpha*rho*divU, k_)`. For an incompressible solution divU=O(h²) and the effect is small, but the
terms are part of the scheme. Fix: compute `divU = sum(phiAbs)` per cell (phi relative + phiG), pass it to
`launch_sst_sources`; for `s>0`: `diag += V*s`; for `s<0`: `src -= V*s*f_old` (SuSp semantics, see round 1).

**m2 — `nut` rebuilt with the post-solve F23 and the post-solve gradU (Round-1 m3, still open).**
`solver.cpp:998-1003` calls `launch_sst_eval` after the k solve and swaps its `nut2_` into `nut_`. OF-12
`correctNut(S2, F23)` (`kOmegaSSTBase.C:523`) uses the `S2` and `F23` computed **before** the omega/k solves
(`:447-462`). The pre-solve `nut2_` written at `:962-964` is thrown away (not swapped) and only the post-solve one is
kept. Small on a converged step, but it is a per-step model drift.
Fix: cache `F23` (and `S2`) out of the first `launch_sst_eval` into a `DBuf<float> F23_`, and compute the new nut as
`a1*k/(max(a1*omega, b1*F23_*sqrt(S2_)))` after the solves in a small kernel (or pass `F23_` + `S2_` into
`launch_sst_eval` as "override" inputs).

**m3 — scalar boundary diffusion uses `diffCell[P]` instead of the patch gamma (Round-1 m5, still open).**
`kernels.hip:606`: `D = diffCell[P]*magSf*delta`. OF's `fvm::laplacian(gamma, f)` uses
`gamma.boundaryField()[patchi]` = `nu + alpha*nut_b` (with nut_b from the nut BC, and for `calculated` that is 0 —
see M4). With `inletOutlet` (k, ω at the farfield) the boundary gamma is therefore `nu` in OF and
`nu + alpha*nut_P` in the lead. Fix: pass a boundary `diffB` array (computed from the patch nut value) and use
`diffB[bf]` at `:606`.

**m4 — omega wall penalty: data race, not a row replacement, and a post-k wall rewrite OF does not do.**
`kernels.hip:763-775` (`k_penalize_omega_wall`), called at `solver.cpp:978`.
- `big = 1000*|diag[P]|` reads `diag[P]` non-atomically while other threads of the same cell (corner cells with two
  wall faces) `atomicAdd` into it → C++/HIP data race. Benign value-wise, formally UB. Fix: one thread per cell
  (`k_penalize_omega_wall_cells` looping `cfFaces`, detect any wall face) or a `__shared__`/two-pass reduction.
- OF's `WallFunction` `manipulateMatrix` uses `fvMatrix::setValues(wallCells, omegaWall, fraction)` which *replaces*
  the wall-cell row (diag/source set, row off-diagonals zeroed, neighbour columns carried into neighbour sources);
  the lead adds `1000·diag` to the row, leaving the couplings alive (0.1% sensitivity). Numerically fine, but not
  identical; a `set_row_value` kernel (zero `upper`/`lower` for faces whose owner/neighbour is the cell and add the
  eliminated term to the neighbour rhs, diag=1, rhs=wall) would match OF exactly, as proposed in round 1.
- `solver.cpp:981` re-writes the wall ω from the *new* k right after the k solve; OF writes the wall cell ω only at
  the next `omega_.boundaryFieldRef().updateCoeffs()` (`kOmegaSSTBase.C:454`), i.e. next correct(). This changes
  the final `gOm`/F1/F23 used for `nut` at the end of the step. Remove line 981 (the next step's
  `:956` re-applies it anyway) or accept it as a documented deviation.

**m5 — explicit dev2 boundary faces use the cell-centre gradU; interior uses `nuF*interp(gradU)` instead of
`interp(nuEff*dev2)`.** `kernels.hip:441-451` (boundary) and `:405-413` (interior).
- Sign is correct: OF `linearViscousStress::divDevTau = -laplacian(nuEff,U) - div(nuEff*dev2(T(gradU)))` on the LHS,
  i.e. RHS source `+div(nuEff*dev2(T(gradU)))`; `dev2(A) = A - (2/3)tr(A)I`; the kernel's
  `(gradU^T - (2/3)tr I)·Sf` with the owner/neighbour sign and `nuF` matches that flux.
- Boundary: OF's `fvc::grad(U)` has `correctBoundaryConditions` applied (gaussGrad → `gf` with `snGrad`), so
  `nuEff*dev2(T(gradU))` on a boundary face uses the corrected `gf`, not the cell-centre tensor. On a wall face,
  `gf·Sf = |Sf|·snGrad` and the trace term changes with it. The kernel uses `gradU[P]`. Same issue as the force
  kernel, which *does* correct (`:809-824`). Fix: build `gf` for the patch face the same way as `k_force_faces` and
  use it there.
- Interior: `nuF * interp(gradU)` ≠ `interp(nuEff*dev2(gradU))` when nuEff varies; difference O(h²) with the
  cross-term. Use `interp(nuEff*dev2)` (interpolate the product) to match `fvc::div(nuEff*dev2(T(gradU)))`.
  `nuEff` on the boundary should be `nu + alpha*nut_b` (nut_b=0 at walls; the kernel uses `nu + nutB`, OK once M4
  is fixed).

**m6 — `Pk` clamps at zero; OF does not (Round-1 n2).** `kernels.hip:694` `fmaxf(minf(Gv, c1·β*·k·ω), 0)`,
`kernels.hip:759` in `k_k_sources`. OF's `Pk(G) = min(G, c1·betaStar·k·omega)` with no `max(...,0)`
(`kOmegaSSTBase.C:144-151`, `509`). No effect when `GbyNu ≥ 0` (incompressible), but suppresses negative
production if divU ≠ 0. Drop the `fmaxf(...,0)`.

**m7 — `ddtCorr` is disabled for backward ddt and uses the old Sf.**
`solver.cpp:908-910` passes `useDdtCorr = backward_ ? 0 : 1`; `kernels.hip:226-237` is the Euler `(U, phi)`
formula only. OF-12 `correctPressure.C:53` calls `fvc::ddtCorr(U, phi, Uf)` regardless of ddt scheme, and with a
dynamic mesh `Uf` is valid, so `fvcDdtUfCorr(U, Uf)` is used (`EulerDdtScheme.T.C:445-466`):
`phiUf0 = Sf & Uf.oldTime()`, `phiCorr = phiUf0 - dotInterpolate(Sf, U.oldTime())`,
`coeff = 1 - min(|phiCorr|/(|phiUf0|+small), 1)` (0 on non-coupled boundary patches) — the lead's formula is
algebraically the same *if* `phiOld + phiGoldOld == Sf_new & Uf.oldTime()`.
Two details: (a) `Uf` is refreshed with `phi` each corrector (`correctUf`: `Uf·Sf = phi_abs`), so after the mesh
moves OF's `phiUf0 = Sf_new & Uf_old`, while the lead's `phiOld + phiGoldOld = Sf_old & Uf_old` — a small
O(Δθ) difference; (b) `fvcDdtUfCorr` for `backward` exists in `backwardDdtScheme` and is not implemented.
Fix: store `Uf` (or recompute `phiAbsOld` with the new Sf: `phiOld + phiGoldOld` replaced by
`Uf_old·Sf_new`) and add the backward variant or at least document the Euler-only limitation.

**m8 — mesh flux is the instantaneous velocity at t_new, not the swept volume.**
`solver.cpp:814-826`, `kernels.hip:52-66`: `phiG = (ω(t_new) × (Cf(t_new)-O))·Sf(t_new)`. OF's `mesh.phi()` is the
geometric swept-volume flux between the old and new point positions (`primitiveMeshFaceMotion`), i.e. the integral
of `ω(t)` over the step times the (constant-for-rigid-rotation) `(ω̂ × r)·Sf`. They agree when ω is constant over
the step; during the ramp's step(s) (the table drops 10.947 → 0 within 1e-6 s, so one dt=1e-4 step straddles it)
the lead uses ω(t_new)=0 for the whole step and OF uses the integrated swept volume. Fix: use
`phiG = (Δθ/dt)·(axis × (Cf_new-O))·Sf_new` with `Δθ = angleAt(tNew) - angleAt(tOld)` (exact for rigid rotation
about a fixed axis; note `V` is unchanged, so `Vsc`/`Vsc0` are the same).

**m9 — `nNonOrthogonalCorrectors`, `consistent`, `relaxationFactors` for p are parsed/ignored.**
`types.hpp:117-118, 128`; `solver.cpp:891-944` runs one p solve per corrector, no non-orth loop
(`pimple.correctNonOrthogonal()`), no `p.relax()`. The case has `nNonOrthogonalCorrectors 0` and `relax 1`, so this
is harmless *here*, but a case with non-orthogonal correctors > 0 or p relaxation will silently differ. Gate or
implement (`while (nNonOrth < fc.pimple.nNonOrthogonalCorrectors + 1)` repeating assemble+solve with the updated
`gP`).

**m10 — `MotionModel::angleAt` ramp mode is wrong when `alphaEnd < alphaStart`.**
`solver.cpp:332-338`: `return std::min(alphaStart + omegaPitch*std::min(t,tRamp), alphaEnd);` with `omegaPitch < 0`
returns `alphaEnd` at t=0+ (min of a decreasing sequence and the smaller end value). Use a sign-aware clamp:
`t >= tRamp ? alphaEnd : alphaStart + omegaPitch*t` (and for t<=0 return alphaStart).

**m11 — `--fields-dir` / `--write-fields-every` are parsed and do nothing.**
`solver.hpp:57-59`, `cli.hpp:178-179, 349-351`; `solver.cpp` never references `opt_.fieldsDir` or
`opt_.writeFieldsEvery`, and there is no field writer at all. The CLI contract advertises "write final OpenFOAM
fields"; a user gets a silent no-op. Either implement (write U,p,k,omega,nut,nut check) or reject the flags. This
also blocks any field-level comparison with the OpenFOAM reference (only forces are comparable today).

**m12 — Smagorinsky/LES: classical form, 2D Δ (Round-1 m7/m8, still open).**
`kernels.hip:622-638` (`nut = (Cs Δ)²√(2S:S)`); `solver.cpp:672-683` (`Δ = sqrt(empty-face area)`). OF-12's
`Smagorinsky.T.C` uses `nut = Ck Δ √k` with the cubic `k` and `Ce/Ck`; OF's default `cubeRootVol` Δ = V^{1/3}.
Fine as a documented 2D LES choice, but not the OF-12 model surface; `cs=0.17` default matches only the
divU=0 equivalence at 0.1717.

**m13 — absolute tolerance is meaningless in float32 and the residual measure is not OF's.**
`solver.hpp:52` `absTol=1e-12`, `solver.cpp:876-877, 917-918, 970-971`. An absolute L2 residual of 1e-12 on p (values
O(10), 18.8k cells) and U/k/ω in float is unreachable; only `relTol` matters. OF's `tolerance` is on the normalised
residual ("solverPerformance"); the lead's is `‖b-Ax‖₂/‖r0‖₂`. The `p_resid` JSON is final/initial, so it matches
the *relative* part; the absolute part has no equivalent. Lower priority than M2 but it must be documented or the
tolerances re-based.

---

### NIT

- **n1** `nuEff_` is not refreshed right after the final `nut` swap (`solver.cpp:1002-1003`); it is rewritten at
  the next `updateNu()` (`:1229`/`:1260`). `k_force_faces` ignores `nuEffCell` (`:1105`), so harmless today; if
  anything starts reading `nuEff_` between those points it will be stale.
- **n2** `computeForces` (`solver.cpp:1041`) recomputes and overwrites `gU_` as a side effect, and in verbose mode
  re-runs the force kernel 3× per step for the debug split (`:1066-1082`) — performance only.
- **n3** `writeProfiles` (`solver.cpp:1085-1127`) uses `mg_.cellCentre` (base, unrotated geometry) and writes only
  U; fine for the cavity, misleading for moving cases.
- **n4** `cache { grad(U); }` in `cases/U3_k020/system/fvSolution:71-74` is a legacy OF entry; OF-12's
  `fvSolution` class has no `cache` member (`fvSolution.H`), so it is a no-op in the reference. Nothing to implement.
- **n5** The series has no t=0 sample (`solver.cpp:1286-1293`); the reference has one. bench_compare's overlap
  therefore starts at dt. Add an initial `computeForces` before the loop if a t=0 row is wanted.
- **n6** `refreshBcs(double)` (`solver.cpp:839`) ignores its time argument; fine but confusing.
- **n7** `motion_.mode == 0` with `hasTable` true but an empty table: `omegaAt` returns 0 while `angleAt` returns
  `omegaConst*t` (`:317-330`, `:341`). Make both consistent.
- **n8** Dead/void code: `k_grad_scalar` reads `G.owner[0]` into a dead variable (`kernels.hip:277`);
  `k_momentum_assemble` has an unused `gradP` parameter (`:339`); `launch_scalar_assemble` `(void)nutB` (`:1020`);
  `k_sst_sources` `(void)`-casts five inputs (`:716`).
- **n9** `writeJson` (`solver.cpp:1129-1192`) is compatible with `bench_compare.py` (`columns/data` + `series` +
  `summary`; the tool canonicalises `alpha_deg, CL, CD, Cm`); `meta["k"]` is `opt_.kReduced` (-1 when the case
  table drives the motion) — the reference carries 0.2. Cosmetic, but bench_compare reads `T_ramp_s` from
  `root/meta/summary`, not from the case spec, so the JSON should eventually emit `T_ramp_s`/`T_end_s` and `mode`.

---

## Verified correct (checked against the OF-12 sources)

- **`k_bc_p` freestreamPressure** (`kernels.hip:138-143`): `Up = Ub[bf]` (U patch value), `vf = 0.5 + 0.5 (Up·n)/|Up|`
  matches `freestreamPressureFvPatchScalarField.C:104-143` (subsonic branch, `vSmall`≈1e-12 difference only).
  `pb = vf*ref + (1-vf)*p[P]` matches `mixedFvPatchField::updateCoeffs`.
- **`k_bc_u` freestreamVelocity** (`:96-98`): `Up = 0.5*(U[P] + Ub_old)` with `vf = 0.5 - 0.5 (Up·n)/|Up|` exactly
  matches `freestreamVelocityFvPatchVectorField.C:91-108`; reading the *previous* `Ub` from the device array is the
  same one-call lag OF has (`*this` in `updateCoeffs` is the pre-update patch value), and `Ub` is seeded from `0/U`'s
  `value` (`buildBcHost` `readVecSource(ud,0,…)`), so the first evaluation matches. `inletOutlet` by `phi<0` matches
  `inletOutletFvPatchField::updateCoeffs`. `movingWallVelocity` → `U_b = ug` matches. `slip` tangential projection
  and empty copy are right.
- **`k_phi_hbya`** (`:210-244`): internal `interp(H)·Sf - phiG + rAUf·coeff·(phiAbsOld - interp(U_old)·Sf)/dt`,
  `coeff = 1 - min(|corr|/(|phiAbsOld|+1e-15),1)`, boundary = `U_b·Sf - phiG`, mask on empty. This is the
  `(U, phi)` Euler variant of `fvc::ddtCorr` (`EulerDdtScheme.T.C:471-490`, `ddtScheme.C` limiter) and the
  `makeRelative` of `fvc::flux(HbyA)`; boundary patches have `coeff=0` in OF (`ddtScheme.C`, non-coupled), which the
  lead matches by not adding ddtCorr on boundaries. The boundary `HbyA_b = U_b` matches `constrainHbyA` for
  `assignable()==false` patches, which is fixedValue (`assignable()` returns false in
  `fixedValueFvPatchField.H:141-145`) and mixed (`mixedFvPatchField.H:166-170`) — i.e. **movingWallVelocity and
  freestreamVelocity**, the two patches of this case. (Caveat: zeroGradient/calculated/slip U patches are NOT
  overridden by OF — they keep `rAU·H_P`; the lead forces `U_b` there. Not exercised by this case; a general-case
  divergence worth a BC code flag.)
- **`rAU = V/diag`** (`k_hbya:502`) used consistently in the pressure assembly (`:531-532`), `phi_correct`
  (`:256,266`), `update_u` (`:511-513`) and the PCG matrix; matches `rAU = 1/UEqn.A()` with `A() = D/V`
  (`fvMatrix.C::A()` divides by V). `HbyA = (rhs - ΣaN U_N)/diag` matches `UEqn.H()` (which is also divided by V).
- **Pressure assemble** (`:516-549`): row `Σ a(p_P-p_N) = -Σ_out phiHbyA + corr`, off-diagonals `-a` symmetric
  (PCG valid), non-orth `corr = rAUf K·gradP_f` with owner/neighbour signs, boundary `dp += a, rp += a·refP - phiHbyA_b`
  with `a = rAU[P]|Sf|Δ vfP` — algebraically the `fvm::laplacian(rAUf,p)` row. `phi_correct` (`:246-270`) uses the
  same `a`, `K·gradP_f` and `vfP/refP` of the same `bc_p` call and the **pre-solve** `gP` (frozen
  `faceFluxCorrectionPtr` semantics of OF). Pinning only when no Dirichlet p exists matches `p.needReference()`.
- **`k_pin_pressure`** `1000·|diag|` is stronger than OF's `setReference` (double diag) but one-thread and correct
  for a singular system.
- **`div(nuEff*dev2(T(gradU)))` sign** (`:405-413`): RHS `+ nuEff·[(∇U)^T - (2/3)tr(∇U)I]·Sf` with the
  owner/neighbour sign and `nuF` interpolation — matches `divDevTau = -laplacian - div(nuEff*dev2)` moved to the
  RHS. (Boundary grad caveat in m5.)
- **Turbulence sequencing (RAS)**: `turbulenceCorrect` runs only on `finalOuter` (`solver.cpp:1265`), matching
  `postCorrector`/`correctTransport`; inside: gradU → omega wall cells → grad k/ω → `sst_eval` (lagged `nut` for
  `G`) → omega solve (wall pin) → bound → k solve with the updated omega → bound → nut. This matches
  `kOmegaSSTBase.C:440-523` in order and in the sign/normalisation of every term (production uses lagged `nut`,
  omega production uses `GbyNu`, sink `betaStar·omega`, cross-diffusion SuSp split, `alphaK/alphaOmega` from the
  pre-solve F1, `epsilonByk = betaStar*omega`). `kEqn` uses the new `omega` in `Pk(G)`'s clip and the sink, as OF.
- **`omegaWallValue`** (`sst.hpp:401-405`): y+ switch at `yPlusLam` (≈11.53), `6ν/(β1y²)` below,
  `√(Cμ^0.5 k)/(Cμ^0.5 κ y)` above, matches `omegaWallFunctionFvPatchScalarField.C:72-121` in the
  `blended=false` default. The `yPlus` values in `cases/U3_k020/0/yPlus` (plate_lo) are 1–3, so the generic wall-G
  correction (Round-1 m2) is inactive for this case — confirmed numerically, no action needed now.
- **Force kernel** (`kernels.hip:790-847`): pressure `ρ p_b Sf`; viscous `-ρ(ν+nut_b)(gradU+gradUᵀ-(2/3)tr·I)·Sf`
  with the boundary gradient corrected by the snGrad `(U_b-U_P)·deltaB` (the same `gf` construction as
  `gaussGrad::correctBoundaryConditions`, `forcesBase.C:868-876`, `devTau() = -nuEff*dev(twoSymm(gradU))`);
  `nut_b = 0` at walls (nutLowRe); moment `(Cf - CofR) × F`; `mode` split (0 total, 1 pressure, 2 viscous);
  coefficients normalised by `0.5·rhoInf·U²·Aref` with `lRef` for Cm — matches `forceCoeffs`. `pb` is refreshed at
  the end of the pressure corrector (`solver.cpp:933`). `computeForces` runs before the old-time shift
  (`:1270` vs `:1277-1284`), i.e. on the final fields, same as OF's function objects after `postSolve`.
- **Motion model** (`solver.cpp:301-353`): table mode integrates ω piecewise-linearly from 0 with trapezoid over
  the table breakpoints and a partial final segment — exact for the piecewise-linear `Function1` table, matching
  `rotatingMotion.C:76` `omega_->integral(0, time_)`; the 1e-6 s drop is handled; the angle is `0` at t=0. Constant
  and sine modes have sound `omegaAt`/`angleAt` (except the frequency bug M5 and the ramp clamp m10). Geometry
  rotation (`rotateTo`) uses the Rodrigues form about the pivot, `kW=0`/`V` invariant, phiG at the new geometry.
- **phi lifecycle**: init `phi = U·Sf - phiG` with two bc_u passes (`solver.cpp:1212-1221`), `phiOld_ = phi_`,
  `phiGoldOld_ = phiG_` at init (`:1230-1231`) and at the end of each step *before* the old-time shift
  (`:1273-1284`), so during step n+1 they hold the step-n (relative) flux and the step-n mesh flux — the right
  old-time values. `ddtCorr` uses `Uox_` (old-time U) and `phiOld+phiGoldOld` (absolute old flux) — consistent
  bookkeeping (see m7 for the new-Sf subtlety).
- **Per-corrector refresh** (`pressureCorrector`): bc_u → bc_p → grad(p) → HbyA from the current U with the same
  momentum matrix (`mDiag/mUpper/mLower/mRhs`, assembled once per outer, as `tUEqn` in OF, which is cleared only
  when `nCorrPiso<=1`; nCorrectors=2 keeps it) → phiHbyA → pressure assemble → solve → phi_correct → bc_p →
  grad(p) → U update → bc_u. Matches `correctPressure.C:45-124` (constrainHbyA/phiHbyA/constrainPressure(no-op
  for zeroGradient/freestream p)/pEqn/`phi = phiHbyA - flux`/`U = HbyA - rAU grad p`/`U.correctBoundaryConditions`).
  Note `constrainPressure` in OF-12 only acts on `fixedFluxPressure` patches (`constrainPressure.C:59-77`) — the
  case's walls are zeroGradient p and the farfield freestreamPressure, so nothing is missed there.
- **BC mapping**: supported words cover everything in U3_k020 (freestreamVelocity, movingWallVelocity,
  freestreamPressure, zeroGradient, inletOutlet with `inletValue`, kqRWallFunction→zeroGradient, omegaWallFunction,
  nutLowReWallFunction→nut_b=0, empty forced by the patch type) and the `empty` patch masks `phi`, `delta`,
  `nonOrth`, gradients, momentum, scalar and pressure consistently. Initial `Ub/pb/kb/omb` seeded from the field
  `value` arrays. Laminar/LES without k/omega: `model_ != 1` allocates zeroed buffers, `buildBcHost` skips k/ω maps,
  no crash.
- **Host/GPU**: `DBuf` is non-copyable/movable with `release()` before `alloc()`, `up()` reallocates on size change,
  all views rebuilt via `buildGeomView()` before use; no host pointer dangles; kernel writes are one-thread-per-cell
  or one-per-boundary-face; the only atomics are the omega wall penalty (m4); `hipDeviceSynchronize` once per step
  (`:1295`) catches async errors; the verbose/debug downloads are gated by `opt_.verbose && curStep_<=2/3/30`.
- **JSON schema vs bench_compare.py**: `columns` = `[t, alpha_deg, CL, CD, Cm, p_iters, p_resid]`, `data` rows in
  that order, plus `series` dict and `summary`; the tool's canonicaliser finds all four quantities and `t`
  (`bench_compare.py:76-89, 163-175`) — see the two compare JSONs in `build/core` which show n=21, finite metrics.

---

## Ranked likely causes of the U3_k020 early-ramp deviations

Numbers from `build/core/u3_40d.json` vs the reference series (t = 1e-4 … 4e-3):
CL −0.3%, −31.6%, −35.3%, −31.0%, −27.6%, −24.6%, −22.0%, −19.8%, −18.1%, −16.6% (t=1e-3) … −8.8% (t=2e-3),
−5.5% (t=3e-3), −4.3% (t=4e-3); CD −2% … −3.1%; Cm +2.0% … +2.7% late. Every step reports p_iters=300 and
p_resid 2e-4…2.4e-3.

1. **Step-0 / moving-mesh flux projection missing (B1) + stale wall boundary values in the first outer (M1).**
   The only difference that is O(1) at the very first steps: the reference's first corrected flux is a pcorr
   projection at the t=dt geometry with `U_b(ω(t=dt))`, the lead's first momentum predictor advects
   `interpolate(U)·Sf` at t=0 geometry with the wall at rest→ω. The deviation is largest at t=2e-4…5e-4 (−30%)
   and decays monotonically — the signature of an initial-transient phase offset, not of a model constant. (The
   reference itself marks t<2e-3 as artifact territory, but both curves are real fields; a phase/startup difference
   survives.)
2. **Pressure solve not converged (M2).** 300 Jacobi-PCG iterations stopping at 5e-4…2.4e-3 relative residual,
   against GAMG at tol 1e-6 / relTol 0.01. In the first steps the pressure field is being established (huge
   gradients around the LE), so an under-converged p is a direct force error; the CL deficit decays as the solve
   residual drops (t 1e-4: p_res 2.1e-3 but the spike is dominated by the start; the −8.8%→−4.3% trend between
   t=2e-3 and 4e-3 follows the pRes range). Fixing the solve is the cheapest way to separate this from the physics.
3. **Unlimited grad(U) (M3).** Affects three terms the force and the SST production are sensitive to at once
   (linearUpwind correction in the momentum advection, `GbyNu` near the LE/wall, and the viscous force's dev2 in
   `k_force_faces`). The case asks for `cellLimited Gauss linear 1` explicitly; the meshes near-wall h=2e-4 vs far
   field 0.1 make overshoots unavoidable. This is the largest *modelling* gap remaining and a natural cause of a
   −3..−6% CL / −3% CD / +3% Cm systematic bias.
4. **nut_b at the farfield (M4) and scalar boundary gamma (m3).** The farfield boundary diffusion terms (momentum
   and k/ω) scale with `nu + nut_P` instead of `nu`; at the inflow half the Dirichlet `D*vf*(ref-f_P)` term is
   inflated by the eddy-viscosity ratio. A low-order but global boundary bias; expect it to change the
   far-field/trailing-edge pressure distribution (and thus Cm).
5. **SST details still open (m2, m1, m3, m4).** `nut` from post-solve F23/S2 (a per-step drift of a few % of nut at
   the LE where ω is steep); missing `(2/3)divU` terms (tiny, divU≈O(h²) here); wall-G correction (inactive: y+≈1–3
   confirmed); the extra omega wall rewrite after the k solve (small); the scalar boundary gamma (covered in 4).
6. **ddtCorr new-Sf subtlety and 1-step-lagged wall `U_b` in the predictor (m7/M1).** Small O(Δθ) but coherent
   per-step; not a leading order effect.
7. **Force split/normalisation — no, verified correct.** (snGrad `(Ub-U_P)*deltaB`, dev2, `nu+nut_b` with
   `nut_b=0` at walls, moment about CofR, `0.5*rhoInf*U²*Aref`.) Do not chase this.
8. **Single precision (float32).** Everything (matrix, reductions, residuals) is float; the reference is double.
   With a stretched 18.8k-cell mesh and residuals of 1e-3 this is below the other items but caps how far the p
   residual can ever be pushed. Not a first-order cause.

---

## Open questions

1. Does the reference U3_k020 log show `correctPhi` was actually executed (it needs a dynamic mesh; `mesh.changing()`
   is true here) and does `Uf` exist at t=0? The case's fvSolution says `correctPhi yes`, `correctMeshPhi yes`.
   If the lead has the reference log, confirm the pcorr solve per step and the p iteration counts — that turns B1
   into a measured contribution.
2. Is the ~6% CL "matched" figure computed over t≥2e-3 (artifact-free) or over t=1e-4..4e-3? The local u3_40d JSON
   gives −31% at 2e-4 and −16.6% at 1e-3; if the claim is over all 40 steps the statement needs the artifact
   window the reference itself uses (`artifact_rule` in the JSON: `t<2e-3 | t in [T_ramp, T_ramp+3dt] | |CL|>5`).
3. The reference's `t=0` row exists (CL=0.0027); the lead's series starts at dt. Only matters for the overlap
   definition.
4. `cache { grad(U); }` is a no-op in OF-12 (`fvSolution.H` has no cache member); if the lead believed it was
   cached, note that it is not.
5. Wall y+ from the reference 0/yPlus is 1–3 (viscous branch), so the wall-G path is dormant; if a later case has
   y+>11.5 the missing wall-G (Round-1 m2) becomes live and must be added before trusting it.
6. The AGMG module (out of scope by instruction) changes the answer to item 2 of the ranked list; the other items
   do not depend on it.
