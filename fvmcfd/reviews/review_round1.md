# fvmcfd — review round 1 (numerics + HIP kernels)

Scope: `include/fvmcfd/kernels.hpp`, `src/kernels.hip`, `include/fvmcfd/sst.hpp`, `src/mesh_geom.cpp`,
`include/fvmcfd/ldu.hpp`, `src/ldu.hip`, plus the call sites that already exist in `src/solver.cpp`
(ordering checks only). Reference: blueCFD-Core 2024 / OpenFOAM-12 at `E:\blueCFD-Core\2024\OpenFOAM-12`
and case `cases/U3_k020`. Static review only — no kernels were executed.

---

## Summary

The port is structurally sound: topology indexing, LDU layout, rotation, flux/mesh-motion signs, the
pressure-assembly algebra, the SST coefficient port and the force formulas check out against the
OpenFOAM-12 sources. What is not yet faithful to the stated reference is a set of *omitted or
mis-translated terms* rather than wrong signs: the farfield pressure BC uses the wrong freestream
fraction (sign and velocity definition), the momentum operator drops the explicit
`div(nuEff*dev2(T(gradU)))` stress, grad(U) is plain Gauss although the case asks for
`cellLimited Gauss linear 1`, phiHbyA has no `rAU*ddtCorr`, the HbyA boundary is built from H[P]
instead of U_b, the omega wall function never constrains the matrix row, and the driver advances the
turbulence model every outer corrector where OF-12 advances it once per time step (final outer only).
Each of these shifts a transient pitching-plate result relative to the OF-12 baseline.

**Verdict: 0 BLOCKER, 7 MAJOR, 8 MINOR, 9 NIT.**

---

## Findings

### MAJOR

**M1 — `k_bc_p` freestream pressure: wrong sign and wrong `Up`.**
`src/kernels.hip:138-144` (used at `:143`).

```cpp
const float upx = 0.5f * (Ux[P] + Ubx[bf]);
...
vf = clamp01(0.5f - 0.5f * (upx*nx + upy*ny + upz*nz) / magU);
```

OF-12 `freestreamPressureFvPatchScalarField::updateCoeffs` (blueCFD OF-12,
`src/finiteVolume/fields/fvPatchFields/derived/freestreamPressure/freestreamPressureFvPatchScalarField.C`):
`Up = lookupPatchField<volVectorField>(UName_)` — the **U patch value** `Ubx[bf]`, not the
cell/patch average — and for the default subsonic branch
`vf = 0.5 + 0.5*(Up & nf)/magUp` (the minus sign is only the `supersonic` branch).
The lead's U freestream kernel (`k_bc_u`, `:96-98`) is the *velocity* formula
(`0.5 - 0.5*(Up·n)/|Up|`, average of cell and patch value) — that one is correct for
`freestreamVelocity`, but the same shape was copied into the pressure kernel, giving the
inverted fraction on the farfield circle and the wrong velocity.
Effect: the half of the farfield that should be pressure-fixed is treated as zero-gradient
and vice versa; p∞ is imposed on the wrong side of the domain.
Fix: in `k_bc_p`, use `Up = (Ubx[bf], Uby[bf], Ubz[bf])` and
`vf = clamp01(0.5f + 0.5f*(Up·n)/magU)` (subsonic default).

**M2 — momentum operator missing the explicit deviatoric/transpose stress term.**
`src/kernels.hip:310-415` (`k_momentum_assemble`), launcher `:891-901`.

OF-12 `linearViscousStress::divDevTau` =
`- fvm::laplacian(nuEff, U) + divDevTauCorr(-nuEff*dev2(T(gradU)), U)`, and
`momentumTransportModel::divDevTauCorr` = `fvm::divc(fvc::flux(devTauCorr), U)`
(`src/MomentumTransportModels/momentumTransportModels/linearViscousStress/linearViscousStress.C:80-101`,
`momentumTransportModel.C:142-161`): an explicit per-cell source `div(-nuEff*dev2(T(gradU)))`.
The case's `system/fvSchemes` explicitly lists `div((nuEff*dev2(T(grad(U))))) Gauss linear`.
The kernel only assembles `-laplacian(nuEff, U)` (implicit delta + non-orth correction); there is no
`div(nuEff*(gradU^T - (1/3)tr(gradU)I))` term anywhere in the kernel set.
Effect: the viscous operator is not the stress divergence OF-12 solves (for constant nu the
continuum difference is zero only if divU = 0 exactly; the discrete term is not zero and with
nuEff varying it is first order).
Fix: add a per-cell kernel computing
`src = -Σ_f nuEff_f (dev2_f · Sf)` with `dev2 = (1/3)tr(gradU_f) I - gradU_f`, face values from linear
interpolation of the cell tensor `nuEff*dev2(G_Of)`. Note OE tensor convention: the lead's
`gradU_ij = ∂U_i/∂x_j` equals OF's `T(grad(U))`; `dev2` is transpose-safe, so compute
`dev2_ij = (1/3)δ_ij·divU - G_ij` from the lead's `gradU` and interpolate that tensor to faces.
Add it into `rhsX/Y/Z` in `k_momentum_assemble` (equiv. to `fvm::Su(fvc::div(flux), U)` → `rhs -= ...`).

**M3 — `grad(U)` is plain Gauss; the case specifies `cellLimited Gauss linear 1`.**
`src/kernels.hip:277-307` (`k_grad_vector`), driver `solver.cpp:827, 938`; no limiter kernel exists.

`cases/U3_k020/system/fvSchemes`:
```
gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
div(phi,U) Gauss linearUpwind grad(U);
```
OF-12's `linearUpwind::correction` (`.../linearUpwind/linearUpwind.C:68`) and the SST
`fvc::grad(U)` both use the *limited* gradient. The lead passes `gU_` (unlimited Gauss) to
`k_momentum_assemble` (linearUpwind correction), `k_sst_eval` (GbyNu/S2), `k_force_faces` and the
SST `correctNut`. It is also stored in `cache { grad(U); }` semantics — the case caches it.
Effect: overshoots of the upwind-corrected face value and of the production near the leading edge,
different from the OF-12 trajectory.
Fix: add `launch_grad_vec_limited` implementing `cellLimitedGrad<vector>` with `limitCoeff = 1`
(`extrapolate = true` as OF's default): per component
`limiter = min(1, 1/(max(|faceVal - cellVal| ...)))`, i.e. OF's
`limitedGrad = limiter * gaussGrad`, `limiter = min(1, (maxV - minV)/(2*max(|gaussGrad·Cf - U_P|)))`
over the cell's faces, then use it for `gU_`.

**M4 — `phiHbyA` lacks the `ddtCorr` (Rhie–Chow time) term.**
`src/kernels.hip:196-220` (`k_phi_hbya`), driver `solver.cpp:904`.

OF-12 `correctPressure.C:49-54`:
```
phiHbyA = fvc::flux(HbyA) + fvc::interpolate(rAU)*fvc::ddtCorr(U, phi, Uf)
```
For Euler, `fvc::ddtCorr` = `rDeltaT*(Sf & Uf.oldTime() - fvc::dotInterpolate(Sf, U_old))` (channeled
through `fvc::ddtCorr(U, Uf)`); it is part of every PIMPLE/PISO step in `incompressibleFluid`. The
lead's phiHbyA is only `flux(HbyA) - phiG`. There is also no `Uf` surface-velocity field in the
driver (OF keeps and corrects `Uf` with `fvc::correctUf` after each pressure corrector), so the
term cannot be formed with the current state.
Effect: pressure–velocity coupling differs from OF-12 by the ddt correction term; with `dt=1e-4`
and a pitching motion this shows up as a phase/dispersion offset.
Fix: keep `Uf_old` (face velocity field = `fvc::interpolate(U)` updated each step; with a moving
mesh `correctUf` subtracts/adds the mesh motion — for rigid rotation `Uf` after projection is the
flux/area), add a kernel
`ddtCorr_f = (phi_old - interpolate(U_old)·Sf)/dt`, and
`phiHbyA += w*rAU*ddtCorr_f + (1-w)*rAU*ddtCorr_f` on internal faces; on boundary faces match OF's
`fvcDdtPhiCoeff` boundedness limiter (at least start with the plain form).

**M5 — `k_phi_hbya` boundary value blends `H[P]`, but `constrainHbyA` uses the U boundary value.**
`src/kernels.hip:210-218`; driver `solver.cpp:904`.

OF-12 `constrainHbyA` (`src/finiteVolume/cfdTools/general/constrainHbyA/constrainHbyA.C:34-58`):
on patches whose U BC is not assignable (mixed/zeroGradient, i.e. all patches of this case) it sets
`HbyA_b = U.boundaryField()[patchi]`, so `phiHbyA_b = U_b & Sf`. The kernel instead computes
`h_b = vfU*refU + (1-vfU)*H[P]`. They agree for vfU=1 (walls, fixedValue) but not for the
farfield `freestreamVelocity` (vfU ∈ (0,1)) and zeroGradient patches:
OF: `HbyA_b = vfU*refU + (1-vfU)*U[P]`; lead: `vfU*refU + (1-vfU)*H[P]`.
Fix: pass `Ubx/Uby/Ubz` to `k_phi_hbya` (or an extra array `hbyaB`) and use the **U boundary value**
for every non-empty patch, skipping the blend; keep `vfU/refU` only for the momentum assembly.
Empty stays masked to 0.

**M6 — omega wall function never constrains the matrix row (OF-12 `wallCellWallFunction`).**
`src/kernels.hip:673-682` (`k_omega_wall_cells`), driver `solver.cpp:944, 968, 981`.

OF-12's `omegaWallFunction` writes the wall-adjacent cell values and then
`omegaWallFunctionFvPatchScalarField::manipulateMatrixMaster` calls
`matrix.setValues(wallCells(), wallCellOmegaPtr_(), wallCellFraction())`
(`.../omegaWallFunction/omegaWallFunctionFvPatchScalarField.C:190-201`), which replaces the
wall-cell rows with `omega = omega_wall` (fraction → 1 for a single-wall-face cell).
The lead sets `omega[P]` before the solve and again after it, but the linear system for the
omega equation is untouched: the wall cell's solved value is the transport solution, and — this is
the part that survives the post-solve overwrite — the **neighbour rows couple to that transport
value during the solve**, not to the wall value OF pins. Same for the k row? No — OF only pins
omega (k uses kqR zeroGradient).
Fix: add `launch_set_row_values(diag, upper, lower, rhs, cells, values)` (or a `setValue`-style kernel
operating on the LDU: zero `upper` for faces with owner in set, zero `lower` for faces with
neighbour in set, `diag=1`, `rhs=value`), call it after `launch_scalar_assemble` for the omega
system and before `bicgstab`. Also keep the value written into `om_` (the post-solve state in
OF's `omega` is the pinned value).

**M7 — driver corrects turbulence (and LES) every outer corrector; OF-12 defaults to final only.**
`solver.cpp:1189` calls `turbulenceCorrect(finalOuter)` inside the outer loop;
OF-12 `incompressibleFluid::postCorrector` (`.../incompressibleFluid.C:226-233`) calls
`momentumTransport->correct()` once per time step; `pimpleNoLoopControl::correctTransport()` returns
`!transportCorrectionFinal_ || finalIter()` and `transportCorrectionFinal_` defaults to **true**
(`pimpleNoLoopControl.C:66-69`, `pimpleNoLoopControl.H` `turbOnFinalIterOnly` default true).
With `nOuterCorrectors 2` the lead advances omega, k and nut twice with the same `dt`, i.e. the
turbulence fields are double-updated per timestep relative to the reference.
Fix: gate `turbulenceCorrect` (and `lesUpdate`) on `finalOuter` (or read `turbOnFinalIterOnly` /
`transportCorrectionFinal` from fvSolution if present).

### MINOR

**m1 — `(2/3)*divU` SuSp terms missing in k and omega.**
`src/kernels.hip:508-568`; `sst.hpp` comments at lines 27, 31, 46 describe them but `k_scalar_assemble`
has no divU input; driver `solver.cpp:964-977` never passes one.
OF-12 `kOmegaSSTBase.C:482, 510`: omega gets `-SuSp((2/3)*gamma*divU, omega)` and k gets
`-SuSp((2/3)*divU, k)` (SuSp semantics from `fvmSup.C:190-216`). For an incompressible pitching
case divU is O(h²) discretely, but it is part of the scheme; add a `divU` array arg and the two SuSp
contributions to the sources (using the sign split max/min like SuSp).

**m2 — wall-cell production G from `omegaWallFunction` is not applied.**
`sst.hpp:346-396` computes `SstOmegaWall.G`, but `k_omega_wall_cells` (`kernels.hip:673-682`) calls
`omegaWallValue` which discards G, and `launch_k_sources` uses `nut*gbyNu` for the wall cell.
OF-12 overwrites G in the wall cells with the wall-function G (`omegaWallFunction...C:181-186`).
Inactive while y+ < yPlusLam (viscous branch returns Gcell), so only matters if a wall cell reaches
the log branch; add a `k_wall_G` output if the y+ distribution is not guaranteed low-Re.

**m3 — post-solve `nut` is rebuilt with the *new* F1/F23.**
`src/kernels.hip:961-971` / `k_sst_eval`; driver `solver.cpp:986-989`.
OF-12 `correctNut(S2, F23)` uses the `F2`/`F23` computed **before** the omega and k solves
(`kOmegaSSTBase.C:462, 523`). The driver calls `launch_sst_eval` after the solves, so F2/F23 come from
the new k/omega. Small on a converged step; to match exactly, cache the pre-solve F23 (e.g. output
`F23[P]` from `launch_sst_eval`) and add a `launch_sst_nut(k, omega, F23, S2, nut)`.

**m4 — PCG has no true-residual check at exit.**
`src/ldu.hip:481-532`. `finalResidual` is the recursive `||r||`; in float the recursive residual can
drift from `b - A x` (BiCGStab already verifies, `ldu.hip:462-469`). Add the same end-of-solve
`spmv + axpby + dot` verification (and, for `pFinalRelTol=1e-5`, a final residual recompute is the
only way to know the solve actually met it).

**m5 — scalar boundary diffusion uses `diffCell[P]` instead of the patch gamma.**
`src/kernels.hip:555` (`D = diffCell[P]*magSf*delta`). OF's `fvmLaplacian(gamma, vf)` boundary term
uses `gamma.boundaryField()[patchi]` (= nu + alpha*nut_b), not the owner cell's `nu+alpha*nut`.
At farfield k/omega with `inletOutlet` and a Dirichlet fraction, the boundary gamma is the cell value
there anyway if nut's BC is zeroGradient/calculated; still, pass the boundary gamma (nu + alphaKm*nutB)
or construct `diffCellB` explicitly and use it.

**m6 — `launch_rotate_geometry` / `launch_mesh_velocity` dereference host pointers.**
`src/kernels.hip:807-813`, `:828-830`: `axis[0]`, `origin[0]`, `omega[0]` are read on the CPU. The
signature `const float*` does not say "host". Current driver passes stack arrays
(`solver.cpp:800-821`) so it works; a caller passing device pointers gets a host read of device memory.
Fix: document `// host pointer` or pass `const float axis[3]` by value in the header (or a small POD
`RotParams { float ax,ay,az, ox,oy,oz; }`).

**m7 — Smagorinsky is the classical form, not OF-12's Ce/Ck form.**
`src/kernels.hip:571-587` computes `nut = (cs*Δ)² sqrt(2 S:S)`.
OF-12 `Smagorinsky.T.C:40-67` uses `nut = Ck*Δ*sqrt(k)` with
`k = ((-b+sqrt(b²+4ac))/(2a))²`, `a=Ce/Δ`, `b=(2/3)tr(D)`, `c=2*Ck*Δ*(dev(D)&&D)`,
defaults `Ck=0.094`, `Ce=1.048`. For divU=0 the lead's form equals OF's iff
`cs² = Ck*sqrt(Ck*Ce)` → `cs = 0.1717`; `RunOptions::cs` default 0.17 is close, but the constant is
not derived anywhere and the nonzero-divU `b` term is absent. Document the equivalence and range,
or implement OF's k-form.

**m8 — LES delta is 2D (`sqrt(empty-face area)`), OF's default is cubeRootVol.**
`solver.cpp:670-681`: `lesDelta[c] = sqrt(magSf[empty face])` (→ `√(Δx·Δz)`), and the kernels use it
as Δ (`d = cs*lesDelta[P]; d*d`). OF's `LESModel::delta()` default is `cubeRootVol`:
`Δ = V^(1/3) = (Δx·Δz·dy)^(1/3)`; the case mesh has `dy = 0.01`, so the two differ by
`(0.01/Δx)^(1/3)` for small cells. Intentional 2D choice is defensible, but it will not match an
OF-12 LES run with the same dictionary; note it where the two are compared.

### NIT

- **n1** `k_bc_u:98` / `k_bc_p:143` use `magU > 1e-12f`; OF uses `vSmall` (~1e-15). Harmless for
  this case (freestream 4 m/s).
- **n2** `k_sst_eval:643` clamps `Pk = max(min(G, c1 β* k ω), 0)`; OF's `Pk(G) = min(G, c1 β* k ω)`
  without the `max(…,0)`. No effect here (`GbyNu = S2 - 2/3 divU² ≥ 0` for incompressible), but it
  silently suppresses negative production in compressible/compressive regions.
- **n3** `k_pin_pressure:500-505` has no bounds check on `refCell`; the host guards (`solver.cpp:907`
  uses `pSingular_` and picks `pRefCell_`), but a `refCell<0` call would index `diag[-1]`. Also OF's
  `setReference` doubles the diagonal (`diag += diag; source += diag_before*value`), this kernel uses
  `1000*|diag|` — fine, just a different pin strength.
- **n4** `k_omega_wall_cells:673-682` writes `omega[P]` from every wall face of a corner cell
  (two threads, same value): benign duplicate write, but formally a race; restrict to one face per
  cell if the compiler ever complains.
- **n5** `k_momentum_assemble` has an unused `gradP` parameter and `GpuU::bx/by/bz`; `k_scalar_assemble`
  has an unused `nutB`; `k_sst_sources` `(void)`-casts five inputs; `k_grad_scalar:253` reads
  `G.owner[0]` into a dead variable. Clean up to avoid misunderstanding by the next reader.
- **n6** `k_bc_u:87-89` computes `upx/upy/upz` unconditionally though only the freestream branch
  uses them; also reads `Ubx[bf]` before writing it (fine: it is how OF's `*this` behaves and the
  driver initialises `Ub` from `0/U`).
- **n7** `k_k_sources:708` hard-codes `10.0f*0.09f` / `0.09f`, `k_sst_bounds:698` hard-codes `1e5f`,
  `omegaWallValue` hard-codes the wall constants; `SstCoeffs` is never read from the case dictionary
  (`printCoeffs on` with defaults). If a case overrides `betaStar/c1/a1/...` in
  `constant/momentumTransport`, the kernels will silently use the defaults.
- **n8** `solver.cpp:944` `launch_omega_wall_cells` writes omega *before* the grad(k)/grad(omega)
  arrays are built from the old fields (correct), but the same kernel is also called after each
  solve *without* rebuilding `grad(omega)` before the next `k_sources` — `gbyNu` does not depend on
  omega, so this is fine today; flag it in case a future source term starts using grad(omega).
- **n9** `solver.cpp:963, 975` — in the k-equation assembly the `diffCell` uses `alphaK_` from the
  pre-solve `sst_eval` (correct, F1 old), but `k_sst_bounds` (k ≥ 1e-15) and the omega floor are
  applied *after* the linear solves; OF's `bound()` happens after the solve too — OK; just noting the
  ordering is right.

---

## Verified correct

- **Geometry preprocessing** (`src/mesh_geom.cpp`): face centres/areas (triangle fan), cell volumes
  (signed tets), owner/neighbour orientation; `delta = 1/max(n·d, 0.05|d|)` matches
  `surfaceInterpolation::makeNonOrthDeltaCoeffs` (lines 314, 325); `nonOrth = |Sf|(n - delta*d)`
  is OF's `nonOrthCorrectionVectors = nHat - delta*d` (`surfaceInterpolation.C:368`) scaled by
  `|Sf|`; boundary correction vectors zero (OF `:382-385`); `weight = SfdNei/(SfdOwn+SfdNei)` with
  the `SfdNei/vGreat` fallback matches `makeWeights` (`:177-192`); wall distance min over wall
  triangles; CSR `cfStart/cfFaces` covers each cell's faces once.
- **Indexing**: boundary face `bf = f - nIntFaces` throughout; `nBFaces = nFaces - nIntFaces`; face
  arrays (phi, phiHbyA, phiG, K, mask) sized `nFaces`; boundary arrays (Ub, vf, ref, ug, nutB, pb,
  fb) sized `nBFaces`; internal faces are never masked and always have `upper/lower` written exactly
  once (owner thread writes `upper`, neighbour thread `lower`); no face-based writes to cell arrays.
- **Motion** (`kernels.hip:19-66`, `796-831`): Rodrigues rotation of vectors (Sf, K) and of points
  about the pivot (Cf, C), theta sign handled by host; mesh velocity `ug = ω × (Cf - O)`;
  `phiG = ug·Sf`; relative flux `phi = (U·Sf - phiG)` in `k_phi_from_u`, `k_phi_hbya`, `k_phi_correct`
  — consistent with OF's `fvc::makeRelative(phi, U)`; `movingWallVelocity` → `U_b = ug` makes the wall
  flux zero (`ug·Sf - phiG`), matching OF. `k`/`delta`/`w`/`V`/`magSf` rotation invariance used
  correctly (only Cf, Sf, K, C are rotated).
- **Momentum assembly** (`:310-415`): Euler `V/dt, V/dt*Uold`; backward `1.5V/dt, V/dt*(2Uold-0.5Uold2)`;
  upwind `d += FP` (FP≥0) / `aPN += FP` (FP<0) with `FP = ±phi[f]`; linear weights
  `cP = w`/`1-w` by owner/neighbour; diffusion `D = nuF*magSf*delta`, `d += D`, `aPN -= D`;
  non-orth `+nuF*K·gradU` for owner, `-` for neighbour (matches `fvmLaplacian`'s
  `source -= V*div(correction)`, `gaussLaplacianScheme.C:174-183`); linearUpwind explicit
  `source -= F*(Cf-C_up)·grad_up` for owner / `+` for neighbour (matches
  `fvmDiv` `fvm += surfaceIntegrate(faceFlux*correction)` → `operator+=` does `source -= V*su`,
  `gaussConvectionScheme.C:109-116`, `fvMatrix.C:1169-1176`); boundary mixed convection
  `d += F(1-vf); rhs -= F·vf·ref` and diffusion `d += D·vf; rhs += D·vf·ref`; implicit relaxation
  `d0/relax`, `rhs += (1-relax)/relax*d0*U`; `-V gradP` in `k_make_solve_rhs`; `rAU = 1/diag`,
  `HbyA = (rhs - Σa_N U_N)/diag` using the **assembly** rhs (pressure gradient excluded) — matches
  OF's `UEqn.H()` after `solve(UEqn == -grad p)` on a copy of the matrix; `U = HbyA - rAU*gradP`.
- **Pressure** (`:465-498`, `:222-246`): row `Σ a(p_P - p_N) = -Σ_out phiHbyA + corr`, diag `Σa`,
  `upper = lower = -a` (symmetric, so PCG applies); non-orth `corr = rAUf*K·gradP_f` with the
  owner/neighbour sign; boundary mixed `dp += a; rp += a*refP - phiHbyA`; `k_phi_correct`
  = `phiHbyA - rAUf*(magSf*delta*(p_N-p_P) + K·gradP_f)` internally and
  `phiHbyA - rAU[P]*magSf*delta*vfP*(refP - p_P)` on the boundary; this equals OF's
  `pEqn.flux()` for a `fvm::laplacian(rAUf, p)` row (verified algebraically against the row signs,
  and against `fvmLaplacian`'s `SfGammaSn*snGradScheme.correction` = `rAU*|Sf|*(nHat-delta*d)·gradP`).
  Using the OLD `gradP` in the assembly and in `k_phi_correct` matches OF's frozen
  `faceFluxCorrectionPtr` at assembly time. Pinning only when `pSingular_` matches OF's
  `p.needReference()` logic (the farfield freestreamPressure is Dirichlet → no pin).
- **Gradients** (`:249-307`): Gauss linear, face value `w·own + (1-w)·nei`, boundary `fb`, empty
  faces masked (equivalent to OF's inclusion: for a 2D prism cell `Σ_empty Sf = 0` and the empty
  face values equal the cell value); transpose convention (`gradU_ij = ∂U_i/∂x_j` = OF's `T(gradU)`)
  is used consistently in SST (S2, divU, GbyNu are transpose-invariant), WALE (Sd, symm), linearUpwind,
  non-orth correction and the force stress (dev2 symmetric).
- **Scalar** (`:508-568`): Euler/backward as momentum; upwind; `D = gam*magSf*delta`; non-orth sign
  same pattern as momentum; `rhs = V*srcExplicit`, `diag += V*sinkImplicit` = OF's
  `== src - fvm::Sp(sink, f)`; `V*d/dt`; relaxation.
- **SST** (`sst.hpp`): coefficients (αk1 .85, αk2 1.0, αω1 .5, αω2 .856, γ1 5/9, γ2 .44, β1 .075,
  β2 .0828, β* .09, a1 .31, b1 1, c1 10, F3 off); `S2 = 2 S:S`, `divU`, `GbyNu = S2 - (2/3)divU²`
  (= OF's `dev(twoSymm(gradU)) && gradU`, `kOmegaSSTBase.C:449`); `F1 = tanh(arg1⁴)` with
  `arg1 = min(min(max(sqrt(k)/(β*ω y), 500ν/(y²ω)), 4αω2 k/(CD⁺ y²)), 10)`, `CD⁺ = max(CD,1e-10)`;
  `F2 = tanh(arg2²)`, `arg2 = min(max(2sqrt(k)/(β*ω y), 500ν/(y²ω)), 100)`; `F3 = 1 - tanh(arg3⁴)`;
  `CDkOmega = 2 αω2 (grad k·grad ω)/ω` raw; blending `F1(ψ1-ψ2)+ψ2`; `nut = a1 k/max(a1 ω, b1 F23 √S2)`;
  `G = nutOld*GbyNu` (lagged nut, `kOmegaSSTBase.C:450`); `Pk = min(G, c1 β* k ω)` (`:150`);
  `omegaProd = min(GbyNu, (c1/a1) β* ω max(a1 ω, b1 F23 √S2))`, `Pomega = gamma*omegaProd`
  (`:475-481`); cross-diffusion: OF's `- fvm::SuSp((F1-1)*CDkOmega/ω, ω)` equals an RHS term
  `+crossDiff = (1-F1)*CDkOmega` with explicit split for `crossDiff>0` and implicit
  `diag += V*(-crossDiff/ω)` for `crossDiff<0` — the lead's `k_sst_sources` implements exactly this
  split (verified against `fvmSup.C::SuSp` semantics: `diag += V·max(s,0)`,
  `source -= V·min(s,0)·ω`); `sinkK = β*ω` = OF's `epsilonByk = betaStar*omega` (`:156-166`);
  `boundOmega: ω = max(ω, k/(1e5 ν))`; kMin 1e-15 = OF `small`.
- **Wall functions** (`sst.hpp:322-455`): `yPlusLam` iteration matches
  `nutWallFunctionFvPatchScalarField.C:137-166` (seed 12, 10 iterations, re-iterate from +1 if > 12);
  omega switch at yPlusLam: `6ν/(β1 y²)` / `sqrt(β^{0.5}k)/(β^{0.5}κy)`, plus the optional blended
  branch `exp(-Rey/11)` and `uStar` formula match `omegaWallFunction...C:77-121`; `y` = wall distance
  (nearWallDist) = lead's `wallDist`; `nutLowRe` = 0; `kqR` = zeroGradient (lead's BCS_ZEROGRAD with
  `vf=0`, `fb=f[P]`); omega patch face value = zeroGradient (lead sets `fb = om[P]`, `vf=0`) which is
  what OF's `wallCellWallFunction` constructor does (`operator==(patchInternalField())`).
- **Forces** (`kernels.hip:725-779`): `F = ρ p Sf - ρ(ν+nut_b) dev2·Sf` with
  `dev2 = gradU + gradU^T - (2/3)tr(gradU)I` equals OF's `fN = ρ Sf (p - pRef)` and
  `fT = Sf & devTau`, `devTau = -nuEff*dev(twoSymm(gradU))`
  (`forcesBase.C:868-876`, `linearViscousStress.C:69-77`) for pRef=0; moment `Md ^ F`
  (`dx·Fy - dy·Fx` etc.) = OF's `Md ^ f`; `snGrad = (Ub - U[P])/delta` with `delta` =
  nonOrthDeltaCoeffs = OF's `snGrad()` for a fixedValue patch; `gf = g + n⊗(sn - n·g)` is exactly
  `gaussGrad::correctBoundaryConditions` (`gaussGrad.C:125-150`); `nu + nutB` = boundary nuEff;
  moving mesh uses current Cf/Sf (inertial frame) — matches OF's forces on a moving patch.
- **LES** (`:571-620`): `nut = (cs Δ)² sqrt(2S:S)` (classical Smagorinsky, see m7); WALE:
  `Sd = dev(symm(g·g))`, `nut = (Cw Δ)² (SdSd)^{3/2} / ( (S:S)^{5/2} + (SdSd)^{5/4} )`
  — matches `WALE.T.C:40-77` (with OF's Ck factor cancelling out); `lesDelta` is used as Δ
  (`d = cw*lesDelta[P]; d*d`) — naming consistent.
- **LDU** (`ldu.hip`): SpMV `upper` for owner rows, `lower` for neighbour rows, boundary faces
  skipped; block reductions with `__syncthreads()` in the tree; iterate-index stride loops; BiCGStab
  is right-preconditioned (Jacobi) with true-residual check/restart every cycle; PCG Jacobi with
  `pAp>0`, `rz>0` guards; `x==y` aliasing routed through scratch; deterministic (no atomics, fixed
  reduction order).
- **Checker/consistency**: all cell-based kernels write one cell per thread; boundary kernels write
  one boundary face per thread; no `__syncthreads` needed anywhere except the reductions; the driver's
  `vfP/refP` (bc_p) precede the pressure assembly; `gradP` is refreshed after bc_p; `phi_correct` uses
  the `vfP/refP` of the same bc_p call; the driver passes the *assembly* rhs to `launch_hbya`
  (pressure gradient excluded — the correct HbyA semantics) and the `make_solve_rhs` output to the
  momentum solve.

---

## Open questions / assumptions

1. **Order of `grad(omega)` after the wall update.** The driver recomputes `grad(om)` after the wall
   cell overwrite (line 947) and again after each solve (970, 983). That matches OF's sequence
   (`updateCoeffs` → CDkOmega/F1 with updated wall omega). No action, just confirming intent.
2. **`yPlus` of the mesh.** The wall G correction (m2) and the blended omega branch are only
   relevant if any wall-adjacent cell reaches the log branch (y+ ≥ ~11.5). With h0 = 0.0002 and a
   low-Re setup (nutLowReWallFunction) this is likely y+ ≈ 1–3, so the viscous branch and Gcell are
   used. If the y+ distribution is not verified from the reference `yPlus` field, run a check.
3. **`deltaT` / Courant.** The reference log shows `max Co` up to 6.6 in the first steps at dt=1e-4
   (mesh motion contributes); PIMPLE handles it, the lead's driver doesn't add a Co limiter either —
   consistent, but note the reference runs transient with nOuter=2, nCorrectors=2, nNonOrth=0.
4. **`phi` at the wall / moving mesh** — assumed `phi` is stored as the **relative** flux
   (as the driver and kernels do); if any host code ever treats `phi` as absolute there is no
   `makeAbsolute` in the kernels. Document the convention in `kernels.hpp`.
5. **Solver tolerances.** OF's `U/k/omega` tolerances (1e-9 abs, relTol 0.05) are on OF's normalised
   `initialResidual`; the lead uses an absolute L2 residual with `absTol=1e-12` and relTol — different
   measure. For `pFinalRelTol=1e-5` in float32 the residual floor may prevent the strict stop; m4
   (true-residual verification) is the check to add.
6. **Smagorinsky `cs`** — the default 0.17 is only "OF-equivalent" at 0.1717 for Ck=0.094,
   Ce=1.048, divU=0. If the case dictionary overrides `Ck/Ce`, the host must recompute cs
   (`cs = sqrt(Ck)*pow(Ck*Ce,0.25)`).
7. **`turbOnFinalIterOnly`** — OF reads `transportCorrectionFinal`/`turbOnFinalIterOnly` from
   fvSolution; the case's fvSolution does not set it → default true → M7. If the lead intends a
   per-outer turbulence advance deliberately (to follow an older OF PIMPLE), say so explicitly;
   otherwise gate it to the final outer, as noted.
