# Round-3 requirements (from the paper-plane side) — response log

Scope: P0 (G1–G4), P2 (G8–G10) and the `--out` default were implemented and verified.
P1 (G5 LES validation, G6 3D calib4_v3 gate, G7 steady/pseudo-transient) is not done yet.

## P0

### G1 / G10 — restart and field-output fidelity (FIXED)

- `--fields-dir` now writes a **self-contained OpenFOAM case**: `constant/polyMesh/{points,faces,owner,neighbour,boundary}`
  (written from the loaded mesh), copies of `system/*` and `constant/*` dictionaries, and per time
  directory `U,p,k,omega,nut,phi`.
- Field boundary entries keep the **original BC types** (freestreamVelocity, freestreamPressure,
  inletOutlet, movingWallVelocity, kqRWallFunction, omegaWallFunction, nutLowReWallFunction,
  zeroGradient, empty, ...). The `value` entry is the current face value (true BC value), the
  `freestreamValue` / `inletValue` entries carry the reference values. For freestreamPressure the
  reference pressure (the case's original `value`, e.g. 0) is written explicitly as `freestreamValue`.
- `phi` (relative face flux, OpenFOAM `surfaceScalarField` layout: internalField = nInternalFaces,
  boundary values per patch) is written so a restart continues with the exact pressure-corrected flux.
- Restart: `fvmcfd run --case <fieldsDir> --time <t> --steps N`. A non-zero numeric `--time`
  becomes the start time; the previous-step mesh flux (and hence the ddtCorr reference) is
  reconstructed from the omega table. If `phi` is present it is used directly (exact continuation);
  otherwise the corrected flux is rebuilt from U with the pcorr projection.
- Verification (U3_k020, continuous step 41 vs restart at t=0.004, 20 steps, dt=1e-4):
  max |restart − continuous| over 20 steps: **CL 0.0022, CD 0.00013, Cm 0.00079**
  (first step −0.0011; before the fix it was CL 6.28 at the first step).
  Static (motion none) U3 restart: CL max diff 3.2e-4. Cavity restart: profile diff 1e-5.
  `foamToVTK` on the written case (time 0.004) reads mesh + U,p,k,omega,nut,phi (rc=0).

### G2 — artifact-filtered usable-window summary (FIXED; window labeling added after lead review)

- Artifact rule (matching the reference `artifact_rule`): `t < 2e-3` ∪ `t ∈ [T_ramp, T_ramp + 3Δt]`
  ∪ `|CL|,|CD|,|Cm| > 5`. T_ramp comes from the case's omega table (first nonzero→zero transition),
  or from the ramp-mode duration.
- JSON: `artifact_index` (samples kept, not deleted), `summary` computed only on usable samples,
  plus `n_samples`, `n_usable`, `n_artifacts`, `summary_basis`, `artifact_rule`.
- **Lead-review follow-up (so the filtered summary cannot be read as full history):** `summary` now
  also carries `is_full_history` (false unless no usable sample exists / fallback), `window_start`,
  `window_end` (the usable window's first/last sample time) and a `note` saying the numbers are the
  artifact-filtered usable window; and a separate `summary_unfiltered` object holds the all-sample
  numbers (`CL_max`, `CD_max`, `Cm_min`, `Cm_max`, ...). U3_k020: `summary.CL_max = 3.2927` (usable),
  `summary_unfiltered.CL_max = 57.81` (startup spike, for transparency), `window_start = 0.0021`.
- U3_k020 (1599 steps): artifacts = 21 (19 startup + 2 at the ramp end), n_usable = 1578;
  **`summary.CL_max = 3.2927`** (reference 3.2827; previously 57.8 from the startup spike),
  `alpha_at_CL_max_deg = 24.588` (ref 24.400). Full-run RMSE vs reference unchanged:
  CL 0.0736 / CD 0.0345 / Cm 0.0345 (corr 0.988 / 0.994 / 0.987).

### G3 — read fvSolution solver tolerances and nNonOrthogonalCorrectors (FIXED)

- `foam_io` now records **intermediate** (`p`, `U`, `k`, `omega`) and **Final** solver entries separately.
- Solver resolution: CLI flag > case `fvSolution` relTol > built-in default.
  Intermediate: case `relTol` used directly (same relative-to-initial-residual meaning).
  Final with `relTol = 0`: use `max(tolerance, 0.1 × intermediate relTol)` as the relative target
  (documented mapping; our residual is an un-normalised L2 norm, so the OpenFOAM absolute
  normalised tolerance is not mapped 1:1). Test: cavity with `p relTol = 0.05` (was 0) gives
  p_iters = 16 on 5-step run vs the old fallback, i.e. the case value is in effect.
- `PIMPLE.nNonOrthogonalCorrectors = N` now re-solves the pressure equation N extra times with the
  refreshed non-orthogonal gradient (before the flux/velocity update). Test: `nNonOrthogonalCorrectors 1`
  on the cavity gives two pressure solves per corrector; U3 has 0 and is unaffected.
- `nOuterCorrectors` / `nCorrectors` / `pRefCell` / `pRefValue` / `relaxationFactors` (U, p) as before.

### G4 — throughput-jitter self-check (FIXED)

- `summary` now carries `ms_min`, `ms_median`, `ms_p95`, `ms_max`, `ms_std`, `jitter_ratio =
  ms_p95/ms_median`, `jitter_suspect` (true if ratio > 1.5 or max > 3×median) and a note.
- Per-step `ms` is also a data column. Verified on the latest full U3 run under external GPU contention:
  jitter_ratio = 9.0, `jitter_suspect = true`; on the clean runs (~20 ms/step) ratio ≈ 1.1, false.

## P2

### G8 — alpha_deg with `--motion none` (FIXED)

- Static angle now read from `<case>/case.spec.json` (`alpha_deg`), used when motion is disabled and
  as the base angle when a moving mesh is enabled. Test: cavity + `case.spec.json {"alpha_deg": 4}`
  with `--motion none` → `alpha_deg = [4.0, 4.0]`. U3 (`motion none`, no metadata) stays 0.

### G9 — Courant number (ADDED; difference vs README number resolved)

- Per step `Co = 0.5·dt·max_cell(Σ_faces|φ|/V)` (OpenFOAM `CourantNo` definition) in the series
  column `Co` and `summary.Co_max`.
- **Lead-review follow-up — diagnosis of "ours 9.67 vs README 3.2–3.6":**
  1. We checked the OpenFOAM run's own log (`G:\work\pp_unsteady\cases\U3_k020\log.foamRun`):
     `Courant Number mean / max` per step. Its **actual peak is 8.98 at t=0.1483**; the window maxima
     are 4.20 (0.002–0.01 s), 8.67 (0.01–0.04 s), 7.90 (0.04–0.08 s), 8.98 (0.08–0.16 s).
     The README's "U3 3.2–3.6" is not what the log shows — it is inconsistent with the reference's
     own run (likely an older run or a different quantity/subset). The valid reference for the
     same run is max Co ≈ 9.0, not 3.2–3.6.
  2. Our Co time history vs the OpenFOAM log, window maxima: 4.20 / 8.76 / 8.24 / 9.67 vs
     the log's 4.20 / 8.67 / 7.90 / 8.98 → same magnitude, within 1% / 1% / 4% / 7.7%.
     Window mean-of-max: ours 3.93 / 6.45 / 5.34 / 6.03 vs log 3.92 / 6.47 / 5.29 / 5.73.
  3. The formula and sampling match OpenFOAM (same `surfaceSum(mag(phi))/V`, dt, per-step max).
     The small remaining excess (≤ 8%, only in the hold phase) tracks our slightly different
     near-wall velocity field at the max-Co cell (our U field at t=0.08 vs OF: relL2 7.1%,
     max|U| 8.04 vs 7.77) — a flow-solution difference, not a formula/sampling bug.
  Conclusion: formula/sampling correct; README baseline corrected; residual ≤ 8% is near-wall
  velocity distribution in the separated phase.

### `--out` default (FIXED)

- Without `--out`, the result goes to `<cwd>/<caseName>.result.json` (no longer `<case>/result.json`).
  Verified: running `run --case cases/cavity_re100` from `build/core` writes
  `build/core/cavity_re100.result.json` and does not touch the case directory.

## P1

### G7 — steady SIMPLE mode (DONE)

- Enabled by `--steady` or automatically when `fvSchemes` ddt is `steadyState`.
- Numerics: ddt terms removed from momentum and k/omega equations (kernel `steady` flag); U implicit
  equation relaxation (`relaxationFactors.equations.U`); k/omega implicit relaxation
  (`equations.k`, `equations.omega`); pressure equation solved **unrelaxed**, flux updated from the
  unrelaxed solved p, then the **pressure field is relaxed explicitly**
  `p = p_old + alpha_p*(p_solved − p_old)` (`fields.p`, matching OpenFOAM `correctPressure()` +
  `p.relax()`); `PIMPLE/SIMPLE.nNonOrthogonalCorrectors` loop respected; per iteration:
  momentum predictor → pressure corrector(s) → p relax → U correction → turbulence correct.
  `t` column = iteration number; Co = 0 (steady); `alpha_deg` from `case.spec.json` or from
  `liftDir=(−sinα,0,cosα)` if absent (3D cases).
- Validation against OpenFOAM-12 (`foamRun`, upstream `sec2d_a0/a4`):
  - `sec2d_a0`, 320 iterations: ours CL 0.00250 / CD 0.01409 / Cm −0.00061 vs OF 0.00272 / 0.01410 /
    −0.00066.
  - `sec2d_a4`: iterations 40–80 mean |ΔCL| = 0.0006 (trajectory matches OF closely through ~160
    iterations); at 320 both are oscillating (ours 0.3895 vs OF 0.4271); at 700: ours CL 0.4109 /
    CD 0.03761 / Cm −0.00385 vs OF 0.41938 / 0.03799 / +0.00427 (CL −2.0%, CD −1.0%, Cm near zero
    and drifting in both).
- New BC support required by the 3D cases: `pressureInletOutletVelocity` (mapped to inletOutlet with
  the `value` vector as inlet value) and p `inletOutlet` (directional: inflow → fixed to `inletValue`,
  outflow → zero-gradient, `valueFraction = neg(phi)` as in OpenFOAM-12).

### G6 — 3D `calib4_v3` gate (DONE, ±5%)

- The 3D gate cases are `ste3d_glider_a0/a4/a8` (296,352 cells; `calib4_v3` CL(0/4/8) =
  0.14925 / 0.33408 / 0.51864; upstream README §4.1 confirms this is the `glider_f6_a*` steady
  rerun vs `calib4_v3.json`). There is no directory named calib4_v3 locally — it is the reference
  JSON, the cases are the three `ste3d_glider_a*` dirs.
- 320 steady SIMPLE iterations each (`build/core/ste3d_a{0,4,8}_ours.json`):
  | α | CL ours | CL v3 | Δ | CD ours | CD v3 | Δ | Cm ours | Cm v3 | Δ |
  |---|---|---|---|---|---|---|---|---|---|
  | 0 | 0.14915 | 0.14925 | −0.07% | 0.02397 | 0.02333 | +2.7% | −0.08129 | −0.08224 | −1.2% |
  | 4 | 0.33506 | 0.33408 | +0.29% | 0.03901 | 0.03823 | +2.0% | −0.09101 | −0.09194 | −1.0% |
  | 8 | 0.52429 | 0.51864 | +1.09% | 0.07427 | 0.07332 | +1.3% | −0.10178 | −0.1026 | −0.8% |
  → all within ±5% (gate 1 passes). Local OF rerun values (upstream README) are 0.149278 / 0.325213 /
  0.501083; ours differ +0% / +3.0% / +4.6% from those.

### G5 — LES validation (DONE at formula level + end-to-end)

- `include/fvmcfd/les.hpp` factors the Smagorinsky and WALE algebraic formulas into host/device
  helpers used by the GPU kernels; `tests/test_les.cpp` checks them against an independent numpy
  reference (pure shear, pure rotation, diagonal strain, generic gradient, zero gradient; cs²/cw²/Δ²
  scaling): 14/14 pass.
- End-to-end: `U3_k020 --motion none --turb smagorinsky|wale` (100 steps each) is stable, finite, and
  writes nut (`build/core/u3_les_smagorinsky/`, `u3_les_wale/`; nut max 5.45e-5 / 7.07e-6).
- Correction/update (see "G5 follow-up" below): OpenFOAM-12's LES Smagorinsky/WALE compute k
  algebraically from gradU (nut = Ck*delta*sqrt(k)); Smagorinsky with Ck=0.094/Ce=1.048 is equivalent
  to algebraic Cs=0.1678, and the WALE expression matches the published algebraic form, so a
  cross-code comparison IS like-for-like (done; see the follow-up section).

### Not done

- 3D transient benchmarks; `residualControl` early stop.
- The small-amplitude `C_L,q` "touchstone" note remains: same URANS/FVM model class reproduces the
  URANS bias; independent arbitration needs the LES/3D/convergence gates above plus the 12+ case
  regression.


## Post-verification fixes (after independent verify-p1)

The independent verifier (`reviews/verify_p1.md`) found and the main agent fixed:

- **E1**: `writeFields` wrote phi boundary values with the wrong index (`ph[startFace - nInt + k]`
  instead of `ph[startFace + k]`), so boundary phi was garbage/zero; steady restart from a written
  directory diverged. Fixed; verified: phi farfield 112/112 non-zero; steady a0 restart (10 steps
  from iteration 40) matches the continuous 50-step run: CL max|Δ| 2.5e-6, CD 1.6e-8, Cm 1.2e-6.
  Transient U3 restart max|ΔCL| 2.2e-3 (unchanged; residual is the first-step ddtCorr/history).
- **E2**: steady mode ignored `startTime_` for t / field-directory naming (`--time 20` gave t=1..5).
  Now `t = startTime_ + iteration`; verified `--time 40 --steps 10` outputs t=41..50.
- Minor: `--steady` in usage; steady disables artifact filtering with a matching `artifact_rule`;
  `is_full_history` true when no artifacts; added `--k-omega` (Leishman reduced frequency,
  k_peak = k_omega*A_rad) and JSON `meta.k_omega_leishman`; `--k` documented as k_peak.
- A2 (steady a0/a4 at 320 iterations vs OF): a0 CL 0.002504 vs 0.002723 (absolute 2.2e-4; CD exact,
  Cm abs 5e-5); a4@320 both codes are oscillating (OF README marks a4@320 not converged; run-to-run
  CL spread 0.011 from float reduction nondeterminism amplified in the limit cycle); at 700
  iterations CL -2.0%, CD -1.0%, Cm ~±4e-3 drifting in both. Not a gate; documented as an
  iteration-path sensitivity.


---

## 给后续 reviewer 的一行

**a4@320 不能当逐点回归基准**：320 迭代处两代码都在极限环/未收敛（上游 README 自标 a4@320「未收敛」），同一二进制同一输入跨运行 CL@320 分散 ~0.011（浮点归约非确定性被极限环放大；a0@320 仅 ~4.3e-5）。回归比对应取 700 迭代准收敛值（CL 0.41091 vs OF 0.41938，-2.0%；CD 0.03761 vs 0.03799，-1.0%）或迭代平均，稳定门用 G6 的 3D 闸与 U3 全时程。


## G5 follow-up: cross-code LES validation (Smagorinsky / WALE vs OpenFOAM-12)

Matched case: U3_k020 copy with `momentumTransport` -> `simulationType LES; LES { model Smagorinsky|WALE;
turbulence on; printCoeffs on; delta cubeRootVol; }`, controlDict endTime 0.03 (300 steps, dt 1e-4).
OpenFOAM-12 `foamRun` vs our solver, same mesh/BC/motion/schemes.

Notes established from OF-12 source: `cubeRootVolDelta` for 2D uses `sqrt(V/thickness)` (in-plane cell
area) = our 2D les delta; Smagorinsky (Ck=0.094, Ce=1.048) is algebraically equivalent to our
`nut=(Cs*delta)^2*sqrt(S2)` with `Cs=Ck^(3/4)*Ce^(-1/4)=0.1678` (run with `--cs 0.16784`); WALE
(Cw=0.325) has the same algebraic form as our les.hpp formula.

Results at t=0.03:
| model | CL OF | CL ours | CD OF | CD ours | Cm OF | Cm ours |
|---|---|---|---|---|---|---|
| Smagorinsky | 2.8278 | 2.8036 (-0.86%) | 0.9689 | 0.9597 (-0.95%) | -0.3257 | -0.3258 |
| WALE | 2.8614 | 2.8487 (-0.44%) | 0.9800 | 0.9756 (-0.45%) | -0.3201 | -0.3236 |

t>=0.002 series mean|diff|: |dCL| 0.037-0.040, |dCD| 0.0054-0.0057, |dCm| 0.0023-0.0024.
nut at t=0.03: corr 0.77 (Smag) / 0.59 (WALE); relL2 0.72 / 1.38 (pointwise differences large, same order of magnitude).
Artifacts: build/core/les_xchk_of{,_wale}/ (OF forceCoeffs + 0.03/nut), build/core/les_xchk_ours{,_wale}.json.


## G1 follow-up: sine-family 3-round restart (the original complaint)

Continuous reference: bench_sine_S3_k015_a6, 400 steps (t=0.4005-0.4405). Then 3 consecutive
restarts of 100 steps each, each from the previous round's written self-contained directory
(start times 0.4105, 0.4205, 0.4305):
- round 1 (0.4106-0.4205): CL max|d| 1.15e-3, CD 2.78e-4, Cm 3.90e-4
- round 2 (0.4206-0.4305): CL 1.80e-3, CD 1.99e-4, Cm 5.59e-4
- round 3 (0.4306-0.4405): CL 2.31e-3, CD 2.16e-4, Cm 6.25e-4
No spikes, no divergence. Artifacts: build/core/sine_{cont400,r1,r2,r3}.json and the dirs sine_cont_fd, sine_r1_fd, sine_r2_fd.
