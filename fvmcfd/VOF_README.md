# fvmcfd two-phase VOF solver (`fvmcfd vof`)

InterFoam-style two-phase incompressible VOF on the fvmcfd HIP stack: bounded alpha
transport (explicit FCT/Zalesak limiter with TVD face values), interface compression,
variable-density momentum with gravity/hydrostatic split (`p_rgh`), PISO pressure
corrector with explicit non-orthogonal correction, single-precision GPU kernels.

## Command

```
build\fvmcfd.exe vof --case <dir> [--steps N] [--end-time T] [--dt D] [--time 0]
                     [--out result.json] [--write-fields <dir>] [--print-every N]
                     [--quiet] [--verbose]
```

`--out` defaults to `<case>/vof_result.json`. `--write-fields <dir>` writes the final
OpenFOAM-ASCII time directory (`alpha.water`, `U`, `p_rgh`, `rho`, `nu.water`).

## Case layout (OpenFOAM-12 incompressibleVoF style)

| file | content |
|---|---|
| `constant/polyMesh/{points,faces,owner,neighbour,boundary}` | ASCII mesh |
| `0/alpha.water` | phase-1 volume fraction (1 = phase 1) |
| `0/U`, `0/p_rgh` | velocity, hydrostatic-adjusted pressure |
| `constant/phaseProperties` | `phases (water air); sigma <mN/m>;` |
| `constant/physicalProperties.water` | `viscosityModel constant; rho 1000; nu 1e-6;` |
| `constant/physicalProperties.air` | `viscosityModel constant; rho 1; nu 1.5e-5;` |
| `constant/g` | `value (0 -9.81 0);` |
| `system/controlDict` | `startTime, endTime, deltaT, adjustTimeStep, maxCo, maxAlphaCo, maxDeltaT` |
| `system/fvSolution` | `PIMPLE { nCorrectors, nNonOrthogonalCorrectors, pRefCell, pRefValue, momentumPredictor }` and `alphaControls { nAlphaCorr, nAlphaSubCycles, cAlpha }` |

Supported boundary types: `U`: fixedValue/noSlip, zeroGradient, slip/symmetry, empty;
`p_rgh`: fixedValue, zeroGradient/fixedFluxPressure, empty; `alpha`: fixedValue,
zeroGradient, empty. All-wall cases need `pRefCell` in `fvSolution`.

`alphaControls.cAlpha` sets the interface compression coefficient (`alpha_f +=
cAlpha*sign(phi)*alpha_lin(1-alpha_lin)*nHatf/|Sf|`); 0 switches compression off.
When enabled, compression is applied on the interface band `0.05 < alpha_f < 0.95`
(clamped); `nAlphaSubCycles * nAlphaCorr` sub-steps transport alpha per time step.

The phase-1 rheology hooks (`muPhiGammaVoF*`, Quemada/Herschel-Bulkley/DST) exist in
the reader but the standard `viscosityModel constant` path is the regression-tested one.

## Numerics (default path)

- alpha: `ddt(alpha)+div(phi,alpha)+div(phi_c,alpha(1-alpha))=0` explicit FCT, upwind
  low-order + vanLeer high-order + Zalesak limiter, clamp to [0,1].
- properties: `rho = alpha*rho1+(1-alpha)*rho2`, `mu = alpha*rho1*nu1+(1-alpha)*rho2*nu2`.
- momentum: implicit upwind convection of `rho*U`, implicit variable-mu laplacian
  (transpose term optional), `-grad(p_rgh) - gh*snGrad(rho) + sigma*K*grad(alpha)`
  body-flux split, Euler transient, BiCGStab multi-colour SGS.
- pressure: `div(rAUf grad p_rgh) = div(phiHbyA)` with `rAU = 1/A_P`, PCG + SGS
  (or AGMG with `GPUFVM_USE_AGMG=1`), `pRefCell` pinned to the current value.
- adaptive `dt` from `maxCo`, `maxAlphaCo`, `maxDeltaT`.

## Regression

`tools/check_vof.py` (part of `tools/run_all_checks.py`) runs
`cases/vof_dambreak` (unit-square 32x32 cavity, left-half water column, gravity) for
40 steps and checks: run completes finite, `alpha in [0,1]`, volume-weighted alpha and
mixture mass drift < 1 %, water-phase velocity develops, interface compression active.

`tools/make_vof_case.py` regenerates that case from the cavity mesh.
