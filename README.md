# GPU-FVM — AMD GPU (HIP) finite-volume CFD, OpenFOAM architecture

Two in-house solvers for AMD Radeon (gfx1200 / RX 9060 XT) in single precision, written from
scratch after the OpenFOAM architecture (no OpenFOAM source is used):

- **`fvmcfd/`** — 2D/3D incompressible RANS (k-ω SST) / LES solver, steady (SIMPLE) and
  transient (PIMPLE/PISO), arbitrary polyhedral `polyMesh` input, rigid-body rotating mesh,
  force coefficients, per-patch force / face-pressure CSV export.
- **`gpufvm/`** — VOF multiphase layer on top of fvmcfd (geometric VOF, PLIC, API + algorithm
  notes), used for the rotating eccentric two-phase gap studies.

## Contents

```
fvmcfd/
  src/  include/        solver sources (C++17 + HIP kernels)
  scripts/ tools/       build.ps1, benchmark and post-processing helpers
  tests/                unit tests (mesh_geom, foam_io, ldu, agmg, sst, les, cli)
  third_party/          small vendored helpers
  reviews/              design / audit notes
  cases/                small example cases (cavity, 2D bench)
  README.md             fvmcfd design + CLI reference
  AERO40_README.md      profiled init fix (BVH wall distance), robustness knobs,
                        per-patch force CSV, fan-speed ramp convergence record
gpufvm/
  src/  include/        VOF solver sources
  scripts/ tools/ probe/  build + regression + analysis scripts
  cases/                small VOF/poiseuille example cases
  *.md                  algorithm / acceptance / design notes
```

## Build (Windows)

Toolchain: VS Build Tools (MSVC 14.44) + HIP (ROCm 7.2 portable), device arch `gfx1200`.

```powershell
cd fvmcfd
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build.ps1        # -> build\fvmcfd.exe
```

Run needs `amdhip64_7.dll` on `PATH` (e.g. `E:\...\ROCm\7.2\bin`).

## Quick start (fvmcfd)

```powershell
build\fvmcfd.exe devices
build\fvmcfd.exe run  --case cases\cavity_re100 --steps 200 --out result.json
build\fvmcfd.exe run  --case <case> --steady --steps 500 --out result.json
build\fvmcfd.exe sweep --case cases\cavity_re100 --sweep sweep.json --outdir runs\s1 --jobs 4
```

Highlights added after the first release:

- **Wall distance is BVH-accelerated** (was O(nCells × nTris); 627k-tet case init
  733.7 s → ~4.4 s, single-step force bit-identical).
- Robustness knobs (env): `FVMCFD_RELAX_RAMP`, `FVMCFD_RELAX_RAMP_START`,
  `FVMCFD_WARMUP_UPWIND`, `FVMCFD_NONORTH_DEFER`, `FVMCFD_ROLLBACK`.
- `FVMCFD_PATCHFORCES=1` writes `patch_forces.csv` (pressure/viscous force+moment per boundary
  patch) and `face_p_<patch>.csv` (`x,y,z,area,p,Sfx,Sfy,Sfz`).

## Status / limitations

See `fvmcfd/README.md` §「明确未做」: no VOF inside fvmcfd (that is `gpufvm`), no compressible
flow, no sliding/deforming/adaptive mesh, no cyclic/AMI, no full wall-function set, no
residualControl early exit.

## Licence

Use as you like; no warranty.
