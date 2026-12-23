# fvmcfd · AERO40 3D 平滑网格诊断记录（IrisCode，2026-12-22）

## exe 版本

| exe | 内容 |
|---|---|
| `build/fvmcfd.exe` | **当前**：BVH wallDistance + 鲁棒性旋钮（= `fvmcfd_bvh.exe`，同一 SHA） |
| `build/fvmcfd_bvh.exe` | 同上 |
| `build/fvmcfd_prebvh.exe` | BVH 之前的版本（原 fvmcfd.exe 备份，1872384 B，12-22 17:43） |

## 1. 初始化 profiling（627,255 tets = smooth3d）

scratch 副本：`D:\_c_offload\default-workspace\aero40_work\smooth3d`（从
`rc-bt-36-mm-3s-3000\aero\cfd\cases\smooth3d\case` 拷 constant/system/0，不改 active case）。
fvSolution/fvSchemes 与 active 一致（p 0.1、U/k/ω 0.3、nNonOrth 2、upwind、cellLimited 1）。

| 跑法 | 墙钟 | 日志 done | 结论 |
|---|---|---|---|
| `fvmcfd_prebvh.exe` 1 step | **735.3 s** | 1.599 s | init ≈ **733.7 s** |
| 同上 + `FVMCFD_NO_AGMG=1` | 648.5 s | 0.191 s | AGMG 只占 ≈ **85 s** |
| `fvmcfd_bvh.exe` 1 step | **6.2 s** | 1.779 s | init ≈ **4.4 s**（~165×） |

**元凶**：`mesh_geom.cpp` 的 wallDistance 原为 O(nCells×nTris) 暴力（627255 × 305676 个
fan 三角 ≈ 1.9e11 次 closestPointOnTriangle，仅 AABB 早退）。改成 **BVH**（median split +
branch&bound 最近三角形）后 init 733.7 s → 4.4 s；单步力逐位一致（CL 0.05666 / CD 0.00546 /
Cm 0.00723 与旧版相同）。

基线命令：
```powershell
$env:PATH = "E:\gpuoff\msi_scratch\PFiles64\AMD\ROCm\7.2\bin;$env:PATH"
fvmcfd\build\fvmcfd.exe run --case aero40_work\smooth3d --steps 1 --out aero40_work\prof_1step_bvh.json
```
结果 JSON：`aero40_work\prof_1step_bvh.json`（BVH，6.2 s）/ `prof_1step.json`（pre-BVH，735 s）/
`prof_1step_noagmg.json`（no-AGMG，648 s）。

## 2. 鲁棒性旋钮（env，默认全关 → 默认行为与之前一致）

| env | 含义 |
|---|---|
| `FVMCFD_RELAX_RAMP=<N>` | 前 N 步把 p/U/k/ω 松弛因子从 `FVMCFD_RELAX_RAMP_START` 线性 ramp 到 1.0×目标 |
| `FVMCFD_RELAX_RAMP_START=<f>` | ramp 起始系数（默认 0.5；0.3=从 3 折起） |
| `FVMCFD_WARMUP_UPWIND=<N>` | 前 N 步强制对流动量 upwind（`convUe=0`），之后回算例设置 |
| `FVMCFD_NONORTH_DEFER=<N>` | 前 N 步 `nNonOrthogonalCorrectors=0`，之后回算例设置 |
| `FVMCFD_ROLLBACK=1` | 每步末检查 U/p/k/ω 是否非有限：坏则回滚到上一步备份、relaxScale×0.5 重试该步（最多到 scale<1e-3 才停） |

（`relaxScale` 也乘进 ramp 之后的因子；rollback 时上面的成品 exe 会打印
`[rollback] step ... non-finite -> restored ...`。）

## 3. 首轮鲁棒性读数（scratch，fan=10 的 smooth3d）

| 设置 | 结果 |
|---|---|
| 原字典（nNonOrth 2, p .1, U/k/ω .3, upwind） | 我们的 1 step 基线：正常（CL 0.0567）；500 步在 iter44 NaN（aero 记录的 u15 同族） |
| **`nNonOrthogonalCorrectors 0`**（改 fvSolution，其它不变） | **iter 43 NaN**（不是非正交修正的问题） |
| `RELAX_RAMP=80 START=0.3` + `NONORTH_DEFER=30` + `ROLLBACK=1` | 60 步无 NaN（CL 8.95 CD 110.8）；**200 步仍无 NaN 但 CL 137 / CD −1188 发量级散**（未收敛） |

→ 结论（暂）：非正交修正不是唯一/主要元凶；浅松弛 ramp + 非正交延迟 + 回滚能防 NaN
但不给收敛。下一步试：伪瞬态/局部时间步、k/ω 源项限幅、p 求解器初值/AGMG 参数。


## 4. C：每 patch 分组力/力矩 + 面级 p CSV（env `FVMCFD_PATCHFORCES=1`）

```powershell
$env:FVMCFD_PATCHFORCES='1'
fvmcfd\build\fvmcfd.exe run --case <case> --steps N --out <dir>\result.json
```
运行时写两份 CSV 到 `<out>.json` 同目录：
- **`patch_forces.csv`**（每步每 patch 一行）：
  `step,t,patch,fx_p,fy_p,fz_p,mx_p,my_p,mz_p,fx_v,fy_v,fz_v,mx_v,my_v,mz_v`
  `_p`=压力贡献、`_v`=黏性贡献；力矩绕 forceCoeffs 的 `CofR`；覆盖 **所有边界 patch**
  （body/ambient/sym/ground/fan…，不受 forceCoeffs patches 过滤；mask 旁路已做）。
- **`face_p_<patch>.csv`**（末步逐面）：`x,y,z,area,p`（p = p 场的面值）。
  `area` 是面面积（面积加权/覆盖率/Δp 分布可自行做）。

注意：`patch_forces.csv` 每步追加（同 dir 跑多步会累加；每次新 run 前删掉旧文件）。


## 5. fan 速度逐级 ramp（3→5→7→10→12→15→20）结果（2026-12-22 晚，scratch smooth3d 627k）

设置：原字典 fvSolution（p 0.1 / U,k,ω 0.3, nNonOrth 2）+ fvSchemes upwind + kOmegaSST。每段 100 步，段之间用 `--fields-dir` 存档 → 改该时段 U 的 `fan fixedValue`（nonuniform 2488 个 (0 0 V)）→ `--time N` 续算。

| 段（步） | fan | NaN | CL_end | 备注 |
|---|---|---|---|---|
| 0→100 | 3 | 0 | 0.743 | 直接起稳 |
| 100→200 | 5 | 0 | 2.062 | |
| 200→300 | 7 | 0 | 4.294 | |
| 300→400 | 10 | 0 | 9.676 | 瞬态；400→700 后 CL 8.926，last-100 drift 0.134% |
| 100→200(700→800) | 12 | 0 | 13.17 | 瞬态 |
| 800→900 | 15 | 0 | 20.36 | 瞬态 |
| 900→1000 | 20 | 0 | 37.26 | 瞬态；1000→1400 后 CL 35.52 CD 0.0072，last-100 drift **0.0205%** |

关键读：
- fan=10 从 0 初场直接起必炸（iter43–44 NaN）；**3→5→7→10 逐级 restart 就能活**，10 在 100 步后 CL≈8.93 稳定（last-100 drift 0.134%）。
- **20 也能上**：12→15→20 逐级后 100 步瞬态，续 400 步收敛到 **CL 35.52 / CD 0.0072，last-100 drift 0.0205%**。
- 低松弛（p .05 / U .1）反而在 fan=3 150 步 NaN（CL −5338@100）；原字典 0.1/0.3 才是对的。
- fan=20 收敛场 per-patch CSV（`FVMCFD_PATCHFORCES=1`）在：
  `aero40_work/pf_u20_1400/`（`patch_forces.csv` + `face_p_*.csv` 5 个 patch）
  fan=10 收敛场（time 700）在 `aero40_work/pf_u10_700/`。
- 场存档：`aero40_work/stage_u20c/1400/`（fan=20 收敛场），`stage_u10c/700/`（fan=10 收敛场）。
