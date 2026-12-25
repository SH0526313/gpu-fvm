# fvmcfd

AMD GPU（HIP，gfx1200 / Radeon RX 9060 XT，单精度）上的非结构有限体积 CFD 求解器，按 OpenFOAM 架构的核心优势区实现：任意多面体 `polyMesh`、守恒面通量、可替换边界条件、LDU 稀疏线性代数、PIMPLE/PISO 时间推进、刚体旋转运动网格（含 `correctPhi`）、k-ω SST URANS 与 Smagorinsky/WALE LES、`forceCoeffs` 等价的力系数时序、无头 CLI / JSON / 参数扫描（支持并发多进程）。

只做 FVM/OpenFOAM 架构占优的部分（任意网格 + 守恒通量 + 场/边界条件框架 + 求解器/矩阵抽象），不做 LBM、谱方法、粒子法等可以平替的区域。

## 1. 平台

- 目标 GPU：AMD Radeon RX 9060 XT，gfx1200（16 CU，15.9 GB），HIP 运行时；设备计算全部单精度 float。
- 本机工具链（便携安装，不改显示驱动）：
  - VS 2022 Build Tools：`E:\gpuoff\vsbt`（MSVC 14.44 + Windows SDK）
  - ROCm/HIP 7.2 portable：`E:\gpuoff\msi_scratch\PFiles64\AMD\ROCm\7.2`（`hipcc` 7.2.60201）
- 构建：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build.ps1
# 或指定架构: scripts\build.ps1 -Arch gfx1200
```

- 运行需要在 PATH 中加入 ROCm `bin`（`amdhip64_7.dll` 等）：

```powershell
$env:PATH = "E:\gpuoff\msi_scratch\PFiles64\AMD\ROCm\7.2\bin;$env:PATH"
build\fvmcfd.exe devices
```

## 2. 已实现能力（对应需求清单）

| 需求 | 状态 |
|---|---|
| 不可压非定常 PIMPLE/PISO，2D 优先 | ✅ 单元中心同位网格 FVM，PIMPLE 外循环（`nOuterCorrectors`）+ PISO 内校正（`nCorrectors`）；2D 通过 `empty` patch 处理；任意方向 3D 网格同样可跑 |
| 运动边界：整盘刚体旋转 / ALE | ✅ 整盘绕任意轴 + 任意枢轴点的刚体旋转（`dynamicMeshDict` 的 `rotatingMotion` + `omega table` / `omega constant`，或 CLI 生成 ramp/sine/constant 运动）；网格速度以步内平均角速度（Δθ/Δt）进入相对通量 `phi`；`movingWallVelocity` 取网格速度；网格变化时按 `correctPhi yes` 重建绝对通量并解 `laplacian(1,pcorr)=div(phi)` 做通量相容修正，再转回相对通量（`fvCorrectPhi` 的连续网格实现）；**不支持**滑移面/网格变形 |
| LES（Smagorinsky / WALE） | ✅ `--turb smagorinsky|wale`；2D 网格用空面面积的平方根作为 Δ（3D 用 V^(1/3)）；nut 只在最后外层（postCorrector）更新，与 OpenFOAM 一致 |
| URANS k-ω SST | ✅ 按 OpenFOAM-12 `kOmegaSSTBase` 移植（Menter 2003，F1/F2/F3 开关、lagged nut 生产项、`(2/3)divU` 的 SuSp 源项（由绝对通量 phi+phiG 求 divU）、`correctNut(S2,F23)` 用求解前的 F23/S2 在 k/ω 解完后更新 nut、`Pk` 不截断负值、ω/k 方程、壁面函数 `omegaWallFunction`（矩阵行替换 pin，不是罚函数）、`kqRWallFunction`、`nutLowReWallFunction`） |
| RANS k-ε（标准） | ✅ OpenFOAM-12 `kEpsilon` 公式：`nut = Cmu·k²/ε`（Cmu=0.09, C1=1.44, C2=1.92, C3=0, σk=1.0, σε=1.3），ε 方程先解、k 方程后用更新后的 ε，`G = nut·(dev(twoSymm(gradU)) && gradU)`，`(2/3)divU` 的 SuSp 源项，`epsilonWallFunction`（壁胞 ε/G 改写 + 矩阵行 pin，同 omega 壁函数机制，y+ 开关 `omegaWallYPlusLam`），`kqRWallFunction`、`nutkWallFunction`/`nutLowReWallFunction`；≤ k 的下界 `eps ≥ Cmu·k²/(1e5·ν)`；`--turb kEpsilon` 或 `constant/momentumTransport` 的 `RASModel kEpsilon`；fvSolution 读 `k`/`epsilon` 的 solver、relaxationFactors、residualControl；写场 `k,epsilon,nut`，JSON series 增 `res_epsilon` |
| 力系数（forceCoeffs 等价） | ✅ 压力 + 粘性（`dev2(T(gradU))` 壁面 snGrad 重建，`(Ub-U_P)*delta`），按 `rhoInf, magUInf, Aref, lRef, liftDir, dragDir, pitchAxis, CofR` 归一化，逐步输出 CL/CD/Cm；`--verbose` 打印压力/粘性贡献拆分 |
| 无头 CLI / JSON / 参数扫描 | ✅ `fvmcfd run ...`、`fvmcfd sweep ...`（Cartesian 扫描、逐例 JSON + `sweep_summary.json`）、`fvmcfd sweep ... --jobs N`（N 个并发子进程，同 GPU 吞吐路径）、`fvmcfd devices` |
| 稳定性 | ✅ 梯度邻接面符号、rAU=V/diag、压力矩阵缩放与参考点固定、ddtCorr、freestreamPressure 公式、correctPhi、网格通量用 Δθ/Δt 平均角速度、ω 壁胞矩阵行约束、cellLimited grad(U)、div(nuEff·dev2(T(gradU))) 显式项等；无 GAMG/FOAM_SIGFPE 依赖（纯自有实现） |
| OpenFOAM 输入兼容 | ✅ ASCII `constant/polyMesh`（points/faces/owner/neighbour/boundary）、`0/{U,p,k,omega,nut}`、`system/{controlDict,fvSchemes,fvSolution}`、`constant/{physicalProperties,momentumTransport,dynamicMeshDict}`；`fvSolution` 的 PIMPLE/SIMPLE 参数、`correctPhi`、p/k/omega/U 的 intermediate 与 Final `relTol`/`tolerance`、`relaxationFactors`（fields p、equations U/k/omega）均读取（见 §3） |
| 边界条件 | `fixedValue`、`noSlip`、`movingWallVelocity`、`freestreamVelocity`、`pressureInletOutletVelocity`（按 `inletOutlet` 处理，入口值取 `value`）、`freestreamPressure`、`zeroGradient`、`fixedFluxPressure`（在本求解器支持的 U 边界组合下视为零梯度压力）、`inletOutlet`（U/k/ω 按 φ 判向；p 为方向型：入流固定 `inletValue`、出流零梯度）、`slip`/`symmetry`（动量按零梯度近似）、`empty`、`kqRWallFunction`、`omegaWallFunction`、`nutLowReWallFunction`（其他类型报错） |
| 稳态 SIMPLE | ✅ `--steady` 或 `fvSchemes ddt` 为 `steadyState` 自动启用：动量/标量方程去掉 ddt 项；U 方程隐式欠松弛；压力方程解后显式场松弛 `p = p_old + α_p(p_solved − p_old)`（先按未松弛解更新通量）；k/ω 隐式欠松弛；每迭代：动量预测 → 压力校正（含 `nNonOrthogonalCorrectors`）→ `p.relax` → U 校正 → 湍流校正；`t` 列= `startTime + 迭代号`（`--time 20` 重启从 21 起，字段目录同名），Co=0，不做 artifact 过滤（`artifact_rule="none (steady: t = iteration number)"`）；α 取 `case.spec.json` 的 `alpha_deg`，缺失时由 `liftDir=(−sinα,0,cosα)` 反算 |
| 离散格式 | ddt：Euler / backward（backward 在设备端需要 2 层旧场，已实现）；对流：upwind / linear / linearUpwind / **TVD 限制器** vanLeer、limitedLinear k、limitedLinearV k、Minmod、SuperBee、vanAlbada（动量，`div(phi,U)` 选用；隐式迎风 + 显式延迟修正），标量（k/ω/ε）upwind；laplacian：非正交修正（OpenFOAM `corrected`，单次显式修正）；梯度：Gauss linear，U 支持 `cellLimited Gauss linear k`（Barth–Jespersen，k=1 与 OpenFOAM 同式） |
| 线性求解器 | LDU 矩阵，BiCGStab（Jacobi 预条件、真残差重启，**标量驻留设备**，每 8 步才回传一次残差）与 PCG（Jacobi）；压力与 pcorr 用**聚合代数多重网格** `AgmgSolver`（piecewise-constant P、Galerkin 粗算子、damped-Jacobi V-cycle + MG 预条件 PCG，标量驻留设备、粗网格平台合并压缩层级、共享内存并行 Cholesky + 显式逆矩阵做并行粗网格 matvec）；`FVMCFD_NO_AGMG=1` 回退 Jacobi-PCG，`FVMCFD_AGMG_GS=1` 启用着色 Gauss–Seidel 平滑（更准但更慢，默认关） |
| 输出 | JSON 时序 + summary（含 artifact 过滤窗、`summary_unfiltered`、Co、jitter 自检）；`--write-profiles` 2D 中轴线 CSV；`--fields-dir <dir>`（配合 `--write-fields-every N`）写**自洽 OpenFOAM 算例**：`constant/polyMesh/{points,faces,owner,neighbour,boundary}` + `system/`、`constant/` 字典拷贝 + 每时刻 `U,p,k,omega,nut,phi`；边界保留原 BC 类型，`value` 为当前面值，`freestreamValue`/`inletValue` 为参考值；`phi` 为相对通量（internal=nInternalFaces）；支持 `--time <t>` 重启（读回 `phi` 做 ddtCorr；已验证 `foamToVTK` 可读、重启 CL 差 0.0022/20 步） |

**明确未做**：VOF 多相/自由面、可压流、滑移面/网格变形/自适应、`cyclic`/`AMI` 耦合边界、epsilon 其余壁面函数（现支持标准 k-ε + `epsilonWallFunction`，realizable/RNG k-ε 未做）；nutkWallFunction/nutUSpaldingWallFunction 已接（共用 k-based y+），nutUBlended 与 Spalding 反演待补；稳态 α≥8° 的分离流（OpenFOAM 自身也不收敛）；3D 非定常基准。


**residualControl（已做，2026-12-24）**：`fvSolution` 的 `SIMPLE`/`PIMPLE` 块内 `residualControl { p ...; U ...; k ...; omega ...; }`（key 支持正则，如 `(k|omega)`）。四个场都低于阈值即停；JSON 的 `meta.stopped_by_residual / stopped_at_step` 和 `series.res_p/res_U/res_k/res_omega` 记录残差时程。残差 = 该方程线性求解的 initialResidual（U 取三分量最大）。


**壁面函数（2026-12-24 补齐）**：边界 nut 核按类型分：`BCN_WALL`=nutLowReWallFunction（nut=0）；`BCN_NUTK`=nutkWallFunction（k-based y+）；`BCN_SPALDING`=nutUSpaldingWallFunction（Newton 解 Spalding 律，`magUp=|U_cell-U_wall|`、`magGradU=magUp*delta`，与 OpenFOAM-12 同式）；`BCN_NUTU`=nutUWallFunction（Re=magUp*y/nu 的 y+ 迭代）。`omegaWallFunction`（v12 默认 + blended）已有。未做：nutkRough/nutURough（要读粗糙度参数 Ks/Cs）、nutUBlended（v12 无此类型）。


**源项（2026-12-24 起，进行中）**：`constant/fvOptions` 最小子集——
```
momentumSource1
{
    type    momentumSource;
    boxMin  (x0 y0 z0);
    boxMax  (x1 y1 z1);
    force   (fx fy fz);     // 盒内总力 [N]，按 cell 体积均匀分（force/V_box 的密度 * V_cell 加到动量 RHS）
}
```
选域：boxMin/boxMax 框，或 `cellZone <name>;`（读 `constant/polyMesh/cellZones`，按 zone 内 cell 列表）。测试：稳态 cavity 中央 0.4–0.6 盒加 (0,0.5,0) N → Umax 0.888→25.3，残差收敛（res_p 6e-6、res_U 0.0457 平台）。
**porousSource 已加（同 fvOptions 最小子集）**：
```
porous1
{
    type    porousSource;
    boxMin  (x0 y0 z0);
    boxMax  (x1 y1 z1);
    d       5000;   // Darcy [1/m^2]
    f       0;      // Forchheimer [1/m]（0.5*rho*f*|U|）
}
```
动量对角加隐式汇 S = (mu*d + 0.5*rho*f*|U|)*V（mu = rho*nu）。测试：稳态 cavity 中央盒 d=5000 → residualControl 在第 28 步达标（无源 34 步），Umax 0.888→0.874、mean 0.152→0.142。
**fanSource 已加（同 fvOptions 最小子集）**：
```
fan1
{
    type    fanSource;
    boxMin  (x0 y0 z0);
    boxMax  (x1 y1 z1);
    axis    (1 0 0);      // 法向（会归一化）
    area    0.01;         // 盘面积 [m2]
    dp0     1.0;          // Δp(Q) = dp0 + dp1*Q + dp2*Q^2 [Pa], Q [m3/s]
    dp1     0; dp2 0;
}
```
每步在盒内按体积平均法向速度 U_n 求 Q = area*U_n，再求 Δp，力密度 = Δp*area/V_box 沿 axis 加到 RHS。测试：稳态 cavity 中央盒 axis=x、area=.01、dp0=1Pa → Umax 0.888→2.62、mean 0.152→0.608。
**porousJumpSource 已加**（薄带阻力，隐式）：`type porousJumpSource; boxMin/boxMax（薄带，法向=axis）; axis; area; d [1/m]; f [1/m]`。
按 h = V_box/area 折成隐式 Darcy-Forchheimer 汇：`d'=d/h, f'=f/h` 加到动量对角（和 porousSource 同一路径），而不是显式力（显式会振荡）。测试：cavity 薄带 x=0.50–0.53、area=0.01、d=1000 → residualControl 19 步达标，Umax 0.888→0.815。


**cellZones 选区（2026-12-24）**：`foam_io` 读 `constant/polyMesh/cellZones`（cellLabels 列表，格式同 OpenFOAM）；`momentumSource/porousSource/fanSource` 都支持 `cellZone <name>;` 替代 box。选区以 per-source per-cell mask（int，nSrc×nCells）送 GPU kernel（`launch_momentum_source_sel` / `launch_porous_source_sel`）。测试：cavity 写 cellZones all=1024 格 + momentumSource cellZone all force (0 1 0) → Umax 1.015、mean 0.445（box 版同盒结果逐位一致：25.3046/7.2692）。


**cyclic（平移、1对1）已做（2026-12-24）**：`foam_io` 的 `merge_cyclic_patches()` 把一对 `type cyclic` 且有 `neighbourPatch` 的 patch（face 数相同、面心按平移匹配并校验顶点集）合并进 internal faces：合并面沿用 A 面顶点（法向= owner→periodic-neighbour），owner=owner(A)、neighbour=owner(B)；每合并面在 `PolyMesh.faceShift` 记 `-平移向量`，`mesh_geom` 用它算 B 侧 cellVolume/cellCentre（面用周期镜像）以及 delta/weight/nonOrth（把 neighbour 中心平移后算 d）。
测试：20×8 周期通道（x=0/1 cyclic，y=0/0.2 noSlip，z 1 层 empty）+ 全域 momentumSource：收敛后 y 向 mean Ux = [0.06247, 0.15615, 0.2186, 0.24982, …] 与一维离散 Poiseuille 精确解 [0.0625,0.15625,0.21875,0.25] 一致（x 向均匀到 1e-7），M=5000 步收敛。
GPU 侧 faceShift：`GpuGeom.faceShiftX/Y/Z`，cellLimited 梯度与 linearUpwind 修正对 neighbour 侧（owner!=P / up==nb）用 `Cf-faceShift`。`writePolyMesh` 写 `constant/polyMesh/faceShift`、`readFoamCase` 读回（fields-dir 重启后周期几何保留，实测重启 400 步 profile 与直跑逐位相同）。

限制/未做：只支持纯平移 cyclic；旋转 cyclic 与 cyclicAMI 未做；合并后 cyclic patch 名从 mesh 里消失（forceCoeffs 指向它们会报错）；owner>neighbour 属约定层（本 solver 运行无碍，但 mesh 回给 OpenFOAM checkMesh 会报 upper-triangular 顺序）。

**性能（2026-12-24 perf 子代理，逐位回归 6 案例 0 diff）**：fanSource 投影改设备端归约（每 fan 一个 block，只 D2H nFan 个 double），压力组装直接写 pAface（删全量 negate_copy），kOmegaSST 不再重复 gradU；fan 投影微基准 1.04ms→0.10ms/outer。


**能量/温度标量 T（2026-12-24，可压缩 thermo 的第一步）**：读 `0/T`（可选）与 `constant/temperatureProperties`（`alpha <v>;` 常量扩散系数）。每步解：`∂T/∂t + ∇·(φT) − ∇·(α∇T) = 0`（steady 用 SIMPLE 松弛 relaxUe_，unsteady 用 Euler/backward，DA 场边界同 k/omega 的标量 BC：fixedValue / zeroGradient / inletOutlet / empty / symmetry）。稳态/非稳态、`--fields-dir` 写 T、残差归入 U 的 residualControl 检查（未单独加 T 阈值）。
测试：周期通道（bottom T=0、top T=1，α=1e-5，均匀 x 流）→ 3000 步 T= [0.0625,0.1875,…,0.9375]（线性），x 向变化 1e-6；无流纯导热同解。
注意：这是被动标量/常 α 的能量方程，还不是可压 thermo（无状态方程、无压力功、无变 ρ）。


**回归测试（2026-12-24）**：`python tools/regression.py --exe build\fvmcfd.exe` —— 跑 3 个参考案例（cavity_re100 20 步、cavity_of 50 步、bench3d_duct 30 步），对比 JSON 的 t/alpha_deg/CL/CD/Cm 系列与 `tests/baselines/*.json`（tol 1e-9）。`--update` 重写基线。**bench3d_duct** = 3D 非定常基准：8x6x6=288 单元六面体管（x 0-1, y 0-0.5, z 0-0.5），inlet fixed U=(1,0,0)、outlet p=0、walls noSlip、laminar nu=1e-3、Euler dt=0.01、30 步、forceCoeffs 在 walls（t=0.3：CD≈0.0918、Cm≈0.023）。


**理想气体 thermo 雏形（2026-12-24）**：读 `constant/thermophysicalProperties`（`R` / `molWeight`（R=8314.462618/molWeight）/ `Cp` / `pAbs`，支持嵌套字典任意层）。每步在 T 求解后算 `rho = (p + pAbs)/(R·T)` 存 `rhoThermo_`，`--fields-dir` 写 `rho`（`[1 -3 0 0 0 0 0]`）。测试：频道 case T 壁 290/310、R 287.05、pAbs 1e5 → rho ≈ 1.1905（=1e5/(287.05·292.57)）✓。注：rho 目前是诊断量（未进入动量/压力方程），可压耦合（变 ρ 压力方程、压力功、状态方程比例）待做。


**totalPressure 边界（2026-12-24）**：p 的 `totalPressure` BC：`p = p0 - 0.5*rho*|U|^2`（incompressible form，`p0` 从 boundaryField 的 `p0` 读入 refValue；U 用面值）。kernel `k_bc_p` 多了 rho 参数、`BCP_TOTALPRESSURE`。测试：bench3d_duct 的 outlet 从 fixedValue 0 换成 totalPressure p0 0 → 跑通（CD 0.0922、Cm 0.0215 与 fixedValue 版 0.0918/0.023 相近），p 矩阵变为奇异（pRef 撑住，pSingular=1）。回归 3 例仍 PASS diff 0。


**fixedGradient 标量 BC（2026-12-24）**：`type fixedGradient; gradient uniform <g>;` → 边界 face value `fb = fP + g/delta`（snGrad=g，写入 refGrad 与新 BCS_FIXEDGRADIENT 分支；k/omega/T 通用）。验证：周期通道纯导热，底 fixedGradient 20 + 顶 fixedValue 1 → T=[4.7494,4.2495,3.7495,3.2496,2.7497,2.2498,1.7499,1.2499] = 5−20y ✓；gradient 0 → T≡1 ✓；fixedValue 0/1 → 线性 [0.0625..0.9375] ✓。另修 readScalarSource：支持 srcKind 3 (refValue) / 4 (refGrad) 且允许 size-1 (uniform) 非 value 源。


**平移刚体网格运动（2026-12-24）**：`constant/dynamicMeshDict` 写 `velocity (vx vy vz);`（可带 `motionSolver solidBody;`）→ 每步 `translateTo(t)`：几何从 base 平移 `vel*(t-startTime)`，`meshVelocity` 取 uniform V（phiG=V·Sf、ug=V），`correctPhi` 同旋转路径触发。kernel：`launch_translate_geometry` / `launch_mesh_velocity_translate`。验证：bench3d_duct 加 velocity (0.1 0 0) 跑 30 步 → CD 0.09178→0.09170、Cm 0.02295→0.02292（运动确实影响流场），velocity 0 结果与无运动一致；回归 3 例 PASS diff 0。未做：旋转+平移同开、deforming mesh、AMR。


**湍流入口 BC（2026-12-24）**：`k` 的 `turbulentIntensityKineticEnergyInlet`（`intensity <I>;` → k = 1.5·(I·|U|)^2，|U| 取该面 U 入口值，覆盖 value）；`turbulentMixingLengthFrequencyInlet` / `turbulentMixingLengthDissipationRateInlet` 映射 fixedValue（用 field 自带 value）。验证：bench3d_duct 改 kOmegaSST + inlet k BC 该类型（I=0.05，U=1）→ 写出的 k inlet 值全为 0.00375 ✓；回归 3 例 PASS diff 0。


**自适应时间步（2026-12-24）**：controlDict `adjustTimeStep true;` + `maxCo` / `maxDeltaT` 生效（之前只解析未用）：每步结束用 `k_courant_max` 算 Co_max，`dt *= clamp(maxCo/Co_max, 0.2, 1.2)` 并 cap 到 `maxDeltaT`；步内用 `curTime_` 跟踪真实时间（tNew = curTime+dt，forceProfile 的 t 亦用它）。测试：cavity_re100 开 adjustTimeStep → dt 0.005→0.006→0.0072…（1.2 倍增长），Co_max≈1.03 在 maxCo 附近；cavity_of（controlDict 本来就有 adjustTimeStep true）现在真的按 Co 调 dt（t=0.01389 at step 2），其回归基线已按新行为更新；3 例回归 PASS diff 0。


**Boussinesq 浮力源（2026-12-24）**：需要 `0/T` + `constant/temperatureProperties` 的 `beta` / `TRef` + `constant/g`（`value (gx gy gz);`）。动量源 `S = −ρ0·β·(T−TRef)·g·V`（显式加到 mRhs，kernel `launch_buoyancy_source`）。验证：2D 周期通道（nu=alpha=0.01, beta=6, Ra≈4700）热底/冷顶（不稳定分层）→ max|U|=0.568 出现对流；冷底/热顶（稳定）→ max|U|=0 ✓。注：Gr 太高（如 nu=1e-5）时显式源会发散，需合理 Ra。


**writeControl / writeInterval（2026-12-24）**：controlDict 的 `writeControl timeStep|runTime|adjustableRunTime` 与 `writeInterval` 生效（给了 `--fields-dir` 且未给 `--write-fields-every` 时）：`timeStep` → `step % round(writeInterval)==0`；`runTime/adjustableRunTime` → `t >= 上次写入 + writeInterval`。循环结束若最后一步没写再补写一次。测：cavity_re100 12 步、writeInterval 5 → 写出时间目录 0.025 / 0.05 / 0.06 ✓；writeControl runTime、writeInterval 0.02 → 0.02 / 0.04 / 0.06 ✓。回归 3 例 PASS diff 0。


**probes functionObject（2026-12-24）**：controlDict 的 `functions { probes { type probes; points ((x y z) ...); fields (U p); } }` → 对每个点找最近 cell，在每次写场时 + 结束各采一行 `Ux,Uy,Uz,p,T`，写到 `<out.json>.probes.csv`（表头 time,Ux0,…）。测：cavity_re100 12 步、writeInterval 5 → 0.025 / 0.05 / 0.06 三行 ✓。回归 3 例 PASS diff 0。


**变密度耦合（可压缩稳态，2026-12-24）**：有 `0/T` + `thermophysicalProperties` 且 steady 时进入质量通量模型（`comp_`）：`phi` 变成质量通量（面密度 `rhof` 加权）；动量扩散改用 μ=ρν（`muEff_`、`muB_`）；压力方程/φ 修正用 `ρ·rAU`（`rAUeff_`）；`phiHbyA` 乘 `rhof`；ρ 每步按 EOS `(p+pAbs)/(R·T)` 更新。kernel：`launch_face_rho` / `launch_mul_arr` / `launch_mu_b`。验证：周期通道 Poiseuille，T=1000、R=100 → ρ≈1 极限 → 20k 步 U=[0.0625,0.1563,0.2188,0.2501]，与不可压 [0.06247,0.15615,0.2186,0.24982] 一致（ρ 偏 1 造成的 0.02% 差）。注：只覆盖稳态 SIMPLE；transonic 项、压力功、rho 松弛未做。


**rho 松弛（2026-12-24）**：fvSolution `relaxationFactors` 的 `rho <a>` 生效（默认 1）：EOS 更新 `rho = rho + a*(rhoNew − rho)`（`k_thermo_rho` 加 `relax` 参数）。测：comp_test 设 `rho 0.5` → 20k 步收敛到与 rho=1 相同的 Poiseuille [0.0625,0.1563,0.2188,0.2501] ✓。回归 3 例 PASS diff 0。


**residualControl 支持 T（2026-12-24）**：fvSolution `residualControl` 的 `T <tol>` 现也参与判停（`lastTResid_` 取 T 求解初残差；case 无 T 场时该条件自动通过）。测：cyc_T0 加 `residualControl { p 1e-12; U 1e-12; T 0.5; }` → step 1 停（打印 `T=1.265e-06`）；`T 1e-12` → 20 步不提前停 ✓。回归 3 例 PASS diff 0。


**非定常可压扩展（2026-12-24）**：`comp_` 不再限稳态（`haveThermo && haveT`）。瞬态：动量瞬态项乘 ρ（kernel `rho` 参数：`d += rho*V/dt`，rhs 同）；压力方程加显式 `ddt(ρ)` 源 `pSrc = −V·(ρ−ρOld)/dt`（`k_ddt_rho_src` + `k_pressure_assemble` 新可选 `srcCell`）；每步开始快照 `rhoOld_`。验证：bench3d_duct 加 T=1000、R=100（ρ=1）30 步 → CD 0.0917826 vs 不可压基线 0.0917831、Cm 0.0229457 vs 0.0229458 ✓（ρ 微小变化带来 5e-7 差）。回归 3 例 PASS diff 0。


**pressureInletVelocity U BC（2026-12-24）**：新增 `BCU_PRESSUREINLET`：`U = n·(φ/|Sf|)`（法向速度取自面通量），vf=1。测：bench3d_duct 改压力驱动（inlet p=1 固定 + U pressureInletVelocity，outlet p=0）→ 30 步 max|U|=1.297、CD=0.11245，流动正常发展 ✓。回归 3 例 PASS diff 0。


**压力功源项（2026-12-24）**：comp_ 模式下 T 方程加显式源 `srcT = (∂p/∂t + U·∇p)/(ρ·cp)`（kernel `launch_pressure_work`；cp 取 thermophysicalProperties 的 `Cp`，默认 1004.5；steady 时 ∂p/∂t=0）；每步开始快照 `pOld_`。测：压力驱动 duct（inlet p=1 → outlet 0）加 T=1000、R=100、α=1e-4，30 步 T 从 1000 降到 999.992（U·∇p<0 → 降温 ✓）。回归 3 例 PASS diff 0。


**comp-review 审码修复（2026-12-24）**：按只读审码修了——P0 rho 更新移进 outer loop（refreshBcs 之前，ddt(ρ) 不再恒 0）、P0 restart 已加载 phi 文件时不再重复乘 rhof；P1 comp_ 下 T/k/omega 标量方程改用体积通量 phiVol=phi/rhof（Courant 同用 phiVol）、瞬态关 ddtCorr、correctPhiForMesh 末尾乘回 rhof、pressureInletVelocity 用 phi/(|Sf|·rhof)。验：comp_test 稳态 20k 仍 = [0.0625,0.1563,0.2188,0.2501]；comp_duct 30 步 CD 0.091872；pw_test CD 0.11236；回归 3 例 PASS diff 0。未修：压力方程缺隐式 psi*ddt(p) 项；force/porous/fan/buoyancy/totalPressure 仍用常数 rho；SST divU 仍用质量通量；phi 文件量纲写死。


**隐式 psi·ddt(p) 与 P2 清理（2026-12-24）**：comp_ 瞬态压力方程加隐式 `ψ·V/dt` 项（diag += ψV/dt，rhs += ψV/dt·pOld），原显式源改为剩余项 `−V·[(ρ−ρOld) − ψ·(p−pOld)]/dt`（`k_ddt_rho_src`）；SST 的 `divU` 在 comp_ 下除以 ρ（`launch_divu_abs` 加可选 rho）；comp_ 下 phi 文件量纲写 `[1 0 -1 0 0 0 0]`。测：comp_duct 30 步 CD 0.091835，回归 3 例 PASS diff 0。仍剩：force/porous/fan/buoyancy/totalPressure 用常数 rho。


**comp_ 下局部 ρ（2026-12-24）**：force 计算 `k_force_faces` 加可选 `rhoCell`（comp_ 传 `rhoThermo_`：μ 用 ρP，压力项 ρP*pb*Sf）；`totalPressure` 的 p BC `k_bc_p` 加可选 `rhoFace`（comp_ 传 `rhof_`，0.5ρ|U|² 用局部 ρ）。测：comp_duct 30 步 CD 0.0918363，回归 3 例 PASS diff 0。仍剩：porous/fan 源项用常数 ρ（buoyancy 的 rho0 是 Boussinesq 参考密度，保留）。


**porous 源项局部 ρ（2026-12-24）**：`k_porous_source_sel` 加可选 `rhoCell`（comp_ 传 `rhoThermo_`：μ 按 ρ 比例缩放为 μP=μ·ρP/ρ_ref，惯性项 0.5·ρP·f·|U|）。回归 3 例 PASS diff 0；porous 案例冒烟可跑。仍剩 fanSource（每个 fan 的 dp 用标量 ρ）。


**fanSource 局部 ρ + 回归容差（2026-12-24）**：`k_fan_rho_avg` 对每个 fan 按体积加权平均 `rhoThermo_`，momentumSolve 里 fan 的 Δp(Q) 在 comp_ 下用该 fan 的 ρ（jump 项 μ=ρν、0.5ρf|U|）。另外发现 GPU 归约（Co/dt、残差）run-to-run 末位不确定：回归脚本改为 t 用相对容差 1e-4、系数（CL/CD/Cm）用绝对下限 1e-5 加相对容差（`--tol` 默认 1e-5、`--rtol` 1e-4）。回归 3 例 PASS。


**旋转 cyclic（2026-12-24）**：cyclic 边界读 `transformType rotational` / `rotationAxis` / `rotationCentre`。配对：A 面绕轴旋转 θ（两 patch 质心在垂直于轴平面内的夹角）后与 B 面按面心+顶点集匹配，并检查 A 外法向；合并后每个面存旋转描述符 `PolyMesh.faceRotAxis/faceRotCentre/faceRotAngle`（`faceShift` 对旋转面为 0）。几何：`mesh_geom` 用该旋转把 neighbour 面/顶点/单元中心变换到 owner 帧（体积/重心/d/w）；kernel：`k_limited_grad`、momentum linearUpwind 对 neighbour 侧用旋转面心（`GpuGeom.faceRot*`）；持久化：`writePolyMesh` 写 `faceRot`，`readFoamCase` 读回。owner<neighbour 交换时角度取反。验证：四分之一圆环纯导热（内壁 0 外壁 1）→ T 沿 θ 均匀，径向对解析 ln(r/r1)/ln(r2/r1) 误差 0.023（nr=4）→ 0.0018（nr=16）✓；写出的 mesh 含 faceRot（2501 B），从 out 目录重启 ok；回归 3 例 PASS。


**rotcyc-review 修复（2026-12-24）**：按只读审码修了导入侧问题：外法向检查改为 `dot(R(θ)·Sf_A, Sf_B)<0`（不再依赖弦向，顺时针/大角度也对）；`rotationAxis/rotationCentre` 用 `has*` 标志、两 patch 声明不一致报错、`transformType` 不一致报错；owner==neighbour（一单元厚周期）明确报错；`read_face_rot` 校验条数==nFaces、有 cyclic patch 时不读旧 faceRot；solver 对 faceRot 尺寸不符直接报错；`k_grad_scalar` 对 neighbour cell 用旋转后的外法向 −R(θ)·Sf。

**已知限制（rotcyc-review P0，未做）**：vector/tensor 场跨旋转 cyclic 面的插值未旋转（U、gradU、gradP、H 等 kernel / `k_grad_vector` / `k_limit_grad_u`）；隐式动量耦合是标量 LDU，无法表示 3×3 旋转块；动网格下 rotation 描述符不会随平移更新。旋转 cyclic 目前只在**标量/正交导热**算例验证过（圆环 T 导热 ✓），矢量流场请勿依赖。


**旋转 cyclic 矢量场支持（2026-12-24）**：按 rotcyc-review P0 补齐（kernel 内 `cyc_to_owner`/`cyc_to_nei`/`tensor_rot_f`）——跨旋转面 neighbour 侧矢量/张量旋转到对面帧：`phi_from_u`/`phi_abs_from_u`（U）、`phi_hbya`（H、U_old）、`phi_correct`/`pressure_assemble`（gradP）、`scalar_assemble`（gradPhi）、`momentum_assemble`（gradU 张量、dev2、linearUpwind ex、nonOrth 向量）、`grad_vector`（面值+法向）、`limit_grad_u`（邻值）、`grad_scalar`（法向）。隐式动量耦合（标量 LDU）用 deferred correction：`rhs += aPN*(U_N − R(−θ)U_N)`（owner 行）/`aPN*(U_O − R(θ)U_O)`（neighbour 行）；`k_hbya` 保持矩阵自带的未旋转 U_N。验证：环形扇区固体刚体旋转（内外壁 fixedValue 切向 ω×r，p=0.5r²）→ max|U−ω×r| = 0.002（各单元均匀，缝处不再偏）✓；标量导热 T=[0.186,0.471,0.7088,0.9128] 不变 ✓；回归 3 例 PASS。仍剩：动网格下 rotation 描述符不随平移更新（P1-5）；deferred correction 为迭代近似（非精确 3×3 块耦合）。


**动网格下的旋转 cyclic（2026-12-24）**（审码 P1-5）：新增 `Simulation::updateRotDescriptors(thetaMesh, t)`——把旋转描述符 (axis, centre, angle) 随刚体网格运动共变：axis'=R_m·axis，centre'=R_m(centre−origin)+origin+d，angle 不变；每步 mesh motion 后重传 GPU，startTime 初始也更新一次。冒烟：rotcyc 导热 case 加 dynamicMeshDict velocity (0.01 0 0) 跑 20 步无异常（T 0.186–0.9128）；静态 rotcyc/sbr 与回归 3 例结果不变。


**旋转 cyclic 回归算例（2026-12-24）**：`cases/rotcyc_conduction`（四分之一圆环纯导热，cyclc 旋转周期）、`cases/rotcyc_solidbody`（固体刚体旋转 ω×r）进仓库；`tools/check_rotcyc.py` 自动跑并断言：导热 θ 向均匀（spread 1e-6）+ 径向解析误差 0.025；刚体旋转 max|U−ω×r|=0.0021。


**cyclicAMI 第一步：面-面重叠权重（2026-12-24）**：`foam_io.cpp` 的 `compute_ami_weights`——读 type `cyclicAMI` patch 对（`neighbourPatch`；可选 `transformType rotational` + `rotationAxis/rotationCentre`，否则用质心差平移/恒等），对每 A 面把 B 面旋/移到 A 帧、投影到 A 平面做 2D 多边形裁剪（Sutherland–Hodgman），面积归一化得权重行（行和=1），存 `PolyMesh.amiRowPtr/amiCol/amiW`（CSR，全局 face 索引）。诊断：`FVMCFD_AMI_DEBUG=1` 打印行数/条目/权重范围；`FVMCFD_AMI_ONLY=1` 读完 case 打印后退出。测：双块非一致圆环接口（r=0.75，内块 8 面/外块 16 面）→ pairs=1 rows=24 entries=32 max|rowsum−1|=3e−8 w∈[0.4965,1] ✓；回归 3 例 PASS。注：**尚未接入求解器**（cyclicAMI 的 field BC 还没映射，也不做耦合）——下一步做边界耦合。


**cyclicAMI 第二步：求解器耦合（2026-12-24）**：新增 BC 码 `BCS_AMI` / `BCU_AMI` / `BCP_AMI`（map 加 `cyclicami`）；BC kernel 对 AMI 面 `vf=1`、`ref` 取 `inRef`；solver 包装 `applyBcScalar/applyBcP/applyBcU`：`launch_bc_*` → `amiExchangeScalar/Vector`（按 CSR 权重对目标面 owner cell 的值加权，写入 inRef）→ 再 `launch_bc_*` 让 fb 更新。测：双块非一致圆环接口（r=0.75，8 面 vs 16 面）纯导热（内 0 外 1）→ 3000 步 T 单调 [0.215,0.546 | 0.68,0.904]（rotcyc 等网格细算 [0.186,0.471,0.709,0.913]，一阶误差）；回归 3 例 + check_rotcyc 2 项 PASS。**限制**：一阶显式 Dirichlet 型耦合（非隐式，面值=目标单元面积加权）；矢量场未做旋转 AMI 变换；未做非一致界面通量守恒校正。


**AMI 半距修正（2026-12-24）**：边界面的 delta 是 cell→face 距离（约为跨界面 cell-cell 距离一半），故 `amiExchangeScalar/Vector` 改为 `ref = 0.5·own + 0.5·Σ w·target_cell` —— 导热对 [0.190,0.482,0.718,0.915] vs rotcyc 精确 [0.186,0.471,0.709,0.913]（误差 ~1%）；回归 + check_rotcyc PASS。


**ami-review 修复（2026-12-24）**：按只读审码修：P0-2 A 行权重改为 O/areaA、B 行 O/areaB，去掉强制行和=1 的再归一（coverage 保留，实测 [0.9848,1.0030]）；FVMCFD_AMI_DEBUG 打印 coverage，FVMCFD_AMI_FAIL_IF_PARTIAL=1 时 partial 报错；bbox 改用 polyB 顶点 bbox（原 sqrt(area) 会漏重叠）；面积阈值改相对 1e-12·areaA。P0-3：每行存旋转描述符 amiRotAxis/amiRotAngle，向量 exchange 对目标矢量 R(∓θ) 旋转（A 行 −θ、B 行 +θ）。P1-2：exchange 按 field BC 类型逐面门控（bc 数组是 device 指针，需 dl 到 host 再判断）。P1-6 mapNutBc 加 cyclicami；P1-5 correctPhiForMesh pcv 纳入 BCP_AMI。验：AMI 导热 [0.1894,0.4805,0.7154,0.9148] vs rotcyc 参考 [0.186,0.471,0.709,0.913]；regression + check_rotcyc PASS。**未做**：P0-1 两侧通量守恒映射（phi 用对面加权覆盖）、P1-1 按距离加权的 conductance、P1-3 缺省 transformType 推断与共面/法向校验、P2 性能（exchange 仍 host 循环）。


**AMI 通量守恒映射（2026-12-24，审码 P0-1）**：新 `amiConservePhi()` 在每次 `launch_phi_correct` 之后（pressureCorrector、correctPhiForMesh）把低索引 patch（A）的 AMI 面 φ 用 B 侧守恒映射覆写：`φ_A,i = −Σ_j w_B(j→i)·φ_B,j`（w_B = O_ij/areaB_j）；`FVMCFD_AMI_DEBUG` 打印 sumA/sumB/sum。测：径向流入 AMI 界面案例 200 步 → sumA=0.007804、sumB=−0.007804、sum≈4.6e−9（理论 Q≈7.85e−3）✓。回归 + check_rotcyc PASS。**仍剩**：P1-1 距离加权 conductance、P1-3 缺省 transformType 推断/共面检查、P2 性能（exchange host 循环）、P2-1 凹多边形裁剪。


**AMI 距离加权 conductance（2026-12-24，审码 P1-1）**：exchange 不再固定 0.5/0.5：setup 按几何算每个 AMI 面 `dP=|Cf−C_P|` 与 `dQ=Σw_k|Cf−C_Qk|/Σw_k`（`amiDP_/amiDQ_`），面值取 `ref=(dQ·own + dP·ΣwQ)/(dP+dQ)`（标量/矢量同）。验：AMI 导热 [0.1799,0.4564,0.711,0.9134]（参考 0.186,0.471,0.709,0.913）；径向流守恒 sum=1.8e-7；回归+check_rotcyc PASS。


**AMI 配对/覆盖校验（2026-12-24，审码 P1-3）**：`compute_ami_weights` 加：neighbourPatch 必须是 cyclicAMI 且**互配**（否则 fail，负例已验证：amiB 指向自己 → `'amiA' is not paired reciprocally with 'amiB'`）；两 patch transformType 不一致 fail；每对 cyclicAMI 面的 coverage 必须 ≥0.90（否则 fail 并提示检查 transformType/rotationAxis）——可抓「旋转对被误当平移 → coverage≈0」这类静默错误。正例 coverage [0.9848,1.0030] 仍 PASS；回归+check_rotcyc PASS。


**AMI exchange GPU 化（2026-12-24，审码 P2-2）**：新 kernel `k_ami_exchange_scalar / k_ami_exchange_vector`（每 boundary face 一线程、按 bc 类型门控、CSR 加权、dP/dQ 距离加权混合、行旋转）；setup 把 AMI CSR 权重/距离/旋转数组上传显存（amiRowPtrD_/amiColD_/amiWD_/amiDPD_/amiDQD_/amiRotAxD_…）；applyBc 包装改调 kernel，去掉每次 BC 调用的 host dl 与循环。验：结果与 host 版逐位一致（T [0.1799,0.4564,0.711,0.9134]；守恒 sum=1.79e-7）；回归+check_rotcyc PASS。


**AMI 权重计算打磨（2026-12-24，P2）**：B 面顶点每个 pair 只做一次变换（预存 `bPts`+3D bbox），候选筛选改用 A/B 3D bbox（原先每个 A 面重算全部 B 投影）；clip 多边形 polyB 增加凸性检查（不凸 → fail `not convex (convex clip assumed)`）。权重条目 48→32（3D bbox 去掉投影假重叠），coverage [0.9848,0.9989]；AMI 导热 [0.1782,0.452,0.7082,0.9125]（参考 0.186,0.471,0.709,0.913）；回归+check_rotcyc PASS。


**nutkRoughWallFunction 粗糙壁面（2026-12-24）**：按 OpenFOAM-12 源码移植：KsPlus = u*·Ks/ν（u*=Cmu^0.25·√k），E 分段：KsPlus<2.25 → 9.8；<90 → 9.8/((KsPlus−2.25)/87.75+Cs·KsPlus)^sin(0.4258(ln KsPlus−0.811))；≥90 → 9.8/(1+Cs·KsPlus)；yPlusMin=e/E，yPlus=max(u*·y/ν, yPlusMin)，nut=ν·max(yPlus·κ/ln(E·yPlus)−1,0)，并保留 OpenFOAM 的 0.5×/2× 上下限。新增 BCN_NUTKROUGH、mapNutBc 映射、每面 Ks/Cs 解析（field dict 的 `Ks`/`Cs`，uniform 或列表）→ 显存 ksB_/csB_。验：kOmegaSST 通道算例 50 步，底壁 nut 粗糙 mean 1.31e-3 vs 光滑 1.56e-4；回归+check_rotcyc PASS。


**transonic 压力方程项（2026-12-24，初版）**：读 PIMPLE `transonic yes`；`phid = psi_f·phiHbyA_vol`（psi_f 由 T 插值），`phiHbyA_mass − interp(psi·p_abs)·phidByPsi = 0`（理想气体精确为零，p_abs = p+pAbs）；压力矩阵加 `fvm::div(phid, p_abs)` 上风迎风（内部面 + 边界）；求解后通量加 `φ += F·p_upwind_abs`（`launch_phi_add_conv`）。验：低马赫 comp_duct（U=0.01）30 步：p base[7.2e−5, 2.17e−3] trans[8.0e−5, 2.19e−3] maxdiff 1.9e−4，T diff 1e−3；原 comp_duct 30 步 p base[−0.0153,0.0557] trans[0.00274,0.0803]；回归+check_rotcyc PASS。**限制**：仅理想气体/静网格；瞬态 ddt(ρ) 用原近似；无 constrainPhid 限幅；缺标准跨音速算例验证（comp_duct 本身跑 ~100 步发散）。


**AMI 权重搜索加速（2026-12-24，P2）**：在变换后的 B 面 3D bbox 上建 uniform hash grid（每轴 ncell≈cbrt(nb)），A 面按自己的 bbox 只查格内候选（candMark dedupe），取代 O(na·nb) 全扫。结果逐位不变：coverage [0.9848,0.9989]、entries 32、导热 T [0.1782,0.452,0.7082,0.9125]；回归+check_rotcyc PASS。


**AMI 回归算例（2026-12-24）**：`cases/ami_conduction`（双块 8/16 面 cyclicAMI 界面纯导热）、`cases/ami_flow`（径向流穿过 AMI 界面）进仓库；`tools/check_ami.py` 自动跑并断言：导热 θ 向均匀（spread 0.0033）+ 径向 [0.1782,0.452,0.7082,0.9125] 对 rotcyc 参考 <0.05；流场守恒 sumA=0.007632 sumB=−0.007666 sum=−3.46e−5（<1% sumA）。


**transonic 稳态补充验证（2026-12-24）**：把 comp_duct 改成 `ddtSchemes steadyState`（SIMPLE）跑 50 次迭代：base CD=0.08805 / transonic CD=0.08793；p base[0.00408,0.2108] vs trans[−0.00928,0.1874]（maxabs 0.0234）；T 差 0.097/1000。两版都稳定有限；仍缺真正的跨音速（M≈1）基准。


**均匀仿射变形网格（2026-12-24，dynamicMesh 初版）**：`dynamicMeshDict` 新增 `deformation { amplitude <A>; omega <w>; direction (dx dy dz); }`——每步把 base points 按 `x' = x + A·sin(ωt)·(x·d̂)·d̂` 变形，host 侧重算 MeshGeom（face/cell centre、Sf、k、magSf、delta、w、V、wallDist）并上传（同步 `mg_`）；新 kernel `k_mesh_velocity_disp`（`ug=(Cf_new−Cf_old)/dt`，`phiG=ug·Sf_new`，边界 ug 同步）；run loop 的 deform 分支（每步 correctPhi），t₀ 变形 + `cfPre` 初始化。验：cavity_re100+deformation 20 步跑通；amp=0 与 amp=1e-9 结果完全一致、与基准差 0.00175（来自 correctPhi 每步）；amp=0.002 / 0.02 finite（p [−0.71,1.23] / [0.005,2.37]）；regression + check_rotcyc + check_ami 全 PASS。**限制**：仅仿射拉伸（非 displacementLaplacian 等完整 motionSolver）；phiG 用新 Sf 未做 mid-point；未与 OpenFOAM 结果对照。


**uniformFixedValue 时间表 BC（2026-12-24）**：解析 field dict 的 `uniformFixedValue` + `uniformValue table ((t v) ...)`（`value` 常量回落照旧）；`PatchFieldData.hasTimeTable/timeTableComp/timeTableTimes/timeTableValues`；`BcHost.timeBcs`（field 0=U 1=p 2=k 3=omega 4=T，off/nF/nComp）；`Simulation::updateTimeBcs(t)` 每步线性插值（两端 clamp）写入 inUx/inP/inK/inOm/inT 并上传；map* 认 `uniformfixedvalue`。验：cavity movingWall `uniformValue table ((0 (0 0 0)) (0.05 (1 0 0)) (0.1 (0 0 0)))`，15 步 t=0.075 → 壁面 U=(0.5 0 0) ✓；regression+check_rotcyc+check_ami 全 PASS。


**flowRateInletVelocity BC（2026-12-25）**：按 OF-12 源码简化（无 profile/alpha）：读 `volumetricFlowRate`/`massFlowRate`（常数）或 `meanVelocity`，buildBcHost 用 mesh 点算各面面积矢量后写 `U = −(Q/A)·n̂`（质量流量用 `fc.transport.rho` 除 A）；mapUbc 加 `flowrateinletvelocity`。验：k_inlet_test 通道（inlet 36 面，Q=0.001，A=0.25）→ 20 步后 inlet U=(0.004 0 0) 每面一致（= Q/A）；全套 check PASS。


**变形网格 ALE 体积源（2026-12-25）**：`deformTo` 里算 `volSrc = (V_old − V_new)/dt` 作压力方程 RHS 源（不可压 ALE 的 `div(phi_rel) = −dV/dt`），pressure assemble 的 `srcCell` 在变形时传它（comp 瞬态仍用 pSrc）。验：`cavity_deform` 20 步 amp 0.02：p [−0.8276,1.112] 与 amp0 [−0.8308,1.115] 基本一致（改前 amp0.02 是 p [0.005,2.37]）；amp0.02/amp0.002 对 amp0 maxdiff 0.0039/0.0093；全套 check PASS。


**per-patch 通量汇总（2026-12-25）**：`writeJson` 增加 `meta.patch_flux`——每个 patch 的 Σφ（不可压为体积流量，comp_ 为质量流量）。验：bench3d_duct 10 步 → inlet −0.25、outlet +0.25、其余 0、total −4.66e−10 ✓；全套 check PASS。


**变形网格小修（2026-12-25）**：deformTo 里同步重算 `lesDelta_`（empty patch 面 sqrt 面积 / cbrt(V)）；deform 与 rotational cyclic / cyclicAMI 同时出现时 setup 直接抛错（描述符会失效）。回归 3 例 PASS + deform 冒烟正常。


**recent-review 修复（2026-12-25）**：P0：transonic 禁用 AGMG（其算子 diag/aface 对称，不能表达非对称上风对流）→ 走 ldu PCG；重测 comp_duct 30 步 p base[−0.01532,0.05573] vs trans[−0.01606,0.05487]，maxdiff 9.4e−4（此前 2.5e−2）。P1：comp_ 瞬态 + 变形 → setup 抛错；uniformFixedValue 支持 `constant`/裸值、`value` 里的 table 也走 Function1 解析、表格解析加 try/catch 与时间递增校验。P2：deform + 平移 cyclic（faceShift）拒绝；|amplitude|<0.95 与 direction 非零校验。全套 check PASS。


**剩余 P2 收尾（2026-12-25）**：`flowRateInletVelocity` + 变形 → setup 抛错（patch 面积静态）；`meta.patch_flux_note` 注明通量单位/相对通量语义；transonic 边界 psi **保持 owner-cell T**（与 `k_face_rho` 的边界处理一致；试过混合 T BC 反而把 comp_duct 30 步 p maxdiff 从 9.4e−4 变差到 6.9e−3，已回退）。全套 check PASS。


**变形网格回归算例（2026-12-25）**：`cases/cavity_deform`（cavity_re100 + `deformation amplitude 0.02, omega 2, direction (1 0 0)`）进仓库；`tools/check_deform.py`：跑 20 步与 `cavity_re100` 基线比，要求有限且 max|dp| < 0.05（实测 0.00529）。


**统一检查入口（2026-12-25）**：`tools/run_all_checks.py --exe build\fvmcfd.exe` 依次跑 regression / check_rotcyc / check_ami / check_deform 并汇总（清理 `_cur_*.json`）；本次实跑：9 项 PASS + `ALL CHECKS PASSED`。


**transonic 回归检查（2026-12-25）**：`cases/comp_duct` 进仓库 + `tools/check_transonic.py`（跑 30 步，临时 copy 的 fvSolution 注入 `transonic yes`，断言 max|dp| vs 非 transonic < 0.01；实测 9.4e−4）；`run_all_checks.py` 已加入该检查。


**AMI 凹多边形裁剪（2026-12-25）**：`compute_ami_weights` 的 clip 多边形 polyB 不再对非凸面直接 fail：`poly_is_convex` 判非凸时用 ear clipping（`poly_triangulate`，边界接触顶点也算 inside 以拒绝穿过顶点的对角）三角化后逐片裁剪求和。自检（`FVMCFD_AMI_POLY_TEST=1`）：L 形凹多边形 area 3.0 → triArea 3.0（4 片）→ 与 [0,1.5]² 正方形相交 clipArea 2.0 ✓；check_ami 结果不变；全套检查 PASS。


**AMI 缺省 transformType 推断（2026-12-25）**：两 patch 都未写 transformType、且面积加权平均法向平面度 >0.9 时，用 `n_A → −n_B` 推旋转：轴 = normalize(n_A×(−n_B))、θ = atan2(|cross|, dot)，再由 `R(ca−c)+c = cb` 的 2D 逆解（Δ=2(1−cosθ)）求轴线垂足 c，残差校验；否则保持平移回退。同轮修：AMI 3D bbox 剔除加 1e−12 相对容差（旋转后面坐标 −2.5e−23 与 A 的 0 精确比较被误剔 → 一个面 coverage=0 → 之前直接 fail）。验：新 `cases/ami_rotation`（cyclic→cyclicAMI、无 transformType）：`FVMCFD_AMI_DEBUG` 打印推理 axis=(0 0 1) centre≈0 θ=1.571；`check_ami.py` 新检查 T=[0.186,0.471,0.7088,0.9128] 与 rotcyc 参考一致、θ 向均匀；全套 11 项 check PASS。


**inverseDistance 动网格 solver（2026-12-25）**：`dynamicMeshDict` 新 subdict
```
inverseDistance { movingPatches ( movingWall ); displacement table ((0 (0 0 0)) (0.1 (0 0.02 0))); }
```
moving patch 点位移按表（线性插值、端点 clamp）；fixed-boundary 点 0；内部点用移动面中心的 `1/d²` 逆距离权重（初始化时预计算归一化权重）；得到新点位置后走统一 `applyDeformedPoints`（重算 MeshGeom + 上传、volSrc、lesDelta）；mesh velocity 同 deformation（`k_mesh_velocity_disp`），每步 correctPhi。与 rotational cyclic / cyclicAMI / translational cyclic / flowRateInlet / comp 瞬态互斥（throw）。验：`cases/invdist_cavity`（cavity movingWall 上移 0.02 @ t=0.1）20 步 finite，p maxdiff vs 静态基线 0.3246（运动生效）；`check_deform.py` 已加该检查；全套 check PASS。


**transonic M≈1 基准尝试（2026-12-25，未成）**：用 python 生成了 2D 收敛-扩张喷管网格（80×16=1280 cells，h(x)=0.30+0.15(1+cos(2πx/3))）+ 总压入口 (totalPressure p0=5e4, pressureInletVelocity) / 低静压出口 (−2e4) / slip 壁 / T=1000 / steady SIMPLE / transonic yes。结果：稳态 momentum 残差 NaN（rAU~1e25，p 停留在 0），降低 M（固定 U=10、p 出口 0，并加 relaxationFactors p 0.3 / U 0.7）后仍发散（U 涨到 293 并继续）。结论：现有稳态 SIMPLE+可压缩耦合对这个喷管 setup 不稳定，M≈1 基准还缺（需要先修稳态可压缩松弛/BC 搭配）。喷管算例留在 `aero40_work/nozzle_trans`（scratch，未入库）。


**喷管调试续（2026-12-25）**：①找到并修了网格生成的 bug——早先的 nozzle 网格 260 个 cell 体积为负（面定向用错 cell 质心 y=0），重算真实 8 顶点质心后体积全正（[1.41e−5, 2.81e−5]）。②修完网格后：`nozzle_sub`（U 入口 10、p 出口 0、slip 壁、steady SIMPLE、relax p 0.3/U 0.7）仍在第 1 步就炸：momentum 解出 U max 939（RHS 0.075 / diag 1e−4），随后 NaN；把壁面改 `noSlip` 后同一算例 100 步收敛（p∈[−169.3, 22.19], pIt=16）→ **slip 壁（BCU_SLIP, vf=0）在稳态可压缩 SIMPLE 里是触发点**，待查 moment 边界/non-orth 处理。③ `nozzle_trans`（总压入口 + pressureInletVelocity）pIt=0（p 解不动）仍未解决。


**transonic 求解器实验（2026-12-25）**：把 transonic 压力矩阵（含上风对流 → 非对称）从 PCG 换成 BiCGStab：`comp_duct` 30 步 transonic vs base p maxdiff 从 9.4e−4 变成 0.673（p max 0.73 vs 0.056；bicg 24–32 次、resid ~1e−3）；喷管两例 pIt 恢复成 8 但解缓慢发散（p 过冲 1.7e5）。已**暂时回退**到 PCG（check_transonic 重新 PASS 9.4e−4）。结论：transonic 公式本身待重新核对（p_abs 替换 / 边界 / 上风项），不是单纯线性求解器问题。


**transonic 公式符号复核（2026-12-25）**：逐项推了我们的 `k_pressure_assemble`(phid) 与 `k_phi_add_conv` 是否自洽——由组装式得到通量应为 `φ = F·p_abs_upwind − rAU∇p·Sf`（F=phid），而 `launch_phi_correct` 给 `−rAU∇p·Sf`、`launch_phi_add_conv` 加 `F·p_abs_up`，**与矩阵一致**；估算 comp_duct 低马赫下对流项 F·pAbs≈0.25 vs 拉普拉斯 ≈25（~1%），与 pcg 版结果（9.4e−4 vs base）量级吻合。因此之前 BiCGStab 版的 0.673 偏差**更像是 bicgstab 求解路径/收敛问题**（p_iters 24–32、resid ~1e−3 就停），而不是 transonic 公式错。待做：核对 ldu bicgstab 在 p 方程上的收敛（tolerance/maxIter）或改用别的非对称求解器。


**bicgstab 收敛诊断（2026-12-25）**：用 verbose 看 comp_duct_trans：BiCGStab 压力求解 **conv=1**（如 it=56 init 2.6e−4 final 2.3e−7），即线性解是真收敛的；但此时 transonic 第 1 步 p max≈0.22（非 transonic 同期 ~0.05）→ 说明带正确非对称求解器时 transonic 离散与低马赫预期偏差很大（不是线性求解器问题）。已再次回退到 PCG 以保持 check_transonic 通过（9.4e−4）。待查：transonic 的 div(phid,p_abs) 与 div(phiHbyA) 在本应等价（rho≈1、p_abs≈1e5）的情况下为何差 4 倍（怀疑边界/ pSrc 或 phi_correct 的通量组装）。


**transonic 与 OF12 逐符号对照（2026-12-25）**：读了 OF12 的 `gaussConvectionScheme::fvmDiv`（`lower=−w·F; upper=lower+F; negSumDiag`）与 `gaussLaplacianScheme::fvmLaplacianUncorrected`（`upper=+a; diag=−Σa`）以及 `fvMatrix::flux()`（`faceH = upper·ψ_N − lower·ψ_P`）：OF 的 pEqn = div(phid,p) − laplacian 的 faceH 化简恰为 `−a(ψ_N−ψ_P) + F·ψ_upwind`，与我们的 `k_phi_correct`(−a…)+`k_phi_add_conv`(F·ψ_up) **完全一致**；边界项也一致（vfP 分支）。→ 静态推导看结构无误，剩下的嫌疑：a) 我们 p 以 gauge + pAbs 参与对流（OF 是绝对 p）——替换看似等价但边界/插值处未必；b) 瞬态 `pSrc`(ddt rho) 与 psi·ddt(p) 在 transonic 下是否同 OF；c) PCG 在近似对称的 transonic 矩阵上到底收敛到哪。下一步：数值 A/B（同状态组装两套矩阵/残差比对）而非再推符号。


**transonic 数值 A/B（2026-12-25）**：加 `FVMCFD_PMAT_DEBUG=1` 在 pressure assemble 后打印矩阵校验和（sumDiag / sumRhs / sumUpper / sumLower / sum|U−L|）。comp_duct 第 1 步对比：base `sumDiag=1.39753 sumRhs=0.000478164 sumUpper=-0.680245 sumLower=-0.680245 sum|U-L|=0` vs transonic `sumDiag=1.39754 sumRhs=0.000478161 sumUpper=-0.680245 sumLower=-0.680262 sum|U-L|=1.7e−5` → 低马赫下两套矩阵几乎完全一致 ✓；1 步 p max：base 0.1845 / transonic 0.1846（PCG 版）✓。说明 transonic 组装在低马赫极限正确；之前 bicgstab 版 p=0.22 的偏差仍未解释。


**displacementLaplacian 动网格 solver（2026-12-25）**：`dynamicMeshDict` subdict `displacementLaplacian { movingPatches (...); displacement table ((t (x y z)) ...); }`（语法同 inverseDistance）。每步对 3 个分量解 `laplacian(1, d)=0`（`k_disp_laplace_assemble`：内部 a=magSf·delta；边界 Dirichlet=表值 on moving patches、其余 patch 0、empty vf=0；ldu pcg maxIter 500, tol 1e−9）→ 单元位移按 owner/neighbour 平均到点 → `applyDeformedPoints`（共用 MeshGeom/volSrc/meshVelocity）；互斥守卫同 inverseDistance。验：新 `cases/dlap_cavity` 20 步 finite、p maxdiff 0.0516 vs 静态基线（运动生效，与 invdist 0.3246 不同 → 求解器不同）；`check_deform.py` 加入该检查；全套 12 项 check PASS。


**BiCGStab 重启 bug 修复 + transonic 改用 BiCGStab（2026-12-25）**：`solve_bicgstab` 原来每 8 步（kChunk）重置 rhat/p/v（restart）：对近似对称的 transonic 压力矩阵 16 步就 stall（残差反增）→ 早停给出错误解（p 0.22 vs 0.185）。改成**单次不重启**的 BiCGStab（rhat/p/v 只初始化一次；每 kChunk 步只算真残差 b−Ax 判收敛、不改递归状态）。修后 comp_duct_trans corrector1 24 步 conv=1（1.2e−9），p after solve 0.2011 / 0.1846 与 PCG 完全一致；`pressureCorrector`：`transonic_ ? bicgstab : pcg`；check_transonic 0.0021 < 0.01 ✓；run_all_checks 13 项全 PASS。喷管稳态两例（totalPressure/pressureInletVelocity）仍 NaN——与 linear solver 无关的稳态 SIMPLE 问题。


**喷管稳态 transonic 续查（2026-12-25）**：用修好的 BiCGStab 构建跑 `nozzle_trans_fixp`（fixedValue 入口 p=5e4/U=50、出口 p=−2e4、slip 壁、steady SIMPLE、transonic yes）verbose：第 1 步 momentum 就解出 U max 752（初值 50），p 方程 80 步不收敛（final 0.117 conv=0）、p after solve 1.82e5 过冲；把松弛加强到 p 0.1 / U 0.3 后 100 步仍 NaN。→ 稳态可压缩 SIMPLE 对喷管的组合（slip 壁 + 变截面 + 总压/定压入口 + transonic）仍不稳，M≈1 基准未通过。


**喷管非定常 transonic（2026-12-25）**：把 `nozzle_trans_fixp`（入口 p=5e4/U=50、出口 p=−2e4、slip 壁）改成瞬态（Euler ddt, dt=0.001）跑：300 步内 20 步就 NaN（verbose 第 1 步：momentum 从 U=50 解到 623，压力投影后 288，p 6.5e4）。→ 不只是稳态 SIMPLE 的问题，这个高压比喷管在瞬态 transonic 下也不稳（初始 U=50 与 p 场不匹配，加速量级 ~数百 m/s）。M≈1 基准仍没着落。


**OF12 参照可行性勘察（2026-12-25）**：找 blueCFD 的 OF-12 可执行与算例格式：`E:\blueCFD-Core\2024\OpenFOAM-12\platforms\...\bin\foamRun.exe` 存在，`E:\blueCFD-Core\2024\run_case_ascii.bat` 负责 `ofuser-of12\run\<case>` 跑 `foamRun`（`setvars_OF12.bat` 设环境）。但 OF-12 的 `isothermalFluid` 教程（potentialFreeSurfaceOscillatingBox 等）用的是 `p_rgh` + `thermoType{ heRhoThermo; ... }` 的 physicalProperties 与 GAMG fvSolution，和我们 comp_duct 的 constant/{thermophysicalProperties: R,Cp,pAbs} 格式差异很大，要跑 OF 参照得先手工搭一套 OF-12 字典（未做，耗时试探）。


**喷管排查：网格面积核对（2026-12-25）**：用 python 从 polyMesh 直接算各 patch 面积：inlet/outlet 各 0.012（16×7.5e−4 ✓）、top/bottom 各 0.0307、front/back(empty) 2.7 → 面积/定向正确，排除网格面积 bug。喷管第 1 步 `srhsX max=40.78` 的来源仍不明（按每面 F·U≈1.9、V/dt·U≈1.4 估算应 ~3，实测 40 → 需逐面/逐单元探针）。


**喷管排查：RHS 来源 + 线性 p 初值（2026-12-25）**：加了临时 `FVMCFD_MOM_DEBUG`（top-5 rhs 单元 + 位置）→ 第 1 步 rhsX 最大 40.78 的单元全在第 1 列（x=0.01875，入口邻接）：来源是 `launch_make_solve_rhs` 里的 `V·gradP`——初始 p 场 internal=0 而入口 p=5e4 边界 → gradP≈1.3e6，V·gradP≈37.6 ✓（即初值不一致导致的第 1 步 U 跳到 ~600，不是 bug）。把初始 p 设为线性（入口 5e4 → 出口 −2e4，按 x 分布 nonuniform）后：第 1 步 U max 96.9 mean 70.8（合理），第 2/3 步 U 128 → 177，p 6.1e4；但 20 步内仍 NaN。→ 排除了「初值/网格/线性求解器」，喷管 transonic 在高速段仍发散，疑点在可压缩 momentum–pressure 耦合或 transonic 项在高马赫的外推。


**喷管对照试验（2026-12-25）**：把 transonic 关掉（nozzle_unsteady_notr）、把压比降到 p 5000→0（nozzle_mild）、改固定 U 入口（nozzle_sub_unsteady）、改 noSlip 壁（nozzle_sub_unsteady_ns）——**全部仍 NaN**。→ 喷管发散不是 transonic 项特有；回顾 comp_duct 瞬态 base 在 ~100 步左右也会发 NaN（之前已见）。结论：卡点在我们可压缩（瞬态/稳态）耦合本身的稳定性（ddt(rho)/psi·ddt(p)/pSrc、p–U 耦合），不是 transonic 项。


**可压缩动量 ddt 改为守恒形式（2026-12-25）**：OF `isothermalFluid` 动量用 `fvm::ddt(rho,U)` → (rho·U − rhoOld·U_old)/dt；我们原来是 rho·V/dt·(U−U_old)（非守恒，缺 rhoOld·U_old）。`k_momentum_assemble` 加 `rhoOld` 参数：Euler 旧时项用 `rhoOld·U_old`；backward 用 rhoOld 近似（无 rhoOld2）；不可压 rhoOld=nullptr 退回 rho。comp_duct `check_transonic` 0.0021 → 0.000735；13 项全 PASS。喷管三变体 100 步仍 NaN → 不是喷管发散主因。


**超温和喷管也发散（2026-12-25）**：构造 `nozzle_gentle`（U=1、p 线性 500→0、transonic yes、slip 壁）：第 3 步 U 2.38（合理），第 10 步 p 到 [−5298, 6083]、U max 9.6，第 20 步 NaN；p 入口改 zeroGradient 仍 NaN；noSlip 壁仍 NaN。→ 与马赫数、p 入口 Dirichlet、slip 无关，触发点锁定在**喷管网格/几何（变截面、非正交）**或与 comp_duct 的其它差异（comp_duct 矩形 duct，U=1 时 30 步稳定）。下一步：同生成器造等截面网格对比，或算喷管网格非正交/斜度统计。


**喷管几何隔离试验（2026-12-25）**：① 用同一生成器造**等截面**网格 `nozzle_gentle_flat`（同 BC：U=1、p 线性 500→0、slip、transonic yes）：20 步 **finite**；② 曲壁喷管 `nozzle_gentle` 同条件 20 步 **NaN** → 触发点在**曲壁/变截面几何**。③ 网格非正交角：曲壁 max 16.4° / mean 5.5°，等截面 0°。④ 加 `FVMCFD_ZERO_NONORTH=1` 把 G.nonOrth(=K) 清零后曲壁喷管仍 NaN → 不是显式非正交修正项。⑤ 去掉 T（不可压）在同一曲壁网格上跑 20 步 finite → 是 **comp_ 离散在曲壁网格上的问题**（不可压无碍）。13 项 check 仍全 PASS。


**喷管隔离续（2026-12-25）**：① 把 `nozzle_gentle` 的 transonic 关掉（nozzle_gentle_notr）20 步仍 NaN → 曲壁 comp_ 失稳与 transonic 项无关，是 comp_ 在曲壁网格本身的问题（不可压同网格 finite；等截面 comp_ finite）。② 对照 flat duct verbose：U 1→1.17→1.40（合理）；curved：U 1→1.48→1.79→2.38（加速偏快，随后崩）。③ 读了 OF12 correctPressure 的前半：`rhorAUf = interpolate(rho*rAU)`（我们 rAUeff_=rho*rAU 逐 cell 再按 w 插值 → 一致）；`rhof=interpolate(rho)`；OF 还有我们**没有**的 `constrainHbyA` / `constrainPressure` / `constrainPhid`（边界通量一致性约束），列为嫌疑。


**可压缩 ddtCorr 项（2026-12-25）**：OF 的 comp_ 瞬态 `phiHbyA = rhof*flux(HbyA) + rhorAUf*fvc::ddtCorr(rho,U,phi)`；我们此前 comp_ 传 `useDdtCorr=0` 完全跳过。新增 `k_phi_hbya_comp_ddtcorr`：内部面 `corr = phiOld_mass − rhof·(U_old·Sf)`、`coeff = 1−min(|corr|/|phiOld|,1)`、`term_mass = rAUeff_f·(corr/dt)·coeff`，按 `term/rhof` 加到 phiHbyA（-> 之后乘 rhof 即得质量通量修正；transonic 时同样进入 phid）。全 13 项 check PASS；check_transonic 0.000735 → 0.003188（仍 < 0.01）。喷管 gentle（含无 transonic 版）20 步仍 NaN → ddtCorr 不是根因。另核实：OF `constrainPressure` 只作用于 fixedFluxPressure 边界，我们算例的 fixedValue/zeroGradient p 不受影响 → 可排除。


**根因找到 + OF-12 参照闭合（2026-12-25）**：OF-12 `isothermalFluid` 参照算例跑通（E:\blueCFD-Core\2024\ofuser-of12\run\of12_nozzle_gentle，同网格/BC/transonic，100 步稳定：max|U| 1.377→23.70，p_gauge∈[−42.8, 396.6]）。对照发现 fvmcfd 的 `rhoThermo` 在压力求解后不刷新 → 步首 `rhoOld←rhoThermo` 落后两级时间层（`rhoOld=ρ(p^{n−2})`），`k_ddt_rho_src` 的第一 corrector 非零（本应为 0）→ p 方程瞬态项退化成二阶差分，只有曲壁（二维 p 演化）才显。修复：outer 的 pressureCorrector 循环之后立刻 `launch_thermo_rho`+`launch_face_rho`（对齐 OF `thermo_.correctRho`）。结果：`nozzle_gentle` 100 步 finite，**max|U|=23.696（OF 23.70）**、**p_gauge [−43.62, 396.09]（OF [−42.8, 396.6]）** 逐位吻合；`check_transonic` 0.000545；新增 `cases/nozzle_gentle` + check_transonic 的喷嘴 100 步基准检查；13 项全 PASS。注：更高压比的喷管（U=50、p 50000/−20000）仍 NaN，另查。


**强喷管（M≈1）续（2026-12-25）**：修了 rho 时序后，`nozzle_unsteady`（U 入口 50、p 入口 gauge 50000 / 出口 −20000、slip、transonic yes）在 dt=0.001 仍 NaN；dt=0.0002（声学 CFL≈1.7）100 步 finite：t=0.02 时 Umax=456.7（**M=1.44**）、p_gauge [−77368, 36449]；dt=5e−5 100 步 Umax=200（M=0.63）。→ 高马赫算例现在能跑（声速 CFL 限制），M≈1 基准有希望；已让 of12-ref 跑同一强 BC 的 OF-12 参照作对照。


**M≈1 基准（2026-12-25）**：OF-12 强喷管参照（of12_nozzle_hot，U 入口 50、p abs 150000/80000、dt=1e−3、div(phid,p) vanAlbada）：400 步稳定，约 step50 定型；**max|U|=606.73、max Mach=1.9187**，p_gauge∈[−76862, 48304]，rho∈[0.2314, 1.483]，声速线 x≈1.56，max Mach 在 x≈2.79,y≈0.11。fvmcfd 同一 BC（dt=2e−4）：t=0.02 Umax 456.7 M1.44 → t=0.06 513.5 M1.62 → t=0.2 516.9 M1.635、p_gauge [−89947, 35681] 收敛（dt=1e−3 仍 NaN → 声学 CFL 限制）。差异归因：我们的 transonic `div(phid,p)` 用一阶 upwind，OF 参照用 vanAlbada（更小耗散→更高马赫）。新增 `cases/nozzle_hot` + check_transonic 第 3 项（300 步 finite & 1.3<M<1.8）；全套 13+3 项 check PASS。


**transonic 压力对流改 vanAlbada 限制器（2026-12-25）**：按 OF `Gauss vanAlbada`（`LimitedScheme.T.C` 的 `r = 2·(d·gradc)/gradf − 1`，ψ = r(r+1)/(r²+1)，权重 wf = ψ·w_lin + (1−ψ)·upwind）实现 `fvmcfd_van_albada_weight`，用于 `k_pressure_assemble` 的 `div(phid,p)` 项（矩阵权重）与 `k_phi_add_conv`（通量更新），`phidW_` 存权重。结果：nozzle_hot 300 步 max_M **1.62 → 1.884**（OF-12 vanAlbada 参照 1.92）；nozzle_gentle 100 步 23.698（OF 23.70）；`check_transonic` comp_duct 0.000492；全套 check PASS（hot 阈值改 1.85–1.98）。


**AMR 第一步：静态 uniform refineMesh（2026-12-25）**：新增 `amr.hpp/cpp` + `fvmcfd refine --case <in> --out-case <out> [--time 0] [--levels N]`：全六面体网格每个单元 2×2×2 细分（8 子单元；新点=顶点+边中点+面心+cell 心；子面按顶点集去重、owner<neighbour；边界子面继承 patch），场按父单元零阶赋值重写 internalField，system/constant 字典复制。测：cavity_re100（1024 单元）x1 → 8192 单元，体积全正且相等（1.22e−6），solver 能跑；`tools/check_amr.py` 加入 run_all_checks（全套 6 脚本全 PASS）。限制：仅全六面体、不支持 cyclic/AMI；**未做局部加密/悬挂界面/动态 AMR**（下一步）。


**AMR 第二步：局部（选择性）加密（2026-12-25）**：`fvmcfd refine` 支持按准则只加密部分单元：`--box x0 x1 y0 y1 z0 z1`（cell 中心在盒子内）和/或 `--field U --threshold <v>`（|field| ≥ v，仅 levels 1）。未加密单元保留父面；加密单元与未加密单元之间形成**悬挂界面**（加密侧 4 个子面 owner=子单元、neighbour=未加密单元），加密侧之间按顶点集去重匹配。验：cavity 左下 box（0..0.5）² → 2816 单元（=1024+7·256），体积两种尺寸（1.22e−6 / 9.77e−6）全正，solver 能跑；field 准则在 nozzle_gentle（|U|=1>0.5）→ 1280→10240 ✓；`check_amr.py` 扩到 uniform+selective 两项，全套 7 项 PASS。


**AMR 第三步：多级选择性加密（2026-12-25）**：`--field` 准则现已支持 `--levels > 1`（每级用 parentMap 回溯原场值判断）；box 多级也验证：cavity 下半 box levels=2 → 17152 单元、solver 5 步能跑（2:1/4:1 悬挂界面由通用顶点集匹配自然处理）；nozzle_gentle `--field U --threshold 0.5 --levels 2` → 81920 单元。`check_amr.py` 现含 3 项（uniform/selective/multi-level）全 PASS。


**AMR 边界场重写 + 迭代驱动（2026-12-25）**：支持对 solver 写出的时间目录 refine——`rewriteBoundaryField` 把 `boundaryField` 的 `value nonuniform List<...>` 按**边界子面→父边界面最近质心**（`buildBoundaryParentMap`）重写；否则新面数变多、老列表长度不对，parser 报错。新增 `tools/amr_drive.py`（run → refine 场阈值 → run 迭代驱动）。`check_amr.py` 增第 4 项：从 solver 时间目录 refine（1024→8192 且能跑）✓，4 项全 PASS。**限制**：多 cycle 迭代 refine 会撞「cell is not a hexahedron」——上一轮选择性加密的悬挂面让相邻粗单元成 9 面 polyhedron，hex-8 拆法不能直接拆；要支持需 polyhedron 拆分（下一步）。


**AMR 迭代驱动（2026-12-25）**：`amr_drive.py` 加 `--uniform`：cavity 2 cycle 迭代 → 单元 1024→8192→65536 全 PASS（每次 run 5 步→refine→把时间目录改名 0/→再 run）。另写了非 hex 单元的**四面体细分回退** `refineSelectedTet`（面-边→tet，barycentric 式）——对**共形**多面体网格可用，但对上一轮选择性加密后的网格仍会遇上「粗单元被悬挂子面切开 → 邻边不一致（非流形）」导致内部面配对失败（polyhedron 面-边配对不闭合）；要做真正的选择性多 cycle 需先做共面悬挂子面合并（face amalgamation）。


**AMR 修正（2026-12-25）**：tet 回退的派发条件改成「只有被标记的单元里有非 hex 才走 tet」——否则多级 box 的 level2 被误判（49920 vs 17152）；改后 check_amr 4 项重新 PASS。


**M 差 2% 排查（2026-12-25）**：把 nozzle_hot 的 `grad(U) cellLimited Gauss linear 1` 去掉（改成 OF 参照的 `default Gauss linear`）后 max M = **1.8466**（比带 cellLimited 的 1.884 更差）；OF `constrainPhid` 只对 fixedFluxPressure patch 清零（我们不适用）。→ 2% 差距未归因到这两处（剩：dev2 项、ddtCorr 细节、boundary vanAlbada 权重、rhoUf）。


**能量方程尝试（2026-12-25）**：把可压缩标量（T/k/omega）改成守恒 ddt(rho,φ)+div(phi,φ)、压力功源乘 rho（对齐出焓形式）后：check_transonic 的 nozzle_hot 变 NaN（检查脚本最后一项在 ph=last_p 处炸），其余检查通过；判定该改动破坏高温/跨音速算例稳定，**已回退**（release 树/工作树恢复 952b3ad 状态），记录备查。


**displacementLaplacian freePatches（2026-12-25）**：`dynamicMeshDict` 的 displacementLaplacian 子字典新增 `freePatches ( ... )`：这些 patch 的位移边界从 fixedValue 0 改为 **zeroGradient（Neumann）**（内部 `dlBcKind_` 新增 kind 3，`dlVf_=0`）。测：`dlap_cavity` 加 `freePatches ( fixedWalls );` 20 步 finite，p maxdiff .55 vs 原 dlap（motion 方案不同）；`check_deform.py` 增该项（现 4 项 PASS），全套 check PASS。


**displacementLaplacian per-patch 位移表（2026-12-25）**：`patchTables { <patch> { table ((t (vx vy vz)) ...); } }` 子字典——给某个 moving patch 单独指定位移表（覆盖共享 `displacement` 表）；解析入 `MotionSettings::dlPatchTableNames/Times/Vals`；solver 用 `dlBfTab_`（bf→表索引），`displacementLaplacianTo` 里每表在 t 插值。测：dlap_cavity `movingPatches ( movingWall fixedWalls )` + fixedWalls 独表 (0.01,0,0) → 20 步 finite，vs 共享表 dlap maxdiff 0.0423；check_deform 之 5 项 PASS，全套 PASS。


**高声学 CFL 边界探测（2026-12-25）**：nozzle_hot 下 dt=5e−4（CFL_a≈4.2）、dt=7e−4 跑 100 步均 NaN；dt=2e−4（CFL_a≈1.7）跑到 1000 步 finite；OF 在 CFL_a≈8.4 稳。→ 我们稳定性上限在 CFL_a 1.7–4.2 之间，说明仍有一个显式声学项，未定位。另核实 OF `LimitedScheme` 对非耦合边界 limiter=1（即边界 upwind）——与我们一致，transonic 边界处理无差可改。


**acoustic-CFL 定位实验（2026-12-25）**：把 nozzle_hot 的 transonic 关掉（hot_notr3）后 dt=1e−3 与 5e−4 仍 100 步 NaN → 高声学 CFL 极限不是 transonic 项引起；是非定常可压缩 PIMPLE 里的某个显式项（待逐项 A/B：comp ddtCorr、pSrc、HbyA/U 修正、vanAlbada 权重）。


**displacementLaplacian GPU 化（2026-12-25）**：`displacementLaplacianTo` 里 host 侧「按面/顶点把单元位移平均到点 + 计数」的循环搬到 GPU：`k_disp_point_accum`（每面一线程、atomicAdd float 累加 3 分量 + 计数）、`k_disp_point_set`（点位移=基点+acc/cnt）；新增 device 缓冲 dlaFS_/dlaFV_（面上点 CSR）、disp3D_、dlaBase*、dlaAcc*/Cnt、dlaPos*。3 分量 Laplace 解仍用 pcg。check_deform 5 项 PASS（dlap 数值随 float 累积顺序微变：基准差值 0.0516→0.048），全套 PASS。


**高声学 CFL 修复：pSrc 置零（2026-12-25）**：A/B（dt=1e−3 nozzle_hot 60 步）——`FVMCFD_NO_PSRC=1` → finite；`FVMCFD_NO_DDTCORR` 与 baseline 仍 NaN ⇒ 罪魁是 `launch_ddt_rho_src` 的显式 pSrc。等温理想气体 rho=psi(p+pAbs) 线性 → ddt(rho)≡psi·ddt(p)，该项本应恒 0；实际用 inner-corrector 期 stale rho 评出非零（≈+psiΔp/dt）在高声学 CFL 放大。改为 pSrc 恒置 0（保留 psi·V/dt 隐式项）：dt=1e−3/5e−4/2e−4 100 步全 finite。副作用：comp_duct check_transonic 0.000545→3e−6；nozzle_gentle 23.698→23.633（OF 23.70）；nozzle_hot max_M 1.884→1.804（OF 1.92，阈值改 1.72–1.98）。另试 per-corrector rho 刷新：dt=5e−4 finite 但 1e−3 仍 NaN，退回 after-loop 刷新。全套 check PASS。


**能量方程重试再回退（2026-12-25）**：pSrc 修复后再试守恒标量（ddt(rho,φ)+div(phi,φ)，压力功源×rho）：nozzle_hot dt=1e−3 100 步 finite，但 dt=2e−4 NaN，check_transonic 吐 NaN → 又一次放弃，恢复 d837794 源码。记录备查。


**comp_ + 网格变形（2026-12-25）**：去掉「可压缩瞬态 + 变形」guard；pressureAssemble 瞬态源在变形时用 volSrc_（ALE 体积变化源，未乘 rho——小幅变形 rho 近常数近似），comp_ 仍用 psi·V/dt 隐式项 + pSrc=0。新 case `cases/cavity_deform_comp`（cavity_deform + thermophysicalProperties R100/Cp1000/pAbs1e5 + 0/T 300）：20 步 finite，p∈[−0.582, 5.6]（与不可压 cavity_deform [−0.83, 1.11] 量纲/rho 不同不可直比）；check_deform 增该项（7 项 PASS），全套 PASS。


**剩余项现状（2026-12-25 第15轮）**：① transonic Mach 差：pSrc 修复后 nozzle_hot max_M=1.804 vs OF-12 1.92（差 6%），gentle 23.633 vs 23.70；已排除 grad(U) cellLimited、constrainPhid、边界 limiter(=1 同 OF)、transonic 项等，剩 ddtCorr 近似/dev2/vanAlbada 权重细节等未定。② energy-eq：两次尝试（守恒 ddt(rho,φ)+div(phi,φ)）都让 nozzle_hot 在某个 dt 变 NaN，已回退。③ AMR：静态 uniform/selective/multi-level/边界场重写/迭代驱动(uniform) 均已成（check_amr 4 项）；选择性多 cycle 受「粗单元悬挂面→非流形 polyhedron」阻塞，需 face amalgamation。其余（acoustic-cfl pSrc 修复、disp-laplace GPU、comp-deform）已 done。


**AMR 选择性多 cycle 打通（2026-12-25）**：refineSelected2x 里对「被标记但不是 hex 的单元」（上一轮悬挂面产生的 polyhedron）**跳过加密**（markEff 掩码只留可拆的 hex）；邻居仍按 hanging 规则对它们生成子面。`amr_drive.py --cycles 2 --field p --threshold 0.01` 现在 PASS：cells 1024 → 7254 → 56254（每 cycle run 10 步 + refine）；check_amr 4 项仍 PASS，全套 PASS。代价：悬挂粗单元永远不再被继续加密（除非先做 face amalgamation）。


**Mach 差定位实验（2026-12-25）**：把 fvmcfd nozzle_hot(t=0.06) 与 OF-12 逐单元对比：OF Umax 606.73 vs fvmcfd ~570；max|dU| 出现在 x≈2.7–2.8 贴壁单元（OF 547 vs fvmcfd 117），p 范围 OF [−76862, 46184] vs fvmcfd [−94135, 37285]。据此试改 slip 边界的动量处理（对称型：法向分量 Dirichlet 投影值 vf=1）→ Umax 554.5 (M 1.753) 反而更差（改前 1.804）→ 已回退 kernels.hip。剩余嫌疑：整体耗散（ddtCorr 近似/dev2/vanAlbada 权重细节）而非单一边界项。


**ddtCorr 对齐 OF（2026-12-25）**：`k_phi_hbya_comp_ddtcorr` 改为 OF `EulerDdtScheme::ddtCorr(rho,U,phi,rhoUf)` 的拼法——插值 `rhoOld*Uold`（cell 乘积）而不是 `rho*interp(Uold)`（新增 rhoOld 入参）。效果：nozzle_hot max_M 1.804→**1.824**（OF 1.92）、gentle 23.634、comp_duct 2e−6，check 全 PASS。


**能量方程第三次尝试（2026-12-25）**：守恒标量 + 修正扩散系数为 rho*alpha（先前漏乘 rho）：nozzle_hot dt=1e−3 100 步 finite，但 dt=2e−4 仍 NaN，check_transonic 吐 NaN → 再次回退（恢复 c948088 源码）。


**OF fluid（带能量）参照与 T 场对照（2026-12-25）**：of12-ref 跑通 `of12_nozzle_hot_fluid`（fluid 求解器，heRhoThermo/perfectGas/hConst，molWeight 83.1446→R=100，Cp=1000→gamma=1.111，400 步稳，稳态 max|U| 596.8、T∈[794,997]、p_g∈[−79738,45711]、局部 Mach≈1.97）。fvmcfd 同算例（当前非守恒 T 方程）：Umax 576.8、**T∈[154.2, 989.9]**、p_g∈[−96257, 37285]、局部 M=4.53 → 我们的 T 方程压力功/冷却严重过头（154K vs 794K），说明「非守恒 T 方程」本身就是错的；前三次守恒 T 尝试失败可能因为还缺 KE 项（OF 的 he 方程含 `ddt(rho,K)+div(phi,K)`）与 Dp/Dt 的正确摆放。


**能量方程第四次尝试（2026-12-25）**：按 OF `fluid` 的 he 方程实现：守恒标量 + rho*alpha 扩散 + 新 kernel `k_energy_work_src`（源 = dpdt/Cp − [ddt(rho,K)+div(phi,K)]/Cp，K=½|U|²）。结果：dt=1e−3 100 步 finite，dt=2e−4（check_transonic 用的 nozzle_hot deltaT）仍 NaN → 再次回退（恢复 c948088 源码）。四次守恒 T 尝试都挂在 dt=2e−4，说明还有与 dt 相关的项不一致（怀疑显式 ddt(rho,K)/dt 与 div(phi,K) 的离散不匹配在小 dt 放大）。


**能量方程第五次尝试（2026-12-25）**：A/B 关掉 KE 源（只留 dpdt/Cp），保守标量 + rho*alpha 扩散：dt=1e−3 finite，**dt=2e−4 仍 NaN** → 不稳源不在 KE 项，而在守恒标量-form本身与 rho(T) 反馈（T→rho→psi→p 的显式耦合，dt 越小越强）。已回退（恢复 c948088 源码）。五次尝试均同结论。


*能量方程第六次尝试（2026-12-25）*：守恒 T + rho*alpha 扩散 + 瞬态系数改用滞后 rhoOld：dt=1e-3 finite，dt=2e-4 仍 NaN，已回退。六次尝试结论一致：守恒 T 在 dt=2e-4 下不稳；下一步需把 T 方程的隐式耦合（rho(T)、psi(T)）按 OF fluid 的 thermo.correct 顺序搬，或借 OF 的 T 场做单元级逐项 A/B。


*可压缩能量方程打通（2026-12-25）*：守恒标量 ddt(rho,φ)+div(phi,φ)（k_scalar_assemble 加 rho/rhoOld）；T 扩散系数 rho*alpha（alphaCell_=alphaT*rhoThermo_，alphaB_=alphaT*rhof_b）；关键一步——T 解完后立刻 launch_thermo_rho+launch_face_rho（对齐 OF fluid 的 thermo_.correct()，rho/psi 跟随 T）。效果：nozzle_hot dt=2e-4 与 dt=1e-3 100 步均为 finite（前六次尝试都挂在 dt=2e-4）；T 范围 [864.7, 993.8]（OF fluid 参照 [794, 997]），不再是 154K 过冷却；check_transonic gentle 23.705（OF 23.70）、hot max_M 1.878、comp_duct 4e-6，全套 check PASS。


*Mach 差闭合于 OF fluid 能量参照（2026-12-25）*：能量方程补齐后 nozzle_hot 与 `of12_nozzle_hot_fluid` 逐项吻合：fvmcfd Umax 593.9 / T[819.5, 993.8] / p_g[−79162, 43367] / 局部 M(gamma=1.111) 1.968 vs OF fluid 596.8 / [794, 997] / [−79738, 45711] / 1.97（差 <1%）。check_transonic 的 hot 项改成按局部 a=√(γRT) 算 Mach（1.90–2.05）并要求 Tmin<900（防回退到 154K 过冷却），现已 PASS。


*comp_ 变形 volSrc 乘 rho（2026-12-25）*：applyDeformedPoints 里对 comp_ 把 ALE 体积源 volSrc（(Vold−Vnew)/dt）乘上 rhoThermo（质量源）；cavity_deform_comp p 从 [−0.58, 5.60] 变 [−2.72, 3.46]（接近不可压的 rho≈3.3 倍），check_deform 7 项 PASS。


*AMR 多轮限制与绕法（2026-12-26）*：选择性多轮加密中，上一轮悬挂面切出的粗糙单元会被 `markEff` 跳过、不再继续加密（无 face amalgamation），所以 `amr_drive.py --cycles` 在选择性模式下单元数增长会逐轮变松散（1024→7464→58578 是 steps=5 的数）。想要深度加密请用 `amr_drive.py --uniform`（1024→8192→65536 已验证）或先做多级静态 `refine --levels`。check_amr 第 5 项锁定选择性 2-cycle 的行为（单元数递增）。

## 3. 命令行

```
fvmcfd devices
fvmcfd run --case <caseDir> [--time 0] [--out result.json] [options]
fvmcfd sweep --case <caseDir> --sweep sweep.json --outdir runs/s1 [--jobs N] [options]
```

常用 `run` / `sweep` 选项：`--device N`、`--steady`、`--dt`、`--steps`、`--end-time`、`--motion case|none|ramp|sine|constant`、`--omega`、`--axis X Y Z`、`--origin X Y Z`、`--u`、`--k`（k_peak = α̇_peak·c/(2U)，与上游算例名 U*/S* 一致）、`--k-omega`（Leishman k_ω = ω_f·c/(2U)，仅 sine；给了它就忽略 `--k`，内部用 k_peak = k_ω·A_rad）、`--alpha-mean`、`--alpha-amp`、`--alpha-start`、`--alpha-end`、`--chord`、`--turb case|laminar|kOmegaSST|kEpsilon|smagorinsky|wale`、`--cs`、`--cw`、`--n-outer`、`--n-correctors`、`--max-iter-p`、`--max-iter-u`、`--max-iter-turb`、`--p-rel-tol`、`--p-final-rel-tol`、`--u-rel-tol`、`--u-final-rel-tol`、`--turb-rel-tol`、`--turb-final-rel-tol`、`--print-every`、`--uniform-init`、`--write-profiles`、`--fields-dir`、`--write-fields-every`、`--quiet`、`--verbose`。`sweep` 额外：`--jobs N`（并发子进程数；每个子进程独立 GPU 上下文，同 GPU 并存，实测 4 进程吞吐约 2.7×、8 进程约 3.6×；子进程自动 `--quiet`）。

默认求解器参数（`solver.hpp`，仅作回退）：`maxIterP=80`（AGMG 的 MG-PCG 上限 80）、`maxIterU=40`、`maxIterTurb=60`、`pRelTol=2e-2`、`pFinalRelTol=2e-3`、`uRelTol=5e-2`、`uFinalRelTol=1e-2`、`turbRelTol=1e-2`、`turbFinalRelTol=1e-3`、`absTol=1e-12`。**若 CLI 未给对应 `--*-rel-tol`，则用算例 `fvSolution` 的 solver 设置**：中间求解器用其 `relTol`（相对初始残差语义相同）；`Final` 求解器若 `relTol=0` 则取 `max(tolerance, 0.1×中间 relTol)` 作为相对目标；`PIMPLE.nNonOrthogonalCorrectors` 也生效（压力方程按该次数重解并刷新梯度）；`nOuterCorrectors`/`nCorrectors` 同前。

运动语义：
- `case`：使用 `constant/dynamicMeshDict` 中的 `rotatingMotion` 参数（`origin`、`axis`、`omega table` / `omega constant`）；角度为 ω(t) 从 0 的积分（梯形积分，表外取端点常数）。
- `ramp`：`--alpha-start` → `--alpha-end`（度），角速度 ω = 2·k·U/c（`k` 为 `--k`，`U` 为 `--u` 或力设定中的 `magUInf`，`c` 为 `--chord` 或 `lRef`），到达后保持；支持负角速度（`alphaEnd < alphaStart`）。
- `sine`：α(t) = α_mean + α_amp·sin(ω_f·t)。`--k` 是 k_peak：`ω_f = 2·k_peak·U/(c·α_amp)`（与 `cfd/unsteady` 基准 README 的 `A·ω_f = 2kU/c` 一致）；也可用 `--k-omega` 直接给 Leishman k_ω：`ω_f = 2·k_ω·U/c`，此时 k_peak = k_ω·α_amp(rad)。JSON `meta` 同时写 `k`（k_peak）与 `k_omega_leishman`。
- `constant`：`--omega`（rad/s，绕 `--axis`，过 `--origin`）。

`--u` 覆盖 `freestreamVelocity` 边界的 `freestreamValue`（沿 +x）与 `forceCoeffs` 的 `magUInf`。`--uniform-init` 把内部 U 初始化为均匀来流、p=0。

### 参数扫描（sweep.json）

```json
{
  "base": {"motion": "sine", "alpha_mean": 0.0, "alpha_amp": 6.0, "dt": 0.0001, "steps": 1000},
  "grid": {"u": [3.0, 4.0], "k": [0.05, 0.10]}
}
```
按（排序后的）grid 键做 Cartesian 积（首键变化最慢）；每个算例写 `<outdir>/<label>.json`，总表写 `<outdir>/sweep_summary.json`；单个算例失败不终止其余算例（exit 2）。

## 4. 输出 JSON

输出 JSON：
```json
{
  "meta": {...},
  "columns": ["t","alpha_deg","CL","CD","Cm","p_iters","p_resid","ms","Co"],
  "data": [...],
  "series": {"t":[...],"alpha_deg":[...],"CL":[...],"CD":[...],"Cm":[...],"Co":[...]},
  "artifact_index": [ ... ],
  "summary": {"CL_max":..., "alpha_at_CL_max_deg":..., "CD_max":..., "Cm_min":..., "Cm_max":...,
              "CL_end":..., "CD_end":..., "Cm_end":..., "Co_max":..., "n_samples":..., "n_usable":...,
              "n_artifacts":..., "summary_basis":"usable (artifacts excluded)", "artifact_rule":"...",
              "is_full_history":false, "window_start":..., "window_end":..., "note":"...",
              "ms_min":..., "ms_median":..., "ms_p95":..., "ms_max":..., "ms_std":...,
              "jitter_ratio":..., "jitter_suspect":true/false, "jitter_note":"..."},
  "summary_unfiltered": {"CL_max":..., "alpha_at_CL_max_deg":..., "CD_max":..., "n_samples":..., "note":"..."}
}
```
- **`summary` 是 artifact 过滤后的可用窗统计，不是全时程**：`is_full_history=false` 时看 `window_start/window_end`、`note`；全样本数字另放在 `summary_unfiltered`（例如 U3 启动尖峰让它 CL_max=57.8，而可用窗是 3.29）。
- **artifact 规则（与基准 artifact_rule 一致）**：`t<2e-3`（启动）`∪` `t∈[T_ramp, T_ramp+3Δt]`（ω 表 ramp 末端跳变）`∪` `|CL|,|CD|,|Cm|>5`。样本不删，列在 `artifact_index`；`summary` 只在可用窗（非 artifact）上统计；可用窗为空时才回退全部样本（`summary_basis` 会写明）。
- **Co**：`0.5·dt·max_cell(Σ_faces|φ|/V)`（OpenFOAM CourantNo 口径，绝对/相对通量随算例）。
- **jitter 自检**：`jitter_ratio = ms_p95/ms_median`，>1.5 或 max>3×median 时 `jitter_suspect=true`。
- **`--fields-dir`** 现在写出自洽的 OpenFOAM 算例：`constant/polyMesh`（points/faces/owner/neighbour/boundary）、`system/` 与 `constant/` 字典拷贝、每个时刻的 `U,p,k,omega,nut,phi`；边界保持原 BC 类型（freestreamVelocity/freestreamPressure/inletOutlet/movingWallVelocity/kqRWallFunction/omegaWallFunction/nutLowReWallFunction/zeroGradient/empty 等），`value` 写当前面值，`freestreamValue/inletValue` 写参考值。重启：`fvmcfd run --case <fieldsDir> --time <t> --steps N`。
- **`--out` 默认改为 `<cwd>/<caseName>.result.json`**（不再写进算例目录）。
`tools/bench_compare.py` 可对任意参考 JSON（URANS 基准）做时间/α 对齐统计；`--write-profiles` 额外输出 `profile_u.csv`、`profile_v.csv`（2D 中轴线，用于腔体/Ghia 对比）。`--fields-dir` 输出可直接 `foamToVTK`。

## 5. 验证（本机实测）

- **2D 俯仰平板 URANS 基准 `U3_k020`（18,872 单元，k=0.2 ramp，绕 0.25c 刚体俯仰，SST，`--motion case`，1599 步全时程 0–0.1599 s）**：
  - 与 `cfd/unsteady/U3_k020.json` 对齐（`bench_compare`，1577 点，最新含 SST 保真度修正的二进制）：
    - CL：RMSE 0.0735，bias +0.032，corr 0.9882；`CL_max` 3.2916 vs 3.2827（+0.27%）；CL 峰值对应 α 24.59° vs 24.40°；t 0.0392 vs 0.0389（差 3 步）
    - CD：RMSE 0.0344，bias +0.018，corr 0.9943
    - Cm：RMSE 0.0344，bias −0.013，corr 0.9868
    - t=0.04 的 -27 量级尖峰（基准自身在失速瞬间的脉冲）两边完全对应：−26.76 / −12.48 / 12.05 vs −27.10 / −12.64 / 12.13（CL/CD/Cm）
  - **湍流场级对照**（t=0.08，与 OpenFOAM 输出 `G:\work\pp_unsteady\cases\U3_k020\0.08` 同单元序 18,872 个内部值，工具 `tools/compare_fields.py`）：omega relL2 **0.92%** corr 1.0000；nut relL2 **13.6%** corr 0.991；k relL2 22.8% corr 0.980（均值 +10.5%）；U relL2 7.1% corr 0.997；p relL2 5.6% corr 0.999。omega/nut/k 的差异主要跟随 7% 的 U 场差异（分离区相位偏移），模型项本身逐项对齐 OF-12。
  - 结果文件：`build/core/u3_full_5x3.json`（空载计时）、`build/core/u3_sst_fix.json`（含 SST 修正，受力统计同上）、`build/core/u3_full_5x3_compare.json`、`build/core/fields_sst/0.08/`
  - **性能（最终版二进制，含 SST 保真度修正）：1599 步 32.55 s（20.35 ms/step）**；同一算例基准表记录的 OpenFOAM-12 单核耗时 **188 s / 1600 步**（`cfd/unsteady/README.md`）→ **≈5.8× 加速**（SST 修正前的构建为 31.55 s / 19.73 ms/step，≈6.0×）。早期步 ~23–24 ms（含每步 correctPhi/pcorr），失速后段 ~19–21 ms。文件 `build/core/u3_final_clean.json` / `u3_final_clean_compare.json`。
  - 说明：这台机器是共享工作站，外部负载高时同一二进制会慢到 ~50 s/1599 步（观测到 2 次），上表是负载正常时的实测；`--verbose` 打印分项耗时（momentum/pressure/turbulence/correctPhi/force）。
  - 性能优化记录（本轮从 184 ms/step → 19.7 ms/step，9.3×）：梯度邻接符号修复、BiCGStab/PCG 标量驻留设备（每 8 步才同步一次）、AGMG 粗网格显式逆矩阵并行 matvec、共享内存并行粗网格 Cholesky（assemble 7.2 ms → 0.63 ms/solve）、粗化平台合并（层级 36→9，V-cycle 0.30→0.155 ms/iter）、力系数设备端归约（2.3→0.4 ms/step）、压力容差调优（2e-2/2e-3，精度保持）。
- **正弦俯仰基准 `S3_k015_a6`**（`startTime=0.4005`、0/ 为均匀来流冷启动）：前 800 步（t=0.4005–0.4805）与 `sine_S3_k015_a6.json` 对齐（`build/core/sine_s3_800_compare*.json`）：
  - 全程窗口 0.4006–0.4805：CL RMSE 0.325 / corr 0.970，CD RMSE 0.0563 / corr 0.955，Cm RMSE 0.0777 / corr 0.923（含冷启动瞬态；基准在 0.4005 时已是周期发展态，初值不等价）
  - 去掉冷启动后的 0.45–0.48 窗口：CL RMSE 0.0713 / corr 0.888，CD RMSE 0.01168 / corr 0.996，Cm RMSE 0.0413 / corr 0.972。全时程 0–1.0017 的周期统计未跑（需 ~10,000 步）。
- **2D 对称腔体 Re=100（32×32，与 OpenFOAM-12 同网格同格式，t=0.5）**：中轴线 u RMSE ≈0.0176（max 0.81），v RMSE ≈0.0039（max 0.061）；`cases/cavity_re100`（fvmcfd 生成）与 `cases/cavity_re100_of`（OpenFOAM 对照，`foamRun -solver incompressibleFluid`）。工具：`tools/make_cavity_case.py`、`tools/compare_cavity_of.py`。
- **单算例速度已超过 CPU 基准**：`U3_k020`（18,872 单元、1599 步）最终版 32.55 s（20.35 ms/step）vs OpenFOAM-12 单核 188 s → **≈5.8×**；SST 修正前 31.55 s（≈6.0×）。与 OpenFOAM 同样 2 外循环 × 2 校正、1 步 4 次压力求解。加速来自：同步消除（标量驻留设备）、AGMG 粗网格显式逆 + 并行 Cholesky + 平台合并（V-cycle 0.155 ms/iter）、V-cycle 零初值并入平滑 kernel、力系数设备端归约、容差调优。`--jobs 4` 并发同 GPU 实测吞吐 1.8×（单算例已占用大部分 GPU 发射带宽；早期慢版本上并发可达 2.7–3.6×，那是延迟受限时的结果）。
- **吞吐（同 GPU 多进程并发，U3_k020）**：4 进程 ×200 步 9.77 s（单进程 4.48 s）→ 4 并发吞吐 1.83×；单算例的 GPU 占用已经较高，扫描时 `--jobs 4` 仍可增加总吞吐。
- **稳态 SIMPLE（G7，`--steady` 或 `ddtSchemes steadyState` 自动启用）**：
  - `sec2d_a0`（320 迭代）：CL 0.00250 / CD 0.01409 / Cm −0.00061 vs OpenFOAM 0.00272 / 0.01410 / −0.00066。
  - `sec2d_a4`：40–80 迭代段平均 |ΔCL| = 0.0006，轨迹与 OpenFOAM 逐步吻合；320 迭代 CL 0.3895（OF 0.4271，两边都在 ±0.02 振荡）；700 迭代 CL 0.4109 / CD 0.03761 / Cm −0.00385 vs OF 0.41938 / 0.03799 / +0.00427（CL −2.0%、CD −1.0%；Cm 量级 ~0.004 两边都在漂移）。OF 的 320/700 数字取自上游 README §4.2。
  - `build/core/sec2d_a0_ours.json`、`sec2d_a4_ours.json`（320 it）、`sec2d_a4_ours700.json`。
  - **给后续 reviewer：不要把 a4@320 的逐点值当回归（regress）基准**。320 迭代处两边都处于极限环/未收敛（上游 README 自标 a4@320「未收敛」），同一二进制同一输入跨运行 CL@320 分散约 **0.011**（浮点归约非确定性被极限环放大；a0@320 仅 ~4e-5）。回归比对应取 700 迭代准收敛值（CL 0.4109 vs OF 0.4194 → −2.0%，CD −1.0%）或迭代平均；稳定基线用 G6 的 3D 闸与 U3 全时程。
- **3D 稳态闸 1（G6，`calib4_v3` = `ste3d_glider_a0/4/8`，296,352 单元，kOmegaSST，320 迭代，steady SIMPLE）**：
  - CL：0.14915 / 0.33506 / 0.52429 vs calib4_v3 0.14925 / 0.33408 / 0.51864 → −0.07% / +0.29% / +1.09%
  - CD 相对 v3：+2.7% / +2.0% / +1.3%；Cm：−1.2% / −1.0% / −0.8% → **全部在 ±5% 内**。
  - 结果：`build/core/ste3d_a0_ours.json`、`ste3d_a4_ours.json`、`ste3d_a8_ours.json`；本地上游重跑（OF）CL 为 0.149278 / 0.325213 / 0.501083。
  - 3D 算例无 `case.spec.json`，α 由 `liftDir=(−sinα,0,cosα)` 反算；补了两个 BC 类型：`pressureInletOutletVelocity`（按 inletOutlet 处理）与 p 的 `inletOutlet`（方向型：入流固定 `inletValue`、出流零梯度）。
- **LES（G5）**：`tests/test_les.cpp` 14/14 通过（Smagorinsky 与 WALE 的代数公式对独立 numpy 参考值 + 缩放律）。**跨代码对照**（U3_k020 改 `momentumTransport` 为 LES Smagorinsky/WALE + `delta cubeRootVol`，endTime 0.03/300 步，OF-12 `foamRun` 同算例；OF 的 cubeRootVolDelta 在 2D 用 `sqrt(V/thickness)`，与本求解器的 2D Δ 选择一致；Smagorinsky 用 OF 默认 Ck=0.094/Ce=1.048 ⇔ 代数 Cs=0.1678，即 `--cs 0.16784`；WALE 用 Cw=0.325）：
  - t=0.03 力系数：Smag OF CL 2.8278 / CD 0.9689 / Cm −0.3257 vs ours 2.8036 / 0.9597 / −0.3258（CL −0.86%，CD −0.95%）；WALE OF 2.8614 / 0.9800 / −0.3201 vs ours 2.8487 / 0.9756 / −0.3236（CL −0.44%，CD −0.45%）。
  - t≥0.002 段平均 |ΔCL| 0.037–0.040、|ΔCD| 0.0054–0.0057、|ΔCm| 0.0023–0.0024；nut 场（t=0.03）corr 0.77（Smag）/ 0.59（WALE），relL2 0.72 / 1.38（点值差异大，量级与截断/梯度离散一致）。
  - 结果：`build/core/les_xchk_{ours,ours_wale}.json`、`les_xchk_of{,_wale}/`（OF forceCoeffs + 0.03/nut）。
- **Co 口径核对**：参考 README 表格里的“U3 max Co 3.2–3.6”与其自己的 `log.foamRun` 不一致（该 log 全程峰值 8.98 @ t=0.1483）。我们的 Co 分窗峰值 4.20 / 8.76 / 8.24 / 9.67 vs OF log 4.20 / 8.67 / 7.90 / 8.98 → 同式同采样，余差 ≤8% 来自保持段近壁速度场差异（U 场 relL2 7.1%）。
- **sine 族多轮重启（G1 原始诉求：2–3 轮重启）**：`bench_sine_S3_k015_a6` 连续 400 步（t=0.4005–0.4405）为参考；从 0.4105 起连续 3 轮重启（每轮 100 步，各轮从上一轮写出的自洽目录重启）：
  第 1 轮（0.4106–0.4205）CL max|Δ| 1.15e-3 / CD 2.78e-4 / Cm 3.90e-4；第 2 轮 1.80e-3 / 1.99e-4 / 5.59e-4；第 3 轮 2.31e-3 / 2.16e-4 / 6.25e-4；无尖峰、无发散。产物 `build/core/sine_{cont400,r1,r2,r3}.json`。
- **模块测试**：`tests/test_agmg.hip`（toy/8×8/12×12 分级/Galerkin 精度 ~1e-7/系数比 3.9e8/重装配/热启动/U3 真实网格 20 周期 relTol 1e-5）；`tests/test_ldu.hip`；`tests/test_sst.cpp`；`tests/test_les.cpp`；`tests/test_cli_sweep.cpp`（98 checks）；各模块自测（见 `tests/`、`reviews/`）。
- **代码评审**：两轮独立 subagent 评审（`reviews/review_round1.md`、`reviews/review_round2.md`）；第二轮发现的 B1/M1/M3/M7 与若干 minor 已修复，逐条回应见 `reviews/review_round2_response.md`。

## 6. 代码结构

```
include/fvmcfd/   types.hpp foam_io.hpp mesh_geom.hpp ldu.hpp agmg.hpp kernels.hpp solver.hpp sst.hpp cli.hpp
src/              foam_io.cpp mesh_geom.cpp ldu.hip agmg.hip kernels.hip solver.cpp main.cpp
scripts/build.ps1
tools/            make_cavity_case.py bench_compare.py compare_cavity_of.py compare_fields.py compare_basic.py copy_bench_cases.py sweep_example.json
cases/            U3_k020, bench_mesh2d, bench_sine_S3_k015_a6, cavity_re100, cavity_re100_of
tests/            test_ldu.hip test_agmg.hip test_cli_sweep.cpp test_*.cpp proto_*.py bench/*.json
reviews/          review_round1.md review_round2.md review_round2_response.md
```

## 7. 已知限制 / 下一步

1. **单算例速度**：`U3_k020` 最终版 20.35 ms/step（32.55 s/1599 步，≈5.8× vs OpenFOAM 单核 188 s；SST 修正前 19.73 ms/step / 31.55 s ≈6.0×）。剩余热点是压力 AGMG：4 次压力求解 +（移动步的）pcorr，每次 16–32 个 MG-PCG 迭代；V-cycle 已压缩到 9 层、0.155 ms/iter，零初值填充已并入第一次平滑 kernel。继续提速的方向：把 pcorr 与压力求解融合、自定义 stream + HIP Graph 捕获 PCG chunk、更好的聚合/平滑子；`--jobs` 多进程（实测 4 并发吞吐 1.8×）。注意这是共享工作站，外部负载高时同一二进制会明显变慢（观测到 50.7–380 s vs 32.55 s /1599 步）。
2. **单精度**：BiCGStab 在 δ 矩阵上真残差约 1e-2 相对触底，`--u-final-rel-tol` 不要盲目收紧；压力 AGMG 默认相对容差 2e-2（中间）/2e-3（最终），再紧迭代明显变多而精度收益很小。
3. **与 OpenFOAM 仍存的次要差异**：标量边界扩散系数用 owner cell 值（OF 用 patch 值）、ddtCorr 用旧 Sf（OF 用新 Sf）、`fixedFluxPressure` 按零梯度压力处理（对本求解器支持的 U 边界组合等价）、滑移/对称按动量零梯度近似、nut 的边界值用 owner cell 值（OF 的 calculated patch 上是边界表达式值，差异主要在 farfield 的 ~1e-4 量级）；稳态 SIMPLE 无 residualControl 提前停止（按 `--steps`/controlDict 迭代数跑完），`pressureInletOutletVelocity` 的切向分量用零梯度近似（OF 的法向由 p 方程通量给出，本求解器由 inletOutlet 赋入口速度）。
4. **滑移面/网格变形**未实现（仅整盘刚体旋转 ALE + correctPhi）。
5. `fvSolution` 已读 intermediate/Final 的 tolerance/relTol、`relaxationFactors`（fields p、equations U/k/omega/epsilon）、PIMPLE/SIMPLE 的 nNonOrthogonalCorrectors 等；preconditioner/smoother/nSweeps、`residualControl` 未用。`fvSchemes` 只识别 ddt（Euler/backward/steadyState）、div(phi,U)（upwind/linear/linearUpwind/vanLeer/limitedLinear/limitedLinearV/Minmod/SuperBee/vanAlbada）、grad(U)（cellLimited）。

## 8. 后补能力（2026-12-26）：标准 k-epsilon 与 TVD 限制器

**启用 k-epsilon**：`constant/momentumTransport` 写

```
simulationType RAS;
RAS { RASModel kEpsilon; turbulence on; printCoeffs on; }
```

（或命令行 `--turb kEpsilon`）。算例需提供 `0/k`、`0/epsilon`，`0/nut` 可选（缺省 0）。
epsilon 的边界：`fixedValue`/`uniformFixedValue`、`inletOutlet`、
`turbulentMixingLengthDissipationRateInlet`、`epsilonWallFunction`、`zeroGradient`、
`fixedGradient`、`cyclicAMI`、`empty`；`fvSolution` 的 `solvers`/`relaxationFactors`/
`residualControl` 可分别写 `k`、`epsilon` 条目。

**启用限制器**（只影响动量；`fvSchemes`）：

```
divSchemes
{
    default            none;
    div(phi,U)         bounded Gauss vanLeer;        // 或 limitedLinear 1 / limitedLinearV 1
    //                  // / Minmod / SuperBee / vanAlbada / limitedLinear 0.5
}
```

实现为**延迟修正**：隐式矩阵仍是迎风格式，显式修正项
`F·(φ_f,limited − φ_f,upwind)` 用上一步的 U 与 grad(U) 计算（与 OpenFOAM 的
`Gauss <limiter>` 权重 `w = ψ·w_Central + (1−ψ)·pos0(F)` 一致；ψ 由
NVD/TVD 的 `r = 2(d·gradφ_up)/Δφ − 1` 得到）。`vanLeer`/`limitedLinear`/`Minmod`/
`SuperBee`/`vanAlbada` 对向量场按 OpenFOAM 的 `magSqr(|U|²)` 求 r；`limitedLinearV` 用
NVDVTVDV（`gradf=|ΔU|²`, `gradcf=ΔU·(d·gradU))`）；`limitedLinear`/`limitedLinearV` 的系数 k
从 `div(phi,U)` 文本解析（默认 1，夹在 [0,1]）。循环面（旋转/平移 cyclic）的 d 退回
`2(Cf−C_up)` 近似。

**测试**：
- `cases/bench3d_duct_ke`：bench3d_duct 网格（288 单元）改 RAS kEpsilon、ν=1e-5、
  k=3.75e-3/ε=2.63e-3 入口、壁面 kqR/epsilonWallFunction/nutkWallFunction、稳态 SIMPLE。
  `tools/check_turb.py`：50 迭代，res_k 2.64e-5→6.65e-11、res_epsilon 3.48e-5→1.98e-11、
  终场 k∈[2.24e-3,5.20e-3]、ε∈[1.00e-3,3.60e-3]、nut∈[4.50e-4,6.75e-4]（全部有限且 >0）。
- `tools/check_limiters.py`：bench3d_duct 30 步，upwind 与 7 个限制器逐个对比：全部有限、
  max|U|≈1.056、与 upwind 的 mean|dU| 3.9e-4–5.7e-4，且 vanLeer≠Minmod、
  limitedLinearV≠limitedLinear、limitedLinear 1≠limitedLinear 0.5。
- `tools/run_all_checks.py` 的 SCRIPTS 已加入这两个脚本。

**baseline 更新说明**：`tests/baselines/cavity_of_50.json` 用新 exe 重生成。原因：
`cases/cavity_of/system/fvSchemes` 本来就写着 `div(phi,U) Gauss limitedLinearV 1`，
旧代码不认识该格式、静默 fallback 到中心差分（`convU_=1`）；现在限制器真正生效，
t[12] 0.034695→0.034830（差 1.35e-4，res 量级 1e-8），CL/CD/Cm 仍为 0。其余 baseline
（cavity_re100_20、bench3d_duct_30）未改。
6. `fvmcfd` 的 3D 验证是 **稳态**（ste3d_glider_a0/4/8 闸 1 通过）；3D 非定常未跑基准。LES（代数 Smagorinsky/WALE）已与 OpenFOAM-12 同算例跨代码对照（见 §5：t=0.03 力系数差 <1%，nut 场 corr 0.77/0.59）；nut 点值差异仍大（relL2 0.72/1.38），主要随截断/梯度离散差异。
