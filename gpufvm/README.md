# gpufvm — GPU VOF-FVM 引擎（糊球案承制，GPUFVM_SPEC.md）

单精度 HIP（gfx1200 / RX 9060 XT）不可压两相 VOF-FVM 求解器。复用 fvmcfd 的 polyMesh 读取（`fvmcfd/src/foam_io.cpp`，新增
`readVofCase`）、几何（`mesh_geom.cpp`）与 LDU 布局/AGMG；VOF、本构、λ、接触角、重力、自适应 dt、诊断为本目录新写。
**重要：本引擎在 `fvmcfd` 上有两处无侵入新增**：`include/fvmcfd/vof_io.hpp`（VofCaseData / readVofCase）、
`foam_io.cpp` 的 `readVofCase`；`types.hpp` 的 `PatchFieldData.theta`。原有单相路径不受影响（重编通过）。

规格验收状态见 `CONTINUE.md`（逐轮实测）与下文 "验证结果 / 未闭合项"。

验收现状一页纸：见 `ACCEPTANCE.md`。

## 1. 构建 / 运行

```
cd D:\_c_offload\default-workspace\fleet3\work\lagrangian\gpufvm
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build.ps1
set PATH=E:\gpuoff\msi_scratch\PFiles64\AMD\ROCm\7.2\bin;%PATH%
build\gpufvm.exe case-info <caseDir> [timeName]
build\gpufvm.exe run --case <caseDir> [--time <t0>] [--steps N | --end-time T] [--dt D] [--out x.json] [--write-fields <dir>] [--print-every K] [--quiet] [--verbose]
```

* `--time`：从给定时间目录续跑（`142.03` → `t_` 取自目录名），可选读 `lambdaDST` 初场；`--write-fields <dir>`：结束时写 OpenFOAM ASCII 场（`<dir>/<t>/{alpha.water,U,p_rgh}`）。
* 环境开关：`GPUFVM_NCORR`（PISO 纠正轮，锚案建议 4）、`GPUFVM_PTOL`（压力相对容差，建议 3e-4）、
  `GPUFVM_NNONORTH`、`GPUFVM_CALPHA`、`GPUFVM_SMOOTH`（曲率平滑，默认关）、`GPUFVM_USE_AGMG` + `GPUFVM_AGMG_*`、
  `GPUFVM_SYNC=1|2`（逐 kernel 同步定位）、`GPUFVM_NOCLAMP`（看原始 α 越界）、`GPUFVM_SGS_SWEEPS`、`GPUFVM_MAXDT`（覆盖 maxDeltaT）、`GPUFVM_TRANSPOSE=1`（开显式 div(μ∇Uᵀ) 项，默认关——from-0 稳定、快 5×）、`GPUFVM_DEBUG_UMAX=<thr>`（打印 spike 单元）、`GPUFVM_AIRCLIP=<umax>`（α<0.01 空气格速度钳制）、`GPUFVM_AIRVISC=<nu>`（人工空气黏度，试验显示太黏不可用）。
* 典型：`GPUFVM_NCORR=4 GPUFVM_PTOL=3e-4 build\gpufvm.exe run --case ... --time 142.03 --steps 30`
  （8028 体 p2mid 热启动 ~0.38 s/步）。

## 2. 读取的算例格式（OpenFOAM-12 incompressibleVoF 风格）

`constant/polyMesh`（ASCII points/faces/owner/neighbour/boundary）、`constant/phaseProperties`（phases/sigma）、
`physicalProperties.<phase>`（`viscosityModel constant|muPhiGammaVoF|muPhiGammaVoFDST|muPhiGammaVoFDSTrb` + Coeffs：
nuC/phiMax/q/phi0/nuL/tau0/kHB/nHB/nuMax/srMin/jumpSwitch/jumpTrigger/sigmaC/jumpRatio/gammaOffRatio/tauLambda/relaxFactor/
rbCoeff/srRB/lamA/lamM/lambdaTransport，theta）、`constant/g`、`momentumTransport`（laminar）、`system/controlDict`
（deltaT/adjustTimeStep/maxCo/maxAlphaCo/maxDeltaT）、`system/fvSolution`（PIMPLE + alphaControls）。
字段：`0/U`（fixedValue/noSlip/zeroGradient/slip/rotatingWallVelocity(origin/axis/omega table, 0/U 无计数、写盘 U 有计数)）、
`0/p_rgh`（fixedValue/zeroGradient/fixedFluxPressure/empty）、`0/alpha.<phase1>`（fixedValue/zeroGradient/contactAngle theta/empty）、
可选 `lambdaDST`。

## 3. 物理件（规格 A 表）

1. **VOF α**：显式 FCT（上风低阶 + **vanLeer TVD 高阶**，Zalesak 限幅）+ 可选 interfaceCompression（cAlpha，**默认 0**；开压缩会让空气侧在 ~5 s 失稳），子循环 nAlphaSubCycles×nAlphaCorr；
   α∈[0,1] 实测（clamp 仅兜浮点尾）。体积漂移：关 1 两案 ±1e-6~6e-4 %/s；p2mid warm 4e-5 %/s。
2. **本构 μ(φ,γ̇)**：`k_props` 逐单元 Quemada fConc × (νL + τ0/γ̇ + kHB γ̇^{n−1}) × fDST(λ, α)，ν 帽 nuMax=0.03（=38 Pa·s @ρ=1268），
   α 线性混合两相；σ=ρ ν_base γ̇ 应力门（σc），帽缘逐点：`nu_clipped_frac`、`sigma_min/median/max`。
3. **DST λ**：`lambdaTransport on` → `∂λ/∂t+∇·(φλ) = rbCoeff(1−λ)e^{−γ̇/srRB} − lamA γ̇^lamM λ`（一阶迎风+源，α>0.9 生效）；
   默认 `off` 时为 OF 阈值滞回 ODE（relax=min(relaxFactor,dt/τλ) + 重建项），与 `muPhiGammaVoFDSTrb.C` 逐行一致。
4. **壁面**：静态接触角（interface nHatf 壁修正，Gate1b θ=60°）；糊-壁黏附诊断 `wall_stuck_frac`（τw=μw|ΔUt|/d < τy）。
5. **重力 + 自适应 dt**：p_rgh 形式（gh_f snGrad ρ + CSF σK snGrad α），dt=min(maxCo/Co, maxAlphaCo/alphaCo)×dt 上限 1.1×，maxDeltaT；
6. **几何**：2D（empty patch）与 3D 方块（`cases/gate1_poiseuille3d`）。

## 4. 离散 / 线性解

- 动量：隐式 upwind + 显式 linearUpwind 修正；隐式 laplacian(μ,U)（显式 div(μ(∇U)ᵀ) 转置项默认关，`GPUFVM_TRANSPOSE=1` 可开）；Euler ddt；PIMPLE 读 `momentumPredictor`（p2mid 是 no）。
- 压力：p_rgh Poisson（rAUf=interp(V/diag)），正交矩阵 + 显式非正交（K·gradP）进 RHS；非正交轮 `nNonOrth`；pin 用 OF `setReference`（diag 翻倍）。
- PISO：每轮重算 HbyA（用当前 U）+ ddtCorr（OF Euler `fvcDdtPhiCorr`）；nCorrector 实测 **4** 才稳（2 会脉冲）。
- 线性解（全部单块/单 kernel 内循环，避免 per-dot host 同步）：
  - 压力：对称对角缩放 + **多色（2 色）对称 Gauss-Seidel 预条件 PCG**（1024 线程），relTol=1e-5 默认；
  - 动量：**多色 SGS 预条件 BiCGStab**（5 迭代/分量）；
  - 备选：fvmcfd AGMG（大反差矩阵单精度不收敛，已弃用为默认）。
- 壁面力/力矩监视：每步对 wall patch 积分（压力 (p_rgh+ρ gh)Sf + 粘性 −μ(∇U·Sf)·Sf，OF forces 约定）→ JSON `forces`。
- 诊断 JSON：时间列 [t, dt, alpha_min/max, alpha_vol, drift_%/s, Co, alphaCo, Umax, div_phi_max, mass, ms]；summary：
  drift/Co/clamp/λ/nu_clipped/sigma/wall_stuck；末场字段；forces。

## 5. 验证结果（详见 CONTINUE.md 各轮记录）

| 项 | 结果 | 判据 |
|---|---|---|
| 关 1a 2D 牛顿 Poiseuille | **0.343%** L2（umax 1.25e-3 精确） | ≤2% PASS |
| 关 1b 帽式液柱 Young–Laplace | **0.78%**（29.767 vs 30 Pa；cAlpha=0 + vanLeer，尖锐曲率默认） | ≤5% PASS |
| A6 3D 方块 Poiseuille（z 对称 slip） | **1.369%** L2 + 无横流 + z 均匀 | ≤2% PASS |
| 关 3 三件套（`tools/gate3_check.py`） | α 界、αV 漂移、质量、连续性全 PASS（关 1 两案 & p2mid warm） | ≤0.1%/s |
| 锚案度量 `tools/anchor_metrics.py` | 对 OF p2mid forces 复现 dip_ratio **1.14106**（锚 1.14138） | 口径校准 ✓ |
| p2mid 热启动（OF 142.03，nCorr=4, PTOL=3e-4） | 稳定：Umax 0.163（=OF 0.1634）→ 0.13；dt→1e-3、Co→0.399（=OF 0.3987）；α 漂移 −4e-5 %/s | — |
| p2mid 0.47 s 窗（142.03→142.5） | shell Mz 符号对（负，均值 −6.4e-5）vs OF −1.37e-4（0.47 s 涨 30×）；走势/量级差 ~2× | 未达锚 |

## 6. 未闭合（诚实清单）

- **关 2 三锚**（p2mid 双稳刀口 0.3%/回线 0.85、τλ=2.5s dip_ratio 1.1414±0.01、60% 预膜膜账）**未复现**。
  原因：整段 243 s 锚窗在 0.38 s/步下需 ~25 h；且初始条件包（spec D）未到；force 口径与 OF 仍差分项（dev2 的 2/3 tr、
  壁面 gradU 边界、动量细节）；nCorr=2 的 PISO 收敛差距未定位（当前靠 nCorr=4）。
- 糊-壁黏附为「no-slip + 屈服」内置机制 + 诊断；没有独立黏附应力模型（按锚案入口需求待定）。
- 接触角只进曲率壁修正（α 壁面值零梯度）；OF contactAngle α 壁面梯度未实现。
- 鲁棒性：p2mid 局部 div φ 在 1e-11 m³ 薄层格大（358 1/s），需再看。

## 7. 目录

```
src/gpufvm_main.cpp  src/vof_solver.cpp  src/vof_kernels.hip
include/gpufvm/vof.hpp  include/gpufvm/run.hpp
scripts/build.ps1
tools/make_gate1_cases.py  make_3d_duct.py  compare_gate1.py  gate3_check.py  anchor_metrics.py
cases/gate1_poiseuille  gate1_capillary  gate1_capillary_fast  gate1_poiseuille3d  poiseuille_dst ...
runs/*.json
PLAN.md  CONTINUE.md (逐轮交接)  README.md (本文)
```
