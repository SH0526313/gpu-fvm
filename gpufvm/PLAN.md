# gpufvm — 糊球案 GPU-FVM 承制（GPUFVM_SPEC.md 验收单）

规格：`fleet3/work/lagrangian/GPUFVM_SPEC.md`（2026-12-20 M2）。本目录是新引擎 `gpufvm`
的承制工作区：设计、算例、验收脚本、结果。单相/URANS 的 fvmcfd 保持原样；gpufvm 是它
的 VOF 兄弟工程，复用 fvmcfd 的网格读取（`src/foam_io.cpp`，新增 `readVofCase`）、几何
`src/mesh_geom.cpp`、LDU/PCG `src/ldu.hip`（后续压力可换 AGMG），其余（VOF、本构、λ、
接触角、重力、变步长、诊断）是本目录新写。

## 0. 验收映射（spec A/B → 模块 → 关）

| spec | 内容 | 本引擎模块 | 关 |
|---|---|---|---|
| A1 | VOF 界面捕捉（α 输运 + 压缩项 MULES 级），α∈[0,1]，相体积漂移 <0.1%/物理秒 | `vof_kernels.hip`: 显式 FCT（上风低阶 + vanLeer/interfaceCompression 压缩高阶，Zalesak 限幅，子循环 ≤Co 0.4）+ 压缩通量 cAlpha·sign(φ)·α(1−α)·nHatf | 关1/2/3 |
| A2 | 屈服/表观黏度 μ(φ,γ̇) 余现场调用；38 Pa·s 帽；σ 模式 \|σ\|<σ_c 判屈服（σ_c≈2.4 kPa 预载档；p2mid 档 σ_c=21.5 Pa）；帽缘逐点应力 | `vof_rheology.hpp`（host/device 共用）：Quemada fConc·(νL + τ0/γ̇ + kHB·γ̇^(n−1))·fDST，ν 帽 0.03 m²/s（×1268=38 Pa·s），平滑 α 混合（两相权重，界面不埋阶跃）；λ 触发改为 σ=ρ ν_base γ̇ vs σ_c（ν_base=λ=0 支，无 λ 自反馈） | 关2 |
| A3 | DST 结构变量 λ：**输运方程**（平流+源）：λ_eq(γ̇)、破坏率 a·γ̇^m、重建项 rbCoeff(1−λ)exp(−\|γ̇\|/srRB) | 新写：`∂λ/∂t+∇·(φλ)= rbCoeff(1−λ)e^{−γ̇/srRB} − a γ̇^m λ`（一阶迎风+源项，α>0.5 才存活；λ∈[0,1]）；OF 旧阈值滞回（relax=min(relaxFactor,dt/τλ)、γ̇_on/γ̇_off、σ 门）作为可选分支保留以复现 rb 第 5 发 A/B（`rbCoeff=2.0, srRB=1.0`） | 关2 |
| A4 | 壁面润湿/接触角：静态角 + 糊-壁黏附 | α 壁 BC：`contactAngle`（静态 θ；OF 的 contactAngleFvPatch 法向修正：n̂_wall = a n_f + b n̂_f）进 nHatf/K 计算；糊-壁黏附作为壁面应力/屈服门的一项（粘附应力 τ_ad ≤ 屈服应力则壁不剪切） | 关1/2 |
| A5 | 重力 + 自适应时间步（adjustTimeStep/maxCo/maxAlphaCo 等价） | p_rgh 形式（ghf·snGrad(ρ)），每步 Co/alphaCo 回算 dt：dt≤min(maxCo/Co, maxAlphaCo/alphaCo, maxDeltaT)，增长限幅 1.2×；**没有定步长静默**：maxCo 缺省即报错 | 关1/2/3 |
| A6 | 轴对称或 3D 方块两种几何 | 2D（empty patch，单厚度）与 3D 方块均可读（同一 polyMesh 读取）；轴对称先做 2D 平面/单厚度（与本案 vofs2 网格同口径），若需真实轴对称另加 r 权重 | 关1/2 |

关 3（每批必带）：`summary` 输出 `α` 体加权守恒漂移/物理秒（target <0.1%/s）、α min/max、ΣαV 与总守恒账（液体体积、质量）、连续性 global/sum、每步 Co/alphaCo 与 dt。

## 1. 关键公式（口径 = OF-12 `incompressibleVoF` + `muPhiGammaVoFDSTrb`）

- α（相 1=糊/液）：∂α/∂t + ∇·(φ α) = 0，面通量：α_f = vanLeer(α)（或线性）+ cAlpha·sign(φ_f)·α_f(1−α_f)·nHatf/\|Sf\|（`interfaceCompression`，OF 同式，非耦合边界压零）；MULES 级 FCT 限幅保证 0≤α≤1（低阶上风解 + Zalesak 面系数 λ_f∈[0,1]）。
- 曲率：n̂_f = ∇α_f/(\|∇α_f\|+δ_N)，δ_N=1e-8/V̄^(1/3)；K = −∇·n̂_f·Sf（面矢量 nHatf = n̂_f·Sf）；壁面接触角修正 n̂（OF `correctContactAngle`）。
- 动量：∂(ρU)/∂t + ∇·(ρφ U) − ∇·(μ_eff(∇U+∇U^T)) = −∇p_rgh − gh ∇ρ + σ K ∇α，ρ = α ρ₁ + (1−α) ρ₂，μ_eff 用上面 μ(φ,γ̇) 现场值（α 权重混合液相/气相黏度）。
- 压力：HbyA = rAU·(UEqn.H)；φHbyA = interp(HbyA)·Sf + rAU_f[(fσ − gh_f snGrad(ρ))·Sf]；解 ∇·(rAU_f ∇p_rgh) = ∇·φHbyA；φ = φHbyA − rAU_f snGrad(p_rgh)\|Sf\|；U = HbyA + rAU·reconstruct((φ_force − φ_p)/rAU_f)（`fvc::reconstruct`：M⁻¹·Σ n̂_f φ_f，M=Σ n̂_f⊗Sf）；p_rgh 参考点/pRef。
- 变步长：adjustTimeStep yes；Co = 0.5 dt max_cell(Σ\|φ_f\|/V)；alphaCo = 0.5 dt max_cell(Σ\|φ_f\| α_f(1−α_f)/V)；maxCo/maxAlphaCo/maxDeltaT 全部生效。

## 2. 参数（p2mid 基线，来源 `vofs2/cases/vofs2_p2mid/constant/*`）

phase1（糊/水）：ρ=1268，νC(air)=1.5e-5，νL=1e-5，phiMax=0.64，q=2，tau0=6.782334e-3 m²/s²（τy=8.6 Pa），kHB=1.025237e-3（μ0=1.3 Pa·s），nHB=1，nuMax=0.03（=38.04 Pa·s 帽），srMin=0.05，jumpRatio=6.2，gammaOffRatio=0.85，tauLambda=2.5 s，relaxFactor=0.2，sigmaC=21.5 Pa（p2mid 档），trigger=stress；phase2（空气）：ρ=1，ν=1.5e-5；sigma=0（本案）；网格 8028 体（R49/ball R30，喉部 1mm 截断）；协议 ω(t) 表：0.5s→0.131668×120.2s→0.026×2.2333s→0.131668×60s→0.1664×60s，tEnd=243.473s；dt 5e-4，maxCo/maxAlphaCo=0.4，maxDeltaT=0.01。网格自建（`vofs2/build_vofs2.py` 的 8028 体网格）。

## 3. 关 1 两件（本轮先交）

- **牛顿 Poiseuille**（≤2%）：2D 通道（L×H，两侧 no-slip，两端定压 p 差 Δp，产物/剖面与解析 u(y)=G y(H−y)/(2μ)，G=Δp/L 比）。本构退化为牛顿：τ0=0，kHB=ν，nHB=1，jump=off，σ=0，ρ 常数（α=1 全域）。
- **帽式液柱静平衡 Young–Laplace**（≤5%）：2D 竖直槽（半宽 R，壁面静态接触角 θ），液柱 h₀ + 上方气相，σ>0、重力 g、ρ₁/ρ₂、ν₁/ν₂；平衡时弯月面（帽形）压差 Δp=σ cosθ/R（2D 槽）。判据：界面形态拟合曲率 K 与压力跳变 p_liq−p_gas 对比 σK（或界高 h=σ cosθ/(ρ g R) 对照，视装置定），误差 ≤5%；同时检查静置无虚假流动（max\|U\| 小）。
- 算例生成：`tools/make_gate1_cases.py`（OpenFOAM 目录格式：polyMesh + 0/{U,p_rgh,alpha.water} + constant/{phaseProperties,physicalProperties.water,physicalProperties.air,momentumTransport} + system/{controlDict,fvSolution,fvSchemes}）；对比脚本 `tools/compare_gate1.py`。

## 4. 目录

```
gpufvm/
  README.md / PLAN.md         本文件
  src/gpufvm_main.cpp         CLI: run --case <dir> [--steps/--end-time/--out/--verbose]
  src/vof_solver.cpp          时间环：属性 → α 输运 → 动量 → 压力校正 → 诊断/变步长/写盘
  src/vof_kernels.hip         HIP kernels（梯度、div、α FCT、动量、压力、校正、CSF、本构）
  include/gpufvm/vof.hpp      数据结构、本构 host/device 共用头
  scripts/build.ps1           hipcc，链接 fvmcfd 的 foam_io/mesh_geom/ldu
  tools/make_gate1_cases.py   关 1 两个算例生成
  tools/compare_gate1.py      关 1 对比（≤2% / ≤5%）
  cases/                      gate1 生成算例
  runs/                       结果 JSON/日志
```

## 5. 里程碑

1. M0（本轮）：本文件 + 关1 算例生成脚本 + `readVofCase`（fvmcfd `foam_io` 新增）
2. M1：核心求解器（几何→动量→压力→α FCT→变步长）+ 牛顿 Poiseuille 过关 (≤2%)
3. M2：表面张力 CSF + 接触角 → 帽式液柱 Young–Laplace 过关 (≤5%)；关3 三件套常开
4. M3：本构 μ(φ,γ̇)+帽+σ 门 + λ 输运/重建 + 糊-壁黏附（A2–A4）
5. M4：关 2 锚案（p2mid 双稳、τλ=2.5s dip_ratio 1.1414±0.01、60% 预膜膜账），需案主发初始条件包
