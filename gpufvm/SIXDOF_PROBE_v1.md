# SIXDOF_PROBE_v1 — GPU 糊球算例 6DOF 自由球可行性评估卷

席: sixdof-probe · 日期: 2026-12-22 · 纪律: 只读 runs\ / 未跑正式算例 / 未改 GPU 案源；玩具级验证留 `probe\fo6dof\`（blueCFD floatingObject 2 步实跑）+ `probe\*.py|sh`。

结论一页纸：**6DOF 支持在本机两相栈里现成（blueCFD Foundation-12 `incompressibleVoF` + `rigidBodyMotion`，本机 2 步实跑通过）**；低 Re 大阻尼让显式积分的 dt 反而宽裕（τ 时标比 dt 大 20–4 个量级），真正的钉子是**喉部附加质量**和 **gpufvm 无动网格**；网格现成够用（间隙 5 层）；推荐 **Tier 0 冻结扫掠准静态主线（零 GPU 代码，GPU ~3 h）** + **Tier 1 blueCFD 真 6DOF 瞬态做金标准验证（CPU ~15 h/壳周期）**；Tier 2 GPU 原生 6DOF 暂缓（3–7 天开发 + 守恒面重验）。

---

## ① 两相 VOF 栈的 6DOF 刚体支持 —— 在，且本机实跑通过

**blueCFD-Core 2024 = OpenFOAM Foundation-12（不是 ESI，版权头 openfoam.org 2023-2024；cfd-toolkit 手册 "(ESI)" 需订正）。** 求解器栈 = `foamRun.exe` + 可组合 solver 模块（`applications/solvers/foamRun/foamRun.C:104` `solver::load(solverName)`，controlDict 写 `application foamRun; solver incompressibleVoF;`）。两相 VOF+动网格模块 doc 原文：**"with optional mesh motion and mesh topology changes including adaptive re-meshing"**（`applications/modules/incompressibleVoF/incompressibleVoF.H`）——即 interDyMFoam 的 Foundation-12 原生替身；bin 里没有 interFoam.exe 属正常（147 个 DLL 模块，求解器按名加载，别据此误判"缺求解器"）。

证据行（库文件逐条）：
- `E:\blueCFD-Core\2024\OpenFOAM-12\platforms\mingw_w64Gcc122DPInt32Opt\lib\libsixDoFRigidBodyMotion.dll`（461,964 B，2024-08-14）+ `libsixDoFRigidBodyState.dll`
- 同目录 `librigidBodyDynamics.dll`（新式多体动力学：bodies/sphere、joints/Py,Ry,floating、restraints、solvers/Newmark|CrankNicolson|symplectic）、`librigidBodyMeshMotion.dll`（mesh mover）、`librigidBodyForces.dll`、`libmovingMesh.dll`、`libmotionSolvers.dll`（含 sixDoFMotion solidBodyMotionFunction）、`libfvMotionSolvers.dll`、`libfvMeshTopoChangers.dll`
- 源树：`src/rigidBodyMotion/{sixDoFRigidBodyMotion(+Solver,+constraints,+restraints),sixDoFRigidBodyState}`、`src/rigidBodyDynamics/`、`src/rigidBodyForces/`、`src/motionSolvers/.../sixDoFMotion`
- 官方教程即配方书：`tutorials/incompressibleVoF/` 下 **floatingObject（6DOF 浮体 VOF）**、sloshingTank3D6DoF/3D3DoF/2D3DoF、DTCHullMoving、rotatingCube 等 8 例
- **本机实跑**（`probe\fo6dof\`，endTime=0.02 即 2 步）：blockMesh→topoSet→subsetMesh→setFields→foamRun `exit=0`，逐步打印刚体 `Linear/Angular velocity/acceleration`（Newmark 在积），~0.48 s/步 @12k 单元 CPU。两坑：dynamicMeshDict 的 `#calc "$rho*cmptProduct($<vector>L)"` codeStream 现场 wmake 在 cmd 下静默失败→改字面量；`0/alpha.water.orig` 需手工拷成 `alpha.water`。均与 6DOF 无关。
- 糊律不在话下：自定义流变 **`libmuPhiGammaVoFDST.dll`（+DSTrb/_v16）已为本 blueCFD 编好在 `E:\blueCFD-Core\2024\ofuser-of12\platforms\...\lib\`**——糊球算例本就是 Foundation-12 案（`application foamRun; solver incompressibleVoF; libs("libmuPhiGammaVoFDST.dll")`），GPU 案是它的加速克隆。

**WSL foam2412（ESI v2412 conda）**：`/root/mb/foam2412/lib/libsixDoFRigidBodyMotion.so`（`nm -D` 见 `sixDoFRigidBodyDisplacement`、`sixDoFRigidBodyMotionSolver`、constraints/restraints 全列）+ `libdynamicFvMesh.so` + `liboverset.so` + `librigidBodyDynamics.so`；`bin/` 有 `overInterDyMFoam`、`overPimpleDyMFoam`、`compressibleInterDyMFoam`、`interPhaseChangeDyMFoam`，**但 `interDyMFoam`/`pimpleDyMFoam` 二进制被 conda-forge 裁掉**（FOAM_SOLVERS 源码目录同缺）→ 要用 classic 位移式 6DOF 需自带 ~20 行 main 自编译（~10 min）或走 over* 系。附： tutorials 里 `interFoam/RAS/floatingObject`、`DTCHullMoving` 带 `dynamicMeshDict.sixDoF` 全套参考配置。

## ② 显式刚体积分 dt 稳定性量级 —— 阻尼时标比 dt 大 20–4 个量级，显式粘滞侧可行；钉子是喉部附加质量

2D 切片 = 单位深度圆盘（算例 front/back=empty，8028 单元平面网）：m′=ρ_Fe·πR²=9.89 kg/m（实心盘口径；按真实 265.8 g/0.04 m 折算 6.65 kg/m），I′=½m′R²=1.98e−3 kg·m²/m，R=0.02 m，R_in=0.0488 m。
间隙几何 h(θ)=h₀+e(1−cosΔθ)，h₀=0.7729 mm，e=28.027 mm → ⟨1/h⟩=1/√(h₀(h₀+2e))=151.2 m⁻¹（h_eff=6.61 mm）。糊等效 μ=8–10 Pa·s（W 案实现为 HB τ_y=8.6 Pa+μ₀=1.3 Pa·s+DST jump σC=21.5，见 `constant/physicalProperties.water`）。

- **转动（Newtonian 膜剪切）**：c′_θ=2πμR⁴⟨1/h⟩=1.37e−3 N·m·s/m → **τ_θ=I′/c′≈1.45 s**（μ=9；μ∈[8,10]→1.30–1.63 s）；按液池润湿弧占比 f_w≈0.25–0.4（FS_y=−45.39 mm，球浸没仅 ~1.6 mm 高）除以 f_w → **τ_θ≈4–6 s**。
- **塑性锁死上限**：间隙带屈服即固相，库仑阻尼 T′_pl=τ_y·R²·Δφ≈5.2e−3 N·m/m → 停转时标 ω·I′/T′≈**0.04–0.15 s**。
- **平移（法向挤压润滑，2D 窄缝 F′=16μUR²/h²）**：c′_n≈1.3e3 kg/(m·s)（h_eff）→ **τ_n≈7.5e-3 s**；喉部局部 h=0.773 mm：τ_n≈1.7e−3 s；润湿弧修正后 **~5e-3–4e-2 s**。
- 现行 dt（W3 实测 39577 步/20 s：dt med 3.47e−4，min 5.46e−5，max 3.53e−3）：**dt/τ_n(min)≈0.02–0.07，dt/τ_θ≈2e−4** → 显式松耦合粘滞侧天然可行（W3 本身 maxCo 曾冲到 3.66 提示动网格后 CFL 预算要再收）。
- **真风险=附加质量**：喉部间隙液等效附加质量 ρ_f·R⁴/h₀²≈340 kg/m ≫ m′=9.9（弧均后 ρR⁴/h_eff²≈4.6≈0.47 m′）→ 经典显式 FSI 失稳域。**对策现成**：floatingObject 配方原生 Newmark（隐式）+ `accelerationRelaxation 0.7`（本机实跑用的就是它）；瞬态头几秒给 maxDeltaT≈2e-4。

## ③ 0.773 mm 间隙的网格 —— 现网已 4–5 层贯穿间隙，够用；σ=0 现状让毛细/接触线不构成约束，但弯月力与合力同量级要标案

`probe\gap_mesh_stats.py` 对 `cases/p2mid_r20/constant/polyMesh` 实测（8028 单元，边界拟合结构网，j=0 贴球面）：
- 间隙喉部 ±25° 楔内间隙层单元 **806 个**，跨间隙按 0.2 mm 分箱 **≈5 层**；首层单元心离球壁 **15.1 µm**（首层高 ~30 µm）；d_wall<0.773 mm 单元 2602（32%）；远场内切半径中位 1.93 mm。
- 判据：Stokes 润滑压力场只需间隙 ≥3–4 层网格 → **5 层达标，无需重排网格**；6DOF 平移 mm 级（θ 平衡位置附近微漂 ≤0.2 mm）→ 最窄间隙仍 ≥0.57 mm ≥3 层，弹性层（innerDistance/outerDistance）保形无忧。
- **σ=0（W3 meta.sigma=0）现状**：CSF 毛细时标不存在；若复活 σ~0.05 N/m：Δt_σ=√(ρΔx³/πσ)≈8e−3 s ≫ dt ✓ 不卡步长。但注意：单位深度弯月线力 ~σ×1 m=0.05 N/m 对 W3 实测球面合力 |F′|≈7.4e−4 N/m（Mz′≈−1.17e−5）——**若糊真有 σ，弯月力比现有合力大 ~68×**，σ=0 是现案的实质简化，θ_mean 对照视频前须确认糊的表面张力档位（此结论与 6DOF 无关但被本探针顺带钉出）。接触线：gpufvm 侧接触角只进曲率壁修正、α 壁面零梯度（README §6），OF 侧 contactAngle 是静态松弛模型——30 µm 首层 + 屈服糊，接触线涂抹对力臂贡献估 <10% Mz，列观察项不列门槛。

## ④ 动网格选型 —— 拓扑不变 rigidBodyMeshMotion；overset 不需要

推荐 **Foundation-12 floatingObject 配方**：`mover{motionSolver rigidBodyMotion}`（librigidBodyMeshMotion）+ `bodies.sphere`（2D 单位深度换 m′/I′）+ `joint composite(Py,Ry)` 或 `floating` 全浮 + `Newmark + accelerationRelaxation 0.7` + 弹簧层 `innerDistance/outerDistance`，拓扑不变。理由：
1. 位移尺度 mm ≪ 域尺度、球永远不触壁（力平衡自限位），无拓扑事件 → overset 的孔洞切割/插值模板只会污染 5 层间隙的润滑解（模板跨插值在 h⁻³ 敏感区引入伪阻尼噪声）；
2. 8k 单元 2D 网弹簧平滑 CPU 零成本（实跑 0.48 s/步含刚体）；
3. 现有网格是围绕 CB 的结构化边界拟合网（`scripts/build_p2mid_r20.py`），rigid+弹簧层直接继承其间隙 5 层质量；overset 要重造整套背景网+框体。
gpufvm 侧同理想走"球刚体+拉普拉斯平滑"拓扑不变路线（⑤Tier2），overset 上 GPU 是另一个数量级的工程。

## ⑤ 最短验证路径与成本 —— Tier 0 冻结扫掠先行（零 GPU 代码），Tier 1 CPU 真 6DOF 做金标准

**Tier 0（推荐主线，最快见 θ_mean）：冻结-扫掠 + 慢时标 ODE（绝热近似）**
τ_θ≫dt_shell 演化（壳周期 46 s）→ 每个壳相位下球都瞬即视力平衡：
1. 网格生成器改 `CB` 重铺网（纯 Python 秒级，8028 单元）：θ∈13–19°、步长 0.5°（13 点，半径按当前 28.027 mm 或加 2 档）；
2. innerBall patch 从 noSlip 改 `rotatingWallVelocity`（gpufvm 已支持 origin/axis/omega 表）扫球自转 ω_b∈{−0.1,−0.05,0,+0.05}（4 档）→ 采 M_z(θ,ω_b)；
3. 每点 5 s 窗（τ_spin=R²/ν≈0.34 s，C7 规矩 t≥0.5–2 s 起步取窗尾）：5s/5.9 ms=8.5k 步 ≈ **50–60 s GPU/点**；52 点 ≈ **50 min**，牛顿迭代 3 轮 ≈ **2.5–3 h GPU**；
4. 离线拟合阻力矩 → 积 dω_b/dt=−(M−M_pl)/I′ + 平衡求根 → θ_mean 对 16°±1°。
改造点数：**GPU 代码 0**；每点 2 个字典（mesh + 0/U omega）+ 1 个扫掠/拟合脚本。糊律无需函数对象注入——gpufvm 内置 muPhiGammaVoFDST 本构（README §3.2-3）。

**Tier 1（金标准，CPU 真 6DOF 瞬态）：** blueCFD 直接吃同一算例目录（本就是 Foundation-12 案 + ofuser 已编糊律 DLL），加 3 个文件：`constant/dynamicMeshDict`（rigidBodyMotion+sphere+composite joint+Newmark+relax0.7）、`0/pointDisplacement`（uniform (0 0 0)）、0/U ball patch 换 `movingWallVelocity`；单位深度质量进 bodies 字典。实测 0.48 s/步 @12k（本 probe）→ 46 s 一壳周期 @dt 3.5e-4 ≈ 13 万步 ≈ **14–15 h CPU**（skill §4-7 纪律：np=1 串行，多初值 ×4–6 并发过夜）。W2/W3 10/20 s 窗已在，不需再缩尺。

**Tier 2（GPU 原生 6DOF，暂缓）：** gpufvm 加 5 个改造点：①mesh 运动 kernel（球刚体+拉普拉斯平滑，GPU）②相对通量 (U−U_mesh)·Sf 进 α-FCT/ghf/动量（现 φ 无网格运动项，`src` grep dynamicMesh/move=0 命中）③6DOF ODE(Newmark) 单线程步 ④forces 积分已有改喂入 ⑤dynamicMeshDict 解析。~300–600 行 + C7/α-drift 每步换网的全套重验（换网守恒面是新误差源）。3–7 天开发；回报：60 s 窗 GPU ~7–10 min vs CPU ~20 h——只在 θ_mean 需要 >100 s 均窗且要跑 >百次参数扫描时才立项。

**成本档总表**

| 路线 | 开发 | 机器时间 | 拿到 θ_mean(16°±1°)判定 |
|---|---|---|---|
| Tier 0 冻结扫掠 | 半天脚本 | **GPU ~3 h** | 首答 <1 天 |
| Tier 1 blueCFD 真 6DOF | 1 天移植（本机实跑已证明栈通） | CPU ~15 h/46 s 窗，×并发 | 过夜–两夜 |
| Tier 2 GPU 原生 6DOF | 3–7 天 + 重验 | GPU 秒步 | 立项后排 |

**推荐**：Tier 0 立即出数 → Tier 1 挑 2 个 θ 复核 Tier 0 的 M(θ,ω_b) 拟合（一窗对一窗）→ 一致则结案，不一致再议 Tier 2。

---
*探针席署名: sixdof-probe · 证据路径全部相对 `D:\_c_offload\default-workspace\fleet3\work\lagrangian\gpufvm\` 与 `E:\blueCFD-Core\2024\OpenFOAM-12\` 与 `/root/mb/foam2412/`。*
