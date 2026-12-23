# gpufvm 算法文档（整机资格前置 · 按案主「把完整算法写了再说」）

版本：2026-12-22 01:00（与 03:25 成人礼并行的文档件）。
代码：`src/vof_solver.cpp`（装配/时间推进）、`src/vof_kernels.hip`（HIP 核）、`include/gpufvm/vof.hpp`。
硬件：单精度 HIP（gfx1200 / Radeon RX 9060 XT），网格/几何/LDU 复用 `fvmcfd`。

---

## 1. 控制方程组（单流体两相 VOF，p_rgh 形式）

不可压混合体（interFoam 同族）：

  ∇·U = 0
  ∂(ρU)/∂t + ∇·(ρ U⊗U) − ∇·(μ ∇U) − ∇μ·∇Uᵀ = −∇p_rgh − (g·h)∇ρ + σ K ∇α
  ∂α/∂t + ∇·(φ α) = 0                      （+ 可选界面压缩项，默认关，见 §2）
  ρ = α ρ₁ + (1−α) ρ₂ ,   μ = α μ₁ + (1−α) μ₂   （μ 由 §3 的流变模型在每格逐点给出）

- `p_rgh = p − ρ g·h` 为约化压力；浮力项 `−(g·h)∇ρ` 在面心上用 `ghf·snGrad(ρ)`（带非正交修正）。
- 表面张力 `σ K ∇α` 为 CSF 形式；`K = −∇·n̂`，`n̂ = ∇α/(|∇α|+δN)`。
- 相容性（动量/α 时间一致）由 `φ` 的增量修正：每步 `φ = φHbyA − rAUf·snGrad(p)`，`rAUf = interp(V/diag(A))`。
- 壁面用固定壁速（no-slip / rotatingWallVelocity 表）。

## 2. 界面追踪（VOF）

**方法**：代数 VOF + 显式通量校正输运（FCT / Zalesak），即 MULES 的显式路线，非几何重构（不是 ISOAdvector/PLIC）。

**通量**（每个子步 `dtSub`）：
- 低阶：一阶上风 `φ_low = φ dtSub · α_upwind`（单调）。
- 高阶：`φ_high = φ dtSub · α̂`，`α̂ = clamp₁[α_v]`，`α_v = α_up + ψ(r)(α_D − α_up)/2` 为 **vanLeer TVD** 面值，
  `r` 乃上风-上上风梯度比（`k_alpha_flux_prep`）。
- 校正：`A = φ_high − φ_low`（反扩散通量）；Zalesak 限幅器按格计算 `R_gain=(α_max−α_low)V`、`R_loss=(α_low−α_min)V`
  （`α_max/min` 取旧 α 的闭邻域极值），得 `c⁺, c⁻`；面通量 `F = φ_low + cf A`，`cf = min(对面两格的 c)`。
- `α_new = α_old − ∇·F/V`，随后 `clamp` 到 [0,1]（`clamped_count` 只记浮点端点残差）。
- 子循环：`nAlphaCorr × nAlphaSubCycles` 个 `dt/nSub` 子步（p2mid：2×2=4 个 dt/4 步，`cAlpha=0`）。

**界面压缩**（可选项，**默认 `cAlpha=0` 关**）：与 OF-12 `interfaceCompressionNew` 逐式对齐
（`src/twoPhaseModels/interfaceCompression`）：
`α_face = vanLeer(α) + cAlpha·sgn(φ)·α_lin(1−α_lin)·n̂·Sf/|Sf|`，clamp [0,1]；非耦合边界压缩=0。
默认关的原因：`cAlpha>0` 在 p2mid 上 5.2–5.7 s 爆炸（见 §7 稳定性），故以关为准；试验用的两个缓冲：
`GPUFVM_COMPMASK=1`（只对 `0.05<α_face<0.95` 的面加压缩）稳到 20.3 s；`cAlpha=0` 全场无压缩稳到 243 s。

**壁面接触角（静态）**：`k_nhatf` 在壁面处把 `n̂` 按 Young 关系旋转：
`n̂_w = a n_f + b n̂`，其中 `a=(cosθ − (n̂·n_f)·cos(ang))/det`、`b=(cos(ang) − (n̂·n_f)·cosθ)/det`，
`det = 1−(n̂·n_f)²`（θ 读取自 `PG` 场/`contactAngle` 边界）；只进曲率/法向（不改 α 边界值）。

## 3. 本构接入（糊料流变）

每格逐点计算（`k_props`）：
1. `γ̇`：由速度梯度 `∇U` 的双点积。
2. 浓度因子（Quemada）：`f_c(φ) = (1−φ/φ_max)^(−2)`（`φ` 来自初始/恒定相分数；`phiMax, q` 读自 `physicalProperties.water`）。
3. 基体黏度：`ν_b = ν_L + τ₀/γ̇ + k_HB·γ̇^{n−1}`（Herschel–Bulkley），再乘 `f_c`，
   再乘 DST 因子 `f_DST(λ, α)`；**上帽  ν_max = 0.03 m²/s（≈38 Pa·s @ρ=1268）**。
4. 屈服门：`σ = ρ ν_b γ̇`；对照 `σ_c`（读自字典，本案 21.5 Pa）：`σ<σ_c` 视为屈服门内（结构完整），
   给 `σ_min/median/max`、`nu_clipped_frac`、`wall_stuck_frac` 诊断。屈服门通过 `f_DST`/`jump*` 系数进 ν。
5. DST 结构参数 λ 的输运（`lambdaTransport on`）：
   `∂λ/∂t + ∇·(φ λ) = rbCoeff·(1−λ)·e^{−λ·srRB} − lamA·γ̇^{lamM}·λ`（迎风一阶，只在 α>0.9 的糊区生效）；
   `rb` 重建用 `rbCoeff, srRB`；`lambdaTransport off` 时退回阈值 ODE + 松弛 `min(relaxFactor, dt/τλ)`（`λ_max, λ_mean` 入 summary）。
6. 数值：`σ_c` 门比较用的是逐格 `σ`，**不是**把 σ 当应力张量求解（无独立黏附应力模型，见 §6）。

## 4. 离散格式

- 时间：Euler（一阶，`ddt`）。
- 动量：**隐式上风**对流 + **显式 linearUpwind** 修正（面值 = upwind + 上风格梯度·面心偏移，限幅），
  隐式 `laplacian(μ,U)`（面插值 `interpolate(μ)` + 非正交修正 `K·gradU`）；`∇μ·∇Uᵀ` 转置项默认关（`GPUFVM_TRANSPOSE=1` 可开）。
- 压力：`∇·(rAUf ∇p) = ∇·φ*` 型 Poisson；正交隐式 + 非正交显式（nNonOrth 迭代，读自 fvSolution）；
  `pRefCell/pRefValue` 用 OF `setReference` 口径（对角加倍）；`momentumPredictor` 按 fvSolution（p2mid: no）。
- 线性解：压力 **SGS 预条件 PCG**（多块对称 Gauss-Seidel，nC≥2000 用 16×256 块，relTol=1e-2 热启动 / 3e-4 冷启动）；
  动量 BiCGStab + 多块 SGS；全部单 kernel 循环内做多色/多扫，避免 host 同步。
- 通量：`φ = φHbyA − rAUf snGrad(p)`；PISO 每外轮重算 `HbyA`、`ddtCorr`（Euler `fvcDdtPhiCorr` 同口径）；nCorr=2（p2mid，nOuter=1）。
- 边界：`fixedValue / noSlip / zeroGradient / slip / rotatingWallVelocity(表) / empty / fixedFluxPressure / contactAngle`。
- 诊断输出（每批）：JSON `data`（t,dt,α_min/max,α_vol,drift%_s,Co,αCo,Umax,divφ_max,mass,ms）、`summary`（drift/Co/clamp/λ/nu_clipped/σ/wall_stuck）、
  `forces.<patch> (Fx..Mz)`；`--write-fields` 写 OpenFOAM ASCII `alpha.water/U/p_rgh/nu/rho`（+ 快照 `phi_faces.txt/rauf_faces.txt`）。

## 5. 时间推进与自适应步长

`dt = min(maxCo·V/(Σ|φ|), maxAlphaCo·…, maxDeltaT)`（adjTimeStep）：需要时按 `Co`/`alphaCo` 缩 dt，
上限 `maxDeltaT`（p2mid = 0.01 s）；每步最多放大 1.1×；残差非有限即停（`non-finite state` 行）。
p2mid 全段实测：dt 从 5e-4 爬到 1e-2（mean 5.34e-3）；但这与 Umax 从 0.95 衰到 0.006 同步——**是流死的症状**（见 §8）。

## 6. 边界与糊-壁黏附（现状与差距）

- 壁面：no-slip（固定壁/旋转壁）；α 壁面用 zeroGradient（除 contactAngle 法向修正）。
- 糊-壁黏附：当前**无独立的黏附/滑移本构**，用「no-slip + 屈服门 + `wall_stuck_frac` 诊断（τ_w = μ_w|ΔU_t|/d < τ_y 判黏住）」表达；
  这是 A 表的降级实现（诚实标注）。
- 接触角：静态角只进界面法向/曲率（Gate1b θ=60° 验证）；OF 的 `contactAngle α` 壁面梯度（α 边界改值）未做。
- 空心玻璃珠/铁球几何：由 `polyMesh` 直接读；case 的 patch 类型进 `boundaryField`。

## 7. 离散与稳定性论证

**α（标量保界）**：显式 upwind 低阶单调（Co≤1）；vanLeer 高阶 + Zalesak 限幅保证 `α∈[0,1]`。
独立证人（DG 谱席）证实：标量 FCT 保界阈 Co=1、cAlpha 不改阈；炸前 α 从未出界（aCo≈0.002）、aCo 不是触发。

**动量/压力**：对流/扩散/时间项均隐式（无条件稳定）；Co≤0.4 由自适应 dt 保证；压力 PCG 收敛由 relTol 控。
**已知的不稳定（诚实记录）**：`cAlpha>0`（压缩开）在 p2mid 上 5.2–5.7 s 爆（Umax 从 0.05→0.30→1e8+，α全界内、aCo小、dt/Co 失稳在气侧动量/压力侧），
独立取证方向：**压力-速度耦合 / 气侧薄层**（首次接触事件前后），非界面平流；界面带掩膜压缩可稳到 20.3 s 但界面不更锐。
这与 `cAlpha=0` 的 243 s 稳并存：**压缩项未调通是当前唯一卡口**。

## 8. 验收靶自评（实测，含前科）

| 靶 | 实测 | 判据 | 状态 |
|---|---|---|---|
| 关1a 牛顿 Poiseuille（2D） | **0.343%** L2 | ≤2% | **PASS** |
| 关1b 帽式液柱 Young–Laplace | **0.78%**（29.767 vs 30 Pa） | ≤5% | **PASS** |
| A6 3D 方块 Poiseuille | **1.369%** | ≤2% | **PASS** |
| 关3（α 界 / C7 漂移 / 质量） | α∈[0,1]；C7 −4.07e-5~6e-4 %/s；mass −0.0099% | ≤0.1 %/s；≤1% | **PASS** |
| 锚② τλ=2.5s dip_ratio | **1.0413**（锚 1.1414±0.01） | ±0.01 | **未过**（界面弥散→力矩 0.24×OF、无 dip） |
| p2mid 全段 243.47 s | 45617 步有界、但 Umax 0.95→0.0074、矩 0.24×、无 dip | 存活三查 | **死场（前科）** |
| 锚① 双稳刀口 σ 扫描 / 锚③ 60% 预膜 | 未跑 | — | 未做 |

**已定位长时失利的根因**：`cAlpha=0` 时 α 被逐步抹平 → 243 s 末场 8017/8028 格在 (0,1) 内（OF 6018、纯气 2005 格）；
ν 场对得上（mean 0.0052 vs OF 0.0051）。→ 界面保持（压缩/几何 VOF/加密）是唯一关键。
**接下来**：① 5.2 s 压力/速度快照诊断（已备 `GPUFVM_SNAP_TIMES` + `phi/rauf` dump + `diag_snapshot.py`）；
② ISOAdvector/PLIC 或加密网格备选；③ 03:25 243 s 锚窗按三关判据表（`[triplecheck]` log + final 自判）出数。

## 9. 与素材/几何口径的对应

- 验证靶（关1）与 p2mid 的几何/物性来自本工程 cases 与 vofs2 存档（旧几何时代产物，Ø60 勘误前）；
  案主 12-20 勘误（内球 Ø40 mm 铁球 265.8 g）后，旧 60 mm 口径作废；六案存档的 dip 时窗（≈124 s）/扭矩参照只作**报告级**。
- 未来 c2q 60 s 整腿输入包（Ø40 接触态几何）直接按 `INPUT_PACKAGE_INTERFACE.md` 读 `polyMesh` 与场，无需改代码。
- 原始视频/实验数据（四段 30fps 视频 + `实验数据.md`，含 125.5 s 剪辑接缝、GOP 伪影前检）为物理素材权威源，本引擎不产实验节拍，只做数值对照。


---

## 10. 审校勘误（M2 checker-algdoc 判词，01:40 收到；逐条修订，诚实入卷）

1. **§6 糊-壁黏附判据量纲**（判词头条）：原代码 `vof_solver.cpp` 墙剪切诊断链 `d = 1/max(mg_.delta[f],1e-30)` 再 `tauW = muB*|ΔU|/d`。
   审校指 d 与实际距离口径可能反了（若把 mg_.delta 当距离，则实际算成 μ|ΔU|·|d|，与注释正式式 μ|ΔU|/|d| 相反，量级差 6–7 个，判向反）。
   本机 `mesh_geom.cpp` 的定义是 `geom.delta[f] = 1/max(n̂·d, 0.05|d|)`（**1/距离**），故旧式应等价于 μ|ΔU|/|d|；
   但为消除歧义，**已改写为显式 `tauW = muB*|ΔU|*mg_.deltaCoeffs[f]`（deltaCoeffs=1/|d|）**，并加 `GPUFVM_DEBUG_TAUW=1` 打印 mean/max/tauY/stuck。
   **在实测 [tauw] 出数之前，所有 wall_stuck 读数不进任何判决**（照判词）。
   → 同时承认：A4「糊料冻住」的唯一证据是这条诊断，现作废待验；力矩 4× 差的下一步刀口是**动量/壁面路径（τ_w）**，不是界面保持（OF 锚案末场同样全弥散、ν 双侧同值）。
2. **锚案惰性事实**：p2mid 锚案 `sigma=0`（CSF 恒零）、`phi0=0` ⇒ Quemada f_c≡1（φ 依赖空转）、
   σ_c=21.5 屈服门 243 s 全程未开（σ_max 8.93<21.5、λ_mean 0.012）⇒ DST/两态在锚案是惰性叙事；糊度全来自撞 ν_max 帽。
   文档 §3/§8 未点明这些 → 已承认。
3. **§7 稳定性论证的两个过度声明**：
   - 「Co≤0.4」不成立：p2mid 243 s 实测 **Co_max=1.35**（自适应 dt 只看当步估算，失稳尾部放行）；α 保界实际靠末步 clamp（clamped_count 27.9 万）。
   - 「linearUpwind 限幅」不成立：`vof_kernels.hip` 的 linearUpwind 面值**无 limiter/TVD**（无 r 比限制）；这正是 5.2 s 爆炸候选机制之一，之前被「限幅」两字盖过。
4. **归因过度**：「OF 6018 / 纯气 2005」为 233.335 末场直接计数（`compare_fields.py` 口径），但把它当「界面保持解释一切」的论据不成立（见 1）。
5. **口径锁**：03:25 正式交卷走 **cAlpha=0 全长 243 s**；`gate3_check` 的 survival FAIL（Umax 比 0.0078）照登 = 诚实成绩；
   cAlpha=0.7+COMPMASK 稳到 20.3 s 的 p2mid 只作敏感性带附卷（σ 越门、nu_clipped 0.981→0.346 = 换物理），不当判决；矩阵继续射。
6. **程序**：`meta.switches` 已加（cAlpha/compMask/airClip/airVisc/smooth/transpose/sigCut/gasFreeze/noLimit/implicitAlpha/nAlpha*/nCorr/pRelTol/sgsSweeps/maxCo/maxAlphaCo/maxDeltaT/sharpen*）；
   03:25 起跑前锁 code+exe 哈希（写 `runs/CODE_HASH_<stamp>.txt`），**跑中不改码**。


---

## 11. 成人礼后更新（02:16 起跑正考 + 复考；M2 判词入卷）

- 正考（cA=0，hash v021131，45797 步，316 s）：α∈[0,1]、mass 0.0103%、drift −4.23e-5 %/s；**GATE1_FATAL=FAIL**（Umax 0.9483→0.01998，死场判据触发）；dip（旧窗 [122.983,142.933]）dip_t 142.93 / dip_ratio 1.0614（gate 容差 1.1414±0.01 未过，REPORT 级）；torque_ratio_pre 0.248；Co_max 0.713。
- 复考（cA=0.1×μg20，28805 步，990 s）：GATE1_FATAL=FAIL（0.01381）；dip 旧窗 131.36 / 1.1013；80–100 s 后力矩比同样落到 ~0.25 平台 → 45 s 的「活格候审」不延续到 243 s。
- 判词：21× 提速 = 旧跑 GPU 争用（非代码）；dip 终裁窗 = 旧窗（新窗数字不进闸，只报 stall 时刻）；「欠解致阻尼死」不立（nCorr6×PTOL 两腿 16–20 s 齐炸）→ 立案 **GPU-D1（nCorr6 不稳）**；死场谜团移交物理设定侧（本构/边界 vs 高黏真衰减）；冠军判定书 GPU 栏「待裁」。
- 壁面糊对比（10.145 s）：shell mean α OF 0.513 vs GPU 0.448、纯糊面 247 vs 89；throatSeal 0.991 vs 0.672；innerBall 几乎一致 → 壁面剪切/力矩路径差异有据（与界面弥散同源）。
- 工具更新：`[triplecheck-final]` dip 用旧窗、stall 只报时刻；meta.switches；哈希锁 v024208；`tools/final_report.py` / `cleg_compare.py` / `diag_snapshot.py` / `run_final_two.ps1` / `run_cleg.ps1`。
