# cAlpha>0 崩溃排查笔记（静态准备稿，等 GPU 复位后按此执行探针）

状态：2026-12-21 23:46 起 GPU 的 HIP 态损坏（详见 CONTINUE.md R84），不能跑 GPU。以下是已确认事实、
已排除项、候选假设与待执行的探针。

## 1. 已确认的事实

| 配置（from-0, p2mid） | 结果 |
|---|---|
| cAlpha=0（默认），transpose off，vanLeer 高阶，Zalesak FCT | 稳到 243.47 s（45617 步），但 α 全区弥散（末场 8017/8028 在 (0,1) 内） |
| cAlpha>0 无掩膜（0.1 / 0.3 / 0.7，线性或 vanLeer 高阶、ON/OFF 限幅） | 5.2–5.7 s 或 0.47 s（不限幅）数值爆炸，Umax→1e20+ |
| cAlpha=0.7 + `GPUFVM_COMPMASK`（0.05<α<0.95 才加压缩） | 稳到 20.29 s（19254 步），Mz(10s) 0.94×(基线 0.75×)，但界面格 2673 仍远多于 OF 927 |
| cAlpha=0.7 + `GPUFVM_AIRCLIP=2` | 23:15 崩：`DBUF dl fail n=8028: unspecified launch failure`，之后 GPU HIP 态损坏 |

**崩溃前的特征**（cAlpha=0.7 无掩膜、blow 5.58 s）：
- 崩前 Umax 已从 0.05 涨到 0.25–0.30（t≈5 s，Co 0.4、dt 6–7e-4）；
- **αCo 一直很小（~0.002）**、α 始终在 [0,1]、avol 漂移 −4e-4 %/s（正常）；
- 增长的**在动量/压力侧**（Umax→div→Co→dt 塌→爆炸），不是 α 越界。
- 崩后 summary 里 α_vol 才跳到 1.185e-6（drift 15%/s）。

## 2. 已排除（都试过，不是原因）

- 压缩量大小（0.1/0.3/0.7 都炸）
- 公式差异（已逐式对齐 OF `interfaceCompressionNew`：`vanLeer + cAlpha·sign(phi)·vff_lin(1−vff_lin)·nHatf/|Sf|`，clamp[0,1]；边界非耦合=0）
- 限幅界（局部邻域 vs 全局 [0,1]，无关）
- 限幅器（vanLeer / superbee，无关）
- 子步数（nAlphaCorr 1/2，无关）
- 转置项、dt 上限、p 容差、pin（OF setReference）、空气黏度（无关）
- 限幅器关掉 → 0.47 s 就炸（更早），说明限幅是在压住 instability。

## 3. 候选假设（按优先级）

H1 **尾端面（α≤0.05 或 ≥0.95）的压缩通量与 FCT 反扩散符号翻转**：
   掩膜把尾端关掉就稳（→ 0.7 掩膜版稳到 20 s）；不关尾端就炸。尾端 aV(1−aV) 很小但 nHatf 可能仍大，
   comp 在尾端可能让 Aanti 与 low 通量**反向**（high 变到 low 的另一边），限幅器边界（局部极值=0/1）
   可能给出错误的 cf → 局部振荡放大。
   探针：对尾端面统计 `sign(high)!=sign(low) && |high|>|low|` 的面数与 |comp| 的最大值、以及这些面上的 cf。
H2 **压缩锐化让 ρ∇ 变大 → 浮力源（−gh·snR）局部过大 → 压力/速度耦合失稳**（air 侧尖峰）。
   R28 曾定位到 spike 在薄间隙空气格（α~1e-4、ν=1.5e-5、V~2.5e-10）。
   探针：崩前 1 s 用 GPUFVM_DEBUG_UMAX=0.5 打印 argmax 单元的坐标/α/ν/V/dt，看是否仍是空气格。
H3 限幅器 `Rgain/Rloss` 在压缩大通量时 Rgain/Rloss→0、cf→0（压缩被切）或反之饱和 → 数值不稳。
   探针：统计 cf 的分布（min/mean/frac<0.01）。

## 4. 待写/待执行的探针

- 新增 kernel `k_comp_probe`（或 host 侧 dl alpha/nHatf/phi 用 Python 后处理）：每步/每 N 步统计
  ① 尾端面中符号翻转的 Aanti 面数；② max|comp| 与 max(aH−aV)；③ cf 分布（限幅器输出）。
- 先跑 cAlpha=0.7（无掩膜）到 4.5 s 静稳，再在 4.5–5.6 s 段每 0.02 s 打一次统计，看哪项先爆。
- 另一条路：ISOAdvector 几何 VOF（脱离压缩项）；或加密网格。

## 5. 证据文件

- `evidence/crash_2315_ca07_airclip.log`：`DBUF dl fail n=8028: unspecified launch failure`
- `evidence/crash_hipMalloc_after_2315.log`：之后 `gpufvm: hipMalloc failed`
- `runs/p2mid_vl_ca07_t10145.json`（5.58 s 炸）、`runs/p2mid_ca07_mask_t2029.json`（掩膜稳）、`runs/p2mid_vl_t2029.json`（cAlpha=0 稳）
