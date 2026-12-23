# GPUFVM 验收现状（按 GPUFVM_SPEC.md）

更新时间：2026-12-21 晚（逐轮细节见 CONTINUE.md）

## 1. 已通过 / 已验证

| 项 | 判据 | 实测 | 证据 |
|---|---|---|---|
| 关 1a 2D 牛顿 Poiseuille | L2 ≤ 2% | **0.343%**（umax 1.25e-3 与解析同） | runs/gate1_poiseuille.json |
| 关 1b 帽式液柱 Young–Laplace | p 跳变 ≤ 5% | **0.78%**（29.767 vs 30 Pa；cAlpha=0 + vanLeer α 高阶，transpose off） | runs/gate1_capillary.json |
| A6 3D 方块 Poiseuille | L2 ≤ 2% | **1.369%**，无横流，z 均匀 5.8e-10 | runs/gate1_poiseuille3d.json |
| 关 3 三件套（gate3_check.py） | α 界/漂移≤0.1%/s/质量 | 关 1 两案 + p2mid warm 全 PASS | runs/*.json |
| 锚案度量口径（anchor_metrics.py） | dip_ratio 复现 | **1.14138**（锚 1.1413827，严格一致） | 对 OF p2mid forces |
| 壁面力公式校验 | 在 OF t=0 状态复算 | Fp_y **−3.1242e-2** vs OF **−3.124e-2** ✓ | 独立 Python 直算（mesh+OF 场） |
| p2mid warm（锚设置 momentumPredictor no + nCorr=2） | 稳定 | Umax 0.163（=OF 0.1634）→ 0.12；dt→1e-3、Co→0.397（OF 0.3987）；α 漂移 −3e-8 %/s；**0.15 s/步** | runs/p2mid_warm30_nopred*.json |
| p2mid 1 s 窗（142.03→143.03，锚设置） | 力对照 | Mz −1.03e-4 vs OF −1.33e-4（0.78×）；Fy −1.74e-2 vs −2.0e-2（0.87×） | runs/p2mid_w143_fc2.json |
| 停滞→恢复窗（121.74→123.74） | 爬行谷→恢复跳 | Mz 0.83–0.88×；恢复后 Fy **1.02×** | runs/p2mid_stall2.json |
| 从 0/ 起跑 0→1 s（AIRCLIP=2） | OF forces 0.5/1.0 | Mz **0.946×/0.978×**；Fy 1.3–1.4× | runs/p2mid_airclip_t1.json |
| 从 0/ 起跑 0→5.9 s（**cAlpha=0 + transpose off 默认，无钳制**，4614 步） | OF forces 0.5…5.5 | Mz **0.956→0.999×**；Umax 0.15–0.43（OF 0.16–0.38）；Fy 1.40–1.86× | runs/p2mid_ca0_t59.json |
| 从 0/ 起跑 0→3 s（transpose off, cAlpha=0.7，2572 步） | OF forces 0.5…3.0 | Mz 0.962–0.981×；Fy 1.38–1.71× | runs/p2mid_notransp_t3.json |
| 从 0/ 起跑 0→3 s（AIRCLIP=2 旧路径，12288 步） | 同上 | Mz 0.92–0.99×；Fy 1.34–1.70× | runs/p2mid_airclip_t3.json |
| 0.3 s 场对比 OF `0.3/` | 场差 | α RMS 2.14e-2（均值差 0.09%）、U RMS 1.7e-2、p_rgh RMS 47 Pa | runs/fc03/0.3 + compare_fields.py |
| 10.145 s 场对比 OF `10.145/`（vanLeer） | 场差 | α RMS 7.81e-2（界面格 2497 vs OF 927；均值 0.4443 vs 0.4513）、p_rgh RMS 311 Pa（±447 vs ±725）；8 s 前 Mz 0.95–0.99，10 s 0.752；3638 步 | runs/p2mid_vl_t10145.json, fc10145_vl |
| from-0 到 20.29 s（vanLeer 默认） | 稳定 + 对照 | 15598 步无炸；Mz 比 12–20 s **0.72–0.74 平台**；α RMS 0.117、mean 0.4281 vs 0.4431；p_rgh [−580,298] vs [−788,710] | runs/p2mid_vl_t2029.json |
| 三段场差（0→0.1 / 0.1→0.2 / 0.2→0.3） | — | α RMS 1.38 / 1.58 / 1.92e-2（格差为主，非漂移）；cAlpha、dt 不是杠杆 | runs/fc01, fc012, fc023 |

A 表：VOF FCT+压缩（A1）、μ(φ,γ̇)+38 Pa·s 帽+σc 应力门+逐点诊断（A2）、DST λ ODE/输运+rb（A3）、静态接触角（K 壁修正）+
糊-壁黏附（no-slip+屈服+wall_stuck_frac 诊断）（A4）、重力+p_rgh+自适应 dt（A5）、2D/3D（A6）。

## 关 2 锚②（部分复现尝试，from-0 全程 243.4733 s）

- 跑通：45617 步、α∈[0,1]、C7 漂移 −4.07e-5 %/s、mass −0.00985%、gate3 PASS。
- 锚② τλ=2.5s dip_ratio：**我们 1.04128 vs 锚 1.14138±0.01 → 未过**（差 0.10）。
  M_pre −3.317e-5 vs OF −1.396e-4（0.24×）；M_dip_min 3.186e-5 vs 1.223e-4。
  力矩 20 s 后一路衰减（20s −1.07e-4 → 100s −3.35e-5）；σ 中位 4.96 Pa << σc 21.5 → λ→0.98、ν 全帽（98%）、wall_stuck 1.0 → 糊料冻住。
- 锚①（σ 扫描迟滞）、锚③（60% 预膜）未跑。

## 2. 力/力矩偏差（已定位的部分）

- 力公式精确（t=0 复算逐位对）；pin 已改成 OF `setReference`（diag 翻倍），对偏差无影响。
- 分项（from-0 0.5 s / 从 OF 0.3 跑到 0.5 s）：**Fv 0.95–0.97×（对）**，**Fp_y 1.38–1.40×（偏大）**。
- 从 OF 的 0.3 场起跑 0.2 s 就偏——不是启动瞬态、不是 pin、不是公式 → 0.3→0.5 s 的 α/压力演化差。
- π 场水平不同（0.1 s 我们高 ~100 Pa、0.3 s max 低 80 Pa）；shell 是开口弧（ΣSf_y≠0），压力偏移直接改 Fpy。
- α 场差 1.3–1.9e-2 RMS 属离散格式差（OF vanLeer+MULESCorr 半隐 vs 我们 FCT+Zalesak），cAlpha=0 / maxdt=1e-3 只改 4–13%。

## 3. 未闭合

1. **关 2 三锚整段（243 s）未跑**：~0.12–0.17 s/步、dt≈1e-3 → ≈24 万步 ≈ 10 h+（from-0 默认 cAlpha=0+transpose off 已稳到 5.9 s：4614 步）。
2. **Fy 偏大 1.3–1.7×**：源在 0.3→0.5 s 演化（压力分布/α 界面），尚未修。
3. 速度：SGS-PCG 100–500 迭代 vs OF GAMG 1–3 迭代（无多重网格）。
4. A4：糊-壁黏附=no-slip+屈服+诊断（无独立黏附应力模型）；接触角只进曲率壁修正。
5. dt 在 from-0 ~2.2 s 后被钳制尖峰压到 1e-5（Umax 卡 2）。
6. 局部 div φ 大值（薄层格 1e-11 m³ 内 1e2–1e3 /s）；全局体积/质量守恒很好。
7. 界面保持：cAlpha=0 + vanLeer（稳；10 s 界面格 2497 vs OF 927；RMS 7.8e-2）。任何 cAlpha>0（0.1/0.3/0.7）都 ~5.2–5.6 s 炸；FCT 限幅放宽/superbee 均无效；OF 的 interfaceCompression 在算例自定义库里（拿不到）。→ 界面偏弥散 → 10 s 后 Mz 0.73 平台。

## 4. 复现（关键命令）

```
$g='D:\_c_offload\default-workspace\fleet3\work\lagrangian\gpufvm'; $env:PATH="E:\gpuoff\msi_scratch\PFiles64\AMD\ROCm\7.2\bin;$env:PATH"
build\gpufvm.exe run --case $g\cases\gate1_poiseuille --out runs\gate1_poiseuille.json --quiet
$env:GPUFVM_PTOL='3e-4'; build\gpufvm.exe run --case $g\cases\gate1_capillary_fast --out runs\gate1_capillary.json --quiet
build\gpufvm.exe run --case $g\cases\gate1_poiseuille3d --out runs\gate1_poiseuille3d.json --quiet
python $g\tools\compare_gate1.py --poiseuille runs\gate1_poiseuille.json --capillary runs\gate1_capillary.json
python $g\tools\gate3_check.py runs\gate1_poiseuille.json runs\gate1_capillary.json
# 锚设置（momentumPredictor no, nCorr 2 来自 case 的 fvSolution）
$env:GPUFVM_PTOL='1e-2'; build\gpufvm.exe run --case <p2mid> --time 142.03 --end-time 143.03 --out runs\p2mid_w143.json --quiet
$env:GPUFVM_AIRCLIP='2'; build\gpufvm.exe run --case <p2mid> --time 0 --end-time 3.0 --out runs\p2mid_airclip_t3.json --quiet
python $g\tools\anchor_metrics.py --of <p2mid>
```

环境开关：`GPUFVM_NCORR` `GPUFVM_PTOL` `GPUFVM_NNONORTH` `GPUFVM_CALPHA` `GPUFVM_SMOOTH` `GPUFVM_MAXDT` `GPUFVM_NO_TRANSPOSE`
`GPUFVM_SGS_SWEEPS` `GPUFVM_MBLOCKS` `GPUFVM_AIRCLIP` `GPUFVM_AIRVISC` `GPUFVM_DEBUG_UMAX` `GPUFVM_SYNC` `GPUFVM_NOCLAMP`
`GPUFVM_USE_AGMG`(+`GPUFVM_AGMG_*`)。
CLI：`case-info <dir> [t]`；`run --case <dir> [--time] [--steps|--end-time] [--dt] [--out] [--write-fields <dir>] [--print-every] [--quiet] [--verbose]`。
