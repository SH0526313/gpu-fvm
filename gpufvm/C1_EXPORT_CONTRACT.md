# C1 输入包预热 · 导出腿（gpufvm → compare_harness v1）

工具：`tools/c1_export.py`（零 GPU，读 case 的 `0/U` 的 rotatingWallVelocity `omega` 表 + `polyMesh` 的 patch 面心均值）。

## 契约（照 harness.py 文件头）

- `engine_track.csv`：列 `t_s,shell_x,shell_y,ball_x,ball_y[,flags]`，**米制、壳系**：
  - `+x = 转向侧`（= 壳壁在球位处的切向速度方向；v = ω × r，ω>0 绕 +z 时球在壳心下方 → v_x>0 → +x_sim 即转向侧）
  - `+y = 像向下`（= 重力方向；本引擎 `g=(0,-9.81,0)` → 像向下 = −y_sim → 导出取 y_h = −y_sim）
  - 追加 `flags=OK`（harness `rel_angle_series` 只把 flags=="OK" 的帧算进覆盖率；覆盖率分母仍为全帧）
  - `shell_x=shell_y=0`（壳系原点）；`ball_x,ball_y` = 球心相对壳心（静止网格生产跑：球固定，轨迹为常值；按 run 的 t 列铺密，>30 帧/段）
  - 可选 `--theta-deg <θ> --r-m <r>`：A' 通道用**预测平衡角**摆球（dx=r sinθ, dy=r cosθ），不裁量只换算
- `engine_report.json`：键 `stall_t`（从 ω 表取首个平台段结束的转折时刻；p2mid 干跑得 120.7）。
  另带执行席三件：
  1. `rho_b`：**已测**（md L4 2026-12-20 终审：内球铁球 265.8 g @Ø40 → ρ_b=7931.9 kg/m³ @R20；等价 R20.2@7699）。`angle_film` 输入 ρ_p=1268，反演式按方向审计改成 h*=μ π R_b² v/(W' sinβ)，见 `A_PRIME_DIRECTION_AUDIT.md`
  2. `angle_film`：角⇄膜厚双报告（theta_deg / h_mm + A' 反演式 + 输入带 μ_eff[11.61,12.30]、ρ_p=1100、R_b、R_shell、ω）
  3. `omega_sign_check`：ω 表尾、axis/origin、转向侧 x 符号、像向下 y 符号（对榫 +右/下）

## 干跑实证（p2mid，2026-12-22）

```
python -X utf8 tools/c1_export.py --case <p2mid> --json runs/pref_current_243.json --out runs/c1_export_dryrun
→ stall_t = 120.7 ; omega_plateau = 0.131668 ; axis=(0,0,1)
→ shell centre(sim)=(0,0.00431,5e-4) ; ball=(0,-0.01459,5e-4)
→ harness frame: ball_rel_shell=(0, 0.0189) m  [+x=转向侧, +y=像向下]
python -X utf8 compare_harness/harness.py --engine .../engine_track.csv --engine-report .../engine_report.json
→ [A'|视频自校] n=3844/4114 覆盖率0.934 θ_med=16.02° PASS
→ [A'|引擎] n=5553/5553 覆盖率1.000 θ_med=-0.00°（几何位形；A' 预测角待 C1 跑）
→ [C] engine stall_t=120.7（harness 读到）
```

## 待 C1 输入包到手后

- `c1_export.py --case <C1 case> --json <C1 run json> --theta-deg <θ_pred> --r-m <r> --out ...`；
- θ_pred 来源：引擎的 forces_ball/forces_shell 力平衡（A' 静力学：W' 切向 = 间隙拖曳）；
- h\* 由 `angle_film.inverse_map` 从 θ_pred 反演（ρ_b 必测值到位后代入）。
