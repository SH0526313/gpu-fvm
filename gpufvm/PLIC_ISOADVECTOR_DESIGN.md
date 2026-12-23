# PLIC / isoAdvector 接入设计 + CPU 参考实现与单测（2026-12-22）

状态：写码档（GPU 验证跑候裁，未上 GPU）。CPU 参考实现 `tools/plic_cpu.py`，单测全过（见 §4）。

## 1. 目标与边界

用几何 VOF（PLIC 重建：平面切割；几何通量：上游扫掠区 ∩ 液相区）替代当前显式 FCT 的界面输运，解决 α 界面厚 2.5× 的数值弥散。
不动现有 `vof_solver.cpp` 的数值路径（本档只写码+CPU 单测，接入走 env 开关 `GPUFVM_VOF_GEOM=1`，默认关）。

## 2. 数据布局（GPU 侧需要新增的）

现有 `GpuGeom` 有：owner/neighbour/cfStart/cfFaces、Sf、Cf、delta、w、V、Cx/Cy/Cz。**没有网格顶点/面点表**。
几何 VOF 需要单元多边形的顶点序：
- 方案 A（推荐，最小改动）：新增 `const int* faceNodes, const int* faceNodeStart`（或 faceNodes 扁平 + faceNodeStart 每面起点）与
  `const float* vx, *vy, *vz`（点坐标）；每个单元的边 = 其面（cfStart/cfFaces）的边集，按面法向绕序拼多边形。
  内存：32793 面 × 平均 4 点 × 4B × 3 ≈ 1.6 MB；点 17420 × 3 × 4B = 0.2 MB（p2mid 网格）。fvmcfd 的 mesh 已有 points/faces（`foam_io` 读入），
  只是没传到 GpuGeom。
- 方案 B：每个单元直接存「单元多边形顶点表」（cells → vertices 扁平 + 起点），更省解析但构建时要做一次拼装。
- 2D（prism）特化：本工程绝大多数 case 是 empty(front/back) 单层 prism → 可先做 2D 多边形版本（面积=多边形面片，体积=面积×dz），
  3D 版本等 2D 跑通再推。

## 3. 核的设计（2D 先）

- `k_plic_reconstruct(G, alpha, gradAlpha, nOut, dOut)`：每格 1 线程。n = ∇α/|∇α|；二分 d（70 次到 2e-16；对四边形可解析 24 次内）；
  写回法向/截距（或者直接写 3–4 个多边形顶点给通量核用）。
- `k_plic_flux(G, alpha, n, d, phi, dtSub, flux)`：每面 1 线程。看 φ 符号取供体单元；用供体单元的 (n,d) 把单元切成液相多边形，
  与「面扫掠条带（2D：宽 |u|dt 的矩形；3D：扫掠棱柱）」求交 → 面积(或体积)→ 通量。
  细节：CFL>1 时扫掠会越过邻格 → 用子步保证 Co≤1（现有 nAlphaSub 已把 dtSub 压到 Co≤0.4）。
- 更新：α_new = α − div(flux)/V（与现有 FCT 的 update 同形，但 flux 是几何的）；之后仍 clamp（应不触发）。
- 与现有 FCT 做切换：`GPUFVM_VOF_GEOM=1` 走新核；否则原 FCT。
- 网格边界（wall）：面通量=0 → 无通量（零梯度）；接触角修正暂沿用现有 nHatf 壁修正（PLIC 的壁面接触线在 3D 才紧要）。

## 4. CPU 参考实现与单测（`tools/plic_cpu.py`，已跑）

```
python -X utf8 tools/plic_cpu.py
test1 reconstruct max|alpha_err| = 2.220e-16        # 200 个随机 (alpha,n) 正方形重建，二分 70 次
test2 use_plic=True  mass 0.1025 -> 0.1025 (drift -2.8e-17)  iface_cells=40    # 圆盘 200 步 x 向 CFL .6
test2 use_plic=False mass 0.1025 -> 0.1025 (drift 0)         iface_cells=560   # 一阶上风对照：界面格 14×
test3 diag use_plic=True  L1=2.03e-2               # 斜向 (0.4h,0.3h) ×400 步回原位
test3 diag use_plic=False L1=1.59e-1               # 上风 L1 是 PLIC 的 7.8×
UNIT TESTS PASS
```
说明：2D 笛卡尔周期网格上 PLIC（operator splitting x→y）；单测只验「重建准、刚平移不扩散、质量零漂」三条。

## 5. GPU 实现难度与工时估计

| 项 | 难度 | 估计 |
|---|---|---|
| points/faces → GpuGeom（顶点表） | 低（fvmcfd 已有数据） | 0.5 h |
| 2D PLIC 重建核（二分 + 凸多边形裁剪） | 中（逐格切线，循环 30–70 次） | 1.5 h |
| 2D 扫掠通量核（面→供体多边形 ∩ 条带） | 中 | 1.5 h |
| 接入 alpha 子步 + env 开关 + 单元测对拍 | 低-中 | 1 h |
| 3D 推（多面体裁剪 / 或用 2D 降维） | 高 | 4–8 h |
| 合计（2D 端到端） | | **约半天** |

风险：GPU 上逐格二分（70 次/格 × 8000 格 × 每子步 4 次）开销 ~ 可接受（每秒几次 kernel）。
验证门槛：Radial/平移等 CPU 单测同口径 + 舵门1b capillary 不劣于现 FCT + p2mid 10 s 界面格数从 2164 降到接近 OF 的 927。


---
## 6. GPU 侧代码已入仓（编译通过，未跑）

- `src/vof_kernels.hip`：`k_plic_recon`（40 次二分，2D 凸多边形半平面裁剪面积）、`k_plic_flux`（供体 PLIC 液相 ∩ 面法向扫掠带 → 体积通量）、`k_plic_update`（atomicAdd 更新 α）；
  launch：`launch_plic_recon/flux/update`。
- `include/gpufvm/vof.hpp`：三函数声明。
- `src/vof_solver.cpp`：构造期从 PolyMesh(points/faceVerts) 建 2D 单元多边形（polyStart/polyX/polyY，按质心 atan2 排序）；
  α 子步分支 `if (geomVof_) { recon; flux; copy α→αNew; update; }`，`geomVof_` 由 `GPUFVM_VOF_GEOM` 置位（默认关，不影响现路径）。
- 构建：`scripts/build.ps1` → built。**未上 GPU 跑**（按裁决：GPU 验证跑候裁）。
- 哈希锁：见 runs/CODE_HASH_<stamp>.txt（PLIC 版）。
