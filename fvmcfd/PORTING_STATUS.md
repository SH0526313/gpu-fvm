# fvmcfd 移植进度总览（2026-12-24）

> 对照 OpenFOAM 能力，记录已移植（已实现 + 有回归）与未做的部分。每次提交后更新。

## 已移植（有实现 + 验证）

| 能力 | 状态 | 主要提交 |
|---|---|---|
| 不可压 PIMPLE/PISO/SIMPLE、运动网格（刚体旋转+correctPhi）、forceCoeffs | 原有 | — |
| k-omega SST / Smagorinsky / WALE、DRE 壁面处理 | 原有 | — |
| wallDistance BVH（初始化 733.7 s → ~4.4 s @627k） | ✅ | 无（.aero40orig 前版本） |
| 每 patch 力/力矩 + face p CSV（FVMCFD_PATCHFORCES） | ✅ | — |
| 鲁棒性旋钮（relax ramp / upwind 暖机 / nonOrth 延迟 / rollback） | ✅ | — |
| residualControl 提前停止 + 残差时程 | ✅ | 9364a16 |
| 壁面函数：nutk / nutUSpalding（Spalding Newton） / nutUWall / omegaWall | ✅ | 329d58a, e936dcf |
| 源项：momentumSource（盒总力）、porousSource（Darcy-Forchheimer 隐式）、fanSource Δp(Q)、porousJumpSource（隐式薄带） | ✅ | 85986cc, c40e27e, f373097, bc2610d |
| cellZones 读取 + 源项 cellZone 选区（per-source mask） | ✅ | 69aa806 |
| cyclic（平移、1:1、owner<neighbour、GPU faceShift、重启持久化） | ✅ | c970987, bb35d26, fa9e041 |
| 被动能量标量 T（0/T + temperatureProperties alpha） | ✅ | 7f3d2fd |
| ideal-gas thermo 雏形：rho=(p+pAbs)/(R T) 场 | ✅（诊断量，未耦合动量/压力） | 879e2a6 |
| totalPressure（p = p0 − ½ρ|U|²） | ✅ | bfbf815 |
| fixedGradient 标量 BC | ✅ | 476b811 |
| 性能：fan 投影设备端归约、pAface 合并进压力组装、kOmegaSST 不重复 gradU | ✅ | c970987 前合并 |
| 回归套件 tools/regression.py + 3D 非定常基准 bench3d_duct | ✅ | ce0a847, f466dd9 |

## 未做（按 roadmap）

- **compressible 变 ρ 耦合**：rho 接进动量/压力方程（ρHbyA、ρrAU、可压压力方程）、压力功、T 的 ρcp 能量方程形式；rho 目前只是诊断量。
- **cyclicAMI**：面-面重叠插值权重模块。
- **旋转 cyclic**：需 per-face 旋转描述符 + neighbour 面心覆盖（faceShift 向量只够平移）。
- **dynamic mesh**：网格变形/自适应（目前只有刚体旋转）。
- 其它：nutkRough/nutURough（粗糙度）、更多壁面函数变体、更多 BC（flowRateInletVelocity、turbulentIntensityKineticEnergyInlet 等）。

## 构建 / 验证

```powershell
$root='D:\_c_offload\default-workspace\fvmcfd'   # 工作树；发布树在 ...\gpu-fvm-release
hipcc --offload-arch=gfx1200 -O2 -std=c++17 -I include src\*.cpp src\*.hip -o build\fvmcfd.exe
python tools\regression.py --exe build\fvmcfd.exe    # 3 个基线：cavity_re100_20 / cavity_of_50 / bench3d_duct_30
```

测试方法记录：周期通道 Poiseuille（cyclic）、T 纯导热（fixedValue / fixedGradient）、bench3d_duct（3D transient）等，见 README 各节。