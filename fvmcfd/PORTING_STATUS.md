# fvmcfd 移植进度总览（更新 2026-12-24 夜）

> 对照 OpenFOAM 能力，记录已移植（已实现 + 有回归）与未做的部分。

## 已移植（有实现 + 验证）

| 能力 | 状态 | 主要提交 |
|---|---|---|
| 不可压 PIMPLE/PISO/SIMPLE、刚体旋转网格+correctPhi、forceCoeffs | 原有 | — |
| k-omega SST / Smagorinsky / WALE、DRE 壁面处理、wallDistance BVH | 原有 | — |
| per-patch 力/力矩 + face p CSV、鲁棒性旋钮（relax ramp / upwind 暖机 / rollback） | 原有 | — |
| residualControl（p/U/k/omega/T 残差）+ 残差时程 | ✅ | 9364a16, 1c66938 |
| 壁面函数 nutk / nutUSpalding / nutUWall / omegaWall | ✅ | 329d58a, e936dcf |
| 源项 momentumSource / porousSource / fanSource / porousJumpSource | ✅ | 85986cc, c40e27e, f373097, bc2610d |
| cellZones 读取 + 源项 cellZone 选区 | ✅ | 69aa806 |
| 平移 cyclic（1:1 配对、owner<neighbour、faceShift、GPU 面移、重启持续）| ✅ | c970987, bb35d26, fa9e041 |
| **旋转 cyclic**（transformType rotational、rotationAxis/Centre、逐面旋转描述符、geometry/kernels/faceRot 持久化）| ✅ | **b86cea3** |
| 被动能量标量 T（0/T + temperatureProperties alpha）| ✅ | 7f3d2fd |
| ideal-gas thermo：rho=(p+pAbs)/(R·T) 场 | ✅ | 879e2a6 |
| totalPressure（p = p0 − ½ρ|U|²，comp_ 用局部 ρ）| ✅ | bfbf815, 4982bb8 |
| fixedGradient 标量 BC | ✅ | 476b811 |
| turbulentIntensityKineticEnergyInlet / mixing-length 入口 BC | ✅ | 066dcaa |
| pressureInletVelocity（U = n·φ/(|Sf|·ρ)）| ✅ | aec647d |
| 稳态变密度耦合（质量通量 φ、μeff=ρν、ρ·rAU 压力矩阵、ρφHbyA）| ✅ | 793fc6a |
| 非定常可压（ρ 加权瞬态项、ddt(ρ) 压力源、隐式 ψ·ddt(p)、rhoOld/pOld 快照）| ✅ | a6d4644, b734106 |
| rho 松弛（fvSolution relaxationFactors rho）| ✅ | e8a8d2c |
| 压力功源（Dp/Dt/(ρ·cp) 进 T 方程）| ✅ | 7ade1a8 |
| Boussinesq 浮力源（constant/g + beta/TRef）| ✅ | 99c12b8 |
| comp_ 局部 ρ：force / totalPressure / porous / fan | ✅ | 4982bb8, 1ee8ebc, 8003028 |
| 自适应时间步（adjustTimeStep/maxCo/maxDeltaT）| ✅ | 0ce1734 |
| writeControl / writeInterval（timeStep、runTime）| ✅ | b10d761 |
| probes functionObject（最近 cell 采样 → <out>.probes.csv）| ✅ | c3a245a |
| 平移刚体网格运动（dynamicMeshDict velocity → translateTo）| ✅ | 3363883 |
| 性能：fan 投影归约、pAface、gradU 去重 | ✅ | c970987 前 |
| 回归套件 tools/regression.py（3 例、容差处理 GPU 非确定性）+ 3D bench3d_duct | ✅ | ce0a847, f466dd9, 8003028 |

## 未做（按 roadmap）

- **cyclicAMI**：面-面重叠插值权重模块（新模块）。
- **transonic**：压力方程 `fvm::div(phid,p)` 与 phiHbyA 的 psi*p 修正项。
- **dynamic mesh 变形 / 自适应（AMR）**：目前只有刚体旋转与平移。
- 其它：粗糙壁面函数（nutkRough）、更多 BC（flowRateInletVelocity、uniformFixedValue 时间表）、fieldAverage 等 functionObjects。

## 构建 / 验证

```powershell
$root='D:\_c_offload\default-workspace\fvmcfd'   # 工作树；发布树在 ...\gpu-fvm-release
hipcc --offload-arch=gfx1200 -O2 -std=c++17 -I include src\*.cpp src\*.hip -o build\fvmcfd.exe
python tools\regression.py --exe build\fvmcfd.exe    # cavity_re100_20 / cavity_of_50 / bench3d_duct_30
```

验证算例（aero40_work 下）：平移/旋转 cyclic 通道与圆环导热、T 纯导热（fixedValue/fixedGradient）、bench3d_duct（3D transient，compressible 极限）、buoyancy 分层、pressure-driven duct 等。