# fvmcfd 移植进度总览（更新 2026-12-24 夜，AMI 完成后）

> 对照 OpenFOAM 能力，记录已移植（已实现 + 有验证）与未做的部分。

## 已移植（有实现 + 验证）

| 能力 | 状态 | 主要提交 |
|---|---|---|
| 不可压 PIMPLE/PISO/SIMPLE、刚体旋转网格+correctPhi、forceCoeffs | 原有 | — |
| k-omega SST / Smagorinsky / WALE、DRE 壁面处理、wallDistance BVH | 原有 | — |
| per-patch 力/力矩 + face p CSV、鲁棒性旋钮 | 原有 | — |
| residualControl（p/U/k/omega/T）| ✅ | 9364a16, 1c66938 |
| 壁面函数 nutk / nutUSpalding / nutUWall / omegaWall | ✅ | 329d58a, e936dcf |
| 源项 momentumSource / porousSource / fanSource / porousJumpSource | ✅ | 85986cc, c40e27e, f373097, bc2610d |
| cellZones 读取 + 源项 cellZone 选区 | ✅ | 69aa806 |
| 平移 cyclic（1:1 配对、owner<neighbour、faceShift、GPU 面移、重启持久化）| ✅ | c970987, bb35d26, fa9e041 |
| 旋转 cyclic（transformType rotational；逐面旋转描述符、向量/张量跨面旋转、deferred correction、动网格共变、faceRot 持久化）| ✅ | b86cea3, 4bb3cf2, 2aefedf, 6dea963 |
| 旋转 cyclic 回归算例 + tools/check_rotcyc.py | ✅ | 8104cce |
| **cyclicAMI**：面-面重叠权重（多边形裁剪，CSR）、显式 AMI 边界耦合（标量/矢量/压力）、半距→距离加权 conductance、通量守恒映射（A 面由 B 面加权覆盖）、每行旋转描述符、配对/覆盖校验、GPU exchange kernel | ✅（一阶显式） | d68becc, 8483cfe, 55e4dba, 2eeb0ec, 0e4aa42, 2234b71, 2ad7139, bdcb373 |
| 被动能量标量 T（0/T + temperatureProperties alpha）| ✅ | 7f3d2fd |
| ideal-gas thermo rho=(p+pAbs)/(R·T) 场 | ✅ | 879e2a6 |
| totalPressure（comp_ 用局部 ρ）| ✅ | bfbf815, 4982bb8 |
| fixedGradient 标量 BC | ✅ | 476b811 |
| turbulentIntensityKineticEnergyInlet / mixing-length 入口 | ✅ | 066dcaa |
| pressureInletVelocity | ✅ | aec647d |
| 稳态变密度耦合（质量通量 φ、μeff、ρ·rAU、ρφHbyA）| ✅ | 793fc6a |
| 非定常可压（ρ 加权瞬态项、ddt(ρ) 压力源、隐式 ψ·ddt(p)、rhoOld/pOld）| ✅ | a6d4644, b734106 |
| rho 松弛 | ✅ | e8a8d2c |
| 压力功源 Dp/Dt/(ρcp) 进 T 方程 | ✅ | 7ade1a8 |
| Boussinesq 浮力源 | ✅ | 99c12b8 |
| comp_ 局部 ρ：force / totalPressure / porous / fan | ✅ | 4982bb8, 1ee8ebc, 8003028 |
| 自适应时间步（adjustTimeStep/maxCo/maxDeltaT）| ✅ | 0ce1734 |
| writeControl / writeInterval | ✅ | b10d761 |
| probes functionObject → <out>.probes.csv | ✅ | c3a245a |
| 平移刚体网格运动（dynamicMeshDict velocity → translateTo）| ✅ | 3363883 |
| 回归套件 tools/regression.py（3 例，容差处理 GPU 非确定性）+ 3D bench3d_duct | ✅ | ce0a847, f466dd9, 8003028 |

## 未做 / 已知限制

- **transonic**：压力方程 `fvm::div(phid,p)` 与 phiHbyA 的 psi*p 修正项。
- **dynamic mesh 变形 / AMR**：只有刚体旋转与平移。
- **cyclicAMI**：一阶显式耦合（非隐式）；旋转 AMI 已按行旋转但用固定方向覆盖守恒（A←B）；凹多边形裁剪不检查；权重搜索 O(n²)；缺省 transformType 未自动推断（coverage<0.90 会报错拦截）。
- **旋转 cyclic**：deferred correction 是迭代近似；非一致接口不适用。
- 其它：粗糙壁面函数（nutkRough）、flowRateInletVelocity、uniformFixedValue 时间表、fieldAverage 等。

## 构建 / 验证

```powershell
$root='D:\_c_offload\default-workspace\fvmcfd'   # 工作树；发布树 ...\gpu-fvm-release
hipcc --offload-arch=gfx1200 -O2 -std=c++17 -I include src\*.cpp src\*.hip -o build\fvmcfd.exe
python tools\regression.py --exe build\fvmcfd.exe     # cavity_re100_20 / cavity_of_50 / bench3d_duct_30
python tools\check_rotcyc.py --exe build\fvmcfd.exe  # 旋转 cyclic 导热 + 固体刚体旋转
```

验证算例（aero40_work 与 repo cases）：rotcyc_conduction / rotcyc_solidbody / bench3d_duct / ami_test（双块 8/16 AMI 界面）/ ami_flow（AMI 界面通量守恒）/ T 导热、buoyancy、pressure-driven duct 等。