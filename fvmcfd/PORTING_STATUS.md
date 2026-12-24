# fvmcfd 移植进度总览（更新 2026-12-25，AMI/滑移/变形/传音速/BC 之后）

> 对照 OpenFOAM-12 能力，记录已移植（实现 + 有验证）与未做的部分。

## 已移植（有实现 + 验证）

| 能力 | 状态 | 主要提交 |
|---|---|---|
| 不可压 PIMPLE/PISO/SIMPLE、刚体旋转网格+correctPhi、forceCoeffs | 原有 | — |
| kOmegaSST / Smagorinsky / WALE、DRE 壁面处理、wallDistance BVH | 原有 | — |
| per-patch 力/力矩 + face p CSV、鲁棒性旋钮 | 原有 | — |
| residualControl（p/U/k/omega/T） | ✅ | 9364a16, 1c66938 |
| 壁面函数 nutk / nutUSpalding / nutUWall / omegaWall | ✅ | 329d58a, e936dcf |
| 粗糙壁面 nutkRoughWallFunction（Ks/Cs 每面数组，OF-12 公式） | ✅ | e719a23 |
| 源项 momentumSource / porousSource / fanSource / porousJumpSource | ✅ | 85986cc, c40e27e, f373097, bc2610d |
| cellZones 读取 + 源项 cellZone 选区 | ✅ | 69aa806 |
| 平移 cyclic（1:1 配对、faceShift、GPU 面移、重启持久化） | ✅ | c970987, bb35d26, fa9e041 |
| 旋转 cyclic（逐面旋转描述符、矢量/张量旋转、deferred correction、动网格共变、faceRot 持久化） | ✅ | b86cea3, 4bb3cf2, 2aefedf, 6dea963 |
| 旋转 cyclic 回归算例 + tools/check_rotcyc.py | ✅ | 8104cce |
| cyclicAMI：面-面重叠权重（多边形裁剪 CSR）、显式 AMI 边界耦合（U/p/标量）、距离加权 conductance、通量守恒映射、每行旋转描述符、配对/覆盖校验、GPU exchange kernel、hash grid 搜索、凸性检查 | ✅（一阶显式） | d68becc, 8483cfe, 55e4dba, 2eeb0ec, 0e4aa42, 2234b71, 2ad7139, bdcb373, 2ad7139, 44eb0e4, c084bdc |
| AMI 回归算例 + tools/check_ami.py | ✅ | a3fd9da |
| 被动能量标量 T（0/T + temperatureProperties alpha） | ✅ | 7f3d2fd |
| ideal-gas thermo rho=(p+pAbs)/(R·T) 场 | ✅ | 879e2a6 |
| totalPressure（comp_ 局部 ρ） | ✅ | bfbf815, 4982bb8 |
| fixedGradient 标量 BC | ✅ | 476b811 |
| turbulentIntensityKineticEnergyInlet / mixing-length 入口 | ✅ | 066dcaa |
| pressureInletVelocity | ✅ | aec647d |
| uniformFixedValue 时间表 BC（uniformValue table，线性插值） | ✅ | 3b40796 |
| flowRateInletVelocity（volumetric/massFlowRate/meanVelocity → U=−Q/A·n̂） | ✅ | 96562fc |
| 稳态变密度耦合（质量通量 φ、μeff、ρ·rAU、ρφHbyA） | ✅ | 793fc6a |
| 非定常可压（ρ 加权瞬态项、ddt(ρ) 压力源、隐式 ψ·ddt(p)、rhoOld/pOld） | ✅ | a6d4644, b734106 |
| rho 松弛 / 压力功源 / Boussinesq 浮力 | ✅ | e8a8d2c, 7ade1a8, 99c12b8 |
| comp_ 局部 ρ：force / totalPressure / porous / fan | ✅ | 4982bb8, 1ee8ebc, 8003028 |
| 自适应时间步 / writeControl / probes | ✅ | 0ce1734, b10d761, c3a245a |
| transonic 初版（PIMPLE transonic yes；phid=psi_f·phiHbyA_vol；压力矩阵上风 div(phid,p_abs)；通量加 F·p_upwind） | ⚠️ 初版 | a4864fa, e735ad8 |
| 平移刚体网格运动 | ✅ | 3363883 |
| 均匀仿射变形网格（deformation subdict、host MeshGeom 重算+上传、k_mesh_velocity_disp、ALE 体积源） | ✅ 初版 | c79b53b, f2bcdb9 |
| 回归套件 tools/regression.py（3 例）+ 3D bench3d_duct | ✅ | ce0a847, f466dd9, 8003028 |

## 未做 / 已知限制

- **transonic**：只有理想气体 / 静网格；瞬态 ddt(ρ) 仍是原近似；无 constrainPhid；缺标准跨音速算例（M≈1）验证。
- **dynamic mesh**：只有仿射拉伸变形（非 displacementLaplacian 等完整 motionSolver）、无 AMR；phiG 用新 Sf（未做 mid-point）。
- **cyclicAMI**：一阶显式耦合；旋转 AMI 按行旋转但守恒 A←B 单向；凹多边形裁剪直接 fail；缺省 transformType 不自动推断（coverage<0.90 报错拦截）。
- **旋转 cyclic**：deferred correction 是迭代近似；非一致接口不适用。
- **flowRateInletVelocity**：只支持常数（no Function1 时间表）；无 profile/alpha。
- 其它：fieldAverage、coded、multiphase 等未做。

## 构建 / 验证

```powershell
$root='D:\_c_offload\default-workspace\fvmcfd'   # 工作树；发布树 ...\gpu-fvm-release
hipcc --offload-arch=gfx1200 -O2 -std=c++17 -I include src\main.cpp src\solver.cpp src\foam_io.cpp src\mesh_geom.cpp src\kernels.hip src\ldu.hip src\agmg.hip -o build\fvmcfd.exe
python tools\regression.py --exe build\fvmcfd.exe     # cavity_re100_20 / cavity_of_50 / bench3d_duct_30
python tools\check_rotcyc.py --exe build\fvmcfd.exe  # 旋转 cyclic 导热 + 固体刚体旋转
python tools\check_ami.py --exe build\fvmcfd.exe     # AMI 导热 + 通量守恒
```

验证算例（repo cases）：rotcyc_conduction / rotcyc_solidbody / ami_conduction / ami_flow / bench3d_duct / bench_mesh2d 等；scratch: 变形 cavity、transonic comp_duct、nutkRough、flowRateInlet、uniformFixedValue 等。
