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

## 2026-12-25 续（第二轮目标）更新

- cyclicAMI：凹多边形裁剪（ear clipping 三角化，自检 L 形 area 3→triArea 3→clipArea 2）；缺省 transformType 的旋转推断（平面法向 → 轴/θ/中心，2D 逆解）；3D bbox 剔除加 1e−12 容差；`cases/ami_rotation` + `check_ami` 检查（T=[0.186,0.471,0.7088,0.9128]）。
- 动网格：`inverseDistance`（movingPatches + displacement table，1/d² 逆距离权重）与 `displacementLaplacian`（3 分量 Laplace 解 laplacian(1,d)=0，单元位移平均到点）两个位移型 solver，共用 `applyDeformedPoints`、`volSrc`、`k_mesh_velocity_disp`；算例 `invdist_cavity` / `dlap_cavity`，`check_deform.py` 扩到 4 项检查。
- 诊断开关：`FVMCFD_PMAT_DEBUG`（压力矩阵校验和）、`FVMCFD_AMI_POLY_TEST`（凹多边形自检）、`FVMCFD_AMI_DEBUG` 等。
- **transonic 未收口**：低马赫 comp_duct 30 步 transonic vs base p maxdiff 9.4e−4（PCG 版）；BiCGStab 版 `conv=1` 但 p 差 4 倍（第 1 步 0.22 vs 0.185），矩阵校验和显示两套组装低马赫一致（sum|U−L|=1.7e−5）→ 剩余疑点在线性求解路径/高马赫算例；M≈1 喷管基准尚未通过（稳态 SIMPLE 发散、网格已修、slip 壁需注意初始 U 非零）。
- 检查：`tools/run_all_checks.py` 现含 regression(3) + check_rotcyc(2) + check_ami(3) + check_deform(4) + check_transonic(1) = 13 项，全 PASS（最近一次 run_all_checks 输出 11 项 + dlap & ami_rotation 之后共 13 项）。

## 2026-12-25 第三轮目标收尾（AMR / acoustic-CFL / disp-laplace GPU / comp-deform / energy / Mach）

- **AMR**：`fvmcfd refine`（uniform 2x、选择性 `--box`/`--field --threshold` 悬挂界面、多级、boundaryField nonuniform 重写）；`tools/amr_drive.py` run→refine→run（uniform 2 cycle 1024→8192→65536；选择性 2 cycle 1024→7254→56254，跳过非 hex 悬挂粗单元）；`tools/check_amr.py` 4 项。
- **acoustic CFL**：`launch_ddt_rho_src` 的显式 pSrc 在等温线性 EOS 下本应为 0（用 stale rho 评出非零）→ 置 0 后 nozzle_hot dt=1e−3/5e−4/2e−4 均 finite。
- **displacementLaplacian**：`freePatches`（Neumann）、`patchTables`（per-patch 位移表）、GPU 点平均（`k_disp_point_accum/set`，atomicAdd）。
- **comp_ 瞬态 + 变形**：去掉 guard，ALE `volSrc`（对 comp_ 乘 rho）作压力源；新 `cases/cavity_deform_comp`。
- **可压缩能量方程**：守恒标量 `ddt(rho,φ)+div(phi,φ)`、`rho*alpha` 扩散、T 解后立即 `launch_thermo_rho`（对齐 OF fluid `thermo_.correct()`）→ nozzle_hot T [819.5, 993.8]（OF fluid [794, 997]）、Umax 593.9（596.8）、局部 M(γ=1.111) 1.968（1.97）。
- **transonic**：ddtCorr 对齐 OF（插值 rhoOld·Uold）；vanAlbada `div(phid,p)`；check_transonic hot 改能量基局部 Mach。
- 全套 `tools/run_all_checks.py`：regression(3) + rotcyc(2) + ami(3) + deform(7) + transonic(3) + amr(4) 全 PASS。

## 2026-12-26 能力面扩展（goal-182a96cb）

- **VOF 两相** `3353d38`：`fvmcfd vof`（alpha FCT 输运 + 界面压缩 + 变密度动量 + PISO/p_rgh + 自适应 dt）；`cases/vof_dambreak`；`tools/check_vof.py`。
- **kEpsilon + 6 个 TVD 限制器** `161f23e`（动量）：`RASModel kEpsilon` / `--turb kEpsilon`；`fvSchemes div(phi,U) bounded Gauss vanLeer|limitedLinear k|limitedLinearV k|Minmod|SuperBee|vanAlbada`（显式延迟修正）；`cases/bench3d_duct_ke`；check_turb/check_limiters；`cavity_of_50` baseline 因 fvSchemes 本写 limitedLinearV 被旧代码忽略而刷新。
- **checkmesh / blockmesh** `0ff0b9e`：`fvmcfd checkmesh --case <dir> [--json]`（体积/面积/non-orth/skew/aspect/重复面/连通区/patch 检查，FAIL 非零退出）；`fvmcfd blockmesh --dict|--case`（单 hex block + simpleGrading + boundary → polyMesh）；`tools/check_mesh_tools.py`。
- **SpalartAllmaras + 标量限制器** `4d922c7`：`RASModel SpalartAllmaras`（0/nuTilda，OF-12 SA 公式）；`k_scalar_assemble` 接 TVD 限制器（div(phi,k/omega/epsilon/T/nuTilda) 可选，upwind 默认）；`cases/bench3d_duct_sa`；check_sa/check_scalar_limiters。
- **解析验证算例** `238036e`：`cases/couette_channel`、`poiseuille_channel`（fvOptions momentumSource）、`taylor_green`（双对 cyclic）；`tools/check_verif.py`（Couette max|ux−y| 4.2e−5；Poiseuille 9.7e−5；TGV ν_fit 0.10016/rel 1.6e−3）。
- `run_all_checks.py` 现 **13 个脚本全 PASS**；未做：in-solver 动态 AMR face amalgamation（两次 subagent 因 REASONING_LOOP_ABORTED 中止未落地）、VOF 与动网格/AMR 耦合、SA ft1/ft2/粗糙壁面、DES/DDES。
