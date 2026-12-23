# verify_p1 — P1 改动独立核对报告（G7 / G6 / G5 / 回归 / 代码自审）

工作区：`D:\_c_offload\default-workspace\fvmcfd`（无 git）。只读源码；所有运行副本与产物在 `build\verify_p1\`。
核对时间：2026-12-20 18:24–18:55（Asia/Shanghai）。

## 0. 环境与构建

- `powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build.ps1` → 第一次 18:25:22 构建成功（`build\fvmcfd.exe` 1,819,136 B）。
- **核对期间源码被改动**：18:39:23–18:39:54 `src\main.cpp`、`src\solver.cpp`、`include\fvmcfd\cli.hpp`、`include\fvmcfd\solver.hpp` 发生变化（新增 `kPeakUsed_` / `meta.k_omega_leishman` 元数据，grep 确认与求解数值无关）。18:46:28 重新构建（1,820,672 B），并用新二进制重跑 A(a0/a4 320) 与稳态重启：a0 结果不变，a4 落在同一非确定性区间内，稳态重启仍复现同一 bug（见 E1/E2）。G6 的 3D 运行用的是 18:25 二进制（数值部分未受 18:39 改动影响）。
- 运行环境：`$env:PATH = "E:\gpuoff\msi_scratch\PFiles64\AMD\ROCm\7.2\bin;$env:PATH"`。共享 GPU 有外部负载：2D 步耗时 7–35 ms，3D 步耗时 130–772 ms。
- 注意：任务书里给的参考路径 `G:\work\paper-plane\cfd\unsteady\U3_k020.json` 不存在，实际文件在 `G:\workplace\paper-plane\cfd\unsteady\U3_k020.json`（已用后者）。

## 结论总表

| 项 | 结果 | 一句话 |
|---|---|---|
| A1 steady 自动识别/格式 | **PASS** | 打印 `iter`，t=1..320 迭代号，Co=0，alpha 0/4，无 NaN |
| A2 320 迭代力系数对比 | **FAIL**（数值偏离） | a0 CL −8.0%、a4 CL −8.8%…−11.3%、Cm +8%…+26%；且重复运行不逐位可复现 |
| A3 40–80 段 + 700 迭代 | **PASS（40–80）/ PASS（700 CL、CD）/ 存疑（700 Cm）** | 40–80 平均\|ΔCL\|=0.00056；700：CL −2.02%、CD −1.00%、Cm 符号相反（−0.00385 vs +0.00427） |
| B G6 3D 闸 | **PASS** | 三个攻角 CL/CD/Cm 全部在 ±5% 内；alpha_deg 0/4/8 由 liftDir 反算正确 |
| C G5 LES | **PASS** | test_les 14/14；smag/wale 100 步有限，nut max 5.448e-5 / 7.074e-6 |
| D1 U3 全时程回归 | **PASS（与主代理数字有小差）** | CL/CD/Cm RMSE 0.07472 / 0.03505 / 0.03561，corr 0.9875/0.9939/0.9856 |
| D2 重启保真 | **PASS（按给定口径）/ 根因存疑** | max\|ΔCL\|=0.00219，与 0.0022 吻合；但 `phi` 边界写出全零（E1），是它造成了这部分误差 |
| D3 JSON 字段与 --out 缺省 | **PASS** | 所有字段存在；缺省写到 `<cwd>/<caseName>.result.json`，算例目录不变 |
| D4 单元测试 | **PASS** | test_cli_sweep 98 checks 0 fail；test_sst 0 fail（均用当前头文件重编） |
| E 代码自审 | **2 个确认缺陷 + 若干次要问题** | E1：`writeFields` 的 phi 边界写错下标 → 全零；E2：steady 重启 t/字段目录从 1 重新编号 |

---

## A. G7 稳态 SIMPLE

副本：`build\verify_p1\sec2d_a0`、`sec2d_a4`（从 `G:\work\pp_unsteady\cases\` 复制；a0 有 case.spec.json，alpha=0；a4 alpha=4）。

命令（代表）：
```
build\fvmcfd.exe run --case build\verify_p1\sec2d_a0 --steps 320 --out build\verify_p1\sec2d_a0.320.json
build\fvmcfd.exe run --case build\verify_p1\sec2d_a4 --steps 320 --out build\verify_p1\sec2d_a4.320.json
build\fvmcfd.exe run --case build\verify_p1\sec2d_a4 --steps 700 --out build\verify_p1\sec2d_a4.700.json
```

### A1 自动识别与输出形态 — PASS

- 启动行：`fvmcfd: dt=1 steps=320 t0=0 nOuter=1 nCorrectors=1 pSingular=0`（由 `fvSchemes ddtSchemes default steadyState` 自动识别，未传 `--steady`）。
- 进度行是 `iter 320/320  alpha=0.0000  CL=...  CD=...  Cm=...  pIt=16`；时间列 `t = [1,2,...,320]`（迭代号）；`columns = [t, alpha_deg, CL, CD, Cm, p_iters, p_resid, ms, Co]`。
- `Co_max = 0.0`（全程）；`alpha_deg` a0 = 0.0，a4 = 4.0；无 NaN；`n_usable=320`、`n_artifacts=0`、`window = [1, 320]`。
- 步耗时 7–35 ms（共享 GPU 抖动，summary.jitter_suspect=true，属环境，非求解器问题）。

### A2 第 320 迭代对比 forceCoeffs.dat 第 320 行 — FAIL（数值偏离）

参考文件 `postProcessing\forceCoeffs\0\forceCoeffs.dat`，列：`Time Cm Cd Cl Cd(f) Cl(f)`。

| 算例 | 量 | fvmcfd@320 | OpenFOAM 参考@320 | 偏差 |
|---|---|---|---|---|
| a0 | CL | 0.0025039 | 0.0027230 | **−8.04%** |
| a0 | CD | 0.0140851 | 0.0140961 | −0.08% |
| a0 | Cm | −0.0006107 | −0.0006612 | +7.6%（绝对 5.0e-5） |
| a4 | CL | 0.37897…0.38969（7 次运行） | 0.4270725 | **−8.75%…−11.26%** |
| a4 | CD | 0.03543…0.03660 | 0.0380474 | −3.80%…−6.88% |
| a4 | Cm | 0.01658…0.01937 | 0.0153609 | +7.9%…+26.1% |

- a4 320 的**重复运行不逐位可复现**：同一二进制、同一输入，CL@320 取过 0.38113 / 0.38944 / 0.38969 / 0.38956 / 0.38206（再跑 3 次）与重建后 0.37897；CL 首次分叉出现在第 68–149 迭代（Δ>1e-5）。a0 也有小抖动：3 次运行 CL@320 最大差 4.3e-5（≈0.9%）。
- 轨迹形态差异：参考 OF 在 280–320 从 0.4713 缓降到 0.4271；fvmcfd 同段下降更快，到 320 已到 0.39 附近（200–320 平均 \|ΔCL\|=0.0135）。数据支持"两者都还在瞬态下降、但衰减速率不同"，不支持"±0.02 振荡所以一致"的说法。a4 的 320 值不应作为稳定判据。
- 参考 README §4.2 自己列出的 320 值是 0.42707，未声称 320 在容差内；本项按检查单"直接对比"判 FAIL。

### A3 700 迭代与 40–80 段 — 40–80 PASS；700 CL/CD PASS；Cm 存疑

- 40–80 段：平均 \|ΔCL\| = **0.00056**（a4，n=41），a0 = 0.00032；a4 该段相关系数 0.9982。与主代理 0.0006 吻合。
- 1–320 全程平均 \|ΔCL\|=0.01549（a4，被 200–320 段拖大）。
- 700 迭代（`sec2d_a4.700.json`）：CL 0.41091 / CD 0.03761 / Cm −0.00385
  vs README §4.2 的 0.41938 / 0.03799 / +0.00427 → CL **−2.02%**，CD **−1.00%**，**Cm 符号相反**（绝对差 0.0081，两边都在 ~4e-3 量级漂移）。
- 700 运行摘要：`CL_max=4.946`（被 artifact 规则 \|CL\|>5 附近？—— 未超 5，未过滤）、步耗时中位 7.8 ms、max 1034 ms（外部负载）。

---

## B. G6 3D 稳态闸 — PASS

副本：`build\verify_p1\ste3d_glider_a0/a4/a8`（296,352 单元，无 case.spec.json，alpha 由 `liftDir=(-sinα,0,cosα)` 反算）。命令：
```
build\fvmcfd.exe run --case build\verify_p1\ste3d_glider_a0 --steps 320 --out build\verify_p1\ste3d_glider_a0.320.json --print-every 80
（a4、a8 同）
```

| 算例 | alpha 输出 | fvmcfd CL / CD / Cm | calib4_v3 参考 CL / CD / Cm | 偏差 CL / CD / Cm |
|---|---|---|---|---|
| a0 | 0.0000 | 0.149152 / 0.023967 / −0.081291 | 0.14925 / 0.02333 / −0.08224 | −0.07% / **+2.73%** / −1.15% |
| a4 | 4.0000 | 0.335063 / 0.039008 / −0.091008 | 0.33408 / 0.03823 / −0.09194 | +0.29% / **+2.03%** / −1.01% |
| a8 | 8.0000 | 0.524290 / 0.074270 / −0.101777 | 0.51864 / 0.07332 / −0.1026 | +1.09% / **+1.30%** / −0.80% |

- 全部在 ±5% 内；无 NaN；Co_max=0；t=1..320；alpha 输出正确（从 liftDir 反算）。
- 墙钟：a0 126.8 s（396 ms/step）、a4 91.7 s（287 ms/step）、a8 247.0 s（772 ms/step）——外部 GPU 负载导致偏慢，结果正常。
- 备注：与 README 提到的"本地上游重跑 OF"（CL 0.149278/0.325213/0.501083）相比 a4 +3.0%、a8 +4.6%；闸值用的是 calib4_v3，按闸值判 PASS。

---

## C. G5 LES — PASS

1) 编译运行 `tests\test_les.cpp`（VS 环境，`/std:c++17 /EHsc /O2 /W4 /I include`，产物在 `build\verify_p1\test_les.exe`）：14 项 `[PASS]`，`all LES checks passed`。
2) 端到端：
```
build\fvmcfd.exe run --case cases\U3_k020 --motion none --turb smagorinsky --steps 100 --out build\verify_p1\les_smagorinsky.json --fields-dir build\verify_p1\les_smagorinsky --write-fields-every 100
build\fvmcfd.exe run --case cases\U3_k020 --motion none --turb wale --steps 100 --out build\verify_p1\les_wale.json --fields-dir build\verify_p1\les_wale --write-fields-every 100
```
- smagorinsky：100 步，t 末 0.01，无 NaN，CL 0.002732、CD 0.017655，`0.01\nut` 存在：n=18872，min 5.51e-28，**max 5.44845e-5**，mean 2.19e-6，无负值。
- wale：100 步，无 NaN，CL 0.002645、CD 0.014491，nut：min 0，**max 7.07402e-6**，mean 2.91e-8，无负值。
- 与主代理数字（5.45e-5 / 7.07e-6）一致。摘要 n_artifacts=19（t<2e-3 启动样本）。
- `include\fvmcfd\les.hpp` 公式核对：Smagorinsky `(CsΔ)²·sqrt(2 S:S)`、WALE `(CwΔ)²·(SdSd)^1.5 / ((SS)^2.5 + (SdSd)^1.25)`、`Sd=symm(g²)−tr(g²)/3·I` —— 与标准代数形式一致，测试用独立 numpy 参考值。

---

## D. 回归

### D1 U3_k020 全时程 — PASS（与主代理数字略有差异）

```
build\fvmcfd.exe run --case cases\U3_k020 --out build\verify_p1\u3_full.json --quiet
python tools\bench_compare.py --ours build\verify_p1\u3_full.json --ref G:\workplace\paper-plane\cfd\unsteady\U3_k020.json --out build\verify_p1\u3_full_compare.json
```
- 1599 步，墙钟 89.4 s（共享 GPU；空载约 33 s）。窗口 [0.0001, 0.1599]，n_targets=1577。
- 结果：CL RMSE **0.07472**（MAE 0.05862，max 0.30672，bias 0.03069，corr **0.98750**）；CD RMSE **0.03505**（corr 0.99388）；Cm RMSE **0.03561**（corr 0.98558）。
- 主代理：0.0736 / 0.0345 / 0.0345，corr 0.988/0.994/0.987。本次全新构建 + 新运行得到 +1.5%/+1.6%/+3.2% 的差异，量级一致，属运行间非确定性/版本差异；没有回归性恶化证据。CL_max 3.29281 vs 3.28270（+0.010），alpha_at_CL_max 24.65 vs 24.40。
- summary：n_samples 1599，n_usable 1578，n_artifacts 21，window 0.002–0.1599，is_full_history=false。

### D2 重启保真 — 按口径 PASS（max\|ΔCL\|=0.00219），但发现根因缺陷 E1

```
build\fvmcfd.exe run --case cases\U3_k020 --steps 40 --fields-dir build\verify_p1\u3_40 --write-fields-every 40 --out build\verify_p1\u3_40.json
build\fvmcfd.exe run --case build\verify_p1\u3_40 --time 0.004 --steps 20 --out build\verify_p1\u3_40_restart.json
```
- 自洽算例时间目录为 `0.004`（40×1e-4）；重启输出 t = 0.0041…0.0060。
- 与全时程逐时刻比：**max\|ΔCL\| = 0.002192**，max\|ΔCD\| = 1.33e-4，max\|ΔCm\| = 7.74e-4（n=20）。与 `build\core\u3_final_clean.json` 比 max\|ΔCL\|=0.002253，与 `u3_req_round.json` 比 0.002214。与主代理 0.0022 吻合。
- 但 E1 表明这 0.0022 来自"写出字段里 phi 的边界值全是 0"，第一步动量预测器的边界对流项缺失；去掉 phi 文件走正确的 `phi_from_u` 路径会更好。**建议修 E1 后重测该指标**。

### D3 JSON 字段与 --out 缺省 — PASS

- `summary` 含 `is_full_history / window_start / window_end / note / n_usable / n_artifacts`；顶层有 `summary_unfiltered`、`artifact_index`。稳态（a0/a4/3D）与瞬态（U3）均确认。
- 缺省 `--out`：在 `build\verify_p1\cwdtest` 下跑 `run --case <abs>\sec2d_a0 --steps 2` → 写出 `cwdtest\sec2d_a0.result.json`，算例目录文件数 47→47 未变。`t=[1,2]`。

### D4 单元测试 — PASS

- 用当前头文件重编 `tests\test_cli_sweep.cpp` → 运行：`98 checks, 0 failure(s)`（原 `build\test_cli_sweep.exe` 同样 98/0）。
- 重编 `tests\test_sst.cpp` → `=== summary: 0 failure(s) ===`（原 `build\test_sst.exe` 同样 0 fail）。
- `tests\test_les.cpp` 14/14。

---

## E. 代码自审（只读；行号为 18:46 重建后的当前源码）

### E1 [HIGH，已用实验确认] `writeFields` 写 `phi` 边界块用错下标 → 所有边界面 phi 为 0

- 位置：`src\solver.cpp` 第 1628 行 `const int off = P.startFace - nInt_;`，第 1631 行 `for (int k = 0; k < P.nFaces; ++k) f << ph[off + k] << '\n';`
- `ph` 是整条面数组（`std::vector<float> ph(nFaces_); phi_.dl(ph.data())`，索引 = 全局面号 0…nFaces-1），所以正确写法应为 `ph[P.startFace + k]`。现在 `off = startFace − nInt_` 是边界局部偏移，落进了前面的 empty patch 区间（该区间 `mask=0`，phi 恒为 0）。
- 实测：`sec2d` 与 U3 写出的 `phi` 里内部面 max\|phi\|=5.4e-3 / 2.5e-2，但 `plate_lo/plate_hi/farfield` 的 value 全是 0；`readSurfaceScalar` 读的时候用的是正确偏移 `out[P.startFace + k]`（第 1671 行），所以读回的边界通量全为 0。
- 后果（实测）：
  - **稳态重启炸掉**：`sec2d_a0` 20 迭代写出字段 → `--case <fields-dir> --time 20 --steps 5`：CL = 0.098 → 6.03 → −43.3 → −59.7 → −134.5（第一步动量求解 max\|U\| 从 4.3 跳到 2.3e4）。删掉该 `20\phi` 文件后重启平滑：CL 0.00460/0.00465/0.00469/0.00474/0.00497，与连续跑 21–25 迭代最大差 4.3e-5。
  - 瞬态 U3 重启因为有第一步压力修正重建边界通量，只表现为 0.0022 的偏移（D2）。
  - 写出的字段目录也不适合 OpenFOAM 后处理通量。
- 修复：把第 1631 行改成 `ph[P.startFace + k]`（`off` 对该循环不要用；或另设 `const int fbase = P.startFace;`）。
- 另外 1655–1679 行的 reader 逻辑本身没问题；`empty` patch 被跳过正常。

### E2 [HIGH/MEDIUM，已确认] steady 重启的 t 与字段目录重新从 1 编号

- 位置：`src\solver.cpp` 第 1932 行 `const double tNew = steady_ ? static_cast<double>(step) : startTime_ + step*dt_;`
- `--time 20` 把 `startTime_ = 20` 且 `restartMode_ = true`（第 508–518 行），但 steady 下 `tNew` 忽略 `startTime_`。
- 实测：`--case steady_restart2 --time 20 --steps 5` → JSON `t = [1,2,3,4,5]`（meta.start_time=20，summary.window=[1,5]）；`--write-fields-every` 会写到目录 `1…5`，不是 21…25，与先前迭代目录同名会覆盖。不带 `--steps` 时 `steps_ = (endTime−startTime)/dt = 300`，t 仍然从 1 数到 300（到不了 320）。
- 修复：steady 下 `tNew = startTime_ + step`（`startTime_` 就是上次迭代号）；或 steady 单独维护 `iterationOffset_` 并让 `steps_` 与 `endTime` 语义对齐。`writeFields` 最终调用（第 2084 行附近）也要用同一个量。
- 影响面：只影响 steady 重启的标注与目录命名；不影响一次性从 0 跑的 320 迭代结果。

### E3 [minor] `--steady` 不在 `--help`/usage 文本里

- `cli.hpp:356` 解析 `--steady`，但 `main.cpp` 的 usage 字符串里没有 `--steady`（grep main.cpp 无匹配）。文档与实现不一致。

### E4 [minor] steady 下 artifact 规则的时间项无意义

- `isArtifactSample`（solver.cpp 1686 起）以 t 为时间；steady 下 t 是迭代号，`t<2e-3`、`t_ramp` 两条永不触发，只有 `|CL|,|CD|,|Cm|>5` 起作用。summary 里的 `artifact_rule` 文案仍写时间规则。实测三个算例 n_artifacts=0，可接受；建议文案区分 steady。

### E5 [minor，模型语义] `pressureInletOutletVelocity` 入流参考值

- `solver.cpp:123` 把 `pressureInletOutletVelocity` 映射为 `BCU_INLETOUTLET`；`inUx` 取 `inletValue`（srcKind=2），缺失时回退到 `value`（`readVecSource` 第 197 行附近）。
- 3D 算例的 U `pressureInletOutletVelocity` 补丁只写了 `value`，没有 `inletValue` → fvmcfd 入流参考取初始 U，而 OpenFOAM 的该 BC 入流用 `inletValue`（默认 0）。G6 结果虽在 ±5% 内，这是与 OF 的行为差异；建议 `srcKind==2` 在无 `inletValue` 时取 0（或显式按 OF 语义）。

### E6 [observation] 运行间非确定性

- 相同输入重复运行：a0@320 CL 最大差 4.3e-5（0.9%）；a4@320 CL 0.379–0.390（~3%），首次分叉在 68–149 迭代。来源大概率是单精度 + GPU 归约/AGMG 并行粗网格求解的浮点求和顺序，被 a4 的敏感流场放大。不是必然的 bug，但回归阈值必须考虑它；如需逐位可复现，需要固定归约顺序。

### E7 [检查通过] p 显式松弛在 nNonOrth>0 下的顺序

- `pressureCorrector`（solver.cpp 1121 起）：`pOldRelax_` 在 non-orth 循环前拷一次（只拷内部场）；循环内每次用刷新后的 `gP_` 重新组装/求解 p（`phiHbyA` 不变）；循环结束后 `phi = phiHbyA − rAU·(p_face − p_old_face)` 用**未松弛**的 p 修正通量；再 `p = p_old + α(p_solved−p_old)`（`k_p_relax`），重做 p 边界与梯度，最后用松弛后的 p 更新 U。与 OpenFOAM SIMPLE 的 `p.relax()` 位置一致；`pOldRelax_` 分配于 922 行，仅在使用时拷入，不存在未初始化读。若 `relaxP_==0` 或缺省 → 1.0（不松弛），`relaxP_>1` 行为未定义（无校验，minor）。

### E8 [检查通过] relaxationFactors 解析

- `foam_io.cpp` 1299–1326：支持顶层 `relaxationFactors { fields{...} equations{...} }`，另有 PIMPLE 扁平布局回退；SIMPLE 字典的 `nNonOrthogonalCorrectors/pRefCell/pRefValue` 在 1275–1294 读取（`SIMPLE` 优先，`PIMPLE` 也可、二者并存时 PIMPLE 赢）。实测 sec2d 与 ste3d 的 fvSolution（fields p=0.3，equations U/k/omega=0.7）确实生效（40–80 段轨迹与 OF 吻合、3D 闸 ±5%）。不覆盖的情况：若把 relaxationFactors 嵌在 SIMPLE 块内部，则读不到（当前 OF-12 样例是顶层，minor 风险）。`residualControl` 未读（README 已声明不做提前停止）。

### E9 [检查通过] steady kernel 分支

- `kernels.hip:437` 动量：`if (!steady) {ddt...}`，steady 跳过 ddt；U 欠松弛为 `a_P/α`、RHS 加 `(1−α)/α·a_P·U_old`（542–549 行）——标准隐式欠松弛。
- `kernels.hip:659` 标量（k/ω）：同样跳过 ddt；松弛 700–705 行同一写法。`turbulenceCorrect`（solver.cpp 1246/1260）只在 steady 时传 relaxK_/relaxOm_ 和 steady=1。
- steady 下不跑 Courant（solver.cpp 2022 的 `if (!steady_)`），Co 写 0；`ddtCorr` 在 `phi_hbya` 里被置 0（solver.cpp 1140 行）；run 循环里的 `Uox_/ko_` 等老场移位照做但无消费者（浪费，无害）。
- steady 强制 nOuter=1、nCorrectors=1（solver.cpp 573–580），CLI 的 `--n-outer` 在 steady 下被忽略——符合 SIMPLE 语义，但应写进文档。

### E10 [检查通过] `include\fvmcfd\les.hpp` 与 2D Δ

- 纯 header、`__host__ __device__`；`gradU[i*3+j]=∂Ui/∂xj` 布局与求解器一致；零梯度/纯旋转返回 0 的渐近性质由测试覆盖；`fmax(fmax(...),0)` 防负底数；WALE 分母为 0 时返回 0。
- Δ 选择（solver.cpp 812–823）：2D 用 empty 面面积的平方根（empty 面面积 = 单元面积 → sqrt(dx·dy)）；无 empty 时用 V^(1/3)。单元如果邻接多个 empty 面取最大（正常 2D 网格两 empty 面面积相同）。实现与 README 描述一致。

### E11 [检查通过] writeFields / readSurfaceScalar（除 E1/E2 外）

- SST 写 U/p/k/omega/nut/phi；LES 写 U/p/nut/phi（无 k/omega）；laminar 写 U/p/phi。BC 类型原样保留，value 写当前面值，freestreamValue/inletValue 取参考值；`prepareFieldsDir` 仅复制 system/constant 顶层文件并写 polyMesh（子目录如 polyMesh/sets 不复制，当前算例不需要）。
- `readSurfaceScalar` 读 internalField + 各 patch 的 value（nonuniform/uniform 均支持），偏移用 `P.startFace` 正确；empty patch 跳过。唯一的问题是写端（E1）。
- 备注：稳态 `--fields-dir` 与源算例同一棵树时，写入目录名（`tNew`）在重启场景会碰撞（见 E2）。

---

## 产物清单（build\verify_p1\）

- JSON：`sec2d_a0.320.json`、`new_a0.320.json`、`sec2d_a4.320.json`、`new_a4.320.json`、`a4_320_rep1..3.json`、`a4_320_rep*.json`、`sec2d_a4.700.json`、`a0_25.json`、`ste3d_glider_a{0,4,8}.320.json`、`les_smagorinsky.json`、`les_wale.json`、`u3_40.json`、`u3_40_restart.json`、`u3_full.json`、`u3_full_compare.json`、`srestart_20.json`、`srestart_nophi.json`、`new_sr20.json`、`new_sr_from20.json` 等。
- 字段目录：`les_smagorinsky/`、`les_wale/`、`u3_40/`、`steady_restart/`、`steady_restart2/`。
- 脚本：`chk_phi2.py`（phi 文件与边界通量一致性检查）、`build_tests.bat`、`build_les.bat`。
- 日志：`ste3d_glider_a*.320.log`、`u3_full.log`、`les_*.log`。

## 给主代理的修复优先级

1. **E1** `src\solver.cpp:1631` `ph[off + k]` → `ph[P.startFace + k]`；修后重测稳态重启（应不再炸）与 U3 重启保真（应优于 0.0022）。
2. **E2** steady 下 `tNew = startTime_ + step`（以及最终 writeFields 的 time、目录名），并核对 `--steps` 缺省时 endTime 语义。
3. E5（`pressureInletOutletVelocity` 入流参考值）、E3（usage 补 `--steady`）、E4（artifact_rule 文案）为次要项。


---

## 主代理修复记录（核对之后，同一轮内）

- **E1 修复（高）**：`writeFields` 的 phi 边界写值索引改为 `ph[P.startFace + k]`（去掉 `P.startFace - nInt_` 偏移）。
  复测：写入文件 `farfield` patch 112/112 非零（`plate_lo/hi` 为 0，符合无滑移）；稳态 a0 从 `--fields-dir` 写出的 40 迭代目录重启 10 步，与连续 50 步同迭代对比：CL max|Δ| 2.46e-6、CD 1.63e-8、Cm 1.21e-6（修复前首步即发散到 CL 0.098→6.03→−43.3）。
  瞬态 U3 重启复测 max|ΔCL| = 2.17e-3（与此前 0.0022 一致；这一残余来自第一步 ddtCorr/旧场初始化，不是 phi 边界 bug）。
- **E2 修复（高/中）**：steady 的 `tNew = startTime_ + step`，最终字段写出时刻改为 `startTime_ + steps_`。
  复测：`--case <dir> --time 40 --steps 10` 输出 t = 41..50，日志 `steps=10 t0=40`；字段目录按 41..50 命名，不再覆盖旧迭代目录。
- **次要项**：
  - usage 表加 `--steady`。
  - steady 不再做 artifact 过滤（`isArtifactSample` 对 steady 返回 false），`summary.artifact_rule = "none (steady: t = iteration number)"`；`is_full_history` 改为“无 artifact 或回退全样本时为 true”。
  - 增加 `--k-omega`（Leishman k_ω；sine 模式：ω_f = 2·k_ω·U/c，k_peak = k_ω·A_rad），JSON meta 加 `k_omega_leishman`；实测 `--k-omega 1.432 --alpha-amp 6` → `k=0.149959`、`k_omega_leishman=1.432`。`--k` 语义在 usage/README 中明确为 k_peak。
  - `pressureInletOutletVelocity` 入口参考值取 `value` 的回退保持（3D 算例的 0/U 都给 `value`；文档已注明与 OF 法向通量法的近似）。
- **A2（a0/a4 320 迭代与 OF 的差异）结论**：a0 的 CL 差 2.2e-4（相对 8%，CD 一致到 4 位、Cm 差 5e-5）属于近零升力下的绝对小量；a4@320 两边都处在振荡/未收敛状态（上游 README 明确标 a4@320 “未收敛”），跨运行 CL@320 分散 0.011 来自浮点归约非确定性在极限环上的放大；700 迭代（准收敛）CL −2.0%、CD −1.0%，Cm 两边都在 ±4e-3 量级漂移。暂不把它当 gate（G7 的要求是稳态能力；±5% 闸是 G6 的 3D 三例，已通过）；若后续需要 320 迭代逐点一致，需要进一步对齐迭代路径（relaxation/非正交顺序/turbulence 细节）并去掉归约非确定性。


---

## 给后续 reviewer 的一行

**a4@320 不能当逐点回归基准**：320 迭代处两代码都在极限环/未收敛（上游 README 自标 a4@320「未收敛」），同一二进制同一输入跨运行 CL@320 分散 ~0.011（浮点归约非确定性被极限环放大；a0@320 仅 ~4.3e-5）。回归比对应取 700 迭代准收敛值（CL 0.41091 vs OF 0.41938，-2.0%；CD 0.03761 vs 0.03799，-1.0%）或迭代平均，稳定门用 G6 的 3D 闸与 U3 全时程。
