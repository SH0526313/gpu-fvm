# -*- coding: utf-8 -*-
"""
GPU-D3′ 判据核验器 — 三条写死, 中二立"数值罪"分支
语言: Python3(numpy), 运行: cfd-env python -X utf8 verify_d3prime.py [--base DIR] [--strong DIR]
输入契约(fvmcfd 槽位格式, fc_lam_* 系): 每目录含 lam/nu 场导出(.npy 或 .csv 单列), 文件名含 lam10/lam40/nu。
基线带(OF 40.6s 断面, fvmcfd 在册报数): lam_of=0.0365(±散布待报), nu_gas_of=4.07e-5;
GPU 病相基线(同断面): lam_gpu=0.0566, nu_gas_gpu=2.45e-4(6×), 扭矩比@50s=.56 一路下塌。
判据: ①lam_strong 回落至 ≤lam_of×1.15 ②nu_gas_strong ≤ nu_gas_of×2 ③50s 扭矩比 ≥0.9×同窗 OF 或回弹入[0.9,1.1]×病前值。
"""
import argparse, glob, os, numpy as np

LAM_OF, NU_OF = 0.0365, 4.07e-5
LAM_GPU, NU_GPU = 0.0566, 2.45e-4

def load_field(d, key):
    for ext in ("*.npy", "*.csv", "*.txt"):
        for p in glob.glob(os.path.join(d, f"*{key}*{ext}")):
            a = np.load(p) if p.endswith(".npy") else np.loadtxt(p, delimiter=",", ndmin=1)
            return os.path.basename(p), np.asarray(a, dtype=float).ravel()
    return None, None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=r"D:\_c_offload\default-workspace\fleet3\work\lagrangian\gpufvm\runs\fc_lam_40s")
    ap.add_argument("--strong", required=False, help="cAlpha=1.0 对拍槽位(fvmcfd 交卷后填)")
    a = ap.parse_args()
    print(f"OF 带: lam≤{LAM_OF}×1.15={LAM_OF*1.15:.4f} | nu_gas≤{NU_OF}×2={NU_OF*2:.2e}")
    print(f"GPU 病相: lam={LAM_GPU} nu={NU_GPU}")
    for tag, d in (("基线", a.base), ("强压缩", a.strong)):
        if not d or not os.path.isdir(d):
            print(f"[{tag}] 槽位未交({d}) —— ⛔空判"); continue
        for key, ref in (("lam", LAM_OF*1.15), ("nu", NU_OF*2)):
            fn, v = load_field(d, key)
            if v is None: print(f"[{tag}] 缺 {key} 场"); continue
            if key == "nu":  # 气格=α<0.05 子集; 若导出已筛则直读, 否则提示
                pass
            m = float(np.mean(v)); md = float(np.median(v))
            print(f"[{tag}] {key}: mean={m:.4e} median={md:.4e} n={len(v)} 带阈={ref:.4e} → {'回落✓' if m<=ref else '仍病✗'}")
    print("判据: ①lam带②nu带③50s扭矩(读 gate 报告 torque@50s 手工并列) —— 中二即立数值罪分支")

if __name__ == "__main__":
    main()
