"""3x2 short matrix per M2: cAlpha in {0, 0.1, 0.3} x gas treatment in {base, airvisc(20x), gasfreeze}.
Each run: p2mid from 0 to 6.0 s (~5-8 min). Prints survival (t_end, maxU, alpha range).
Usage: python run_matrix.py
"""
import json
import os
import re
import subprocess
import sys

ROOT = r"D:\_c_offload\default-workspace\fleet3\work\lagrangian\gpufvm"
CASE = r"D:\_c_offload\default-workspace\fleet3\work\lagrangian\vofs2\cases\vofs2_p2mid"
EXE = os.path.join(ROOT, "build", "gpufvm.exe")
ROCMS = r"E:\gpuoff\msi_scratch\PFiles64\AMD\ROCm\7.2\bin"


def run_one(calpha, treat):
    tag = "ca%g_%s" % (calpha, treat)
    out = os.path.join(ROOT, "runs", "mx_%s.json" % tag)
    log = os.path.join(ROOT, "runs", "mx_%s.log" % tag)
    env = dict(os.environ)
    env["PATH"] = ROCMS + ";" + env.get("PATH", "")
    env["GPUFVM_PTOL"] = "1e-2"
    env["GPUFVM_CALPHA"] = str(calpha)
    if treat == "airvisc":
        env["GPUFVM_AIRVISC"] = "3e-4"
    if treat == "gasfreeze":
        env["GPUFVM_GASFREEZE"] = "1"
    cmd = [EXE, "run", "--case", CASE, "--time", "0", "--end-time", "6.0",
           "--out", out, "--print-every", "3000", "--quiet"]
    with open(log, "w", encoding="utf-8", errors="ignore") as lf:
        rc = subprocess.call(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    t_end, umax, amin, amax = None, None, None, None
    try:
        s = open(out, encoding="utf-8", errors="ignore").read()
        i = s.find('"data"'); j = s.find('"summary"')
        rows = re.findall(r"\[([^\[\]]+)\]", s[i:j])
        last = None
        for r in rows:
            try:
                last = [float(x) for x in r.split(",")]
            except Exception:
                pass
        if last:
            t_end = last[0]; umax = max(v for v in [last[8]])
        ms = re.search(r'"alpha_min":\s*([-0-9.eenif]+)', s)
    except Exception as e:
        print("  parse fail:", e)
    print("%-22s rc=%s t_end=%s" % (tag, rc, t_end), flush=True)
    return tag


if __name__ == "__main__":
    for calpha, treat in ((0.7, "airvisc"), (0.7, "gasfreeze"), (0.1, "airvisc")):
        run_one(calpha, treat)
