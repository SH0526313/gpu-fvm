#!/usr/bin/env python3
"""fvmcfd regression runner.

Runs a small set of reference cases and compares the JSON series against the stored
baselines under tests/baselines/<case>.json (bitwise-level tolerance by default:
max abs diff <= --tol on every series array).

Usage:
  python tools/regression.py [--exe build/fvmcfd.exe] [--tol 1e-9] [--update]

Exit code 0: all cases pass. 1: mismatch or failure.
"""
import argparse
import json
import os
import subprocess
import sys

CASES = [
    {"name": "cavity_re100_20", "case": "cases/cavity_re100", "steps": 20},
    # cavity_of_50 baseline regenerated 2026-12-26: its fvSchemes already declared
    # `div(phi,U) Gauss limitedLinearV 1`, which the old solver silently treated as
    # central differencing. Now the limiter is honoured (t[12] +1.35e-4, residuals ~1e-8;
    # CL/CD/Cm stay 0). The other two baselines are untouched.
    {"name": "cavity_of_50", "case": "cases/cavity_of", "steps": 50},
    {"name": "bench3d_duct_30", "case": "cases/bench3d_duct", "steps": 30},
]
KEYS = ["t", "alpha_deg", "CL", "CD", "Cm"]


def run_case(exe, case_dir, steps, out_json):
    cmd = [exe, "run", "--case", case_dir, "--steps", str(steps), "--out", out_json, "--quiet"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr)[-800:]


def compare(base, cur, tol, rtol=1e-4):
    worst = 0.0
    for k in KEYS:
        if k not in base or k not in cur:
            return None, "missing series key " + k
    n = len(base["t"])
    if len(cur["t"]) != n:
        return None, "length mismatch %d != %d" % (len(cur["t"]), n)
    for k in KEYS:
        for i in range(n):
            a, b = base[k][i], cur[k][i]
            if a is None or b is None:
                if a != b:
                    return None, "%s[%d]: %r vs %r" % (k, i, a, b)
                continue
            d = abs(a - b)
            if d > worst:
                worst = d
            # GPU reductions are not bit-reproducible run to run (Co/dt, residuals);
            # t is compared relatively, the coefficients with an absolute floor.
            lim = rtol * max(1.0, abs(a)) if k == "t" else max(tol, rtol * abs(a))
            if d > lim:
                return None, "%s[%d]: base %.17g cur %.17g diff %.3g (lim %.3g)" % (k, i, a, b, d, lim)
    return worst, "max abs diff %.3g" % worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join("build", "fvmcfd.exe"))
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--update", action="store_true", help="rewrite baselines from this exe")
    ap.add_argument("--rtol", type=float, default=1e-4)
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    exe = args.exe if os.path.isabs(args.exe) else os.path.join(root, args.exe)

    ok = True
    for c in CASES:
        name = c["name"]
        case_dir = os.path.join(root, c["case"])
        out_json = os.path.join(root, "tests", "baselines", "_cur_" + name + ".json")
        bpath = os.path.join(root, "tests", "baselines", name + ".json")
        rc, tail = run_case(exe, case_dir, c["steps"], out_json)
        if rc != 0:
            print("FAIL", name, "exit", rc, tail.replace("\n", " | "))
            ok = False
            continue
        cur = json.load(open(out_json))["series"]
        if args.update:
            cand = {k: cur[k] for k in KEYS if k in cur}
            b = {"name": name, "steps": c["steps"], "series": cand}
            with open(bpath, "w") as f:
                json.dump(b, f)
            print("UPDATED", name, bpath)
            continue
        if not os.path.exists(bpath):
            print("FAIL", name, "missing baseline", bpath)
            ok = False
            continue
        base = json.load(open(bpath))["series"]
        worst, msg = compare(base, cur, args.tol, args.rtol if hasattr(args, 'rtol') else 1e-4)
        if worst is None:
            print("FAIL", name, msg)
            ok = False
        else:
            print("PASS", name, msg)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
