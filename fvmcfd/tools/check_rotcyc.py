#!/usr/bin/env python3
"""Rotational-cyclic sanity checks.

Runs the annular-sector cases shipped under cases/ and verifies:
  rotcyc_conduction : T is theta-uniform on every ring and follows ln(r/r1)/ln(r2/r1)
  rotcyc_solidbody  : U == omega x r (solid-body rotation) within tolerance
Usage: python tools/check_rotcyc.py [--exe build/fvmcfd.exe]
"""
import argparse, glob, math, os, re, subprocess, sys, tempfile

def read_field(path):
    s = open(path).read()
    i = s.find("internalField"); j = s.find("boundaryField")
    seg = s[i:j]
    m = re.search(r"\(([^)]*)\)", seg)
    if m:
        return seg
    return seg

def run(exe, case, steps, outdir):
    out = os.path.join(outdir, "res.json")
    cmd = [exe, "run", "--case", case, "--steps", str(steps), "--out", out,
           "--fields-dir", os.path.join(outdir, "fields"), "--quiet"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("FAIL run", case, (r.stdout + r.stderr)[-500:]); sys.exit(1)
    return os.path.join(outdir, "fields")

def last(d, name):
    return sorted(glob.glob(os.path.join(d, "*", name)))[-1]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exe", default=os.path.join("build", "fvmcfd.exe"))
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
    exe = args.exe if os.path.isabs(args.exe) else os.path.join(root, args.exe)
    ok = True
    nr, nth, r1 = 4, 8, 0.5

    with tempfile.TemporaryDirectory() as td:
        d = run(exe, os.path.join(root, "cases", "rotcyc_conduction"), 500, os.path.join(td, "cond"))
        s = open(last(d, "T")).read(); i = s.find("internalField"); j = s.find("boundaryField")
        vals = [float(x) for x in re.search(r"\(([^)]*)\)", s[i:j]).group(1).split()]
        worst_spread = 0.0; worst_rad = 0.0
        for k in range(nr):
            row = [vals[k + nr * q] for q in range(nth)]
            worst_spread = max(worst_spread, max(row) - min(row))
            rm = math.sqrt((r1 + 0.5 * k / nr) * (r1 + 0.5 * (k + 1) / nr))
            an = math.log(rm / r1) / math.log(2.0)
            worst_rad = max(worst_rad, abs(sum(row) / nth - an))
        good = worst_spread < 1e-4 and worst_rad < 0.05
        print(("PASS" if good else "FAIL"), "rotcyc_conduction theta-spread=%.3g radial-err=%.3g" % (worst_spread, worst_rad))
        ok &= good

        d = run(exe, os.path.join(root, "cases", "rotcyc_solidbody"), 2000, os.path.join(td, "sbr"))
        s = open(last(d, "U")).read(); i = s.find("internalField"); j = s.find("boundaryField")
        nums = re.findall(r"\(([-0-9.eE]+) ([-0-9.eE]+) ([-0-9.eE]+)\)", s[i:j])
        U = [tuple(map(float, t)) for t in nums]
        thmax = math.radians(90.0); worst = 0.0
        for k in range(nr):
            for q in range(nth):
                rm = 0.5 * ((r1 + 0.5 * k / nr) + (r1 + 0.5 * (k + 1) / nr))
                th = thmax * (q + 0.5) / nth
                ex = (-rm * math.sin(th), rm * math.cos(th), 0.0)
                worst = max(worst, math.dist(U[k + nr * q], ex))
        good = worst < 0.01
        print(("PASS" if good else "FAIL"), "rotcyc_solidbody max|U-wxr|=%.3g" % worst)
        ok &= good
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()