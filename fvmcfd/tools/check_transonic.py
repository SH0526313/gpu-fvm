#!/usr/bin/env python3
"""Transonic pressure-term sanity check.

Runs cases/comp_duct (compressible duct) 30 steps twice: as-is (no transonic) and with
`transonic yes;` injected into the PIMPLE block of a temporary copy of fvSolution.
The pressure field must stay finite and close to the non-transonic run at this low
Mach number (the transonic div(phid,p) term vanishes in the incompressible limit).

Usage: python tools/check_transonic.py [--exe build/fvmcfd.exe]
"""
import argparse, glob, os, re, shutil, subprocess, sys, tempfile

def run(exe, case, steps, outdir):
    out = os.path.join(outdir, "res.json")
    fields = os.path.join(outdir, "fields")
    r = subprocess.run([exe, "run", "--case", case, "--steps", str(steps), "--out", out,
                        "--fields-dir", fields, "--quiet"], capture_output=True, text=True)
    if r.returncode != 0:
        print("FAIL run", case, (r.stdout + r.stderr)[-600:]); sys.exit(1)
    return fields

def last_p(fields_dir):
    s = open(sorted(glob.glob(os.path.join(fields_dir, "*", "p")))[-1]).read()
    i = s.find("internalField"); j = s.find("boundaryField")
    m = re.search(r"\(([^)]*)\)", s[i:j])
    return [float(x) for x in m.group(1).split()] if m else None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exe", default=os.path.join("build", "fvmcfd.exe"))
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
    exe = args.exe if os.path.isabs(args.exe) else os.path.join(root, args.exe)
    case = os.path.join(root, "cases", "comp_duct")
    with tempfile.TemporaryDirectory() as td:
        base = run(exe, case, 30, os.path.join(td, "base"))
        tcase = os.path.join(td, "case_trans")
        shutil.copytree(case, tcase)
        sol = os.path.join(tcase, "system", "fvSolution")
        txt = open(sol).read()
        txt = txt.replace("pRefCell 0;", "pRefCell 0;\n    transonic yes;")
        open(sol, "w").write(txt)
        trans = run(exe, tcase, 30, os.path.join(td, "trans"))
        a = last_p(base); b = last_p(trans)
        if not a or not b or len(a) != len(b):
            print("FAIL transonic: field read failed"); sys.exit(1)
        md = max(abs(x - y) for x, y in zip(a, b))
        good = md < 0.01
        print(("PASS" if good else "FAIL"), "transonic comp_duct 30 steps: max|dp| vs non-transonic = %.4g" % md)
        sys.exit(0 if good else 1)

if __name__ == "__main__":
    main()
