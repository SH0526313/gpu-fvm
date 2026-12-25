#!/usr/bin/env python3
"""Transonic pressure-term sanity check.

Runs cases/comp_duct (compressible duct) 30 steps twice: as-is (no transonic) and with
`transonic yes;` injected into the PIMPLE block of a temporary copy of fvSolution.
The pressure field must stay finite and close to the non-transonic run at this low
Mach number (the transonic div(phid,p) term vanishes in the incompressible limit).

Usage: python tools/check_transonic.py [--exe build/fvmcfd.exe]
"""
import argparse, glob, math, os, re, shutil, subprocess, sys, tempfile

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

        # curved-wall gentle nozzle, 100 steps transonic: benchmark against OpenFOAM-12 isothermalFluid
        # reference (same mesh/BC; OF12 step100: max|U|=23.70, p_gauge in [-42.8, 396.6])
        ncase = os.path.join(root, "cases", "nozzle_gentle")
        nf = run(exe, ncase, 100, os.path.join(td, "nozzle"))
        pn = last_p(nf)
        ufile = sorted(glob.glob(os.path.join(nf, "*", "U")))[-1]
        su = open(ufile).read()
        i2 = su.find("internalField"); j2 = su.find("boundaryField")
        nums = re.findall(r"\(([-0-9.eE]+) ([-0-9.eE]+) ([-0-9.eE]+)\)", su[i2:j2])
        um = [(float(t[0]) ** 2 + float(t[1]) ** 2) ** 0.5 for t in nums]
        if not pn or not um:
            print("FAIL nozzle_gentle: field read failed"); sys.exit(1)
        finite = all(math.isfinite(x) for x in pn) and all(math.isfinite(x) for x in um)
        pmin, pmax, umax = min(pn), max(pn), max(um)
        goodn = finite and 20.0 < umax < 28.0 and -60.0 < pmin < -30.0 and 380.0 < pmax < 415.0
        print(("PASS" if goodn else "FAIL"),
              "nozzle_gentle 100 steps transonic: finite=%s max|U|=%.3f (OF12 23.70) p_gauge=[%.2f, %.2f] (OF12 [-42.8, 396.6])"
              % (finite, umax, pmin, pmax))
        # hot transonic nozzle (U=50, p 50k/-20k): supersonic branch; OF12 reference (vanAlbada)
        # reaches M=1.92, our upwind div(phid,p) reaches M~1.6 at dt=2e-4 (CFL limit on dt=1e-3)
        hcase = os.path.join(root, "cases", "nozzle_hot")
        hf = run(exe, hcase, 300, os.path.join(td, "hot"))
        ph = last_p(hf)
        ufile2 = sorted(glob.glob(os.path.join(hf, "*", "U")))[-1]
        su2 = open(ufile2).read()
        k2 = su2.find("internalField"); l2 = su2.find("boundaryField")
        nums2 = re.findall(r"\(([-0-9.eE]+) ([-0-9.eE]+) ([-0-9.eE]+)\)", su2[k2:l2])
        um2 = [(float(t[0]) ** 2 + float(t[1]) ** 2) ** 0.5 for t in nums2]
        tfile2 = sorted(glob.glob(os.path.join(hf, "*", "T")))[-1]
        st2 = open(tfile2).read()
        j2 = st2.find("internalField"); k2b = st2.find("boundaryField")
        seg2 = st2[j2:k2b]
        lp2 = seg2.find("("); rp2 = seg2.rfind(")")
        tr2 = [float(x) for x in seg2[lp2 + 1:rp2].split()]
        # local Mach with gamma=1.1111, R=100 (energy-equation fluid reference: OF12 1.97)
        m2 = max(u / math.sqrt(1.1111 * 100.0 * t) for u, t in zip(um2, tr2)) if um2 else 0.0
        finite2 = all(math.isfinite(x) for x in ph + tr2) and all(math.isfinite(x) for x in um2)
        goodh = finite2 and 1.90 < m2 < 2.05 and min(tr2) < 900.0
        print(("PASS" if goodh else "FAIL"),
              "nozzle_hot 300 steps transonic+energy: finite=%s max_M(local,gamma=1.111)=%.3f Tmin=%.1f (OF12 fluid ref 1.97, Tmin 794)"
              % (finite2, m2, min(tr2)))
        sys.exit(0 if (good and goodn and goodh) else 1)

if __name__ == "__main__":
    main()
