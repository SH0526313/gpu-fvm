#!/usr/bin/env python3
"""Mesh deformation (affine stretch) sanity check.

Runs cases/cavity_deform (deformation amplitude 0.02, omega 2, direction x) for 20
steps and compares the final p with the plain cavity_re100 at the same step count:
the small amplitude stretch must keep the solution finite and close to the baseline
(ALE volume source keeps the pressure level right).

Usage: python tools/check_deform.py [--exe build/fvmcfd.exe]
"""
import argparse, glob, math, os, re, subprocess, sys, tempfile

def run(exe, case, steps, outdir):
    out = os.path.join(outdir, "res.json")
    fields = os.path.join(outdir, "fields")
    cmd = [exe, "run", "--case", case, "--steps", str(steps), "--out", out,
           "--fields-dir", fields, "--quiet"]
    r = subprocess.run(cmd, capture_output=True, text=True)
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
    with tempfile.TemporaryDirectory() as td:
        d1 = run(exe, os.path.join(root, "cases", "cavity_deform"), 20, os.path.join(td, "deform"))
        d2 = run(exe, os.path.join(root, "cases", "cavity_re100"), 20, os.path.join(td, "base"))
        p1 = last_p(d1); p2 = last_p(d2)
        if not p1 or not p2 or len(p1) != len(p2):
            print("FAIL deformation: field read failed"); sys.exit(1)
        finite = all(math.isfinite(x) for x in p1 + p2)
        md = max(abs(a - b) for a, b in zip(p1, p2))
        good = finite and md < 0.05
        print(("PASS" if good else "FAIL"), "cavity_deform 20 steps: finite=%s max|dp| vs base=%.4g" % (finite, md))
        ok = good

        # inverseDistance motion solver: movingWall displaced by the table
        d3 = run(exe, os.path.join(root, "cases", "invdist_cavity"), 20, os.path.join(td, "invdist"))
        p3 = last_p(d3)
        if not p3 or len(p3) != len(p2):
            print("FAIL invdist_cavity: field read failed"); sys.exit(1)
        finite3 = all(math.isfinite(x) for x in p3)
        md3 = max(abs(a - b) for a, b in zip(p3, p2))
        good3 = finite3 and md3 > 0.05
        print(("PASS" if good3 else "FAIL"), "invdist_cavity 20 steps: finite=%s max|dp| vs base=%.4g (motion active)" % (finite3, md3))

        # displacementLaplacian motion solver: laplacian(1, disp)=0 with Dirichlet moving patch
        d4 = run(exe, os.path.join(root, "cases", "dlap_cavity"), 20, os.path.join(td, "dlap"))
        p4 = last_p(d4)
        if not p4 or len(p4) != len(p2):
            print("FAIL dlap_cavity: field read failed"); sys.exit(1)
        finite4 = all(math.isfinite(x) for x in p4)
        md4 = max(abs(a - b) for a, b in zip(p4, p2))
        good4 = finite4 and md4 > 0.01
        print(("PASS" if good4 else "FAIL"), "dlap_cavity 20 steps: finite=%s max|dp| vs base=%.4g (motion active)" % (finite4, md4))

        # displacementLaplacian with freePatches (Neumann / zeroGradient displacement BC)
        import shutil
        fcase = os.path.join(td, "dlap_free")
        shutil.copytree(os.path.join(root, "cases", "dlap_cavity"), fcase)
        dmd = os.path.join(fcase, "constant", "dynamicMeshDict")
        txt = open(dmd).read()
        txt = txt.replace("displacement table ((0 (0 0 0)) (0.1 (0 0.02 0)));",
                          "displacement table ((0 (0 0 0)) (0.1 (0 0.02 0)));\n    freePatches ( fixedWalls );")
        open(dmd, "w").write(txt)
        d5 = run(exe, fcase, 20, os.path.join(td, "dlapfree"))
        p5 = last_p(d5)
        if not p5 or len(p5) != len(p2):
            print("FAIL dlap_free: field read failed"); sys.exit(1)
        finite5 = all(math.isfinite(x) for x in p5)
        md5 = max(abs(a - b) for a, b in zip(p5, p4))
        good5 = finite5 and md5 > 0.02
        print(("PASS" if good5 else "FAIL"), "dlap_cavity freePatches (Neumann) 20 steps: finite=%s max|dp| vs dlap fixed=%.4g" % (finite5, md5))
        # displacementLaplacian with per-patch displacement tables (patchTables)
        tcase = os.path.join(td, "dlap_ptab")
        shutil.copytree(os.path.join(root, "cases", "dlap_cavity"), tcase)
        dmd2 = os.path.join(tcase, "constant", "dynamicMeshDict")
        txt2 = open(dmd2).read()
        txt2 = txt2.replace("movingPatches ( movingWall );", "movingPatches ( movingWall fixedWalls );")
        txt2 = txt2.replace("displacement table ((0 (0 0 0)) (0.1 (0 0.02 0)));",
                            "displacement table ((0 (0 0 0)) (0.1 (0 0.02 0)));\n    patchTables\n    {\n        fixedWalls { table ((0 (0 0 0)) (0.1 (0.01 0 0))); }\n    }")
        open(dmd2, "w").write(txt2)
        d6 = run(exe, tcase, 20, os.path.join(td, "dlapptab"))
        p6 = last_p(d6)
        if not p6 or len(p6) != len(p2):
            print("FAIL dlap_ptab: field read failed"); sys.exit(1)
        finite6 = all(math.isfinite(x) for x in p6)
        md6 = max(abs(a - b) for a, b in zip(p6, p4))
        good6 = finite6 and md6 > 0.01
        print(("PASS" if good6 else "FAIL"), "dlap_cavity per-patch tables 20 steps: finite=%s max|dp| vs dlap shared=%.4g" % (finite6, md6))
        # compressible (ideal-gas thermo + T) transient with affine mesh deformation
        d7 = run(exe, os.path.join(root, "cases", "cavity_deform_comp"), 20, os.path.join(td, "compdef"))
        p7 = last_p(d7)
        if not p7:
            print("FAIL cavity_deform_comp: field read failed"); sys.exit(1)
        finite7 = all(math.isfinite(x) for x in p7)
        good7 = finite7 and abs(max(p7)) < 20.0
        print(("PASS" if good7 else "FAIL"), "cavity_deform_comp 20 steps (comp_+deformation): finite=%s p in [%.3g, %.3g]"
              % (finite7, min(p7), max(p7)))
        sys.exit(0 if (ok and good3 and good4 and good5 and good6 and good7) else 1)

if __name__ == "__main__":
    main()
