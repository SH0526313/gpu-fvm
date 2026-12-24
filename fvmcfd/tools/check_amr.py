#!/usr/bin/env python3
"""Static AMR check: uniform 2x refine of an all-hex mesh (fvmcfd refine).

Verifies that the refined case has 8x cells, all positive and equal-sized cell volumes
(when the source mesh is uniform), and the solver runs on it.
Usage: python tools/check_amr.py [--exe build/fvmcfd.exe]
"""
import argparse, collections, glob, math, os, re, shutil, subprocess, sys, tempfile

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exe", default=os.path.join("build", "fvmcfd.exe"))
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
    exe = args.exe if os.path.isabs(args.exe) else os.path.join(root, args.exe)
    case = os.path.join(root, "cases", "cavity_re100")
    if not os.path.exists(case):
        print("FAIL amr: case missing", case); sys.exit(1)
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "refined")
        r = subprocess.run([exe, "refine", "--case", case, "--out-case", out, "--levels", "1"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print("FAIL amr refine:", (r.stdout + r.stderr)[-600:]); sys.exit(1)
        pm = os.path.join(out, "constant", "polyMesh")
        def read_list(path):
            s = open(path).read(); i = s.find("("); j = s.rfind(")")
            return s[i+1:j]
        own = [int(x) for x in read_list(os.path.join(pm, "owner")).split()]
        nb = [int(x) for x in read_list(os.path.join(pm, "neighbour")).split()]
        faces = re.findall(r"(\d+)\(([^)]*)\)", read_list(os.path.join(pm, "faces")))
        pts = [tuple(map(float, m.groups())) for m in re.finditer(
            r"\(([-0-9.eE]+) ([-0-9.eE]+) ([-0-9.eE]+)\)", read_list(os.path.join(pm, "points")))]
        nC = max(own) + 1; nInt = len(nb)
        if nC != 8192:
            print("FAIL amr: nCells=%d (expected 8192 = 8x1024)" % nC); sys.exit(1)
        # cell volumes from face-pyramid formula
        vol = collections.defaultdict(float)
        for f, (nvs, vs) in enumerate(faces):
            vs = [int(v) for v in vs.split()]
            c = [sum(pts[v][k] for v in vs) / len(vs) for k in range(3)]
            sf = [0.0, 0.0, 0.0]
            for m in range(len(vs)):
                a = pts[vs[m]]; b = pts[vs[(m + 1) % len(vs)]]
                u = [a[k] - c[k] for k in range(3)]; w = [b[k] - c[k] for k in range(3)]
                cr = (u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0])
                for k in range(3): sf[k] += cr[k] * 0.5
            v = sum(c[k] * sf[k] for k in range(3)) / 3.0
            vol[own[f]] += v
            if f < nInt: vol[nb[f]] -= v
        vals = list(vol.values())
        vmin, vmax = min(vals), max(vals)
        ok_vol = vmin > 0 and vmax / vmin < 1.001
        # solver must run on the refined case
        res = os.path.join(td, "res.json")
        r2 = subprocess.run([exe, "run", "--case", out, "--steps", "5", "--out", res, "--quiet"],
                            capture_output=True, text=True)
        ran = (r2.returncode == 0)
        print(("PASS" if (ok_vol and ran) else "FAIL"),
              "amr resolve cavity_re100 refine x1: nCells=%d vol[%.3g, %.3g] positive=%s solver_ran=%s"
              % (nC, vmin, vmax, vmin > 0, ran))
        sys.exit(0 if (ok_vol and ran) else 1)

if __name__ == "__main__":
    main()
