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
        # selective box refinement: lower-left quadrant of the unit cavity (256 of 1024 cells)
        sout = os.path.join(td, "sel")
        r3 = subprocess.run([exe, "refine", "--case", case, "--out-case", sout,
                             "--box", "0", "0.5", "0", "0.5", "-1", "1"], capture_output=True, text=True)
        ok_sel = False; nsel = 0; sel_vols = []
        if r3.returncode == 0:
            pm2 = os.path.join(sout, "constant", "polyMesh")
            own2 = [int(x) for x in read_list(os.path.join(pm2, "owner")).split()]
            nb2 = [int(x) for x in read_list(os.path.join(pm2, "neighbour")).split()]
            faces2 = re.findall(r"(\d+)\(([^)]*)\)", read_list(os.path.join(pm2, "faces")))
            pts2 = [tuple(map(float, m.groups())) for m in re.finditer(
                r"\(([-0-9.eE]+) ([-0-9.eE]+) ([-0-9.eE]+)\)", read_list(os.path.join(pm2, "points")))]
            nsel = max(own2) + 1
            vol2 = collections.defaultdict(float)
            for f, (nvs, vs) in enumerate(faces2):
                vs = [int(v) for v in vs.split()]
                c = [sum(pts2[v][k] for v in vs) / len(vs) for k in range(3)]
                sf = [0.0, 0.0, 0.0]
                for m in range(len(vs)):
                    a_ = pts2[vs[m]]; b_ = pts2[vs[(m + 1) % len(vs)]]
                    u = [a_[k] - c[k] for k in range(3)]; w = [b_[k] - c[k] for k in range(3)]
                    cr = (u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0])
                    for k in range(3): sf[k] += cr[k] * 0.5
                v2 = sum(c[k] * sf[k] for k in range(3)) / 3.0
                vol2[own2[f]] += v2
                if f < len(nb2): vol2[nb2[f]] -= v2
            sv = list(vol2.values())
            sel_vols = [min(sv), max(sv)]
            r4 = subprocess.run([exe, "run", "--case", sout, "--steps", "5",
                                 "--out", os.path.join(td, "sel.json"), "--quiet"],
                                capture_output=True, text=True)
            ok_sel = (nsel == 2816 and min(sv) > 0 and len(set(round(x, 12) for x in sv)) == 2 and r4.returncode == 0)
        print(("PASS" if (ok_vol and ran) else "FAIL"),
              "amr uniform cavity_re100 refine x1: nCells=%d vol[%.3g, %.3g] positive=%s solver_ran=%s"
              % (nC, vmin, vmax, vmin > 0, ran))
        print(("PASS" if ok_sel else "FAIL"),
              "amr selective box cavity (0..0.5)^2: nCells=%d (expect 2816) vol[%.3g, %.3g] sizes=2 solver_ran"
              % (nsel, sel_vols[0] if sel_vols else 0, sel_vols[1] if sel_vols else 0))
        # multi-level box (levels=2): box cells refined twice (cavity 1024 -> 17152)
        mlout = os.path.join(td, "sel2")
        r5 = subprocess.run([exe, "refine", "--case", case, "--out-case", mlout,
                             "--box", "0", "0.5", "0", "0.5", "-1", "1", "--levels", "2"],
                            capture_output=True, text=True)
        ok_ml = False; nml = 0
        if r5.returncode == 0:
            pm3 = os.path.join(mlout, "constant", "polyMesh")
            own3 = [int(x) for x in read_list(os.path.join(pm3, "owner")).split()]
            nml = max(own3) + 1
            r6 = subprocess.run([exe, "run", "--case", mlout, "--steps", "3",
                                 "--out", os.path.join(td, "ml.json"), "--quiet"],
                                capture_output=True, text=True)
            ok_ml = (nml == 17152 and r6.returncode == 0)
        print(("PASS" if ok_ml else "FAIL"),
              "amr multi-level box cavity levels=2: nCells=%d (expect 17152) solver_ran" % nml)
        # refine from a solver-written time directory (nonuniform boundaryField values)
        fdir = os.path.join(td, "time_0")
        r7 = subprocess.run([exe, "run", "--case", case, "--steps", "5",
                             "--out", os.path.join(td, "t0.json"), "--fields-dir", fdir, "--quiet"],
                            capture_output=True, text=True)
        ok_tf = False; ntf = 0
        if r7.returncode == 0:
            tdirs = [d for d in os.listdir(fdir) if re.match(r"^[0-9.eE+-]+$", d)]
            if tdirs:
                tname = sorted(tdirs, key=lambda d: float(d))[-1]
                tcout = os.path.join(td, "tc")
                r8 = subprocess.run([exe, "refine", "--case", fdir, "--time", tname,
                                     "--out-case", tcout], capture_output=True, text=True)
                if r8.returncode == 0:
                    own4 = [int(x) for x in read_list(os.path.join(tcout, "constant", "polyMesh", "owner")).split()]
                    ntf = max(own4) + 1
                    src_t = os.path.join(tcout, tname); dst_t = os.path.join(tcout, "0")
                    if os.path.isdir(src_t) and os.path.isdir(dst_t): shutil.rmtree(dst_t)
                    if os.path.isdir(src_t) and not os.path.isdir(dst_t): os.rename(src_t, dst_t)
                    r9 = subprocess.run([exe, "run", "--case", tcout, "--steps", "3",
                                         "--out", os.path.join(td, "tc.json"), "--quiet"],
                                        capture_output=True, text=True)
                    ok_tf = (ntf == 8192 and r9.returncode == 0)
        print(("PASS" if ok_tf else "FAIL"),
              "amr refine from solver-written time dir (nonuniform BC values): nCells=%d (expect 8192) solver_ran" % ntf)
        # multi-cycle selective driver (2 cycles, field p threshold): cells grow each cycle
        ok_mc = False
        mdir = os.path.join(td, "amrdrive")
        rmc = subprocess.run([sys.executable, os.path.join(root, "tools", "amr_drive.py"), "--exe", exe,
                              "--case", os.path.join(root, "cases", "cavity_re100"), "--outdir", mdir,
                              "--cycles", "2", "--steps", "5", "--field", "p", "--threshold", "0.01"],
                             capture_output=True, text=True)
        mm = re.search(r"cells=\[([0-9, ]+)\]", rmc.stdout or "")
        if rmc.returncode == 0 and mm:
            cc = [int(x) for x in mm.group(1).split(",")]
            ok_mc = len(cc) == 3 and cc[0] < cc[1] < cc[2]
        print(("PASS" if ok_mc else "FAIL"), "amr multi-cycle selective driver cycles=2 (cells grow) %s" % (mm.group(0) if mm else ""))
        # multi-cycle selective driver, 3 rounds: cells grow and the mesh still checks clean
        ok_mc3 = False; mm3 = None
        m3dir = os.path.join(td, "amrdrive3")
        rmc3 = subprocess.run([sys.executable, os.path.join(root, "tools", "amr_drive.py"), "--exe", exe,
                               "--case", os.path.join(root, "cases", "cavity_re100"), "--outdir", m3dir,
                               "--cycles", "3", "--steps", "5", "--field", "p", "--threshold", "0.01"],
                              capture_output=True, text=True)
        mm3 = re.search(r"cells=\[([0-9, ]+)\]", rmc3.stdout or "")
        if rmc3.returncode == 0 and mm3:
            c3 = [int(x) for x in mm3.group(1).split(",")]
            rchk = subprocess.run([exe, "checkmesh", "--case", os.path.join(m3dir, "case_3")],
                                  capture_output=True, text=True)
            out3 = (rchk.stdout or "") + (rchk.stderr or "")
            mneg = re.search(r"negative\s+(\d+)", out3)
            mdup = re.search(r"duplicateFaces\s+(\d+)", out3)
            ok_mc3 = (len(c3) == 4 and all(c3[i] < c3[i + 1] for i in range(3))
                      and rchk.returncode == 0
                      and (mneg is None or int(mneg.group(1)) == 0)
                      and (mdup is None or int(mdup.group(1)) == 0))
        print(("PASS" if ok_mc3 else "FAIL"),
              "amr multi-cycle selective driver cycles=3 checkmesh rc=0 negVol=0 duplicateFaces=0 cells grow %s"
              % (mm3.group(0) if mm3 else ""))
        sys.exit(0 if (ok_vol and ran and ok_sel and ok_ml and ok_tf and ok_mc and ok_mc3) else 1)

if __name__ == "__main__":
    main()
