#!/usr/bin/env python3
"""Iterative (dynamic-style) AMR driver: run -> refine by field threshold -> run ...

Each cycle runs the solver on the current case for --steps steps writing fields into
--outdir/time_<k>/<t>, then refines that time directory by --field/--threshold into
--outdir/case_<k+1> and continues.

Usage:
  python tools/amr_drive.py --exe build/fvmcfd.exe --case cases/cavity_re100 --outdir <dir>
      [--cycles 2] [--steps 10] [--field p] [--threshold 0.01] [--levels 1]
"""
import argparse, glob, os, re, shutil, subprocess, sys

def n_cells(case):
    pm = os.path.join(case, "constant", "polyMesh", "owner")
    s = open(pm).read(); i = s.find("("); j = s.rfind(")")
    v = [int(x) for x in s[i+1:j].split()]
    return max(v) + 1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join("build", "fvmcfd.exe"))
    ap.add_argument("--case", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--cycles", type=int, default=2)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--field", default="p")
    ap.add_argument("--threshold", type=float, default=0.01)
    ap.add_argument("--levels", type=int, default=1)
    ap.add_argument("--uniform", action="store_true",
                    help="uniform refine every cycle (no field criterion)")
    args = ap.parse_args()
    exe = args.exe if os.path.isabs(args.exe) else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), args.exe)
    os.makedirs(args.outdir, exist_ok=True)
    cur = args.case
    counts = [n_cells(cur)]
    for cyc in range(args.cycles):
        fdir = os.path.join(args.outdir, "time_%d" % cyc)
        r = subprocess.run([exe, "run", "--case", cur, "--steps", str(args.steps),
                            "--out", os.path.join(args.outdir, "run_%d.json" % cyc),
                            "--fields-dir", fdir, "--quiet"], capture_output=True, text=True)
        if r.returncode != 0:
            print("FAIL amr_drive run cycle %d: %s" % (cyc, (r.stdout + r.stderr)[-500:])); sys.exit(1)
        tdir = sorted(glob.glob(os.path.join(fdir, "*")), key=lambda p: os.path.getmtime(p))[-1]
        tname = os.path.basename(tdir.rstrip("/\\"))
        nxt = os.path.join(args.outdir, "case_%d" % (cyc + 1))
        rcmd = [exe, "refine", "--case", fdir, "--time", tname, "--out-case", nxt,
                "--levels", str(args.levels)]
        if not args.uniform:
            rcmd += ["--field", args.field, "--threshold", str(args.threshold)]
        r = subprocess.run(rcmd, capture_output=True, text=True)
        if r.returncode != 0:
            print("FAIL amr_drive refine cycle %d: %s" % (cyc, (r.stdout + r.stderr)[-500:])); sys.exit(1)
        # the refined case carries the source time directory (tname); make it the new 0/
        src_t = os.path.join(nxt, tname)
        dst_t = os.path.join(nxt, "0")
        if os.path.isdir(src_t) and tname != "0":
            if os.path.isdir(dst_t):
                shutil.rmtree(dst_t)
            os.rename(src_t, dst_t)
        cur = nxt
        counts.append(n_cells(cur))
    # final run on the last refined case
    r = subprocess.run([exe, "run", "--case", cur, "--steps", str(args.steps),
                        "--out", os.path.join(args.outdir, "run_final.json"),
                        "--fields-dir", os.path.join(args.outdir, "time_final"), "--quiet"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print("FAIL amr_drive final run: %s" % (r.stdout + r.stderr)[-500:]); sys.exit(1)
    print("PASS amr_drive cycles=%d cells=%s" % (args.cycles, counts))
    sys.exit(0)

if __name__ == "__main__":
    main()
