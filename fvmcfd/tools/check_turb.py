#!/usr/bin/env python3
"""k-epsilon (standard, OpenFOAM-12 kEpsilon) smoke check.

Runs cases/bench3d_duct_ke (the bench3d_duct mesh with k/epsilon/nut fields, RAS
kEpsilon in constant/momentumTransport, steady SIMPLE) for 50 iterations, writes
the final fields, and checks:
  * the solver reports turbulence == kEpsilon;
  * every residual series is finite and the k and epsilon equation residuals drop
    by at least two orders of magnitude;
  * the final k, epsilon and nut internal fields are finite, strictly positive
    and bounded (k/epsilon/nut stay in the physical range of the case).

Usage: python tools/check_turb.py [--exe build/fvmcfd.exe]
"""
import argparse, glob, json, math, os, re, subprocess, sys, tempfile

CASE = os.path.join("cases", "bench3d_duct_ke")
STEPS = 50


def read_scalar_field(path):
    s = open(path).read()
    i = s.find("internalField")
    j = s.find("boundaryField")
    seg = s[i:j if j > i else len(s)]
    m = re.search(r"uniform\s+([-+0-9.eE]+)\s*;", seg)
    if m:
        return [float(m.group(1))]
    m = re.search(r"nonuniform\s+List<scalar>\s+(\d+)\s*\(", seg)
    if not m:
        return None
    n = int(m.group(1))
    st = i + m.end()
    end = s.find(");", st)
    vals = [float(x) for x in s[st:end].split()]
    return vals[:n] if len(vals) >= n else None


def last_time_dir(fields_dir):
    dirs = [d for d in os.listdir(fields_dir) if re.match(r"^[0-9.]+$", d)]
    if not dirs:
        return None
    dirs.sort(key=float)
    return os.path.join(fields_dir, dirs[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join("build", "fvmcfd.exe"))
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    exe = args.exe if os.path.isabs(args.exe) else os.path.join(root, args.exe)
    case = os.path.join(root, CASE)
    ok = True

    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "ke.json")
        fields = os.path.join(td, "fields")
        r = subprocess.run([exe, "run", "--case", case, "--steps", str(STEPS), "--out", out,
                            "--fields-dir", fields, "--quiet"], capture_output=True, text=True)
        if r.returncode != 0:
            print("FAIL kEpsilon run:", (r.stdout + r.stderr)[-600:])
            sys.exit(1)
        j = json.load(open(out))
        meta = j.get("meta", {})
        s = j.get("series", {})
        if meta.get("turbulence") != "kEpsilon":
            print("FAIL kEpsilon: meta turbulence =", meta.get("turbulence"))
            ok = False
        keys = ["res_p", "res_U", "res_k", "res_epsilon"]
        for k in keys:
            a = s.get(k)
            if not a or len(a) != STEPS:
                print("FAIL kEpsilon: series %s missing or wrong length" % k)
                ok = False
                continue
            if not all(math.isfinite(x) for x in a):
                print("FAIL kEpsilon: series %s has non-finite values" % k)
                ok = False
        if ok:
            rk0, rk1 = s["res_k"][0], s["res_k"][-1]
            re0, re1 = s["res_epsilon"][0], s["res_epsilon"][-1]
            if not (rk1 < 1e-2 * rk0):
                print("FAIL kEpsilon: k residual did not drop (%.3g -> %.3g)" % (rk0, rk1))
                ok = False
            if not (re1 < 1e-2 * re0):
                print("FAIL kEpsilon: epsilon residual did not drop (%.3g -> %.3g)" % (re0, re1))
                ok = False

        tdir = last_time_dir(fields)
        if tdir is None:
            print("FAIL kEpsilon: no time directory written")
            sys.exit(1)
        stats = {}
        for name in ["k", "epsilon", "nut"]:
            v = read_scalar_field(os.path.join(tdir, name))
            if not v:
                print("FAIL kEpsilon: field %s not readable" % name)
                ok = False
                continue
            if not all(math.isfinite(x) for x in v):
                print("FAIL kEpsilon: field %s has non-finite values" % name)
                ok = False
                continue
            stats[name] = (min(v), max(v))
            if min(v) <= 0.0:
                print("FAIL kEpsilon: field %s not strictly positive (min %.3g)" % (name, min(v)))
                ok = False
        if ok:
            kmn, kmx = stats["k"]
            emn, emx = stats["epsilon"]
            nmn, nmx = stats["nut"]
            # bounded: stay near the inlet/initial scale of the case (k0=3.75e-3, eps0=2.63e-3)
            if not (kmx < 0.1 and emx < 0.1 and nmx < 0.1):
                print("FAIL kEpsilon: fields not bounded", stats)
                ok = False
            print("PASS kEpsilon 50 steps: res_k %.3g->%.3g res_eps %.3g->%.3g | k [%.3g,%.3g] eps [%.3g,%.3g] nut [%.3g,%.3g]"
                  % (s["res_k"][0], s["res_k"][-1], s["res_epsilon"][0], s["res_epsilon"][-1],
                     kmn, kmx, emn, emx, nmn, nmx))
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
