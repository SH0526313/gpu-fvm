#!/usr/bin/env python3
"""Spalart-Allmaras (one-equation RANS, OpenFOAM-12 SpalartAllmaras) smoke check.

Runs cases/bench3d_duct_sa (bench3d_duct mesh, 0/nuTilda, 0/nut with
nutLowReWallFunction, RAS SpalartAllmaras in constant/momentumTransport,
steady SIMPLE) for 50 iterations, writes the final fields, and checks:
  * the solver reports turbulence == SpalartAllmaras;
  * every residual series is finite and the nuTilda-equation residual (reported
    as res_k, the turbulence-scalar residual slot) drops by at least two orders;
  * the final nuTilda and nut fields are finite, non-negative and bounded
    (near the inlet/initial scale of the case: nuTilda0 = 3e-5, nu = 1e-5);
  * nut = fv1*nuTilda with 0 <= fv1 < 1, so nut <= nuTilda everywhere.

Usage: python tools/check_sa.py [--exe build/fvmcfd.exe]
"""
import argparse, json, math, os, re, subprocess, sys, tempfile

CASE = os.path.join("cases", "bench3d_duct_sa")
STEPS = 50
NU_TILDA_0 = 3e-5


def read_scalar_field(path):
    s = open(path).read()
    i = s.find("internalField")
    j = s.find("boundaryField")
    seg = s[i:j if j > i else len(s)]
    m = re.search(r"uniform\s+([-+0-9.eE]+)\s*;", seg)
    if m:
        n = None
        return [float(m.group(1))], n
    m = re.search(r"nonuniform\s+List<scalar>\s+(\d+)\s*\(", seg)
    if not m:
        return None, None
    n = int(m.group(1))
    st = i + m.end()
    end = s.find(");", st)
    vals = [float(x) for x in s[st:end].split()]
    return (vals[:n] if len(vals) >= n else None), n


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
        out = os.path.join(td, "sa.json")
        fields = os.path.join(td, "fields")
        r = subprocess.run([exe, "run", "--case", case, "--steps", str(STEPS), "--out", out,
                            "--fields-dir", fields, "--quiet"], capture_output=True, text=True)
        if r.returncode != 0:
            print("FAIL SpalartAllmaras run:", (r.stdout + r.stderr)[-600:])
            sys.exit(1)
        j = json.load(open(out))
        meta = j.get("meta", {})
        s = j.get("series", {})
        if meta.get("turbulence") != "SpalartAllmaras":
            print("FAIL SpalartAllmaras: meta turbulence =", meta.get("turbulence"))
            ok = False
        for k in ("res_p", "res_U", "res_k"):
            a = s.get(k)
            if not a or len(a) != STEPS:
                print("FAIL SpalartAllmaras: series %s missing or wrong length" % k)
                ok = False
                continue
            if not all(math.isfinite(x) for x in a):
                print("FAIL SpalartAllmaras: series %s has non-finite values" % k)
                ok = False
        if ok:
            rn0, rn1 = s["res_k"][0], s["res_k"][-1]
            if not (rn0 > 0.0 and rn1 < 1e-2 * rn0):
                print("FAIL SpalartAllmaras: nuTilda residual did not drop (%.3g -> %.3g)" % (rn0, rn1))
                ok = False

        tdir = last_time_dir(fields)
        if tdir is None:
            print("FAIL SpalartAllmaras: no time directory written")
            sys.exit(1)
        stats = {}
        vals = {}
        for name in ("nuTilda", "nut"):
            v, _ = read_scalar_field(os.path.join(tdir, name))
            if not v:
                print("FAIL SpalartAllmaras: field %s not readable" % name)
                ok = False
                continue
            if not all(math.isfinite(x) for x in v):
                print("FAIL SpalartAllmaras: field %s has non-finite values" % name)
                ok = False
                continue
            stats[name] = (min(v), max(v))
            vals[name] = v
            if min(v) < 0.0:
                print("FAIL SpalartAllmaras: field %s negative (min %.3g)" % (name, min(v)))
                ok = False
        if ok:
            nmn, nmx = stats["nuTilda"]
            vmn, vmx = stats["nut"]
            if not (nmx < 1e-3 and vmx < 1e-4):
                print("FAIL SpalartAllmaras: fields not bounded", stats)
                ok = False
            if any(n > t * (1.0 + 1e-4) + 1e-12 for n, t in zip(vals["nut"], vals["nuTilda"])):
                print("FAIL SpalartAllmaras: nut exceeds nuTilda (fv1 must stay < 1)")
                ok = False
            if not (0.0 < nmx and nmx >= 0.5 * NU_TILDA_0):
                print("FAIL SpalartAllmaras: nuTilda collapsed or exploded", stats)
                ok = False
        if ok:
            print("PASS SpalartAllmaras 50 steps: res_nuTilda %.3g->%.3g | nuTilda [%.3g,%.3g] nut [%.3g,%.3g]"
                  % (s["res_k"][0], s["res_k"][-1],
                     stats["nuTilda"][0], stats["nuTilda"][1], stats["nut"][0], stats["nut"][1]))
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
