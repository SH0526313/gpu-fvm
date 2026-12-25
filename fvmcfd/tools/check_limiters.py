#!/usr/bin/env python3
"""Convection limiter check (TVD deferred correction for div(phi,U)).

Runs a temporary copy of cases/bench3d_duct (30 transient steps) for the upwind
baseline and for each limiter selectable through fvSchemes `div(phi,U)`:
    Gauss vanLeer, Gauss limitedLinear 1, Gauss limitedLinear 0.5,
    Gauss limitedLinearV 1, Gauss Minmod, Gauss SuperBee, Gauss vanAlbada
Checks:
  * every run finishes and the final U field is finite and bounded
    (max|U| stays close to the inlet speed 1 m/s);
  * every limiter result differs from upwind (the scheme is actually active)
    but only by a physically reasonable amount;
  * different limiters give different results (Minmod vs vanLeer,
    limitedLinearV vs limitedLinear, limitedLinear 1 vs limitedLinear 0.5).

Limiter formula reference (OpenFOAM-12 limitFuncs, NVD/TVD, face value =
upwind + w_down*Phi(r)*(downwind - upwind)):
  vanLeer       Phi = (r + |r|)/(1 + |r|)
  limitedLinear Phi = min(max(2*r/k, 0), 1), k in [0,1]
  Minmod        Phi = max(min(r, 1), 0)
  SuperBee      Phi = max(min(2r, 1), min(r, 2), 0)
  vanAlbada     Phi = max(r,0)*(max(r,0)+1)/(max(r,0)^2+1)
  limitedLinearV uses NVDVTVDV: r from gradf = |dU|^2 and gradcf = dU . (d . gradU),
  while the scalar limited schemes on vectors limit magSqr(|U|^2) (NVDTVD + magSqr).

Usage: python tools/check_limiters.py [--exe build/fvmcfd.exe]
"""
import argparse, json, math, os, re, shutil, subprocess, sys, tempfile

BASE_CASE = os.path.join("cases", "bench3d_duct")
STEPS = 30
SCHEMES = [
    ("upwind", "Gauss upwind"),
    ("vanLeer", "Gauss vanLeer"),
    ("limitedLinear1", "Gauss limitedLinear 1"),
    ("limitedLinear05", "Gauss limitedLinear 0.5"),
    ("limitedLinearV1", "Gauss limitedLinearV 1"),
    ("Minmod", "Gauss Minmod"),
    ("SuperBee", "Gauss SuperBee"),
    ("vanAlbada", "Gauss vanAlbada"),
]


def read_u_field(path):
    s = open(path).read()
    i = s.find("internalField")
    seg = s[i:s.find("boundaryField", i)] if s.find("boundaryField", i) > i else s[i:]
    m = re.search(r"nonuniform\s+List<vector>\s+(\d+)\s*\(", seg)
    if m:
        n = int(m.group(1))
        end = seg.find(");", m.end())
        triples = re.findall(r"\(([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\)", seg[m.end():end])
        return [(float(a), float(b), float(c)) for a, b, c in triples[:n]]
    m = re.search(r"uniform\s+\(([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\)\s*;", seg)
    if m:
        return [(float(m.group(1)), float(m.group(2)), float(m.group(3)))]
    return None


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
    case = os.path.join(root, BASE_CASE)
    ok = True
    fields_by_name = {}
    with tempfile.TemporaryDirectory() as td:
        for name, scheme in SCHEMES:
            cd = os.path.join(td, "case_" + name)
            shutil.copytree(case, cd)
            fs = os.path.join(cd, "system", "fvSchemes")
            txt = open(fs).read()
            txt2, n = re.subn(r"div\(phi,U\)\s+[^;]+;", "div(phi,U) " + scheme + ";" , txt)
            if n != 1:
                print("FAIL limiters: could not patch div(phi,U) for", name)
                sys.exit(1)
            open(fs, "w").write(txt2)
            out = os.path.join(td, name + ".json")
            fd = os.path.join(td, "fields_" + name)
            r = subprocess.run([exe, "run", "--case", cd, "--steps", str(STEPS), "--out", out,
                                "--fields-dir", fd, "--quiet"], capture_output=True, text=True)
            if r.returncode != 0:
                print("FAIL", name, "exit", r.returncode, (r.stdout + r.stderr)[-400:])
                ok = False
                continue
            j = json.load(open(out))
            s = j.get("series", {})
            for key in ("res_p", "res_U"):
                a = s.get(key)
                if not a or len(a) != STEPS or not all(math.isfinite(x) for x in a):
                    print("FAIL", name, "series", key, "non-finite or missing")
                    ok = False
            tdir = last_time_dir(fd)
            U = read_u_field(os.path.join(tdir, "U")) if tdir else None
            if not U or not all(all(math.isfinite(v) for v in t) for t in U):
                print("FAIL", name, "final U field unreadable or non-finite")
                ok = False
                continue
            umax = max((vx * vx + vy * vy + vz * vz) ** 0.5 for vx, vy, vz in U)
            if not (0.0 < umax <= 1.5):
                print("FAIL", name, "final U not bounded: max|U| = %.4g" % umax)
                ok = False
            fields_by_name[name] = U
            print("ok   %-16s max|U|=%.4f  res_U[last]=%.3g" % (name, umax, s["res_U"][-1]))

        def mean_abs_diff(a, b):
            return sum(abs(x - y) for p, q in zip(a, b) for x, y in zip(p, q)) / (3.0 * len(a))

        if "upwind" in fields_by_name:
            base = fields_by_name["upwind"]
            for name, _ in SCHEMES:
                if name == "upwind" or name not in fields_by_name:
                    continue
                d = mean_abs_diff(fields_by_name[name], base)
                if not (1e-6 < d < 0.05):
                    print("FAIL", name, "difference vs upwind out of range: %.3g" % d)
                    ok = False
                else:
                    print("diff %-16s vs upwind: mean|dU| = %.3g" % (name, d))

        pair_checks = [("vanLeer", "Minmod"), ("limitedLinearV1", "limitedLinear1"),
                       ("limitedLinear1", "limitedLinear05")]
        for a, b in pair_checks:
            if a in fields_by_name and b in fields_by_name:
                d = mean_abs_diff(fields_by_name[a], fields_by_name[b])
                if d <= 1e-5:
                    print("FAIL", a, "vs", b, "indistinguishable: %.3g" % d)
                    ok = False
                else:
                    print("diff %-16s vs %-16s: mean|dU| = %.3g" % (a, b, d))

        if ok:
            print("PASS limiters: %d schemes finite/bounded, all differ from upwind" % len(SCHEMES))
        else:
            sys.exit(1)


if __name__ == "__main__":
    main()
