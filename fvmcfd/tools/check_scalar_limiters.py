#!/usr/bin/env python3
"""Scalar convection limiter check (TVD deferred correction for div(phi,k)).

Runs a temporary copy of cases/bench3d_duct_ke (kEpsilon, steady SIMPLE, 50
iterations) for an upwind baseline and for several schemes selectable through
fvSchemes `div(phi,k)`:
    Gauss vanLeer, Gauss limitedLinear 1, Gauss limitedLinear 0.5,
    Gauss Minmod, Gauss SuperBee, Gauss vanAlbada
Checks:
  * every run finishes, all residual series are finite, and the final k field
    is finite, positive and bounded (max|k| stays near the inlet scale);
  * every limiter result differs from upwind (the scheme is actually active on
    the scalar transport) but only by a physically reasonable amount;
  * different limiters give different results (Minmod vs vanLeer,
    limitedLinear 1 vs limitedLinear 0.5).

The scalar limiter uses the same NVD/TVD face limiter as the momentum path:
face = upwind + w_down*Phi(r)*(downwind - upwind), with
  r = 2*(d . grad(k)) / (k_N - k_P) - 1 (OpenFOAM NVDTVD form),
  vanLeer       Phi = (r + |r|)/(1 + |r|)
  limitedLinear Phi = min(max(2*r/k, 0), 1), k in [0,1]
  Minmod        Phi = max(min(r, 1), 0)
  SuperBee      Phi = max(min(2r, 1), min(r, 2), 0)
  vanAlbada     Phi = max(r,0)*(max(r,0)+1)/(max(r,0)^2+1)

Usage: python tools/check_scalar_limiters.py [--exe build/fvmcfd.exe]
"""
import argparse, json, math, os, re, shutil, subprocess, sys, tempfile

BASE_CASE = os.path.join("cases", "bench3d_duct_ke")
STEPS = 50
SCHEMES = [
    ("upwind", "Gauss upwind"),
    ("vanLeer", "Gauss vanLeer"),
    ("limitedLinear1", "Gauss limitedLinear 1"),
    ("limitedLinear05", "Gauss limitedLinear 0.5"),
    ("Minmod", "Gauss Minmod"),
    ("SuperBee", "Gauss SuperBee"),
    ("vanAlbada", "Gauss vanAlbada"),
]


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
    case = os.path.join(root, BASE_CASE)
    ok = True
    fields_by_name = {}
    with tempfile.TemporaryDirectory() as td:
        for name, scheme in SCHEMES:
            cd = os.path.join(td, "case_" + name)
            shutil.copytree(case, cd)
            fs = os.path.join(cd, "system", "fvSchemes")
            txt = open(fs).read()
            txt2, n = re.subn(r"div\(phi,k\)\s+[^;]+;", "div(phi,k) " + scheme + ";", txt)
            if n != 1:
                print("FAIL scalar limiters: could not patch div(phi,k) for", name)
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
            for key in ("res_p", "res_U", "res_k", "res_epsilon"):
                a = s.get(key)
                if not a or len(a) != STEPS or not all(math.isfinite(x) for x in a):
                    print("FAIL", name, "series", key, "non-finite or missing")
                    ok = False
            tdir = last_time_dir(fd)
            kf = read_scalar_field(os.path.join(tdir, "k")) if tdir else None
            if not kf or not all(math.isfinite(v) for v in kf):
                print("FAIL", name, "final k field unreadable or non-finite")
                ok = False
                continue
            kmax, kmin = max(kf), min(kf)
            if not (0.0 < kmin and kmax <= 0.1):
                print("FAIL", name, "final k not bounded: k in [%.4g, %.4g]" % (kmin, kmax))
                ok = False
            fields_by_name[name] = kf
            print("ok   %-16s k in [%.4g, %.4g]  res_k[last]=%.3g" % (name, kmin, kmax, s["res_k"][-1]))

        def mean_rel_diff(a, b):
            return sum(abs(x - y) for x, y in zip(a, b)) / (sum(abs(y) for y in b) + 1e-300)

        if "upwind" in fields_by_name:
            base = fields_by_name["upwind"]
            for name, _ in SCHEMES:
                if name == "upwind" or name not in fields_by_name:
                    continue
                d = mean_rel_diff(fields_by_name[name], base)
                if not (1e-5 < d < 0.2):
                    print("FAIL", name, "difference vs upwind out of range: %.3g" % d)
                    ok = False
                else:
                    print("diff %-16s vs upwind: mean rel|dk| = %.3g" % (name, d))

        pair_checks = [("vanLeer", "Minmod"), ("limitedLinear1", "limitedLinear05")]
        for a, b in pair_checks:
            if a in fields_by_name and b in fields_by_name:
                d = mean_rel_diff(fields_by_name[a], fields_by_name[b])
                if d <= 1e-5:
                    print("FAIL", a, "vs", b, "indistinguishable: %.3g" % d)
                    ok = False
                else:
                    print("diff %-16s vs %-16s: mean rel|dk| = %.3g" % (a, b, d))

        if ok:
            print("PASS scalar limiters: %d schemes finite/bounded, all differ from upwind" % len(SCHEMES))
        else:
            sys.exit(1)


if __name__ == "__main__":
    main()
