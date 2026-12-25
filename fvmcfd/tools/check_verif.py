#!/usr/bin/env python3
"""Analytic-solution verification for fvmcfd (incompressible laminar solver).

Three cases, each compared against its closed-form solution on the written final field:

  1. cases/couette_channel      plane Couette flow, 32x32, cyclic in x, moving top wall.
                                steady state: u(y) = U_wall * y / H  (linear)
  2. cases/poiseuille_channel   plane Poiseuille flow, 32x32, cyclic in x, constant
                                body force G from constant/fvOptions momentumSource.
                                steady state: u(y) = G / (2*nu) * y * (H - y) (parabola)
  3. cases/taylor_green         periodic 2D Taylor-Green vortex on [0,2pi]^2, 32x32,
                                u = (sin x cos y, -cos x sin y) * exp(-2*nu*t).
                                decays at rate 2*nu; checked by fitted decay rate,
                                amplitude ratio and pointwise field error.

Every case is run from a temporary copy of the committed case with 200 steps and the
dt from system/controlDict.  Pass criteria are fixed below; the measured error is printed.
Fields are read from the OpenFOAM ASCII field written by `fvmcfd run --fields-dir`.
Cell centres are recomputed from constant/polyMesh (uniform hex: mean of cell vertices).

Usage: python tools/check_verif.py [--exe build/fvmcfd.exe]
"""
import argparse, json, math, os, re, shutil, subprocess, sys, tempfile

STEPS = 200

COUETTE_TOL = 2e-4      # max |u_x - y| over the domain [m/s]
POISEUILLE_TOL = 2e-4   # max |u_x - G/(2nu) y(H-y)| [m/s]
TG_RATE_TOL = 1.5e-2    # relative error of the fitted decay rate 2*nu
TG_DECAY_TOL = 1.0e-2   # relative error of the amplitude ratio A(T)/A(0)
TG_FIELD_TOL = 1.0e-2   # max pointwise |u - u_exact| / A(0)
CROSS_TOL = 1e-4        # max |u_y| in the channel cases [m/s]


# ------------------------------------------------------------------ foam helpers --
def foam_list_body(text):
    k = text.index("FoamFile")
    k = text.index("}", k) + 1
    body = text[k:]
    m = re.search(r"(\d+)\s*\(", body)
    return int(m.group(1)), body[m.end(): body.rindex(")")]


def read_faces(path):
    _, inner = foam_list_body(open(path).read())
    return [list(map(int, vs.split())) for _, vs in re.findall(r"(\d+)\(([^)]*)\)", inner)]


def read_labels(path):
    return list(map(int, foam_list_body(open(path).read())[1].split()))


def cell_centers(case):
    pm = os.path.join(case, "constant", "polyMesh")
    _, inner = foam_list_body(open(os.path.join(pm, "points")).read())
    pts = [tuple(map(float, m.groups())) for m in re.finditer(
        r"\(([-0-9.eE]+) ([-0-9.eE]+) ([-0-9.eE]+)\)", inner)]
    faces = read_faces(os.path.join(pm, "faces"))
    own = read_labels(os.path.join(pm, "owner"))
    nb = read_labels(os.path.join(pm, "neighbour"))
    nC = max(own) + 1
    acc = [[0.0, 0.0, 0.0] for _ in range(nC)]
    cnt = [0] * nC
    for f, vs in enumerate(faces):
        for c in ([own[f]] + ([nb[f]] if f < len(nb) else [])):
            for v in vs:
                for k in range(3):
                    acc[c][k] += pts[v][k]
            cnt[c] += len(vs)
    return [(a[0] / n, a[1] / n, a[2] / n) for a, n in zip(acc, cnt)]


def read_vector_field(path):
    """Return the internalField of an OpenFOAM ASCII volVectorField as a list of (x,y,z)."""
    text = open(path).read()
    k = text.index("internalField")
    rest = text[k:]
    m = re.search(r"nonuniform\s+List<vector>\s+(\d+)\s*\(", rest)
    if m:
        n = int(m.group(1))
        vals = []
        for mm in re.finditer(r"\(([-0-9.eE+naninf]+) ([-0-9.eE+naninf]+) ([-0-9.eE+naninf]+)\)", rest[m.end():]):
            vals.append(tuple(float(g) for g in mm.groups()))
            if len(vals) == n:
                break
        if len(vals) != n:
            raise RuntimeError("%s: expected %d vectors, got %d" % (path, n, len(vals)))
        return vals
    m = re.search(r"uniform\s+\(([-0-9.eE+]+) ([-0-9.eE+]+) ([-0-9.eE+]+)\)", rest)
    if not m:
        raise RuntimeError("%s: cannot parse internalField" % path)
    return [tuple(float(g) for g in m.groups())]


def scalar_from_dict(path, key):
    text = open(path).read()
    m = re.search(r"\b%s\b[^;]*?\s([-0-9.eE+]+)\s*;" % key, text)
    if not m:
        raise RuntimeError("%s: key %s not found" % (path, key))
    return float(m.group(1))


def vector_from_dict(path, key):
    text = open(path).read()
    m = re.search(r"\b%s\b[^;(]*\(\s*([-0-9.eE+]+)\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)\s*\)" % key, text)
    if not m:
        raise RuntimeError("%s: vector %s not found" % (path, key))
    return tuple(float(g) for g in m.groups())


def final_time_dir(fields_dir):
    tds = [d for d in os.listdir(fields_dir) if re.match(r"^[0-9.eE+-]+$", d)]
    if not tds:
        raise RuntimeError("no time directory in " + fields_dir)
    return max(tds, key=float)


# ------------------------------------------------------------------- case checks --
def run_case(exe, case_src, work_dir):
    case = os.path.join(work_dir, os.path.basename(case_src))
    shutil.copytree(case_src, case)
    out = os.path.join(work_dir, "result.json")
    fdir = os.path.join(work_dir, "fields")
    r = subprocess.run([exe, "run", "--case", case, "--steps", str(STEPS),
                        "--out", out, "--fields-dir", fdir, "--quiet"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("fvmcfd failed (exit %d): %s" % (r.returncode, (r.stdout + r.stderr)[-600:]))
    td = final_time_dir(fdir)
    T = float(td)
    U = read_vector_field(os.path.join(fdir, td, "U"))
    cc = cell_centers(case)
    if len(U) != len(cc):
        raise RuntimeError("field has %d cells, mesh has %d" % (len(U), len(cc)))
    return case, U, cc, T


def check_couette(exe, root, work):
    case, U, cc, T = run_case(exe, os.path.join(root, "cases", "couette_channel"), work)
    ys = [c[1] for c in cc]
    # domain y in [0,1], wall speed 1, H = 1 -> exact steady u_x = y
    err = max(abs(u[0] - y) for u, y in zip(U, ys))
    cross = max(abs(u[1]) for u in U)
    ok = err <= COUETTE_TOL and cross <= CROSS_TOL
    print("%s couette_channel: t=%.3f max|u_x - y| = %.3e (tol %.1e), max|u_y| = %.3e"
          % ("PASS" if ok else "FAIL", T, err, COUETTE_TOL, cross))
    return ok


def check_poiseuille(exe, root, work):
    case, U, cc, T = run_case(exe, os.path.join(root, "cases", "poiseuille_channel"), work)
    nu = scalar_from_dict(os.path.join(case, "constant", "physicalProperties"), "nu")
    fx = vector_from_dict(os.path.join(case, "constant", "fvOptions"), "force")[0]
    # the fvOptions box encloses the whole unit cube: volume = 1 (x,y,z in [0,1])
    G = fx / 1.0
    err = max(abs(u[0] - G / (2.0 * nu) * c[1] * (1.0 - c[1])) for u, c in zip(U, cc))
    cross = max(abs(u[1]) for u in U)
    umax = max(u[0] for u in U)
    ok = err <= POISEUILLE_TOL and cross <= CROSS_TOL
    print("%s poiseuille_channel: t=%.3f G=%.3g nu=%.3g max|u_x - G/(2nu)y(1-y)| = %.3e (tol %.1e), "
          "umax=%.5f (exact %.5f), max|u_y| = %.3e"
          % ("PASS" if ok else "FAIL", T, G, nu, err, POISEUILLE_TOL, umax, G / (8.0 * nu), cross))
    return ok


def check_taylor_green(exe, root, work):
    case_src = os.path.join(root, "cases", "taylor_green")
    case, U, cc, T = run_case(exe, case_src, work)
    nu = scalar_from_dict(os.path.join(case, "constant", "physicalProperties"), "nu")
    U0 = read_vector_field(os.path.join(case, "0", "U"))

    def amp(field):
        return math.sqrt(sum(u[0] * u[0] + u[1] * u[1] for u in field) / len(field))

    A0, A1 = amp(U0), amp(U)
    decay_num = A1 / A0
    decay_ex = math.exp(-2.0 * nu * T)
    nu_fit = -math.log(decay_num) / (2.0 * T)
    errs = []
    for u, (x, y, z) in zip(U, cc):
        ex = (math.sin(x) * math.cos(y) * decay_ex, -math.cos(x) * math.sin(y) * decay_ex)
        errs.append(math.hypot(u[0] - ex[0], u[1] - ex[1]))
    rel_field = max(errs) / A0
    rate_err = abs(nu_fit - nu) / nu
    decay_rel = abs(decay_num - decay_ex) / decay_ex
    ok = rate_err <= TG_RATE_TOL and decay_rel <= TG_DECAY_TOL and rel_field <= TG_FIELD_TOL
    print("%s taylor_green: t=%.3f nu_fit=%.6f (nu=%.3f, rel err %.2e), A(T)/A(0)=%.6f (exact %.6f, "
          "rel err %.2e), max|u-u_exact|/A0=%.3e (tol %.1e)"
          % ("PASS" if ok else "FAIL", T, nu_fit, nu, rate_err, decay_num, decay_ex,
             decay_rel, rel_field, TG_FIELD_TOL))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join("build", "fvmcfd.exe"))
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    exe = args.exe if os.path.isabs(args.exe) else os.path.join(root, args.exe)

    ok = True
    for fn, name in ((check_couette, "couette"), (check_poiseuille, "poiseuille"),
                     (check_taylor_green, "taylor_green")):
        with tempfile.TemporaryDirectory() as td:
            try:
                if not fn(exe, root, os.path.join(td, name)):
                    ok = False
            except Exception as e:  # noqa: BLE001
                print("FAIL %s: %s" % (name, e))
                ok = False
    print("verification checks: %s" % ("ALL PASS" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
