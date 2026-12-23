#!/usr/bin/env python3
"""Validate 2D lid-driven cavity centerline profiles against Ghia et al. (1982).

Embedded reference data: U. Ghia, K.N. Ghia, C.T. Shin, "High-Re solutions for
incompressible flow using the Navier-Stokes equations and a multigrid method",
J. Comput. Phys. 48 (1982) 387-411. Tables I (u along vertical centerline
x=0.5) and II (v along horizontal centerline y=0.5), 17-point grid, Re=100/400.

Usage:
  python compare_basic.py --re 100 --profile-dir DIR [--out ghia_100.json]
        DIR contains profile_u.csv (y,u) and profile_v.csv (x,v).
  python compare_basic.py --compare-openfoam ours.csv ref.csv
        Generic RMSE between two two-column CSVs (interpolate ours onto ref x).
Exit 0 unless files are missing/unparseable (then 2).
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import re
import sys
from pathlib import Path

# --- Ghia et al. (1982) Table I: u velocity along x=0.5; columns Re=100, 400 ---
GHIA_U = {
    100: {
        "y": [0.0, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813, 0.4531, 0.5,
              0.6172, 0.7344, 0.8516, 0.9531, 0.9609, 0.9688, 0.9766, 1.0],
        "u": [0.0, -0.03717, -0.04192, -0.04775, -0.06434, -0.10150, -0.15662,
              -0.21090, -0.20581, -0.13641, 0.00332, 0.23151, 0.68717, 0.73722,
              0.78871, 0.84123, 1.0],
    },
    400: {
        "y": [0.0, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813, 0.4531, 0.5,
              0.6172, 0.7344, 0.8516, 0.9531, 0.9609, 0.9688, 0.9766, 1.0],
        "u": [0.0, -0.08186, -0.09266, -0.10338, -0.14612, -0.24299, -0.32726,
              -0.17119, -0.11477, 0.02135, 0.16256, 0.29093, 0.55892, 0.61756,
              0.68439, 0.75837, 1.0],
    },
}

# --- Ghia et al. (1982) Table II: v velocity along y=0.5; columns Re=100, 400 ---
GHIA_V = {
    100: {
        "x": [0.0, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266, 0.2344, 0.5,
              0.8047, 0.8594, 0.9063, 0.9453, 0.9531, 0.9609, 0.9688, 1.0],
        "v": [0.0, 0.09233, 0.10091, 0.10890, 0.12317, 0.16077, 0.17507, 0.17527,
              0.05454, -0.24533, -0.22445, -0.16914, -0.10313, -0.08864,
              -0.07391, -0.05906, 0.0],
    },
    400: {
        "x": [0.0, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266, 0.2344, 0.5,
              0.8047, 0.8594, 0.9063, 0.9453, 0.9531, 0.9609, 0.9688, 1.0],
        "v": [0.0, 0.18360, 0.19713, 0.20920, 0.22965, 0.28124, 0.30203, 0.30174,
              0.05188, -0.38598, -0.44993, -0.23827, -0.22847, -0.19254,
              -0.15663, -0.12146, 0.0],
    },
}


def to_float(v):
    try:
        f = float(str(v).strip())
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def read_xy_csv(path: Path, col_pref=("x", "y")):
    """Read a two-column CSV/whitespace/square-bracket profile.

    Accepts:
      header row (y,u) or (x,v) or any names; or headerless numeric rows;
      comma, semicolon, tab or whitespace separators; comment lines (#);
      OpenFOAM-style vector rows "(x y z)" with only first two used.
    Returns list of (x, value)."""
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        lines = [ln.strip() for ln in fh if ln.strip()]
    lines = [ln for ln in lines if not ln.startswith(("#", "//", "/*", "*"))]
    if not lines:
        raise ValueError(f"empty profile file: {path}")

    rows = []
    names = None
    for ln in lines:
        s = ln.strip().rstrip(",")
        # strip surrounding parentheses / brackets
        s = re.sub(r"^[\(\[]+|[\)\]]+$", "", s).strip()
        if not s:
            continue
        parts = re.split(r"[,;\s]+", s)
        nums = [to_float(p) for p in parts]
        if names is None and all(n is None for n in nums) and not rows:
            names = [re.sub(r"[^a-z0-9]+", "_", p.strip().lower()).strip("_") for p in parts]
            continue
        # OpenFOAM vector rows: take first two numeric fields
        vals = [n for n in nums if n is not None]
        if len(vals) < 2:
            continue
        rows.append((vals[0], vals[1]))
    if not rows:
        raise ValueError(f"no numeric two-column rows in: {path}")
    # If header names identify columns other than first two, honour them.
    if names:
        for pref in col_pref:
            if pref in names:
                j = names.index(pref)
                if j > 1:
                    # re-read with that column index
                    rows = []
                    for ln in lines:
                        s = ln.strip().rstrip(",")
                        s = re.sub(r"^[\(\[]+|[\)\]]+$", "", s).strip()
                        if not s:
                            continue
                        parts = re.split(r"[,;\s]+", s)
                        f = [to_float(p) for p in parts]
                        if f[0] is None:
                            continue
                        if len(f) > j and f[j] is not None:
                            rows.append((f[0], f[j]))
                    break
    return rows


def build_interp(xs, ys):
    pairs = sorted((x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y))
    ux, uy = [], []
    i = 0
    while i < len(pairs):
        x = pairs[i][0]
        acc = [pairs[i][1]]
        i += 1
        while i < len(pairs) and pairs[i][0] == x:
            acc.append(pairs[i][1])
            i += 1
        ux.append(x)
        uy.append(math.fsum(acc) / len(acc))
    return ux, uy


def interp_at(x, ux, uy):
    if not ux or x < ux[0] or x > ux[-1]:
        return None
    j = bisect.bisect_left(ux, x)
    if ux[j] == x:
        return uy[j]
    x0, x1 = ux[j - 1], ux[j]
    y0, y1 = uy[j - 1], uy[j]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def stats(ours, ref):
    n = len(ours)
    if n == 0:
        return {"n": 0, "rmse": None, "max_abs": None, "bias": None}
    err = [a - b for a, b in zip(ours, ref)]
    rmse = math.sqrt(math.fsum(e * e for e in err) / n)
    return {
        "n": n,
        "rmse": rmse,
        "max_abs": max(abs(e) for e in err),
        "bias": math.fsum(err) / n,
    }


def compare_profile(rows, x_ref, y_ref):
    ux, uy = build_interp([r[0] for r in rows], [r[1] for r in rows])
    xs, ours, ref = [], [], []
    for xv, rv in zip(x_ref, y_ref):
        ov = interp_at(xv, ux, uy)
        if ov is not None:
            xs.append(xv)
            ours.append(ov)
            ref.append(rv)
    st = stats(ours, ref)
    st["xs"] = xs
    st["ours"] = ours
    st["ref"] = ref
    return st


def cmd_ghia(re_val, profile_dir: Path, out_path):
    if re_val not in GHIA_U:
        raise ValueError(f"Re must be one of {sorted(GHIA_U)}, got {re_val}")
    pu = profile_dir / "profile_u.csv"
    pv = profile_dir / "profile_v.csv"
    for p in (pu, pv):
        if not p.is_file():
            raise FileNotFoundError(str(p))

    rows_u = read_xy_csv(pu, ("y", "u"))
    rows_v = read_xy_csv(pv, ("x", "v"))
    su = compare_profile(rows_u, GHIA_U[re_val]["y"], GHIA_U[re_val]["u"])
    sv = compare_profile(rows_v, GHIA_V[re_val]["x"], GHIA_V[re_val]["v"])
    result = {
        "re": re_val,
        "profile_dir": str(profile_dir),
        "reference": "Ghia et al. 1982, Tables I/II (17-point centerline grid)",
        "u_at_x0.5": {k: su[k] for k in ("n", "rmse", "max_abs", "bias")},
        "v_at_y0.5": {k: sv[k] for k in ("n", "rmse", "max_abs", "bias")},
        "points": {
            "u": {"coord": su["xs"], "ours": su["ours"], "ghia": su["ref"]},
            "v": {"coord": sv["xs"], "ours": sv["ours"], "ghia": sv["ref"]},
        },
    }
    print(f"Ghia comparison, Re={re_val}, dir={profile_dir}")
    print(f"{'profile':<14}{'n':>4}{'RMS':>12}{'max|e|':>12}{'bias':>12}")
    for name, st in (("u at x=0.5", su), ("v at y=0.5", sv)):
        def f(x):
            return f"{x:>12.6f}" if isinstance(x, (int, float)) else f"{'-':>12}"
        print(f"{name:<14}{st['n']:>4d}{f(st['rmse'])}{f(st['max_abs'])}{f(st['bias'])}")
    if out_path:
        outp = Path(out_path)
        outp.parent.mkdir(parents=True, exist_ok=True)
        with open(outp, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, allow_nan=False)
        print(f"wrote {outp}")
    return 0


def cmd_openfoam(ours_path: Path, ref_path: Path, out_path=None):
    for p in (ours_path, ref_path):
        if not p.is_file():
            raise FileNotFoundError(str(p))
    ours = read_xy_csv(ours_path)
    ref = read_xy_csv(ref_path)
    ux, uy = build_interp([r[0] for r in ours], [r[1] for r in ours])
    o, r = [], []
    for xv, rv in ref:
        ov = interp_at(xv, ux, uy)
        if ov is not None:
            o.append(ov)
            r.append(rv)
    st = stats(o, r)
    print(f"openfoam compare: ours={ours_path} ref={ref_path}")
    print(f"n={st['n']}  RMSE={st['rmse']}  max_abs={st['max_abs']}  bias={st['bias']}")
    if out_path:
        outp = Path(out_path)
        outp.parent.mkdir(parents=True, exist_ok=True)
        with open(outp, "w", encoding="utf-8") as fh:
            json.dump({"ours": str(ours_path), "ref": str(ref_path), **st}, fh, indent=2, allow_nan=False)
        print(f"wrote {outp}")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Compare cavity centerline profiles with Ghia et al. (1982).")
    ap.add_argument("--re", type=int, choices=[100, 400], default=None)
    ap.add_argument("--profile-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare-openfoam", nargs=2, metavar=("OURS_CSV", "REF_CSV"), default=None)
    args = ap.parse_args()

    try:
        if args.compare_openfoam:
            return cmd_openfoam(Path(args.compare_openfoam[0]), Path(args.compare_openfoam[1]), args.out)
        if args.re is None or args.profile_dir is None:
            print("ERROR: use --re 100|400 --profile-dir DIR, or --compare-openfoam ours.csv ref.csv",
                  file=sys.stderr)
            return 2
        return cmd_ghia(args.re, Path(args.profile_dir), args.out)
    except FileNotFoundError as e:
        print(f"ERROR: file not found: {e}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
