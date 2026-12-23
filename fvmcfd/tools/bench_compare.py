#!/usr/bin/env python3
"""Compare an fvmcfd force-coefficient result JSON against a URANS benchmark JSON.

REFERENCE JSON SCHEMA (inspected from G:\\workplace\\paper-plane\\cfd\\unsteady\\U3_k020.json):
  Top level dict:
    case: "U3_k020", tag: "", mode: "unsteady" | "sine",
    k, U, nu, rho, Re_c, c, lRef, Aref, pivot_x, turbulence, platform, bc,
    dt, n_samples, n_steps (sine), n_steps_planned (sine),
    mesh: {ncells, h0, growth, hmax, rfar, dy, nquad, ntri, nplate_faces, geom_src},
    motion: {func, axis, origin, omega_table, note},
    time metadata: T_ramp_s, T_end_s, alpha_end_deg, dalpha_per_step_deg,
                   steps_per_convective_time (ramp cases);
                   alpha_mean_deg, alpha_amp_deg, alpha_min_deg, alpha_max_deg,
                   omega_f_rad_s, f_hz, period_s, T_pre_s (sine cases),
    log: {...} (sine),
    artifact_index: [int, ...]   # indices excluded from published stats
    artifact_rule: str,          # e.g. "t<2e-3 s | t in [T_ramp, T_ramp+3dt] | |CL|>5"
    series: {"t": [...], "alpha_deg": [...], "CL": [...], "CD": [...], "Cm": [...]}
            all lists of equal length, t ascending, plain floats (some are spikes),
    summary: {CL_max, alpha_at_CL_max_deg, t_at_CL_max, CD_at_CL_max,
              Cm_at_CL_max, CL_linear_ref_at_peak, CL_peak_over_linear,
              Cm_attached_mean, Cm_at_alpha4, alpha_moment_break_deg,
              alpha_max_deg, t_last, n_steps, hold_CL_mean, hold_CL_min,
              hold_CL_max, hold_Cm_mean, CL_end, CD_end, Cm_end}
    sine cases add: cycles: [{cycle, t0, t1, n, CL_mean, CL_A1, CL_A2, CL_A3,
              CL_phase_lead_deg, CL_min, CL_max, CD_mean, CD_A1, Cm_mean, ...}, ...],
              cycle_pair_loop_diff: [...], summary with CL_A1/CL_phase_lead_deg/
              Cm_A1/C_L_alphadot_from_loop/loop_area_CL_rad_per_cycle/...

OUR JSON SCHEMA (liberal input):
  A) {"meta": {..., "U":..., "k":..., "alpha_mean_deg":..., "alpha_amp_deg":...,
              "dt":..., "steps":...},
      "columns": ["t","alpha_deg","CL","CD","Cm","..."],
      "data": [[...], ...]}
  B) {"series": {"t":[...], "alpha_deg":[...], "CL":[...], "CD":[...], "Cm":[...]},
      "summary": {...}}
  C) {"series": [{"t":..., "alpha_deg":..., "CL":..., "CD":..., "Cm":...}, ...]}
  D) top-level list of row dicts, or top-level dict of column lists.
  Key aliases are resolved after lowercasing/underscore-normalising:
    t <- t, time, time_s, t_s
    alpha_deg <- alpha_deg, alpha, aoa, aoa_deg
    CL <- cl, c_l, lift, lift_coeff ; CD <- cd, c_d, drag, drag_coeff ;
    Cm <- cm, c_m, pitching_moment, pitch_moment.

Metrics:
  * Align ours to ref on time (linear interpolation of ours onto ref times inside
    the overlap, never extrapolating) or on monotonic alpha (ramp leg, ours sorted
    by alpha with duplicates averaged).
  * Per quantity CL, CD, Cm over aligned pairs: n, RMSE, mean abs error, max abs
    error, bias (ours - ref), Pearson correlation.
  * Artifacts: indices listed in artifact_index are excluded from that dataset's
    statistics, any sample with |CL| > 5 is treated as a spike, and non-finite
    samples are always excluded.
  * Physical: CL_max + alpha/t at CL_max; Cm at alpha=4 deg on the ramp (linear
    interpolation in alpha); hold-window CL mean/min/max and Cm mean
    ([T_ramp, t_last] if T_ramp is known, else the last 20% of the time span).
  * Sine: plus CL/CD/Cm over the last 2 cycles (CL max/min/mean, amplitude).

Usage:
  python bench_compare.py --ours our.json --ref ref.json --out compare.json \
      [--label U3_k020] [--time-window lo hi] [--align time|alpha]
Exit 0 unless an input is missing/unparseable (then 2).
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import re
import sys
from pathlib import Path

QUANTITIES = ("CL", "CD", "Cm")

ALIASES = {
    "t": ("t", "time", "time_s", "t_s", "time_sec"),
    "alpha_deg": ("alpha_deg", "alpha", "alpha_degrees", "alpha_deg_", "aoa", "aoa_deg"),
    "CL": ("cl", "c_l", "cl_", "lift", "lift_coeff", "lift_coefficient"),
    "CD": ("cd", "c_d", "cd_", "drag", "drag_coeff", "drag_coefficient"),
    "Cm": ("cm", "c_m", "cm_", "pitching_moment", "pitching_moment_coeff", "pitch_moment"),
}


def norm_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(key).strip().lower()).strip("_")


ALIAS_MAP = {norm_key(a): c for c, aliases in ALIASES.items() for a in aliases}


def to_float(v):
    if v is None or isinstance(v, bool):
        return math.nan
    try:
        f = float(v)
    except (TypeError, ValueError):
        return math.nan
    return f if math.isfinite(f) else math.nan


def jnum(v):
    """JSON-safe number: non-finite -> None."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _canon(name):
    return ALIAS_MAP.get(norm_key(name))


def _rows_to_columns(rows):
    keys = []
    seen = set()
    for row in rows:
        if isinstance(row, dict):
            for k in row:
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
    out = {}
    for k in keys:
        c = _canon(k)
        if c and c not in out:
            out[c] = [r.get(k) if isinstance(r, dict) else None for r in rows]
    return out


def _cols_dict_to_canon(d):
    out = {}
    for k, v in d.items():
        c = _canon(k)
        if c and c not in out and isinstance(v, (list, tuple)):
            out[c] = list(v)
    return out


def load_dataset(path):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        root = json.load(fh)

    kind = "unknown"
    raw = {}
    artifact = set()
    meta = {}
    summary = {}

    if isinstance(root, list):
        if root and isinstance(root[0], dict):
            raw = _rows_to_columns(root)
            kind = "rows"
        else:
            raise ValueError("top-level JSON list has no row dicts")
    elif isinstance(root, dict):
        meta = root.get("meta") if isinstance(root.get("meta"), dict) else {}
        summary = root.get("summary") if isinstance(root.get("summary"), dict) else {}

        if "columns" in root and "data" in root and isinstance(root["columns"], (list, tuple)):
            kind = "columns+data"
            cols = list(root["columns"])
            data = root["data"]
            if isinstance(data, dict):
                raw = _cols_dict_to_canon(data)
            else:
                for j, name in enumerate(cols):
                    c = _canon(name)
                    if not c or c in raw:
                        continue
                    raw[c] = [row[j] if isinstance(row, (list, tuple)) and j < len(row) else None for row in data]
        elif "series" in root:
            s = root["series"]
            if isinstance(s, dict):
                raw = _cols_dict_to_canon(s)
                kind = "series-dict"
            elif isinstance(s, list):
                if s and isinstance(s[0], dict):
                    raw = _rows_to_columns(s)
                    kind = "series-rows"
                else:
                    raise ValueError("series list is not row dicts")
        else:
            raw = _cols_dict_to_canon(root)
            kind = "columns-dict"

        for src in (root, meta):
            ai = src.get("artifact_index")
            if isinstance(ai, list):
                for i in ai:
                    try:
                        artifact.add(int(i))
                    except (TypeError, ValueError):
                        pass
    else:
        raise ValueError("unsupported JSON top-level type")

    if "t" not in raw:
        raise ValueError(f"no time column found (aliases: {ALIASES['t']})")

    n = len(raw["t"])
    cols = {}
    for c, vals in raw.items():
        arr = [to_float(v) for v in vals[:n]]
        if len(arr) < n:
            arr.extend([math.nan] * (n - len(arr)))
        cols[c] = arr

    # scalar helpers: look in root, meta, summary
    sources = [root if isinstance(root, dict) else {}, meta, summary]

    def find_scalar(names):
        wanted = {norm_key(x) for x in names}
        for src in sources:
            for k, v in src.items():
                if norm_key(k) in wanted and isinstance(v, (int, float, str)) and not isinstance(v, bool):
                    f = to_float(v)
                    if math.isfinite(f):
                        return f
        return None

    tr = find_scalar(["T_ramp_s", "T_ramp", "t_ramp_s", "t_ramp", "ramp_time", "ramp_time_s"])
    t_end = find_scalar(["T_end_s", "T_end", "t_end_s", "t_end"])
    period = find_scalar(["period_s", "period", "T_period_s", "T_period", "period_seconds"])
    if period is None:
        omega = find_scalar(["omega_f_rad_s", "omega_f", "omega_rad_s", "omega_f_rad"])
        if omega and omega != 0:
            period = 2.0 * math.pi / abs(omega)
    if period is None:
        f_hz = find_scalar(["f_hz", "freq_hz", "frequency_hz"])
        if f_hz and f_hz != 0:
            period = 1.0 / abs(f_hz)

    mode = ""
    for src in (root if isinstance(root, dict) else {}, meta):
        if isinstance(src.get("mode"), str):
            mode = src["mode"].lower()
            break
    alpha_amp = find_scalar(["alpha_amp_deg", "alpha_amplitude_deg"])
    is_sine = ("sine" in mode) or (alpha_amp is not None and find_scalar(["alpha_mean_deg"]) is not None)

    return {
        "path": str(path), "kind": kind, "root": root, "meta": meta, "summary": summary,
        "columns": cols, "artifact": artifact, "t_ramp": tr, "t_end": t_end,
        "period": period, "mode": mode, "is_sine": is_sine,
    }


def build_interp(xs, ys):
    """Sorted unique x with averaged duplicate y. Non-finite pairs dropped."""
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
    w = (x - x0) / (x1 - x0)
    return y0 + w * (y1 - y0)


def clean_indices(ds, quantity=None):
    cols = ds["columns"]
    t = cols["t"]
    art = ds["artifact"]
    out = []
    q = cols.get(quantity) if quantity else None
    cl = cols.get("CL")
    for i, tv in enumerate(t):
        if i in art or not math.isfinite(tv):
            continue
        if q is not None and not math.isfinite(q[i]):
            continue
        # reference artifact rule: |CL| > 5 is a numerical spike (also true for
        # ours when no artifact_index is supplied).
        if cl is not None and math.isfinite(cl[i]) and abs(cl[i]) > 5.0:
            continue
        out.append(i)
    return out


def compute_stats(o, r):
    n = len(o)
    if n == 0:
        return {"n": 0, "rmse": None, "mae": None, "max_abs": None, "bias": None, "corr": None}
    err = [a - b for a, b in zip(o, r)]
    rmse = math.sqrt(math.fsum(e * e for e in err) / n)
    mae = math.fsum(abs(e) for e in err) / n
    max_abs = max(abs(e) for e in err)
    bias = math.fsum(err) / n
    corr = None
    if n >= 2:
        mo = math.fsum(o) / n
        mr = math.fsum(r) / n
        so = math.fsum((a - mo) ** 2 for a in o)
        sr = math.fsum((b - mr) ** 2 for b in r)
        cov = math.fsum((a - mo) * (b - mr) for a, b in zip(o, r))
        if so > 0 and sr > 0:
            corr = cov / math.sqrt(so * sr)
    return {
        "n": n, "rmse": rmse, "mae": mae, "max_abs": max_abs, "bias": bias,
        "corr": corr,
    }


def align_and_stats(ours, ref, align, lo, hi):
    """Returns (metrics_dict, warnings, n_targets)."""
    warnings = []
    oc, rc = ours["columns"], ref["columns"]
    ot, rt = oc["t"], rc["t"]
    metrics = {}

    if align == "time":
        ref_ok = [i for i in clean_indices(ref, None) if lo <= rt[i] <= hi]
        n_targets = len(ref_ok)
        for q in QUANTITIES:
            if q not in oc or q not in rc:
                metrics[q] = compute_stats([], [])
                warnings.append(f"quantity {q} missing in one of the files")
                continue
            oidx = clean_indices(ours, q)
            ux, uy = build_interp([ot[i] for i in oidx], [oc[q][i] for i in oidx])
            o_vals, r_vals = [], []
            for i in ref_ok:
                rv = rc[q][i]
                if not math.isfinite(rv):
                    continue
                ov = interp_at(rt[i], ux, uy)
                if ov is None or not math.isfinite(ov):
                    continue
                o_vals.append(ov)
                r_vals.append(rv)
            metrics[q] = compute_stats(o_vals, r_vals)
        return metrics, warnings, n_targets

    # alpha alignment on the ramp leg
    def ramp_indices(ds, quantity):
        t = ds["columns"]["t"]
        tr = ds["t_ramp"]
        idx = []
        for i in clean_indices(ds, quantity):
            tv = t[i]
            if tv < lo or tv > hi:
                continue
            if tr is not None and tv > tr + 1e-9:
                continue
            idx.append(i)
        return idx

    ref_ok = ramp_indices(ref, None)
    n_targets = len(ref_ok)
    if "alpha_deg" not in rc or "alpha_deg" not in oc:
        warnings.append("alpha alignment requested but alpha_deg missing; metrics empty")
        for q in QUANTITIES:
            metrics[q] = compute_stats([], [])
        return metrics, warnings, n_targets
    ra = rc["alpha_deg"]
    oa = oc["alpha_deg"]
    for q in QUANTITIES:
        if q not in oc or q not in rc:
            metrics[q] = compute_stats([], [])
            warnings.append(f"quantity {q} missing in one of the files")
            continue
        oidx = ramp_indices(ours, q)
        ux, uy = build_interp([oa[i] for i in oidx], [oc[q][i] for i in oidx])
        o_vals, r_vals = [], []
        for i in ref_ok:
            rv = rc[q][i]
            av = ra[i]
            if not (math.isfinite(rv) and math.isfinite(av)):
                continue
            ov = interp_at(av, ux, uy)
            if ov is None or not math.isfinite(ov):
                continue
            o_vals.append(ov)
            r_vals.append(rv)
        metrics[q] = compute_stats(o_vals, r_vals)
    warnings.append("alpha alignment sorts ours by alpha (duplicates averaged) and never extrapolates")
    return metrics, warnings, n_targets


def physical_metrics(ds, window=None):
    cols = ds["columns"]
    t = cols["t"]
    art = ds["artifact"]
    tr = ds["t_ramp"]

    idx = clean_indices(ds, None)
    if window is not None:
        idx = [i for i in idx if window[0] <= t[i] <= window[1]]

    out = {"n_clean": len(idx)}
    if not idx:
        return out

    ts = [t[i] for i in idx]
    out["t_first"] = min(ts)
    out["t_last"] = max(ts)

    # CL max
    if "CL" in cols and "alpha_deg" in cols:
        cand = [i for i in idx if math.isfinite(cols["CL"][i])]
        if cand:
            imax = max(cand, key=lambda i: cols["CL"][i])
            out["CL_max"] = cols["CL"][imax]
            out["alpha_at_CL_max_deg"] = cols["alpha_deg"][imax]
            out["t_at_CL_max"] = t[imax]

    # Cm at alpha=4 on the ramp
    if not ds["is_sine"] and "Cm" in cols and "alpha_deg" in cols:
        al, cm = cols["alpha_deg"], cols["Cm"]
        tmax = out.get("t_at_CL_max")
        ramp_end = tr if tr is not None else tmax
        r_idx = [i for i in idx if (ramp_end is None or t[i] <= ramp_end + 1e-9)
                 and math.isfinite(al[i]) and math.isfinite(cm[i])]
        if r_idx:
            ux, uy = build_interp([al[i] for i in r_idx], [cm[i] for i in r_idx])
            out["Cm_at_alpha4"] = interp_at(4.0, ux, uy)
            out["ramp_alpha_min"] = min(ux) if ux else None
            out["ramp_alpha_max"] = max(ux) if ux else None

    # hold window
    if not ds["is_sine"]:
        t0 = tr if tr is not None else (out["t_last"] - 0.2 * (out["t_last"] - out["t_first"]))
        hold_label = "T_ramp" if tr is not None else "last20pct"
        hold = [i for i in clean_indices(ds, None)
                if t[i] >= t0 - 1e-12 and (window is None or t[i] <= window[1])]
        out["hold_source"] = hold_label
        out["hold_t0"] = t0
        out["hold_t1"] = out["t_last"]
        out["hold_n"] = len(hold)
        if hold and "CL" in cols:
            cl = [cols["CL"][i] for i in hold if math.isfinite(cols["CL"][i])]
            if cl:
                out["hold_CL_mean"] = math.fsum(cl) / len(cl)
                out["hold_CL_min"] = min(cl)
                out["hold_CL_max"] = max(cl)
        if hold and "Cm" in cols:
            cmv = [cols["Cm"][i] for i in hold if math.isfinite(cols["Cm"][i])]
            if cmv:
                out["hold_Cm_mean"] = math.fsum(cmv) / len(cmv)

    # sine: last 2 cycles
    if ds["is_sine"] and ds["period"]:
        per = ds["period"]
        t_last = out["t_last"]
        t0 = t_last - 2.0 * per
        w = [i for i in clean_indices(ds, None) if t0 <= t[i] <= t_last]
        block = {"period_s": per, "t0": t0, "t1": t_last, "n": len(w)}
        for q in QUANTITIES:
            if q not in cols:
                continue
            vals = [cols[q][i] for i in w if math.isfinite(cols[q][i])]
            if not vals:
                continue
            block[f"{q}_mean"] = math.fsum(vals) / len(vals)
            block[f"{q}_min"] = min(vals)
            block[f"{q}_max"] = max(vals)
        if "CL_min" in block and "CL_max" in block:
            block["CL_amp"] = 0.5 * (block["CL_max"] - block["CL_min"])
        if "alpha_deg" in cols:
            av = [cols["alpha_deg"][i] for i in w if math.isfinite(cols["alpha_deg"][i])]
            if av:
                block["alpha_min_deg"] = min(av)
                block["alpha_max_deg"] = max(av)
                block["alpha_amp_deg"] = 0.5 * (max(av) - min(av))
        out["last_2_cycles"] = block

    return out


def scalar_summary(summary):
    out = {}
    if not isinstance(summary, dict):
        return out
    for k, v in summary.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = jnum(v)
        elif isinstance(v, str):
            out[k] = v
        elif v is None:
            out[k] = None
    return out


def fmt(v, width=11):
    if v is None:
        return f"{'-':>{width}}"
    if isinstance(v, int):
        return f"{v:>{width}d}"
    if abs(v) != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
        return f"{v:>{width}.3e}"
    return f"{v:>{width}.5f}"


def main():
    ap = argparse.ArgumentParser(description="Compare fvmcfd force coefficients to a URANS benchmark JSON.")
    ap.add_argument("--ours", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", default=None, help="output comparison JSON path")
    ap.add_argument("--label", default=None)
    ap.add_argument("--time-window", nargs=2, type=float, default=None, metavar=("LO", "HI"))
    ap.add_argument("--align", choices=["time", "alpha"], default="time")
    args = ap.parse_args()

    try:
        ours = load_dataset(args.ours)
        ref = load_dataset(args.ref)
    except FileNotFoundError as e:
        print(f"ERROR: input file not found: {e}", file=sys.stderr)
        return 2
    except (OSError, ValueError, json.JSONDecodeError) as e:
        print(f"ERROR: failed to parse input: {e}", file=sys.stderr)
        return 2

    label = args.label or Path(args.ours).stem
    warnings = []

    ot = [x for x in ours["columns"]["t"] if math.isfinite(x)]
    rt = [x for x in ref["columns"]["t"] if math.isfinite(x)]
    if not ot or not rt:
        print("ERROR: no finite time samples", file=sys.stderr)
        return 2
    overlap = [max(min(ot), min(rt)), min(max(ot), max(rt))]
    lo, hi = overlap
    if args.time_window is not None:
        lo = max(lo, args.time_window[0])
        hi = min(hi, args.time_window[1])
    if lo >= hi:
        warnings.append(f"empty overlap/window [{lo}, {hi}]")
    else:
        overlap = [lo, hi]

    metrics, w2, n_targets = align_and_stats(ours, ref, args.align, lo, hi)
    warnings.extend(w2)

    phys_o = physical_metrics(ours, None)
    phys_r = physical_metrics(ref, None)

    delta = {}
    for key in ("CL_max", "alpha_at_CL_max_deg", "t_at_CL_max", "Cm_at_alpha4",
                "hold_CL_mean", "hold_CL_min", "hold_CL_max", "hold_Cm_mean"):
        a, b = phys_o.get(key), phys_r.get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            delta[key] = a - b

    result = {
        "label": label,
        "ours_path": str(args.ours),
        "ref_path": str(args.ref),
        "schema": {
            "ours": ours["kind"], "ref": ref["kind"],
            "columns_found": {k: True for k in (["t", "alpha_deg"] + list(QUANTITIES)) if k in ours["columns"]},
        },
        "settings": {
            "align": args.align,
            "interpolation": "linear (bisect; no extrapolation; duplicate x averaged)",
            "time_window_requested": args.time_window,
            "overlap": overlap,
            "artifact_policy": "excluded artifact_index and |CL|>5 from each dataset; non-finite always excluded",
            "ours_artifact_count": len(ours["artifact"]),
            "ref_artifact_count": len(ref["artifact"]),
            "ours_t_ramp": ours["t_ramp"],
            "ref_t_ramp": ref["t_ramp"],
            "ref_period": ref["period"],
            "ref_is_sine": ref["is_sine"],
        },
        "n_targets": n_targets,
        "metrics": {
            q: {
                "n": m["n"],
                "rmse": jnum(m["rmse"]),
                "mae": jnum(m["mae"]),
                "max_abs": jnum(m["max_abs"]),
                "bias": jnum(m["bias"]),
                "corr": jnum(m["corr"]),
            } for q, m in metrics.items()
        },
        "physical": {
            "ours": {k: jnum(v) if isinstance(v, float) else v for k, v in phys_o.items()},
            "ref": {k: jnum(v) if isinstance(v, float) else v for k, v in phys_r.items()},
            "delta_ours_minus_ref": {k: jnum(v) for k, v in delta.items()},
        },
        "ref_reported_summary": scalar_summary(ref["summary"]),
        "warnings": warnings,
    }

    # compact printout
    print(f"label={label}  align={args.align}  window=[{lo:.6g}, {hi:.6g}]  n_targets={n_targets}")
    print(f"schema: ours={ours['kind']}  ref={ref['kind']}")
    print(f"{'qty':<6}{'n':>6}{'RMSE':>13}{'MAE':>13}{'max|e|':>13}{'bias':>13}{'corr':>11}")
    for q in QUANTITIES:
        m = result["metrics"][q]
        print(f"{q:<6}{m['n']:>6d}{fmt(m['rmse'],13)}{fmt(m['mae'],13)}"
              f"{fmt(m['max_abs'],13)}{fmt(m['bias'],13)}{fmt(m['corr'],11)}")

    print(f"\n{'metric':<24}{'ours':>13}{'ref':>13}{'delta':>13}")
    keys = ["CL_max", "alpha_at_CL_max_deg", "t_at_CL_max", "Cm_at_alpha4",
            "hold_CL_mean", "hold_CL_min", "hold_CL_max", "hold_Cm_mean"]
    for key in keys:
        a, b = phys_o.get(key), phys_r.get(key)
        d = delta.get(key)
        print(f"{key:<24}{fmt(a,13)}{fmt(b,13)}{fmt(d,13)}")
    for side, phys in (("ours", phys_o), ("ref", phys_r)):
        if "last_2_cycles" in phys:
            blk = phys["last_2_cycles"]
            print(f"{side} last_2_cycles: n={blk.get('n')} t=[{blk.get('t0', 0):.4f}, {blk.get('t1', 0):.4f}]"
                  f" CL mean/min/max/amp={fmt(blk.get('CL_mean'))}/{fmt(blk.get('CL_min'))}/"
                  f"{fmt(blk.get('CL_max'))}/{fmt(blk.get('CL_amp'))}")
    if warnings:
        print("warnings:")
        for w in warnings:
            print(f"  - {w}")

    if args.out:
        outp = Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        with open(outp, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, allow_nan=False)
        print(f"wrote {outp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
