"""Independent self-audit of fvmcfd result JSONs (does not import bench_compare).

Recomputes force-series statistics directly from the JSON files and checks the
data for NaNs / iteration statistics / summary consistency.
Usage: self_audit.py --ours <json> --ref <json>
"""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--ours", required=True)
ap.add_argument("--ref", required=True)
a = ap.parse_args()

ours = json.load(open(a.ours))
ref = json.load(open(a.ref))

cols = ours.get("columns", [])
data = np.array(ours["data"], dtype=float)
if "series" in ours:
    so = ours["series"]
else:
    so = {c: data[:, i] for i, c in enumerate(cols)}
to = np.array(so["t"])
print(f"ours: n={len(to)} t=[{to[0]:.5g},{to[-1]:.5g}] columns={cols}")
bad = int(np.sum(~np.isfinite(data)))
print(f"ours: non-finite entries in data = {bad}")
if "p_iters" in cols:
    it = data[:, cols.index("p_iters")]
    print(f"ours: p_iters mean={it.mean():.2f} max={it.max():.0f} min={it.min():.0f}")
if "p_resid" in cols:
    pr = data[:, cols.index("p_resid")]
    print(f"ours: p_resid (rel) median={np.median(pr):.3e} max={pr.max():.3e} min={pr.min():.3e}")
print("ours: meta wall=%.3f s ms_per_step=%.3f steps=%s" % (
    ours.get("meta", {}).get("wall_seconds", -1), ours.get("meta", {}).get("ms_per_step", -1),
    ours.get("meta", {}).get("steps", "?")))
print("ours: summary", {k: ours.get("summary", {}).get(k) for k in
                        ("CL_max", "alpha_at_CL_max_deg", "CL_end", "CD_end", "Cm_end")})

sr = ref["series"]
tr = np.array(sr["t"])
print(f"ref: n={len(tr)} t=[{tr[0]:.5g},{tr[-1]:.5g}]")

# independent alignment: nearest ref time in the overlap, drop reference artifact points
mask = (tr >= to[0] - 1e-12) & (tr <= to[-1] + 1e-12)
idxs = np.where(mask)[0]
keep = [i for i in idxs if abs(sr["CL"][i]) <= 5.0 and abs(sr["CD"][i]) <= 5.0]
print(f"aligned ref points={len(idxs)}, after |CL|,|CD|<=5 filter={len(keep)} (dropped {len(idxs)-len(keep)})")


def interp_ours(tq):
    out = {}
    for k in ("CL", "CD", "Cm"):
        out[k] = np.interp(tq, to, np.array(so[k]))
    return out


tq = tr[keep]
o = interp_ours(tq)
for k in ("CL", "CD", "Cm"):
    r = np.array(sr[k])[keep]
    e = o[k] - r
    rmse = float(np.sqrt(np.mean(e * e)))
    mae = float(np.mean(np.abs(e)))
    bias = float(np.mean(e))
    corr = float(np.corrcoef(r, o[k])[0, 1])
    print(f"{k}: n={len(tq)} RMSE={rmse:.5f} MAE={mae:.5f} max|e|={np.max(np.abs(e)):.5f} bias={bias:+.5f} corr={corr:.5f}")

# summary checks against reference metrics
cl = np.array(sr["CL"]); al = np.array(sr["alpha_deg"]); am = int(np.argmax(np.where(mask, cl, -1e300)))
print(f"ref: CL_max={cl[am]:.5f} alpha_at_max={al[am]:.3f} t_at_max={tr[am]:.5f}")
c = np.array(so["CL"]); am2 = int(np.argmax(c))
print(f"ours: CL_max={c[am2]:.5f} alpha_at_max={so['alpha_deg'][am2]:.3f} t_at_max={to[am2]:.5f}")
