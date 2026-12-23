"""Gate-3 (C7-style) conservation & hygiene report from gpufvm run JSONs.

Usage: python gate3_check.py runs/gate1_poiseuille.json runs/p2mid_warm30_nc4.json ...
Prints per-file: alpha bounds, volume drift (%/s), mass change, continuity residual, Co, clamp,
lambda bounds, nu clipped fraction, sigma range; PASS/FAIL on the 0.1%/s drift and alpha-in-[0,1].
"""
import json
import sys

def report(path):
    d = json.load(open(path))
    s = d.get("summary", {})
    data = d.get("data", [])
    t0 = data[0][0] if data else 0.0
    elapsed = max((data[-1][0] - t0) if data else 0.0, 1e-30)
    amin = min(r[2] for r in data) if data else s.get("alpha_min", 0)
    amax = max(r[3] for r in data) if data else s.get("alpha_max", 0)
    drift_final = s.get("drift_pct_per_s", 0.0)
    drift_max = s.get("drift_max_abs_pct_per_s", 0.0)
    mass0 = s.get("mass0", 0.0)
    mass = s.get("mass", 0.0)
    dmass = (mass - mass0) / mass0 * 100.0 if mass0 else 0.0
    divmax = max((r[9] for r in data), default=0.0)
    co = max((r[6] for r in data), default=0.0)
    aco = max((r[7] for r in data), default=0.0)
    s_drift = abs(drift_final) <= 0.1 or abs(drift_max) <= 0.1
    s_alpha = (amin >= -1e-6) and (amax <= 1.0 + 1e-6)
    ok = s_drift and s_alpha
    print("== %s" % path)
    print("   t: %.6g .. %.6g (%d rows)  cells=%s" % (t0, data[-1][0] if data else 0.0, len(data), d.get("meta", {}).get("cells")))
    print("   alpha: [%.6g, %.6g]   alpha_vol %.6g -> %.6g" % (amin, amax, s.get("alpha_vol0", 0.0), s.get("alpha_vol", 0.0)))
    print("   drift: final %.3g %%/s  max|.| %.3g %%/s   [%s]" % (drift_final, drift_max, "PASS" if s_drift else "FAIL (>0.1%/s)"))
    print("   mass: %.6g -> %.6g (%.3g %%)" % (mass0, mass, dmass))
    print("   continuity: max|div phi| = %.3g 1/s   Co_max %.3g  alphaCo_max %.3g" % (divmax, co, aco))
    print("   clamp: %d   lambda: [%.4g, %.4g] mean %.4g" % (s.get("clamped_count", 0), s.get("lam_min", 0.0), s.get("lam_max", 0.0), s.get("lam_mean", 0.0)))
    print("   nu clipped frac: %s   sigma(Pa): %s / %s / %s (min/med/max)" % (
        ("%.4g" % s["nu_clipped_frac"]) if "nu_clipped_frac" in s else "n/a",
        ("%.4g" % s["sigma_min"]) if "sigma_min" in s else "n/a",
        ("%.4g" % s["sigma_median"]) if "sigma_median" in s else "n/a",
        ("%.4g" % s["sigma_max"]) if "sigma_max" in s else "n/a"))
    print("   gate3: %s (alpha bounds %s, drift %s)" % ("PASS" if ok else "FAIL",
                                                        "ok" if s_alpha else "FAIL", "ok" if s_drift else "FAIL"))
    sv = survival(d)
    if sv:
        print("   survival: umax max %.4g -> final %.4g (ratio %.4g, alive=%s)" % (
            sv.get("umax_max", 0), sv.get("umax_final", 0), sv.get("umax_decay_ratio", 0), sv.get("alive_umax")))
        if "dip_ratio" in sv:
            print("      M_pre=%.4e dip_t=%.1f dip_min=%.4e dip_ratio=%.5f load_vs_anchor=%.3f (event=%s load=%s)" % (
                sv["M_pre"], sv["dip_t"], sv["dip_min"], sv["dip_ratio"], sv["load_ratio_vs_anchor"],
                sv.get("alive_event"), sv.get("alive_load")))
        alive = all(v for k, v in sv.items() if k.startswith("alive_"))
        print("      survival: %s" % ("PASS" if alive else "FAIL (dead field / no event / load off-band)"))
    return ok


def survival(d):
    """存活三查（与守恒闸分开）：Umax 衰减、特征事件（dip）、载荷绝对带。"""
    data = d.get("data", [])
    if not data:
        return {"ok": None, "note": "no data"}
    umax = [r[8] for r in data]
    t = [r[0] for r in data]
    umax_max = max(umax)
    umax_final = umax[-1]
    decay = (umax_final / umax_max) if umax_max > 0 else 1.0
    alive_umax = decay >= 0.10          # 末态 Umax 至少留 10% 峰值
    fr = d.get("forces", {}).get("shell")
    out = {"umax_max": umax_max, "umax_final": umax_final, "umax_decay_ratio": decay,
           "alive_umax": alive_umax}
    if fr:
        tt, mz = fr["t"], fr["Mz"]
        pre = [m for x, m in zip(tt, mz) if 100.7 <= x <= 120.6]
        post10 = [(x, m) for x, m in zip(tt, mz) if 122.983 <= x <= 142.933]
        if pre and post10:
            mpre = sum(pre) / len(pre)
            dip_t, dip_v = min(post10, key=lambda kv: abs(kv[1]))
            ratio = abs(mpre) / abs(dip_v) if dip_v else None
            out.update({"M_pre": mpre, "dip_t": dip_t, "dip_min": dip_v, "dip_ratio": ratio,
                        "load_ratio_vs_anchor": abs(mpre) / 1.39591e-4})
            out["alive_event"] = (ratio is not None and ratio > 1.05)
            out["alive_load"] = out["load_ratio_vs_anchor"] >= 0.5
    return out


if __name__ == "__main__":
    res = [report(p) for p in sys.argv[1:]]
    print("ALL PASS" if all(res) else "SOME FAIL")
