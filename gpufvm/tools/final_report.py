"""Final-run report generator: reads the gpufvm formal-run JSON + log and prints:
 - triplecheck lines (t, Umax, N, torque_ratio, alpha_oob, mass_err)
 - Umax trajectory + decay fit (t>=50) vs viscous scale
 - torque ratio trajectory + plateau
 - dip window metrics (M_pre, dip_t, dip_ratio)
Usage: python final_report.py runs/p2mid_full_t243_final.json [logfile]
"""
import json
import re
import sys

REF_PRE = 1.39591e-4


def main():
    js = sys.argv[1]
    d = json.load(open(js))
    r = d.get("data", [])
    print("rows=%d t_end=%.3f" % (len(r), r[-1][0] if r else -1))
    for k in (0.5, 1, 5, 10, 20, 50, 100, 120, 150, 200, 240, 243):
        m = [x for x in r if x[0] >= k]
        if m:
            print("  t>=%5.1f Umax=%.4g Co=%.3f dt=%.2e" % (k, m[0][8], m[0][6], m[0][1]))
    # decay fit over t>=50
    import math
    sel = [x for x in r if 50.0 <= x[0] <= r[-1][0] and x[8] > 0]
    if len(sel) > 10:
        n = len(sel)
        ts = [x[0] for x in sel]
        us = [math.log(x[8]) for x in sel]
        mt = sum(ts) / n; mu = sum(us) / n
        a = sum((t - mt) * (u - mu) for t, u in zip(ts, us)) / sum((t - mt) ** 2 for t in ts)
        print("decay fit t>=50: exponent=%.4g tau=%.3g s" % (a, -1.0 / a if a else 0))
    fr = d.get("forces", {}).get("shell")
    if fr:
        tt, mz = fr["t"], fr["Mz"]
        pre = [m for t, m in zip(tt, mz) if 100.7 <= t <= 120.6]
        post = [(t, m) for t, m in zip(tt, mz) if 122.983 <= t <= 142.933]
        if pre and post:
            mp = sum(pre) / len(pre)
            dt, dm = min(post, key=lambda kv: abs(kv[1]))
            print("dip: M_pre=%.4e dip_t=%.2f dip_min=%.4e dip_ratio=%.5f load_vs_old_ref=%.3f" % (
                mp, dt, dm, abs(mp) / abs(dm), abs(mp) / REF_PRE))
    s = d.get("summary", {})
    print("summary: alpha=[%s,%s] drift=%.3g %%/s mass_err=%.4g%% Co_max=%.3g" % (
        s.get("alpha_min"), s.get("alpha_max"), s.get("drift_pct_per_s", 0),
        (s.get("mass", 0) - s.get("mass0", 0)) / max(s.get("mass0", 1), 1e-30) * 100.0, s.get("Co_max", 0)))


if __name__ == "__main__":
    main()
