"""Analyze a gpufvm full-run JSON (0..243.4733 s) against the p2mid anchor metrics.

Usage: python analyze_anchor.py runs/p2mid_full_t243.json [--of <p2mid case dir>]
Computes dip_ratio = |mean Mz_pre| / min|Mz_post10| with the anchor time table
(T_S1=120.7, T_STALL=2.2333, T_S2=122.9333, T_R2=186.7, T_M2=246.72), plus the
stall-window (120.7..123.0) shape, and optionally the OF reference values.
"""
import json
import re
import sys
from pathlib import Path

META = {"T_S1": 120.7, "T_STALL": 2.2333, "T_S2": 122.9333, "T_R2": 186.7, "T_M2": 246.72,
        "END": 243.4733}


def win(t, mz, a, b):
    return [m for tt, m in zip(t, mz) if a <= tt <= b]


def mean(x):
    return sum(x) / len(x) if x else None


def stats(t, mz, label):
    pre = win(t, mz, META["T_S1"] - 20, META["T_S1"] - 0.1)
    cre = win(t, mz, META["T_S1"] + 0.02, META["T_S1"] + 0.01 + META["T_STALL"])
    post10 = win(t, mz, META["T_S2"] + 0.05, META["T_S2"] + 20)
    post = win(t, mz, META["T_R2"] + 0.05, META["T_R2"] + 10)
    med = win(t, mz, META["T_M2"] - 10, META["T_M2"])
    mp, mc, mpo, mm = mean(pre), mean(cre), mean(post), mean(med)
    mmin = min((abs(x) for x in post10), default=None)
    print("[%s] n_rows=%d t=[%.3f, %.3f]" % (label, len(t), t[0], t[-1]))
    print("  M_pre(100.7..120.6)=%s n=%d" % (("%.5e" % mp) if mp is not None else "n/a", len(pre)))
    print("  M_creep(stall)=%s n=%d" % (("%.5e" % mc) if mc is not None else "n/a", len(cre)))
    print("  M_post(186.75..196.7)=%s" % (("%.5e" % mpo) if mpo is not None else "n/a"))
    print("  M_med= %s" % (("%.5e" % mm) if mm is not None else "n/a"))
    print("  M_dip_min(post10 122.98..142.93)=%s" % (("%.5e" % mmin) if mmin is not None else "n/a"))
    dr = (abs(mp) / mmin) if (mp is not None and mmin) else None
    print("  dip_ratio = %s   (anchor 1.14138)" % (("%.5f" % dr) if dr else "n/a"))
    if mp and mpo:
        print("  ratio_M = %.4f (anchor 1.147)" % (mp / mpo))
    # stall shape: values around T_S1..T_S2
    print("  stall window (1 s bins):")
    for a in [110, 115, 118, 120, 120.7, 121.0, 121.5, 122.0, 122.5, 122.9, 123.0, 123.5, 125.0]:
        v = win(t, mz, a, a + 0.5)
        print("    t=%.1f..%.1f  mean=%s n=%d" % (a, a + 0.5, ("%.4e" % mean(v)) if v else "n/a", len(v)))
    return dr


def gpu_series(path):
    d = json.load(open(path))
    fr = d.get("forces", {}).get("shell")
    if fr is None:
        raise SystemExit("no forces.shell in " + path)
    return fr["t"], fr["Mz"], d


def of_series(case_dir):
    files = sorted(Path(case_dir).glob("postProcessing/forces_shell/*/forces.dat"),
                   key=lambda p: float(p.parent.name) if re.match(r"^[0-9.]+$", p.parent.name) else -1)
    rows = []
    for f in files:
        for ln in f.read_text(errors="ignore").splitlines():
            if not ln.strip() or ln.startswith("#"):
                continue
            n = [float(x) for x in re.findall(r"[-+0-9.eE]+", ln.replace("(", " ").replace(")", " "))]
            if len(n) < 13:
                continue
            if rows and n[0] <= rows[-1][0]:
                continue
            rows.append((n[0], n[9] + n[12]))
    return [r[0] for r in rows], [r[1] for r in rows]


if __name__ == "__main__":
    t, mz, d = gpu_series(sys.argv[1])
    s = d.get("summary", {})
    print("summary: final_t=%s alpha_min=%s alpha_max=%s drift=%s Co_max=%s" % (
        s.get("final_t"), s.get("alpha_min"), s.get("alpha_max"), s.get("drift_pct_per_s"), s.get("Co_max")))
    stats(t, mz, "GPU")
    if "--of" in sys.argv:
        ot, omz = of_series(sys.argv[sys.argv.index("--of") + 1])
        stats(ot, omz, "OF")
