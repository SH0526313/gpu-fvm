"""Anchor f3 metric (dip_ratio) ported from vofs2/post_vofs2.py for both OF forces.dat and gpufvm JSON.

OF:  python anchor_metrics.py --of <caseDir> [--meta <CASE_META>]
GPU: python anchor_metrics.py --gpu <gpufvm_run.json> --meta <CASE_META>

Windows (from CASE_META): pre = [T_S1-20, T_S1-0.1]; post10 = [T_S2+0.05, T_S2+20]
dip_ratio = |mean(Mz_pre)| / min|Mz_post10|.
"""
import argparse
import json
import math
import re
from pathlib import Path

DEFAULT_META = {"T_RAMP": 0.5, "T_S1": 120.7, "T_STALL": 2.2333, "T_S2": 122.9333,
                "T_R2": 186.7, "T_M2": 246.72, "END": 243.4733, "TAU_LAM": 2.5,
                "W1": 0.131668, "W_MED": 0.1664, "W_CREEP": 0.026}


def parse_of_forces(case):
    rows = []
    for f in sorted(Path(case).glob("postProcessing/forces_shell/*/forces.dat"),
                    key=lambda p: float(p.parent.name) if re.match(r"^[0-9.]+$", p.parent.name) else -1):
        for ln in f.read_text(errors="ignore").splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            nums = [float(x) for x in re.findall(r"[-+0-9.eE]+", ln.replace("(", " ").replace(")", " "))]
            if len(nums) < 13:
                continue
            t = nums[0]
            # forces(pressure 3, viscous 3) moments(pressure 3, viscous 3)
            mz = nums[9] + nums[12]
            if rows and t <= rows[-1][0]:
                continue
            rows.append((t, mz))
    return rows


def load_series(args):
    if args.of:
        return parse_of_forces(args.of)
    d = json.load(open(args.gpu))
    fr = d.get("forces", {})
    a = fr.get(args.patch)
    if a is None:
        print("no forces for patch", args.patch, "available:", list(fr.keys()))
        return []
    return list(zip(a["t"], a["Mz"]))


def f3(rows, b):
    t = [r[0] for r in rows]
    mz = [r[1] for r in rows]

    def win(a, c):
        return [m for tt, m in zip(t, mz) if a <= tt <= c]

    pre = win(b["T_S1"] - 20, b["T_S1"] - 0.1)
    cre = win(b["T_S1"] + 0.02, b["T_S1"] + 0.01 + b["T_STALL"])
    post10 = win(b["T_S2"] + 0.05, b["T_S2"] + 20)
    post = win(b["T_R2"] + 0.05, b["T_R2"] + 10)
    med = win(b["T_M2"] - 10, b["T_M2"])
    mean = lambda x: sum(x) / len(x) if x else None
    mp, mc, mpo, mm = mean(pre), mean(cre), mean(post), mean(med)
    mmin = min((abs(x) for x in post10), default=None)
    out = {"M_pre": mp, "M_creep": mc, "M_post": mpo, "M_med": mm, "n_pre": len(pre),
           "M_dip_min": mmin, "dip_ratio": (abs(mp) / mmin) if (mp is not None and mmin) else None,
           "ratio_M": (mp / mpo) if (mp is not None and mpo) else None}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--of", default=None)
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--meta", default=None)
    ap.add_argument("--patch", default="shell")
    args = ap.parse_args()
    b = dict(DEFAULT_META)
    if args.meta and Path(args.meta).exists():
        b.update(json.loads(Path(args.meta).read_text()))
    rows = load_series(args)
    print("series rows:", len(rows), "t range:", (rows[0][0], rows[-1][0]) if rows else None)
    out = f3(rows, b)
    for k, v in out.items():
        print("  %-10s %s" % (k, ("%.6g" % v) if isinstance(v, float) else v))
