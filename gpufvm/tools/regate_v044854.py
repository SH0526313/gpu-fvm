"""Re-derive GATE1/GATE2 from archived JSON telemetry with the v044854 criteria:
 - sustained Umax after 50 s = max over blocks of block-median (block = 200 samples)
 - spike_max reported separately
Usage: python regate_v044854.py [json ...]
"""
import json
import os
import statistics
import sys

BASE = r"D:\_c_offload\default-workspace\fleet3\work\lagrangian\gpufvm\runs"
DEFAULT = ["p2mid_full_t243_final.json", "p2mid_ca01_airvisc_t243.json",
           "pref_current_243.json", "final2_prefnew_ca01airvisc_t243.json"]


def regate(path):
    d = json.load(open(path))
    r = d["data"]
    umax0 = r[0][8]
    u50 = [x[8] for x in r if x[0] >= 50.0]
    meds = [statistics.median(u50[i:i + 200]) for i in range(0, len(u50), 200)]
    sustained = max(meds) if meds else 0.0
    spike = max(u50) if u50 else 0.0
    evaluated = r[-1][0] >= 50.0
    alive = (not evaluated) or not (umax0 > 0 and sustained < 0.1 * umax0)
    amax = max(x[3] for x in r); amin = min(x[2] for x in r)
    mass_err = max(abs(x[10] - d["summary"]["mass0"]) / max(d["summary"]["mass0"], 1e-30) * 100.0 for x in r)
    gate2 = (mass_err <= 1.0) and (amax <= 1.0 + 1e-6) and (amin >= -1e-6)
    return {"file": os.path.basename(path), "steps": len(r), "t_end": r[-1][0],
            "umax0": umax0, "sustained": sustained, "ratio": sustained / umax0 if umax0 else 0,
            "spike_max": spike, "gate1": "PASS" if alive else "FAIL",
            "mass_err_pct": mass_err, "alpha": (amin, amax), "gate2": "PASS" if gate2 else "FAIL"}


if __name__ == "__main__":
    files = sys.argv[1:] or DEFAULT
    for f in files:
        p = f if os.path.exists(f) else os.path.join(BASE, f)
        v = regate(p)
        print("%-40s steps=%d t_end=%.3f umax0=%.4g sustained=%.4g ratio=%.4g spike_max=%.4g "
              "GATE1=%s | mass_err=%.4g%% alpha=[%.4g,%.4g] GATE2=%s" % (
                  v["file"], v["steps"], v["t_end"], v["umax0"], v["sustained"], v["ratio"],
                  v["spike_max"], v["gate1"], v["mass_err_pct"], v["alpha"][0], v["alpha"][1], v["gate2"]))
