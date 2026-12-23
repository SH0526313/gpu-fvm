"""C-leg comparison per M2 criterion: 30 s Umax trajectory
baseline = re-exam run p2mid_ca01_airvisc_t243.json (nCorr=2, PTOL=1e-2, cA=0.1, airvisc 3e-4)
legs     = cleg_ncorr6_ptol1e-4_30s.json / cleg_ncorr6_ptol1e-3_30s.json
Criterion: 30 s Umax raised >2x => under-solved case confirmed; no move => physics suspicion.
"""
import json
import os

BASE = r"D:\_c_offload\default-workspace\fleet3\work\lagrangian\gpufvm\runs"


def load(name):
    p = os.path.join(BASE, name)
    if not os.path.exists(p):
        return None
    return json.load(open(p))["data"]


def at(r, t):
    return min(r, key=lambda x: abs(x[0] - t))[8]


def main():
    base = load("p2mid_ca01_airvisc_t243.json")
    print("baseline (nCorr2/PTOL1e-2, first 30 s):")
    for t in (1, 2, 5, 10, 15, 20, 25, 29.5):
        print("  t=%5.1f Umax=%.4g" % (t, at(base, t)))
    for leg in ("cleg_ncorr6_ptol1e-4_30s.json", "cleg_ncorr6_ptol1e-3_30s.json"):
        r = load(leg)
        if r is None:
            print(leg, "missing")
            continue
        print(leg, "rows", len(r), "t_end", r[-1][0])
        for t in (1, 2, 5, 10, 15, 20, 25, 29.5):
            ub = at(base, t); ul = at(r, t)
            print("  t=%5.1f Umax=%8.4g  ratio_vs_base=%.3f" % (t, ul, ul / ub if ub else 0))


if __name__ == "__main__":
    main()
