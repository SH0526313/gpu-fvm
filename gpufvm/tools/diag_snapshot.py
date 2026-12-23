"""Pressure/velocity diagnostics from gpufvm --write-fields snapshots (around the 5.2 s event).

Usage: python diag_snapshot.py <snap_root> <json_with_fields> [t1 t2 ...]
Prints per snapshot: p_rgh min/max location & alpha there, Umax location & alpha, gas-side extremes.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np


def rd_scalar(p):
    s = open(p, errors="ignore").read()
    i = s.find("internalField")
    seg = s[i:]
    m = re.search(r"nonuniform\s+List<scalar>\s+(\d+)\s*\(", seg)
    if m:
        n = int(m.group(1)); body = seg[m.end():]; end = body.find("\n)")
        return np.array([float(x) for x in body[:end].split()])
    m = re.search(r"uniform\s+([-+0-9.eE]+)", seg)
    v = float(m.group(1)); return np.full(1, v)


def rd_vector(p):
    s = open(p, errors="ignore").read()
    i = s.find("internalField"); seg = s[i:]
    m = re.search(r"nonuniform\s+List<vector>\s+(\d+)\s*\(", seg)
    n = int(m.group(1)); body = seg[m.end():]; end = body.find("\n)")
    toks = body[:end].replace("(", " ").replace(")", " ").split()
    return np.array([[float(toks[3 * k]), float(toks[3 * k + 1]), float(toks[3 * k + 2])] for k in range(n)])


def main():
    root = Path(sys.argv[1])
    js = json.load(open(sys.argv[2]))
    F = js["fields"]
    Cx = np.array(F["Cx"]); Cy = np.array(F["Cy"])
    names = sorted([d for d in root.iterdir() if d.is_dir()], key=lambda d: float(d.name))
    for d in names:
        a = rd_scalar(d / "alpha.water")
        p = rd_scalar(d / "p_rgh")
        U = rd_vector(d / "U")
        um = np.sqrt((U ** 2).sum(1))
        iu = int(um.argmax()); ipmax = int(p.argmax()); ipmin = int(p.argmin())
        gas = a < 0.05
        liq = a > 0.95
        print("t=%s  n=%d mean_alpha=%.4f" % (d.name, len(a), a.mean()))
        print("  p_rgh: min %.4g @cell %d (%.4g,%.4g) a=%.3g | max %.4g @cell %d (%.4g,%.4g) a=%.3g | span %.4g" % (
            p[ipmin], ipmin, Cx[ipmin], Cy[ipmin], a[ipmin],
            p[ipmax], ipmax, Cx[ipmax], Cy[ipmax], a[ipmax], p.max() - p.min()))
        print("  Umax %.4g @cell %d (%.4g,%.4g) a=%.3g p=%.4g nu=%s" % (
            um[iu], iu, Cx[iu], Cy[iu], a[iu], p[iu], "%.3g" % rd_scalar(d / "nu.water")[iu]))
        print("  gas cells %d  liquid cells %d" % (int(gas.sum()), int(liq.sum())))


if __name__ == "__main__":
    main()
