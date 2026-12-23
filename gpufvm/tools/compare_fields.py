"""Compare gpufvm-written fields (--write-fields <dir>) with an OpenFOAM time directory.

Usage: python compare_fields.py <foam_time_dir> <gpu_fields_dir> [tname]
Reads internalField of alpha.water, U, p_rgh from both; prints RMS / max differences.
"""
import re
import sys
from pathlib import Path


def parse_internal(path, vector=False):
    txt = Path(path).read_text()
    i = txt.find("internalField")
    if i < 0:
        raise ValueError("no internalField in " + str(path))
    seg = txt[i:]
    if "uniform" in seg[:60] and "nonuniform" not in seg[:60]:
        m = re.search(r"uniform\s+([^;]+);", seg)
        v = m.group(1).strip()
        if vector:
            nums = [float(x) for x in re.findall(r"[-+0-9.eE]+", v)]
            return [tuple(nums[:3])]
        return [float(v)]
    m = re.search(r"nonuniform\s+List<\w+>\s+(\d+)\s*\(", seg)
    n = int(m.group(1))
    body = seg[m.end():]
    end = body.find("\n)")
    toks = body[:end].replace("(", " ").replace(")", " ").split()
    if vector:
        vals = [(float(toks[3 * k]), float(toks[3 * k + 1]), float(toks[3 * k + 2])) for k in range(n)]
    else:
        vals = [float(toks[k]) for k in range(n)]
    return vals


def main():
    fdir = Path(sys.argv[1])
    gdir = Path(sys.argv[2])
    tname = sys.argv[3] if len(sys.argv) > 3 else None
    if tname is None:
        # pick the single numeric subdir of gdir
        subs = [p for p in gdir.iterdir() if p.is_dir()]
        tname = subs[0].name if subs else ""
    gsub = gdir / tname

    a1 = parse_internal(fdir / "alpha.water")
    a2 = parse_internal(gsub / "alpha.water")
    n = min(len(a1), len(a2))
    da = [a1[i] - a2[i] for i in range(n)]
    print("alpha: n=%d  RMS diff=%.3e  max|d|=%.3e  mean OF=%.5f  mean GPU=%.5f"
          % (n, (sum(x * x for x in da) / n) ** 0.5, max(abs(x) for x in da),
             sum(a1) / n, sum(a2) / n))
    u1 = parse_internal(fdir / "U", vector=True)
    u2 = parse_internal(gsub / "U", vector=True)
    du2 = 0.0
    umax = 0.0
    dmax = 0.0
    for i in range(n):
        d = tuple(u1[i][k] - u2[i][k] for k in range(3))
        m = sum(x * x for x in d)
        du2 += m
        dmax = max(dmax, m ** 0.5)
        umax = max(umax, sum(x * x for x in u1[i]) ** 0.5)
    print("U:     RMS diff=%.3e  max|dU|=%.3e  |U|max OF=%.4g" % ((du2 / n) ** 0.5, dmax, umax))
    p1 = parse_internal(fdir / "p_rgh")
    p2 = parse_internal(gsub / "p_rgh")
    dp = [p1[i] - p2[i] for i in range(n)]
    print("p_rgh: RMS diff=%.3e  max|d|=%.3e  range OF [%.4g, %.4g]  GPU [%.4g, %.4g]"
          % ((sum(x * x for x in dp) / n) ** 0.5, max(abs(x) for x in dp),
             min(p1[:n]), max(p1[:n]), min(p2[:n]), max(p2[:n])))


if __name__ == "__main__":
    main()
