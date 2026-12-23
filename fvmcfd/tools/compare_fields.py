"""Compare fvmcfd OpenFOAM-format time-directory fields with a reference OpenFOAM output.

Usage: compare_fields.py --ours <dir> --ref <dir> --time 0.08 [--fields k,omega,nut,U,p]
Both directories contain OpenFOAM ASCII volScalarField / volVectorField files.
Internal fields only (cell order = polyMesh cell index, identical for both).
"""
import argparse, re
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--ours", required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--time", default="0.08")
ap.add_argument("--fields", default="k,omega,nut,U,p")
a = ap.parse_args()


def read_internal(path, ncomp):
    txt = open(path, "rb").read().decode("utf-8", errors="replace")
    i = txt.find("internalField")
    if i < 0:
        raise SystemExit(f"no internalField in {path}")
    seg = txt[i:]
    m = re.search(r"internalField\s+uniform\s+(\(([^)]*)\)|([^\s;]+))\s*;", seg)
    if m:
        if ncomp == 1:
            v = float(m.group(2) if m.group(2) is not None else m.group(3))
            return np.full(1, v)  # caller expands to ref size
        vals = np.array(m.group(2).split(), dtype=float)
        return vals.reshape(1, ncomp)
    m = re.search(r"internalField\s+nonuniform\s+List<(scalar|vector)>\s*(\d+)\s*\(\s*", seg)
    if not m:
        raise SystemExit(f"unsupported internalField in {path}")
    n = int(m.group(2))
    start = m.end()
    if ncomp == 1:
        end = seg.find(")", start)
        nums = np.array(seg[start:end].replace("\n", " ").split(), dtype=float)
        if nums.size != n:
            raise SystemExit(f"{path}: expected {n} scalars, got {nums.size}")
        return nums
    vecs = re.findall(r"\(\s*([^()]+?)\s*\)", seg[start:start + 220 * n + 2000])
    arr = np.array([[float(x) for x in v.split()] for v in vecs[:n]], dtype=float)
    if arr.shape[0] != n:
        raise SystemExit(f"{path}: expected {n} vectors, got {arr.shape[0]}")
    return arr


for fld in a.fields.split(","):
    ncomp = 3 if fld == "U" else 1
    po = f"{a.ours}/{a.time}/{fld}"
    pr = f"{a.ref}/{a.time}/{fld}"
    try:
        fo = read_internal(po, ncomp)
        fr = read_internal(pr, ncomp)
    except SystemExit as e:
        print(f"{fld}: skipped ({e})")
        continue
    if fo.shape[0] == 1 and fr.shape[0] != 1:
        fo = np.repeat(fo, fr.shape[0], axis=0)
    if fr.shape[0] == 1 and fo.shape[0] != 1:
        fr = np.repeat(fr, fo.shape[0], axis=0)
    if fo.shape != fr.shape:
        print(f"{fld}: shape mismatch {fo.shape} vs {fr.shape}")
        continue
    d = fo - fr
    nb = np.linalg.norm(fr)
    rel = np.linalg.norm(d) / (nb if nb > 0 else 1.0)
    # cell-wise correlation over all components
    x = fr.reshape(-1); y = fo.reshape(-1)
    corr = np.corrcoef(x, y)[0, 1] if np.std(x) > 0 and np.std(y) > 0 else float("nan")
    print(f"{fld:5s}: n={fo.shape[0]:6d} comp={ncomp} | ref mean={fr.mean():.6g} min={fr.min():.3g} max={fr.max():.3g} | "
          f"ours mean={fo.mean():.6g} min={fo.min():.3g} max={fo.max():.3g} | relL2={rel:.4f} corr={corr:.4f}")
    if fld == "U":
        m = np.linalg.norm(fo, axis=1) > 1e-3
        print(f"       |U|>1e-3 cells: {m.sum()}/{len(m)}")
