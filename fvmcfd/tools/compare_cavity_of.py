"""Compare fvmcfd cavity centerline profiles ({profile_u.csv, profile_v.csv})
against an OpenFOAM time directory U field on our generated structured 2D cavity mesh."""
import argparse, re, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--profile-dir", required=True)
ap.add_argument("--of-case", required=True)
ap.add_argument("--time", default="0.5")
ap.add_argument("--nx", type=int, default=32)
a = ap.parse_args()

txt = open(f"{a.of_case}/{a.time}/U").read()
i = txt.index("internalField")
head = txt[i:txt.index("boundaryField", i)]
vecs = re.findall(r"\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)", head[head.index("(") + 1:])
U = np.array(vecs, dtype=float)
n = a.nx
j0 = n // 2 - 1
i0 = n // 2 - 1
us = U[i0::n, 0]                      # vertical centerline (fixed column)
vs = U[j0 * n:(j0 + 1) * n, 1]        # horizontal centerline (fixed row)
ys = (np.arange(n) + 0.5) / n
xs = ys
mu = np.loadtxt(f"{a.profile_dir}/profile_u.csv", delimiter=",", skiprows=1)
mv = np.loadtxt(f"{a.profile_dir}/profile_v.csv", delimiter=",", skiprows=1)
ui = np.interp(ys, mu[:, 0], mu[:, 1])
vi = np.interp(xs, mv[:, 0], mv[:, 1])


def rms(x):
    return float(np.sqrt(np.mean(x * x)))


print(f"u-centerline: RMSE={rms(ui - us):.5g} max|OF|={np.max(np.abs(us)):.5g} max|fvmcfd|={np.max(np.abs(ui)):.5g}")
print(f"v-centerline: RMSE={rms(vi - vs):.5g} max|OF|={np.max(np.abs(vs)):.5g} max|fvmcfd|={np.max(np.abs(vi)):.5g}")
print(f"u rel RMSE = {rms(ui-us)/max(np.max(np.abs(us)),1e-30):.4%}, v rel RMSE = {rms(vi-vs)/max(np.max(np.abs(vs)),1e-30):.4%}")
