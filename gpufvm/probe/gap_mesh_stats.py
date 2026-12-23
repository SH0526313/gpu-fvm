import numpy as np, re

# gap-region mesh stats for p2mid_r20 (2D polyMesh, ASCII)  — read-only
case = r"D:\_c_offload\default-workspace\fleet3\work\lagrangian\gpufvm\cases\p2mid_r20\constant\polyMesh"

def body_after_count(path):
    txt = open(path, "r", errors="ignore").read()
    m = re.search(r"(\d+)\s*\(", txt)
    n = int(m.group(1)); b = txt[m.end():]
    depth = 1; i = 0
    while depth:
        c = b[i]
        if c == "(": depth += 1
        elif c == ")": depth -= 1
        i += 1
    return n, b[:i-1]

pn, pbody = body_after_count(case + r"\points")
pts = np.array([[float(x) for x in m.groups()] for m in
                re.finditer(r"\(\s*([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s*\)", pbody)])
_, own_b = body_after_count(case + r"\owner")
own = np.array([int(x) for x in own_b.split()])
_, nb_b = body_after_count(case + r"\neighbour")
nb = np.array([int(x) for x in nb_b.split()])
_, fb = body_after_count(case + r"\faces")
faces = [[int(x) for x in m.group(2).split()] for m in
         re.finditer(r"\(\s*(\d+)\s*((?:\s*\d+)+)\s*\)", fb)]
nCells = int(own.max()) + 1
nb_of_face = -np.ones(len(own), dtype=int)
nb_of_face[:len(nb)] = nb
cell_pts = [set() for _ in range(nCells)]
for fi, f in enumerate(faces):
    cell_pts[own[fi]].update(f)
    if nb_of_face[fi] >= 0:
        cell_pts[nb_of_face[fi]].update(f)
C = np.array([pts[list(s)].mean(axis=0) for s in cell_pts])
print("points", len(pts), "faces", len(faces), "cells", nCells)

Rb, Rin = 0.02, 0.0488
Cb = np.array([0.00773, -0.02694])
gap = Rin - np.linalg.norm(Cb) - Rb
r_b = np.linalg.norm(C[:, :2] - Cb, axis=1)
r_o = np.linalg.norm(C[:, :2], axis=1)
d_wall = np.minimum(r_b - Rb, Rin - r_o)   # fluid cells: >= 0
print("full gap %.4f mm, half %.4f mm" % (gap*1000, gap*500))
print("inscribed radius: max %.3f mm p99 %.3f mm p50 %.3f mm p1 %.4f mm" % tuple(
    np.percentile(d_wall, [100, 99, 50, 1])*1000))
for thr in (gap, 0.0005, 0.0003, 0.0002, 0.0001):
    print("cells d_wall < %6.3f mm: %5d" % (thr*1000, (d_wall < thr).sum()))
# throat wedge: within +-25 deg of throat direction, between ball surf and shell
u = Cb/np.linalg.norm(Cb)
rel = C[:, :2] - Cb
cosang = (rel @ u)/np.maximum(np.linalg.norm(rel, axis=1), 1e-12)
wedge = cosang > np.cos(np.radians(25))
inlayer = wedge & (r_b - Rb < gap*1.05) & (r_b > Rb)
print("cells inside gap layer at throat wedge (h<0.773mm, ±25deg):", inlayer.sum())
if inlayer.sum():
    ds = np.sort(r_b[inlayer] - Rb)
    print("radial spread of gap-layer cell centers mm:", np.round(ds*1000, 4)[:20])
# radial layers count across gap at throat
layers = np.unique(np.round((r_b[inlayer]-Rb)/0.0002))
print("approx radial layers (0.2mm bins across gap):", len(layers))
# tangential extent of the near-gap zone
print("gap-layer d_ball percentiles mm:", np.round(np.percentile(r_b[inlayer]-Rb, [0,25,50,75,100])*1000,4))
