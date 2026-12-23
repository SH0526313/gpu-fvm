# -*- coding: utf-8 -*-
"""Rebuild the 2D p2mid case with the md-final geometry: shell R_in=48.8 mm, steel ball R=20 mm @ (0,-19 mm),
min gap 9.8 mm (no throat). 2D single-layer slice DZ=1 mm, nth=669 x NR=12 cells.

Output: gpufvm/cases/p2mid_r20/  (polyMesh + 0/ + constant + system cloned from vofs2_p2mid)
"""
import math, os, shutil, json, sys

HERE = os.path.dirname(os.path.abspath(__file__))
GPU = os.path.dirname(HERE)                                  # .../gpufvm
SRC = r"D:\_c_offload\default-workspace\fleet3\work\lagrangian\vofs2\cases\vofs2_p2mid"
DST = os.path.join(GPU, "cases", "p2mid_r20")

R_SHELL = 0.0488
R_BALL = 0.0200
CB = (0.00773, -0.02694)   # ECC=28.03 mm at 16 deg from vertical-down (x=转向侧+)
D_OFF = math.hypot(CB[0], CB[1])
DZ = 0.001
NR = 12
NTH = 669
CLUSTER_A = 0.55
FILL_MM2 = 65.9      # 2D fill area at unit depth = 65.9 cm3 / 1 m

# md omega three segments (video axis), sim axis = video - 4.7667 (matches old T_S1=120.7 & seam)
W_BALL = (0.3306, 0.0702, 0.9533)
RATIO = R_BALL / R_SHELL
W_SHELL = tuple(w * RATIO for w in W_BALL)
T_SEAM_SIM = 120.7
T_STALL_END = 122.933
T_RESUME = 122.963
T_END = 122.963 + (148.0333 - 127.7000)   # 143.2663


def rs(th):
    bu = CB[0] * math.cos(th) + CB[1] * math.sin(th)
    return -bu + math.sqrt(bu * bu - (CB[0] ** 2 + CB[1] ** 2) + R_SHELL ** 2)


def prof(u):
    return u - CLUSTER_A * math.sin(2 * math.pi * u) / (2 * math.pi)


def build():
    # ---- points
    pts = []
    def pid(i, j, k):
        return ((i % NTH) * (NR + 1) + j) * 2 + k
    for i in range(NTH):
        th = 2 * math.pi * i / NTH
        g = rs(th) - R_BALL
        for j in range(NR + 1):
            r = R_BALL + g * prof(j / NR)
            x = CB[0] + r * math.cos(th); y = CB[1] + r * math.sin(th)
            pts.append((x, y, 0.0)); pts.append((x, y, DZ))

    def cell_centre(i, j):
        xs = [pts[pid(i, j, 0)], pts[pid(i + 1, j, 0)], pts[pid(i + 1, j + 1, 0)], pts[pid(i, j + 1, 0)]]
        return (sum(p[0] for p in xs) / 4.0, sum(p[1] for p in xs) / 4.0)

    nC = NTH * NR
    cc = [cell_centre(i, j) for i in range(NTH) for j in range(NR)]

    def cidx(i, j):
        return (i % NTH) * NR + j

    def normal_of(quad):
        # Newell
        nx = ny = nz = 0.0
        for k in range(len(quad)):
            a = pts[quad[k]]; b = pts[quad[(k + 1) % len(quad)]]
            nx += (a[1] - b[1]) * (a[2] + b[2])
            ny += (a[2] - b[2]) * (a[0] + b[0])
            nz += (a[0] - b[0]) * (a[1] + b[1])
        return (nx, ny, nz)

    faces = []       # list of vertex index lists
    owner = []
    neigh = []
    # ---- internal faces (owner < neighbour)
    for i in range(NTH):
        for j in range(NR):
            c1, c2 = cidx(i, j), cidx(i + 1, j)
            quad = [pid(i + 1, j, 0), pid(i + 1, j + 1, 0), pid(i + 1, j + 1, 1), pid(i + 1, j, 1)]
            if c1 < c2:
                o, n = c1, c2
            else:
                o, n = c2, c1
            faces.append(quad); owner.append(o); neigh.append(n)
    for i in range(NTH):
        for j in range(NR - 1):
            o, n = cidx(i, j), cidx(i, j + 1)
            quad = [pid(i, j + 1, 0), pid(i + 1, j + 1, 0), pid(i + 1, j + 1, 1), pid(i, j + 1, 1)]
            faces.append(quad); owner.append(o); neigh.append(n)

    nInt = len(faces)
    # ---- fix orientation: normal must point owner->neighbour
    for f in range(nInt):
        nx, ny, nz = normal_of(faces[f])
        o, n = owner[f], neigh[f]
        dx = cc[n][0] - cc[o][0]; dy = cc[n][1] - cc[o][1]
        if nx * dx + ny * dy < 0:
            faces[f] = faces[f][::-1]

    # ---- boundary faces
    patch_ranges = {}
    def add_patch(name, face_list, own_list):
        s0 = len(faces)
        faces.extend(face_list)
        owner.extend(own_list)
        patch_ranges[name] = (s0, len(face_list))

    # front (z=0): outward normal -z
    front = []
    for i in range(NTH):
        for j in range(NR):
            q = [pid(i, j, 0), pid(i + 1, j, 0), pid(i + 1, j + 1, 0), pid(i, j + 1, 0)]
            front.append(q)
    for k, q in enumerate(front):
        nx, ny, nz = normal_of(q)
        if nz > 0:
            front[k] = q[::-1]
    add_patch("front", front, [cidx(i, j) for i in range(NTH) for j in range(NR)])

    back = []
    for i in range(NTH):
        for j in range(NR):
            q = [pid(i, j, 1), pid(i + 1, j, 1), pid(i + 1, j + 1, 1), pid(i, j + 1, 1)]
            back.append(q)
    for k, q in enumerate(back):
        nx, ny, nz = normal_of(q)
        if nz < 0:
            back[k] = q[::-1]
    add_patch("back", back, [cidx(i, j) for i in range(NTH) for j in range(NR)])

    # shell (outer, j=NR): normal outward from cell (away from ball centre)
    sh = []
    for i in range(NTH):
        q = [pid(i, NR, 0), pid(i + 1, NR, 0), pid(i + 1, NR, 1), pid(i, NR, 1)]
        sh.append(q)
    for k, q in enumerate(sh):
        nx, ny, nz = normal_of(q)
        c = cc[cidx(k, NR - 1)]
        if nx * (c[0] - CB[0]) + ny * (c[1] - CB[1]) < 0:
            sh[k] = q[::-1]
    add_patch("shell", sh, [cidx(i, NR - 1) for i in range(NTH)])

    # innerBall (j=0): normal points from cell towards ball centre
    ib = []
    for i in range(NTH):
        q = [pid(i, 0, 0), pid(i + 1, 0, 0), pid(i + 1, 0, 1), pid(i, 0, 1)]
        ib.append(q)
    for k, q in enumerate(ib):
        nx, ny, nz = normal_of(q)
        c = cc[cidx(k, 0)]
        if nx * (CB[0] - c[0]) + ny * (CB[1] - c[1]) < 0:
            ib[k] = q[::-1]
    add_patch("innerBall", ib, [cidx(i, 0) for i in range(NTH)])

    return pts, faces, owner, neigh, nInt, patch_ranges, cc


def write_polymesh(pts, faces, owner, neigh, nInt, patch_ranges):
    pm = os.path.join(DST, "constant", "polyMesh")
    os.makedirs(pm, exist_ok=True)
    with open(os.path.join(pm, "points"), "w") as f:
        f.write("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class vectorField;\n    object points;\n}\n")
        f.write("%d\n(\n" % len(pts))
        for p in pts:
            f.write("(%.17g %.17g %.17g)\n" % p)
        f.write(")\n")
    with open(os.path.join(pm, "faces"), "w") as f:
        f.write("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class faceList;\n    object faces;\n}\n")
        f.write("%d\n(\n" % len(faces))
        for q in faces:
            f.write("%d(%s)\n" % (len(q), " ".join(str(v) for v in q)))
        f.write(")\n")
    with open(os.path.join(pm, "owner"), "w") as f:
        f.write("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class labelList;\n    object owner;\n}\n")
        f.write("%d\n(\n" % len(owner))
        for x in owner:
            f.write("%d\n" % x)
        f.write(")\n")
    with open(os.path.join(pm, "neighbour"), "w") as f:
        f.write("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class labelList;\n    object neighbour;\n}\n")
        f.write("%d\n(\n" % len(neigh))
        for x in neigh:
            f.write("%d\n" % x)
        f.write(")\n")
    order = ["front", "back", "shell", "innerBall"]
    types = {"front": "empty", "back": "empty", "shell": "wall", "innerBall": "wall"}
    with open(os.path.join(pm, "boundary"), "w") as f:
        f.write("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class polyBoundaryMesh;\n    object boundary;\n}\n")
        f.write("%d\n(\n" % len(order))
        for nm in order:
            s0, n = patch_ranges[nm]
            f.write("    %s\n    {\n        type            %s;\n        nFaces          %d;\n        startFace       %d;\n    }\n"
                    % (nm, types[nm], n, s0))
        f.write(")\n")


def fs_solve():
    """free-surface y so that fluid area below it = FILL_MM2."""
    R = R_SHELL * 1e3; Rb = R_BALL * 1e3; off = D_OFF * 1e3
    def seg(R, yc, y):
        yy = y - yc
        if yy <= -R: return 0.0
        if yy >= R: return math.pi * R * R
        h = R + yy
        return R * R * math.acos((R - h) / R) - (R - h) * math.sqrt(max(0.0, 2 * R * h - h * h))
    yb = CB[1] * 1e3
    lo, hi = -R, R
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if seg(R, 0.0, mid) - seg(Rb, yb, mid) < FILL_MM2: lo = mid
        else: hi = mid
    return mid * 1e-3


def poly_area_frac_below(quad_xy, ycut):
    """area fraction of a convex quad below horizontal line y=ycut"""
    def clip(P, keep_below=True):
        out = []
        n = len(P)
        for i in range(n):
            a = P[i]; b = P[(i + 1) % n]
            fa = a[1] - ycut; fb = b[1] - ycut
            ia = (fa <= 0) if keep_below else (fa >= 0)
            ib = (fb <= 0) if keep_below else (fb >= 0)
            if ia: out.append(a)
            if ia != ib:
                t = fa / (fa - fb)
                out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
        return out
    def area(P):
        s = 0.0
        for i in range(len(P)):
            x1, y1 = P[i]; x2, y2 = P[(i + 1) % len(P)]
            s += x1 * y2 - x2 * y1
        return 0.5 * s
    A = abs(area(quad_xy))
    if A <= 0: return 0.0
    Q = clip(quad_xy, True)
    if len(Q) < 3: return 0.0
    return abs(area(Q)) / A


def omega_table():
    w1, w2, w3 = W_SHELL
    rows = [(0.0, 0.0), (0.5, w1), (T_SEAM_SIM, w1), (T_SEAM_SIM + 0.01, w2),
            (T_STALL_END, w2), (T_RESUME, w3), (T_END, w3)]
    return rows


def write_fields(cc):
    d0 = os.path.join(DST, "0")
    os.makedirs(d0, exist_ok=True)
    # U
    rows = omega_table()
    with open(os.path.join(d0, "U"), "w") as f:
        f.write("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class volVectorField;\n    location \"0\";\n    object U;\n}\n")
        f.write("dimensions [0 1 -1 0 0 0 0];\ninternalField uniform (0 0 0);\nboundaryField\n{\n")
        for nm in ("front", "back"):
            f.write("    %s\n    {\n        type empty;\n        value uniform (0 0 0);\n    }\n" % nm)
        f.write("    shell\n    {\n        type rotatingWallVelocity;\n        origin (0 0 0);\n        axis (0 0 1);\n        omega\n        {\n            type table;\n            values\n            (\n")
        for t, w in rows:
            f.write("                (%.6g %.6g)\n" % (t, w))
        f.write("            );\n        }\n    }\n")
        f.write("    innerBall\n    {\n        type noSlip;\n    }\n}\n")
    # p_rgh
    with open(os.path.join(d0, "p_rgh"), "w") as f:
        f.write("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class volScalarField;\n    location \"0\";\n    object p_rgh;\n}\n")
        f.write("dimensions [1 -1 -2 0 0 0 0];\ninternalField uniform 0;\nboundaryField\n{\n")
        for nm in ("front", "back"):
            f.write("    %s\n    {\n        type empty;\n        value uniform 0;\n    }\n" % nm)
        for nm in ("shell", "innerBall"):
            f.write("    %s\n    {\n        type zeroGradient;\n    }\n" % nm)
        f.write("}\n")
    # alpha
    fs = fs_solve()
    N = NTH * NR
    al = []
    quad = {}
    for i in range(NTH):
        for j in range(NR):
            al.append((i, j))
    vals = []
    for (i, j) in al:
        th0 = 2 * math.pi * i / NTH; th1 = 2 * math.pi * (i + 1) / NTH
        g0 = rs(th0) - R_BALL; g1 = rs(th1) - R_BALL
        r00 = R_BALL + g0 * prof(j / NR); r01 = R_BALL + g0 * prof((j + 1) / NR)
        r10 = R_BALL + g1 * prof(j / NR); r11 = R_BALL + g1 * prof((j + 1) / NR)
        P = [(CB[0] + r00 * math.cos(th0), CB[1] + r00 * math.sin(th0)),
             (CB[0] + r10 * math.cos(th1), CB[1] + r10 * math.sin(th1)),
             (CB[0] + r11 * math.cos(th1), CB[1] + r11 * math.sin(th1)),
             (CB[0] + r01 * math.cos(th0), CB[1] + r01 * math.sin(th0))]
        vals.append(poly_area_frac_below(P, fs))
    with open(os.path.join(d0, "alpha.water"), "w") as f:
        f.write("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class volScalarField;\n    location \"0\";\n    object alpha.water;\n}\n")
        f.write("dimensions [0 0 0 0 0 0 0];\ninternalField nonuniform List<scalar>\n%d\n(\n" % N)
        for v in vals:
            f.write("%.8g\n" % v)
        f.write(");\nboundaryField\n{\n")
        for nm in ("front", "back"):
            f.write("    %s\n    {\n        type empty;\n        value uniform 0;\n    }\n" % nm)
        for nm in ("shell", "innerBall"):
            f.write("    %s\n    {\n        type zeroGradient;\n    }\n" % nm)
        f.write("}\n")
    return fs, sum(vals)


def main():
    if os.path.exists(DST):
        shutil.rmtree(DST)
    os.makedirs(DST)
    for d in ("constant", "system"):
        os.makedirs(os.path.join(DST, d), exist_ok=True)
    # copy constant files (not polyMesh) and system files
    for fn in ("g", "momentumTransport", "phaseProperties", "physicalProperties.air", "physicalProperties.water"):
        shutil.copy(os.path.join(SRC, "constant", fn), os.path.join(DST, "constant", fn))
    for fn in ("controlDict", "fvSchemes", "fvSolution"):
        shutil.copy(os.path.join(SRC, "system", fn), os.path.join(DST, "system", fn))

    pts, faces, owner, neigh, nInt, patch_ranges, cc = build()
    write_polymesh(pts, faces, owner, neigh, nInt, patch_ranges)
    fs, asum = write_fields(cc)

    # ---- geometry checks
    def rads(patch):
        s0, n = patch_ranges[patch]
        vs = set()
        for q in faces[s0:s0 + n]:
            vs.update(q)
        return [pts[v] for v in vs]
    sh = rads("shell"); ib = rads("innerBall")
    rs_shell = [math.hypot(p[0], p[1]) for p in sh]
    rb = [math.hypot(p[0] - CB[0], p[1] - CB[1]) for p in ib]
    min_gap = min(math.hypot(p[0] - CB[0], p[1] - CB[1]) for p in sh)  # placeholder
    # min gap: min over shell vertices of (dist to shell centre - R_SHELL?) easier: R_SHELL - (D_OFF + R_BALL)
    rep = {
        "nCells": NTH * NR, "nFaces": len(faces), "nInternalFaces": nInt,
        "patches": {k: patch_ranges[k][1] for k in patch_ranges},
        "shell_r_mm": [round(min(rs_shell) * 1e3, 4), round(max(rs_shell) * 1e3, 4)],
        "ball_r_mm": [round(min(rb) * 1e3, 4), round(max(rb) * 1e3, 4)],
        "ball_centre_mm": [CB[0] * 1e3, CB[1] * 1e3],
        "min_gap_mm": round((R_SHELL - math.hypot(CB[0], CB[1]) - R_BALL) * 1e3, 4),
        "ecc_mm": round(math.hypot(CB[0], CB[1]) * 1e3, 4),
        "ecc_angle_deg_from_vertical": round(math.degrees(math.atan2(CB[0], -CB[1])), 3),
        "FS_y_mm": round(fs * 1e3, 4),
        "alpha_sum_area_mm2": round(asum * DZ * 1e6, 4),
        "omega_shell_table": omega_table(),
    }
    with open(os.path.join(DST, "geo_check_r20.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
