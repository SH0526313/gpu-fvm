#!/usr/bin/env python3
"""Build the VOF dam-break regression case (cases/vof_dambreak).

Geometry: the 32x32x1 unit-square cavity mesh from cases/cavity_re100 (all faces
are walls / empty). Initial dam: alpha.water = 1 in the left half (x < 0.5),
0 in the right half; gravity (0 -9.81 0). fvmcfd vof runs it with interFoam-style
alpha transport + interface compression (cAlpha) + variable-density momentum.

Usage: python tools/make_vof_case.py [--mesh-from <case dir>] [--out <case dir>]
"""
import argparse, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _tokens_after_header(path):
    """Return tokens after the '<count> (' list header."""
    toks = open(path, "r").read().split()
    for j in range(1, len(toks)):
        if toks[j] == "(" and toks[j - 1].lstrip("-").isdigit():
            return toks[j + 1:]
    raise ValueError("no ASCII list header in " + path)


def read_points(path):
    toks = _tokens_after_header(path)
    pts = []
    for i in range(0, len(toks), 3):
        try:
            pts.append((float(toks[i].lstrip("(")), float(toks[i + 1]),
                        float(toks[i + 2].rstrip(")"))))
        except ValueError:
            break
    return pts


def read_faces(path):
    toks = _tokens_after_header(path)
    faces = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if "(" not in t:
            break
        head = t.split("(")[0]
        if not head.lstrip("-").isdigit():
            break
        n = int(head)
        vs = [int(t.split("(")[1])] if t.split("(")[1] else []
        i += 1
        while len(vs) < n and i < len(toks):
            vs.append(int(toks[i].rstrip(")")))
            i += 1
        faces.append(vs)
    return faces


def read_labels(path):
    toks = _tokens_after_header(path)
    out = []
    for t in toks:
        s = t.rstrip(")")
        if s.lstrip("-").isdigit():
            out.append(int(s))
        else:
            break
    return out


def cell_centres(meshdir):
    pts = read_points(os.path.join(meshdir, "points"))
    faces = read_faces(os.path.join(meshdir, "faces"))
    owner = read_labels(os.path.join(meshdir, "owner"))
    try:
        neigh = read_labels(os.path.join(meshdir, "neighbour"))
    except Exception:
        neigh = []
    n_int = len(neigh)
    ncells = max(owner) + 1
    acc = [[0.0, 0.0, 0.0, 0.0] for _ in range(ncells)]
    for f, vs in enumerate(faces):
        ps = [pts[v] for v in vs]
        fx = sum(p[0] for p in ps) / len(ps)
        fy = sum(p[1] for p in ps) / len(ps)
        fz = sum(p[2] for p in ps) / len(ps)
        # twice the area vector (fan triangulation about the face centroid)
        ax = ay = az = 0.0
        for k in range(len(ps)):
            p, q = ps[k], ps[(k + 1) % len(ps)]
            dx1, dy1, dz1 = p[0] - fx, p[1] - fy, p[2] - fz
            dx2, dy2, dz2 = q[0] - fx, q[1] - fy, q[2] - fz
            ax += dy1 * dz2 - dz1 * dy2
            ay += dz1 * dx2 - dx1 * dz2
            az += dx1 * dy2 - dy1 * dx2
        mag = (ax * ax + ay * ay + az * az) ** 0.5
        cells = [owner[f]] + ([neigh[f]] if f < n_int else [])
        for c in cells:
            acc[c][0] += fx * mag
            acc[c][1] += fy * mag
            acc[c][2] += fz * mag
            acc[c][3] += mag
    centres = []
    for c in range(ncells):
        w = acc[c][3] if acc[c][3] > 0 else 1.0
        centres.append((acc[c][0] / w, acc[c][1] / w, acc[c][2] / w))
    return centres


def foam_header(cls, obj, loc):
    return ("FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       %s;\n"
            "    location    \"%s\";\n    object      %s;\n}\n\n" % (cls, loc, obj))


def scalar_field(obj, values, bcs):
    s = foam_header("volScalarField", obj, "0")
    s += "dimensions [0 0 0 0 0 0 0];\n"
    s += "internalField nonuniform List<scalar>\n%d\n(\n" % len(values)
    s += "\n".join("%.8g" % v for v in values)
    s += "\n);\nboundaryField\n{\n" + bcs + "}\n"
    return s


def write_case(out, mesh_from):
    if os.path.isdir(out) and not os.path.exists(os.path.join(out, "constant", "polyMesh", "points")):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "constant"), exist_ok=True)
    os.makedirs(os.path.join(out, "system"), exist_ok=True)
    os.makedirs(os.path.join(out, "0"), exist_ok=True)
    mesh_src = os.path.join(mesh_from, "constant", "polyMesh")
    mesh_dst = os.path.join(out, "constant", "polyMesh")
    if not os.path.exists(os.path.join(mesh_dst, "points")):
        shutil.copytree(mesh_src, mesh_dst)

    # the cavity mesh patches: movingWall (top), fixedWalls (left/right/bottom), frontAndBack (empty).
    centres = cell_centres(mesh_dst)
    alpha = [1.0 if c[0] < 0.5 else 0.0 for c in centres]
    print("cells=%d  alpha(1)=%d  alpha(0)=%d" % (len(alpha), sum(1 for a in alpha if a > 0.5), sum(1 for a in alpha if a < 0.5)))

    walls = ["movingWall", "fixedWalls"]
    empty = ["frontAndBack"]

    bcs_a = ""
    for p in walls:
        bcs_a += "    %s\n    {\n        type zeroGradient;\n    }\n" % p
    for p in empty:
        bcs_a += "    %s\n    {\n        type empty;\n    }\n" % p
    open(os.path.join(out, "0", "alpha.water"), "w").write(scalar_field("alpha.water", alpha, bcs_a))

    bcs_p = ""
    for p in walls:
        bcs_p += "    %s\n    {\n        type zeroGradient;\n    }\n" % p
    for p in empty:
        bcs_p += "    %s\n    {\n        type empty;\n    }\n" % p
    open(os.path.join(out, "0", "p_rgh"), "w").write(
        scalar_field("p_rgh", [0.0] * len(alpha), bcs_p).replace("dimensions [0 0 0 0 0 0 0]",
                                                                  "dimensions [1 -1 -2 0 0 0 0]"))

    bcs_u = ""
    for p in walls:
        bcs_u += "    %s\n    {\n        type noSlip;\n    }\n" % p
    for p in empty:
        bcs_u += "    %s\n    {\n        type empty;\n    }\n" % p
    u = foam_header("volVectorField", "U", "0")
    u += "dimensions [0 1 -1 0 0 0 0];\ninternalField uniform (0 0 0);\nboundaryField\n{\n" + bcs_u + "}\n"
    open(os.path.join(out, "0", "U"), "w").write(u)

    open(os.path.join(out, "constant", "phaseProperties"), "w").write(
        foam_header("dictionary", "phaseProperties", "constant") +
        "phases (water air);\nsigma 0;\n")
    open(os.path.join(out, "constant", "physicalProperties.water"), "w").write(
        foam_header("dictionary", "physicalProperties.water", "constant") +
        "viscosityModel constant;\nrho 1000;\nnu 1e-6;\n")
    open(os.path.join(out, "constant", "physicalProperties.air"), "w").write(
        foam_header("dictionary", "physicalProperties.air", "constant") +
        "viscosityModel constant;\nrho 1;\nnu 1.5e-5;\n")
    open(os.path.join(out, "constant", "g"), "w").write(
        foam_header("uniformDimensionedVectorField", "g", "constant") +
        "dimensions [0 1 -2 0 0 0 0];\nvalue (0 -9.81 0);\n")
    open(os.path.join(out, "system", "controlDict"), "w").write(
        foam_header("dictionary", "controlDict", "system") +
        "application fvmcfd;\nstartTime 0;\nstopAt endTime;\nendTime 0.3;\n"
        "deltaT 1e-4;\nadjustTimeStep yes;\nmaxCo 0.4;\nmaxAlphaCo 0.4;\nmaxDeltaT 0.01;\n"
        "writeControl timeStep;\nwriteInterval 100000;\n")
    open(os.path.join(out, "system", "fvSolution"), "w").write(
        foam_header("dictionary", "fvSolution", "system") +
        "PIMPLE\n{\n    nOuterCorrectors 1;\n    nCorrectors 2;\n    nNonOrthogonalCorrectors 1;\n"
        "    pRefCell 0;\n    pRefValue 0;\n    momentumPredictor yes;\n}\n"
        "alphaControls\n{\n    nAlphaCorr 2;\n    nAlphaSubCycles 2;\n    cAlpha 0.7;\n}\n")
    open(os.path.join(out, "system", "fvSchemes"), "w").write(
        foam_header("dictionary", "fvSchemes", "system") +
        "ddtSchemes { default Euler; }\ngradSchemes { default Gauss linear; }\n"
        "divSchemes { default none; div(rhoPhi,U) Gauss linearUpwind grad(U); "
        "div(phi,alpha) Gauss vanLeer; div(phirb,alpha) Gauss interfaceCompression; }\n"
        "laplacianSchemes { default Gauss linear corrected; }\n")
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh-from", default=os.path.join(ROOT, "cases", "cavity_re100"))
    ap.add_argument("--out", default=os.path.join(ROOT, "cases", "vof_dambreak"))
    a = ap.parse_args()
    write_case(a.out, a.mesh_from)


if __name__ == "__main__":
    main()
