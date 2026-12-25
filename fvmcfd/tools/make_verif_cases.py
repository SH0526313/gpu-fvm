#!/usr/bin/env python3
"""Generate the analytic-verification cases under cases/.

  couette_channel      plane Couette flow, 32x32, cyclic streamwise, top wall U=(1,0,0)
                       analytic steady state u(y) = y/H
  poiseuille_channel   plane Poiseuille flow driven by constant/fvOptions momentumSource,
                       32x32, cyclic streamwise, analytic steady state u(y) = G/(2 nu) y (H-y)
  taylor_green         periodic 2D Taylor-Green vortex on [0,2pi]^2, 32x32, both directions
                       cyclic, u = (sin x cos y, -cos x sin y) e^{-2 nu t}

Meshes are made with `fvmcfd blockmesh`; the left/right (and bottom/top for Taylor-Green)
patches are rewritten to translational cyclic pairs because blockmesh only emits plain
patches.  Re-running this script regenerates the committed case assets bit for bit.

Usage: python tools/make_verif_cases.py [--exe build/fvmcfd.exe] [--cases-dir cases]
"""
import argparse, math, os, re, subprocess, sys

HEADER = """FoamFile
{
    version     2.0;
    format      ascii;
    class       %s;
    location    "%s";
    object      %s;
}
"""

BLOCK = """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}

scale %g;
vertices
(
    (0 0 0)
    (1 0 0)
    (1 1 0)
    (0 1 0)
    (0 0 1)
    (1 0 1)
    (1 1 1)
    (0 1 1)
);
blocks
(
    hex (0 1 2 3 4 5 6 7) (%d %d 1) simpleGrading (1 1 1)
);
edges
(
);
boundary
(
    bottom
    {
        type wall;
        faces
        (
            (0 1 4 5)
        );
    }
    top
    {
        type wall;
        faces
        (
            (2 3 6 7)
        );
    }
    left
    {
        type patch;
        faces
        (
            (0 3 4 7)
        );
    }
    right
    {
        type patch;
        faces
        (
            (1 2 5 6)
        );
    }
    frontAndBack
    {
        type empty;
        faces
        (
            (0 1 2 3)
            (4 5 6 7)
        );
    }
);
mergePatchPairs
(
);
"""


def foam_list_body(text):
    k = text.index("FoamFile")
    k = text.index("}", k) + 1
    body = text[k:]
    m = re.search(r"(\d+)\s*\(", body)
    n = int(m.group(1))
    return n, body[m.end(): body.rindex(")")]


def read_faces(path):
    _, inner = foam_list_body(open(path).read())
    return [list(map(int, vs.split())) for _, vs in re.findall(r"(\d+)\(([^)]*)\)", inner)]


def read_labels(path):
    return list(map(int, foam_list_body(open(path).read())[1].split()))


def cell_centers(case):
    """Uniform hex cell centre = mean of its distinct vertices (all 8 present)."""
    pm = os.path.join(case, "constant", "polyMesh")
    _, inner = foam_list_body(open(os.path.join(pm, "points")).read())
    pts = [tuple(map(float, m.groups())) for m in re.finditer(
        r"\(([-0-9.eE]+) ([-0-9.eE]+) ([-0-9.eE]+)\)", inner)]
    faces = read_faces(os.path.join(pm, "faces"))
    own = read_labels(os.path.join(pm, "owner"))
    nb = read_labels(os.path.join(pm, "neighbour"))
    nC = max(own) + 1
    acc = [[0.0, 0.0, 0.0] for _ in range(nC)]
    cnt = [0] * nC
    for f, vs in enumerate(faces):
        cells = [own[f]] + ([nb[f]] if f < len(nb) else [])
        for c in cells:
            for v in vs:
                for k in range(3):
                    acc[c][k] += pts[v][k]
            cnt[c] += len(vs)
    return [(a[0] / n, a[1] / n, a[2] / n) for a, n in zip(acc, cnt)]


def write(case, rel, text):
    p = os.path.join(case, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.write(text)


def to_cyclic(case, pairs):
    """Rewrite blockMeshDict patch pairs in constant/polyMesh/boundary to cyclic pairs."""
    bpath = os.path.join(case, "constant", "polyMesh", "boundary")
    bt = open(bpath).read()
    for a, b in pairs:
        for x, y in ((a, b), (b, a)):
            bt, n = re.subn(r'(\b%s\b\s*\{\s*type\s+)(?:patch|wall)(;)' % x,
                            r'\1cyclic;\n        neighbourPatch %s;\n        transformType translational;' % y,
                            bt)
            if n != 1:
                raise RuntimeError("patch %s not found exactly once in boundary file" % x)
    open(bpath, "w").write(bt)


def make_case(exe, cases_dir, name, nx, ny, length, ic, u_bc, cyclic_pairs, nu, dt, end_time,
              fv_options=None):
    case = os.path.join(cases_dir, name)
    os.makedirs(os.path.join(case, "system"), exist_ok=True)
    write(case, "system/blockMeshDict", BLOCK % (length, nx, ny))
    r = subprocess.run([exe, "blockmesh", "--case", case], capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout + r.stderr)
        raise SystemExit("blockmesh failed for " + case)
    if cyclic_pairs:
        to_cyclic(case, cyclic_pairs)

    cc = cell_centers(case)
    if ic is None:
        u_internal = "internalField   uniform (0 0 0);"
    else:
        rows = []
        for x, y, z in cc:
            ux, uy = ic(x, y)
            rows.append("(%.16g %.16g 0)" % (ux, uy))
        u_internal = ("internalField   nonuniform List<vector> %d\n(\n%s\n);" %
                      (len(cc), "\n".join(rows)))
    write(case, "0/U", HEADER % ("volVectorField", "0", "U") +
          "\ndimensions [0 1 -1 0 0 0 0];\n" + u_internal + "\nboundaryField\n{\n" + u_bc + "}\n")

    bcp = []
    cyclic_names = [n for pr in cyclic_pairs for n in pr]
    for n in ("bottom", "top", "left", "right"):
        bcp.append("    %s { type %s; }\n" % (n, "cyclic" if n in cyclic_names else "zeroGradient"))
    write(case, "0/p", HEADER % ("volScalarField", "0", "p") +
          "\ndimensions [0 2 -2 0 0 0 0];\ninternalField   uniform 0;\nboundaryField\n{\n" +
          "".join(bcp) + "    frontAndBack { type empty; }\n}\n")

    write(case, "constant/physicalProperties", HEADER % ("dictionary", "constant", "physicalProperties") +
          "\nviscosityModel constant;\nrho [1 -3 0 0 0 0 0] 1;\nnu [0 2 -1 0 0 0 0] %g;\n" % nu)
    write(case, "constant/momentumTransport", HEADER % ("dictionary", "constant", "momentumTransport") +
          "\nsimulationType laminar;\n")
    write(case, "system/controlDict", HEADER % ("dictionary", "system", "controlDict") +
          "\napplication foamRun;\nsolver incompressibleFluid;\nstartFrom startTime;\nstartTime 0;\n"
          "stopAt endTime;\nendTime %g;\ndeltaT %g;\nwriteControl timeStep;\nwriteInterval 1000;\n"
          "adjustTimeStep no;\nmaxCo 1;\n" % (end_time, dt))
    write(case, "system/fvSchemes", HEADER % ("dictionary", "system", "fvSchemes") +
          "\nddtSchemes { default Euler; }\n"
          "gradSchemes { default Gauss linear; grad(U) Gauss linear; }\n"
          "divSchemes { default none; div(phi,U) Gauss linear; }\n"
          "laplacianSchemes { default Gauss linear corrected; }\n"
          "interpolationSchemes { default linear; }\n"
          "snGradSchemes { default corrected; }\n")
    write(case, "system/fvSolution", HEADER % ("dictionary", "system", "fvSolution") +
          "\nsolvers\n{\n"
          "    p { solver PCG; preconditioner DIC; tolerance 1e-12; relTol 0; }\n"
          "    pFinal { $p; relTol 0; }\n"
          "    U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0; }\n"
          "    UFinal { $U; tolerance 1e-12; relTol 0; }\n"
          "}\n"
          "PIMPLE\n{\n"
          "    nOuterCorrectors 1;\n"
          "    nCorrectors 2;\n"
          "    nNonOrthogonalCorrectors 0;\n"
          "    pRefCell 0;\n"
          "    pRefValue 0;\n"
          "}\n"
          "relaxationFactors { equations { \".*\" 1; } }\n")
    if fv_options:
        write(case, "constant/fvOptions", HEADER % ("dictionary", "constant", "fvOptions") + "\n" + fv_options)
    print("wrote", case)
    return case


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join("build", "fvmcfd.exe"))
    ap.add_argument("--cases-dir", default=os.path.join("cases"))
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    exe = args.exe if os.path.isabs(args.exe) else os.path.join(root, args.exe)
    cases_dir = args.cases_dir if os.path.isabs(args.cases_dir) else os.path.join(root, args.cases_dir)

    # --- plane Couette: top wall U=(1,0,0), bottom noSlip, cyclic in x -------------
    make_case(exe, cases_dir, "couette_channel", 32, 32, 1.0, None,
              "    bottom { type noSlip; }\n"
              "    top { type fixedValue; value uniform (1 0 0); }\n"
              "    left { type cyclic; }\n"
              "    right { type cyclic; }\n"
              "    frontAndBack { type empty; }\n",
              [("left", "right")], nu=0.5, dt=0.01, end_time=2.0)

    # --- plane Poiseuille: noSlip walls, body force G in x (constant/fvOptions) ---
    G = 0.4
    fvo = ("forceX\n{\n"
           "    type momentumSource;\n"
           "    boxMin (-0.01 -0.01 -0.01);\n"
           "    boxMax (1.01 1.01 1.01);\n"
           "    force (%g 0 0);\n"
           "}\n" % G)
    make_case(exe, cases_dir, "poiseuille_channel", 32, 32, 1.0, None,
              "    bottom { type noSlip; }\n"
              "    top { type noSlip; }\n"
              "    left { type cyclic; }\n"
              "    right { type cyclic; }\n"
              "    frontAndBack { type empty; }\n",
              [("left", "right")], nu=0.5, dt=0.01, end_time=2.0, fv_options=fvo)

    # --- 2D Taylor-Green vortex on [0,2pi]^2, periodic in x and y ----------------
    L = 2.0 * math.pi
    make_case(exe, cases_dir, "taylor_green", 32, 32, L,
              lambda x, y: (math.sin(x) * math.cos(y), -math.cos(x) * math.sin(y)),
              "    bottom { type cyclic; }\n"
              "    top { type cyclic; }\n"
              "    left { type cyclic; }\n"
              "    right { type cyclic; }\n"
              "    frontAndBack { type empty; }\n",
              [("left", "right"), ("bottom", "top")], nu=0.1, dt=0.01, end_time=2.0)


if __name__ == "__main__":
    main()
