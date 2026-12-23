"""Generate a minimal 2D (one-cell-thick, empty front/back) lid-driven cavity case
in OpenFOAM ASCII polyMesh format for fvmcfd validation (Re=100 by default)."""
import argparse, math, os

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--nx", type=int, default=64)
ap.add_argument("--nu", type=float, default=0.01)   # Re = U*L/nu with U=1, L=1
ap.add_argument("--lid", type=float, default=1.0)
a = ap.parse_args()
nx = ny = a.nx
dx = 1.0 / nx; dy = 1.0 / ny; dz = 0.01

def vid(i, j, k):
    return i + (nx + 1) * (j + (ny + 1) * k)

def cid(i, j):
    return i + nx * j

# faces: internal first (owner < neighbour), then patches
faces_internal = []; own_internal = []; nei_internal = []
for j in range(ny):
    for i in range(1, nx):
        # x-normal face, owner (i-1,j), neighbour (i,j), outward +x
        x = i * dx; y0 = j * dy; y1 = (j + 1) * dy
        faces_internal.append([vid(i, j, 0), vid(i, j + 1, 0), vid(i, j + 1, 1), vid(i, j, 1)])
        own_internal.append(cid(i - 1, j)); nei_internal.append(cid(i, j))
for j in range(1, ny):
    for i in range(nx):
        x0 = i * dx; x1 = (i + 1) * dx; y = j * dy
        faces_internal.append([vid(i, j, 0), vid(i, j, 1), vid(i + 1, j, 1), vid(i + 1, j, 0)])
        own_internal.append(cid(i, j - 1)); nei_internal.append(cid(i, j))

patches = []  # (name, type, faces, owners)
# movingWall: top y=1, outward +y
fw = []; ow = []
for i in range(nx):
    fw.append([vid(i, ny, 0), vid(i, ny, 1), vid(i + 1, ny, 1), vid(i + 1, ny, 0)])
    ow.append(cid(i, ny - 1))
patches.append(("movingWall", "wall", fw, ow))
# fixedWalls: bottom (y=0, outward -y), left (x=0, -x), right (x=1, +x)
fw = []; ow = []
for i in range(nx):
    fw.append([vid(i, 0, 0), vid(i + 1, 0, 0), vid(i + 1, 0, 1), vid(i, 0, 1)])
    ow.append(cid(i, 0))
for j in range(ny):
    fw.append([vid(0, j, 0), vid(0, j, 1), vid(0, j + 1, 1), vid(0, j + 1, 0)])
    ow.append(cid(0, j))
    fw.append([vid(nx, j, 0), vid(nx, j + 1, 0), vid(nx, j + 1, 1), vid(nx, j, 1)])
    ow.append(cid(nx - 1, j))
patches.append(("fixedWalls", "wall", fw, ow))
# frontAndBack: z=0 outward -z, z=dz outward +z
fw = []; ow = []
for j in range(ny):
    for i in range(nx):
        fw.append([vid(i, j, 0), vid(i, j + 1, 0), vid(i + 1, j + 1, 0), vid(i + 1, j, 0)])
        ow.append(cid(i, j))
for j in range(ny):
    for i in range(nx):
        fw.append([vid(i, j, 1), vid(i + 1, j, 1), vid(i + 1, j + 1, 1), vid(i, j + 1, 1)])
        ow.append(cid(i, j))
patches.append(("frontAndBack", "empty", fw, ow))

all_faces = faces_internal[:]; all_own = own_internal[:]
pstart = []
for (name, typ, fw, ow) in patches:
    pstart.append((name, typ, len(fw), len(all_faces)))
    all_faces += fw; all_own += ow

os.makedirs(os.path.join(a.out, "constant", "polyMesh"), exist_ok=True)
os.makedirs(os.path.join(a.out, "system"), exist_ok=True)
os.makedirs(os.path.join(a.out, "0"), exist_ok=True)

def header(cls, obj, loc):
    return ("FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       %s;\n"
            "    location    %s;\n    object      %s;\n}\n" % (cls, loc, obj))

with open(os.path.join(a.out, "constant", "polyMesh", "points"), "w") as f:
    f.write(header("vectorField", "points", '"constant/polyMesh"'))
    f.write("\n%d\n(\n" % (len_pts := (nx + 1) * (ny + 1) * 2))
    for k in range(2):
        for j in range(ny + 1):
            for i in range(nx + 1):
                f.write("(%.12g %.12g %.12g)\n" % (i * dx, j * dy, k * dz))
    f.write(")\n")
with open(os.path.join(a.out, "constant", "polyMesh", "faces"), "w") as f:
    f.write(header("faceList", "faces", '"constant/polyMesh"'))
    f.write("\n%d\n(\n" % len(all_faces))
    for v in all_faces:
        f.write("4(%d %d %d %d)\n" % tuple(v))
    f.write(")\n")
with open(os.path.join(a.out, "constant", "polyMesh", "owner"), "w") as f:
    f.write(header("labelList", "owner", '"constant/polyMesh"'))
    f.write("\n%d\n(\n" % len(all_own))
    f.write("\n".join(str(x) for x in all_own)); f.write("\n)\n")
with open(os.path.join(a.out, "constant", "polyMesh", "neighbour"), "w") as f:
    f.write(header("labelList", "neighbour", '"constant/polyMesh"'))
    f.write("\n%d\n(\n" % len(nei_internal))
    f.write("\n".join(str(x) for x in nei_internal)); f.write("\n)\n")
with open(os.path.join(a.out, "constant", "polyMesh", "boundary"), "w") as f:
    f.write(header("polyBoundaryMesh", "boundary", '"constant/polyMesh"'))
    f.write("\n%d\n(\n" % len(patches))
    for (name, typ, nf, sf) in pstart:
        f.write("    %s\n    {\n        type %s;\n        nFaces %d;\n        startFace %d;\n    }\n"
                % (name, typ, nf, sf))
    f.write(")\n")

def write_field(name, cls, internal, bnd, dims):
    with open(os.path.join(a.out, "0", name), "w") as f:
        f.write(header(cls, name, '"0"'))
        f.write("\ndimensions %s;\n" % dims + internal + "\nboundaryField\n{\n")
        for bn in ("movingWall", "fixedWalls", "frontAndBack"):
            f.write("    %s\n    {\n%s    }\n" % (bn, bnd[bn]))
        f.write("}\n")

write_field("U", "volVectorField", "internalField uniform (0 0 0);", {
    "movingWall": "        type fixedValue;\n        value uniform (%.12g 0 0);\n" % a.lid,
    "fixedWalls": "        type noSlip;\n",
    "frontAndBack": "        type empty;\n"}, "[0 1 -1 0 0 0 0]")
write_field("p", "volScalarField", "internalField uniform 0;", {
    "movingWall": "        type zeroGradient;\n",
    "fixedWalls": "        type zeroGradient;\n",
    "frontAndBack": "        type empty;\n"}, "[0 2 -2 0 0 0 0]")

with open(os.path.join(a.out, "constant", "physicalProperties"), "w") as f:
    f.write(header("dictionary", "physicalProperties", '"constant"'))
    f.write("\nviscosityModel constant;\nrho [1 -3 0 0 0 0 0] 1;\nnu [0 2 -1 0 0 0 0] %.12g;\n" % a.nu)
with open(os.path.join(a.out, "constant", "momentumTransport"), "w") as f:
    f.write(header("dictionary", "momentumTransport", '"constant"'))
    f.write("\nsimulationType laminar;\n")
with open(os.path.join(a.out, "system", "controlDict"), "w") as f:
    f.write(header("dictionary", "controlDict", '"system"'))
    f.write("""
application foamRun;
solver incompressibleFluid;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime 30;
deltaT 0.005;
writeControl timeStep;
writeInterval 1000;
adjustTimeStep no;
maxCo 1;
""")
with open(os.path.join(a.out, "system", "fvSchemes"), "w") as f:
    f.write(header("dictionary", "fvSchemes", '"system"'))
    f.write("""
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes { default none; div(phi,U) Gauss linearUpwind grad(U); }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")
with open(os.path.join(a.out, "system", "fvSolution"), "w") as f:
    f.write(header("dictionary", "fvSolution", '"system"'))
    f.write("""
solvers
{
    p { solver PCG; preconditioner DIC; tolerance 1e-9; relTol 0; }
    pFinal { $p; relTol 0; }
    U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-9; relTol 0; }
    UFinal { $U; tolerance 1e-9; relTol 0; }
}
PIMPLE
{
    nOuterCorrectors 1;
    nCorrectors 2;
    nNonOrthogonalCorrectors 0;
    pRefCell 0;
    pRefValue 0;
}
relaxationFactors { equations { ".*" 1; } }
""")
print("wrote case", a.out, "cells", nx * ny)
