"""gpufvm 3D duct case (Poiseuille) generator — spec A6 (3D geometry).

Box Lx=0.10, Ly=0.01, Lz=0.01, nx=40, ny=10, nz=4. x: inlet/outlet (p fixed, U zeroGradient);
y walls: no-slip; z walls: slip (zero normal flux) so the analytic 2D Poiseuille profile holds:
  u(y) = G y (H - y) / (2 mu), G = dp / Lx.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CASE = os.path.abspath(os.path.join(HERE, "..", "cases", "gate1_poiseuille3d"))
Lx, Ly, Lz = 0.10, 0.01, 0.01
nx, ny, nz = 40, 10, 4
rho, mu = 1000.0, 0.1
dp = 1.0


def hdr(cls, obj, loc):
    return ("FoamFile\n{\n version 2.0;\n format ascii;\n class %s;\n location \"%s\";\n object %s;\n}\n"
            % (cls, loc, obj))


os.makedirs(os.path.join(CASE, "constant", "polyMesh"), exist_ok=True)
os.makedirs(os.path.join(CASE, "system"), exist_ok=True)
os.makedirs(os.path.join(CASE, "0"), exist_ok=True)

dx, dy, dz = Lx / nx, Ly / ny, Lz / nz


def vid(i, j, k):
    return i + (nx + 1) * (j + (ny + 1) * k)


def cid(i, j, k):
    return i + nx * (j + ny * k)


faces, own, nei = [], [], []
# x internal faces (normal +x)
for k in range(nz):
    for j in range(ny):
        for i in range(1, nx):
            faces.append([vid(i, j, k), vid(i, j + 1, k), vid(i, j + 1, k + 1), vid(i, j, k + 1)])
            own.append(cid(i - 1, j, k)); nei.append(cid(i, j, k))
# y internal faces (normal +y)
for k in range(nz):
    for j in range(1, ny):
        for i in range(nx):
            faces.append([vid(i, j, k), vid(i, j, k + 1), vid(i + 1, j, k + 1), vid(i + 1, j, k)])
            own.append(cid(i, j - 1, k)); nei.append(cid(i, j, k))
# z internal faces (normal +z)
for k in range(1, nz):
    for j in range(ny):
        for i in range(nx):
            faces.append([vid(i, j, k), vid(i + 1, j, k), vid(i + 1, j + 1, k), vid(i, j + 1, k)])
            own.append(cid(i, j, k - 1)); nei.append(cid(i, j, k))

patches = []
# inlet (x0, outward -x)
pf, po = [], []
for k in range(nz):
    for j in range(ny):
        pf.append([vid(0, j, k), vid(0, j, k + 1), vid(0, j + 1, k + 1), vid(0, j + 1, k)]); po.append(cid(0, j, k))
patches.append(("inlet", "patch", pf, po))
# outlet (x1, outward +x)
pf, po = [], []
for k in range(nz):
    for j in range(ny):
        pf.append([vid(nx, j, k), vid(nx, j + 1, k), vid(nx, j + 1, k + 1), vid(nx, j, k + 1)]); po.append(cid(nx - 1, j, k))
patches.append(("outlet", "patch", pf, po))
# wallBottom (y0, outward -y)
pf, po = [], []
for k in range(nz):
    for i in range(nx):
        pf.append([vid(i, 0, k), vid(i + 1, 0, k), vid(i + 1, 0, k + 1), vid(i, 0, k + 1)]); po.append(cid(i, 0, k))
patches.append(("wallBottom", "wall", pf, po))
# wallTop (y1, outward +y)
pf, po = [], []
for k in range(nz):
    for i in range(nx):
        pf.append([vid(i, ny, k), vid(i, ny, k + 1), vid(i + 1, ny, k + 1), vid(i + 1, ny, k)]); po.append(cid(i, ny - 1, k))
patches.append(("wallTop", "wall", pf, po))
# z0 (outward -z) slip
pf, po = [], []
for j in range(ny):
    for i in range(nx):
        pf.append([vid(i, j, 0), vid(i, j + 1, 0), vid(i + 1, j + 1, 0), vid(i + 1, j, 0)]); po.append(cid(i, j, 0))
patches.append(("zLow", "patch", pf, po))
# z1 (outward +z) slip
pf, po = [], []
for j in range(ny):
    for i in range(nx):
        pf.append([vid(i, j, nz), vid(i + 1, j, nz), vid(i + 1, j + 1, nz), vid(i, j + 1, nz)]); po.append(cid(i, j, nz - 1))
patches.append(("zHigh", "patch", pf, po))

allf = list(faces); allo = list(own)
ps = []
for (name, typ, pf, po) in patches:
    ps.append((name, typ, len(pf), len(allf)))
    allf += pf; allo += po

d = os.path.join(CASE, "constant", "polyMesh")
pts = (nx + 1) * (ny + 1) * (nz + 1)
with open(os.path.join(d, "points"), "w") as f:
    f.write(hdr("vectorField", "points", "constant/polyMesh"))
    f.write("\n%d\n(\n" % pts)
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                f.write("(%.12g %.12g %.12g)\n" % (i * dx, j * dy, k * dz))
    f.write(")\n")
with open(os.path.join(d, "faces"), "w") as f:
    f.write(hdr("faceList", "faces", "constant/polyMesh"))
    f.write("\n%d\n(\n" % len(allf))
    for v in allf:
        f.write("4(%d %d %d %d)\n" % tuple(v))
    f.write(")\n")
with open(os.path.join(d, "owner"), "w") as f:
    f.write(hdr("labelList", "owner", "constant/polyMesh"))
    f.write("\n%d\n(\n" % len(allo)); f.write("\n".join(str(x) for x in allo)); f.write("\n)\n")
with open(os.path.join(d, "neighbour"), "w") as f:
    f.write(hdr("labelList", "neighbour", "constant/polyMesh"))
    f.write("\n%d\n(\n" % len(nei)); f.write("\n".join(str(x) for x in nei)); f.write("\n)\n")
with open(os.path.join(d, "boundary"), "w") as f:
    f.write(hdr("polyBoundaryMesh", "boundary", "constant/polyMesh"))
    f.write("\n%d\n(\n" % len(ps))
    for (name, typ, nf, sf) in ps:
        f.write(" %s\n {\n  type %s;\n  nFaces %d;\n  startFace %d;\n }\n" % (name, typ, nf, sf))
    f.write(")\n")


def field(name, cls, dims, internal, bcs):
    with open(os.path.join(CASE, "0", name), "w") as f:
        f.write(hdr(cls, name, "0"))
        f.write("\ndimensions %s;\n%s\nboundaryField\n{\n" % (dims, internal))
        for (bn, body) in bcs:
            f.write(" %s\n {\n%s }\n" % (bn, body))
        f.write("}\n")


nC = nx * ny * nz
uy0 = []
pvals = []
for k in range(nz):
    for j in range(ny):
        for i in range(nx):
            pvals.append(dp * (1.0 - (i + 0.5) * dx / Lx))
pbody = "internalField nonuniform List<scalar>\n%d\n(\n" % nC + "".join("%.12g\n" % v for v in pvals) + ");"
field("U", "volVectorField", "[0 1 -1 0 0 0 0]", "internalField uniform (0 0 0);", [
    ("inlet", "  type zeroGradient;\n"), ("outlet", "  type zeroGradient;\n"),
    ("wallBottom", "  type noSlip;\n"), ("wallTop", "  type noSlip;\n"),
    ("zLow", "  type slip;\n"), ("zHigh", "  type slip;\n")])
field("p_rgh", "volScalarField", "[1 -1 -2 0 0 0 0]", pbody, [
    ("inlet", "  type fixedValue;\n  value uniform %.12g;\n" % dp),
    ("outlet", "  type fixedValue;\n  value uniform 0;\n"),
    ("wallBottom", "  type zeroGradient;\n"), ("wallTop", "  type zeroGradient;\n"),
    ("zLow", "  type zeroGradient;\n"), ("zHigh", "  type zeroGradient;\n")])
field("alpha.water", "volScalarField", "[0 0 0 0 0 0 0]", "internalField uniform 1;", [
    ("inlet", "  type fixedValue;\n  value uniform 1;\n"), ("outlet", "  type fixedValue;\n  value uniform 1;\n"),
    ("wallBottom", "  type zeroGradient;\n"), ("wallTop", "  type zeroGradient;\n"),
    ("zLow", "  type zeroGradient;\n"), ("zHigh", "  type zeroGradient;\n")])

with open(os.path.join(CASE, "constant", "phaseProperties"), "w") as f:
    f.write(hdr("dictionary", "phaseProperties", "constant") + "\nphases (water air);\nsigma 0;\n")
with open(os.path.join(CASE, "constant", "physicalProperties.water"), "w") as f:
    f.write(hdr("dictionary", "physicalProperties.water", "constant") +
            "\nviscosityModel constant;\nrho %.12g;\nnu %.12g;\n" % (rho, mu / rho))
with open(os.path.join(CASE, "constant", "physicalProperties.air"), "w") as f:
    f.write(hdr("dictionary", "physicalProperties.air", "constant") + "\nviscosityModel constant;\nrho 1;\nnu 1.5e-05;\n")
with open(os.path.join(CASE, "constant", "g"), "w") as f:
    f.write(hdr("uniformDimensionedVectorField", "g", "constant") +
            "\ndimensions [0 1 -2 0 0 0 0];\nvalue (0 0 0);\n")
with open(os.path.join(CASE, "constant", "momentumTransport"), "w") as f:
    f.write(hdr("dictionary", "momentumTransport", "constant") + "\nsimulationType laminar;\n")
with open(os.path.join(CASE, "system", "controlDict"), "w") as f:
    f.write(hdr("dictionary", "controlDict", "system") +
            "\napplication gpufvm;\nstartTime 0;\nstopAt endTime;\nendTime 5;\ndeltaT 0.001;\n"
            "adjustTimeStep yes;\nmaxCo 0.4;\nmaxAlphaCo 0.4;\nmaxDeltaT 0.05;\nwriteControl runTime;\nwriteInterval 5;\n")
with open(os.path.join(CASE, "system", "fvSolution"), "w") as f:
    f.write(hdr("dictionary", "fvSolution", "system") +
            "\nPIMPLE\n{\n nOuterCorrectors 1;\n nCorrectors 4;\n nNonOrthogonalCorrectors 1;\n pRefCell -1;\n pRefValue 0;\n}\n"
            "alphaControls\n{\n nAlphaCorr 2;\n nAlphaSubCycles 2;\n cAlpha 0.7;\n}\n")
with open(os.path.join(CASE, "system", "fvSchemes"), "w") as f:
    f.write(hdr("dictionary", "fvSchemes", "system") + "\nddtSchemes { default Euler; }\n")

info = {"case": "gate1_poiseuille3d", "Lx": Lx, "Ly": Ly, "Lz": Lz, "nx": nx, "ny": ny, "nz": nz,
        "rho": rho, "mu": mu, "dp": dp, "G": dp / Lx, "umax": dp / Lx * Ly * Ly / (8.0 * mu)}
with open(os.path.join(CASE, "case_info.json"), "w") as f:
    json.dump(info, f, indent=1)
print("wrote", CASE, "cells", nC, info)
