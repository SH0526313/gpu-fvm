"""gpufvm Gate-1 case generator (OpenFOAM-style case layout, ASCII polyMesh).

Writes two 2D cases (one-cell-thick, empty frontAndBack):
  gate1_poiseuille  - pressure-driven Newtonian channel, analytic u(y)=G*y*(H-y)/(2*mu)
  gate1_capillary   - vertical slot with a liquid column + gas cap, static contact angle,
                      Young-Laplace jump dp = sigma*cos(theta)/R (2D slot)

Usage:  python make_gate1_cases.py [--outroot cases]
"""
import argparse
import json
import math
import os

ap = argparse.ArgumentParser()
ap.add_argument("--outroot", default=None)
args = ap.parse_args()
ROOT = args.outroot or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cases")
ROOT = os.path.abspath(ROOT)
DZ = 0.01  # 2D slab thickness (irrelevant for planar 2D, only sets V)

def header(cls, obj, loc):
    return ("FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       %s;\n"
            "    location    \"%s\";\n    object      %s;\n}\n" % (cls, loc, obj))

def write_mesh(case, nx, ny, Lx, Ly, side_patches):
    """side_patches: dict with keys 'x0','x1','y0','y1': (name, type)"""
    d = os.path.join(case, "constant", "polyMesh")
    os.makedirs(d, exist_ok=True)
    dx, dy = Lx / nx, Ly / ny
    def vid(i, j, k): return i + (nx + 1) * (j + (ny + 1) * k)
    def cid(i, j): return i + nx * j

    faces, own, nei = [], [], []
    for j in range(ny):
        for i in range(1, nx):
            faces.append([vid(i, j, 0), vid(i, j + 1, 0), vid(i, j + 1, 1), vid(i, j, 1)])
            own.append(cid(i - 1, j)); nei.append(cid(i, j))
    for j in range(1, ny):
        for i in range(nx):
            faces.append([vid(i, j, 0), vid(i, j, 1), vid(i + 1, j, 1), vid(i + 1, j, 0)])
            own.append(cid(i, j - 1)); nei.append(cid(i, j))

    patches = []
    # x0 side (outward -x)
    name, typ = side_patches["x0"]; pf, po = [], []
    for j in range(ny):
        pf.append([vid(0, j, 0), vid(0, j, 1), vid(0, j + 1, 1), vid(0, j + 1, 0)]); po.append(cid(0, j))
    patches.append((name, typ, pf, po))
    # x1 side (outward +x)
    name, typ = side_patches["x1"]; pf, po = [], []
    for j in range(ny):
        pf.append([vid(nx, j, 0), vid(nx, j + 1, 0), vid(nx, j + 1, 1), vid(nx, j, 1)]); po.append(cid(nx - 1, j))
    patches.append((name, typ, pf, po))
    # y0 side (outward -y)
    name, typ = side_patches["y0"]; pf, po = [], []
    for i in range(nx):
        pf.append([vid(i, 0, 0), vid(i + 1, 0, 0), vid(i + 1, 0, 1), vid(i, 0, 1)]); po.append(cid(i, 0))
    patches.append((name, typ, pf, po))
    # y1 side (outward +y)
    name, typ = side_patches["y1"]; pf, po = [], []
    for i in range(nx):
        pf.append([vid(i, ny, 0), vid(i, ny, 1), vid(i + 1, ny, 1), vid(i + 1, ny, 0)]); po.append(cid(i, ny - 1))
    patches.append((name, typ, pf, po))
    # empty front/back
    pf, po = [], []
    for j in range(ny):
        for i in range(nx):
            pf.append([vid(i, j, 0), vid(i, j + 1, 0), vid(i + 1, j + 1, 0), vid(i + 1, j, 0)]); po.append(cid(i, j))
    for j in range(ny):
        for i in range(nx):
            pf.append([vid(i, j, 1), vid(i + 1, j, 1), vid(i + 1, j + 1, 1), vid(i, j + 1, 1)]); po.append(cid(i, j))
    patches.append(("frontAndBack", "empty", pf, po))

    all_faces = list(faces); all_own = list(own)
    pstart = []
    for (name, typ, pf, po) in patches:
        pstart.append((name, typ, len(pf), len(all_faces)))
        all_faces += pf; all_own += po

    with open(os.path.join(d, "points"), "w") as f:
        f.write(header("vectorField", "points", "constant/polyMesh"))
        f.write("\n%d\n(\n" % ((nx + 1) * (ny + 1) * 2))
        for k in range(2):
            for j in range(ny + 1):
                for i in range(nx + 1):
                    f.write("(%.12g %.12g %.12g)\n" % (i * dx, j * dy, k * DZ))
        f.write(")\n")
    with open(os.path.join(d, "faces"), "w") as f:
        f.write(header("faceList", "faces", "constant/polyMesh"))
        f.write("\n%d\n(\n" % len(all_faces))
        for v in all_faces:
            f.write("4(%d %d %d %d)\n" % tuple(v))
        f.write(")\n")
    with open(os.path.join(d, "owner"), "w") as f:
        f.write(header("labelList", "owner", "constant/polyMesh"))
        f.write("\n%d\n(\n" % len(all_own)); f.write("\n".join(str(x) for x in all_own)); f.write("\n)\n")
    with open(os.path.join(d, "neighbour"), "w") as f:
        f.write(header("labelList", "neighbour", "constant/polyMesh"))
        f.write("\n%d\n(\n" % len(nei)); f.write("\n".join(str(x) for x in nei)); f.write("\n)\n")
    with open(os.path.join(d, "boundary"), "w") as f:
        f.write(header("polyBoundaryMesh", "boundary", "constant/polyMesh"))
        f.write("\n%d\n(\n" % len(pstart))
        for (name, typ, nf, sf) in pstart:
            f.write("    %s\n    {\n        type %s;\n        nFaces %d;\n        startFace %d;\n    }\n"
                    % (name, typ, nf, sf))
        f.write(")\n")
    return {"dx": dx, "dy": dy, "nx": nx, "ny": ny, "Lx": Lx, "Ly": Ly}

def write_field(case, name, cls, dims, internal, patches):
    """patches: list of (name, body-string) in the same order as the mesh patches."""
    p = os.path.join(case, "0"); os.makedirs(p, exist_ok=True)
    with open(os.path.join(p, name), "w") as f:
        f.write(header(cls, name, "0"))
        f.write("\ndimensions %s;\n%s\nboundaryField\n{\n" % (dims, internal))
        for (bn, body) in patches:
            f.write("    %s\n    {\n%s    }\n" % (bn, body))
        f.write("}\n")

def write_case_dicts(case, water, air, sigma, g, ctrl, fv_sol, extra_files=None):
    c = os.path.join(case, "constant"); os.makedirs(c, exist_ok=True)
    os.makedirs(os.path.join(case, "system"), exist_ok=True)
    with open(os.path.join(c, "phaseProperties"), "w") as f:
        f.write(header("dictionary", "phaseProperties", "constant"))
        f.write("\nphases (water air);\nsigma %.12g;\n" % sigma)
    with open(os.path.join(c, "physicalProperties.water"), "w") as f:
        f.write(header("dictionary", "physicalProperties.water", "constant"))
        f.write("\nviscosityModel %s;\nrho %.12g;\nnu %.12g;\n" % (water.get("model", "constant"), water["rho"], water["nu"]))
        if water.get("model") == "muPhiGammaVoFDST":
            f.write("muPhiGammaVoFDSTCoeffs\n{\n")
            for k, v in water.items():
                if k in ("model", "rho", "nu"):
                    continue
                f.write("    %s %s;\n" % (k, v))
            f.write("}\n")
    with open(os.path.join(c, "physicalProperties.air"), "w") as f:
        f.write(header("dictionary", "physicalProperties.air", "constant"))
        f.write("\nviscosityModel constant;\nrho %.12g;\nnu %.12g;\n" % (air["rho"], air["nu"]))
    with open(os.path.join(c, "g"), "w") as f:
        f.write(header("uniformDimensionedVectorField", "g", "constant"))
        f.write("\ndimensions [0 1 -2 0 0 0 0];\nvalue (%.12g %.12g %.12g);\n" % tuple(g))
    with open(os.path.join(c, "momentumTransport"), "w") as f:
        f.write(header("dictionary", "momentumTransport", "constant"))
        f.write("\nsimulationType laminar;\n")
    with open(os.path.join(case, "system", "controlDict"), "w") as f:
        f.write(header("dictionary", "controlDict", "system"))
        f.write("\napplication gpufvm;\nstartTime %.12g;\nstopAt endTime;\nendTime %.12g;\ndeltaT %.12g;\n"
                % (ctrl.get("startTime", 0.0), ctrl["endTime"], ctrl["deltaT"]))
        f.write("adjustTimeStep %s;\nmaxCo %.12g;\nmaxAlphaCo %.12g;\nmaxDeltaT %.12g;\n"
                % ("yes" if ctrl.get("adjustTimeStep", True) else "no", ctrl["maxCo"], ctrl["maxAlphaCo"], ctrl["maxDeltaT"]))
        f.write("writeControl runTime;\nwriteInterval %.12g;\nwriteFormat ascii;\nwritePrecision 8;\n" % ctrl.get("writeInterval", ctrl["endTime"]))
    with open(os.path.join(case, "system", "fvSolution"), "w") as f:
        f.write(header("dictionary", "fvSolution", "system"))
        f.write("\nPIMPLE\n{\n    nOuterCorrectors %d;\n    nCorrectors %d;\n    nNonOrthogonalCorrectors %d;\n"
                % (fv_sol.get("nOuter", 1), fv_sol.get("nCorr", 2), fv_sol.get("nNonOrth", 1)))
        f.write("    pRefCell %d;\n    pRefValue %.12g;\n}\n" % (fv_sol.get("pRefCell", -1), fv_sol.get("pRefValue", 0.0)))
        f.write("alphaControls\n{\n    nAlphaCorr %d;\n    nAlphaSubCycles %d;\n    cAlpha %.12g;\n}\n"
                % (fv_sol.get("nAlphaCorr", 2), fv_sol.get("nAlphaSubCycles", 2), fv_sol.get("cAlpha", 0.7)))
    with open(os.path.join(case, "system", "fvSchemes"), "w") as f:
        f.write(header("dictionary", "fvSchemes", "system"))
        f.write("\nddtSchemes { default Euler; }\ngradSchemes { default Gauss linear; }\ndivSchemes\n{\n"
                "    default none;\n    div(rhoPhi,U) Gauss linearUpwind grad(U);\n"
                "    div(phi,alpha) Gauss vanLeer;\n    div(phirb,alpha) Gauss interfaceCompression;\n}\n"
                "laplacianSchemes { default Gauss linear corrected; }\n")
    for name, content in (extra_files or {}).items():
        with open(os.path.join(case, name), "w") as f:
            f.write(content)

# ---------------------------------------------------------------------------
# Gate 1a: Newtonian Poiseuille channel (pressure driven)
# ---------------------------------------------------------------------------
def make_poiseuille(case):
    Lx, Ly = 0.10, 0.01
    nx, ny = 100, 20
    rho, mu = 1000.0, 0.1
    nu = mu / rho
    dp = 1.0                      # p_in - p_out [Pa]
    G = dp / Lx
    umax = G * Ly * Ly / (8.0 * mu)
    side = {"x0": ("inlet", "patch"), "x1": ("outlet", "patch"),
            "y0": ("wallBottom", "wall"), "y1": ("wallTop", "wall")}
    geom = write_mesh(case, nx, ny, Lx, Ly, side)
    names = ["inlet", "outlet", "wallBottom", "wallTop", "frontAndBack"]
    write_field(case, "U", "volVectorField", "[0 1 -1 0 0 0 0]", "internalField uniform (0 0 0);", [
        ("inlet", "        type zeroGradient;\n"),
        ("outlet", "        type zeroGradient;\n"),
        ("wallBottom", "        type noSlip;\n"),
        ("wallTop", "        type noSlip;\n"),
        ("frontAndBack", "        type empty;\n")])
    # consistent initial pressure: fully developed linear p = dp*(1 - x/L)
    dx = Lx / nx
    pbody = "internalField nonuniform List<scalar>\n%d\n(\n" % (nx * ny)
    for j in range(ny):
        for i in range(nx):
            xc = (i + 0.5) * dx
            pbody += "%.12g\n" % (dp * (1.0 - xc / Lx))
    pbody += ");"
    write_field(case, "p_rgh", "volScalarField", "[1 -1 -2 0 0 0 0]", pbody, [
        ("inlet", "        type fixedValue;\n        value uniform %.12g;\n" % dp),
        ("outlet", "        type fixedValue;\n        value uniform 0;\n"),
        ("wallBottom", "        type zeroGradient;\n"),
        ("wallTop", "        type zeroGradient;\n"),
        ("frontAndBack", "        type empty;\n")])
    write_field(case, "alpha.water", "volScalarField", "[0 0 0 0 0 0 0]", "internalField uniform 1;", [
        ("inlet", "        type fixedValue;\n        value uniform 1;\n"),
        ("outlet", "        type fixedValue;\n        value uniform 1;\n"),
        ("wallBottom", "        type zeroGradient;\n"),
        ("wallTop", "        type zeroGradient;\n"),
        ("frontAndBack", "        type empty;\n")])
    write_case_dicts(case,
        water={"model": "constant", "rho": rho, "nu": nu},
        air={"rho": 1.0, "nu": 1.5e-5},
        sigma=0.0, g=(0.0, 0.0, 0.0),
        ctrl={"endTime": 5.0, "deltaT": 1e-3, "maxCo": 0.4, "maxAlphaCo": 0.4, "maxDeltaT": 0.05, "writeInterval": 5.0},
        fv_sol={"nOuter": 1, "nCorr": 4, "nNonOrth": 1, "pRefCell": -1, "pRefValue": 0.0})
    info = {"case": "gate1_poiseuille", "Lx": Lx, "Ly": Ly, "nx": nx, "ny": ny, "rho": rho, "mu": mu,
            "dp": dp, "G": G, "umax": umax, "nu": nu, "regime": "newtonian"}
    with open(os.path.join(case, "case_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info

# ---------------------------------------------------------------------------
# Gate 1b: capillary column (2D slot, static contact angle, Young-Laplace)
# ---------------------------------------------------------------------------
def make_capillary(case):
    R = 1.0e-3                     # half width
    Lx, Ly = 2.0 * R, 0.012
    nx, ny = 16, 80
    rho1, nu1 = 1000.0, 1.0e-4
    rho2, nu2 = 1.0, 1.5e-5
    sigma = 0.06
    theta_deg = 60.0
    gmag = 9.81
    dp_y = sigma * math.cos(math.radians(theta_deg)) / R   # Young-Laplace (2D slot)
    h0 = 0.006                     # initial liquid column height (flat interface)
    dx, dy = Lx / nx, Ly / ny
    side = {"x0": ("wallLeft", "wall"), "x1": ("wallRight", "wall"),
            "y0": ("wallBottom", "wall"), "y1": ("top", "patch")}
    geom = write_mesh(case, nx, ny, Lx, Ly, side)
    # alpha: 1 below h0, 0 above (cell centres)
    vals = []
    for j in range(ny):
        yc = (j + 0.5) * dy
        vals.append(1.0 if yc < h0 else 0.0)
    # cell id = i + nx*j, so replicate per row: row j repeated nx times
    alpha_body = "internalField nonuniform List<scalar>\n%d\n(\n" % (nx * ny)
    alpha_body += "".join("%.12g\n" % vals[j] for j in range(ny) for _ in range(nx)) + ");"
    write_field(case, "U", "volVectorField", "[0 1 -1 0 0 0 0]", "internalField uniform (0 0 0);", [
        ("wallLeft", "        type noSlip;\n"),
        ("wallRight", "        type noSlip;\n"),
        ("wallBottom", "        type noSlip;\n"),
        ("top", "        type zeroGradient;\n"),
        ("frontAndBack", "        type empty;\n")])
    # consistent hydrostatic p_rgh: gas 0; liquid = (rho_g - rho_l) * g.y_interface
    gh_i = -gmag * h0
    pr_liq = (rho2 - rho1) * gh_i
    pbody = "internalField nonuniform List<scalar>\n%d\n(\n" % (nx * ny)
    for j in range(ny):
        yc = (j + 0.5) * dy
        pv = pr_liq if yc < h0 else 0.0
        for i in range(nx):
            pbody += "%.12g\n" % pv
    pbody += ");"
    write_field(case, "p_rgh", "volScalarField", "[1 -1 -2 0 0 0 0]", pbody, [
        ("wallLeft", "        type zeroGradient;\n"),
        ("wallRight", "        type zeroGradient;\n"),
        ("wallBottom", "        type zeroGradient;\n"),
        ("top", "        type fixedValue;\n        value uniform 0;\n"),
        ("frontAndBack", "        type empty;\n")])
    ca = lambda: ("        type contactAngle;\n        theta uniform %.12g;\n        value uniform 0;\n" % theta_deg)
    write_field(case, "alpha.water", "volScalarField", "[0 0 0 0 0 0 0]", alpha_body, [
        ("wallLeft", ca()),
        ("wallRight", ca()),
        ("wallBottom", ca()),
        ("top", "        type zeroGradient;\n"),
        ("frontAndBack", "        type empty;\n")])
    write_case_dicts(case,
        water={"model": "constant", "rho": rho1, "nu": nu1},
        air={"rho": rho2, "nu": nu2},
        sigma=sigma, g=(0.0, -gmag, 0.0),
        ctrl={"endTime": 0.05, "deltaT": 1e-5, "maxCo": 0.4, "maxAlphaCo": 0.4, "maxDeltaT": 2e-5, "writeInterval": 0.05},
        fv_sol={"nOuter": 1, "nCorr": 2, "nNonOrth": 1, "pRefCell": -1, "pRefValue": 0.0})
    info = {"case": "gate1_capillary", "R": R, "Lx": Lx, "Ly": Ly, "nx": nx, "ny": ny,
            "rho1": rho1, "nu1": nu1, "rho2": rho2, "nu2": nu2, "sigma": sigma, "theta_deg": theta_deg,
            "g": gmag, "h0": h0, "dp_young_laplace": dp_y, "dx": dx, "dy": dy,
            "Rc_analytic": R / math.cos(math.radians(theta_deg)), "regime": "capillary"}
    with open(os.path.join(case, "case_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info

if __name__ == "__main__":
    os.makedirs(ROOT, exist_ok=True)
    i1 = make_poiseuille(os.path.join(ROOT, "gate1_poiseuille"))
    i2 = make_capillary(os.path.join(ROOT, "gate1_capillary"))
    print("wrote", os.path.join(ROOT, "gate1_poiseuille"))
    print(json.dumps(i1, indent=1))
    print("wrote", os.path.join(ROOT, "gate1_capillary"))
    print(json.dumps(i2, indent=1))
