// tests/test_foam_io.cpp - verifies readFoamCase on the real U3_k020 case and synthetic fixtures
// language: C++17
#include "fvmcfd/foam_io.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <stdexcept>
#include <vector>

using namespace fvmcfd;
namespace fs = std::filesystem;

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond)                                                                                     \
    do {                                                                                                \
        ++g_checks;                                                                                     \
        if (!(cond)) {                                                                                  \
            ++g_failed;                                                                                 \
            std::cout << "FAIL line " << __LINE__ << ": " #cond "\n";                                   \
        }                                                                                               \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                                           \
    do {                                                                                                \
        ++g_checks;                                                                                     \
        const double va = (a), vb = (b);                                                                \
        if (!(std::fabs(va - vb) <= (tol))) {                                                           \
            ++g_failed;                                                                                 \
            std::cout << "FAIL line " << __LINE__ << ": " #a " = " << va << " expected " << vb << "\n"; \
        }                                                                                               \
    } while (0)

static int patch_index(const PolyMesh& m, const std::string& name)
{
    for (size_t i = 0; i < m.patches.size(); ++i)
        if (m.patches[i].name == name) return static_cast<int>(i);
    return -1;
}

static void write_file(const fs::path& p, const std::string& s)
{
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary);
    f << s;
}

static bool throws_containing(const std::string& case_dir, const std::string& needle, std::string* msg = nullptr)
{
    try {
        (void)readFoamCase(case_dir, "0");
    } catch (const std::exception& e) {
        if (msg) *msg = e.what();
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

struct TinyOpts {
    bool old_layout = false;
    bool with_nu = true;
};

static void make_tiny_case(const fs::path& base, const TinyOpts& o)
{
    const std::string h = "FoamFile { version 2.0; format ascii; class dictionary; object test; }\n";

    write_file(base / "constant/polyMesh/points", R"(FoamFile { version 2.0; format ascii; class vectorField; object points; }
8
(
(0 0 0) (1 0 0) (1 1 0) (0 1 0) (0 0 1) (1 0 1) (1 1 1) (0 1 1)
)
)");
    write_file(base / "constant/polyMesh/faces", R"(FoamFile { version 2.0; format ascii; class faceList; object faces; }
6
(
4(0 1 2 3)
4 (4 5 6 7)
4(0 4 7 3)
4(1 2 6 5)
4(0 1 5 4)
4(3 7 6 2)
)
)");
    write_file(base / "constant/polyMesh/owner", R"(FoamFile { version 2.0; format ascii; class labelList; object owner; }
6
(
0
0
0
0
0
0
)
)");
    write_file(base / "constant/polyMesh/neighbour", R"(FoamFile { version 2.0; format ascii; class labelList; object neighbour; }
0
(
)
)");
    write_file(base / "constant/polyMesh/boundary", R"(FoamFile { version 2.0; format ascii; class polyBoundaryMesh; object boundary; }
1
(
    walls
    {
        type wall;
        inGroups 1(wall);
        nFaces 6;
        startFace 0;
    }
)
)");

    write_file(base / "0/U", R"(FoamFile { version 2.0; format ascii; class volVectorField; object U; }
dimensions [0 1 -1 0 0 0 0];
internalField uniform (1 2 3);
boundaryField
{
    walls
    {
        type fixedValue;
        value nonuniform List<vector> 6 ((0.5 0.25 0.125) (0.5 0.25 0.125) (0.5 0.25 0.125) (0.5 0.25 0.125) (0.5 0.25 0.125) (0.5 0.25 0.125));
        valueFraction uniform 0.5;
        refValue uniform (1 0 0);
        refGrad uniform (0 0 0);
        inletValue uniform (2 0 0);
        freestreamValue uniform (3 0 0);
    }
}
)");
    write_file(base / "0/p", R"(FoamFile { version 2.0; format ascii; class volScalarField; object p; }
dimensions [0 2 -2 0 0 0 0];
internalField nonuniform List<scalar> 1 (0.5);
boundaryField
{
    walls { type calculated; value $internalField; }
}
)");

    if (o.old_layout) {
        write_file(base / "system/controlDict", h + R"(application icoTest;
solver incompressibleFluid;
startTime 0.0;
endTime 2.0;
deltaT 0.005;
adjustTimeStep no;
writeControl timeStep;
writeInterval 0.25;
functions
{
    forces
    {
        type forces;
        patches (walls);
        rho rhoInf;
        rhoInf 1.3;
        CofR (0.1 0.2 0.3);
    }
}
)");
        write_file(base / "constant/dynamicMeshDict", h + R"(dynamicFvMesh dynamicMotionSolverFvMesh;
motionSolverLibs ("libfvMotionSolvers.so");
solver solidBody;
solidBodyMotionFvMeshCoeffs
{
    solidBodyMotionFunction rotatingMotion;
    origin (1 0 0);
    axis (1 0 0);
    omega table ( (0 1) (0.5 2) );
}
)");
        write_file(base / "constant/turbulenceProperties", h + R"(simulationType RAS;
RAS
{
    RASModel kEpsilon;
    turbulence off;
}
)");
        if (o.with_nu) {
            write_file(base / "constant/transportProperties", h + R"(transportModel Newtonian;
nu [0 2 -1 0 0 0 0] 2e-05;
phase1
{
    nu 1;
}
)");
        } else {
            write_file(base / "constant/transportProperties", h + "transportModel Newtonian;\n");
        }
    } else {
        write_file(base / "system/controlDict", h + R"(application icoTest;
solver incompressibleFluid;
startTime 0.0;
endTime 2.0;
deltaT 0.005;
adjustTimeStep yes;
maxCo 0.5;
maxDeltaT 1.0;
writeControl adjustableRunTime;
writeInterval 0.25;
functions
{
    forceCoeffs
    {
        type forceCoeffs;
        patches (walls);
        rho rhoInf;
        rhoInf 1.2;
        CofR (0 0 0);
        liftDir (0 0 1);
        dragDir (1 0 0);
        pitchAxis (0 1 0);
        magUInf 3;
        lRef 2;
        Aref 0.5;
    }
}
)");
        write_file(base / "constant/dynamicMeshDict", h + R"(mover
{
    type motionSolver;
    motionSolver solidBody;
    solidBodyMotionFunction rotatingMotion;
    select all;
    origin (0 0.5 0);
    axis (0 0 1);
    omega constant 2.5;
}
)");
        write_file(base / "constant/momentumTransport", h + R"(simulationType RAS;
RAS
{
    model kOmegaSST;
    turbulence on;
    printCoeffs on;
}
)");
        write_file(base / "constant/physicalProperties", h + R"(viscosityModel constant;
rho [1 -3 0 0 0 0 0] 1.225;
nu [0 2 -1 0 0 0 0] 1.5e-05;
)");
    }

    write_file(base / "system/fvSchemes", h + R"(ddtSchemes { default backward; }
gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes { default none; div(phi,U) Gauss linearUpwind grad(U); div(phi,k) Gauss upwind; div(phi,omega) Gauss limitedLinear 1; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
)");
    write_file(base / "system/fvSolution", h + R"(solvers
{
    "pcorr.*"
    {
        solver GAMG;
        tolerance 1e-2;
        relTol 0;
    }
    p
    {
        $pcorr;
        tolerance 1e-8;
        relTol 0.05;
        maxIter 500;
    }
    "(U|k).*"
    {
        solver PBiCGStab;
        preconditioner DILU;
        tolerance 1e-9;
        relTol 0.1;
    }
}
PIMPLE
{
    nOuterCorrectors 3;
    nCorrectors 1;
    nNonOrthogonalCorrectors 1;
    consistent yes;
    correctPhi no;
    correctMeshPhi no;
    pRefCell 0;
    pRefValue 1.0;
}
relaxationFactors
{
    equations
    {
        ".*" 0.7;
        U 0.5;
    }
}
)");
}

static void test_real_case(const std::string& case_dir)
{
    const auto t0 = std::chrono::steady_clock::now();
    const FoamCase c = readFoamCase(case_dir, "0");
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "[real] readFoamCase(U3_k020, \"0\") took " << ms << " ms\n";

    const PolyMesh& m = c.mesh;
    CHECK(m.nCells == 18872);
    CHECK(m.nFaces == 76238);
    CHECK(m.nPoints == 37858);
    CHECK(m.nInternalFaces == 36994);
    CHECK(static_cast<int>(m.points.size()) == 37858);
    CHECK(static_cast<int>(m.owner.size()) == 76238);
    CHECK(static_cast<int>(m.neighbour.size()) == 36994);
    CHECK(static_cast<int>(m.faceStart.size()) == 76239);
    CHECK(m.faceStart.front() == 0);
    CHECK(m.faceStart.back() == static_cast<int>(m.faceVerts.size()));
    long long boundary_faces = 0;
    for (const auto& p : m.patches) boundary_faces += p.nFaces;
    CHECK(static_cast<long long>(m.nInternalFaces) + boundary_faces == m.nFaces);
    CHECK(boundary_faces == 39244);

    CHECK(m.patches.size() == 5);
    if (m.patches.size() == 5) {
        const char* names[5] = {"front", "back", "plate_lo", "plate_hi", "farfield"};
        const char* types[5] = {"empty", "empty", "wall", "wall", "patch"};
        const int nf[5] = {18872, 18872, 694, 694, 112};
        const int sf[5] = {36994, 55866, 74738, 75432, 76126};
        for (int i = 0; i < 5; ++i) {
            CHECK(m.patches[static_cast<size_t>(i)].name == names[i]);
            CHECK(m.patches[static_cast<size_t>(i)].type == types[i]);
            CHECK(m.patches[static_cast<size_t>(i)].nFaces == nf[i]);
            CHECK(m.patches[static_cast<size_t>(i)].startFace == sf[i]);
        }
    }

    CHECK(c.U.present);
    CHECK(c.p.present);
    CHECK(c.k.present);
    CHECK(c.omega.present);
    CHECK(c.nut.present);
    CHECK(c.U.nComp == 3);
    CHECK(c.p.nComp == 1);
    CHECK(static_cast<int>(c.U.internal.size()) == 3 * 18872);
    CHECK(static_cast<int>(c.p.internal.size()) == 18872);
    CHECK(static_cast<int>(c.k.internal.size()) == 18872);
    CHECK(static_cast<int>(c.omega.internal.size()) == 18872);
    CHECK(static_cast<int>(c.nut.internal.size()) == 18872);
    CHECK(c.U.bc.size() == m.patches.size());
    CHECK_NEAR(c.U.internal[0], 4.0000994, 1e-7);
    CHECK_NEAR(c.U.internal[1], 2.6321796e-22, 1e-28);
    CHECK_NEAR(c.U.internal[2], 0.00026165946, 1e-12);
    CHECK_NEAR(c.p.internal[0], 0.0014883043, 1e-10);

    const int i_front = patch_index(m, "front");
    const int i_back = patch_index(m, "back");
    const int i_plo = patch_index(m, "plate_lo");
    const int i_phi = patch_index(m, "plate_hi");
    const int i_far = patch_index(m, "farfield");
    CHECK(i_front == 0 && i_back == 1 && i_plo == 2 && i_phi == 3 && i_far == 4);

    CHECK(c.U.bc[static_cast<size_t>(i_far)].type == "freestreamVelocity");
    CHECK(c.U.bc[static_cast<size_t>(i_plo)].type == "movingWallVelocity");
    CHECK(c.U.bc[static_cast<size_t>(i_phi)].type == "movingWallVelocity");
    CHECK(c.U.bc[static_cast<size_t>(i_front)].type == "empty");
    CHECK(c.p.bc[static_cast<size_t>(i_far)].type == "freestreamPressure");
    CHECK(c.p.bc[static_cast<size_t>(i_plo)].type == "zeroGradient");
    CHECK(c.k.bc[static_cast<size_t>(i_plo)].type == "kqRWallFunction");
    CHECK(c.k.bc[static_cast<size_t>(i_far)].type == "inletOutlet");
    CHECK(c.omega.bc[static_cast<size_t>(i_plo)].type == "omegaWallFunction");
    CHECK(c.nut.bc[static_cast<size_t>(i_plo)].type == "nutLowReWallFunction");

    // U farfield freestreamValue uniform (4 0 0) on all 112 faces
    {
        const auto& fv = c.U.bc[static_cast<size_t>(i_far)].freestreamValue;
        CHECK(fv.size() == 112 * 3);
        bool all_ok = fv.size() == 112 * 3;
        for (size_t f = 0; all_ok && f < 112; ++f) {
            all_ok = fv[f * 3 + 0] == 4.0 && fv[f * 3 + 1] == 0.0 && fv[f * 3 + 2] == 0.0;
        }
        CHECK(all_ok);
        const auto& v = c.U.bc[static_cast<size_t>(i_far)].value;
        CHECK(v.size() == 112 * 3 && v[0] == 4.0 && v[1] == 0.0 && v[2] == 0.0);
    }
    {
        const auto& v = c.U.bc[static_cast<size_t>(i_plo)].value;
        CHECK(v.size() == 694 * 3);
        bool all_zero = v.size() == 694 * 3;
        for (double x : v) if (x != 0.0) all_zero = false;
        CHECK(all_zero);
    }
    {
        const auto& iv = c.k.bc[static_cast<size_t>(i_far)].inletValue;
        CHECK(iv.size() == 112);
        CHECK(iv.size() == 112 && iv[0] == 0.0006 && iv[111] == 0.0006);
        const auto& pv = c.p.bc[static_cast<size_t>(i_far)].freestreamValue;
        CHECK(pv.size() == 112 && pv[0] == 0.0);
        CHECK(c.p.bc[static_cast<size_t>(i_plo)].value.empty());
    }

    // transport
    CHECK(c.transport.hasNu);
    CHECK(c.transport.hasRho);
    CHECK_NEAR(c.transport.nu, 1.5e-5, 1e-12);
    CHECK_NEAR(c.transport.rho, 1.225, 1e-12);

    // turbulence
    CHECK(c.turbulence.simulationType == "RAS");
    CHECK(c.turbulence.model == "kOmegaSST");
    CHECK(c.turbulence.turbulenceOn == true);

    // time
    CHECK(c.time.application == "foamRun");
    CHECK(c.time.solverName == "incompressibleFluid");
    CHECK_NEAR(c.time.startTime, 0.0, 0.0);
    CHECK_NEAR(c.time.endTime, 0.159857278591, 1e-15);
    CHECK_NEAR(c.time.deltaT, 1e-4, 1e-15);
    CHECK(c.time.adjustTimeStep == false);
    CHECK_NEAR(c.time.maxCo, 1.0, 0.0);
    CHECK(c.time.writeControl == "adjustableRunTime");
    CHECK_NEAR(c.time.writeInterval, 0.04, 1e-15);
    CHECK(c.time.maxDeltaT > 1e299);

    // schemes
    CHECK(c.schemes.ddt == "Euler");
    CHECK(c.schemes.gradDefault == "Gauss linear");
    CHECK(c.schemes.gradU == "cellLimited Gauss linear 1");
    CHECK(c.schemes.divU == "Gauss linearUpwind grad(U)");
    CHECK(c.schemes.divK == "Gauss upwind");
    CHECK(c.schemes.divOmega == "Gauss upwind");
    CHECK(c.schemes.laplacian == "Gauss linear corrected");
    CHECK(c.schemes.interpolation == "linear");
    CHECK(c.schemes.snGrad == "corrected");

    // PIMPLE + linear solvers + relaxation
    CHECK(c.pimple.nOuterCorrectors == 2);
    CHECK(c.pimple.nCorrectors == 2);
    CHECK(c.pimple.nNonOrthogonalCorrectors == 0);
    CHECK(c.pimple.consistent == false);
    CHECK(c.pimple.correctPhi == true);
    CHECK(c.pimple.correctMeshPhi == true);
    CHECK(c.pimple.pRefCell == -1);
    CHECK_NEAR(c.pimple.pRefValue, 0.0, 0.0);
    CHECK(c.pimple.pSolver.solver == "GAMG");
    CHECK_NEAR(c.pimple.pSolver.tolerance, 1e-6, 1e-15);
    CHECK_NEAR(c.pimple.pSolver.relTol, 0.0, 0.0);  // resolved from pFinal ($p; relTol 0;)
    CHECK(c.pimple.pSolver.maxIter == 1000);
    CHECK(c.pimple.uSolver.solver == "smoothSolver");
    CHECK_NEAR(c.pimple.uSolver.tolerance, 1e-9, 1e-18);
    CHECK_NEAR(c.pimple.uSolver.relTol, 0.0, 0.0);
    CHECK(c.pimple.uSolver.maxIter == 1000);
    CHECK(c.pimple.kSolver.solver == "smoothSolver");
    CHECK_NEAR(c.pimple.kSolver.tolerance, 1e-9, 1e-18);
    CHECK_NEAR(c.pimple.kSolver.relTol, 0.0, 0.0);
    CHECK(c.pimple.omegaSolver.solver == "smoothSolver");
    CHECK_NEAR(c.pimple.omegaSolver.tolerance, 1e-9, 1e-18);
    CHECK_NEAR(c.pimple.omegaSolver.relTol, 0.0, 0.0);
    CHECK_NEAR(c.pimple.relaxU, 1.0, 0.0);
    CHECK_NEAR(c.pimple.relaxP, 1.0, 0.0);

    // motion
    CHECK(c.motion.enabled);
    CHECK(c.motion.hasOmegaTable);
    CHECK(!c.motion.hasConstantOmega);
    CHECK_NEAR(c.motion.axis.x, 0.0, 0.0);
    CHECK_NEAR(c.motion.axis.y, 1.0, 0.0);
    CHECK_NEAR(c.motion.axis.z, 0.0, 0.0);
    CHECK_NEAR(c.motion.origin.x, 0.0365384615385, 1e-12);
    CHECK_NEAR(c.motion.origin.y, 0.0, 0.0);
    CHECK_NEAR(c.motion.origin.z, 0.0, 0.0);
    CHECK(c.motion.omegaTable.size() == 4);
    if (c.motion.omegaTable.size() == 4) {
        CHECK_NEAR(c.motion.omegaTable[0].first, 0.0, 0.0);
        CHECK_NEAR(c.motion.omegaTable[0].second, 10.9473684211, 1e-9);
        CHECK_NEAR(c.motion.omegaTable[1].first, 0.0398562785912, 1e-12);
        CHECK_NEAR(c.motion.omegaTable[1].second, 10.9473684211, 1e-9);
        CHECK_NEAR(c.motion.omegaTable[2].first, 0.0398572785912, 1e-12);
        CHECK_NEAR(c.motion.omegaTable[2].second, 0.0, 0.0);
        CHECK_NEAR(c.motion.omegaTable[3].first, 1.15985727859, 1e-12);
        CHECK_NEAR(c.motion.omegaTable[3].second, 0.0, 0.0);
    }

    // forceCoeffs
    CHECK(c.force.enabled);
    CHECK(c.force.patches.size() == 2);
    if (c.force.patches.size() == 2) {
        CHECK(c.force.patches[0] == "plate_lo");
        CHECK(c.force.patches[1] == "plate_hi");
    }
    CHECK_NEAR(c.force.rhoInf, 1.225, 1e-12);
    CHECK_NEAR(c.force.CofR.x, 0.0365384615385, 1e-12);
    CHECK_NEAR(c.force.CofR.y, 0.0, 0.0);
    CHECK_NEAR(c.force.CofR.z, 0.0, 0.0);
    CHECK_NEAR(c.force.lRef, 0.146153846154, 1e-12);
    CHECK_NEAR(c.force.Aref, 0.00146153846154, 1e-15);
    CHECK(c.force.hasLiftDir && c.force.hasDragDir && c.force.hasPitchAxis);
    CHECK_NEAR(c.force.liftDir.z, 1.0, 0.0);
    CHECK_NEAR(c.force.liftDir.x, 0.0, 0.0);
    CHECK_NEAR(c.force.dragDir.x, 1.0, 0.0);
    CHECK_NEAR(c.force.dragDir.z, 0.0, 0.0);
    CHECK_NEAR(c.force.pitchAxis.y, 1.0, 0.0);
    CHECK_NEAR(c.force.magUInf, 4.0, 0.0);

    // later time dir with nonuniform boundary values
    const auto t2 = std::chrono::steady_clock::now();
    const FoamCase c2 = readFoamCase(case_dir, "0.08");
    const auto t3 = std::chrono::steady_clock::now();
    std::cout << "[real] readFoamCase(U3_k020, \"0.08\") took "
              << std::chrono::duration<double, std::milli>(t3 - t2).count() << " ms\n";
    CHECK(c2.U.present && c2.p.present && c2.k.present && c2.omega.present && c2.nut.present);
    CHECK(c2.U.bc[static_cast<size_t>(i_far)].type == "freestreamVelocity");
    {
        const auto& fv = c2.U.bc[static_cast<size_t>(i_far)].freestreamValue;
        CHECK(fv.size() == 112 * 3 && fv[0] == 4.0 && fv[1] == 0.0 && fv[2] == 0.0);
        const auto& v = c2.U.bc[static_cast<size_t>(i_far)].value;
        CHECK(v.size() == 112 * 3);
        if (v.size() == 112 * 3) {
            CHECK_NEAR(v[0], 3.9971648, 1e-7);
            CHECK_NEAR(v[1], 1.8006952e-20, 1e-26);
            CHECK_NEAR(v[2], -0.015603507, 1e-8);
        }
    }
    CHECK_NEAR(c2.U.internal[0], 4.0089443, 1e-7);
    CHECK_NEAR(c2.U.internal[2], -0.015388185, 1e-8);
    CHECK(c2.pimple.nOuterCorrectors == 2);
    CHECK(c2.motion.enabled && c2.motion.omegaTable.size() == 4);
}

static void test_tiny_cases(const fs::path& root)
{
    // --- new layout ---
    {
        const fs::path base = root / "tiny_new";
        make_tiny_case(base, TinyOpts{false, true});
        const FoamCase c = readFoamCase(base.string(), "0");
        CHECK(c.mesh.nCells == 1);
        CHECK(c.mesh.nFaces == 6);
        CHECK(c.mesh.nInternalFaces == 0);
        CHECK(c.mesh.nPoints == 8);
        CHECK(c.mesh.faceStart.size() == 7);
        CHECK(c.mesh.faceStart[1] == 4 && c.mesh.faceStart[2] == 8);
        CHECK(c.mesh.patches.size() == 1 && c.mesh.patches[0].name == "walls" &&
              c.mesh.patches[0].type == "wall");
        CHECK(c.U.present && c.p.present);
        CHECK(!c.k.present && !c.omega.present && !c.nut.present);
        CHECK(c.U.internal.size() == 3);
        CHECK(c.U.internal[0] == 1.0 && c.U.internal[1] == 2.0 && c.U.internal[2] == 3.0);
        CHECK(c.p.internal.size() == 1 && c.p.internal[0] == 0.5);
        // boundary arrays
        const PatchFieldData& u = c.U.bc[0];
        CHECK(u.type == "fixedValue");
        CHECK(u.value.size() == 18 && u.value[0] == 0.5 && u.value[1] == 0.25 && u.value[2] == 0.125);
        CHECK(u.value.size() == 18 && u.value[15] == 0.5 && u.value[17] == 0.125);
        CHECK(u.freestreamValue.size() == 18);  // 6 faces * 3 comps, uniform (3 0 0)
        CHECK(u.freestreamValue.size() == 18 && u.freestreamValue[0] == 3.0 && u.freestreamValue[3] == 3.0);
        CHECK(u.inletValue.size() == 18 && u.inletValue[0] == 2.0 && u.inletValue[17] == 0.0);
        CHECK(u.refValue.size() == 18 && u.refValue[0] == 1.0 && u.refValue[2] == 0.0);
        CHECK(u.refGrad.size() == 18 && u.refGrad[0] == 0.0 && u.refGrad[17] == 0.0);
        CHECK(u.valueFraction.size() == 6 && u.valueFraction[0] == 0.5 && u.valueFraction[5] == 0.5);
        // $internalField expansion for p
        CHECK(c.p.bc[0].type == "calculated");
        CHECK(c.p.bc[0].value.size() == 6);
        CHECK(c.p.bc[0].value.size() == 6 && c.p.bc[0].value[0] == 0.5 && c.p.bc[0].value[5] == 0.5);
        // time / force coeffs
        CHECK(c.time.application == "icoTest");
        CHECK(c.time.adjustTimeStep == true);
        CHECK_NEAR(c.time.maxCo, 0.5, 0.0);
        CHECK_NEAR(c.time.maxDeltaT, 1.0, 0.0);
        CHECK(c.time.writeControl == "adjustableRunTime");
        CHECK_NEAR(c.time.writeInterval, 0.25, 0.0);
        CHECK(c.force.enabled);
        CHECK(c.force.patches.size() == 1 && c.force.patches[0] == "walls");
        CHECK_NEAR(c.force.rhoInf, 1.2, 0.0);
        CHECK_NEAR(c.force.lRef, 2.0, 0.0);
        CHECK_NEAR(c.force.Aref, 0.5, 0.0);
        CHECK_NEAR(c.force.magUInf, 3.0, 0.0);
        CHECK(c.force.hasLiftDir && c.force.hasDragDir && c.force.hasPitchAxis);
        // motion (omega constant)
        CHECK(c.motion.enabled);
        CHECK(!c.motion.hasOmegaTable);
        CHECK(c.motion.hasConstantOmega);
        CHECK_NEAR(c.motion.constantOmega, 2.5, 0.0);
        CHECK_NEAR(c.motion.origin.y, 0.5, 0.0);
        CHECK_NEAR(c.motion.axis.z, 1.0, 0.0);
        // momentumTransport / physicalProperties
        CHECK(c.turbulence.simulationType == "RAS");
        CHECK(c.turbulence.model == "kOmegaSST");
        CHECK(c.turbulence.turbulenceOn == true);
        CHECK(c.transport.hasNu && c.transport.hasRho);
        CHECK_NEAR(c.transport.nu, 1.5e-5, 1e-12);
        CHECK_NEAR(c.transport.rho, 1.225, 1e-12);
        // schemes
        CHECK(c.schemes.ddt == "backward");
        CHECK(c.schemes.divOmega == "Gauss limitedLinear 1");
        // fvSolution macros / regex / PIMPLE / relaxation
        CHECK(c.pimple.pSolver.solver == "GAMG");
        CHECK_NEAR(c.pimple.pSolver.tolerance, 1e-8, 1e-15);
        CHECK_NEAR(c.pimple.pSolver.relTol, 0.05, 1e-15);
        CHECK(c.pimple.pSolver.maxIter == 500);
        CHECK(c.pimple.uSolver.solver == "PBiCGStab");
        CHECK(c.pimple.uSolver.preconditioner == "DILU");
        CHECK_NEAR(c.pimple.uSolver.tolerance, 1e-9, 1e-18);
        CHECK_NEAR(c.pimple.uSolver.relTol, 0.1, 1e-15);
        CHECK(c.pimple.uSolver.maxIter == 1000);
        CHECK(c.pimple.kSolver.solver == "PBiCGStab");
        CHECK(c.pimple.omegaSolver.solver.empty());  // no entry, defaults untouched
        CHECK(c.pimple.nOuterCorrectors == 3);
        CHECK(c.pimple.nCorrectors == 1);
        CHECK(c.pimple.nNonOrthogonalCorrectors == 1);
        CHECK(c.pimple.consistent == true);
        CHECK(c.pimple.correctPhi == false);
        CHECK(c.pimple.correctMeshPhi == false);
        CHECK(c.pimple.pRefCell == 0);
        CHECK_NEAR(c.pimple.pRefValue, 1.0, 0.0);
        CHECK_NEAR(c.pimple.relaxU, 0.5, 0.0);   // exact key beats ".*"
        CHECK_NEAR(c.pimple.relaxP, 0.7, 0.0);   // regex ".*"
    }

    // --- old layout + fallbacks ---
    {
        const fs::path base = root / "tiny_old";
        make_tiny_case(base, TinyOpts{true, true});
        const FoamCase c = readFoamCase(base.string(), "0");
        CHECK(c.motion.enabled);
        CHECK(!c.motion.hasConstantOmega);
        CHECK(c.motion.hasOmegaTable);
        CHECK(c.motion.omegaTable.size() == 2);
        if (c.motion.omegaTable.size() == 2) {
            CHECK_NEAR(c.motion.omegaTable[0].first, 0.0, 0.0);
            CHECK_NEAR(c.motion.omegaTable[0].second, 1.0, 0.0);
            CHECK_NEAR(c.motion.omegaTable[1].first, 0.5, 0.0);
            CHECK_NEAR(c.motion.omegaTable[1].second, 2.0, 0.0);
        }
        CHECK_NEAR(c.motion.origin.x, 1.0, 0.0);
        CHECK_NEAR(c.motion.axis.x, 1.0, 0.0);
        CHECK(c.turbulence.simulationType == "RAS");
        CHECK(c.turbulence.model == "kEpsilon");
        CHECK(c.turbulence.turbulenceOn == false);
        CHECK(c.transport.hasNu);
        CHECK_NEAR(c.transport.nu, 2e-5, 1e-12);
        CHECK(!c.transport.hasRho);
        CHECK_NEAR(c.transport.rho, 1.0, 0.0);
        CHECK(!c.force.enabled);           // forces only: fallback, not enabled
        CHECK(c.force.patches.size() == 1 && c.force.patches[0] == "walls");
        CHECK_NEAR(c.force.rhoInf, 1.3, 0.0);
        CHECK_NEAR(c.force.CofR.x, 0.1, 1e-15);
        CHECK_NEAR(c.force.CofR.y, 0.2, 1e-15);
        CHECK_NEAR(c.force.CofR.z, 0.3, 1e-15);
        CHECK(!c.force.hasLiftDir && !c.force.hasDragDir && !c.force.hasPitchAxis);
        CHECK_NEAR(c.force.liftDir.z, 1.0, 0.0);
        CHECK_NEAR(c.force.dragDir.x, 1.0, 0.0);
    }

    // --- only model entries: hasNu stays false ---
    {
        const fs::path base = root / "tiny_nonu";
        make_tiny_case(base, TinyOpts{true, false});
        const FoamCase c = readFoamCase(base.string(), "0");
        CHECK(!c.transport.hasNu);
        CHECK(!c.transport.hasRho);
        CHECK_NEAR(c.transport.nu, 0.0, 0.0);
    }
}

static void test_errors(const fs::path& root)
{
    // missing case directory
    CHECK(throws_containing((root / "does_not_exist").string(), "polyMesh"));

    // missing U
    {
        const fs::path base = root / "err_missing_U";
        make_tiny_case(base, TinyOpts{false, true});
        fs::remove(base / "0/U");
        std::string msg;
        const bool ok = throws_containing(base.string(), "U", &msg);
        CHECK(ok);
        std::cout << "[error] missing U: " << msg << "\n";
    }
    // missing p
    {
        const fs::path base = root / "err_missing_p";
        make_tiny_case(base, TinyOpts{false, true});
        fs::remove(base / "0/p");
        std::string msg;
        const bool ok = throws_containing(base.string(), "p", &msg);
        CHECK(ok);
        std::cout << "[error] missing p: " << msg << "\n";
    }
    // binary format header
    {
        const fs::path base = root / "err_binary";
        make_tiny_case(base, TinyOpts{false, true});
        write_file(base / "constant/polyMesh/points",
                   "FoamFile { version 2.0; format binary; class vectorField; object points; }\n8\n(\n)\n");
        std::string msg;
        const bool ok = throws_containing(base.string(), "binary", &msg);
        CHECK(ok);
        std::cout << "[error] binary points: " << msg << "\n";
    }
    // malformed nonuniform count
    {
        const fs::path base = root / "err_count";
        make_tiny_case(base, TinyOpts{false, true});
        write_file(base / "0/p", R"(FoamFile { version 2.0; format ascii; class volScalarField; object p; }
dimensions [0 2 -2 0 0 0 0];
internalField nonuniform List<scalar> 2 (0.5);
boundaryField
{
    walls { type calculated; value $internalField; }
}
)");
        std::string msg;
        const bool ok = throws_containing(base.string(), "expected 1", &msg);
        CHECK(ok);
        std::cout << "[error] bad count: " << msg << "\n";
    }
    // missing patch in boundaryField
    {
        const fs::path base = root / "err_patch";
        make_tiny_case(base, TinyOpts{false, true});
        write_file(base / "0/p", R"(FoamFile { version 2.0; format ascii; class volScalarField; object p; }
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    other_patch { type calculated; value uniform 0; }
}
)");
        std::string msg;
        const bool ok = throws_containing(base.string(), "walls", &msg);
        CHECK(ok);
        std::cout << "[error] missing patch: " << msg << "\n";
    }
    // face vertex out of range
    {
        const fs::path base = root / "err_vertex";
        make_tiny_case(base, TinyOpts{false, true});
        write_file(base / "constant/polyMesh/faces", R"(FoamFile { version 2.0; format ascii; class faceList; object faces; }
6
(
4(0 1 2 99)
4 (4 5 6 7)
4(0 4 7 3)
4(1 2 6 5)
4(0 1 5 4)
4(3 7 6 2)
)
)");
        std::string msg;
        const bool ok = throws_containing(base.string(), "outside", &msg);
        CHECK(ok);
        std::cout << "[error] bad vertex: " << msg << "\n";
    }
}

int main(int argc, char** argv)
{
    const std::string case_dir = (argc > 1) ? argv[1] : "cases/U3_k020";
    const fs::path tmp = fs::path("build") / "foamio" / "tmp";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    try {
        test_real_case(case_dir);
        test_tiny_cases(tmp);
        test_errors(tmp);
    } catch (const std::exception& e) {
        std::cout << "UNEXPECTED EXCEPTION: " << e.what() << "\n";
        ++g_failed;
    }

    std::cout << (g_failed == 0 ? "ALL TESTS PASSED" : "TESTS FAILED") << ": " << (g_checks - g_failed) << "/"
              << g_checks << " checks\n";
    return g_failed == 0 ? 0 : 1;
}
