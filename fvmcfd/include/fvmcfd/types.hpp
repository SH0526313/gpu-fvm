// fvmcfd — shared host-side data types (OpenFOAM polyMesh / field container)
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace fvmcfd {

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(const Vec3& a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator*(double s, const Vec3& a) { return a * s; }
inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b)
{
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double mag(const Vec3& a) { return std::sqrt(dot(a, a)); }

// OpenFOAM polyMesh topology (no geometry).
struct PolyMesh {
    int nCells = 0;
    int nFaces = 0;
    int nInternalFaces = 0;
    int nPoints = 0;

    std::vector<Vec3> points;    // nPoints
    std::vector<int> faceStart;  // nFaces + 1, offsets into faceVerts
    std::vector<int> faceVerts;
    std::vector<int> owner;      // nFaces; boundary faces have no neighbour
    std::vector<int> neighbour;  // nInternalFaces

    struct Patch {
        std::string name;
        std::string type;  // patch, wall, empty, symmetry, cyclic, ...
        int startFace = 0;
        int nFaces = 0;
        std::string neighbourPatch;  // cyclic: paired patch name
        std::string transformType;   // cyclic: "rotational" or "translational"
        Vec3 rotationAxis{0.0, 0.0, 1.0};
        Vec3 rotationCentre{0.0, 0.0, 0.0};
        bool hasRotationAxis = false;
        bool hasRotationCentre = false;
    };
    std::vector<Patch> patches;
    struct CellZone {
        std::string name;
        std::vector<int> cells;
    };
    std::vector<CellZone> cellZones;
    // per-face shift added to the neighbour cell centre (translation-cyclic merged faces)
    std::vector<Vec3> faceShift;
    // rotational cyclic merged faces: per-face rotation (axis, centre, angle) mapping the
    // owner-side face to the neighbour side (angle = 0 -> plain translation via faceShift)
    std::vector<Vec3> faceRotAxis;
    std::vector<Vec3> faceRotCentre;
    std::vector<double> faceRotAngle;
    // cyclicAMI weights: CSR rows keyed by global face index (rows only for cyclicAMI faces)
    std::vector<int> amiRowPtr;   // size nFaces+1
    std::vector<int> amiCol;      // target face index (global)
    std::vector<float> amiW;      // weights
    std::vector<Vec3> amiRotAxis; // per-face row rotation (axis) for vector fields
    std::vector<double> amiRotAngle;
};

// One boundary-field patch entry, values expanded per face.
// For vector fields arrays are face-major: [f0x f0y f0z f1x f1y f1z ...]
// with nFaces * nComp entries. Empty means the entry was absent in the file.
struct PatchFieldData {
    std::string type;
    std::vector<double> value;
    std::vector<double> freestreamValue;
    std::vector<double> inletValue;
    std::vector<double> refValue;
    std::vector<double> valueFraction;
    std::vector<double> refGrad;
    std::vector<double> theta;   // contactAngle: static contact angle per face (radians, gpufvm)
    std::vector<double> intensity;  // turbulentIntensityKineticEnergyInlet: turbulence intensity per face
    std::vector<double> Ks, Cs;     // nutkRoughWallFunction: roughness height & constant
    // flowRateInletVelocity: volumetric/mass flow rate or mean velocity
    bool hasFlowRate = false;
    bool flowRateMass = false;
    double flowRate = 0.0;
    bool hasMeanVelocity = false;
    double meanVelocity = 0.0;
    // uniformFixedValue time table (linear interpolation between entries, clamped outside)
    bool hasTimeTable = false;
    int timeTableComp = 1;
    std::vector<double> timeTableTimes, timeTableValues;
};

struct FieldData {
    std::string name;
    int nComp = 1;
    bool present = false;
    std::vector<double> internal;      // nCells * nComp
    std::vector<PatchFieldData> bc;    // same order / size as PolyMesh::patches
};

struct TimeSettings {
    std::string application;
    std::string solverName;
    double startTime = 0.0;
    double endTime = -1.0;
    double deltaT = 1e-3;
    bool adjustTimeStep = false;
    double maxCo = 1.0;
    double maxDeltaT = 1e300;
    std::string writeControl = "timeStep";
    double writeInterval = 0.0;
};

struct MotionSettings {
    bool enabled = false;
    bool translational = false;
    Vec3 translationVel{0.0, 0.0, 0.0};
    Vec3 axis{0.0, 1.0, 0.0};
    Vec3 origin{0.0, 0.0, 0.0};
    bool hasOmegaTable = false;
    std::vector<std::pair<double, double>> omegaTable;  // (time, omega rad/s)
    bool hasConstantOmega = false;
    double constantOmega = 0.0;
    // uniform affine deformation: x' = x + amplitude*sin(omega*t)*dot(x, dir)*dir
    bool deformation = false;
    double deformAmp = 0.0;
    double deformOmega = 0.0;
    Vec3 deformDir{1.0, 0.0, 0.0};
    // inverseDistance motion solver: displacement prescribed on moving patches by a table
    bool inverseDistance = false;
    bool displacementLaplacian = false;   // same input fields as inverseDistance
    std::vector<std::string> idMovingPatches;
    std::vector<std::string> dlFreePatches;   // displacementLaplacian: zeroGradient (Neumann) patches
    // displacementLaplacian: optional per-patch displacement tables (override the shared table)
    std::vector<std::string> dlPatchTableNames;
    std::vector<std::vector<double>> dlPatchTableTimes;
    std::vector<std::vector<double>> dlPatchTableVals;   // 3 comps per time entry
    std::vector<double> idTimes;
    std::vector<double> idVals;   // 3 components per time entry
};

struct SchemeSettings {
    std::string ddt;            // Euler / backward / CrankNicolson
    std::string gradDefault;    // e.g. "Gauss linear"
    std::string gradU;          // e.g. "cellLimited Gauss linear 1"
    std::string divU;           // e.g. "Gauss linearUpwind grad(U)"
    std::string divK;           // e.g. "bounded Gauss upwind"
    std::string divOmega;       // e.g. "bounded Gauss upwind"
    std::string divEpsilon;     // e.g. "bounded Gauss upwind" (kEpsilon)
    std::string divNuTilda;     // e.g. "bounded Gauss upwind" (SpalartAllmaras)
    std::string divT;           // e.g. "bounded Gauss upwind" (energy/passive scalar T)
    std::string laplacian;      // e.g. "Gauss linear corrected"
    std::string interpolation;  // e.g. "linear"
    std::string snGrad;         // e.g. "corrected"
};

struct SolverTionSettings {
    double tolerance = 1e-6;
    double relTol = 0.01;
    int maxIter = 1000;
    std::string solver;    // raw name
    std::string preconditioner;
};

struct PimpleSettings {
    int nOuterCorrectors = 1;
    int nCorrectors = 2;
    int nNonOrthogonalCorrectors = 0;
    bool consistent = false;
    bool correctPhi = true;
    bool correctMeshPhi = true;
    bool transonic = false;
    int pRefCell = -1;
    double pRefValue = 0.0;
    SolverTionSettings pSolver;
    SolverTionSettings uSolver;
    SolverTionSettings kSolver;
    SolverTionSettings omegaSolver;
    SolverTionSettings epsilonSolver;
    SolverTionSettings nuTildaSolver;
    SolverTionSettings pSolverFinal;
    SolverTionSettings uSolverFinal;
    SolverTionSettings kSolverFinal;
    SolverTionSettings omegaSolverFinal;
    SolverTionSettings epsilonSolverFinal;
    SolverTionSettings nuTildaSolverFinal;
    double relaxU = 1.0;
    double relaxP = 1.0;
    double relaxK = 1.0;
    double relaxOmega = 1.0;
    double relaxEpsilon = 1.0;
    double relaxNuTilda = 1.0;
    double relaxRho = 1.0;
    // residualControl (fvSolution SIMPLE/PIMPLE block): stop when all listed field residuals are below tol
    bool hasResidualControl = false;
    double residP = -1.0, residU = -1.0, residK = -1.0, residOmega = -1.0, residT = -1.0;
    double residEpsilon = -1.0;
    double residNuTilda = -1.0;
};

struct TransportSettings {
    bool hasRho = false;
    double rho = 1.0;
    bool hasNu = false;
    double nu = 0.0;
};

struct TurbulenceSettings {
    std::string simulationType;  // laminar / RAS / LES
    std::string model;           // kOmegaSST / Smagorinsky / WALE / ...
    bool turbulenceOn = true;
};

struct ProbesSettings {
    bool enabled = false;
    std::vector<Vec3> points;
    std::vector<std::string> fields;
};

struct ForceSettings {
    bool enabled = false;
    std::vector<std::string> patches;
    double rhoInf = 1.0;
    Vec3 CofR{0.0, 0.0, 0.0};
    double lRef = 0.0;
    double Aref = 0.0;
    Vec3 liftDir{0.0, 0.0, 1.0};
    Vec3 dragDir{1.0, 0.0, 0.0};
    Vec3 pitchAxis{0.0, 1.0, 0.0};
    double magUInf = 0.0;
    bool hasLiftDir = false;
    bool hasDragDir = false;
    bool hasPitchAxis = false;
};

struct MomentumSourceSettings {
    std::string name;
    std::string type;      // "momentumSource"
    Vec3 boxMin{0.0, 0.0, 0.0};
    Vec3 boxMax{0.0, 0.0, 0.0};
    Vec3 force{0.0, 0.0, 0.0};   // total force [N] on the selected cells (density = force / V_selected)
    std::string cellZone;        // optional: use this polyMesh cellZone instead of the box
};

struct PorousSourceSettings {
    std::string name;
    Vec3 boxMin{0.0, 0.0, 0.0};
    Vec3 boxMax{0.0, 0.0, 0.0};
    double d = 0.0;   // Darcy coefficient [1/m^2]
    double f = 0.0;   // Forchheimer coefficient [1/m]
    std::string cellZone;
};

struct FanSourceSettings {
    std::string name;
    Vec3 boxMin{0.0, 0.0, 0.0};
    Vec3 boxMax{0.0, 0.0, 0.0};
    Vec3 axis{0.0, 0.0, 1.0};
    double area = 0.0;                 // fan cross-section [m2]
    double dp0 = 0.0, dp1 = 0.0, dp2 = 0.0;   // dp(Q) = dp0 + dp1*Q + dp2*Q^2  [Pa], Q [m3/s]
    std::string cellZone;
    bool isJump = false;   // porousJumpSource: dp = (mu*d + 0.5*rho*f*|Un|)*Un
    double d = 0.0, f = 0.0;
};

struct FoamCase {
    std::string caseDir;
    std::string timeName = "0";
    PolyMesh mesh;
    FieldData U, p, k, omega, epsilon, nut;
    FieldData nuTilda;       // SpalartAllmaras working variable (0/nuTilda)
    TimeSettings time;
    MotionSettings motion;
    SchemeSettings schemes;
    PimpleSettings pimple;
    TransportSettings transport;
    TurbulenceSettings turbulence;
    ForceSettings force;
    ProbesSettings probes;
    FieldData T;            // optional passive/energy scalar T
    double alphaT = 0.0;     // diffusivity from constant/temperatureProperties (alpha)
    // Boussinesq buoyancy: source = -rho0*beta*(T - TRef)*g*V (constant/g: value (gx gy gz))
    bool haveBuoy = false;
    double beta = 0.0, TRef = 0.0;
    Vec3 gravity{0.0, -9.81, 0.0};
    // ideal-gas thermo (constant/thermophysicalProperties): rho = (p + pAbs)/(R*T)
    bool haveThermo = false;
    double Rgas = 287.05, Cp = 1004.5, pAbs = 1e5;
    std::vector<MomentumSourceSettings> sources;
    std::vector<PorousSourceSettings> porous;
    std::vector<FanSourceSettings> fan;
};

}  // namespace fvmcfd
