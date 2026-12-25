// fvmcfd - additive VOF / two-phase case reader (used by the gpufvm engine).
// Reads an OpenFOAM-12 incompressibleVoF-style case:
//   constant/polyMesh (ASCII), <time>/U, <time>/p_rgh, <time>/alpha.<phase1>,
//   constant/phaseProperties, physicalProperties.<phase>, g, momentumTransport,
//   system/controlDict, system/fvSolution (PIMPLE + alphaControls).
#pragma once

#include "fvmcfd/types.hpp"

#include <string>
#include <vector>

namespace fvmcfd {

// Rheology of phase 1 (the liquid/paste). Model names:
//   constant                -> Newtonian nu
//   muPhiGammaVoF           -> Quemada x Herschel-Bulkley (no DST)
//   muPhiGammaVoFDST        -> + steep jump triggered by stress/rate gate (lambda ODE)
//   muPhiGammaVoFDSTrb      -> + rebuild term  rbCoeff*(1-lambda)*exp(-sr/srRB)
struct VofRheologySettings {
    std::string model = "constant";
    double rho = 1.0;
    double nu = 0.0;
    double nuC = 1.5e-5;         // air-side kinematic viscosity (from physicalProperties.air)
    double nuL = 0.0;            // paste base (solvent) viscosity
    double phiMax = 0.64;
    double q = 2.0;
    double phi0 = 0.44;
    double tau0 = 0.0;           // kinematic yield stress tau_y/rho
    double kHB = 0.02;           // consistency kHB (kinematic)
    double nHB = 1.0;
    double nuMax = 0.02;         // kinematic viscosity cap (0.03 -> 38 Pa.s with rho=1268)
    double srMin = 1e-6;
    bool jumpSwitch = false;
    double jumpRatio = 1.0;
    double gammaOffRatio = 0.5;
    double tauLambda = 0.02;
    double relaxFactor = 0.2;
    bool stressTrigger = false;
    double sigmaC = 0.0;         // Pa (stress gate); 21.5 for p2mid, 2400 for the preload mode
    double rbCoeff = 0.0;        // rebuild rate 1/s
    double srRB = 1.0;           // rebuild shear-rate scale 1/s
    // New DST lambda transport source terms (gpufvm):
    //   S = rbCoeff*(1-lam)*exp(-gdot/srRB) - lamA*gdot^lamM*lam
    double lamA = 0.0;
    double lamM = 1.0;
    bool lambdaTransport = false;   // gpufvm: advection+source lambda transport
    std::vector<double> gammaCTablePhi;  // optional rate-threshold table (phi)
    std::vector<double> gammaCTableLn;   // ln(gamma_dot threshold)
};

// rotatingWallVelocity patch: U_b = omega(t) * (axis x (Cf - origin))
struct VofRotatingWall {
    std::string patchName;
    Vec3 origin{0.0, 0.0, 0.0};
    Vec3 axis{0.0, 0.0, 1.0};
    std::vector<double> times;
    std::vector<double> omegas;
};

struct VofControlSettings {
    double startTime = 0.0;
    double endTime = 0.0;
    double deltaT = 1e-3;
    double maxCo = 0.4;
    double maxAlphaCo = 0.4;
    double maxDeltaT = 0.01;
    bool adjustTimeStep = true;
    double rho1 = 1.0;
    double nu1 = 0.0;
    double rho2 = 1.0;
    double nu2 = 1.5e-5;
    double sigma = 0.0;
    Vec3 g{0.0, 0.0, 0.0};
    bool momentumPredictor = true;   // PIMPLE momentumPredictor (no = pure PISO)
    int nOuter = 1;
    int nCorr = 2;
    int nNonOrth = 1;
    int pRefCell = -1;
    double pRefValue = 0.0;
    int nAlphaCorr = 2;
    int nAlphaSubCycles = 2;
    double cAlpha = 0.0;   // interface compression coefficient from alphaControls (0 = off)
};

struct VofCaseData {
    std::string caseDir;
    std::string timeName;
    PolyMesh mesh;
    FieldData U;
    FieldData pRgh;
    FieldData alpha;              // alpha.<phase1>
    FieldData lambda;             // optional lambdaDST (DST structural state)
    VofControlSettings ctrl;
    VofRheologySettings rheo;     // phase 1
    std::vector<VofRotatingWall> rotatingWalls;
};

// Reads the VOF case. Throws std::runtime_error on missing required input.
VofCaseData readVofCase(const std::string& caseDir, const std::string& timeName = "0");

}  // namespace fvmcfd
