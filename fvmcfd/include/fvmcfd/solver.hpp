// fvmcfd — transient incompressible PIMPLE/PISO solver on HIP (single precision)
#pragma once

#include "fvmcfd/foam_io.hpp"
#include "fvmcfd/types.hpp"

#include <string>

namespace fvmcfd {

struct RunOptions {
    std::string caseDir;
    std::string timeName = "0";
    std::string outJson = "result.json";
    int device = 0;

    long long maxSteps = -1;    // < 0: from endTime (case or override) and dt
    double dt = -1.0;           // <= 0: case deltaT
    double endTime = -1.0;      // < 0: case endTime

    // Motion: 0 = case dynamicMeshDict table, 1 = no motion, 2 = ramp,
    //         3 = sine, 4 = constant angular velocity.
    int motionMode = 0;
    double omega = 0.0;         // constant angular velocity [rad/s] for mode 4
    bool hasAxis = false;       // override axis/origin (otherwise case motion or defaults)
    double axis[3] = {0.0, 1.0, 0.0};
    bool hasOrigin = false;
    double origin[3] = {0.0, 0.0, 0.0};
    double uInf = -1.0;         // >= 0: override freestream velocity magnitude along +x
    double kReduced = -1.0;     // reduced frequency for ramp/sine modes
    // Leishman reduced frequency k_omega = omega_f*c/(2U) for sine mode. If given it
    // takes precedence over --k and the peak-rate k is derived as k_peak = k_omega*A_rad.
    double kOmega = -1.0;
    double alphaMeanDeg = 0.0;
    double alphaAmpDeg = 0.0;
    double alphaStartDeg = 0.0;
    double alphaEndDeg = 0.0;
    double chord = -1.0;        // reference chord (default force lRef)

    std::string turbModel = "case";  // case | laminar | kOmegaSST | kEpsilon | SpalartAllmaras | smagorinsky | wale
    double cs = 0.17;           // Smagorinsky Cs
    double cw = 0.325;          // WALE Cw

    int nOuter = -1;            // < 0: from case fvSolution
    int nCorrectors = -1;       // < 0: from case fvSolution
    int maxIterP = 80;
    int maxIterU = 40;
    int maxIterTurb = 60;
    double pRelTol = 2e-2;      // intermediate correctors
    double pFinalRelTol = 2e-3; // final corrector of the last outer iteration
    double uRelTol = 5e-2;
    double uFinalRelTol = 1e-2;
    double turbRelTol = 1e-2;
    double turbFinalRelTol = 1e-3;
    double absTol = 1e-12;
    // Set by the CLI front end when the matching flag was given; when false the case
    // fvSolution solver tolerances (relTol) are used, falling back to the defaults above.
    bool pRelTolSet = false;
    bool pFinalRelTolSet = false;
    bool uRelTolSet = false;
    bool uFinalRelTolSet = false;
    bool turbRelTolSet = false;
    bool turbFinalRelTolSet = false;
    // Steady SIMPLE mode (also auto-enabled when fvSchemes ddt is steadyState).
    bool steady = false;

    int printEvery = 100;
    bool quiet = false;
    bool verbose = false;
    bool uniformInit = false;   // overwrite U internal with (uInf,0,0) (or case freestream)
    int writeFieldsEvery = 0;   // 0: only final if fieldsDir non-empty
    std::string fieldsDir;      // where to write final OpenFOAM-format fields (optional)
    bool writeProfiles = false; // 2D centerline profiles (cavity) at the end
};

// Runs the simulation, writes opt.outJson (time series + summary).
// Throws std::runtime_error on failure.
void runSimulation(const FoamCase& fc, const RunOptions& opt);

// Prints the HIP devices known to the runtime.
void printDeviceInfo();

}  // namespace fvmcfd
