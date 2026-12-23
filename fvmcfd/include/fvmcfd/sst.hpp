// fvmcfd - kOmegaSST (Menter SST, OpenFOAM-12 ESI implementation) per-cell
// evaluation + wall-function helpers, header-only for host and HIP device use.
//
// Ported from (blueCFD-Core 2024 / OpenFOAM-12 installed at E:\blueCFD-Core\2024\OpenFOAM-12):
//   src/MomentumTransportModels/momentumTransportModels/Base/kOmegaSST/kOmegaSSTBase.C
//   src/MomentumTransportModels/momentumTransportModels/Base/kOmegaSST/kOmegaSSTBase.H
//   src/MomentumTransportModels/momentumTransportModels/RAS/kOmegaSST/kOmegaSST.C, .H
//   src/MomentumTransportModels/momentumTransportModels/derivedFvPatchFields/wallFunctions/
//       omegaWallFunctions/omegaWallFunction/omegaWallFunctionFvPatchScalarField.C
//       wallCellWallFunction/wallCellWallFunctionFvPatchScalarField.C
//       nutWallFunctions/nutLowReWallFunction/nutLowReWallFunctionFvPatchScalarField.C
//       nutWallFunctions/nutkWallFunction/nutkWallFunctionFvPatchScalarField.C
//       kqRWallFunctions/kqRWallFunction/kqRWallFunctionFvPatchField.C
//       nutWallFunctions/nutWallFunction/nutWallFunctionFvPatchScalarField.C
//
// Units (SI): k [m2/s2], omega [1/s], nut/nu [m2/s], y [m], gradU [1/s],
//   gradK [m/s2], gradOmega [1/(m*s)], S2/GbyNu/G/Pk/Pomega/crossDiff/CDkOmega [1/s2].
//
// ---------------------------------------------------------------------------
// HOW THE SOLVER ASSEMBLES THE EQUATIONS (per unit density; OpenFOAM v12 form)
// ---------------------------------------------------------------------------
// Evaluate r = sstEvaluateCell(k, omega, y, nu, gradU, gradK, gradOmega, c)
// with the CURRENT (lagged) k, omega, nut and cell-centred gradients.
//
// k equation:
//   ddt(k) + div(phi,k) - laplacian(DkEff, k)
//     == Pk - (2/3)*divU*k - betaStar*omega*k
//   DkEff = r.alphaK*nut + nu            (r.alphaK is OpenFOAM alphaK(F1))
//   RHS explicit source : += r.Pk * V            (r.Pk = min(nut*GbyNu, c1*betaStar*k*omega))
//   implicit sink coeff : diag += r.betaStarOmega * V  (r.betaStarOmega = betaStar*omega) * k
//   divU term (suSp)    : LHS diag += V*max((2/3)*divU,0); RHS source -= V*min((2/3)*divU,0)*k
//
// omega equation:
//   ddt(omega) + div(phi,omega) - laplacian(DomegaEff, omega)
//     == Pomega - (2/3)*gamma*divU*omega - beta*omega*omega + crossDiff
//   DomegaEff = r.alphaOmega*nut + nu
//   RHS explicit source : += r.Pomega * V
//        where r.Pomega = gamma*min(GbyNu, (c1/a1)*betaStar*omega*max(a1*omega, b1*F23*sqrtS2))
//   implicit sink coeff : diag += r.betaOmega * V  (r.betaOmega = beta*omega) * omega
//   cross-diffusion     : OpenFOAM writes `- fvm::SuSp((F1-1)*CDkOmega/omega, omega)`.
//        Its net RHS value is +(1-F1)*CDkOmega = r.crossDiff [1/s2].
//        * r.crossDiff >= 0: explicit, source += r.crossDiff * V
//        * r.crossDiff <  0: implicit, diag += V * (-r.crossDiff / omega), source += 0
//        (equivalent to fvm::SuSp(-r.crossDiff/omega, omega) with the minus sign
//         outside, exactly as OpenFOAM's SuSp linearisation)
//   divU term: rho*alpha*(2/3)*gamma*divU*omega through SuSp.
//
// Because phi in the solver is volumetric flux, the density factor rho of
// OpenFOAM's incompressible form (rho=1) is already divided out here.
//
// Field update order (kOmegaSSTBase.C::correct(), lines 447-523):
//   1. GbyNu from gradU, S2, G = nut*GbyNu (nut lagged)
//   2. wall-function omega (and G) applied in wall-adjacent cells
//   3. CDkOmega = 2*alphaOmega2*(grad(k) . grad(omega))/omega  (raw, can be negative)
//   4. F1 (with CDkOmegaPlus = max(CDkOmega, 1e-10)), F23
//   5. solve omega, bound omega = max(omega, k/(1e5*nu)), solve k, bound k >= small
//   6. nut = a1*k/max(a1*omega, b1*F23*sqrt(S2))  (r.nut is this value)
// The momentum equation uses r.nut (lagged one outer iteration).
//
// Bounds (kOmegaSSTBase.C::boundOmega line 41-44, RASModel.T.C lines 71-95):
//   k   = max(k, kMin)               (kMin = small, 1e-15 in double OpenFOAM)
//   omega = max(omega, k/(nutMaxCoeff*nu)) with nutMaxCoeff = 1e5
//   -> r.omegaMinBound = k/(1e5*nu) is the lower bound OpenFOAM enforces.
//
// ---------------------------------------------------------------------------
// v12 SPECIFICS PORTED (all verified against the installed source)
// ---------------------------------------------------------------------------
// * GbyNu = dev(twoSymm(gradU)) && gradU. twoSymm(gradU)=2*symm(gradU),
//   dev(A)=A-(1/3)tr(A)I, so GbyNu = S2 - (2/3)*divU^2  (kOmegaSSTBase.C:449).
//   Production G is nut*GbyNu with the PREVIOUS nut (line 450), NOT nut*S2.
// * k source is Pk(G) = min(G, c1*betaStar*k*omega) (lines 144-151, 509).
// * omega source uses GbyNu (not G/nut) in min(GbyNu, (c1/a1)*betaStar*omega*
//   max(a1*omega, b1*F23*sqrt(S2))) (lines 475-481).
// * F1 has the min(..., 10) cap and pow4(arg1) (lines 54-74).
// * F2 has the min(..., 100) cap and tanh(sqr(arg2)) (lines 79-92).
// * F3 exists as a Switch (default false) and is ONLY a switch that multiplies
//   F23 = F2*F3 when enabled (lines 96-119, 350-358). Default F23 = F2.
//   There is NO Kato-Launder production here.
// * nut = a1*k/max(a1*omega, b1*F23*sqrt(S2)) (line 129). Default F23 = F2.
// * Cross-diffusion is special in kOmegaSST only through CDkOmega/omega as
//   SuSp coefficient (lines 456-459, 484-488); CDkOmega itself is NOT clamped
//   in the equation, only inside F1 via CDkOmegaPlus (1e-10).
// * Coefficients (lines 242-358): alphaK1=0.85, alphaK2=1.0, alphaOmega1=0.5,
//   alphaOmega2=0.856, gamma1=5/9, gamma2=0.44, beta1=0.075, beta2=0.0828,
//   betaStar=0.09, a1=0.31, b1=1.0, c1=10, F3=false. Blending: F1*(psi1-psi2)+psi2.
// * Wall functions in v12 are "wall cell" functions (wallCellWallFunction):
//   see comments on omegaWallValue below.
// ---------------------------------------------------------------------------
#pragma once

#include <cmath>

#ifdef __HIP_DEVICE_COMPILE__
#define FVMCFD_HD __host__ __device__
#elif defined(__HIPCC__)
#define FVMCFD_HD __host__ __device__
#else
#define FVMCFD_HD
#endif

namespace fvmcfd {

// Model coefficients (kOmegaSSTBase.C lines 242-358) + wall-function constants
// (nutWallFunctionFvPatchScalarField.C lines 76-79, RASModel.T.C line 82).
struct SstCoeffs {
    float alphaK1 = 0.85f;      // sigma_k inverse in k-omega branch
    float alphaK2 = 1.0f;       // sigma_k inverse in k-epsilon branch
    float alphaOmega1 = 0.5f;   // sigma_omega inverse in k-omega branch
    float alphaOmega2 = 0.856f; // sigma_omega inverse in k-epsilon branch
    float beta1 = 0.075f;
    float beta2 = 0.0828f;
    float betaStar = 0.09f;
    float gamma1 = 5.0f / 9.0f;
    float gamma2 = 0.44f;
    float a1 = 0.31f;
    float b1 = 1.0f;
    float c1 = 10.0f;
    float F3 = 0.0f;            // OpenFOAM Switch F3 (default false): 0=off, nonzero=on.
                                // When on, F23 = F2*F3 with F3 = 1-tanh(arg3^4).
    // Wall-function constants (nutWallFunctionFvPatchScalarField defaults).
    float Cmu = 0.09f;
    float kappa = 0.41f;
    float E = 9.8f;
    float nutMaxCoeff = 1e5f;   // RASModel nutMaxCoeff (omega lower bound)
};

// Per-cell evaluated quantities. gradU is row-major dUi/dxj:
//   [dUx/dx dUx/dy dUx/dz  dUy/dx dUy/dy dUy/dz  dUz/dx dUz/dy dUz/dz]
struct SstCell {
    float nut = 0.0f;        // turbulent viscosity a1*k/max(a1*omega, b1*F23*sqrt(S2)) [m2/s]
    float F1 = 0.0f;         // blender, 1 = k-omega branch
    float F2 = 0.0f;         // stress limiter function
    float Pk = 0.0f;         // k-equation production source, Pk(G)=min(G, c1*betaStar*k*omega) [1/s2]
    float gamma = 0.0f;      // blended gamma
    float beta = 0.0f;       // blended beta
    float alphaK = 0.0f;     // blended 1/sigma_k  (DkEff = alphaK*nut + nu)
    float alphaOmega = 0.0f; // blended 1/sigma_omega (DomegaEff = alphaOmega*nut + nu)
    float CDkOmega = 0.0f;   // raw 2*alphaOmega2*(gradK . gradOmega)/omega, unclamped [1/s2]
    float crossDiff = 0.0f;  // (1-F1)*CDkOmega = omega-equation RHS contribution [1/s2]

    // Extra exposed terms for equation assembly / diagnostics.
    float CDkOmegaPlus = 0.0f;   // max(CDkOmega, 1e-10), used inside F1
    float F3 = 0.0f;             // 1-tanh(arg3^4) (diagnostic only)
    float F23 = 0.0f;            // F2 (default) or F2*F3 when coeffs.F3 is on
    float S2 = 0.0f;             // 2*symm(gradU):symm(gradU) [1/s2]
    float sqrtS2 = 0.0f;         // sqrt(S2)
    float divU = 0.0f;           // gradU_ii [1/s]
    float GbyNu = 0.0f;          // dev(twoSymm(gradU)) && gradU = S2-(2/3)*divU^2 [1/s2]
    float G = 0.0f;              // nut*GbyNu, unlimited production [1/s2]
    float omegaProd = 0.0f;      // min(GbyNu, (c1/a1)*betaStar*omega*max(a1*omega, b1*F23*sqrtS2)) [1/s2]
    float Pomega = 0.0f;         // gamma*omegaProd, omega-equation explicit source [1/s2]
    float betaStarOmega = 0.0f;  // betaStar*omega, k-equation implicit sink coefficient [1/s]
    float betaOmega = 0.0f;      // beta*omega, omega-equation implicit sink coefficient [1/s]
    float omegaMinBound = 0.0f;  // k/(nutMaxCoeff*nu): OpenFOAM boundOmega lower bound [1/s]
};

// Evaluate the model at one cell (k, omega are current values; y is wall distance;
// gradK/gradOmega are cell-centred gradients). All outputs stay finite for
// k>=0, omega>=0, y>=0 (tiny positive floors guard the divisions).
FVMCFD_HD inline SstCell sstEvaluateCell(float k, float omega, float y, float nu,
                                         const float gradU[9], const float gradK[3],
                                         const float gradOmega[3],
                                         const SstCoeffs& c = SstCoeffs{})
{
    SstCell r;

    // Positive floors: OpenFOAM relies on bounded fields (k >= kMin, omega > 0,
    // y > 0 on wall-adjacent cells). Floors only act when the input is degenerate.
    const float kSafe = fmaxf(k, 1e-20f);
    const float wSafe = fmaxf(omega, 1e-20f);
    const float ySafe = fmaxf(y, 1e-12f);
    const float nuSafe = fmaxf(nu, 1e-30f);

    // --- strain rate and divU (kOmegaSSTBase.C:448-449) ---------------------
    // S = symm(gradU), S2 = 2*magSqr(S) = 2*S_ij*S_ij.
    float divU = 0.0f;
    for (int i = 0; i < 3; ++i) divU += gradU[3 * i + i];

    float S2 = 0.0f;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const float sij = 0.5f * (gradU[3 * i + j] + gradU[3 * j + i]);
            S2 += sij * sij;
        }
    }
    S2 = 2.0f * S2;
    const float sqrtS2 = sqrtf(fmaxf(S2, 0.0f));

    // GbyNu = dev(twoSymm(gradU)) && gradU
    //        = 2*(S - (1/3)*tr(S)*I) : gradU = 2*S:gradU - (2/3)*divU^2 = S2 - (2/3)*divU^2
    const float GbyNu = S2 - (2.0f / 3.0f) * divU * divU;

    // --- CDkOmega (kOmegaSSTBase.C:456-459) ---------------------------------
    const float gkDotGw = gradK[0] * gradOmega[0] + gradK[1] * gradOmega[1]
                        + gradK[2] * gradOmega[2];
    const float CDkOmega = (2.0f * c.alphaOmega2) * gkDotGw / wSafe;
    const float CDkOmegaPlus = fmaxf(CDkOmega, 1e-10f);

    // --- F1 (kOmegaSSTBase.C:48-75) -----------------------------------------
    // arg1 = min(min(max((1/betaStar)*sqrt(k)/(omega*y), 500*nu/(y^2*omega)),
    //                4*alphaOmega2*k/(CDkOmegaPlus*y^2)), 10)
    // F1 = tanh(arg1^4)
    const float arg1A = (1.0f / c.betaStar) * sqrtf(kSafe) / (wSafe * ySafe);
    const float arg1B = 500.0f * nuSafe / (ySafe * ySafe * wSafe);
    const float arg1C = (4.0f * c.alphaOmega2) * kSafe / (CDkOmegaPlus * ySafe * ySafe);
    const float arg1 = fminf(fminf(fmaxf(arg1A, arg1B), arg1C), 10.0f);
    const float arg1sq = arg1 * arg1;
    const float F1 = tanhf(arg1sq * arg1sq);

    // --- F2 (kOmegaSSTBase.C:77-92) -----------------------------------------
    // arg2 = min(max((2/betaStar)*sqrt(k)/(omega*y), 500*nu/(y^2*omega)), 100)
    // F2 = tanh(arg2^2)
    const float arg2A = (2.0f / c.betaStar) * sqrtf(kSafe) / (wSafe * ySafe);
    const float arg2B = 500.0f * nuSafe / (ySafe * ySafe * wSafe);
    const float arg2 = fminf(fmaxf(arg2A, arg2B), 100.0f);
    const float F2 = tanhf(arg2 * arg2);

    // --- F3 (kOmegaSSTBase.C:94-105), only used when the F3 switch is on ----
    const float arg3 = fminf(150.0f * nuSafe / (wSafe * ySafe * ySafe), 10.0f);
    const float arg3sq = arg3 * arg3;
    const float F3 = 1.0f - tanhf(arg3sq * arg3sq);

    // --- F23 (kOmegaSSTBase.C:107-119): F2, times F3 only if switch enabled -
    const float F23 = (c.F3 != 0.0f) ? F2 * F3 : F2;

    // --- blending (kOmegaSSTBase.H:157-201) ---------------------------------
    const float gamma = F1 * (c.gamma1 - c.gamma2) + c.gamma2;
    const float beta = F1 * (c.beta1 - c.beta2) + c.beta2;
    const float alphaK = F1 * (c.alphaK1 - c.alphaK2) + c.alphaK2;
    const float alphaOmega = F1 * (c.alphaOmega1 - c.alphaOmega2) + c.alphaOmega2;

    // --- nut (kOmegaSSTBase.C:122-132) --------------------------------------
    const float denom = fmaxf(c.a1 * wSafe, c.b1 * F23 * sqrtS2);
    const float nut = c.a1 * kSafe / denom;

    // --- production (kOmegaSSTBase.C:144-163, 449-481) ----------------------
    const float G = nut * GbyNu;
    const float Pk = fminf(G, c.c1 * c.betaStar * kSafe * wSafe);
    const float omegaArg = fmaxf(c.a1 * wSafe, c.b1 * F23 * sqrtS2);
    const float omegaProd = fminf(
        GbyNu, (c.c1 / c.a1) * c.betaStar * wSafe * omegaArg);
    const float Pomega = gamma * omegaProd;

    // --- cross diffusion: net RHS contribution (1-F1)*CDkOmega --------------
    const float crossDiff = (1.0f - F1) * CDkOmega;

    r.nut = nut;
    r.F1 = F1;
    r.F2 = F2;
    r.Pk = Pk;
    r.gamma = gamma;
    r.beta = beta;
    r.alphaK = alphaK;
    r.alphaOmega = alphaOmega;
    r.CDkOmega = CDkOmega;
    r.crossDiff = crossDiff;
    r.CDkOmegaPlus = CDkOmegaPlus;
    r.F3 = F3;
    r.F23 = F23;
    r.S2 = S2;
    r.sqrtS2 = sqrtS2;
    r.divU = divU;
    r.GbyNu = GbyNu;
    r.G = G;
    r.omegaProd = omegaProd;
    r.Pomega = Pomega;
    r.betaStarOmega = c.betaStar * wSafe;
    r.betaOmega = beta * wSafe;
    r.omegaMinBound = kSafe / (c.nutMaxCoeff * nuSafe);
    return r;
}

// ---------------------------------------------------------------------------
// Wall functions (OpenFOAM-12)
// ---------------------------------------------------------------------------
// v12 omegaWallFunction (omegaWallFunctionFvPatchScalarField.C:34-201):
//   * The patch is a fixedValue field, but updateCoeffs() sets the FACE value
//     to patchInternalField() (zero gradient: lines 287, 130-187).
//   * Instead, the wall-ADJACENT CELL values of omega and G are overwritten,
//     blended with the current cell value by wallCellFraction() (lines 180-186):
//         omega_cell = (1-f)*omega_cell + f*omegaWall
//         G_cell     = (1-f)*G_cell     + f*GWall
//       with f = max((cellMagSw/cellMagWallArea - 0.1)/(1 - 0.1), 0) from
//       wallCellWallFunctionFvPatchScalarField.C:139-147 (cellMagSw = sum of
//       wall-function patch face areas of the cell; cellMagWallArea = sum of
//       wall patch face areas of the cell). For a simple one-walls-hexa cell
//       f = 1, the cell value is replaced by the wall value.
//     The matrix is constrained with fvMatrix::setValues(wallCells,
//     wallCellOmega, wallCellFraction) (line 200), same blend semantics.
// Listening: the wall value is the near-wall omega used by the SST model at
// the wall-adjacent cell centre, where y = nearWallDist (wall face to cell
// centre) and k = k[celli].
//
// omega value (lines 72-123):
//   Rey    = y*sqrt(k)/nu
//   yPlus  = Cmu^0.25 * Rey                (Cmu = 0.09 -> Cmu^0.25 = 0.5477226)
//   uPlus  = log(E*yPlus)/kappa
//   blended_ = false (default, switching):
//       yPlus < yPlusLam(kappa,E):  omega = 6*nu/(beta1*y^2)
//       else:                       uStar = sqrt(Cmu^0.5*k)
//                                   omega = uStar/(Cmu^0.5*kappa*y)
//                                   ( == sqrt(k)/(Cmu^0.25*kappa*y) )
//   blended_ = true:
//       lamFrac  = exp(-Rey/11), turbFrac = 1-lamFrac
//       uStar    = sqrt(lamFrac*nu*magGradUw + turbFrac*Cmu^0.5*k)
//       omegaVis = 6*nu/(beta1*y^2)
//       omegaLog = uStar/(Cmu^0.5*kappa*y)
//       omega    = lamFrac*omegaVis + turbFrac*omegaLog
//   yPlusLam(kappa,E) is the fixed point y = log(max(E*y,1))/kappa, seeded at
//   12 with 10 iterations (nutWallFunctionFvPatchScalarField.C:137-166);
//   with kappa=0.41, E=9.8 it is ~11.53.
//   NOTE: v12 does NOT use the old sqrt(omegaVis^2+omegaLog^2) blend; the
//   default is a hard switch at yPlusLam and the optional blend is the
//   lamFrac-weighted sum above.
//
// The corresponding wall G (lines 94-98, 107-119) is also returned by
// sstOmegaWallCell below; G_wall = lamFrac*Gcell + turbFrac*sqr(uStar*magGradUw*
// y/uPlus)/(nu*kappa*yPlus) in the blended branch, Gcell directly when yPlus <
// yPlusLam, and the second term alone otherwise.
// ---------------------------------------------------------------------------

FVMCFD_HD inline float omegaWallYPlusLam(float kappa, float E)
{
    // nutWallFunctionFvPatchScalarField.C:137-166
    float ypl = logf(fmaxf(E * 12.0f, 1.0f)) / kappa;
    for (int i = 1; i < 10; ++i) ypl = logf(fmaxf(E * ypl, 1.0f)) / kappa;
    if (ypl > 12.0f) {
        ypl += 1.0f;
        for (int i = 0; i < 10; ++i) ypl = logf(fmaxf(E * ypl, 1.0f)) / kappa;
    }
    return ypl;
}

struct SstOmegaWall {
    float omega = 0.0f;     // near-wall omega for the wall-adjacent cell [1/s]
    float G = 0.0f;         // near-wall production G for the wall-adjacent cell [1/s2]
    float lamFrac = 0.0f;   // exp(-Rey/11) (blended branch; 0 otherwise)
    float yPlus = 0.0f;
    float yPlusLam = 0.0f;
};

// Full v12 omegaWallFunction wall-cell evaluation: returns omega and G for
// the wall-adjacent cell. magGradUw = mag(Uw.snGrad()) at the wall face
// (normal velocity gradient magnitude), GCell = G[celli] (from the SST
// evaluation, r.G), blended switch = blended_ dictionary entry (default false).
FVMCFD_HD inline SstOmegaWall sstOmegaWallCell(float kCell, float y, float nu,
                                               float magGradUw, float GCell,
                                               int blended,
                                               const SstCoeffs& c = SstCoeffs{})
{
    SstOmegaWall out;
    const float kSafe = fmaxf(kCell, 1e-20f);
    const float ySafe = fmaxf(y, 1e-12f);
    const float nuSafe = fmaxf(nu, 1e-30f);
    const float Cmu25 = sqrtf(sqrtf(c.Cmu));
    const float Cmu5 = sqrtf(c.Cmu);

    const float Rey = ySafe * sqrtf(kSafe) / nuSafe;
    const float yPlus = Cmu25 * Rey;
    const float yPlusLam = omegaWallYPlusLam(c.kappa, c.E);
    const float omegaVis = 6.0f * nuSafe / (c.beta1 * ySafe * ySafe);
    const float logEYp = logf(fmaxf(c.E * yPlus, 1e-20f));
    const float yPlusSafe = fmaxf(yPlus, 1e-20f);

    out.yPlus = yPlus;
    out.yPlusLam = yPlusLam;

    if (blended != 0) {
        const float lamFrac = expf(-Rey / 11.0f);
        const float turbFrac = 1.0f - lamFrac;
        const float uStar = sqrtf(fmaxf(
            lamFrac * nuSafe * magGradUw + turbFrac * Cmu5 * kSafe, 0.0f));
        const float omegaLog = uStar / (Cmu5 * c.kappa * ySafe);
        const float uPlus = logEYp / c.kappa;
        const float uPlusSafe = fmaxf(uPlus, 1e-3f);
        const float gTerm = (uStar * magGradUw * ySafe / uPlusSafe);
        const float Gwall = gTerm * gTerm / (nuSafe * c.kappa * yPlusSafe);
        out.lamFrac = lamFrac;
        out.omega = lamFrac * omegaVis + turbFrac * omegaLog;
        out.G = lamFrac * GCell + turbFrac * Gwall;
    } else {
        if (yPlus < yPlusLam) {
            out.omega = omegaVis;
            out.G = GCell;
        } else {
            const float uStar = sqrtf(Cmu5 * kSafe);
            const float omegaLog = uStar / (Cmu5 * c.kappa * ySafe);
            const float uPlus = logEYp / c.kappa;
            const float uPlusSafe = fmaxf(uPlus, 1e-3f);
            const float gTerm = (uStar * magGradUw * ySafe / uPlusSafe);
            out.omega = omegaLog;
            out.G = gTerm * gTerm / (nuSafe * c.kappa * yPlusSafe);
        }
    }
    return out;
}

// omegaWallFunction: omega wall-cell value. Implements the v12 default
// (blended_=false, switching at yPlusLam); see sstOmegaWallCell for the
// optional blended branch and the G wall value.
FVMCFD_HD inline float omegaWallValue(float kCell, float y, float nu,
                                      const SstCoeffs& c = SstCoeffs{})
{
    return sstOmegaWallCell(kCell, y, nu, 0.0f, 0.0f, 0, c).omega;
}

// omegaWallFunction with blended=true (optional v12 branch).
FVMCFD_HD inline float omegaWallValueBlended(float kCell, float y, float nu,
                                             float magGradUw,
                                             const SstCoeffs& c = SstCoeffs{})
{
    return sstOmegaWallCell(kCell, y, nu, magGradUw, 0.0f, 1, c).omega;
}

// nutLowReWallFunction: nut = 0 at the wall (nutLowReWallFunctionFvPatchScalarField.C:39-42).
FVMCFD_HD inline float nutLowReWallValue()
{
    return 0.0f;
}

// kqRWallFunction: k at the wall = k in the adjacent cell (zeroGradient,
// kqRWallFunctionFvPatchField.C:69-76).
FVMCFD_HD inline float kqRWallValue(float kCell)
{
    return kCell;
}

// nutkWallFunction (nutkWallFunctionFvPatchScalarField.C:40-71):
//   yPlus = Cmu^0.25*y*sqrt(k)/nu           (computed by the caller / FromK)
//   nut   = 0                               if yPlus <= yPlusLam
//   nut   = nu*(yPlus*kappa/log(E*yPlus) - 1) otherwise
// The declared 3-argument form takes the already-computed yPlus; y is kept for
// signature compatibility. Use nutkWallValueFromK when only k is available.
FVMCFD_HD inline float nutkWallValue(float y, float yPlus, float nu)
{
    (void)y;
    const float kappa = 0.41f;
    const float E = 9.8f;
    const float yPlusLam = omegaWallYPlusLam(kappa, E);
    if (yPlus > yPlusLam) {
        const float denom = fmaxf(logf(fmaxf(E * yPlus, 1e-20f)), 1e-20f);
        return fmaxf(nu * (yPlus * kappa / denom - 1.0f), 0.0f);
    }
    return 0.0f;
}

// Full OpenFOAM nutkWallFunction from cell k: computes yPlus then calls above.
FVMCFD_HD inline float nutkWallValueFromK(float kCell, float y, float nu,
                                          const SstCoeffs& c = SstCoeffs{})
{
    const float kSafe = fmaxf(kCell, 0.0f);
    const float nuSafe = fmaxf(nu, 1e-30f);
    const float yPlus = sqrtf(sqrtf(c.Cmu)) * y * sqrtf(kSafe) / nuSafe;
    return nutkWallValue(y, yPlus, nu);
}

}  // namespace fvmcfd
