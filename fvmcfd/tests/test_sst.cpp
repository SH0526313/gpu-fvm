// fvmcfd - host test for include/fvmcfd/sst.hpp (OpenFOAM-12 kOmegaSST port)
// Build (MSVC, x64):
//   cl /nologo /std:c++17 /EHsc /O2 /W4 /I include tests\test_sst.cpp /Fe:build\sst\test_sst.exe
#include "fvmcfd/sst.hpp"

#include <cmath>
#include <cstdio>

using namespace fvmcfd;

static int g_fail = 0;

static void check(bool ok, const char* what)
{
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_fail;
}

static bool finite_f(float v)
{
    return std::isfinite(static_cast<double>(v)) != 0;
}

static bool close_rel(float a, float b, float rel)
{
    const float d = std::fabs(a - b);
    const float scale = std::fmax(std::fabs(a), std::fabs(b));
    return d <= rel * scale;
}

static bool cell_finite(const SstCell& r)
{
    return finite_f(r.nut) && finite_f(r.F1) && finite_f(r.F2) && finite_f(r.Pk)
        && finite_f(r.gamma) && finite_f(r.beta) && finite_f(r.alphaK)
        && finite_f(r.alphaOmega) && finite_f(r.CDkOmega) && finite_f(r.crossDiff)
        && finite_f(r.CDkOmegaPlus) && finite_f(r.F3) && finite_f(r.F23)
        && finite_f(r.S2) && finite_f(r.sqrtS2) && finite_f(r.divU)
        && finite_f(r.GbyNu) && finite_f(r.G) && finite_f(r.omegaProd)
        && finite_f(r.Pomega) && finite_f(r.betaStarOmega) && finite_f(r.betaOmega)
        && finite_f(r.omegaMinBound);
}

static void print_cell(const char* tag, const SstCell& r)
{
    std::printf("  %s:\n", tag);
    std::printf("    nut=%.6e F1=%.6e F2=%.6e F23=%.6e F3=%.6e\n",
                (double)r.nut, (double)r.F1, (double)r.F2, (double)r.F23, (double)r.F3);
    std::printf("    S2=%.6e sqrtS2=%.6e divU=%.6e GbyNu=%.6e G=%.6e Pk=%.6e\n",
                (double)r.S2, (double)r.sqrtS2, (double)r.divU, (double)r.GbyNu,
                (double)r.G, (double)r.Pk);
    std::printf("    gamma=%.6e beta=%.6e alphaK=%.6e alphaOmega=%.6e\n",
                (double)r.gamma, (double)r.beta, (double)r.alphaK, (double)r.alphaOmega);
    std::printf("    CDkOmega=%.6e CDkOmegaPlus=%.6e crossDiff=%.6e omegaProd=%.6e Pomega=%.6e\n",
                (double)r.CDkOmega, (double)r.CDkOmegaPlus, (double)r.crossDiff,
                (double)r.omegaProd, (double)r.Pomega);
    std::printf("    betaStarOmega=%.6e betaOmega=%.6e omegaMinBound=%.6e\n",
                (double)r.betaStarOmega, (double)r.betaOmega, (double)r.omegaMinBound);
}

int main()
{
    const SstCoeffs c;
    const float zeroU[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    const float zeroG[3] = {0, 0, 0};

    std::printf("=== (a) near-wall shear cell: k=0.01 omega=100 y=1e-4 nu=1.5e-5 du/dy=1e4 ===\n");
    {
        const float gradU[9] = {0, 1e4f, 0, 0, 0, 0, 0, 0, 0};
        const SstCell r = sstEvaluateCell(0.01f, 100.0f, 1e-4f, 1.5e-5f, gradU, zeroG, zeroG, c);
        print_cell("SstCell", r);
        check(cell_finite(r), "all fields finite");
        check(r.F1 > 0.9999f, "F1 ~ 1 (k-omega branch)");
        check(r.F2 > 0.9999f, "F2 ~ 1 (arg2 capped at 100)");
        check(r.nut > 0.0f, "nut positive");
        check(r.nut <= 0.01f / 100.0f, "nut <= k/omega");
        check(close_rel(r.nut, 3.1e-7f, 1e-4f), "nut = a1*k/(b1*F23*sqrt(S2)) = 3.1e-7");
        check(close_rel(r.S2, 1.0e8f, 1e-5f), "S2 = 1e8");
        check(close_rel(r.GbyNu, 1.0e8f, 1e-5f), "GbyNu = S2 (divU = 0) = 1e8");
        check(r.Pk >= 0.0f, "Pk >= 0");
        check(close_rel(r.Pk, 0.9f, 1e-4f), "Pk limited: min(31, 0.9) = 0.9");
        check(close_rel(r.gamma, 5.0f / 9.0f, 1e-5f), "gamma1 = 5/9");
        check(close_rel(r.beta, 0.075f, 1e-5f), "beta1 = 0.075");
        check(close_rel(r.alphaK, 0.85f, 1e-5f), "alphaK1 = 0.85");
        check(close_rel(r.alphaOmega, 0.5f, 1e-5f), "alphaOmega1 = 0.5");
        check(close_rel(r.Pomega, (5.0f / 9.0f) * 2.9032258e6f, 1e-3f),
              "Pomega = gamma*min(1e8, (c1/a1)*betaStar*omega*b1*F23*sqrtS2)");
        check(close_rel(r.betaStarOmega, 9.0f, 1e-5f), "betaStar*omega = 9");
        check(close_rel(r.betaOmega, 7.5f, 1e-5f), "beta*omega = 7.5");
        check(close_rel(r.omegaMinBound, 0.01f / (1e5f * 1.5e-5f), 1e-5f),
              "omegaMinBound = k/(1e5*nu) = 0.006667");
        check(r.CDkOmega == 0.0f && r.crossDiff == 0.0f, "zero gradient cross terms");
    }

    std::printf("=== (a2) mid-distance cell with mixed F1 and negative crossDiff ===\n");
    {
        const float gradU[9] = {0, 1e4f, 0, 0, 0, 0, 0, 0, 0};
        const float gradK[3] = {0, 30.0f, 0};
        const float gradW[3] = {0, -6000.0f, 0};
        const SstCell r = sstEvaluateCell(0.01f, 100.0f, 1e-2f, 1.5e-5f,
                                          gradU, gradK, gradW, c);
        print_cell("SstCell", r);
        check(cell_finite(r), "all fields finite");
        check(r.F1 > 0.85f && r.F1 < 0.95f, "F1 in (0.85, 0.95) (tanh(1.1111^4) = 0.9096)");
        check(close_rel(r.F1, 0.90957f, 1e-3f), "F1 = 0.90957");
        check(close_rel(r.CDkOmega, -3081.6f, 1e-4f), "CDkOmega = 2*alphaOmega2*(gk.gw)/omega = -3081.6");
        check(close_rel(r.crossDiff, (1.0f - r.F1) * r.CDkOmega, 1e-5f),
              "crossDiff = (1-F1)*CDkOmega");
        check(r.crossDiff < 0.0f, "negative crossDiff (implicit sink path)");
        check(r.Pk >= 0.0f && r.nut > 0.0f, "nut > 0 and Pk >= 0");
    }

    std::printf("=== (b) far field: k=6e-4 omega=4.5 y=1.0 nu=1.5e-5 zero gradients ===\n");
    {
        const SstCell r = sstEvaluateCell(6e-4f, 4.5f, 1.0f, 1.5e-5f,
                                          zeroU, zeroG, zeroG, c);
        print_cell("SstCell", r);
        check(cell_finite(r), "all fields finite");
        check(r.F1 < 1e-3f, "F1 ~ 0 (k-epsilon branch)");
        check(r.F1 > 0.0f, "F1 > 0 (tanh of small positive arg)");
        check(r.F2 > 0.01f && r.F2 < 0.02f, "F2 in (0.01, 0.02)");
        check(close_rel(r.F2, 0.01463f, 2e-2f), "F2 = tanh(0.12097^2) = 0.01463");
        check(close_rel(r.nut, 6e-4f / 4.5f, 1e-4f), "nut = k/omega (sqrtS2 = 0) = 1.3333e-4");
        check(r.Pk == 0.0f && r.Pomega == 0.0f && r.crossDiff == 0.0f,
              "zero production and cross-diffusion with zero gradients");
        check(close_rel(r.gamma, 0.44f, 1e-3f), "gamma ~ gamma2 = 0.44 for F1 ~ 0");
        check(close_rel(r.beta, 0.0828f, 1e-3f), "beta ~ beta2 = 0.0828");
        check(close_rel(r.alphaK, 1.0f, 1e-3f), "alphaK ~ alphaK2 = 1.0");
        check(close_rel(r.alphaOmega, 0.856f, 1e-3f), "alphaOmega ~ alphaOmega2 = 0.856");

        SstCoeffs c3 = c;
        c3.F3 = 1;
        const SstCell r3 = sstEvaluateCell(6e-4f, 4.5f, 1.0f, 1.5e-5f,
                                           zeroU, zeroG, zeroG, c3);
        print_cell("SstCell F3=on", r3);
        check(close_rel(r3.F3, 1.0f, 1e-4f), "F3 = 1 - tanh((150*nu/(omega*y^2))^4) ~ 1");
        check(close_rel(r3.F23, r3.F2 * r3.F3, 1e-5f), "F23 = F2*F3 when switch on");
        check(r3.F23 <= r3.F2 + 1e-9f, "F23 <= F2");
    }

    std::printf("=== (c) degenerate guards ===\n");
    {
        const SstCell r0 = sstEvaluateCell(0.0f, 0.0f, 0.0f, 1.5e-5f,
                                           zeroU, zeroG, zeroG, c);
        print_cell("k=0 omega=0 y=0", r0);
        check(cell_finite(r0), "zero k/omega/y: all fields finite");
        check(r0.nut >= 0.0f && r0.Pk >= 0.0f, "nut >= 0, Pk >= 0");
        check(r0.F1 >= 0.0f && r0.F1 <= 1.0f && r0.F2 >= 0.0f && r0.F2 <= 1.0f,
              "F1, F2 in [0,1]");

        const SstCell r1 = sstEvaluateCell(1e-30f, 1e-30f, 1e-12f, 1.5e-5f,
                                           zeroU, zeroG, zeroG, c);
        print_cell("k=1e-30 omega=1e-30 y=1e-12", r1);
        check(cell_finite(r1), "tiny k/omega/y: all fields finite");
        check(r1.nut >= 0.0f && r1.Pk >= 0.0f, "nut >= 0, Pk >= 0");

        const float gradU2[9] = {1e3f, -2e3f, 3e2f, 4e2f, -5e2f, 6e2f, -7e2f, 8e2f, 9e2f};
        const float gradK2[3] = {1e-2f, -2e-2f, 3e-2f};
        const float gradW2[3] = {1e1f, 2e1f, -3e1f};
        const SstCell r2 = sstEvaluateCell(3e-4f, 1e-12f, 5e-3f, 1.5e-5f,
                                           gradU2, gradK2, gradW2, c);
        print_cell("nonzero gradients, omega=1e-12", r2);
        check(cell_finite(r2), "tiny omega + nonzero gradients: all fields finite");
        check(r2.nut >= 0.0f && r2.Pk >= 0.0f, "nut >= 0, Pk >= 0");
        check(r2.GbyNu >= 0.0f, "GbyNu = S2-(2/3)divU^2 >= 0");
    }

    std::printf("=== (d) wall values ===\n");
    {
        const float yPlusLam = omegaWallYPlusLam(0.41f, 9.8f);
        std::printf("  yPlusLam(kappa=0.41, E=9.8) = %.6f (OpenFOAM ~ 11.53)\n", (double)yPlusLam);
        check(yPlusLam > 11.4f && yPlusLam < 11.6f, "yPlusLam in (11.4, 11.6)");

        const float wVis = omegaWallValue(0.01f, 1e-4f, 1.5e-5f, c);
        const float handVis = 6.0f * 1.5e-5f / (0.075f * 1e-4f * 1e-4f);
        std::printf("  omegaWallValue(0.01, 1e-4, 1.5e-5) = %.6e (hand = %.6e)\n",
                    (double)wVis, (double)handVis);
        check(close_rel(wVis, handVis, 1e-5f), "viscous branch: 6*nu/(beta1*y^2) = 1.2e5");
        check(close_rel(wVis, 1.2e5f, 1e-5f), "omegaWallValue = 120000");

        const float wBlend = omegaWallValueBlended(0.01f, 1e-4f, 1.5e-5f, 1e4f, c);
        const float Cmu25 = std::sqrt(std::sqrt(0.09f));
        const float Cmu5 = std::sqrt(0.09f);
        const float Rey = 1e-4f * std::sqrt(0.01f) / 1.5e-5f;
        const float lam = std::exp(-Rey / 11.0f);
        const float uStar = std::sqrt(lam * 1.5e-5f * 1e4f + (1.0f - lam) * Cmu5 * 0.01f);
        const float handBlend = lam * handVis
            + (1.0f - lam) * uStar / (Cmu5 * 0.41f * 1e-4f);
        std::printf("  omegaWallValueBlended(0.01, 1e-4, 1.5e-5, 1e4) = %.6e (hand = %.6e, Rey=%.6f, lam=%.6f)\n",
                    (double)wBlend, (double)handBlend, (double)Rey, (double)lam);
        check(close_rel(wBlend, handBlend, 1e-4f), "blended branch matches lam*omegaVis+(1-lam)*omegaLog");

        const SstOmegaWall wc = sstOmegaWallCell(0.01f, 1e-4f, 1.5e-5f, 1e4f, 100.0f, 0, c);
        std::printf("  sstOmegaWallCell(non-blended, low y+): omega=%.6e G=%.6e yPlus=%.6f lamFrac=%.6f\n",
                    (double)wc.omega, (double)wc.G, (double)wc.yPlus, (double)wc.lamFrac);
        check(close_rel(wc.omega, 1.2e5f, 1e-5f), "wall-cell omega = viscous value");
        check(close_rel(wc.G, 100.0f, 1e-6f), "wall-cell G = Gcell when yPlus < yPlusLam");
        check(wc.lamFrac == 0.0f, "lamFrac = 0 in non-blended branch");

        const float kLog = 10.0f;
        const float yLog = 1e-4f;
        const float ypLog = Cmu25 * yLog * std::sqrt(kLog) / 1.5e-5f;
        const float wLog = omegaWallValue(kLog, yLog, 1.5e-5f, c);
        const float handLog = std::sqrt(kLog) / (Cmu25 * 0.41f * yLog);
        const SstOmegaWall wl = sstOmegaWallCell(kLog, yLog, 1.5e-5f, 1e4f, 50.0f, 0, c);
        const float uStarLog = std::sqrt(Cmu5 * kLog);
        const float uPlusLog = std::log(9.8f * ypLog) / 0.41f;
        const float handG = (uStarLog * 1e4f * yLog / uPlusLog) * (uStarLog * 1e4f * yLog / uPlusLog)
                          / (1.5e-5f * 0.41f * ypLog);
        std::printf("  omegaWallValue(10, 1e-4, 1.5e-5) = %.6e (hand = %.6e, yPlus = %.4f)\n",
                    (double)wLog, (double)handLog, (double)ypLog);
        std::printf("  wall G (log branch, magGradU=1e4) = %.6e (hand = %.6e)\n",
                    (double)wl.G, (double)handG);
        check(ypLog > yPlusLam, "log-branch point has yPlus > yPlusLam");
        check(close_rel(wLog, handLog, 1e-4f), "log branch: sqrt(k)/(Cmu^0.25*kappa*y)");
        check(close_rel(wl.G, handG, 1e-4f), "wall-cell G log branch matches OpenFOAM formula");

        check(nutLowReWallValue() == 0.0f, "nutLowReWallValue() == 0");
        check(kqRWallValue(0.0321f) == 0.0321f, "kqRWallValue(kCell) == kCell");

        check(nutkWallValue(1e-4f, 0.365f, 1.5e-5f) == 0.0f,
              "nutkWallValue: yPlus=0.365 < yPlusLam -> 0");
        const float nutk30 = nutkWallValue(1e-4f, 30.0f, 1.5e-5f);
        const float handNutk30 = 1.5e-5f * (30.0f * 0.41f / std::log(9.8f * 30.0f) - 1.0f);
        std::printf("  nutkWallValue(yPlus=30) = %.6e (hand = %.6e)\n",
                    (double)nutk30, (double)handNutk30);
        check(close_rel(nutk30, handNutk30, 1e-4f), "nutkWallValue log law: nu*(yPlus*kappa/log(E*yPlus)-1)");

        const float nutkK = nutkWallValueFromK(100.0f, 1e-4f, 1.5e-5f, c);
        const float ypK = Cmu25 * 1e-4f * 10.0f / 1.5e-5f;
        const float handNutkK = 1.5e-5f * (ypK * 0.41f / std::log(9.8f * ypK) - 1.0f);
        std::printf("  nutkWallValueFromK(k=100, y=1e-4) = %.6e (hand = %.6e, yPlus = %.4f)\n",
                    (double)nutkK, (double)handNutkK, (double)ypK);
        check(close_rel(nutkK, handNutkK, 1e-4f), "nutkWallValueFromK matches yPlus from k");
    }

    std::printf("=== summary: %d failure(s) ===\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
