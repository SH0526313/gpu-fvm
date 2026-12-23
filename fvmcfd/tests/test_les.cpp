// fvmcfd - host test for include/fvmcfd/les.hpp (algebraic Smagorinsky / WALE)
// Build (MSVC, x64):
//   cl /nologo /std:c++17 /EHsc /O2 /W4 /I include tests\test_les.cpp /Fe:build\les\test_les.exe
#include "fvmcfd/les.hpp"

#include <cmath>
#include <cstdio>

using namespace fvmcfd;

static int g_fail = 0;

static void check(bool ok, const char* what)
{
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_fail;
}

static bool close_rel(float a, float b, float rel)
{
    const double d = std::fabs((double)a - (double)b);
    const double scale = std::fmax(std::fabs((double)a), std::fabs((double)b));
    if (scale == 0.0) return d == 0.0;
    return d <= (double)rel * scale;
}

int main()
{
    const float d = 0.02f, cs = 0.17f, cw = 0.325f;
    // Reference values from an independent numpy implementation of the published formulas.
    // layout: g[i*3+j] = dUi/dxj
    float shear[9] = {0, 3, 0, 0, 0, 0, 0, 0, 0};
    float rot[9] = {0, 2, 0, -2, 0, 0, 0, 0, 0};
    float diag[9] = {1, 0, 0, 0, -1, 0, 0, 0, 0};
    float generic[9] = {1.2f, -0.4f, 0.3f, 0.5f, 0.7f, -0.2f, -0.1f, 0.9f, 0.6f};
    float zero[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

    check(close_rel(lesNutSmagorinsky(shear, d, cs), 3.468e-05f, 1e-5f), "smagorinsky pure shear reference");
    check(lesNutSmagorinsky(rot, d, cs) == 0.0f, "smagorinsky pure rotation -> 0");
    check(close_rel(lesNutSmagorinsky(diag, d, cs), 2.312e-05f, 1e-5f), "smagorinsky diagonal strain reference");
    check(close_rel(lesNutSmagorinsky(generic, d, cs), 2.6157294049652768e-05f, 1e-5f),
          "smagorinsky generic gradient reference");
    check(lesNutSmagorinsky(zero, d, cs) == 0.0f, "smagorinsky zero gradient -> 0");

    check(lesNutWale(shear, d, cw) == 0.0f, "wale pure shear -> 0 (asymptotic property)");
    check(close_rel(lesNutWale(rot, d, cw), 7.635436930503192e-05f, 1e-5f), "wale pure rotation reference");
    check(close_rel(lesNutWale(diag, d, cw), 3.674236770858887e-06f, 1e-5f), "wale diagonal strain reference");
    check(close_rel(lesNutWale(generic, d, cw), 8.670057192846384e-06f, 1e-5f), "wale generic gradient reference");
    check(lesNutWale(zero, d, cw) == 0.0f, "wale zero gradient -> 0");

    // scaling laws
    check(close_rel(lesNutSmagorinsky(generic, d, 2 * cs), 4.0f * lesNutSmagorinsky(generic, d, cs), 1e-6f),
          "smagorinsky scales as cs^2");
    check(close_rel(lesNutSmagorinsky(generic, 2 * d, cs), 4.0f * lesNutSmagorinsky(generic, d, cs), 1e-6f),
          "smagorinsky scales as delta^2");
    check(close_rel(lesNutWale(generic, d, 2 * cw), 4.0f * lesNutWale(generic, d, cw), 1e-6f),
          "wale scales as cw^2");
    check(close_rel(lesNutWale(generic, 2 * d, cw), 4.0f * lesNutWale(generic, d, cw), 1e-6f),
          "wale scales as delta^2");

    if (g_fail == 0) std::printf("all LES checks passed\n");
    return g_fail == 0 ? 0 : 1;
}
