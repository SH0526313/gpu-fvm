// fvmcfd - algebraic LES eddy-viscosity helpers (Smagorinsky / WALE), header-only
// for host and HIP device use.
//
// Smagorinsky (standard algebraic form):
//   nut = (Cs * delta)^2 * sqrt(2 S_ij S_ij),   S = symm(gradU)
// WALE (Nicoud & Ducros 1999, algebraic form):
//   nut = (Cw * delta)^2 * (SdSd)^(3/2) / ( (SS)^(5/2) + (SdSd)^(5/4) )
//   Sd = symm(gradU^2) - (1/3) tr(gradU^2) I,  SS = S_ij S_ij, SdSd = Sd_ij Sd_ij
//
// gradU is row-major: g[i*3 + j] = d U_i / d x_j (the solver's gradU layout).
// Note: OpenFOAM-12's LES Smagorinsky/WALE are k-equation models (they solve a
// transport equation for k and set nut = Ck*delta*sqrt(k)); these helpers are the
// algebraic variants, so cross-code values are not expected to be identical.
#pragma once

#include <cmath>

#ifndef FVMCFD_HD
#ifdef __HIP_DEVICE_COMPILE__
#define FVMCFD_HD __host__ __device__
#elif defined(__HIPCC__)
#define FVMCFD_HD __host__ __device__
#else
#define FVMCFD_HD
#endif
#endif

namespace fvmcfd {

FVMCFD_HD inline float lesNutSmagorinsky(const float gradU[9], float delta, float cs)
{
    float s2 = 0.0f;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const float sij = 0.5f * (gradU[i * 3 + j] + gradU[j * 3 + i]);
            s2 += sij * sij;
        }
    }
    s2 *= 2.0f;
    const float d = cs * delta;
    return d * d * sqrtf(fmaxf(s2, 0.0f));
}

FVMCFD_HD inline float lesNutWale(const float gradU[9], float delta, float cw)
{
    float g2[9];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 3; ++k) s += gradU[i * 3 + k] * gradU[k * 3 + j];
            g2[i * 3 + j] = s;
        }
    }
    const float trg2 = g2[0] + g2[4] + g2[8];
    float sdsd = 0.0f, ss = 0.0f;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const float sd = 0.5f * (g2[i * 3 + j] + g2[j * 3 + i]) - (i == j ? trg2 / 3.0f : 0.0f);
            const float s = 0.5f * (gradU[i * 3 + j] + gradU[j * 3 + i]);
            sdsd += sd * sd;
            ss += s * s;
        }
    }
    const float num = powf(fmaxf(sdsd, 0.0f), 1.5f);
    const float den = powf(fmaxf(ss, 0.0f), 2.5f) + powf(fmaxf(sdsd, 0.0f), 1.25f);
    const float d = cw * delta;
    return (num > 0.0f && den > 0.0f) ? (d * d * num / fmaxf(den, 1e-30f)) : 0.0f;
}

}  // namespace fvmcfd
