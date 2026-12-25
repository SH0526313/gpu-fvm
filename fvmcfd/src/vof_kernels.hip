// gpufvm - HIP kernels for the VOF-FVM solver core (single precision).
#include "fvmcfd/vof.hpp"

#include <hip/hip_runtime.h>
#include <cmath>

namespace gpufvm {
namespace {

constexpr int kBlock = 256;
inline int gridFor(long long n) { return (int)((n + kBlock - 1) / kBlock); }
__device__ inline float clamp01(float v) { return fminf(fmaxf(v, 0.0f), 1.0f); }

}  // namespace

// ---------------------------------------------------------------------------
// utilities
// ---------------------------------------------------------------------------
__global__ void k_fill(float* d, float v, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = v;
}
__global__ void k_copy(const float* s, float* d, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = s[i];
}
void launch_fill(float* d, float v, long long n) { k_fill<<<gridFor(n), kBlock>>>(d, v, n); }
void launch_copy_f(const float* s, float* d, long long n) { k_copy<<<gridFor(n), kBlock>>>(s, d, n); }

__global__ void k_add(float* d, const float* s, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] += s[i];
}
void launch_add(float* dst, const float* src, long long n) { k_add<<<gridFor(n), kBlock>>>(dst, src, n); }

__global__ void k_neg(float* d, const float* s, long long n) { const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) d[i] = -s[i]; }
void launch_negate_copy(const float* src, float* dst, long long n) { k_neg<<<gridFor(n), kBlock>>>(dst, src, n); }

__global__ void k_add_force(float* rhs, const float* F, const float* V, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) rhs[i] += F[i] * V[i];
}
void launch_add_force(float* rst, const float* F, const float* V, long long n)
{
    k_add_force<<<gridFor(n), kBlock>>>(rst, F, V, n);
}

__global__ void k_fsub(float* o, const float* a, const float* b, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = a[i] - b[i];
}
void launch_face_sub(float* out, const float* a, const float* b, long long n) { k_fsub<<<gridFor(n), kBlock>>>(out, a, b, n); }

__global__ void k_fadds(float* o, const float* a, const float* b, const float* c, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = a[i] + b[i] * c[i];
}
void launch_face_add_scaled(float* out, const float* a, const float* b, const float* c, long long n)
{
    k_fadds<<<gridFor(n), kBlock>>>(out, a, b, c, n);
}

// ---------------------------------------------------------------------------
// boundary face values
// ---------------------------------------------------------------------------
__global__ void k_bc_u(GpuGeom G, const int* bc, const float* ufx, const float* ufy, const float* ufz,
                       const float* Ux, const float* Uy, const float* Uz,
                       float* Ubx, float* Uby, float* Ubz)
{
    const int bf = blockIdx.x * blockDim.x + threadIdx.x;
    if (bf >= G.nBFaces) return;
    const int f = G.nIntFaces + bf;
    const int P = G.owner[f];
    const int ty = bc[bf];
    if (ty == VU_FIXED) {
        Ubx[bf] = ufx[bf]; Uby[bf] = ufy[bf]; Ubz[bf] = ufz[bf];
    } else if (ty == VU_ZEROGRAD) {
        Ubx[bf] = Ux[P]; Uby[bf] = Uy[P]; Ubz[bf] = Uz[P];
    } else if (ty == VU_SLIP) {
        const float ms = G.magSf[f];
        const float inv = ms > 0.0f ? 1.0f / ms : 0.0f;
        const float nx = G.Sfx[f] * inv, ny = G.Sfy[f] * inv, nz = G.Sfz[f] * inv;
        const float un = Ux[P] * nx + Uy[P] * ny + Uz[P] * nz;
        Ubx[bf] = Ux[P] - un * nx; Uby[bf] = Uy[P] - un * ny; Ubz[bf] = Uz[P] - un * nz;
    } else {
        Ubx[bf] = 0.0f; Uby[bf] = 0.0f; Ubz[bf] = 0.0f;
    }
}
void launch_bc_u(const GpuGeom& G, const int* bc, const float* ufx, const float* ufy, const float* ufz,
                 const float* Ux, const float* Uy, const float* Uz,
                 float* Ubx, float* Uby, float* Ubz)
{
    k_bc_u<<<gridFor(G.nBFaces), kBlock>>>(G, bc, ufx, ufy, ufz, Ux, Uy, Uz, Ubx, Uby, Ubz);
}

__global__ void k_bc_p(GpuGeom G, const int* bc, const float* pfix, const float* p, float* pB)
{
    const int bf = blockIdx.x * blockDim.x + threadIdx.x;
    if (bf >= G.nBFaces) return;
    const int f = G.nIntFaces + bf;
    const int P = G.owner[f];
    const int ty = bc[bf];
    if (ty == VP_FIXED) pB[bf] = pfix[bf];
    else if (ty == VP_ZEROGRAD) pB[bf] = p[P];
    else pB[bf] = 0.0f;
}
void launch_bc_p(const GpuGeom& G, const int* bc, const float* pfix, const float* p, float* pB)
{
    k_bc_p<<<gridFor(G.nBFaces), kBlock>>>(G, bc, pfix, p, pB);
}

__global__ void k_bc_alpha(GpuGeom G, const int* bc, const float* afix, const float* alpha, float* aB)
{
    const int bf = blockIdx.x * blockDim.x + threadIdx.x;
    if (bf >= G.nBFaces) return;
    const int f = G.nIntFaces + bf;
    const int P = G.owner[f];
    const int ty = bc[bf];
    if (ty == VA_FIXED) aB[bf] = afix[bf];
    else if (ty == VA_ZEROGRAD || ty == VA_CONTACT) aB[bf] = alpha[P];
    else aB[bf] = 0.0f;
}
void launch_bc_alpha(const GpuGeom& G, const int* bc, const float* afix, const float* alpha, float* aB)
{
    k_bc_alpha<<<gridFor(G.nBFaces), kBlock>>>(G, bc, afix, alpha, aB);
}

// ---------------------------------------------------------------------------
// gradients (Gauss, linear face interpolation; boundary face values fb)
// ---------------------------------------------------------------------------
__global__ void k_grad_scalar(GpuGeom G, const float* f, const float* fb, float* grad)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int fi = G.cfFaces[idx];
        if (G.mask[fi] == 0.0f) continue;
        float fv;
        float sgn = 1.0f;
        if (fi < G.nIntFaces) {
            const int o = G.owner[fi], n = G.neighbour[fi];
            const float w = G.w[fi];
            fv = w * f[o] + (1.0f - w) * f[n];
            sgn = (o == P) ? 1.0f : -1.0f;
        } else {
            fv = fb[fi - G.nIntFaces];
        }
        gx += sgn * fv * G.Sfx[fi];
        gy += sgn * fv * G.Sfy[fi];
        gz += sgn * fv * G.Sfz[fi];
    }
    const float invV = 1.0f / fmaxf(G.V[P], 1e-30f);
    grad[0 * G.nCells + P] = gx * invV;
    grad[1 * G.nCells + P] = gy * invV;
    grad[2 * G.nCells + P] = gz * invV;
}
void launch_vof_grad_scalar(const GpuGeom& G, const float* f, const float* fb, float* grad)
{
    k_grad_scalar<<<gridFor(G.nCells), kBlock>>>(G, f, fb, grad);
}

__global__ void k_grad_vector(GpuGeom G, const float* ux, const float* uy, const float* uz,
                              const float* ubx, const float* uby, const float* ubz, float* gradU)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    float g[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int fi = G.cfFaces[idx];
        if (G.mask[fi] == 0.0f) continue;
        float fx, fy, fz, sgn = 1.0f;
        if (fi < G.nIntFaces) {
            const int o = G.owner[fi], n = G.neighbour[fi];
            const float w = G.w[fi];
            fx = w * ux[o] + (1.0f - w) * ux[n];
            fy = w * uy[o] + (1.0f - w) * uy[n];
            fz = w * uz[o] + (1.0f - w) * uz[n];
            sgn = (o == P) ? 1.0f : -1.0f;
        } else {
            const int bf = fi - G.nIntFaces;
            fx = ubx[bf]; fy = uby[bf]; fz = ubz[bf];
        }
        const float Sx = sgn * G.Sfx[fi], Sy = sgn * G.Sfy[fi], Sz = sgn * G.Sfz[fi];
        g[0] += fx * Sx; g[1] += fx * Sy; g[2] += fx * Sz;
        g[3] += fy * Sx; g[4] += fy * Sy; g[5] += fy * Sz;
        g[6] += fz * Sx; g[7] += fz * Sy; g[8] += fz * Sz;
    }
    const float invV = 1.0f / fmaxf(G.V[P], 1e-30f);
    const int n = G.nCells;
    for (int i = 0; i < 9; ++i) gradU[i * n + P] = g[i] * invV;
}
void launch_vof_grad_vector(const GpuGeom& G, const float* ux, const float* uy, const float* uz,
                        const float* ubx, const float* uby, const float* ubz, float* gradU)
{
    k_grad_vector<<<gridFor(G.nCells), kBlock>>>(G, ux, uy, uz, ubx, uby, ubz, gradU);
}

// ---------------------------------------------------------------------------
// interface normal flux nHatf (per face) and curvature K = -div(nHatf) per cell
// ---------------------------------------------------------------------------
__global__ void k_nhatf(GpuGeom G, const float* gradAlpha, const int* bcA, const float* theta,
                        float deltaN, float* nHatf)
{
    const int fi = blockIdx.x * blockDim.x + threadIdx.x;
    if (fi >= G.nFaces) return;
    if (fi < G.nIntFaces) {
        const int o = G.owner[fi], n = G.neighbour[fi];
        const float w = G.w[fi];
        const int nc = G.nCells;
        float gx = w * gradAlpha[0 * nc + o] + (1.0f - w) * gradAlpha[0 * nc + n];
        float gy = w * gradAlpha[1 * nc + o] + (1.0f - w) * gradAlpha[1 * nc + n];
        float gz = w * gradAlpha[2 * nc + o] + (1.0f - w) * gradAlpha[2 * nc + n];
        const float mag = sqrtf(gx * gx + gy * gy + gz * gz);
        const float inv = 1.0f / (mag + deltaN);
        nHatf[fi] = (gx * G.Sfx[fi] + gy * G.Sfy[fi] + gz * G.Sfz[fi]) * inv;
    } else {
        const int bf = fi - G.nIntFaces;
        const int P = G.owner[fi];
        const int ty = bcA[bf];
        if (ty == VA_EMPTY) { nHatf[fi] = 0.0f; return; }
        const int nc = G.nCells;
        float gx = gradAlpha[0 * nc + P];
        float gy = gradAlpha[1 * nc + P];
        float gz = gradAlpha[2 * nc + P];
        float mag = sqrtf(gx * gx + gy * gy + gz * gz);
        float inv = 1.0f / (mag + deltaN);
        float nxp = gx * inv, nyp = gy * inv, nzp = gz * inv;
        if (ty == VA_CONTACT && mag > 1e-20f) {
            const float ms = G.magSf[fi];
            const float ims = ms > 0.0f ? 1.0f / ms : 0.0f;
            const float nfx = G.Sfx[fi] * ims, nfy = G.Sfy[fi] * ims, nfz = G.Sfz[fi] * ims;
            const float a12 = nxp * nfx + nyp * nfy + nzp * nfz;
            const float a12c = fminf(fmaxf(a12, -1.0f), 1.0f);
            const float ct = cosf(theta[bf]);
            const float b1 = ct;
            const float ang = acosf(a12c) - acosf(fminf(fmaxf(ct, -1.0f), 1.0f));
            const float b2 = cosf(ang);
            const float det = 1.0f - a12 * a12;
            if (det > 1e-6f) {
                const float a = (b1 - a12 * b2) / det;
                const float b = (b2 - a12 * b1) / det;
                nxp = a * nfx + b * nxp;
                nyp = a * nfy + b * nyp;
                nzp = a * nfz + b * nzp;
                const float nm = sqrtf(nxp * nxp + nyp * nyp + nzp * nzp);
                const float in2 = 1.0f / (nm + deltaN);
                nxp *= in2; nyp *= in2; nzp *= in2;
            }
        }
        nHatf[fi] = nxp * G.Sfx[fi] + nyp * G.Sfy[fi] + nzp * G.Sfz[fi];
    }
}

__global__ void k_kcurv(GpuGeom G, const float* nHatf, float* K)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    float div = 0.0f;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int fi = G.cfFaces[idx];
        if (G.mask[fi] == 0.0f) continue;
        const float sgn = (fi < G.nIntFaces && G.owner[fi] != P) ? -1.0f : 1.0f;
        div += sgn * nHatf[fi];
    }
    K[P] = -div / fmaxf(G.V[P], 1e-30f);
}

void launch_interface(const GpuGeom& G, const float* gradAlpha, const int* bcA, const float* theta,
                      const float* aB, float deltaN, float* nHatf, float* K)
{
    (void)aB;
    k_nhatf<<<gridFor(G.nFaces), kBlock>>>(G, gradAlpha, bcA, theta, deltaN, nHatf);
    k_kcurv<<<gridFor(G.nCells), kBlock>>>(G, nHatf, K);
}

// ---------------------------------------------------------------------------
// rheology / properties
// ---------------------------------------------------------------------------
__device__ inline float pasteNu(const float alphaC, const float lam, const float sr, RheoParams rp,
                                float& nuBase)
{
    // mixture uses alpha only for the paste/air blend; alphaC here is the clamped phase-1 fraction
    if (rp.model == 0) { nuBase = rp.nu1; return rp.nu1; }
    const float phi = rp.phi0;
    const float phiSafe = fminf(fmaxf(phi, 0.0f), 0.999f * rp.phiMax);
    const float fConc = powf(fmaxf(1.0f - phiSafe / rp.phiMax, 1e-6f), -rp.q);
    const float fShear = rp.tau0 / sr + rp.kHB * powf(sr, rp.nHB - 1.0f);
    nuBase = fminf(rp.nuMax, fConc * (rp.nuL + fShear));
    const float wA = clamp01((alphaC - 0.9f) / 0.09f);
    const float fDST = 1.0f + (rp.jumpRatio - 1.0f) * (rp.jumpSwitch ? (lam * wA) : 0.0f);
    return fminf(rp.nuMax, fConc * (rp.nuL + fShear) * fDST);
}

__device__ inline void gradU_strain(const float* gU, int n, int P, float& sr, float& S2)
{
    float S[6] = {0, 0, 0, 0, 0, 0};
    const float gxx = gU[0 * n + P], gxy = gU[1 * n + P], gxz = gU[2 * n + P];
    const float gyx = gU[3 * n + P], gyy = gU[4 * n + P], gyz = gU[5 * n + P];
    const float gzx = gU[6 * n + P], gzy = gU[7 * n + P], gzz = gU[8 * n + P];
    S[0] = gxx; S[1] = 0.5f * (gxy + gyx); S[2] = 0.5f * (gxz + gzx);
    S[3] = gyy; S[4] = 0.5f * (gyz + gzy); S[5] = gzz;
    S2 = S[0] * S[0] + S[3] * S[3] + S[5] * S[5] + 2.0f * (S[1] * S[1] + S[2] * S[2] + S[4] * S[4]);
    sr = sqrtf(fmaxf(2.0f * S2, 0.0f));
}

__global__ void k_props(GpuGeom G, const float* alpha, const float* aB, const float* gradU,
                        const float* lam, RheoParams rp,
                        float* rho, float* mu, float* nu, float* gammaDot, float* nuBaseOut, float* nuPasteOut,
                        float* rhoB, float* muB)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    float sr, S2;
    gradU_strain(gradU, G.nCells, P, sr, S2);
    const float srSafe = fmaxf(sr, rp.srMin);
    const float aC = clamp01(alpha[P]);
    float nuBase = rp.nu1;
    const float nuP = pasteNu(aC, lam[P], srSafe, rp, nuBase);
    const float nuEff = aC * nuP + (1.0f - aC) * (rp.nuAir + rp.nuAirArt * (1.0f - aC));
    const float rhoEff = aC * rp.rho1 + (1.0f - aC) * rp.rho2;
    gammaDot[P] = sr;
    nu[P] = nuEff;
    nuBaseOut[P] = nuBase;
    nuPasteOut[P] = nuP;
    rho[P] = rhoEff;
    mu[P] = rhoEff * nuEff;
}

__global__ void k_props_b(GpuGeom G, const float* aB, const float* nu, const float* rho, RheoParams rp,
                          float* rhoB, float* muB)
{
    const int bf = blockIdx.x * blockDim.x + threadIdx.x;
    if (bf >= G.nBFaces) return;
    const int f = G.nIntFaces + bf;
    const int P = G.owner[f];
    const float aC = clamp01(aB[bf]);
    rhoB[bf] = aC * rp.rho1 + (1.0f - aC) * rp.rho2;
    muB[bf] = rhoB[bf] * nu[P];
}

void launch_props(const GpuGeom& G, const float* alpha, const float* aB, const float* gradU,
                  const float* lam, RheoParams rp,
                  float* rho, float* mu, float* nu, float* gammaDot, float* nuBase, float* nuPaste,
                  float* rhoB, float* muB)
{
    k_props<<<gridFor(G.nCells), kBlock>>>(G, alpha, aB, gradU, lam, rp, rho, mu, nu, gammaDot, nuBase, nuPaste, rhoB, muB);
    k_props_b<<<gridFor(G.nBFaces), kBlock>>>(G, aB, nu, rho, rp, rhoB, muB);
}

// legacy lambda ODE (muPhiGammaVoFDST / DSTrb): threshold hysteresis + optional rebuild
__global__ void k_lambda_update(GpuGeom G, const float* alpha, const float* gradU,
                                const float* rho, const float* nu, const float* nuBase,
                                RheoParams rp, float dt, float* lam)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    if (!rp.jumpSwitch) return;
    if (alpha[P] < 0.9f) return;
    float sr, S2;
    gradU_strain(gradU, G.nCells, P, sr, S2);
    const float srSafe = fmaxf(sr, rp.srMin);
    float lamv = lam[P];
    const float relax = fminf(rp.relaxFactor, dt / fmaxf(rp.tauLambda, 1e-30f));
    if (rp.stressTrigger != 0) {
        const float sigma = rho[P] * nuBase[P] * srSafe;
        const float thr = rp.sigmaC;
        const float tgt = (sigma > thr) ? 1.0f : ((sigma < rp.gammaOffRatio * thr) ? 0.0f : lamv);
        lamv += relax * (tgt - lamv);
    } else {
        (void)nu;
        const float tgt = (srSafe > rp.gammaC) ? 1.0f : ((srSafe < rp.gammaOffRatio * rp.gammaC) ? 0.0f : lamv);
        lamv += relax * (tgt - lamv);
    }
    if (rp.rbCoeff > 0.0f) {
        lamv += rp.rbCoeff * dt * (1.0f - lamv) * expf(-srSafe / fmaxf(rp.srRB, 1e-30f));
    }
    lam[P] = clamp01(lamv);
}
void launch_lambda_update(const GpuGeom& G, const float* alpha, const float* gradU,
                          const float* rho, const float* nu, const float* nuBase,
                          RheoParams rp, float dt, float* lam)
{
    k_lambda_update<<<gridFor(G.nCells), kBlock>>>(G, alpha, gradU, rho, nu, nuBase, rp, dt, lam);
}

// ---------------------------------------------------------------------------
// momentum assembly: ddt(rho,U) + div(rho*phi,U) - laplacian(mu,U) = b0 (no forces)
// ---------------------------------------------------------------------------
__global__ void k_momentum_vof(GpuGeom G, const float* rho, const float* mu,
                               const float* rhoB, const float* muB, const float* phi, const float* gradU,
                               const float* Ux, const float* Uy, const float* Uz,
                               const float* Uox, const float* Uoy, const float* Uoz,
                               const int* bcU, const float* Ubx, const float* Uby, const float* Ubz,
                               float dt, float* diag, float* upper, float* lower,
                               float* rhsX, float* rhsY, float* rhsZ)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const float V = G.V[P];
    const float invdt = 1.0f / dt;
    const float ddt = rho[P] * V * invdt;
    float d = ddt;
    float rx = ddt * Uox[P], ry = ddt * Uoy[P], rz = ddt * Uoz[P];

    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int fi = G.cfFaces[idx];
        if (G.mask[fi] == 0.0f) continue;
        if (fi < G.nIntFaces) {
            const int o = G.owner[fi], n = G.neighbour[fi];
            const bool isOwn = (o == P);
            const int N = isOwn ? n : o;
            const float F = phi[fi];
            const float FP = isOwn ? F : -F;   // outward flux from P
            const float w = G.w[fi];
            const float rhoF = w * rho[o] + (1.0f - w) * rho[n];
            const float Fm = rhoF * FP;
            // upwind implicit part + explicit linearUpwind correction (matches Gauss linearUpwind grad(U))
            const int upCell = (F >= 0.0f) ? o : n;
            float convOff = 0.0f;
            if (P == upCell) d += Fm; else convOff = Fm;
            const int nc = G.nCells;
            const float dxc = G.Cfx[fi] - G.Cx[upCell];
            const float dyc = G.Cfy[fi] - G.Cy[upCell];
            const float dzc = G.Cfz[fi] - G.Cz[upCell];
            const float cu = gradU[0 * nc + upCell] * dxc + gradU[1 * nc + upCell] * dyc + gradU[2 * nc + upCell] * dzc;
            const float cv = gradU[3 * nc + upCell] * dxc + gradU[4 * nc + upCell] * dyc + gradU[5 * nc + upCell] * dzc;
            const float cw = gradU[6 * nc + upCell] * dxc + gradU[7 * nc + upCell] * dyc + gradU[8 * nc + upCell] * dzc;
            // face flux correction rhoF*phi*corr on the face -> split to cell RHS with the outward sign
            const float splay = isOwn ? 1.0f : -1.0f;
            rx -= splay * Fm * cu; ry -= splay * Fm * cv; rz -= splay * Fm * cw;
            // diffusion
            const float muF = w * mu[o] + (1.0f - w) * mu[n];
            const float D = muF * G.magSf[fi] * G.delta[fi];
            d += D;
            if (isOwn) upper[fi] = convOff - D; else lower[fi] = convOff - D;
        } else {
            const int bf = fi - G.nIntFaces;
            const int ty = bcU[bf];
            if (ty == VU_EMPTY) continue;
            const float F = phi[fi];
            const float rhoF = rhoB[bf];
            const float muF = muB[bf];
            const float D = muF * G.magSf[fi] * G.delta[fi];
            if (ty == VU_FIXED) {
                d += D;
                rx += D * Ubx[bf]; ry += D * Uby[bf]; rz += D * Ubz[bf];
                rx -= rhoF * F * Ubx[bf]; ry -= rhoF * F * Uby[bf]; rz -= rhoF * F * Ubz[bf];
            } else { // zeroGradient or slip: extrapolated cell value (slip approximated as zeroGradient)
                d += rhoF * F;
            }
        }
    }
    diag[P] = d;
    rhsX[P] = rx; rhsY[P] = ry; rhsZ[P] = rz;
}

void launch_momentum_vof(const GpuGeom& G, const float* rho, const float* mu,
                         const float* rhoB, const float* muB, const float* phi, const float* gradU,
                         const float* Ux, const float* Uy, const float* Uz,
                         const float* Uox, const float* Uoy, const float* Uoz,
                         const int* bcU, const float* Ubx, const float* Uby, const float* Ubz,
                         float dt, float* diag, float* upper, float* lower,
                         float* rhsX, float* rhsY, float* rhsZ)
{
    k_momentum_vof<<<gridFor(G.nCells), kBlock>>>(G, rho, mu, rhoB, muB, phi, gradU, Ux, Uy, Uz,
                                                  Uox, Uoy, Uoz, bcU, Ubx, Uby, Ubz, dt,
                                                  diag, upper, lower, rhsX, rhsY, rhsZ);
}

__global__ void k_hbya(GpuGeom G, const float* Ux, const float* Uy, const float* Uz,
                       const float* diag, const float* upper, const float* lower,
                       const float* rhsX, const float* rhsY, const float* rhsZ,
                       float* Hx, float* Hy, float* Hz, float* rAU)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    float hx = rhsX[P], hy = rhsY[P], hz = rhsZ[P];
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int fi = G.cfFaces[idx];
        if (fi >= G.nIntFaces) continue;
        if (G.mask[fi] == 0.0f) continue;
        const int o = G.owner[fi], n = G.neighbour[fi];
        const bool isOwn = (o == P);
        const int N = isOwn ? n : o;
        const float a = isOwn ? upper[fi] : lower[fi];
        hx -= a * Ux[N]; hy -= a * Uy[N]; hz -= a * Uz[N];
    }
    const float inv = 1.0f / fmaxf(diag[P], 1e-30f);
    Hx[P] = hx * inv; Hy[P] = hy * inv; Hz[P] = hz * inv;
    // per-volume rAU = V/diag (m^3 s/kg): rAU * (force per volume) has units of velocity
    rAU[P] = G.V[P] * inv;
}
void launch_vof_hbya(const GpuGeom& G, const float* Ux, const float* Uy, const float* Uz,
                 const float* diag, const float* upper, const float* lower,
                 const float* rhsX, const float* rhsY, const float* rhsZ,
                 float* Hx, float* Hy, float* Hz, float* rAU)
{
    k_hbya<<<gridFor(G.nCells), kBlock>>>(G, Ux, Uy, Uz, diag, upper, lower, rhsX, rhsY, rhsZ, Hx, Hy, Hz, rAU);
}

// ---------------------------------------------------------------------------
// face forces
// ---------------------------------------------------------------------------
__global__ void k_phi_force(GpuGeom G, const float* K, const float* alpha, const float* rho,
                            float gx, float gy, float gz, float sigma, float* phiF)
{
    const int fi = blockIdx.x * blockDim.x + threadIdx.x;
    if (fi >= G.nFaces) return;
    if (fi >= G.nIntFaces) { phiF[fi] = 0.0f; return; }
    const int o = G.owner[fi], n = G.neighbour[fi];
    const float w = G.w[fi];
    const float Kf = w * K[o] + (1.0f - w) * K[n];
    const float d = G.delta[fi];
    const float snA = (alpha[n] - alpha[o]) * d;
    const float snR = (rho[n] - rho[o]) * d;
    const float gh = gx * G.Cfx[fi] + gy * G.Cfy[fi] + gz * G.Cfz[fi];
    phiF[fi] = (sigma * Kf * snA - gh * snR) * G.magSf[fi];
}
void launch_phi_force(const GpuGeom& G, const float* K, const float* alpha, const float* rho,
                      float gx, float gy, float gz, float sigma, float* phiF)
{
    k_phi_force<<<gridFor(G.nFaces), kBlock>>>(G, K, alpha, rho, gx, gy, gz, sigma, phiF);
}

__global__ void k_phi_p(GpuGeom G, const float* p, const float* pB, const int* bcP, float* phiP)
{
    const int fi = blockIdx.x * blockDim.x + threadIdx.x;
    if (fi >= G.nFaces) return;
    if (fi < G.nIntFaces) {
        const int o = G.owner[fi], n = G.neighbour[fi];
        phiP[fi] = (p[n] - p[o]) * G.delta[fi] * G.magSf[fi];
    } else {
        const int bf = fi - G.nIntFaces;
        if (bcP[bf] == VP_FIXED) {
            const int o = G.owner[fi];
            phiP[fi] = (pB[bf] - p[o]) * G.delta[fi] * G.magSf[fi];
        } else phiP[fi] = 0.0f;
    }
}
void launch_phi_p(const GpuGeom& G, const float* p, const float* pB, const int* bcP, float* phiP)
{
    k_phi_p<<<gridFor(G.nFaces), kBlock>>>(G, p, pB, bcP, phiP);
}

__global__ void k_phi_from_u(GpuGeom G, const float* Ux, const float* Uy, const float* Uz,
                             const float* Ubx, const float* Uby, const float* Ubz, const int* bcU, float* phi)
{
    const int fi = blockIdx.x * blockDim.x + threadIdx.x;
    if (fi >= G.nFaces) return;
    if (G.mask[fi] == 0.0f) { phi[fi] = 0.0f; return; }
    if (fi < G.nIntFaces) {
        const int o = G.owner[fi], n = G.neighbour[fi];
        const float w = G.w[fi];
        const float ux = w * Ux[o] + (1.0f - w) * Ux[n];
        const float uy = w * Uy[o] + (1.0f - w) * Uy[n];
        const float uz = w * Uz[o] + (1.0f - w) * Uz[n];
        phi[fi] = ux * G.Sfx[fi] + uy * G.Sfy[fi] + uz * G.Sfz[fi];
    } else {
        const int bf = fi - G.nIntFaces;
        if (bcU[bf] == VU_FIXED) {
            phi[fi] = Ubx[bf] * G.Sfx[fi] + Uby[bf] * G.Sfy[fi] + Ubz[bf] * G.Sfz[fi];
        } else if (bcU[bf] == VU_SLIP) {
            phi[fi] = 0.0f;   // slip: U.n = 0
        } else {
            const int o = G.owner[fi];
            phi[fi] = Ux[o] * G.Sfx[fi] + Uy[o] * G.Sfy[fi] + Uz[o] * G.Sfz[fi];
        }
    }
}
void launch_phi_from_u(const GpuGeom& G, const float* Ux, const float* Uy, const float* Uz,
                       const float* Ubx, const float* Uby, const float* Ubz, const int* bcU, float* phi)
{
    k_phi_from_u<<<gridFor(G.nFaces), kBlock>>>(G, Ux, Uy, Uz, Ubx, Uby, Ubz, bcU, phi);
}

// fvc::reconstruct: F = M^-1 b, M = sum nHat (x) Sf, b = sum nHat * flux
__global__ void k_reconstruct(GpuGeom G, const float* flux, float* Fx, float* Fy, float* Fz)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    float m00 = 0, m01 = 0, m02 = 0, m11 = 0, m12 = 0, m22 = 0;
    float bx = 0, by = 0, bz = 0;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int fi = G.cfFaces[idx];
        const float ms = G.magSf[fi];
        if (ms <= 0.0f) continue;
        const float inv = 1.0f / ms;
        const float nx = G.Sfx[fi] * inv, ny = G.Sfy[fi] * inv, nz = G.Sfz[fi] * inv;
        const float sx = G.Sfx[fi], sy = G.Sfy[fi], sz = G.Sfz[fi];
        m00 += nx * sx; m01 += nx * sy; m02 += nx * sz;
        m11 += ny * sy; m12 += ny * sz; m22 += nz * sz;
        const float q = flux[fi];
        bx += nx * q; by += ny * q; bz += nz * q;
    }
    // symmetrise M and solve M*F = b (3x3, Cramer)
    const float a00 = m00, a01 = m01, a02 = m02;
    const float a10 = m01, a11 = m11, a12 = m12;
    const float a20 = m02, a21 = m12, a22 = m22;
    const float det = a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20);
    if (fabsf(det) < 1e-30f) { Fx[P] = 0; Fy[P] = 0; Fz[P] = 0; return; }
    const float id = 1.0f / det;
    Fx[P] = (bx * (a11 * a22 - a12 * a21) - a01 * (by * a22 - a12 * bz) + a02 * (by * a21 - a11 * bz)) * id;
    Fy[P] = (a00 * (by * a22 - a12 * bz) - bx * (a10 * a22 - a12 * a20) + a02 * (a10 * bz - by * a20)) * id;
    Fz[P] = (a00 * (a11 * bz - by * a21) - a01 * (a10 * bz - by * a20) + bx * (a10 * a21 - a11 * a20)) * id;
}
void launch_reconstruct(const GpuGeom& G, const float* flux, float* Fx, float* Fy, float* Fz)
{
    k_reconstruct<<<gridFor(G.nCells), kBlock>>>(G, flux, Fx, Fy, Fz);
}

__global__ void k_interp_face(GpuGeom G, const float* cellF, float* faceF)
{
    const int fi = blockIdx.x * blockDim.x + threadIdx.x;
    if (fi >= G.nFaces) return;
    if (fi < G.nIntFaces) {
        const int o = G.owner[fi], n = G.neighbour[fi];
        const float w = G.w[fi];
        faceF[fi] = w * cellF[o] + (1.0f - w) * cellF[n];
    } else {
        faceF[fi] = cellF[G.owner[fi]];
    }
}
void launch_interp_face(const GpuGeom& G, const float* cellF, float* faceF)
{
    k_interp_face<<<gridFor(G.nFaces), kBlock>>>(G, cellF, faceF);
}

__global__ void k_phi_hbya(GpuGeom G, const float* Hx, const float* Hy, const float* Hz,
                           const int* bcU, const float* Ubx, const float* Uby, const float* Ubz,
                           float* phiHbyA)
{
    const int fi = blockIdx.x * blockDim.x + threadIdx.x;
    if (fi >= G.nFaces) return;
    if (G.mask[fi] == 0.0f) { phiHbyA[fi] = 0.0f; return; }
    if (fi < G.nIntFaces) {
        const int o = G.owner[fi], n = G.neighbour[fi];
        const float w = G.w[fi];
        const float hx = w * Hx[o] + (1.0f - w) * Hx[n];
        const float hy = w * Hy[o] + (1.0f - w) * Hy[n];
        const float hz = w * Hz[o] + (1.0f - w) * Hz[n];
        phiHbyA[fi] = hx * G.Sfx[fi] + hy * G.Sfy[fi] + hz * G.Sfz[fi];
    } else {
        const int bf = fi - G.nIntFaces;
        if (bcU[bf] == VU_FIXED) {
            phiHbyA[fi] = Ubx[bf] * G.Sfx[fi] + Uby[bf] * G.Sfy[fi] + Ubz[bf] * G.Sfz[fi];
        } else if (bcU[bf] == VU_SLIP) {
            phiHbyA[fi] = 0.0f;   // slip: U.n = 0
        } else {
            const int o = G.owner[fi];
            phiHbyA[fi] = Hx[o] * G.Sfx[fi] + Hy[o] * G.Sfy[fi] + Hz[o] * G.Sfz[fi];
        }
    }
}
void launch_phi_hbya(const GpuGeom& G, const float* Hx, const float* Hy, const float* Hz,
                     const int* bcU, const float* Ubx, const float* Uby, const float* Ubz,
                     float* phiHbyA)
{
    k_phi_hbya<<<gridFor(G.nFaces), kBlock>>>(G, Hx, Hy, Hz, bcU, Ubx, Uby, Ubz, phiHbyA);
}

// ---------------------------------------------------------------------------
// pressure equation: div(rAUf snGrad(p)) = div(phiR)
// diag/upper/lower (sym) + rhs
// ---------------------------------------------------------------------------
__global__ void k_pressure_assemble(GpuGeom G, const float* rAUf, const float* phiR,
                                    const int* bcP, const float* pB,
                                    float* diag, float* upper, float* lower, float* rhs)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    float d = 0.0f, r = 0.0f;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int fi = G.cfFaces[idx];
        if (G.mask[fi] == 0.0f) continue;
        if (fi < G.nIntFaces) {
            const int o = G.owner[fi], n = G.neighbour[fi];
            const bool isOwn = (o == P);
            const float coef = rAUf[fi] * G.magSf[fi] * G.delta[fi];
            d += coef;
            if (isOwn) upper[fi] = -coef; else lower[fi] = -coef;
            r -= (isOwn ? phiR[fi] : -phiR[fi]);
        } else {
            const int bf = fi - G.nIntFaces;
            if (bcP[bf] == VP_FIXED) {
                const float coef = rAUf[fi] * G.magSf[fi] * G.delta[fi];
                d += coef;
                r += coef * pB[bf] - phiR[fi];
            } else {
                r -= phiR[fi];
            }
        }
    }
    diag[P] = d;
    rhs[P] = r;
}
void launch_pressure_assemble(const GpuGeom& G, const float* rAUf, const float* phiR,
                              const int* bcP, const float* pB,
                              float* diag, float* upper, float* lower, float* rhs)
{
    k_pressure_assemble<<<gridFor(G.nCells), kBlock>>>(G, rAUf, phiR, bcP, pB, diag, upper, lower, rhs);
}

__global__ void k_pin_p(float* diag, float* rhs, int refCell, float refValue)
{
    // OpenFOAM fvMatrix::setReference: source += diag*value; diag += diag
    const float d0 = diag[refCell];
    rhs[refCell] += d0 * refValue;
    diag[refCell] += d0;
}
void launch_pin_pressure(float* diag, float* rhs, int refCell, float refValue)
{
    k_pin_p<<<1, 1>>>(diag, rhs, refCell, refValue);
}

__global__ void k_phi_update(float* phi, const float* phiR, const float* rAUf, const float* phiP, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) phi[i] = phiR[i] - rAUf[i] * phiP[i];
}
void launch_phi_update(float* phi, const float* phiR, const float* rAUf, const float* phiP, long long nFaces)
{
    k_phi_update<<<gridFor(nFaces), kBlock>>>(phi, phiR, rAUf, phiP, nFaces);
}

__global__ void k_u_update(float* Ux, float* Uy, float* Uz, const float* Hx, const float* Hy, const float* Hz,
                           const float* rAU, const float* Fx, const float* Fy, const float* Fz, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Ux[i] = Hx[i] + rAU[i] * Fx[i];
    Uy[i] = Hy[i] + rAU[i] * Fy[i];
    Uz[i] = Hz[i] + rAU[i] * Fz[i];
}
void launch_u_update(float* Ux, float* Uy, float* Uz, const float* Hx, const float* Hy, const float* Hz,
                     const float* rAU, const float* Fx, const float* Fy, const float* Fz, long long nCells)
{
    k_u_update<<<gridFor(nCells), kBlock>>>(Ux, Uy, Uz, Hx, Hy, Hz, rAU, Fx, Fy, Fz, nCells);
}

// ---------------------------------------------------------------------------
// alpha transport: explicit FCT (Zalesak limiter) + interface compression
// ---------------------------------------------------------------------------
__global__ void k_alpha_flux_prep(GpuGeom G, const float* alpha, const float* aB, const int* bcA,
                                  const float* phi, const float* nHatf, float cAlpha, float dtSub,
                                  float* fluxLow, float* Aanti, int maskComp)
{
    const int fi = blockIdx.x * blockDim.x + threadIdx.x;
    if (fi >= G.nFaces) return;
    if (G.mask[fi] == 0.0f) { fluxLow[fi] = 0.0f; Aanti[fi] = 0.0f; return; }
    if (fi < G.nIntFaces) {
        const int o = G.owner[fi], n = G.neighbour[fi];
        const float F = phi[fi];
        const bool pos = (F >= 0.0f);
        const int up = pos ? o : n, dn = pos ? n : o;
        const float aUp = alpha[up], aDn = alpha[dn];
        const float sgn = pos ? 1.0f : -1.0f;
        const float ms = G.magSf[fi];
        // vanLeer TVD high-order face value (upwind + upwind-upwind -> r)
        float aUU = aUp;
        for (int e = G.cfStart[up]; e < G.cfStart[up + 1]; ++e) {
            const int f2 = G.cfFaces[e];
            if (f2 >= G.nIntFaces) continue;
            const int o2 = G.owner[f2], n2 = G.neighbour[f2];
            const int other = (o2 == up) ? n2 : o2;
            if (other == dn) continue;
            aUU = alpha[other];
            break;
        }
        const float dlt = aDn - aUp;
        const float r = (fabsf(dlt) > 1e-12f) ? (aUp - aUU) / dlt : 0.0f;
#ifdef ALPHA_SUPERBEE
        const float psi = fmaxf(0.0f, fmaxf(fminf(2.0f * r, 1.0f), fminf(r, 2.0f)));
#else
        const float psi = (r + fabsf(r)) / (1.0f + fabsf(r));
#endif
        const float aV = aUp + 0.5f * psi * dlt;
        const float aLinF = G.w[fi] * alpha[o] + (1.0f - G.w[fi]) * alpha[n];
        float comp = cAlpha * sgn * aLinF * (1.0f - aLinF) * (ms > 0.0f ? nHatf[fi] / ms : 0.0f);
        if (maskComp && !(aV > 0.05f && aV < 0.95f)) comp = 0.0f;
        const float aH = clamp01(aV + comp);
        const float low = F * aUp * dtSub;
        const float high = F * aH * dtSub;
        fluxLow[fi] = low;
        Aanti[fi] = high - low;
    } else {
        const int bf = fi - G.nIntFaces;
        float ab;
        if (bcA[bf] == VA_FIXED) ab = aB[bf];
        else ab = alpha[G.owner[fi]];
        fluxLow[fi] = phi[fi] * ab * dtSub;
        Aanti[fi] = 0.0f;
    }
}
void launch_alpha_flux_prep(const GpuGeom& G, const float* alpha, const float* aB, const int* bcA,
                            const float* phi, const float* nHatf, float cAlpha, float dtSub,
                            float* fluxLow, float* Aanti, int maskComp)
{
    k_alpha_flux_prep<<<gridFor(G.nFaces), kBlock>>>(G, alpha, aB, bcA, phi, nHatf, cAlpha, dtSub, fluxLow, Aanti, maskComp);
}

__global__ void k_alpha_limits(GpuGeom G, const float* alpha, const float* fluxLow,
                               float* alphaLow, float* aMax, float* aMin)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const float a = alpha[P];
    float amax = a, amin = a, div = 0.0f;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int fi = G.cfFaces[idx];
        if (G.mask[fi] == 0.0f) continue;
        if (fi < G.nIntFaces) {
            const int o = G.owner[fi], n = G.neighbour[fi];
            const bool isOwn = (o == P);
            const int N = isOwn ? n : o;
            amax = fmaxf(amax, alpha[N]);
            amin = fminf(amin, alpha[N]);
            div += (isOwn ? fluxLow[fi] : -fluxLow[fi]);
        } else {
            div += fluxLow[fi];
        }
    }
    const float V = fmaxf(G.V[P], 1e-30f);
    alphaLow[P] = a - div / V;
#ifdef ALPHA_GLOBAL_BOUNDS
    (void)amax; (void)amin;
    aMax[P] = 1.0f;
    aMin[P] = 0.0f;
#else
    aMax[P] = fminf(amax, 1.0f);
    aMin[P] = fmaxf(amin, 0.0f);
#endif
}
void launch_alpha_limits(const GpuGeom& G, const float* alpha, const float* fluxLow,
                         float* alphaLow, float* aMax, float* aMin)
{
    k_alpha_limits<<<gridFor(G.nCells), kBlock>>>(G, alpha, fluxLow, alphaLow, aMax, aMin);
}

__global__ void k_alpha_limiter(GpuGeom G, const float* alphaLow, const float* aMax, const float* aMin,
                                const float* Aanti, float* cPlus, float* cMinus)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    float Qp = 0.0f, Qm = 0.0f;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int fi = G.cfFaces[idx];
        if (fi >= G.nIntFaces) continue;
        if (G.mask[fi] == 0.0f) continue;
        const bool isOwn = (G.owner[fi] == P);
        const float out = isOwn ? Aanti[fi] : -Aanti[fi];
        if (out > 0.0f) Qp += out; else Qm += -out;
    }
    const float V = fmaxf(G.V[P], 1e-30f);
    const float Rgain = fmaxf(aMax[P] - alphaLow[P], 0.0f) * V;
    const float Rloss = fmaxf(alphaLow[P] - aMin[P], 0.0f) * V;
    // Qp = outward-positive antidiffusive flux (the cell LOSES mass) -> limited by Rloss.
    // Qm = outward-negative antidiffusive flux (the cell GAINS mass) -> limited by Rgain.
    cPlus[P] = (Qm > 0.0f) ? fminf(1.0f, Rgain / Qm) : 1.0f;
    cMinus[P] = (Qp > 0.0f) ? fminf(1.0f, Rloss / Qp) : 1.0f;
}
void launch_alpha_limiter(const GpuGeom& G, const float* alphaLow, const float* aMax, const float* aMin,
                          const float* Aanti, float* cPlus, float* cMinus)
{
    k_alpha_limiter<<<gridFor(G.nCells), kBlock>>>(G, alphaLow, aMax, aMin, Aanti, cPlus, cMinus);
}

__global__ void k_alpha_update(GpuGeom G, const float* alpha, const float* fluxLow, const float* Aanti,
                               const float* cPlus, const float* cMinus, float* alphaNew)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    float div = 0.0f;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int fi = G.cfFaces[idx];
        if (G.mask[fi] == 0.0f) continue;
        if (fi < G.nIntFaces) {
            const int o = G.owner[fi], n = G.neighbour[fi];
            const bool isOwn = (o == P);
            const float A = Aanti[fi];
            float cf;
            if (A >= 0.0f) cf = fminf(cMinus[o], cPlus[n]);
            else cf = fminf(cPlus[o], cMinus[n]);
            const float F = fluxLow[fi] + cf * A;
            div += (isOwn ? F : -F);
        } else {
            div += fluxLow[fi];
        }
    }
    alphaNew[P] = alpha[P] - div / fmaxf(G.V[P], 1e-30f);
}
void launch_alpha_update(const GpuGeom& G, const float* alpha, const float* fluxLow, const float* Aanti,
                         const float* cPlus, const float* cMinus, float* alphaNew)
{
    k_alpha_update<<<gridFor(G.nCells), kBlock>>>(G, alpha, fluxLow, Aanti, cPlus, cMinus, alphaNew);
}

__global__ void k_alpha_clamp(float* alpha, long long n, int* clamped)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = alpha[i];
    if (v < 0.0f) { alpha[i] = 0.0f; if (clamped) atomicAdd(clamped, 1); }
    else if (v > 1.0f) { alpha[i] = 1.0f; if (clamped) atomicAdd(clamped, 1); }
}
void launch_alpha_clamp(float* alpha, long long n, int* clamped)
{
    k_alpha_clamp<<<gridFor(n), kBlock>>>(alpha, n, clamped);
}

// ---------------------------------------------------------------------------
// Courant numbers: Co = 0.5 dt max_cell(sum|phi|/V); alphaCo likewise with a_f(1-a_f)
// ---------------------------------------------------------------------------
__global__ void k_courant_vof(GpuGeom G, const float* phi, const float* alpha, const float* aB,
                              const int* bcA, float dt, float* out2)
{
    __shared__ float sm[2][256];
    const int tid = threadIdx.x;
    float co = 0.0f, aco = 0.0f;
    for (int P = tid; P < G.nCells; P += blockDim.x) {
        float s = 0.0f, sa = 0.0f;
        for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
            const int fi = G.cfFaces[idx];
            if (G.mask[fi] == 0.0f) continue;
            const float F = fabsf(phi[fi]);
            s += F;
            float af;
            if (fi < G.nIntFaces) {
                const int o = G.owner[fi], n = G.neighbour[fi];
                const float w = G.w[fi];
                af = w * alpha[o] + (1.0f - w) * alpha[n];
            } else {
                const int bf = fi - G.nIntFaces;
                af = (bcA[bf] == VA_FIXED) ? aB[bf] : alpha[G.owner[fi]];
            }
            sa += F * fmaxf(af * (1.0f - af), 0.0f);
        }
        const float invV = 1.0f / fmaxf(G.V[P], 1e-30f);
        co = fmaxf(co, s * invV);
        aco = fmaxf(aco, sa * invV);
    }
    sm[0][tid] = co; sm[1][tid] = aco;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            sm[0][tid] = fmaxf(sm[0][tid], sm[0][tid + off]);
            sm[1][tid] = fmaxf(sm[1][tid], sm[1][tid + off]);
        }
        __syncthreads();
    }
    if (tid == 0) { out2[0] = 0.5f * dt * sm[0][0]; out2[1] = 0.5f * dt * sm[1][0]; }
}
void launch_courant_vof(const GpuGeom& G, const float* phi, const float* alpha, float* aB,
                        const int* bcA, float dt, float* out2)
{
    k_courant_vof<<<1, 256>>>(G, phi, alpha, aB, bcA, dt, out2);
}

// ---------------------------------------------------------------------------
// single-block Krylov solvers: the whole iteration loop runs inside one block
// (one host sync per solve instead of one per dot product)
// ---------------------------------------------------------------------------
__device__ inline float block_sum(float v, float* sm)
{
    const int tid = threadIdx.x;
    sm[tid] = v;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) sm[tid] += sm[tid + off];
        __syncthreads();
    }
    const float r = sm[0];
    __syncthreads();
    return r;
}

__device__ inline void ldu_spmv(int n, int nInt, const int* cfStart, const int* cfFaces,
                                const int* owner, const int* neighbour,
                                const float* diag, const float* upper, const float* lower,
                                const float* x, float* y)
{
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    for (int row = tid; row < n; row += nt) {
        float s = diag[row] * x[row];
        for (int idx = cfStart[row]; idx < cfStart[row + 1]; ++idx) {
            const int f = cfFaces[idx];
            if (f >= nInt) continue;
            const int o = owner[f], nb = neighbour[f];
            const int other = (o == row) ? nb : o;
            const float a = (o == row) ? upper[f] : lower[f];
            s += a * x[other];
        }
        y[row] = s;
    }
    __syncthreads();
}

__device__ inline float dot_dev(const float* a, const float* b, float* sm)
{
    const int tid = threadIdx.x, nt = blockDim.x, n = (int)gridDim.x;
    return 0.0f; // unused placeholder (dot is inlined below per call)
}

__global__ void k_pcg_block(int n, int nInt, const int* cfStart, const int* cfFaces,
                            const int* owner, const int* neighbour,
                            const float* diag, const float* upper, const float* lower,
                            float* x, const float* b, float* r, float* z, float* p, float* v,
                            int maxIter, float tol, float relTol, float* stats)
{
    __shared__ float sm[256];
    const int tid = threadIdx.x, nt = blockDim.x;
    ldu_spmv(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower, x, v);
    float d = 0.0f;
    for (int i = tid; i < n; i += nt) { r[i] = b[i] - v[i]; d += r[i] * r[i]; }
    float r0 = sqrtf(block_sum(d, sm));
    const float thr = fmaxf(tol, relTol * r0);
    float rnorm = r0;
    int done = 0;
    int ok = (r0 <= thr) ? 1 : 0;
    float rz = 0.0f;
    if (!ok) {
        for (int i = tid; i < n; i += nt) { z[i] = r[i] / fmaxf(diag[i], 1e-30f); p[i] = z[i]; }
        __syncthreads();
        float dd = 0.0f;
        for (int i = tid; i < n; i += nt) dd += r[i] * z[i];
        rz = block_sum(dd, sm);
    }
    for (int it = 1; it <= maxIter && !ok; ++it) {
        ldu_spmv(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower, p, v);
        float dd = 0.0f;
        for (int i = tid; i < n; i += nt) dd += p[i] * v[i];
        const float pAp = block_sum(dd, sm);
        if (it == 1 && tid == 0) { stats[4] = rz; stats[5] = pAp; }
        if (!(pAp > 0.0f) || !(rz > 0.0f)) break;
        const float alpha = rz / pAp;
        float rn2 = 0.0f;
        for (int i = tid; i < n; i += nt) {
            x[i] += alpha * p[i];
            r[i] -= alpha * v[i];
            rn2 += r[i] * r[i];
        }
        __syncthreads();
        rnorm = sqrtf(block_sum(rn2, sm));
        done = it;
        if (rnorm <= thr) { ok = 1; break; }
        float rz2 = 0.0f;
        for (int i = tid; i < n; i += nt) { z[i] = r[i] / fmaxf(diag[i], 1e-30f); rz2 += r[i] * z[i]; }
        const float rzn = block_sum(rz2, sm);
        const float beta = rzn / rz;
        for (int i = tid; i < n; i += nt) p[i] = z[i] + beta * p[i];
        __syncthreads();
        rz = rzn;
    }
    if (tid == 0) {
        stats[0] = (float)done; stats[1] = r0; stats[2] = rnorm; stats[3] = (float)ok;
    }
}

void launch_pcg_block(int n, int nInt, const int* cfStart, const int* cfFaces, const int* owner, const int* neighbour,
                      const float* diag, const float* upper, const float* lower,
                      float* x, const float* b, float* r, float* z, float* p, float* v,
                      int maxIter, float tol, float relTol, float* stats)
{
    k_pcg_block<<<1, 256>>>(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower,
                            x, b, r, z, p, v, maxIter, tol, relTol, stats);
}

__global__ void k_bicgstab_block(int n, int nInt, const int* cfStart, const int* cfFaces,
                                 const int* owner, const int* neighbour,
                                 const float* diag, const float* upper, const float* lower,
                                 float* x, const float* b, float* r, float* rhat,
                                 float* p, float* v, float* s, float* t,
                                 int maxIter, float tol, float relTol, float* stats)
{
    __shared__ float sm[256];
    const int tid = threadIdx.x, nt = blockDim.x;
    ldu_spmv(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower, x, v);
    float dd = 0.0f;
    for (int i = tid; i < n; i += nt) { r[i] = b[i] - v[i]; rhat[i] = r[i]; dd += r[i] * r[i]; }
    const float r0 = sqrtf(block_sum(dd, sm));
    const float thr = fmaxf(tol, relTol * r0);
    float rnorm = r0;
    int done = 0;
    int ok = (r0 <= thr) ? 1 : 0;
    float rho = 1.0f, alpha = 1.0f, omega = 1.0f;
    for (int it = 1; it <= maxIter && !ok; ++it) {
        float d1 = 0.0f;
        for (int i = tid; i < n; i += nt) d1 += rhat[i] * r[i];
        const float rhoNew = block_sum(d1, sm);
        if (!(fabsf(rhoNew) > 1e-30f)) break;
        if (it == 1) {
            for (int i = tid; i < n; i += nt) p[i] = r[i];
        } else {
            if (!(fabsf(omega) > 1e-30f)) break;
            const float beta = (rhoNew / rho) * (alpha / omega);
            for (int i = tid; i < n; i += nt) p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }
        __syncthreads();
        ldu_spmv(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower, p, v);
        float d2 = 0.0f;
        for (int i = tid; i < n; i += nt) d2 += rhat[i] * v[i];
        const float den = block_sum(d2, sm);
        if (!(fabsf(den) > 1e-30f)) break;
        alpha = rhoNew / den;
        float ds = 0.0f;
        for (int i = tid; i < n; i += nt) { s[i] = r[i] - alpha * v[i]; ds += s[i] * s[i]; }
        __syncthreads();
        const float sn = sqrtf(block_sum(ds, sm));
        if (sn <= thr) {
            for (int i = tid; i < n; i += nt) { x[i] += alpha * p[i]; r[i] = s[i]; }
            __syncthreads();
            rnorm = sn; done = it; ok = 1;
            break;
        }
        ldu_spmv(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower, s, t);
        float dt2 = 0.0f, dts = 0.0f;
        for (int i = tid; i < n; i += nt) { dt2 += t[i] * t[i]; dts += t[i] * s[i]; }
        const float t2 = block_sum(dt2, sm);
        const float ts = block_sum(dts, sm);
        if (!(t2 > 1e-30f)) break;
        omega = ts / t2;
        float dr = 0.0f;
        for (int i = tid; i < n; i += nt) {
            x[i] += alpha * p[i] + omega * s[i];
            r[i] = s[i] - omega * t[i];
            dr += r[i] * r[i];
        }
        __syncthreads();
        rnorm = sqrtf(block_sum(dr, sm));
        done = it;
        if (rnorm <= thr) { ok = 1; break; }
        rho = rhoNew;
    }
    if (tid == 0) {
        stats[0] = (float)done; stats[1] = r0; stats[2] = rnorm; stats[3] = (float)ok;
    }
}

void launch_bicgstab_block(int n, int nInt, const int* cfStart, const int* cfFaces, const int* owner, const int* neighbour,
                           const float* diag, const float* upper, const float* lower,
                           float* x, const float* b, float* r, float* rhat, float* p, float* v,
                           float* s, float* t, int maxIter, float tol, float relTol, float* stats)
{
    k_bicgstab_block<<<1, 256>>>(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower,
                                 x, b, r, rhat, p, v, s, t, maxIter, tol, relTol, stats);
}

// smoothing kernel: f = f + c*(area-weighted neighbour average - f), zero-gradient at boundaries
__global__ void k_smooth_scalar(GpuGeom G, const float* in, float* out, float c)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    float sw = 0.0f, sv = 0.0f;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int fi = G.cfFaces[idx];
        if (G.mask[fi] == 0.0f) continue;
        const float ms = G.magSf[fi];
        float v;
        if (fi < G.nIntFaces) {
            const int o = G.owner[fi], n = G.neighbour[fi];
            v = in[(o == P) ? n : o];
        } else {
            v = in[P];
        }
        sw += ms; sv += ms * v;
    }
    const float avg = sw > 0.0f ? sv / sw : in[P];
    out[P] = in[P] + c * (avg - in[P]);
}
void launch_smooth_field(const GpuGeom& G, float* f, float* tmp, long long n, int iters, float c)
{
    for (int it = 0; it < iters; ++it) {
        k_smooth_scalar<<<gridFor(n), kBlock>>>(G, f, tmp, c);
        k_copy<<<gridFor(n), kBlock>>>(tmp, f, n);
    }
}

// DST lambda advection + source transport (spec A3):
//   d(lam)/dt + div(phi*lam) = rbCoeff*(1-lam)*exp(-sr/srRB) - lamA*sr^lamM*lam   (paste region alpha>0.9)
__global__ void k_lambda_transport(GpuGeom G, const float* lam, const float* alpha, const float* phi,
                                   const float* gradU, RheoParams rp, float dt, float* lamNew)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    float sr = 0.0f, S2 = 0.0f;
    gradU_strain(gradU, G.nCells, P, sr, S2);
    const float srSafe = fmaxf(sr, rp.srMin);
    float div = 0.0f;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int fi = G.cfFaces[idx];
        if (G.mask[fi] == 0.0f) continue;
        if (fi < G.nIntFaces) {
            const int o = G.owner[fi], n = G.neighbour[fi];
            const bool isOwn = (o == P);
            const float F = phi[fi];
            const float lUp = (F >= 0.0f) ? lam[o] : lam[n];
            const float Ff = F * lUp;
            div += isOwn ? Ff : -Ff;
        } else {
            div += phi[fi] * lam[P];
        }
    }
    float l = lam[P] - dt * div / fmaxf(G.V[P], 1e-30f);
    if (alpha[P] > 0.9f) {
        const float S = rp.rbCoeff * (1.0f - l) * expf(-srSafe / fmaxf(rp.srRB, 1e-30f))
                      - rp.lamA * powf(srSafe, rp.lamM) * l;
        l += dt * S;
    }
    lamNew[P] = clamp01(l);
}
void launch_lambda_transport(const GpuGeom& G, const float* lam, const float* alpha, const float* phi,
                             const float* gradU, RheoParams rp, float dt, float* lamNew)
{
    k_lambda_transport<<<gridFor(G.nCells), kBlock>>>(G, lam, alpha, phi, gradU, rp, dt, lamNew);
}

__global__ void k_minmax(const float* f, long long n, float* out2)
{
    __shared__ float smin[256], smax[256];
    const int tid = threadIdx.x;
    float vmin = 1e300f, vmax = -1e300f;
    for (long long i = tid; i < n; i += blockDim.x) {
        const float v = f[i];
        vmin = fminf(vmin, v); vmax = fmaxf(vmax, v);
    }
    smin[tid] = vmin; smax[tid] = vmax;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) { smin[tid] = fminf(smin[tid], smin[tid + off]); smax[tid] = fmaxf(smax[tid], smax[tid + off]); }
        __syncthreads();
    }
    if (tid == 0) { out2[0] = smin[0]; out2[1] = smax[0]; }
}
void launch_minmax(const float* f, long long n, float* out2) { k_minmax<<<1, 256>>>(f, n, out2); }

__global__ void k_pressure_scale_cells(GpuGeom G, const float* D, const float* diag, const float* rhs,
                                       const float* x, float* diagS, float* rhsS, float* y0)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const float d = D[P];
    diagS[P] = (d > 0.0f) ? diag[P] / (d * d) : 1.0f;
    rhsS[P] = (d > 0.0f) ? rhs[P] / d : 0.0f;
    y0[P] = d * x[P];
}
__global__ void k_pressure_scale_faces(GpuGeom G, const float* D, const float* aface, float* afaceS)
{
    const int fi = blockIdx.x * blockDim.x + threadIdx.x;
    if (fi >= G.nIntFaces) return;
    const float do_ = D[G.owner[fi]], dn = D[G.neighbour[fi]];
    afaceS[fi] = (do_ > 0.0f && dn > 0.0f) ? aface[fi] / (do_ * dn) : 0.0f;
}
__global__ void k_pressure_unscale(const float* D, const float* y, float* x, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float d = D[i]; x[i] = (d > 0.0f) ? y[i] / d : x[i]; }
}
void launch_pressure_scale(const GpuGeom& G, const float* D, const float* diag, const float* aface, const float* rhs,
                           const float* x, float* diagS, float* afaceS, float* rhsS, float* y0)
{
    k_pressure_scale_cells<<<gridFor(G.nCells), kBlock>>>(G, D, diag, rhs, x, diagS, rhsS, y0);
    k_pressure_scale_faces<<<gridFor(G.nIntFaces), kBlock>>>(G, D, aface, afaceS);
}
void launch_pressure_unscale(const float* D, const float* y, float* x, long long n)
{
    k_pressure_unscale<<<gridFor(n), kBlock>>>(D, y, x, n);
}

// SSOR preconditioner (sequential on thread 0; used inside the single-block PCG)
__device__ inline void ssor_precond(int n, int nInt, const int* cfStart, const int* cfFaces,
                                    const int* owner, const int* neighbour,
                                    const float* diag, const float* upper, const float* lower,
                                    const float* r, float* w, float* z, float omega)
{
    for (int i = 0; i < n; ++i) {
        float s = 0.0f;
        for (int idx = cfStart[i]; idx < cfStart[i + 1]; ++idx) {
            const int f = cfFaces[idx];
            if (f >= nInt) continue;
            const int o = owner[f], nb = neighbour[f];
            const int j = (o == i) ? nb : o;
            if (j >= i) continue;
            const float aface = (o == i) ? -upper[f] : -lower[f];
            s += aface * w[j];
        }
        w[i] = (r[i] + omega * s) / diag[i];
    }
    const float c = omega * (2.0f - omega);
    for (int i = n - 1; i >= 0; --i) {
        float s = 0.0f;
        for (int idx = cfStart[i]; idx < cfStart[i + 1]; ++idx) {
            const int f = cfFaces[idx];
            if (f >= nInt) continue;
            const int o = owner[f], nb = neighbour[f];
            const int j = (o == i) ? nb : o;
            if (j <= i) continue;
            const float aface = (o == i) ? -upper[f] : -lower[f];
            s += aface * z[j];
        }
        z[i] = c * w[i] + omega * s / diag[i];
    }
}
__global__ void k_pcg_ssor_block(int n, int nInt, const int* cfStart, const int* cfFaces,
                                 const int* owner, const int* neighbour,
                                 const float* diag, const float* upper, const float* lower,
                                 float* x, const float* b, float* r, float* z, float* p, float* v, float* w,
                                 int maxIter, float tol, float relTol, float omega, float* stats)
{
    __shared__ float sm[256];
    const int tid = threadIdx.x, nt = blockDim.x;
    ldu_spmv(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower, x, v);
    float d = 0.0f;
    for (int i = tid; i < n; i += nt) { r[i] = b[i] - v[i]; d += r[i] * r[i]; }
    const float r0 = sqrtf(block_sum(d, sm));
    const float thr = fmaxf(tol, relTol * r0);
    float rnorm = r0;
    int done = 0;
    int ok = (r0 <= thr) ? 1 : 0;
    float rz = 0.0f;
    if (!ok) {
        if (tid == 0) ssor_precond(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower, r, w, z, omega);
        __syncthreads();
        for (int i = tid; i < n; i += nt) p[i] = z[i];
        __syncthreads();
        float dd = 0.0f;
        for (int i = tid; i < n; i += nt) dd += r[i] * z[i];
        rz = block_sum(dd, sm);
    }
    for (int it = 1; it <= maxIter && !ok; ++it) {
        ldu_spmv(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower, p, v);
        float dd = 0.0f;
        for (int i = tid; i < n; i += nt) dd += p[i] * v[i];
        const float pAp = block_sum(dd, sm);
        if (!(pAp > 0.0f) || !(rz > 0.0f)) break;
        const float alpha = rz / pAp;
        float rn2 = 0.0f;
        for (int i = tid; i < n; i += nt) { x[i] += alpha * p[i]; r[i] -= alpha * v[i]; rn2 += r[i] * r[i]; }
        __syncthreads();
        rnorm = sqrtf(block_sum(rn2, sm));
        done = it;
        if (rnorm <= thr) { ok = 1; break; }
        if (tid == 0) ssor_precond(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower, r, w, z, omega);
        __syncthreads();
        float d3 = 0.0f;
        for (int i = tid; i < n; i += nt) d3 += r[i] * z[i];
        const float rzn = block_sum(d3, sm);
        const float beta = rzn / rz;
        for (int i = tid; i < n; i += nt) p[i] = z[i] + beta * p[i];
        __syncthreads();
        rz = rzn;
    }
    if (tid == 0) { stats[0] = (float)done; stats[1] = r0; stats[2] = rnorm; stats[3] = (float)ok; }
}
void launch_pcg_ssor_block(int n, int nInt, const int* cfStart, const int* cfFaces, const int* owner, const int* neighbour,
                           const float* diag, const float* upper, const float* lower,
                           float* x, const float* b, float* r, float* z, float* p, float* v, float* w,
                           int maxIter, float tol, float relTol, float omega, float* stats)
{
    k_pcg_ssor_block<<<1, 256>>>(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower,
                                 x, b, r, z, p, v, w, maxIter, tol, relTol, omega, stats);
}

// multicolour (symmetric) Gauss-Seidel preconditioner, parallel within each colour
__device__ inline void sgs_precond(int n, int nInt, const int* cfStart, const int* cfFaces,
                                   const int* owner, const int* neighbour,
                                   const float* diag, const float* upper, const float* lower,
                                   const int* colorStart, const int* colorCells, int nColors,
                                   const float* r, float* z, int doZero)
{
    const int tid = threadIdx.x, nt = blockDim.x;
    if (doZero) {
        for (int i = tid; i < n; i += nt) z[i] = 0.0f;
        __syncthreads();
    }
    for (int c = 0; c < nColors; ++c) {
        for (int idx = colorStart[c] + tid; idx < colorStart[c + 1]; idx += nt) {
            const int i = colorCells[idx];
            float s = 0.0f;
            for (int e = cfStart[i]; e < cfStart[i + 1]; ++e) {
                const int f = cfFaces[e];
                if (f >= nInt) continue;
                const int o = owner[f], nb = neighbour[f];
                const int j = (o == i) ? nb : o;
                s += ((o == i) ? upper[f] : lower[f]) * z[j];
            }
            z[i] = (r[i] - s) / diag[i];
        }
        __syncthreads();
    }
    for (int c = nColors - 1; c >= 0; --c) {
        for (int idx = colorStart[c] + tid; idx < colorStart[c + 1]; idx += nt) {
            const int i = colorCells[idx];
            float s = 0.0f;
            for (int e = cfStart[i]; e < cfStart[i + 1]; ++e) {
                const int f = cfFaces[e];
                if (f >= nInt) continue;
                const int o = owner[f], nb = neighbour[f];
                const int j = (o == i) ? nb : o;
                s += ((o == i) ? upper[f] : lower[f]) * z[j];
            }
            z[i] = (r[i] - s) / diag[i];
        }
        __syncthreads();
    }
}

__global__ void k_pcg_sgs_block(int n, int nInt, const int* cfStart, const int* cfFaces,
                                const int* owner, const int* neighbour,
                                const float* diag, const float* upper, const float* lower,
                                float* x, const float* b, float* r, float* z, float* p, float* v,
                                const int* colorStart, const int* colorCells, int nColors,
                                int maxIter, float tol, float relTol, int sgsSweeps, float* stats)
{
    __shared__ float sm[1024];
    const int tid = threadIdx.x, nt = blockDim.x;
    ldu_spmv(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower, x, v);
    float d = 0.0f;
    for (int i = tid; i < n; i += nt) { r[i] = b[i] - v[i]; d += r[i] * r[i]; }
    const float r0 = sqrtf(block_sum(d, sm));
    const float thr = fmaxf(tol, relTol * r0);
    float rnorm = r0;
    int done = 0;
    int ok = (r0 <= thr) ? 1 : 0;
    float rz = 0.0f;
    if (!ok) {
        for (int q = 0; q < sgsSweeps; ++q)
            sgs_precond(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower,
                        colorStart, colorCells, nColors, r, z, (q == 0) ? 1 : 0);
        for (int i = tid; i < n; i += nt) p[i] = z[i];
        __syncthreads();
        float dd = 0.0f;
        for (int i = tid; i < n; i += nt) dd += r[i] * z[i];
        rz = block_sum(dd, sm);
    }
    for (int it = 1; it <= maxIter && !ok; ++it) {
        ldu_spmv(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower, p, v);
        float dd = 0.0f;
        for (int i = tid; i < n; i += nt) dd += p[i] * v[i];
        const float pAp = block_sum(dd, sm);
        if (!(pAp > 0.0f) || !(rz > 0.0f)) break;
        const float alpha = rz / pAp;
        float rn2 = 0.0f;
        for (int i = tid; i < n; i += nt) { x[i] += alpha * p[i]; r[i] -= alpha * v[i]; rn2 += r[i] * r[i]; }
        __syncthreads();
        rnorm = sqrtf(block_sum(rn2, sm));
        done = it;
        if (rnorm <= thr) { ok = 1; break; }
        for (int q = 0; q < sgsSweeps; ++q)
            sgs_precond(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower,
                        colorStart, colorCells, nColors, r, z, (q == 0) ? 1 : 0);
        float d3 = 0.0f;
        for (int i = tid; i < n; i += nt) d3 += r[i] * z[i];
        const float rzn = block_sum(d3, sm);
        const float beta = rzn / rz;
        for (int i = tid; i < n; i += nt) p[i] = z[i] + beta * p[i];
        __syncthreads();
        rz = rzn;
    }
    if (tid == 0) { stats[0] = (float)done; stats[1] = r0; stats[2] = rnorm; stats[3] = (float)ok; }
}
void launch_pcg_sgs_block(int n, int nInt, const int* cfStart, const int* cfFaces, const int* owner, const int* neighbour,
                          const float* diag, const float* upper, const float* lower,
                          float* x, const float* b, float* r, float* z, float* p, float* v,
                          const int* colorStart, const int* colorCells, int nColors,
                          int maxIter, float tol, float relTol, int sgsSweeps, float* stats)
{
    k_pcg_sgs_block<<<1, 1024>>>(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower,
                                x, b, r, z, p, v, colorStart, colorCells, nColors, maxIter, tol, relTol, sgsSweeps, stats);
}

// non-orthogonal corrected face quantities
__global__ void k_phi_p_nc(GpuGeom G, const float* p, const float* pB, const int* bcP,
                           const float* gradP, float* phiP)
{
    const int fi = blockIdx.x * blockDim.x + threadIdx.x;
    if (fi >= G.nFaces) return;
    if (G.mask[fi] == 0.0f) { phiP[fi] = 0.0f; return; }
    if (fi < G.nIntFaces) {
        const int o = G.owner[fi], n = G.neighbour[fi];
        const float w = G.w[fi];
        const int nc = G.nCells;
        const float gx = w * gradP[0 * nc + o] + (1.0f - w) * gradP[0 * nc + n];
        const float gy = w * gradP[1 * nc + o] + (1.0f - w) * gradP[1 * nc + n];
        const float gz = w * gradP[2 * nc + o] + (1.0f - w) * gradP[2 * nc + n];
        phiP[fi] = (p[n] - p[o]) * G.delta[fi] * G.magSf[fi]
                 + G.Kx[fi] * gx + G.Ky[fi] * gy + G.Kz[fi] * gz;
    } else {
        const int bf = fi - G.nIntFaces;
        if (bcP[bf] == VP_FIXED) {
            const int o = G.owner[fi];
            phiP[fi] = (pB[bf] - p[o]) * G.delta[fi] * G.magSf[fi];
        } else phiP[fi] = 0.0f;
    }
}
void launch_phi_p_nc(const GpuGeom& G, const float* p, const float* pB, const int* bcP,
                     const float* gradP, float* phiP)
{
    k_phi_p_nc<<<gridFor(G.nFaces), kBlock>>>(G, p, pB, bcP, gradP, phiP);
}

__global__ void k_phi_force_nc(GpuGeom G, const float* K, const float* alpha, const float* rho,
                               const float* gradAlpha, const float* gradRho,
                               float gx, float gy, float gz, float sigma, float sigCut, float* phiF)
{
    const int fi = blockIdx.x * blockDim.x + threadIdx.x;
    if (fi >= G.nFaces) return;
    if (fi >= G.nIntFaces || G.mask[fi] == 0.0f) { phiF[fi] = 0.0f; return; }
    const int o = G.owner[fi], n = G.neighbour[fi];
    const float w = G.w[fi];
    const int nc = G.nCells;
    const float Kf = w * K[o] + (1.0f - w) * K[n];
    const float d = G.delta[fi];
    const float ms = G.magSf[fi];
    const float gaX = w * gradAlpha[0 * nc + o] + (1.0f - w) * gradAlpha[0 * nc + n];
    const float gaY = w * gradAlpha[1 * nc + o] + (1.0f - w) * gradAlpha[1 * nc + n];
    const float gaZ = w * gradAlpha[2 * nc + o] + (1.0f - w) * gradAlpha[2 * nc + n];
    const float grX = w * gradRho[0 * nc + o] + (1.0f - w) * gradRho[0 * nc + n];
    const float grY = w * gradRho[1 * nc + o] + (1.0f - w) * gradRho[1 * nc + n];
    const float grZ = w * gradRho[2 * nc + o] + (1.0f - w) * gradRho[2 * nc + n];
    const float snA = (alpha[n] - alpha[o]) * d * ms + G.Kx[fi] * gaX + G.Ky[fi] * gaY + G.Kz[fi] * gaZ;
    const float snR = (rho[n] - rho[o]) * d * ms + G.Kx[fi] * grX + G.Ky[fi] * grY + G.Kz[fi] * grZ;
    const float gh = gx * G.Cfx[fi] + gy * G.Cfy[fi] + gz * G.Cfz[fi];
    const float aF = w * alpha[o] + (1.0f - w) * alpha[n];
    const float sigW = (sigCut > 0.0f && aF < sigCut) ? 0.0f : 1.0f;
    phiF[fi] = sigW * sigma * Kf * snA - gh * snR;
}
void launch_phi_force_nc(const GpuGeom& G, const float* K, const float* alpha, const float* rho,
                         const float* gradAlpha, const float* gradRho,
                         float gx, float gy, float gz, float sigma, float sigCut, float* phiF)
{
    k_phi_force_nc<<<gridFor(G.nFaces), kBlock>>>(G, K, alpha, rho, gradAlpha, gradRho, gx, gy, gz, sigma, sigCut, phiF);
}

__global__ void k_phi_nonorth(GpuGeom G, const float* rAUf, const float* gradP, float* phiN)
{
    const int fi = blockIdx.x * blockDim.x + threadIdx.x;
    if (fi >= G.nFaces) return;
    if (fi >= G.nIntFaces || G.mask[fi] == 0.0f) { phiN[fi] = 0.0f; return; }
    const int o = G.owner[fi], n = G.neighbour[fi];
    const float w = G.w[fi];
    const int nc = G.nCells;
    const float gx = w * gradP[0 * nc + o] + (1.0f - w) * gradP[0 * nc + n];
    const float gy = w * gradP[1 * nc + o] + (1.0f - w) * gradP[1 * nc + n];
    const float gz = w * gradP[2 * nc + o] + (1.0f - w) * gradP[2 * nc + n];
    phiN[fi] = rAUf[fi] * (G.Kx[fi] * gx + G.Ky[fi] * gy + G.Kz[fi] * gz);
}
void launch_phi_nonorth(const GpuGeom& G, const float* rAUf, const float* gradP, float* phiN)
{
    k_phi_nonorth<<<gridFor(G.nFaces), kBlock>>>(G, rAUf, gradP, phiN);
}

__global__ void k_bicgstab_sgs_block(int n, int nInt, const int* cfStart, const int* cfFaces,
                                     const int* owner, const int* neighbour,
                                     const float* diag, const float* upper, const float* lower,
                                     float* x, const float* b, float* r, float* rhat,
                                     float* p, float* v, float* s, float* t, float* phat, float* shat,
                                     const int* colorStart, const int* colorCells, int nColors,
                                     int maxIter, float tol, float relTol, float* stats)
{
    __shared__ float sm[1024];
    const int tid = threadIdx.x, nt = blockDim.x;
    ldu_spmv(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower, x, v);
    float dd = 0.0f;
    for (int i = tid; i < n; i += nt) { r[i] = b[i] - v[i]; rhat[i] = r[i]; dd += r[i] * r[i]; }
    const float r0 = sqrtf(block_sum(dd, sm));
    const float thr = fmaxf(tol, relTol * r0);
    float rnorm = r0;
    int done = 0;
    int ok = (r0 <= thr) ? 1 : 0;
    float rho = 1.0f, alpha = 1.0f, omega = 1.0f;
    for (int it = 1; it <= maxIter && !ok; ++it) {
        float d1 = 0.0f;
        for (int i = tid; i < n; i += nt) d1 += rhat[i] * r[i];
        const float rhoNew = block_sum(d1, sm);
        if (!(fabsf(rhoNew) > 1e-30f)) break;
        if (it == 1) {
            for (int i = tid; i < n; i += nt) p[i] = r[i];
        } else {
            if (!(fabsf(omega) > 1e-30f)) break;
            const float beta = (rhoNew / rho) * (alpha / omega);
            for (int i = tid; i < n; i += nt) p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }
        __syncthreads();
        sgs_precond(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower,
                    colorStart, colorCells, nColors, p, phat, 1);
        ldu_spmv(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower, phat, v);
        float d2 = 0.0f;
        for (int i = tid; i < n; i += nt) d2 += rhat[i] * v[i];
        const float den = block_sum(d2, sm);
        if (!(fabsf(den) > 1e-30f)) break;
        alpha = rhoNew / den;
        float ds = 0.0f;
        for (int i = tid; i < n; i += nt) { s[i] = r[i] - alpha * v[i]; ds += s[i] * s[i]; }
        __syncthreads();
        const float sn = sqrtf(block_sum(ds, sm));
        if (sn <= thr) {
            for (int i = tid; i < n; i += nt) { x[i] += alpha * phat[i]; r[i] = s[i]; }
            __syncthreads();
            rnorm = sn; done = it; ok = 1;
            break;
        }
        sgs_precond(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower,
                    colorStart, colorCells, nColors, s, shat, 1);
        ldu_spmv(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower, shat, t);
        float dt2 = 0.0f, dts = 0.0f;
        for (int i = tid; i < n; i += nt) { dt2 += t[i] * t[i]; dts += t[i] * s[i]; }
        const float t2 = block_sum(dt2, sm);
        const float ts = block_sum(dts, sm);
        if (!(t2 > 1e-30f)) break;
        omega = ts / t2;
        float dr = 0.0f;
        for (int i = tid; i < n; i += nt) {
            x[i] += alpha * phat[i] + omega * shat[i];
            r[i] = s[i] - omega * t[i];
            dr += r[i] * r[i];
        }
        __syncthreads();
        rnorm = sqrtf(block_sum(dr, sm));
        done = it;
        if (rnorm <= thr) { ok = 1; break; }
        rho = rhoNew;
    }
    if (tid == 0) { stats[0] = (float)done; stats[1] = r0; stats[2] = rnorm; stats[3] = (float)ok; }
}
void launch_bicgstab_sgs_block(int n, int nInt, const int* cfStart, const int* cfFaces, const int* owner, const int* neighbour,
                               const float* diag, const float* upper, const float* lower,
                               float* x, const float* b, float* r, float* rhat, float* p, float* v,
                               float* s, float* t, float* phat, float* shat,
                               const int* colorStart, const int* colorCells, int nColors,
                               int maxIter, float tol, float relTol, float* stats)
{
    k_bicgstab_sgs_block<<<1, 1024>>>(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower,
                                     x, b, r, rhat, p, v, s, t, phat, shat, colorStart, colorCells, nColors,
                                     maxIter, tol, relTol, stats);
}

__global__ void k_ddtcorr(GpuGeom G, const float* rho, const float* diag,
                          const float* Uox, const float* Uoy, const float* Uoz,
                          const float* Ubx, const float* Uby, const float* Ubz, const int* bcU,
                          const float* phiOld, float dt, float* out)
{
    const int fi = blockIdx.x * blockDim.x + threadIdx.x;
    if (fi >= G.nFaces) return;
    if (fi >= G.nIntFaces || G.mask[fi] == 0.0f) { out[fi] = 0.0f; return; }
    const int o = G.owner[fi], n = G.neighbour[fi];
    const float w = G.w[fi];
    const float ux = w * Uox[o] + (1.0f - w) * Uox[n];
    const float uy = w * Uoy[o] + (1.0f - w) * Uoy[n];
    const float uz = w * Uoz[o] + (1.0f - w) * Uoz[n];
    const float fluxU = ux * G.Sfx[fi] + uy * G.Sfy[fi] + uz * G.Sfz[fi];
    const float phiC = phiOld[fi] - fluxU;
    const float coeff = 1.0f - fminf(fabsf(phiC) / (fabsf(phiOld[fi]) + 1e-30f), 1.0f);
    const float rAUo = G.V[o] / fmaxf(diag[o], 1e-30f);
    const float rAUn = G.V[n] / fmaxf(diag[n], 1e-30f);
    const float rhoRAU = w * rho[o] * rAUo + (1.0f - w) * rho[n] * rAUn;
    out[fi] = rhoRAU * coeff * (1.0f / dt) * phiC;
}
void launch_ddtcorr(const GpuGeom& G, const float* rho, const float* diag,
                    const float* Uox, const float* Uoy, const float* Uoz,
                    const float* Ubx, const float* Uby, const float* Ubz, const int* bcU,
                    const float* phiOld, float dt, float* out)
{
    (void)Ubx; (void)Uby; (void)Ubz; (void)bcU;
    k_ddtcorr<<<gridFor(G.nFaces), kBlock>>>(G, rho, diag, Uox, Uoy, Uoz, Ubx, Uby, Ubz, bcU, phiOld, dt, out);
}

__global__ void k_momentum_transpose(GpuGeom G, const float* mu, const float* muB, const float* gradU,
                                     float* rhsX, float* rhsY, float* rhsZ)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const int nc = G.nCells;
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int fi = G.cfFaces[idx];
        if (G.mask[fi] == 0.0f) continue;
        float muF, sgn;
        float g[9];
        if (fi < G.nIntFaces) {
            const int o = G.owner[fi], n = G.neighbour[fi];
            const bool isOwn = (o == P);
            const float w = G.w[fi];
            muF = w * mu[o] + (1.0f - w) * mu[n];
            sgn = isOwn ? 1.0f : -1.0f;
            for (int c = 0; c < 9; ++c) g[c] = w * gradU[c * nc + o] + (1.0f - w) * gradU[c * nc + n];
        } else {
            muF = muB[fi - G.nIntFaces];
            sgn = 1.0f;
            for (int c = 0; c < 9; ++c) g[c] = gradU[c * nc + P];
        }
        const float Sx = sgn * G.Sfx[fi], Sy = sgn * G.Sfy[fi], Sz = sgn * G.Sfz[fi];
        // F = mu * T(gradU) . Sf ; T_ij = dU_j/dx_i  (layout g[comp*3+dir])
        fx += muF * (g[0] * Sx + g[3] * Sy + g[6] * Sz);
        fy += muF * (g[1] * Sx + g[4] * Sy + g[7] * Sz);
        fz += muF * (g[2] * Sx + g[5] * Sy + g[8] * Sz);
    }
    rhsX[P] += fx; rhsY[P] += fy; rhsZ[P] += fz;
}
void launch_momentum_transpose(const GpuGeom& G, const float* mu, const float* muB, const float* gradU,
                               float* rhsX, float* rhsY, float* rhsZ)
{
    k_momentum_transpose<<<gridFor(G.nCells), kBlock>>>(G, mu, muB, gradU, rhsX, rhsY, rhsZ);
}

// ---------------------------------------------------------------------------
// multi-block SGS-PCG using a spin barrier (all blocks must be co-resident)
// ---------------------------------------------------------------------------
__device__ inline void gbarrier(int* gbar, int nb)
{
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const int gen = atomicAdd(&gbar[1], 0);
        const int old = atomicAdd(&gbar[0], 1);
        if (old == nb - 1) {
            gbar[0] = 0;
            __threadfence();
            atomicAdd(&gbar[1], 1);
        } else {
            while (atomicAdd(&gbar[1], 0) == gen) { }
        }
    }
    __syncthreads();
}

__device__ inline float gred_add(float v, float* sm, float* slot, int* gbar, int nb)
{
    const int tid = threadIdx.x;
    sm[tid] = v;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) sm[tid] += sm[tid + off];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(slot, sm[0]);
    gbarrier(gbar, nb);
    const float r = *((volatile float*)slot);
    gbarrier(gbar, nb);
    if (blockIdx.x == 0 && tid == 0) *((volatile float*)slot) = 0.0f;
    gbarrier(gbar, nb);
    return r;
}

__device__ inline void sgs_grid(int n, int nInt, const int* cfStart, const int* cfFaces,
                                const int* owner, const int* neighbour,
                                const float* diag, const float* upper, const float* lower,
                                const int* colorStart, const int* colorCells, int nColors,
                                const float* r, float* z, int* gbar, int nb, int doZero)
{
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int gs = nb * blockDim.x;
    if (doZero) {
        for (int i = gid; i < n; i += gs) z[i] = 0.0f;
        gbarrier(gbar, nb);
    }
    for (int c = 0; c < nColors; ++c) {
        for (int idx = colorStart[c] + gid; idx < colorStart[c + 1]; idx += gs) {
            const int i = colorCells[idx];
            float s = 0.0f;
            for (int e = cfStart[i]; e < cfStart[i + 1]; ++e) {
                const int f = cfFaces[e];
                if (f >= nInt) continue;
                const int o = owner[f], nbk = neighbour[f];
                const int j = (o == i) ? nbk : o;
                s += ((o == i) ? upper[f] : lower[f]) * z[j];
            }
            z[i] = (r[i] - s) / diag[i];
        }
        gbarrier(gbar, nb);
    }
    for (int c = nColors - 1; c >= 0; --c) {
        for (int idx = colorStart[c] + gid; idx < colorStart[c + 1]; idx += gs) {
            const int i = colorCells[idx];
            float s = 0.0f;
            for (int e = cfStart[i]; e < cfStart[i + 1]; ++e) {
                const int f = cfFaces[e];
                if (f >= nInt) continue;
                const int o = owner[f], nbk = neighbour[f];
                const int j = (o == i) ? nbk : o;
                s += ((o == i) ? upper[f] : lower[f]) * z[j];
            }
            z[i] = (r[i] - s) / diag[i];
        }
        gbarrier(gbar, nb);
    }
}

__global__ void k_pcg_sgs_grid(int n, int nInt, const int* cfStart, const int* cfFaces,
                               const int* owner, const int* neighbour,
                               const float* diag, const float* upper, const float* lower,
                               float* x, const float* b, float* r, float* z, float* p, float* v,
                               const int* colorStart, const int* colorCells, int nColors,
                               int maxIter, float tol, float relTol, int sgsSweeps, float* gscal, int* gbar, int nb, int* stats)
{
    __shared__ float sm[1024];
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int gs = nb * blockDim.x;
    // v = A x
    for (int i = gid; i < n; i += gs) {
        float s = diag[i] * x[i];
        for (int e = cfStart[i]; e < cfStart[i + 1]; ++e) {
            const int f = cfFaces[e];
            if (f >= nInt) continue;
            const int o = owner[f], nbk = neighbour[f];
            const int j = (o == i) ? nbk : o;
            s += ((o == i) ? upper[f] : lower[f]) * x[j];
        }
        v[i] = s;
    }
    gbarrier(gbar, nb);
    float d = 0.0f;
    for (int i = gid; i < n; i += gs) { r[i] = b[i] - v[i]; d += r[i] * r[i]; }
    const float rn0 = gred_add(d, sm, gscal + 0, gbar, nb);
    const float r0 = sqrtf(rn0);
    const float thr = fmaxf(tol, relTol * r0);
    int done = 0;
    int ok = (r0 <= thr) ? 1 : 0;
    float rz = 0.0f;
    if (!ok) {
        for (int q = 0; q < sgsSweeps; ++q)
            sgs_grid(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower,
                     colorStart, colorCells, nColors, r, z, gbar, nb, (q == 0) ? 1 : 0);
        for (int i = gid; i < n; i += gs) p[i] = z[i];
        gbarrier(gbar, nb);
        float dd = 0.0f;
        for (int i = gid; i < n; i += gs) dd += r[i] * z[i];
        rz = gred_add(dd, sm, gscal + 1, gbar, nb);
    }
    float rnorm = r0;
    for (int it = 1; it <= maxIter && !ok; ++it) {
        for (int i = gid; i < n; i += gs) {
            float s = diag[i] * p[i];
            for (int e = cfStart[i]; e < cfStart[i + 1]; ++e) {
                const int f = cfFaces[e];
                if (f >= nInt) continue;
                const int o = owner[f], nbk = neighbour[f];
                const int j = (o == i) ? nbk : o;
                s += ((o == i) ? upper[f] : lower[f]) * p[j];
            }
            v[i] = s;
        }
        gbarrier(gbar, nb);
        float dd = 0.0f;
        for (int i = gid; i < n; i += gs) dd += p[i] * v[i];
        const float pAp = gred_add(dd, sm, gscal + 2, gbar, nb);
        if (!(pAp > 0.0f) || !(rz > 0.0f)) break;
        const float alpha = rz / pAp;
        float rn2 = 0.0f;
        for (int i = gid; i < n; i += gs) { x[i] += alpha * p[i]; r[i] -= alpha * v[i]; rn2 += r[i] * r[i]; }
        gbarrier(gbar, nb);
        const float rn = gred_add(rn2, sm, gscal + 0, gbar, nb);
        rnorm = sqrtf(rn);
        done = it;
        if (rnorm <= thr) { ok = 1; break; }
        for (int q = 0; q < sgsSweeps; ++q)
            sgs_grid(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower,
                     colorStart, colorCells, nColors, r, z, gbar, nb, (q == 0) ? 1 : 0);
        float d3 = 0.0f;
        for (int i = gid; i < n; i += gs) d3 += r[i] * z[i];
        const float rzn = gred_add(d3, sm, gscal + 1, gbar, nb);
        const float beta = rzn / rz;
        for (int i = gid; i < n; i += gs) p[i] = z[i] + beta * p[i];
        gbarrier(gbar, nb);
        rz = rzn;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        stats[0] = done; stats[1] = (int)(r0 * 1e6f); // placeholder unused
        stats[2] = 0;
    }
    // write float stats through the int buffer reinterpretation is avoided: caller reads gscal? keep simple:
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *((float*)(stats + 4)) = (float)done;
        *((float*)(stats + 5)) = r0;
        *((float*)(stats + 6)) = rnorm;
        *((float*)(stats + 7)) = (float)ok;
    }
}
void launch_pcg_sgs_grid(int n, int nInt, const int* cfStart, const int* cfFaces, const int* owner, const int* neighbour,
                         const float* diag, const float* upper, const float* lower,
                         float* x, const float* b, float* r, float* z, float* p, float* v,
                         const int* colorStart, const int* colorCells, int nColors,
                         int maxIter, float tol, float relTol, int sgsSweeps, float* gscal, int* gbar, int nBlocks, int* stats)
{
    k_pcg_sgs_grid<<<nBlocks, 256>>>(n, nInt, cfStart, cfFaces, owner, neighbour, diag, upper, lower,
                                     x, b, r, z, p, v, colorStart, colorCells, nColors,
                                     maxIter, tol, relTol, sgsSweeps, gscal, gbar, nBlocks, stats);
}

__global__ void k_clip_air_u(GpuGeom G, const float* alpha, float* Ux, float* Uy, float* Uz,
                             float alphaClip, float umaxClip)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= G.nCells) return;
    if (alpha[i] >= alphaClip) return;
    const float ux = Ux[i], uy = Uy[i], uz = Uz[i];
    const float m = sqrtf(ux * ux + uy * uy + uz * uz);
    if (m > umaxClip) {
        const float s = umaxClip / m;
        Ux[i] *= s; Uy[i] *= s; Uz[i] *= s;
    }
}
void launch_clip_air_u(const GpuGeom& G, const float* alpha, float* Ux, float* Uy, float* Uz,
                       float alphaClip, float umaxClip)
{
    k_clip_air_u<<<gridFor(G.nCells), kBlock>>>(G, alpha, Ux, Uy, Uz, alphaClip, umaxClip);
}

__global__ void k_sharpen_alpha(GpuGeom G, float* alpha, float gain)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= G.nCells) return;
    const float a = alpha[i];
    alpha[i] = clamp01(0.5f + (a - 0.5f) * gain);
}
void launch_sharpen_alpha(const GpuGeom& G, float* alpha, float gain)
{
    k_sharpen_alpha<<<gridFor(G.nCells), kBlock>>>(G, alpha, gain);
}

__global__ void k_alpha_upwind_jacobi(GpuGeom G, const float* aOld, const float* phi, float dtSub,
                                      const float* aB, const int* bcA, const float* aCur, float* aOut)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const float vol = fmaxf(G.V[P], 1e-30f);
    float diag = vol, rhs = vol * aOld[P];
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int fi = G.cfFaces[idx];
        if (G.mask[fi] == 0.0f) continue;
        const float F = phi[fi] * dtSub;
        if (fi < G.nIntFaces) {
            const int o = G.owner[fi], n = G.neighbour[fi];
            if (o == P) {
                if (F > 0.0f) diag += F; else rhs += (-F) * aCur[n];
            } else {
                if (F > 0.0f) rhs += F * aCur[o]; else diag += (-F);
            }
        } else {
            const int bf = fi - G.nIntFaces;
            if (F > 0.0f) diag += F;
            else {
                float ab;
                if (bcA[bf] == VA_FIXED) ab = aB[bf]; else ab = aOld[P];
                rhs += (-F) * ab;
            }
        }
    }
    aOut[P] = rhs / diag;
}
void launch_alpha_upwind_jacobi(const GpuGeom& G, const float* aOld, const float* phi, float dtSub,
                                const float* aB, const int* bcA, const float* aCur, float* aOut)
{
    k_alpha_upwind_jacobi<<<gridFor(G.nCells), kBlock>>>(G, aOld, phi, dtSub, aB, bcA, aCur, aOut);
}

__global__ void k_freeze_gas(const float* alpha, float* ux, float* uy, float* uz, float thr, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (alpha[i] < thr) { ux[i] = 0.0f; uy[i] = 0.0f; uz[i] = 0.0f; }
}
void launch_freeze_gas(const float* alpha, float* ux, float* uy, float* uz, float thr, long long n)
{
    k_freeze_gas<<<gridFor(n), kBlock>>>(alpha, ux, uy, uz, thr, n);
}

__global__ void k_alpha_bounds2(GpuGeom G, const float* f, float* aMax, float* aMin)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    float amax = f[P], amin = f[P];
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int fi = G.cfFaces[idx];
        if (fi >= G.nIntFaces || G.mask[fi] == 0.0f) continue;
        const int o = G.owner[fi], n = G.neighbour[fi];
        const int N = (o == P) ? n : o;
        amax = fmaxf(amax, f[N]); amin = fminf(amin, f[N]);
    }
    aMax[P] = fminf(amax, 1.0f); aMin[P] = fmaxf(amin, 0.0f);
}
void launch_alpha_bounds2(const GpuGeom& G, const float* f, float* aMax, float* aMin)
{
    k_alpha_bounds2<<<gridFor(G.nCells), kBlock>>>(G, f, aMax, aMin);
}


// ---------------------------------------------------------------------------
// PLIC (2D prism cells) 鈥?geometric VOF flux; enabled by env GPUFVM_VOF_GEOM=1
// Cells are polygons in x-y (host-prebuilt vertex lists: polyStart/polyX/polyY).
// ---------------------------------------------------------------------------
#define PLIC_MAXV 16

__device__ __forceinline__ int plic_clip_half(const float* px, const float* py, int n,
                                              float nx, float ny, float d, float* ox, float* oy)
{
    int m = 0;
    for (int i = 0; i < n; ++i) {
        const int j = (i + 1 == n) ? 0 : i + 1;
        const float fa = nx * px[i] + ny * py[i] - d;
        const float fb = nx * px[j] + ny * py[j] - d;
        const bool ia = fa >= 0.0f, ib = fb >= 0.0f;
        if (ia && m < PLIC_MAXV) { ox[m] = px[i]; oy[m] = py[i]; ++m; }
        if (ia != ib && m < PLIC_MAXV) {
            const float t = fa / (fa - fb);
            ox[m] = px[i] + t * (px[j] - px[i]);
            oy[m] = py[i] + t * (py[j] - py[i]);
            ++m;
        }
    }
    return m;
}

__device__ __forceinline__ float plic_area(const float* ox, const float* oy, int n)
{
    if (n < 3) return 0.0f;
    float s = 0.0f;
    for (int i = 0; i < n; ++i) { const int j = (i + 1 == n) ? 0 : i + 1; s += ox[i] * oy[j] - ox[j] * oy[i]; }
    return 0.5f * s;
}

__global__ void k_plic_recon(const GpuGeom G, const int* polyStart, const float* polyX, const float* polyY,
                             const float* alpha, const float* gradA, float* nX, float* nY, float* dOut, int* has)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= G.nCells) return;
    has[c] = 0; nX[c] = 0.0f; nY[c] = 0.0f; dOut[c] = 0.0f;
    const float a = alpha[c];
    if (a <= 1e-4f || a >= 1.0f - 1e-4f) return;   // only true interface cells are reconstructed
    float gx = gradA[c], gy = gradA[G.nCells + c];
    const float g = sqrtf(gx * gx + gy * gy);
    if (g < 1e-12f) return;
    gx /= g; gy /= g;
    const int s0 = polyStart[c], s1 = polyStart[c + 1];
    const int n = s1 - s0;
    if (n < 3 || n > PLIC_MAXV) return;
    const float ccx = G.Cx[c], ccy = G.Cy[c];
    float qx[PLIC_MAXV], qy[PLIC_MAXV];
    for (int i = 0; i < n; ++i) { qx[i] = polyX[s0 + i] - ccx; qy[i] = polyY[s0 + i] - ccy; }
    const float A = fabsf(plic_area(qx, qy, n));
    if (A <= 0.0f) return;
    float lo = 1e30f, hi = -1e30f;
    for (int i = 0; i < n; ++i) { const float v = gx * qx[i] + gy * qy[i]; lo = fminf(lo, v); hi = fmaxf(hi, v); }
    for (int it = 0; it < 40; ++it) {
        const float mid = 0.5f * (lo + hi);
        float ox[PLIC_MAXV], oy[PLIC_MAXV];
        const int m = plic_clip_half(qx, qy, n, gx, gy, mid, ox, oy);
        const float fr = fabsf(plic_area(ox, oy, m)) / A;
        if (fr > a) lo = mid; else hi = mid;
    }
    {
        const float d = 0.5f * (lo + hi);
        float ox[PLIC_MAXV], oy[PLIC_MAXV];
        const int m = plic_clip_half(qx, qy, n, gx, gy, d, ox, oy);
        const float frac = fabsf(plic_area(ox, oy, m)) / A;
        if (fabsf(frac - a) > 1e-2f) { has[c] = 0; return; }   // bisection did not converge: degrade to first order
        nX[c] = gx; nY[c] = gy; dOut[c] = d; has[c] = 1;
    }
}

__global__ void k_plic_flux(const GpuGeom G, const int* polyStart, const float* polyX, const float* polyY,
                            const float* alpha, const float* nX, const float* nY, const float* dIn, const int* has,
                            const float* phi, float dtSub, const float* Ux, const float* Uy, float* dFlux)
{
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= G.nIntFaces) return;
    dFlux[f] = 0.0f;
    const float F = phi[f];
    if (fabsf(F) < 1e-30f) return;
    const int o = G.owner[f], nb = G.neighbour[f];
    const int don = (F > 0.0f) ? o : nb;
    const float sfx = G.Sfx[f], sfy = G.Sfy[f];
    const float ms = sqrtf(sfx * sfx + sfy * sfy);
    if (ms < 1e-30f) return;
    float nxo = sfx / ms, nyo = sfy / ms;
    if (F <= 0.0f) { nxo = -nxo; nyo = -nyo; }
    const float cfx = G.Cfx[f], cfy = G.Cfy[f];
    const float thick = fabsf(F) * dtSub / ms;
    if (thick <= 0.0f) return;
    const int s0 = polyStart[don], s1 = polyStart[don + 1];
    const int n = s1 - s0;
    if (n < 3 || n > PLIC_MAXV) return;
    const float dcx = G.Cx[don], dcy = G.Cy[don];
    float qx[PLIC_MAXV], qy[PLIC_MAXV];
    for (int i = 0; i < n; ++i) { qx[i] = polyX[s0 + i] - dcx; qy[i] = polyY[s0 + i] - dcy; }
    const float A = fabsf(plic_area(qx, qy, n));
    if (A <= 0.0f) return;
    const float clx = cfx - dcx, cly = cfy - dcy;
    float lx[PLIC_MAXV], ly[PLIC_MAXV];
    int ln;
    if (has[don]) {
        ln = plic_clip_half(qx, qy, n, nX[don], nY[don], dIn[don], lx, ly);
    } else {
        if (alpha[don] < 0.5f) return;
        ln = n;
        for (int i = 0; i < n; ++i) { lx[i] = qx[i]; ly[i] = qy[i]; }
    }
    if (ln < 3) return;
    // oblique sweep: parallelogram = face segment swept back along the local flow direction
    {
        const float dz = G.V[don] / A;      // prism thickness
        const float L = ms / dz;            // face length in 2D
        const float tx = -nyo, ty = nxo;    // face tangent
        const float c1x = clx - 0.5f * L * tx, c1y = cly - 0.5f * L * ty;
        const float c2x = clx + 0.5f * L * tx, c2y = cly + 0.5f * L * ty;
        const float un = F / ms;            // signed normal speed
        const float uwx = 0.5f * (Ux[o] + Ux[nb]), uwy = 0.5f * (Uy[o] + Uy[nb]);
        const float udot = uwx * nxo + uwy * nyo;   // along the donor-outward normal
        float ddx, ddy;
        if (fabsf(udot) > 1e-12f) { const float sc = un / udot; ddx = uwx * sc * dtSub; ddy = uwy * sc * dtSub; }
        else { ddx = un * nxo * dtSub; ddy = un * nyo * dtSub; }
        // quad: face segment translated back by d, then the face
        float qx4[4] = {c1x - ddx, c2x - ddx, c2x, c1x};
        float qy4[4] = {c1y - ddy, c2y - ddy, c2y, c1y};
        const float qcx = 0.25f * (c1x - ddx + c2x - ddx + c2x + c1x);
        const float qcy = 0.25f * (c1y - ddy + c2y - ddy + c2y + c1y);
        float curx[PLIC_MAXV], cury[PLIC_MAXV];
        int cur = ln;
        for (int i = 0; i < ln; ++i) { curx[i] = lx[i]; cury[i] = ly[i]; }
        for (int e = 0; e < 4 && cur >= 3; ++e) {
            const int j = (e + 1) & 3;
            float enx = -(qy4[j] - qy4[e]), eny = (qx4[j] - qx4[e]);
            const float em = sqrtf(enx * enx + eny * eny);
            if (em < 1e-30f) continue;
            enx /= em; eny /= em;
            float ed = enx * qx4[e] + eny * qy4[e];
            // point the half-plane toward the quad centroid
            if (enx * qcx + eny * qcy - ed < 0.0f) { enx = -enx; eny = -eny; ed = -ed; }
            float nx2[PLIC_MAXV], ny2[PLIC_MAXV];
            cur = plic_clip_half(curx, cury, cur, enx, eny, ed, nx2, ny2);
            for (int k = 0; k < cur; ++k) { curx[k] = nx2[k]; cury[k] = ny2[k]; }
        }
        if (cur < 3) return;
        const float area = fabsf(plic_area(curx, cury, cur));
        if (area <= 0.0f) return;
        const float vol = area * dz;
        dFlux[f] = (F > 0.0f) ? vol : -vol;
    }
}

__global__ void k_plic_update(const GpuGeom G, const float* dFlux, float* alphaNew)
{
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= G.nIntFaces) return;
    const float v = dFlux[f];
    if (v == 0.0f) return;
    const int o = G.owner[f], nb = G.neighbour[f];
    atomicAdd(&alphaNew[o], -v / G.V[o]);
    atomicAdd(&alphaNew[nb], v / G.V[nb]);
}

void launch_plic_recon(const GpuGeom& G, const int* polyStart, const float* polyX, const float* polyY,
                       const float* alpha, const float* gradA, float* nX, float* nY, float* dOut, int* has)
{
    k_plic_recon<<<gridFor(G.nCells), kBlock>>>(G, polyStart, polyX, polyY, alpha, gradA, nX, nY, dOut, has);
}

void launch_plic_flux(const GpuGeom& G, const int* polyStart, const float* polyX, const float* polyY,
                      const float* alpha, const float* nX, const float* nY, const float* dIn, const int* has,
                      const float* phi, float dtSub, const float* Ux, const float* Uy, float* dFlux)
{
    k_plic_flux<<<gridFor(G.nFaces), kBlock>>>(G, polyStart, polyX, polyY, alpha, nX, nY, dIn, has, phi, dtSub, Ux, Uy, dFlux);
}

void launch_plic_update(const GpuGeom& G, const float* dFlux, float* alphaNew)
{
    k_plic_update<<<gridFor(G.nFaces), kBlock>>>(G, dFlux, alphaNew);
}


// --- PLIC flux limiter (bound [0,1] per cell) ---
__global__ void k_plic_sums(const GpuGeom G, const float* dFlux, float* outS, float* inS)
{
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= G.nIntFaces) return;
    const float v = dFlux[f];
    if (v == 0.0f) return;
    const int o = G.owner[f], nb = G.neighbour[f];
    if (v > 0.0f) { atomicAdd(&outS[o], v); atomicAdd(&inS[nb], v); }
    else { atomicAdd(&outS[nb], -v); atomicAdd(&inS[o], -v); }
}

__global__ void k_plic_limits(const GpuGeom G, const float* alpha, const float* outS, const float* inS,
                              float* fOut, float* fIn)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= G.nCells) return;
    const float V = G.V[c], a = alpha[c];
    const float o = outS[c], i = inS[c];
    float fo = 1.0f, fi = 1.0f;
    if (o > 1e-30f) fo = fminf(1.0f, a * V / o);
    if (i > 1e-30f) fi = fminf(1.0f, (1.0f - a) * V / i);
    fOut[c] = fmaxf(fo, 0.0f); fIn[c] = fmaxf(fi, 0.0f);
}

__global__ void k_plic_scale(const GpuGeom G, float* dFlux, const float* fOut, const float* fIn)
{
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= G.nIntFaces) return;
    const float v = dFlux[f];
    if (v == 0.0f) return;
    const int o = G.owner[f], nb = G.neighbour[f];
    const float m = (v > 0.0f) ? fminf(fOut[o], fIn[nb]) : fminf(fOut[nb], fIn[o]);
    dFlux[f] = v * m;
}

void launch_plic_sums(const GpuGeom& G, const float* dFlux, float* outS, float* inS)
{
    k_plic_sums<<<gridFor(G.nFaces), kBlock>>>(G, dFlux, outS, inS);
}
void launch_plic_limits(const GpuGeom& G, const float* alpha, const float* outS, const float* inS,
                        float* fOut, float* fIn)
{
    k_plic_limits<<<gridFor(G.nCells), kBlock>>>(G, alpha, outS, inS, fOut, fIn);
}
void launch_plic_scale(const GpuGeom& G, float* dFlux, const float* fOut, const float* fIn)
{
    k_plic_scale<<<gridFor(G.nFaces), kBlock>>>(G, dFlux, fOut, fIn);
}


__global__ void k_gas_diag_floor(const GpuGeom G, const float* alpha, float* diag, float eps, float rel)
{
    const int P = blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    if (alpha[P] >= eps) return;
    float dmax = 0.0f;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int fi = G.cfFaces[idx];
        if (G.mask[fi] == 0.0f) continue;
        if (fi < G.nIntFaces) {
            const int o = G.owner[fi], n = G.neighbour[fi];
            dmax = fmaxf(dmax, diag[(o == P) ? n : o]);
        }
    }
    if (dmax <= 0.0f) return;
    const float fl = rel * dmax;
    if (diag[P] < fl) diag[P] = fl;
}
void launch_gas_diag_floor(const GpuGeom& G, const float* alpha, float* diag, float eps, float rel)
{
    k_gas_diag_floor<<<gridFor(G.nCells), kBlock>>>(G, alpha, diag, eps, rel);
}

}  // namespace gpufvm
