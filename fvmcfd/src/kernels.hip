// fvmcfd — HIP kernels (single precision device math)
#include "fvmcfd/kernels.hpp"
#include "fvmcfd/sst.hpp"
#include "fvmcfd/les.hpp"

#include <hip/hip_runtime.h>
#include <cmath>


__device__ inline void rot_vec_f(float ax, float ay, float az, float ang,
                                 float vx, float vy, float vz,
                                 float& ox, float& oy, float& oz)
{
    const float len = sqrtf(ax * ax + ay * ay + az * az);
    const float inv = len > 0.0f ? 1.0f / len : 0.0f;
    ax *= inv; ay *= inv; az *= inv;
    const float ca = cosf(ang), sa = sinf(ang);
    const float kv = ax * vx + ay * vy + az * vz;
    const float cxv = ay * vz - az * vy, cyv = az * vx - ax * vz, czv = ax * vy - ay * vx;
    ox = vx * ca + cxv * sa + ax * kv * (1.0f - ca);
    oy = vy * ca + cyv * sa + ay * kv * (1.0f - ca);
    oz = vz * ca + czv * sa + az * kv * (1.0f - ca);
}

__device__ inline void rot_about_f(float px, float py, float pz, float ax, float ay, float az,
                                   float cx, float cy, float cz, float ang,
                                   float& ox, float& oy, float& oz)
{
    const float len = sqrtf(ax * ax + ay * ay + az * az);
    const float inv = len > 0.0f ? 1.0f / len : 0.0f;
    ax *= inv; ay *= inv; az *= inv;
    const float vx = px - cx, vy = py - cy, vz = pz - cz;
    const float ca = cosf(ang), sa = sinf(ang);
    const float kv = ax * vx + ay * vy + az * vz;
    const float cxv = ay * vz - az * vy, cyv = az * vx - ax * vz, czv = ax * vy - ay * vx;
    ox = cx + vx * ca + cxv * sa + ax * kv * (1.0f - ca);
    oy = cy + vy * ca + cyv * sa + ay * kv * (1.0f - ca);
    oz = cz + vz * ca + czv * sa + az * kv * (1.0f - ca);
}
namespace fvmcfd {

__device__ inline void cyc_to_owner(const GpuGeom& G, int f, float& x, float& y, float& z)
{
    if (G.faceRotAngle != nullptr && G.faceRotAngle[f] != 0.0f) {
        float rx, ry, rz;
        rot_vec_f(G.faceRotAxX[f], G.faceRotAxY[f], G.faceRotAxZ[f], -G.faceRotAngle[f], x, y, z, rx, ry, rz);
        x = rx; y = ry; z = rz;
    }
}
__device__ inline void cyc_to_nei(const GpuGeom& G, int f, float& x, float& y, float& z)
{
    if (G.faceRotAngle != nullptr && G.faceRotAngle[f] != 0.0f) {
        float rx, ry, rz;
        rot_vec_f(G.faceRotAxX[f], G.faceRotAxY[f], G.faceRotAxZ[f], G.faceRotAngle[f], x, y, z, rx, ry, rz);
        x = rx; y = ry; z = rz;
    }
}
__device__ inline void tensor_rot_f(float ax, float ay, float az, float ang, const float in[9], float out[9])
{
    const float len = sqrtf(ax * ax + ay * ay + az * az);
    const float inv = len > 0.0f ? 1.0f / len : 0.0f;
    ax *= inv; ay *= inv; az *= inv;
    const float ca = cosf(ang), sa = sinf(ang), omc = 1.0f - ca;
    const float R[9] = { ca + ax*ax*omc, ax*ay*omc - az*sa, ax*az*omc + ay*sa,
                         ay*ax*omc + az*sa, ca + ay*ay*omc, ay*az*omc - ax*sa,
                         az*ax*omc - ay*sa, az*ay*omc + ax*sa, ca + az*az*omc };
    float tmp[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            float v = 0.0f;
            for (int k = 0; k < 3; ++k) v += R[i*3+k] * in[k*3+j];
            tmp[i*3+j] = v;
        }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            float v = 0.0f;
            for (int k = 0; k < 3; ++k) v += tmp[i*3+k] * R[j*3+k];
            out[i*3+j] = v;
        }
}

namespace {

constexpr int kBlock = 256;

inline int gridFor(long long n) { return (int)((n + kBlock - 1) / kBlock); }

__device__ inline float clamp01(float v) { return fminf(fmaxf(v, 0.0f), 1.0f); }

struct Rot { float ax, ay, az, c, s, omc; };

__device__ inline void rotVec(const Rot& r, float x, float y, float z, float& ox, float& oy, float& oz)
{
    const float cx = r.ay * z - r.az * y;
    const float cy = r.az * x - r.ax * z;
    const float cz = r.ax * y - r.ay * x;
    const float d = r.ax * x + r.ay * y + r.az * z;
    ox = x * r.c + cx * r.s + r.ax * d * r.omc;
    oy = y * r.c + cy * r.s + r.ay * d * r.omc;
    oz = z * r.c + cz * r.s + r.az * d * r.omc;
}

__global__ void k_rot_pos(int n, Rot r, float ox, float oy, float oz,
                          const float* x0, const float* y0, const float* z0,
                          float* x, float* y, float* z)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float rx, ry, rz;
    rotVec(r, x0[i] - ox, y0[i] - oy, z0[i] - oz, rx, ry, rz);
    x[i] = ox + rx; y[i] = oy + ry; z[i] = oz + rz;
}

__global__ void k_rot_vec(int n, Rot r,
                          const float* x0, const float* y0, const float* z0,
                          float* x, float* y, float* z)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float rx, ry, rz;
    rotVec(r, x0[i], y0[i], z0[i], rx, ry, rz);
    x[i] = rx; y[i] = ry; z[i] = rz;
}

__global__ void k_mesh_velocity(GpuGeom G, float wx, float wy, float wz, float ox, float oy, float oz,
                                float* phiG, float* ugx, float* ugy, float* ugz)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= G.nFaces) return;
    const float rx = G.Cfx[i] - ox, ry = G.Cfy[i] - oy, rz = G.Cfz[i] - oz;
    const float ux = wy * rz - wz * ry;
    const float uy = wz * rx - wx * rz;
    const float uz = wx * ry - wy * rx;
    phiG[i] = ux * G.Sfx[i] + uy * G.Sfy[i] + uz * G.Sfz[i];
    if (i >= G.nIntFaces) {
        const int bf = (int)(i - G.nIntFaces);
        ugx[bf] = ux; ugy[bf] = uy; ugz[bf] = uz;
    }
}

// ---------------------------------------------------------------------------
__global__ void k_bc_u(GpuGeom G, const int* bcType,
                       const float* inrx, const float* inry, const float* inrz,
                       const float* Ux, const float* Uy, const float* Uz,
                       float* Ubx, float* Uby, float* Ubz,
                       float* vfU, float* rfx, float* rfy, float* rfz,
                       const float* phi, const float* ugx, const float* ugy, const float* ugz,
                       const float* rhoFace)
{
    const long long bf = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (bf >= G.nBFaces) return;
    const int f = G.nIntFaces + (int)bf;
    const int P = G.owner[f];
    const float ms = G.magSf[f];
    const float inv = ms > 0.0f ? 1.0f / ms : 0.0f;
    const float nx = G.Sfx[f] * inv, ny = G.Sfy[f] * inv, nz = G.Sfz[f] * inv;

    const int ty = bcType[bf];
    float rx = inrx[bf], ry = inry[bf], rz = inrz[bf];
    float vf = 0.0f;
    const float upx = 0.5f * (Ux[P] + Ubx[bf]);
    const float upy = 0.5f * (Uy[P] + Uby[bf]);
    const float upz = 0.5f * (Uz[P] + Ubz[bf]);

    if (ty == BCU_FIXED) {
        vf = 1.0f;
    } else if (ty == BCU_MOVINGWALL) {
        vf = 1.0f;
        rx = ugx[bf]; ry = ugy[bf]; rz = ugz[bf];
    } else if (ty == BCU_FREESTREAM) {
        const float magU = sqrtf(upx * upx + upy * upy + upz * upz);
        vf = magU > 1e-12f ? clamp01(0.5f - 0.5f * (upx * nx + upy * ny + upz * nz) / magU) : 0.5f;
    } else if (ty == BCU_AMI) {
        vf = 1.0f;   // ref = inrx/inry/inrz (AMI-interpolated)
    } else if (ty == BCU_INLETOUTLET) {
        vf = phi[f] < 0.0f ? 1.0f : 0.0f;
    } else if (ty == BCU_PRESSUREINLET) {
        // pressureInletVelocity: U = n * (phi / |Sf|)  (normal velocity taken from the face flux)
        const float un = ms > 0.0f ? (rhoFace ? phi[f] / (ms * rhoFace[bf]) : phi[f] / ms) : 0.0f;
        rx = nx * un; ry = ny * un; rz = nz * un;
        vf = 1.0f;
    }

    vfU[bf] = vf;
    rfx[bf] = rx; rfy[bf] = ry; rfz[bf] = rz;

    if (ty == BCU_SLIP) {
        const float un = Ux[P] * nx + Uy[P] * ny + Uz[P] * nz;
        Ubx[bf] = Ux[P] - un * nx;
        Uby[bf] = Uy[P] - un * ny;
        Ubz[bf] = Uz[P] - un * nz;
    } else if (ty == BCU_EMPTY) {
        Ubx[bf] = Ux[P]; Uby[bf] = Uy[P]; Ubz[bf] = Uz[P];
    } else {
        const float omv = 1.0f - vf;
        Ubx[bf] = vf * rx + omv * Ux[P];
        Uby[bf] = vf * ry + omv * Uy[P];
        Ubz[bf] = vf * rz + omv * Uz[P];
    }
}

__global__ void k_bc_p(GpuGeom G, const int* bcType, const float* inRef,
                       const float* p, float* pb, float* vfP, float* refP,
                       const float* Ux, const float* Uy, const float* Uz,
                       const float* Ubx, const float* Uby, const float* Ubz, float rho,
                       const float* rhoFace)
{
    const long long bf = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (bf >= G.nBFaces) return;
    const int f = G.nIntFaces + (int)bf;
    const int P = G.owner[f];
    const float ms = G.magSf[f];
    const float inv = ms > 0.0f ? 1.0f / ms : 0.0f;
    const float nx = G.Sfx[f] * inv, ny = G.Sfy[f] * inv, nz = G.Sfz[f] * inv;
    const int ty = bcType[bf];
    float ref = inRef[bf];
    float vf = 0.0f;
    if (ty == BCP_FIXED) {
        vf = 1.0f;
    } else if (ty == BCP_FREESTREAM) {
        // freestreamPressure: valueFraction uses the U patch value (OpenFOAM v12):
        //   vf = 0.5 + 0.5*(U_f . n)/|U_f|  (subsonic branch)
        const float upx = Ubx[bf], upy = Uby[bf], upz = Ubz[bf];
        const float magU = sqrtf(upx * upx + upy * upy + upz * upz);
        vf = magU > 1e-12f ? clamp01(0.5f + 0.5f * (upx * nx + upy * ny + upz * nz) / magU) : 0.5f;
    } else if (ty == BCP_INLETOUTLET) {
        // OpenFOAM inletOutlet<scalar>: valueFraction = neg(phi) -> fixed to the inlet value
        // where the flow enters (U_f . n < 0), zero-gradient where it leaves.
        const float un = Ubx[bf] * nx + Uby[bf] * ny + Ubz[bf] * nz;
        vf = (un < 0.0f) ? 1.0f : 0.0f;
    } else if (ty == BCP_TOTALPRESSURE) {
        // OpenFOAM totalPressure: p = p0 - 0.5*rho*|U|^2 (incompressible form)
        vf = 1.0f;
        const float u2 = Ubx[bf] * Ubx[bf] + Uby[bf] * Uby[bf] + Ubz[bf] * Ubz[bf];
        ref = inRef[bf] - 0.5f * (rhoFace ? rhoFace[bf] : rho) * u2;
    } else if (ty == BCP_AMI) {
        vf = 1.0f;   // ref = inRef[bf] (AMI-interpolated)
    }
    (void)Ux; (void)Uy; (void)Uz;
    if (ty != BCP_FIXED && ty != BCP_FREESTREAM && ty != BCP_INLETOUTLET && ty != BCP_TOTALPRESSURE && ty != BCP_AMI) ref = 0.0f;
    vfP[bf] = vf;
    refP[bf] = ref;
    pb[bf] = vf * ref + (1.0f - vf) * p[P];
}

__global__ void k_bc_scalar(GpuGeom G, const int* bcType, const float* inRef,
                            const float* fld, float* fb, float* vfS, float* refS,
                            const float* phi)
{
    const long long bf = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (bf >= G.nBFaces) return;
    const int f = G.nIntFaces + (int)bf;
    const int P = G.owner[f];
    const int ty = bcType[bf];
    float ref = inRef[bf];
    float vf = 0.0f;
    if (ty == BCS_FIXED) {
        vf = 1.0f;
    } else if (ty == BCS_INLETOUTLET) {
        vf = phi[f] < 0.0f ? 1.0f : 0.0f;
    } else if (ty == BCS_FIXEDGRADIENT) {
        vf = 1.0f;
        ref = fld[P] + inRef[bf] / fmaxf(G.delta[f], 1e-30f);
    } else if (ty == BCS_AMI) {
        vf = 1.0f;   // ref = inRef[bf] (AMI-interpolated value kept as-is)
    } else if (ty != BCS_OMEGAWALL) {
        ref = 0.0f;
    }
    if (ty == BCS_EMPTY || ty == BCS_ZEROGRAD || ty == BCS_OMEGAWALL) vf = 0.0f;
    vfS[bf] = vf;
    refS[bf] = ref;
    fb[bf] = vf * ref + (1.0f - vf) * fld[P];
}

// ---------------------------------------------------------------------------
__global__ void k_phi_from_u(GpuGeom G, const float* Ux, const float* Uy, const float* Uz,
                             const float* Ubx, const float* Uby, const float* Ubz, float* phi)
{
    const long long f = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= G.nFaces) return;
    float fl;
    if (f < G.nIntFaces) {
        const int own = G.owner[f], nei = G.neighbour[f];
        const float w = G.w[f], omw = 1.0f - w;
        float nux = Ux[nei], nuy = Uy[nei], nuz = Uz[nei];
        cyc_to_owner(G, f, nux, nuy, nuz);
        const float ux = w * Ux[own] + omw * nux;
        const float uy = w * Uy[own] + omw * nuy;
        const float uz = w * Uz[own] + omw * nuz;
        fl = ux * G.Sfx[f] + uy * G.Sfy[f] + uz * G.Sfz[f];
    } else {
        const int bf = (int)(f - G.nIntFaces);
        fl = Ubx[bf] * G.Sfx[f] + Uby[bf] * G.Sfy[f] + Ubz[bf] * G.Sfz[f];
    }
    phi[f] = (fl - G.phiG[f]) * G.mask[f];
}

__global__ void k_phi_abs_from_u(GpuGeom G, const float* Ux, const float* Uy, const float* Uz,
                                 const float* Ubx, const float* Uby, const float* Ubz, float* phiAbs)
{
    const long long f = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= G.nFaces) return;
    float fl;
    if (f < G.nIntFaces) {
        const int own = G.owner[f], nei = G.neighbour[f];
        const float w = G.w[f], omw = 1.0f - w;
        float nux = Ux[nei], nuy = Uy[nei], nuz = Uz[nei];
        cyc_to_owner(G, f, nux, nuy, nuz);
        const float ux = w * Ux[own] + omw * nux;
        const float uy = w * Uy[own] + omw * nuy;
        const float uz = w * Uz[own] + omw * nuz;
        fl = ux * G.Sfx[f] + uy * G.Sfy[f] + uz * G.Sfz[f];
    } else {
        const int bf = (int)(f - G.nIntFaces);
        fl = Ubx[bf] * G.Sfx[f] + Uby[bf] * G.Sfy[f] + Ubz[bf] * G.Sfz[f];
    }
    phiAbs[f] = fl * G.mask[f];
}

__global__ void k_phi_sub_mesh(GpuGeom G, float* phi, const float* phiG)
{
    const long long f = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= G.nFaces) return;
    phi[f] = (phi[f] - phiG[f]) * G.mask[f];
}

__global__ void k_phi_divergence(GpuGeom G, const float* phi, float* div)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    float d = 0.0f;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int f = G.cfFaces[idx];
        if (f < G.nIntFaces) d += (G.owner[f] == P ? 1.0f : -1.0f) * phi[f];
        else d += phi[f];
    }
    div[P] = d;
}

__global__ void k_phi_hbya(GpuGeom G, const float* Hx, const float* Hy, const float* Hz,
                           const float* Ubx, const float* Uby, const float* Ubz,
                           const float* Uox, const float* Uoy, const float* Uoz,
                           const float* phiOld, const float* phiGoldOld, const float* rAU,
                           float dt, int useDdtCorr, float* phiHbyA)
{
    const long long f = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= G.nFaces) return;
    float fl;
    if (f < G.nIntFaces) {
        const int own = G.owner[f], nei = G.neighbour[f];
        const float w = G.w[f], omw = 1.0f - w;
        float nhx = Hx[nei], nhy = Hy[nei], nhz = Hz[nei];
        cyc_to_owner(G, f, nhx, nhy, nhz);
        const float hx = w * Hx[own] + omw * nhx;
        const float hy = w * Hy[own] + omw * nhy;
        const float hz = w * Hz[own] + omw * nhz;
        fl = hx * G.Sfx[f] + hy * G.Sfy[f] + hz * G.Sfz[f] - G.phiG[f];
        if (useDdtCorr) {
            // OpenFOAM fvc::ddtCorr(U, phi, Uf) (Euler): rDeltaT*coeff*(phiAbsOld - flux(U_old))
            float nuox = Uox[nei], nuoy = Uoy[nei], nuoz = Uoz[nei];
            cyc_to_owner(G, f, nuox, nuoy, nuoz);
            const float uox = w * Uox[own] + omw * nuox;
            const float uoy = w * Uoy[own] + omw * nuoy;
            const float uoz = w * Uoz[own] + omw * nuoz;
            const float fluxUold = uox * G.Sfx[f] + uoy * G.Sfy[f] + uoz * G.Sfz[f];
            const float phiAbsOld = phiOld[f] + phiGoldOld[f];
            const float corr = phiAbsOld - fluxUold;
            const float coeff = 1.0f - fminf(fabsf(corr) / (fabsf(phiAbsOld) + 1e-15f), 1.0f);
            const float rAUf = w * rAU[own] + omw * rAU[nei];
            fl += rAUf * (corr / dt) * coeff;
        }
    } else {
        const int bf = (int)(f - G.nIntFaces);
        // constrainHbyA: on non-fixedValue/non-coupled patches the boundary HbyA flux is U_b.Sf
        fl = Ubx[bf] * G.Sfx[f] + Uby[bf] * G.Sfy[f] + Ubz[bf] * G.Sfz[f] - G.phiG[f];
    }
    phiHbyA[f] = fl * G.mask[f];
}

__global__ void k_phi_hbya_comp_ddtcorr(GpuGeom G, const float* phiHbyAvol, const float* phiOld,
                                         const float* Uox, const float* Uoy, const float* Uoz,
                                         const float* rhof, const float* rAUeff, float dt, float* out,
                                         const float* rhoOld)
{
    const long long f = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= G.nFaces) return;
    if (G.mask[f] == 0.0f) { out[f] = phiHbyAvol[f] * 0.0f; return; }
    if (f < G.nIntFaces) {
        const int own = G.owner[f], nei = G.neighbour[f];
        const float w = G.w[f], omw = 1.0f - w;
        float nux = Uox[nei], nuy = Uoy[nei], nuz = Uoz[nei];
        const float nro = rhoOld ? rhoOld[nei] : 1.0f;
        cyc_to_owner(G, f, nux, nuy, nuz);
        // OF ddtCorr(rho,U,phi,rhoUf): (phi.oldTime() - interpolate(rho.oldTime()*U.oldTime()) & Sf)
        const float ro = rhoOld ? rhoOld[own] : 1.0f;
        const float fluxUold = (w * ro * Uox[own] + omw * nro * nux) * G.Sfx[f]
                             + (w * ro * Uoy[own] + omw * nro * nuy) * G.Sfy[f]
                             + (w * ro * Uoz[own] + omw * nro * nuz) * G.Sfz[f];
        const float rho = rhof[f];
        const float corr = phiOld[f] - fluxUold;               // mass flux mismatch
        const float coeff = 1.0f - fminf(fabsf(corr) / (fabsf(phiOld[f]) + 1e-15f), 1.0f);
        const float rAUf = w * rAUeff[own] + omw * rAUeff[nei];
        const float term = rAUf * (corr / dt) * coeff;
        out[f] = phiHbyAvol[f] + (rho > 0.0f ? term / rho : 0.0f);
    } else {
        out[f] = phiHbyAvol[f];
    }
}


__global__ void k_phi_correct(GpuGeom G, const float* phiHbyA, const float* rAU,
                              const float* p, const float* vfP, const float* refP,
                              const float* gradP, float* phi)
{
    const long long f = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= G.nFaces) return;
    float val;
    if (f < G.nIntFaces) {
        const int own = G.owner[f], nei = G.neighbour[f];
        const float w = G.w[f], omw = 1.0f - w;
        const float rAUf = w * rAU[own] + omw * rAU[nei];
        float ngx = gradP[0 * G.nCells + nei], ngy = gradP[1 * G.nCells + nei], ngz = gradP[2 * G.nCells + nei];
        cyc_to_owner(G, f, ngx, ngy, ngz);
        const float gpx = w * gradP[0 * G.nCells + own] + omw * ngx;
        const float gpy = w * gradP[1 * G.nCells + own] + omw * ngy;
        const float gpz = w * gradP[2 * G.nCells + own] + omw * ngz;
        const float diff = G.magSf[f] * G.delta[f] * (p[nei] - p[own])
                         + G.Kx[f] * gpx + G.Ky[f] * gpy + G.Kz[f] * gpz;
        val = phiHbyA[f] - rAUf * diff;
    } else {
        const int bf = (int)(f - G.nIntFaces);
        const int P = G.owner[f];
        const float a = rAU[P] * G.magSf[f] * G.delta[f] * vfP[bf];
        val = phiHbyA[f] - a * (refP[bf] - p[P]);
    }
    phi[f] = val * G.mask[f];
}

// ---------------------------------------------------------------------------
__global__ void k_grad_scalar(GpuGeom G, const float* fld, const float* fb, float* grad)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const int own = G.owner[0]; (void)own;
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int f = G.cfFaces[idx];
        float v;
        if (f < G.nIntFaces) {
            const int o = G.owner[f], n = G.neighbour[f];
            const float w = G.w[f];
            v = w * fld[o] + (1.0f - w) * fld[n];
        } else {
            v = fb[f - G.nIntFaces];
        }
        const float m = G.mask[f];
        // Sf points out of the owner only; it is inward for the neighbour cell.
        float sgn = (f < G.nIntFaces && G.owner[f] != P) ? -1.0f : 1.0f;
        float sx = G.Sfx[f], sy = G.Sfy[f], sz = G.Sfz[f];
        if (f < G.nIntFaces && G.owner[f] != P && G.faceRotAngle != nullptr && G.faceRotAngle[f] != 0.0f) {
            // outward normal in the neighbour cell's frame: -R(theta)*Sf_owner
            float rx, ry, rz;
            rot_vec_f(G.faceRotAxX[f], G.faceRotAxY[f], G.faceRotAxZ[f], G.faceRotAngle[f],
                      sx, sy, sz, rx, ry, rz);
            sx = -rx; sy = -ry; sz = -rz; sgn = 1.0f;
        }
        gx += sgn * sx * v * m;
        gy += sgn * sy * v * m;
        gz += sgn * sz * v * m;
    }
    const float invV = 1.0f / G.V[P];
    const int n = G.nCells;
    grad[0 * n + P] = gx * invV;
    grad[1 * n + P] = gy * invV;
    grad[2 * n + P] = gz * invV;
}

__global__ void k_grad_vector(GpuGeom G, const float* ux, const float* uy, const float* uz,
                              const float* ubx, const float* uby, const float* ubz, float* gradU)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    float g[3][3];
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) g[i][j] = 0.0f;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int f = G.cfFaces[idx];
        float vx, vy, vz;
        if (f < G.nIntFaces) {
            const int o = G.owner[f], n = G.neighbour[f];
            const float w = G.w[f], omw = 1.0f - w;
            float nx = ux[n], ny = uy[n], nz = uz[n];
            cyc_to_owner(G, f, nx, ny, nz);
            vx = w * ux[o] + omw * nx;
            vy = w * uy[o] + omw * ny;
            vz = w * uz[o] + omw * nz;
            if (G.owner[f] != P) cyc_to_nei(G, f, vx, vy, vz);
        } else {
            const int bf = f - G.nIntFaces;
            vx = ubx[bf]; vy = uby[bf]; vz = ubz[bf];
        }
        const float m = G.mask[f];
        float sgn = (f < G.nIntFaces && G.owner[f] != P) ? -1.0f : 1.0f;
        float sx = sgn * G.Sfx[f] * m, sy = sgn * G.Sfy[f] * m, sz = sgn * G.Sfz[f] * m;
        if (f < G.nIntFaces && G.owner[f] != P && G.faceRotAngle != nullptr && G.faceRotAngle[f] != 0.0f) {
            float rx, ry, rz;
            rot_vec_f(G.faceRotAxX[f], G.faceRotAxY[f], G.faceRotAxZ[f], G.faceRotAngle[f],
                      G.Sfx[f], G.Sfy[f], G.Sfz[f], rx, ry, rz);
            sx = -rx * m; sy = -ry * m; sz = -rz * m;
        }
        g[0][0] += sx * vx; g[0][1] += sy * vx; g[0][2] += sz * vx;
        g[1][0] += sx * vy; g[1][1] += sy * vy; g[1][2] += sz * vy;
        g[2][0] += sx * vz; g[2][1] += sy * vz; g[2][2] += sz * vz;
    }
    const float invV = 1.0f / G.V[P];
    const int n = G.nCells;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            gradU[(i * 3 + j) * n + P] = g[i][j] * invV;
}

// cellLimited Gauss linear k (k=1): Barth-Jespersen limiter, per velocity component.
__global__ void k_limit_grad_u(GpuGeom G, const float* Ux, const float* Uy, const float* Uz,
                               const float* Ubx, const float* Uby, const float* Ubz, float* gradU)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const int n = G.nCells;
    const float U[3] = {Ux[P], Uy[P], Uz[P]};
    float mn[3] = {U[0], U[1], U[2]};
    float mx[3] = {U[0], U[1], U[2]};
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int f = G.cfFaces[idx];
        if (G.mask[f] == 0.0f) continue;
        float v[3];
        if (f < G.nIntFaces) {
            const int N = (G.owner[f] == P) ? G.neighbour[f] : G.owner[f];
            v[0] = Ux[N]; v[1] = Uy[N]; v[2] = Uz[N];
            if (G.owner[f] == P) cyc_to_owner(G, f, v[0], v[1], v[2]);
            else cyc_to_nei(G, f, v[0], v[1], v[2]);
        } else {
            const int bf = f - G.nIntFaces;
            v[0] = Ubx[bf]; v[1] = Uby[bf]; v[2] = Ubz[bf];
        }
        for (int c = 0; c < 3; ++c) {
            mn[c] = fminf(mn[c], v[c]);
            mx[c] = fmaxf(mx[c], v[c]);
        }
    }
    float maxDelta[3], minDelta[3];
    for (int c = 0; c < 3; ++c) { maxDelta[c] = mx[c] - U[c]; minDelta[c] = mn[c] - U[c]; }
    float lim[3] = {1.0f, 1.0f, 1.0f};
    const float dx = 0.0f; (void)dx;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int f = G.cfFaces[idx];
        if (G.mask[f] == 0.0f) continue;
        float pcfx = G.Cfx[f], pcfy = G.Cfy[f], pcfz = G.Cfz[f];
        if (f < G.nIntFaces && G.owner[f] != P) {
            if (G.faceRotAngle != nullptr && G.faceRotAngle[f] != 0.0f) {
                float rx, ry, rz;
                rot_about_f(pcfx, pcfy, pcfz, G.faceRotAxX[f], G.faceRotAxY[f], G.faceRotAxZ[f],
                            G.faceRotCx[f], G.faceRotCy[f], G.faceRotCz[f], G.faceRotAngle[f], rx, ry, rz);
                pcfx = rx; pcfy = ry; pcfz = rz;
            } else if (G.faceShiftX != nullptr) {
                pcfx -= G.faceShiftX[f]; pcfy -= G.faceShiftY[f]; pcfz -= G.faceShiftZ[f];
            }
        }
        const float ddx = pcfx - G.Cx[P];
        const float ddy = pcfy - G.Cy[P];
        const float ddz = pcfz - G.Cz[P];
        for (int c = 0; c < 3; ++c) {
            const float extrap = gradU[(c * 3 + 0) * n + P] * ddx
                               + gradU[(c * 3 + 1) * n + P] * ddy
                               + gradU[(c * 3 + 2) * n + P] * ddz;
            float r = 1.0f;
            if (extrap > 1e-20f) r = maxDelta[c] / extrap;
            else if (extrap < -1e-20f) r = minDelta[c] / extrap;
            else continue;
            lim[c] = fminf(lim[c], fminf(fmaxf(r, 0.0f), 1.0f));
        }
    }
    for (int c = 0; c < 3; ++c)
        for (int j = 0; j < 3; ++j)
            gradU[(c * 3 + j) * n + P] *= lim[c];
}

// ---------------------------------------------------------------------------
// TVD face limiters (OpenFOAM-12 limitFuncs, NVD/TVD form). convScheme codes for
// momentum convection: 0 upwind, 1 central, 2 linearUpwind, 3 vanLeer,
// 4 limitedLinear<k>, 5 limitedLinearV<k>, 6 Minmod, 7 SuperBee, 8 vanAlbada.
__device__ inline float fvmcfd_nvd_r(float gradf, float gradcf)
{
    if (fabsf(gradf) < 1e-30f) return 0.0f;
    if (fabsf(gradcf) >= 1000.0f * fabsf(gradf))
        return 2.0f * 1000.0f * copysignf(1.0f, gradcf) * copysignf(1.0f, gradf) - 1.0f;
    return 2.0f * (gradcf / gradf) - 1.0f;
}

__device__ inline float fvmcfd_tvd_limiter(int scheme, float r, float k)
{
    switch (scheme) {
    case 3: return (r + fabsf(r)) / (1.0f + fabsf(r));                       // vanLeer
    case 4: return fmaxf(fminf((2.0f / fmaxf(k, 1e-20f)) * r, 1.0f), 0.0f);  // limitedLinear k
    case 5: return fmaxf(fminf((2.0f / fmaxf(k, 1e-20f)) * r, 1.0f), 0.0f);  // limitedLinearV k (per-component r)
    case 6: return fmaxf(fminf(r, 1.0f), 0.0f);                              // Minmod
    case 7: return fmaxf(fmaxf(fminf(2.0f * r, 1.0f), fminf(r, 2.0f)), 0.0f); // SuperBee
    case 8: { const float rr = fmaxf(r, 0.0f); return rr * (rr + 1.0f) / (rr * rr + 1.0f); } // vanAlbada
    default: return 0.0f;
    }
}

// ---------------------------------------------------------------------------
__global__ void k_momentum_assemble(GpuGeom G, GpuU U, const float* phi,
                                    const float* gradU, const float* gradP,
                                    const float* nuEffCell, const float* nutB, float nu,
                                    float dt, int backward, int convScheme, float convK, float relax, int steady,
                                    float* diag, float* upper, float* lower,
                                    float* rhsX, float* rhsY, float* rhsZ, const float* rho, const float* rhoOld)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const int n = G.nCells;
    const float V = G.V[P];
    const float invdt = 1.0f / dt;
    float d = 0.0f, rx = 0.0f, ry = 0.0f, rz = 0.0f;

    if (!steady) {
        const float rP = rho ? rho[P] : 1.0f;
        // conservative ddt(rho,U): the old-time contribution is rhoOld*U_old, not rho*U_old
        // (OF: fvm::ddt(rho, U) == (rho*U - rhoOld*U_old)/dt); with rhoOld = nullptr (incompressible) rOld == rP
        const float rOld = rhoOld ? rhoOld[P] : rP;
        const float vd = rP * V * invdt;
        const float vdOld = rOld * V * invdt;
        if (!backward) {
            d += vd;
            rx += vdOld * U.oldx[P];
            ry += vdOld * U.oldy[P];
            rz += vdOld * U.oldz[P];
        } else {
            d += 1.5f * vd;
            // rhoOld2 is not stored; use rhoOld for the second-order old time level
            rx += vdOld * (2.0f * U.oldx[P] - 0.5f * U.old2x[P]);
            ry += vdOld * (2.0f * U.oldy[P] - 0.5f * U.old2y[P]);
            rz += vdOld * (2.0f * U.oldz[P] - 0.5f * U.old2z[P]);
        }
    }

    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int f = G.cfFaces[idx];
        if (G.mask[f] == 0.0f) continue;
        if (f < G.nIntFaces) {
            const int o = G.owner[f], nb = G.neighbour[f];
            const bool isOwn = (o == P);
            const int N = isOwn ? nb : o;
            const float F = phi[f];
            const float FP = isOwn ? F : -F;       // outward flux from cell P
            const float w = G.w[f];
            float aPN = 0.0f;
            if (convScheme == 0 || convScheme == 2 || convScheme >= 3) { // upwind (implicit part of all deferred-correction schemes)
                if (FP >= 0.0f) d += FP; else aPN += FP;
            } else { // central linear
                const float cP = isOwn ? w : (1.0f - w);
                const float cN = isOwn ? (1.0f - w) : w;
                d += FP * cP;
                aPN += FP * cN;
            }
            // diffusion
            const float nuF = w * nuEffCell[o] + (1.0f - w) * nuEffCell[nb];
            const float D = nuF * G.magSf[f] * G.delta[f];
            d += D;
            aPN -= D;
            // non-orthogonal correction (explicit)
            float nbG[9], nbR[9];
            for (int ii = 0; ii < 3; ++ii) for (int jj = 0; jj < 3; ++jj) nbG[ii * 3 + jj] = gradU[(ii * 3 + jj) * n + nb];
            if (G.faceRotAngle != nullptr && G.faceRotAngle[f] != 0.0f)
                tensor_rot_f(G.faceRotAxX[f], G.faceRotAxY[f], G.faceRotAxZ[f], -G.faceRotAngle[f], nbG, nbR);
            else for (int ii = 0; ii < 9; ++ii) nbR[ii] = nbG[ii];
            const float gxx = w * gradU[(0 * 3 + 0) * n + o] + (1.0f - w) * nbR[0];
            const float gxy = w * gradU[(0 * 3 + 1) * n + o] + (1.0f - w) * nbR[1];
            const float gxz = w * gradU[(0 * 3 + 2) * n + o] + (1.0f - w) * nbR[2];
            const float gyx = w * gradU[(1 * 3 + 0) * n + o] + (1.0f - w) * nbR[3];
            const float gyy = w * gradU[(1 * 3 + 1) * n + o] + (1.0f - w) * nbR[4];
            const float gyz = w * gradU[(1 * 3 + 2) * n + o] + (1.0f - w) * nbR[5];
            const float gzx = w * gradU[(2 * 3 + 0) * n + o] + (1.0f - w) * nbR[6];
            const float gzy = w * gradU[(2 * 3 + 1) * n + o] + (1.0f - w) * nbR[7];
            const float gzz = w * gradU[(2 * 3 + 2) * n + o] + (1.0f - w) * nbR[8];
            float cx = nuF * (G.Kx[f] * gxx + G.Ky[f] * gxy + G.Kz[f] * gxz);
            float cy = nuF * (G.Kx[f] * gyx + G.Ky[f] * gyy + G.Kz[f] * gyz);
            float cz = nuF * (G.Kx[f] * gzx + G.Ky[f] * gzy + G.Kz[f] * gzz);
            if (isOwn) { rx += cx; ry += cy; rz += cz; }
            else {
                float ncx = cx, ncy = cy, ncz = cz;
                cyc_to_nei(G, f, ncx, ncy, ncz);
                rx -= ncx; ry -= ncy; rz -= ncz;
            }
            // explicit div(nuEff*dev2(T(grad(U)))) term (OpenFOAM divDevTauCorr):
            // RHS += nuEff*((gradU)^T - 2/3 tr I).Sf  (outward flux sign)
            {
                const float tr = gxx + gyy + gzz;
                const float c23 = (2.0f / 3.0f) * tr;
                const float sgn = isOwn ? 1.0f : -1.0f;
                const float t0 = gxx * G.Sfx[f] + gyx * G.Sfy[f] + gzx * G.Sfz[f] - c23 * G.Sfx[f];
                const float t1 = gxy * G.Sfx[f] + gyy * G.Sfy[f] + gzy * G.Sfz[f] - c23 * G.Sfy[f];
                const float t2 = gxz * G.Sfx[f] + gyz * G.Sfy[f] + gzz * G.Sfz[f] - c23 * G.Sfz[f];
                float v0 = sgn * nuF * t0, v1 = sgn * nuF * t1, v2 = sgn * nuF * t2;
                if (!isOwn) cyc_to_nei(G, f, v0, v1, v2);
                rx += v0; ry += v1; rz += v2;
            }
            // linearUpwind explicit correction
            if (convScheme == 2) {
                const int up = (F >= 0.0f) ? o : nb;
                float ucfx = G.Cfx[f], ucfy = G.Cfy[f], ucfz = G.Cfz[f];
                if (f < G.nIntFaces && up == nb) {
                    if (G.faceRotAngle != nullptr && G.faceRotAngle[f] != 0.0f) {
                        float rx, ry, rz;
                        rot_about_f(ucfx, ucfy, ucfz, G.faceRotAxX[f], G.faceRotAxY[f], G.faceRotAxZ[f],
                                    G.faceRotCx[f], G.faceRotCy[f], G.faceRotCz[f], G.faceRotAngle[f], rx, ry, rz);
                        ucfx = rx; ucfy = ry; ucfz = rz;
                    } else if (G.faceShiftX != nullptr) {
                        ucfx -= G.faceShiftX[f]; ucfy -= G.faceShiftY[f]; ucfz -= G.faceShiftZ[f];
                    }
                }
                const float dx = ucfx - G.Cx[up];
                const float dy = ucfy - G.Cy[up];
                const float dz = ucfz - G.Cz[up];
                const float ex = F * (gradU[(0 * 3 + 0) * n + up] * dx + gradU[(0 * 3 + 1) * n + up] * dy + gradU[(0 * 3 + 2) * n + up] * dz);
                const float ey = F * (gradU[(1 * 3 + 0) * n + up] * dx + gradU[(1 * 3 + 1) * n + up] * dy + gradU[(1 * 3 + 2) * n + up] * dz);
                const float ez = F * (gradU[(2 * 3 + 0) * n + up] * dx + gradU[(2 * 3 + 1) * n + up] * dy + gradU[(2 * 3 + 2) * n + up] * dz);
                float exx = ex, eyy = ey, ezz = ez;
                if (isOwn && up == nb) cyc_to_owner(G, f, exx, eyy, ezz);
                if (!isOwn && up == o) cyc_to_nei(G, f, exx, eyy, ezz);
                if (isOwn) { rx -= exx; ry -= eyy; rz -= ezz; }
                else { rx += exx; ry += eyy; rz += ezz; }
            }
            // TVD limited convection: upwind implicit part above + explicit deferred correction
            // F*(face_limited - face_upwind), evaluated with the lagged cell values and
            // gradients (OpenFOAM Gauss <limitedLinear|vanLeer|Minmod|SuperBee|vanAlbada>).
            if (convScheme >= 3) {
                const int up = (F >= 0.0f) ? o : nb;
                const int dn = (F >= 0.0f) ? nb : o;
                // face centre expressed in the upwind cell's frame
                float ucfx = G.Cfx[f], ucfy = G.Cfy[f], ucfz = G.Cfz[f];
                if (up == nb) {
                    if (G.faceRotAngle != nullptr && G.faceRotAngle[f] != 0.0f) {
                        float rx, ry, rz;
                        rot_about_f(ucfx, ucfy, ucfz, G.faceRotAxX[f], G.faceRotAxY[f], G.faceRotAxZ[f],
                                    G.faceRotCx[f], G.faceRotCy[f], G.faceRotCz[f], G.faceRotAngle[f], rx, ry, rz);
                        ucfx = rx; ucfy = ry; ucfz = rz;
                    } else if (G.faceShiftX != nullptr) {
                        ucfx -= G.faceShiftX[f]; ucfy -= G.faceShiftY[f]; ucfz -= G.faceShiftZ[f];
                    }
                }
                // downwind cell value in the upwind frame
                float nx = U.x[dn], ny = U.y[dn], nz = U.z[dn];
                if (up == o) cyc_to_owner(G, f, nx, ny, nz);
                else cyc_to_nei(G, f, nx, ny, nz);
                // d = C_dn - C_up in the upwind frame; cyclic faces (neighbour centre lives in
                // another frame) fall back to the face-midpoint distance 2*(Cf - C_up)
                float dx, dy, dz;
                if ((G.faceRotAngle != nullptr && G.faceRotAngle[f] != 0.0f) || G.faceShiftX != nullptr) {
                    dx = 2.0f * (ucfx - G.Cx[up]);
                    dy = 2.0f * (ucfy - G.Cy[up]);
                    dz = 2.0f * (ucfz - G.Cz[up]);
                } else {
                    dx = G.Cx[dn] - G.Cx[up];
                    dy = G.Cy[dn] - G.Cy[up];
                    dz = G.Cz[dn] - G.Cz[up];
                }
                float gu[9];
                for (int ii = 0; ii < 3; ++ii)
                    for (int jj = 0; jj < 3; ++jj) gu[ii * 3 + jj] = gradU[(ii * 3 + jj) * n + up];
                const float upx = U.x[up], upy = U.y[up], upz = U.z[up];
                const float dux = nx - upx, duy = ny - upy, duz = nz - upz;
                // wDown: linear interpolation weight of the downwind cell in the upwind frame
                const float wDown = (F >= 0.0f) ? (1.0f - w) : w;
                float qx = 0.0f, qy = 0.0f, qz = 0.0f;
                if (convScheme == 5) {
                    // limitedLinearV: OpenFOAM NVDVTVDV. r is a single scalar built from
                    // gradf = |U_dn-U_up|^2 and gradcf = (U_dn-U_up) . (d . gradU_up).
                    const float gdx = dx * gu[0] + dy * gu[1] + dz * gu[2];
                    const float gdy = dx * gu[3] + dy * gu[4] + dz * gu[5];
                    const float gdz = dx * gu[6] + dy * gu[7] + dz * gu[8];
                    const float gradf = dux * dux + duy * duy + duz * duz;
                    const float gradcf = dux * gdx + duy * gdy + duz * gdz;
                    const float lim = fvmcfd_tvd_limiter(5, fvmcfd_nvd_r(gradf, gradcf), convK);
                    qx = lim * dux; qy = lim * duy; qz = lim * duz;
                } else {
                    // OpenFOAM scalar limited schemes on vectors limit magSqr(|U|^2) (limitFuncs::magSqr)
                    const float g2x = 2.0f * (upx * gu[0] + upy * gu[3] + upz * gu[6]);
                    const float g2y = 2.0f * (upx * gu[1] + upy * gu[4] + upz * gu[7]);
                    const float g2z = 2.0f * (upx * gu[2] + upy * gu[5] + upz * gu[8]);
                    const float gradcf = dx * g2x + dy * g2y + dz * g2z;
                    const float gradf = (nx * nx + ny * ny + nz * nz) - (upx * upx + upy * upy + upz * upz);
                    const float lim = fvmcfd_tvd_limiter(convScheme, fvmcfd_nvd_r(gradf, gradcf), convK);
                    qx = lim * dux; qy = lim * duy; qz = lim * duz;
                }
                float exx = F * wDown * qx, eyy = F * wDown * qy, ezz = F * wDown * qz;
                if (isOwn && up == nb) cyc_to_owner(G, f, exx, eyy, ezz);
                if (!isOwn && up == o) cyc_to_nei(G, f, exx, eyy, ezz);
                if (isOwn) { rx -= exx; ry -= eyy; rz -= ezz; }
                else { rx += exx; ry += eyy; rz += ezz; }
            }
            if (isOwn) upper[f] = aPN; else lower[f] = aPN;
            if (G.faceRotAngle != nullptr && G.faceRotAngle[f] != 0.0f && aPN != 0.0f) {
                // deferred correction of the rotational coupling: matrix uses scalar aPN*U_other
                if (isOwn) {
                    float nx = U.x[nb], ny = U.y[nb], nz = U.z[nb];
                    cyc_to_owner(G, f, nx, ny, nz);
                    rx += aPN * (U.x[nb] - nx); ry += aPN * (U.y[nb] - ny); rz += aPN * (U.z[nb] - nz);
                } else {
                    float oxx = U.x[o], oyy = U.y[o], ozz = U.z[o];
                    cyc_to_nei(G, f, oxx, oyy, ozz);
                    rx += aPN * (U.x[o] - oxx); ry += aPN * (U.y[o] - oyy); rz += aPN * (U.z[o] - ozz);
                }
            }
        } else {
            const int bf = f - G.nIntFaces;
            const float F = phi[f];
            const float vf = U.vf[bf];
            d += F * (1.0f - vf);
            rx -= F * vf * U.refx[bf];
            ry -= F * vf * U.refy[bf];
            rz -= F * vf * U.refz[bf];
            const float nuB = nu + nutB[bf];
            const float D = nuB * G.magSf[f] * G.delta[f];
            d += D * vf;
            rx += D * vf * U.refx[bf];
            ry += D * vf * U.refy[bf];
            rz += D * vf * U.refz[bf];
            // explicit div(nuEff*dev2(T(grad(U)))) term on the boundary face
            {
                const float gxx = gradU[(0 * 3 + 0) * n + P], gxy = gradU[(0 * 3 + 1) * n + P], gxz = gradU[(0 * 3 + 2) * n + P];
                const float gyx = gradU[(1 * 3 + 0) * n + P], gyy = gradU[(1 * 3 + 1) * n + P], gyz = gradU[(1 * 3 + 2) * n + P];
                const float gzx = gradU[(2 * 3 + 0) * n + P], gzy = gradU[(2 * 3 + 1) * n + P], gzz = gradU[(2 * 3 + 2) * n + P];
                const float c23 = (2.0f / 3.0f) * (gxx + gyy + gzz);
                const float t0 = gxx * G.Sfx[f] + gyx * G.Sfy[f] + gzx * G.Sfz[f] - c23 * G.Sfx[f];
                const float t1 = gxy * G.Sfx[f] + gyy * G.Sfy[f] + gzy * G.Sfz[f] - c23 * G.Sfy[f];
                const float t2 = gxz * G.Sfx[f] + gyz * G.Sfy[f] + gzz * G.Sfz[f] - c23 * G.Sfz[f];
                rx += nuB * t0; ry += nuB * t1; rz += nuB * t2;
            }
        }
    }

    if (relax > 0.0f && relax != 1.0f) {
        const float d0 = d;
        const float c = (1.0f - relax) / relax;
        d = d0 / relax;
        rx += c * d0 * U.x[P];
        ry += c * d0 * U.y[P];
        rz += c * d0 * U.z[P];
    }
    diag[P] = d;
    rhsX[P] = rx; rhsY[P] = ry; rhsZ[P] = rz;
}

__global__ void k_make_solve_rhs(GpuGeom G, const float* rhsX, const float* rhsY, const float* rhsZ,
                                 const float* gradP, float* ox, float* oy, float* oz)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const int n = G.nCells;
    const float V = G.V[P];
    ox[P] = rhsX[P] - V * gradP[0 * n + P];
    oy[P] = rhsY[P] - V * gradP[1 * n + P];
    oz[P] = rhsZ[P] - V * gradP[2 * n + P];
}

__global__ void k_hbya(GpuGeom G, const float* Ux, const float* Uy, const float* Uz,
                       const float* diag, const float* upper, const float* lower,
                       const float* rhsX, const float* rhsY, const float* rhsZ,
                       float* Hx, float* Hy, float* Hz, float* rAU)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int f = G.cfFaces[idx];
        if (f >= G.nIntFaces) continue;
        const int o = G.owner[f], nb = G.neighbour[f];
        const bool isOwn = (o == P);
        const int N = isOwn ? nb : o;
        const float a = isOwn ? upper[f] : lower[f];
        ox += a * Ux[N]; oy += a * Uy[N]; oz += a * Uz[N];
    }
    const float d = diag[P];
    const float inv = 1.0f / fmaxf(d, 1e-30f);
    Hx[P] = (rhsX[P] - ox) * inv;
    Hy[P] = (rhsY[P] - oy) * inv;
    Hz[P] = (rhsZ[P] - oz) * inv;
    // OpenFOAM's UEqn.A() is diag/V, so rAU = 1/A = V/diag [s].
    rAU[P] = G.V[P] * inv;
}

__global__ void k_update_u(GpuGeom G, const float* Hx, const float* Hy, const float* Hz,
                           const float* rAU, const float* gradP, float* Ux, float* Uy, float* Uz)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const int n = G.nCells;
    Ux[P] = Hx[P] - rAU[P] * gradP[0 * n + P];
    Uy[P] = Hy[P] - rAU[P] * gradP[1 * n + P];
    Uz[P] = Hz[P] - rAU[P] * gradP[2 * n + P];
}

__device__ inline float fvmcfd_van_albada_weight(const GpuGeom& G, int f, const float* pFld,
                                                 const float* gradP, float F)
{
    if (F == 0.0f) return G.w[f];
    const int o = G.owner[f], nb = G.neighbour[f];
    const int n = G.nCells;
    const float gradf = pFld[nb] - pFld[o];
    const int up = (F > 0.0f) ? o : nb;
    const float dx = G.Cx[nb] - G.Cx[o], dy = G.Cy[nb] - G.Cy[o], dz = G.Cz[nb] - G.Cz[o];
    const float gradcf = dx * gradP[0 * n + up] + dy * gradP[1 * n + up] + dz * gradP[2 * n + up];
    float r;
    if (fabsf(gradf) < 1e-30f) r = 0.0f;
    else if (fabsf(gradcf) >= 1000.0f * fabsf(gradf))
        r = 2.0f * 1000.0f * copysignf(1.0f, gradcf) * copysignf(1.0f, gradf) - 1.0f;
    else
        r = 2.0f * (gradcf / gradf) - 1.0f;
    r = fmaxf(r, 0.0f);
    const float psi = r * (r + 1.0f) / (r * r + 1.0f);
    const float upw = (F > 0.0f) ? 1.0f : 0.0f;
    return psi * G.w[f] + (1.0f - psi) * upw;
}

__global__ void k_pressure_assemble(GpuGeom G, const float* rAU, const float* phiHbyA,
                                    const float* vfP, const float* refP, const float* gradP,
                                    float* diag, float* upper, float* lower, float* rhs,
                                    float* aface, const float* srcCell,
                                    const float* T, float Rgas, const float* pOld, float dt,
                                    const float* phid, float pAbs,
                                    const float* pField, float* wlimOut)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const int n = G.nCells;
    float dp = 0.0f, rp = 0.0f;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int f = G.cfFaces[idx];
        if (G.mask[f] == 0.0f) continue;
        if (f < G.nIntFaces) {
            const int o = G.owner[f], nb = G.neighbour[f];
            const bool isOwn = (o == P);
            const float w = G.w[f];
            const float rAUf = w * rAU[o] + (1.0f - w) * rAU[nb];
            const float a = rAUf * G.magSf[f] * G.delta[f];
            float ngx = gradP[0 * n + nb], ngy = gradP[1 * n + nb], ngz = gradP[2 * n + nb];
            cyc_to_owner(G, f, ngx, ngy, ngz);
            const float gpx = w * gradP[0 * n + o] + (1.0f - w) * ngx;
            const float gpy = w * gradP[1 * n + o] + (1.0f - w) * ngy;
            const float gpz = w * gradP[2 * n + o] + (1.0f - w) * ngz;
            const float corr = rAUf * (G.Kx[f] * gpx + G.Ky[f] * gpy + G.Kz[f] * gpz);
            dp += a;
            float uup = -a, llo = -a;
            if (phid) {
                // transonic term fvm::div(phid, p_abs), p_abs = p + pAbs; face weight from the
                // vanAlbada limited scheme (OF Gauss vanAlbada) instead of plain upwind
                const float F = phid[f];
                const float wf = (pField && wlimOut) ? fvmcfd_van_albada_weight(G, f, pField, gradP, F) : ((F >= 0.0f) ? 1.0f : 0.0f);
                if (isOwn) {
                    dp += F * wf; uup += F * (1.0f - wf); rp -= F * pAbs;
                    if (wlimOut) wlimOut[f] = wf;
                } else {
                    llo += -F * wf; dp += -F * (1.0f - wf); rp += F * pAbs;
                }
            }
            if (isOwn) {
                upper[f] = uup;
                if (aface) aface[f] = a;   // AGMG sign convention: A*x = diag*x - aface*x_nb
                rp += -phiHbyA[f] + corr;
            }
            else { lower[f] = llo; rp += phiHbyA[f] - corr; }
        } else {
            const int bf = f - G.nIntFaces;
            const float a = rAU[P] * G.magSf[f] * G.delta[f] * vfP[bf];
            dp += a;
            rp += a * refP[bf] - phiHbyA[f];
            if (phid) {
                const float F = phid[f];
                dp += F * (1.0f - vfP[bf]);
                rp -= F * (vfP[bf] * refP[bf] + pAbs);
            }
        }
    }
    if (srcCell) rp += srcCell[P];
    if (T) {
        const float psi = 1.0f / (Rgas * fmaxf(T[P], 1e-6f));
        const float a = psi * G.V[P] / dt;
        dp += a;
        rp += a * pOld[P];
    }
    diag[P] = dp;
    rhs[P] = rp;
}

__global__ void k_pin_pressure(float* diag, float* rhs, int refCell, float refValue)
{
    const float big = 1000.0f * fabsf(diag[refCell]) + 1e-30f;
    diag[refCell] += big;
    rhs[refCell] += big * refValue;
}

// ---------------------------------------------------------------------------
__global__ void k_scalar_assemble(GpuGeom G, GpuS S, const float* phi,
                                  const float* gradPhi, const float* diffCell,
                                  const float* srcExplicit, const float* sinkImplicit,
                                  float dt, int backward, float relax, int steady,
                                  int convScheme, float convK,
                                  float* diag, float* upper, float* lower, float* rhs, const float* rho, const float* rhoOld)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const int n = G.nCells;
    const float V = G.V[P];
    const float invdt = 1.0f / dt;
    float d = 0.0f, r = V * srcExplicit[P];
    d += V * sinkImplicit[P];
    if (!steady) {
        // conservative ddt(rho, phi) when rho is passed (compressible transport)
        const float rP = rho ? rho[P] : 1.0f;
        const float rOld = rhoOld ? rhoOld[P] : rP;
        if (!backward) {
            d += rP * V * invdt;
            r += rOld * V * invdt * S.old[P];
        } else {
            d += 1.5f * rP * V * invdt;
            r += V * invdt * (2.0f * rOld * S.old[P] - 0.5f * rOld * S.old2[P]);
        }
    }
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int f = G.cfFaces[idx];
        if (G.mask[f] == 0.0f) continue;
        if (f < G.nIntFaces) {
            const int o = G.owner[f], nb = G.neighbour[f];
            const bool isOwn = (o == P);
            const int N = isOwn ? nb : o;
            const float F = phi[f];
            const float FP = isOwn ? F : -F;
            const float w = G.w[f];
            float aPN = 0.0f;
            if (FP >= 0.0f) d += FP; else aPN += FP;
            const float gam = w * diffCell[o] + (1.0f - w) * diffCell[nb];
            const float D = gam * G.magSf[f] * G.delta[f];
            d += D; aPN -= D;
            float ngx2 = gradPhi[0 * n + nb], ngy2 = gradPhi[1 * n + nb], ngz2 = gradPhi[2 * n + nb];
            cyc_to_owner(G, f, ngx2, ngy2, ngz2);
            const float gx = w * gradPhi[0 * n + o] + (1.0f - w) * ngx2;
            const float gy = w * gradPhi[1 * n + o] + (1.0f - w) * ngy2;
            const float gz = w * gradPhi[2 * n + o] + (1.0f - w) * ngz2;
            const float corr = gam * (G.Kx[f] * gx + G.Ky[f] * gy + G.Kz[f] * gz);
            if (isOwn) r += corr; else r -= corr;
            // Limited scalar convection: upwind implicit part above + explicit deferred
            // correction F*(face_limited - face_upwind), the scalar analogue of the
            // momentum path (OpenFOAM Gauss <vanLeer|limitedLinear|limitedLinearV|Minmod|
            // SuperBee|vanAlbada>, plus linearUpwind and linear for completeness).
            if (convScheme != 0) {
                const int up = (F >= 0.0f) ? o : nb;
                const int dn = (F >= 0.0f) ? nb : o;
                // face centre expressed in the upwind cell's frame
                float ucfx = G.Cfx[f], ucfy = G.Cfy[f], ucfz = G.Cfz[f];
                if (up == nb) {
                    if (G.faceRotAngle != nullptr && G.faceRotAngle[f] != 0.0f) {
                        float rx, ry, rz;
                        rot_about_f(ucfx, ucfy, ucfz, G.faceRotAxX[f], G.faceRotAxY[f], G.faceRotAxZ[f],
                                    G.faceRotCx[f], G.faceRotCy[f], G.faceRotCz[f], G.faceRotAngle[f], rx, ry, rz);
                        ucfx = rx; ucfy = ry; ucfz = rz;
                    } else if (G.faceShiftX != nullptr) {
                        ucfx -= G.faceShiftX[f]; ucfy -= G.faceShiftY[f]; ucfz -= G.faceShiftZ[f];
                    }
                }
                float dx, dy, dz;
                if ((G.faceRotAngle != nullptr && G.faceRotAngle[f] != 0.0f) || G.faceShiftX != nullptr) {
                    dx = 2.0f * (ucfx - G.Cx[up]);
                    dy = 2.0f * (ucfy - G.Cy[up]);
                    dz = 2.0f * (ucfz - G.Cz[up]);
                } else {
                    dx = G.Cx[dn] - G.Cx[up];
                    dy = G.Cy[dn] - G.Cy[up];
                    dz = G.Cz[dn] - G.Cz[up];
                }
                const float upv = S.f[up], dnv = S.f[dn];
                const float wDown = (F >= 0.0f) ? (1.0f - w) : w;
                const float dPhi = dnv - upv;
                const float gradD = gradPhi[0 * n + up] * dx + gradPhi[1 * n + up] * dy
                                  + gradPhi[2 * n + up] * dz;
                float corrLim = 0.0f;
                if (convScheme == 1) corrLim = wDown * dPhi;        // linear (central)
                else if (convScheme == 2) corrLim = gradD;          // linearUpwind
                else {
                    const float lim = fvmcfd_tvd_limiter(convScheme, fvmcfd_nvd_r(dPhi, gradD), convK);
                    corrLim = wDown * lim * dPhi;
                }
                const float ex = F * corrLim;
                if (isOwn) r -= ex; else r += ex;
            }
            if (isOwn) upper[f] = aPN; else lower[f] = aPN;
        } else {
            const int bf = f - G.nIntFaces;
            const float F = phi[f];
            const float vf = S.vf[bf];
            d += F * (1.0f - vf);
            r -= F * vf * S.ref[bf];
            const float D = diffCell[P] * G.magSf[f] * G.delta[f];
            d += D * vf;
            r += D * vf * S.ref[bf];
        }
    }
    if (relax > 0.0f && relax != 1.0f) {
        const float d0 = d;
        const float c = (1.0f - relax) / relax;
        d = d0 / relax;
        r += c * d0 * S.f[P];
    }
    diag[P] = d;
    rhs[P] = r;
}

// ---------------------------------------------------------------------------
__global__ void k_les_smagorinsky(GpuGeom G, const float* gradU, const float* lesDelta,
                                  float cs, float* nut)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const int n = G.nCells;
    float g[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            g[i * 3 + j] = gradU[(i * 3 + j) * n + P];
    nut[P] = lesNutSmagorinsky(g, lesDelta[P], cs);
}

__global__ void k_les_wale(GpuGeom G, const float* gradU, const float* lesDelta,
                           float cw, float* nut)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const int n = G.nCells;
    float g[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            g[i * 3 + j] = gradU[(i * 3 + j) * n + P];
    nut[P] = lesNutWale(g, lesDelta[P], cw);
}

__global__ void k_sst_eval(GpuGeom G, const float* k, const float* omega, const float* nutOld,
                           const float* gradU, const float* gradK, const float* gradOmega, float nu,
                           float* nut, float* pk, float* gamma, float* beta,
                           float* alphaK, float* alphaOmega, float* pom, float* betaStarOmega,
                           float* betaOmega, float* crossDiff, float* gbyNuOut,
                           float* f23Out, float* sqrtS2Out)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const int n = G.nCells;
    float gU[9], gK[3], gW[3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            gU[3 * i + j] = gradU[(i * 3 + j) * n + P];
    for (int j = 0; j < 3; ++j) {
        gK[j] = gradK[j * n + P];
        gW[j] = gradOmega[j * n + P];
    }
    const SstCoeffs c;
    const SstCell s = sstEvaluateCell(k[P], omega[P], G.wallDist[P], nu, gU, gK, gW, c);
    // OpenFOAM uses the lagged nut for G = nut*GbyNu (then corrects nut after solving).
    const float Gv = nutOld[P] * s.GbyNu;
    const float Pk = fminf(Gv, c.c1 * c.betaStar * fmaxf(k[P], 1e-20f) * fmaxf(omega[P], 1e-20f));
    nut[P] = fmaxf(s.nut, 0.0f);
    pk[P] = Pk;
    gamma[P] = s.gamma;
    beta[P] = s.beta;
    alphaK[P] = s.alphaK;
    alphaOmega[P] = s.alphaOmega;
    pom[P] = s.Pomega;
    betaStarOmega[P] = s.betaStarOmega;
    betaOmega[P] = s.betaOmega;
    crossDiff[P] = s.crossDiff;
    gbyNuOut[P] = s.GbyNu;
    f23Out[P] = s.F23;
    sqrtS2Out[P] = s.sqrtS2;
}

__global__ void k_sst_sources(GpuGeom G, const float* k, const float* omega,
                              const float* pk, const float* gamma, const float* beta,
                              const float* pom, const float* betaStarOmega, const float* betaOmega,
                              const float* crossDiff, const float* gbyNu, const float* divU,
                              float* srcK, float* sinkK, float* srcOmega, float* sinkOmega)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    (void)beta; (void)gbyNu;
    const float w = fmaxf(omega[P], 1e-20f);
    // OpenFOAM kOmegaSST: RHS carries -fvm::SuSp((2/3)*divU, k) and
    // -fvm::SuSp((2/3)*gamma*divU, omega). Moving to the LHS (as the library does):
    // positive coefficient -> implicit sink; negative coefficient -> explicit source.
    const float ck = (2.0f / 3.0f) * divU[P];
    const float cOm = (2.0f / 3.0f) * gamma[P] * divU[P];
    srcK[P] = pk[P] + fmaxf(-ck * k[P], 0.0f);
    sinkK[P] = betaStarOmega[P] + fmaxf(ck, 0.0f);
    srcOmega[P] = pom[P] + (crossDiff[P] >= 0.0f ? crossDiff[P] : 0.0f) + fmaxf(-cOm * w, 0.0f);
    sinkOmega[P] = betaOmega[P] + (crossDiff[P] < 0.0f ? (-crossDiff[P] / w) : 0.0f) + fmaxf(cOm, 0.0f);
}

__global__ void k_omega_wall_cells(GpuGeom G, const int* bcTypeOmega, const float* k,
                                   float nu, float* omega)
{
    const long long bf = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (bf >= G.nBFaces) return;
    if (bcTypeOmega[bf] != BCS_OMEGAWALL) return;
    const int f = G.nIntFaces + (int)bf;
    const int P = G.owner[f];
    omega[P] = omegaWallValue(k[P], G.wallDist[P], nu);
}

__global__ void k_nut_boundary(GpuGeom G, const int* bcTypeNut, const float* nut, const float* k, float nu,
                               const float* Ux, const float* Uy, const float* Uz,
                               const float* Ubx, const float* Uby, const float* Ubz,
                               float* nutB, const float* ksB, const float* csB)
{
    const long long bf = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (bf >= G.nBFaces) return;
    const int f = G.nIntFaces + (int)bf;
    const int P = G.owner[f];
    const int ty = bcTypeNut[bf];
    if (ty == BCN_WALL) { nutB[bf] = nutLowReWallValue(); return; }
    if (ty == BCN_NUTK) { nutB[bf] = nutkWallValueFromK(k[P], G.wallDist[P], nu); return; }
    if (ty == BCN_NUTKROUGH) {
        // OpenFOAM nutkRoughWallFunction: KsPlus-dependent E, EDA sinon-log E(KsPlus)
        const float Cmu25 = powf(0.09f, 0.25f);
        const float uStar = Cmu25 * sqrtf(fmaxf(k[P], 0.0f));
        const float ks = ksB ? ksB[bf] : 0.0f;
        const float cs = csB ? csB[bf] : 0.0f;
        const float KsPlus = uStar * ks / fmaxf(nu, 1e-30f);
        const float E0 = 9.8f;
        float E;
        if (KsPlus < 2.25f) E = E0;
        else if (KsPlus < 90.0f) {
            const float base = (KsPlus - 2.25f) / 87.75f + cs * KsPlus;
            const float ex = sinf(0.4258f * (logf(KsPlus) - 0.811f));
            E = E0 / powf(fmaxf(base, 1e-12f), ex);
        } else E = E0 / (1.0f + fmaxf(cs * KsPlus, 0.0f));
        const float yPlusMin = 2.718281828f / E;
        const float yPlus = fmaxf(uStar * G.wallDist[P] / fmaxf(nu, 1e-30f), yPlusMin);
        const float nw = nu * fmaxf(yPlus * 0.41f / logf(E * yPlus) - 1.0f, 0.0f);
        const float old = nutB[bf];
        nutB[bf] = fmaxf(fminf(nw, fmaxf(2.0f * old, nu)), 0.5f * old);
        return;
    }
    if (ty == BCN_NUTU) {
        // OpenFOAM nutUWallFunction: yPlus from Re = magUp*y/nu, iterate
        const float dUx = Ux[P] - Ubx[bf], dUy = Uy[P] - Uby[bf], dUz = Uz[P] - Ubz[bf];
        const float magUp = sqrtf(dUx * dUx + dUy * dUy + dUz * dUz);
        const float y = G.wallDist[P];
        const float yPlusLam = omegaWallYPlusLam(0.41f, 9.8f);
        const float Re = magUp * y / nu;
        float yp = yPlusLam;
        int iter = 0;
        do {
            const float last = yp;
            if (yp > yPlusLam) yp = (0.41f * Re + yp) / (1.0f + logf(9.8f * yp));
            else yp = sqrtf(fmaxf(Re, 0.0f));
            if (fabsf((yp - last) / yPlusLam) <= 0.0001f) break;
        } while (++iter < 20);
        nutB[bf] = (yp > yPlusLam) ? fmaxf(nu * (yp * 0.41f / fmaxf(logf(9.8f * yp), 1e-20f) - 1.0f), 0.0f) : 0.0f;
        return;
    }
    if (ty == BCN_SPALDING) {
        // OpenFOAM nutUSpaldingWallFunctionFvPatchScalarField::nut()/calcUTau()
        // magUp = |U_cell - U_wall|, magGradU = |Uw.snGrad()|, y = wallDist[P]
        const float dUx = Ux[P] - Ubx[bf], dUy = Uy[P] - Uby[bf], dUz = Uz[P] - Ubz[bf];
        const float magUp = sqrtf(dUx * dUx + dUy * dUy + dUz * dUz);
        const float magGradU = magUp * G.delta[f];
        const float y = G.wallDist[P];
        const float kappa = 0.41f, E = 9.8f;
        float ut = sqrtf(fmaxf((nut[P] + nu) * magGradU, 0.0f));
        if (ut > 1e-12f) {
            int iter = 0;
            float err = 1e30f;
            do {
                const float kUu = fminf(kappa * magUp / ut, 50.0f);
                const float fkUu = expf(kUu) - 1.0f - kUu * (1.0f + 0.5f * kUu);
                const float f = -ut * y / nu + magUp / ut + (1.0f / E) * (fkUu - (1.0f / 6.0f) * kUu * kUu * kUu);
                const float df = y / nu + magUp / (ut * ut) + (1.0f / E) * kUu * fkUu / ut;
                const float utNew = ut + f / df;
                err = fabsf((ut - utNew) / ut);
                ut = utNew;
            } while (ut > 1e-12f && err > 0.01f && ++iter < 10);
            if (!(ut > 0.0f)) ut = 0.0f;
        } else ut = 0.0f;
        nutB[bf] = fmaxf(ut * ut / (magGradU + 1e-30f) - nu, 0.0f);
        return;
    }
    nutB[bf] = nut[P];
}

__global__ void k_sst_bounds(GpuGeom G, float* k, float* omega, float nu, float kMin)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    k[P] = fmaxf(k[P], kMin);
    omega[P] = fmaxf(omega[P], k[P] / (1e5f * nu));
}

__global__ void k_k_sources(GpuGeom G, const float* k, const float* omega, const float* gbyNu,
                            const float* nutOld, const float* divU, float* srcK, float* sinkK)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const float kk = fmaxf(k[P], 1e-20f), ww = fmaxf(omega[P], 1e-20f);
    const float Gv = nutOld[P] * gbyNu[P];
    const float ck = (2.0f / 3.0f) * divU[P];
    srcK[P] = fminf(Gv, 10.0f * 0.09f * kk * ww) + fmaxf(-ck * kk, 0.0f);
    sinkK[P] = 0.09f * ww + fmaxf(ck, 0.0f);
}

// OpenFOAM correctNut(S2, F23) is called after solving k/omega with the F23 and S2
// computed BEFORE the solves: nut = a1*k/max(a1*omega, b1*F23*sqrt(S2)).
__global__ void k_nut_final(GpuGeom G, const float* k, const float* omega, const float* f23,
                            const float* sqrtS2, float a1, float b1, float* nut)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const float den = fmaxf(a1 * omega[P], b1 * f23[P] * sqrtS2[P]);
    nut[P] = (den > 1e-20f) ? (a1 * k[P] / den) : 0.0f;
}

// div(U) from the ABSOLUTE flux phi + phiG (OpenFOAM: fvc::div(fvc::absolute(phi, U))).
__global__ void k_divu_abs(GpuGeom G, const float* phi, const float* phiG, float* divU, const float* rho)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    float d = 0.0f;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int f = G.cfFaces[idx];
        if (f < G.nIntFaces) d += (G.owner[f] == (int)P ? 1.0f : -1.0f) * (phi[f] + phiG[f]);
        else d += phi[f] + phiG[f];
    }
    divU[P] = d / (fmaxf(G.V[P], 1e-30f) * (rho ? fmaxf(rho[P], 1e-30f) : 1.0f));
}

// OpenFOAM CoNum: 0.5 * dt * max_cell( sum_faces |phi_f| / V ). One block, grid-stride.
__global__ void k_courant_max(GpuGeom G, const float* __restrict__ phi, float dt,
                              float* __restrict__ out)
{
    __shared__ float sm[256];
    const int tid = threadIdx.x;
    float mx = 0.0f;
    for (int P = tid; P < G.nCells; P += blockDim.x) {
        float s = 0.0f;
        for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) s += fabsf(phi[G.cfFaces[idx]]);
        const float co = 0.5f * dt * s / fmaxf(G.V[P], 1e-30f);
        mx = fmaxf(mx, co);
    }
    sm[tid] = mx;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sm[tid] = fmaxf(sm[tid], sm[tid + off]);
        __syncthreads();
    }
    if (tid == 0) *out = sm[0];
}

// OpenFOAM omegaWallFunction: setValues() on wall-adjacent cells. Replace the row
// (diag kept, off-diagonals of the pinned cell zeroed) and fix omega = omegaWallValue.
__global__ void k_pin_omega_cells(GpuGeom G, const int* omegaWallCell, const float* k,
                                  float nu, float* diag, float* upper, float* lower, float* rhs)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    if (omegaWallCell[P] == 0) return;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int f = G.cfFaces[idx];
        if (f >= G.nIntFaces) continue;
        if (G.owner[f] == (int)P) upper[f] = 0.0f; else lower[f] = 0.0f;
    }
    const float d0 = diag[P];
    const float wv = omegaWallValue(k[P], G.wallDist[P], nu);
    diag[P] = d0;
    rhs[P] = d0 * wv;
}

__global__ void k_nu_plus_nut(const float* alpha, const float* nut, float nu, float* out, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nu + alpha[i] * nut[i];
}

// ---------------------------------------------------------------------------
// Standard k-epsilon (OpenFOAM-12 kEpsilon): Cmu=0.09, C1=1.44, C2=1.92, C3=0,
// sigmak=1.0, sigmaEps=1.3. GbyNu = dev(twoSymm(gradU)) && gradU = S2 - (2/3)divU^2,
// G = nutOld*GbyNu (production from the lagged nut, as in kEpsilon.C).
__global__ void k_ke_gby_nu(GpuGeom G, const float* gradU, const float* nutOld,
                            float* gbyNu, float* gProd)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const int n = G.nCells;
    float divU = 0.0f, S2 = 0.0f;
    for (int i = 0; i < 3; ++i) divU += gradU[(i * 3 + i) * n + P];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const float sij = 0.5f * (gradU[(i * 3 + j) * n + P] + gradU[(j * 3 + i) * n + P]);
            S2 += sij * sij;
        }
    }
    S2 = 2.0f * S2;
    const float g = S2 - (2.0f / 3.0f) * divU * divU;
    gbyNu[P] = g;
    gProd[P] = nutOld[P] * g;
}

// epsilonWallFunction (OpenFOAM-12): epsilon and G in wall-adjacent cells.
//   yPlus = Cmu^0.25*y*sqrt(k)/nu, yPlusLam = yPlusLam(kappa, E)
//   yPlus >  yPlusLam: G = (nutw+nu)*|dU/dn|*Cmu^0.25*sqrt(k)/(kappa*y),
//                      eps = Cmu^0.75*k^1.5/(kappa*y)
//   yPlus <= yPlusLam: G = 0, eps = 2*k*nu/y^2
__device__ inline float fvmcfd_eps_wall_value(float kCell, float y, float nu)
{
    const float kSafe = fmaxf(kCell, 1e-20f);
    const float ySafe = fmaxf(y, 1e-12f);
    const float nuSafe = fmaxf(nu, 1e-30f);
    const float Cmu25 = powf(0.09f, 0.25f);
    const float Cmu75 = powf(0.09f, 0.75f);
    const float yPlus = Cmu25 * ySafe * sqrtf(kSafe) / nuSafe;
    if (yPlus > omegaWallYPlusLam(0.41f, 9.8f))
        return Cmu75 * kSafe * sqrtf(kSafe) / (0.41f * ySafe);
    return 2.0f * kSafe * nuSafe / (ySafe * ySafe);
}

__global__ void k_ke_wall_cells(GpuGeom G, const int* bcTypeEps, const float* k, float* eps,
                                const float* nutB, const float* Ux, const float* Uy, const float* Uz,
                                const float* Ubx, const float* Uby, const float* Ubz,
                                float nu, float* gProd)
{
    const long long bf = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (bf >= G.nBFaces) return;
    if (bcTypeEps[bf] != BCS_OMEGAWALL) return;
    const int f = G.nIntFaces + (int)bf;
    const int P = G.owner[f];
    const float kk = fmaxf(k[P], 1e-20f);
    const float y = fmaxf(G.wallDist[P], 1e-12f);
    const float nuSafe = fmaxf(nu, 1e-30f);
    const float Cmu25 = powf(0.09f, 0.25f);
    const float yPlus = Cmu25 * y * sqrtf(kk) / nuSafe;
    eps[P] = fvmcfd_eps_wall_value(kk, y, nu);
    if (yPlus > omegaWallYPlusLam(0.41f, 9.8f)) {
        const float dux = Ux[P] - Ubx[bf], duy = Uy[P] - Uby[bf], duz = Uz[P] - Ubz[bf];
        const float magGradUw = sqrtf(dux * dux + duy * duy + duz * duz) * G.delta[f];
        gProd[P] = (fmaxf(nutB[bf], 0.0f) + nuSafe) * magGradUw * Cmu25 * sqrtf(kk) / (0.41f * y);
    } else {
        gProd[P] = 0.0f;
    }
}

__global__ void k_ke_eps_sources(GpuGeom G, const float* k, const float* eps, const float* gProd,
                                 const float* divU, float* srcEps, float* sinkEps,
                                 float C1, float C2, float C3)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const float kk = fmaxf(k[P], 1e-20f), ee = fmaxf(eps[P], 1e-20f);
    const float Gv = gProd[P];
    // RHS: C1*G*eps/k - SuSp((2/3*C1 - C3)*divU, eps) - Sp(C2*eps/k, eps)
    const float a = ((2.0f / 3.0f) * C1 - C3) * divU[P];
    srcEps[P] = C1 * Gv * ee / kk + fmaxf(-a * ee, 0.0f);
    sinkEps[P] = C2 * ee / kk + fmaxf(a, 0.0f);
}

__global__ void k_ke_k_sources(GpuGeom G, const float* k, const float* eps, const float* gProd,
                               const float* divU, float* srcK, float* sinkK)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const float kk = fmaxf(k[P], 1e-20f), ee = fmaxf(eps[P], 1e-20f);
    // RHS: G - SuSp((2/3)*divU, k) - Sp(eps/k, k)
    const float ck = (2.0f / 3.0f) * divU[P];
    srcK[P] = gProd[P] + fmaxf(-ck * kk, 0.0f);
    sinkK[P] = ee / kk + fmaxf(ck, 0.0f);
}

__global__ void k_ke_bounds(GpuGeom G, float* k, float* eps, float nu, float kMin)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    k[P] = fmaxf(k[P], kMin);
    // kEpsilon::boundEpsilon(): eps >= Cmu*k^2/(nutMaxCoeff*nu)
    eps[P] = fmaxf(eps[P], 0.09f * k[P] * k[P] / (1e5f * fmaxf(nu, 1e-30f)));
}

__global__ void k_ke_nut(GpuGeom G, const float* k, const float* eps, float* nut)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const float ee = fmaxf(eps[P], 1e-20f);
    nut[P] = 0.09f * k[P] * k[P] / ee;
}

// epsilonWallFunction matrix manipulation: fix eps in wall-adjacent cells (same
// setValues() semantics as k_pin_omega_cells).
__global__ void k_pin_epsilon_cells(GpuGeom G, const int* epsWallCell, const float* k,
                                    float nu, float* diag, float* upper, float* lower, float* rhs)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    if (epsWallCell[P] == 0) return;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int f = G.cfFaces[idx];
        if (f >= G.nIntFaces) continue;
        if (G.owner[f] == (int)P) upper[f] = 0.0f; else lower[f] = 0.0f;
    }
    const float d0 = diag[P];
    const float wv = fvmcfd_eps_wall_value(k[P], G.wallDist[P], nu);
    rhs[P] = d0 * wv;
}

// ---------------------------------------------------------------------------
// Spalart-Allmaras (OpenFOAM-12 SpalartAllmaras):
//   chi = nuTilda/nu, fv1 = chi^3/(chi^3+Cv1^3), fv2 = 1 - chi/(1+chi*fv1)
//   Omega = sqrt(2)*mag(skew(gradU))
//   Stilda = max(Omega + fv2*nuTilda/(kappa^2 y^2), Cs*Omega)
//   r = min(nuTilda/(Stilda*kappa^2 y^2), 10), g = r + Cw2*(r^6-r)
//   fw = g*((1+Cw3^6)/(g^6+Cw3^6))^(1/6)
//   nut = fv1*nuTilda
//   ddt(nuTilda)+div(phi,nuTilda)-laplacian((nu+nuTilda)/sigmaNut,nuTilda)
//     - (Cb2/sigmaNut)*|grad(nuTilda)|^2 == Cb1*Stilda*nuTilda - Sp(Cw1*fw*nuTilda/y^2, nuTilda)
__global__ void k_sa_eval(GpuGeom G, const float* nuTilda, const float* gradU, const float* gradNuTilda,
                          float nu, float* nut, float* src, float* sink, float* diff)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const int n = G.nCells;
    const float Cb1 = 0.1355f, Cb2 = 0.622f, sigmaNut = 0.66666f, kappa = 0.41f;
    const float Cw1 = Cb1 / (kappa * kappa) + (1.0f + Cb2) / sigmaNut;
    const float Cw2 = 0.3f, Cw3 = 2.0f, Cv1 = 7.1f, Cs = 0.3f;
    const float nuSafe = fmaxf(nu, 1e-30f);
    const float nt = fmaxf(nuTilda[P], 0.0f);
    const float chi = nt / nuSafe;
    const float chi3 = chi * chi * chi;
    const float fv1 = chi3 / (chi3 + Cv1 * Cv1 * Cv1);
    const float fv2 = 1.0f - chi / (1.0f + chi * fv1);
    // gradU[(i*3+j)*n+P] = dU_i/dx_j; sqrt(2)*mag(skew(gradU))
    const float a01 = gradU[(0 * 3 + 1) * n + P], a02 = gradU[(0 * 3 + 2) * n + P];
    const float a10 = gradU[(1 * 3 + 0) * n + P], a12 = gradU[(1 * 3 + 2) * n + P];
    const float a20 = gradU[(2 * 3 + 0) * n + P], a21 = gradU[(2 * 3 + 1) * n + P];
    const float Omega = sqrtf((a01 - a10) * (a01 - a10) + (a02 - a20) * (a02 - a20)
                              + (a12 - a21) * (a12 - a21));
    const float y = fmaxf(G.wallDist[P], 1e-12f);
    const float y2 = y * y;
    const float kd2 = kappa * kappa * y2;
    const float Stilda = fmaxf(Omega + fv2 * nt / kd2, Cs * Omega);
    const float Ssafe = fmaxf(Stilda, 1e-30f);
    const float r = fminf(nt / (Ssafe * kd2), 10.0f);
    const float r2 = r * r, r4 = r2 * r2, r6 = r4 * r2;
    const float g = r + Cw2 * (r6 - r);
    const float g2 = g * g, g4 = g2 * g2, g6 = g4 * g2;
    const float Cw3_6 = Cw3 * Cw3 * Cw3 * Cw3 * Cw3 * Cw3;
    const float fw = g * powf((1.0f + Cw3_6) / (g6 + Cw3_6), 1.0f / 6.0f);
    const float gx = gradNuTilda[0 * n + P], gy = gradNuTilda[1 * n + P], gz = gradNuTilda[2 * n + P];
    nut[P] = fv1 * nt;
    src[P] = Cb1 * Stilda * nt + (Cb2 / sigmaNut) * (gx * gx + gy * gy + gz * gz);
    sink[P] = Cw1 * fw * nt / y2;
    diff[P] = (nt + nu) / sigmaNut;
}

// OpenFOAM bound(nuTilda, 0) after the solve.
__global__ void k_sa_bound(GpuGeom G, float* nuTilda)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    nuTilda[P] = fmaxf(nuTilda[P], 0.0f);
}

__global__ void k_add_const(const float* a, float c, float* out, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + c;
}

// ---------------------------------------------------------------------------
__global__ void k_force_faces(GpuGeom G, const float* pb, const float* Ux, const float* Uy,
                              const float* Uz, const float* Ubx, const float* Uby, const float* Ubz,
                              const float* gradU, const float* nuEffCell, const float* nutB,
                              float nu, float rho, const float* CofR, const int* forceMask, int mode,
                              float* fx, float* fy, float* fz, float* mx, float* my, float* mz,
                              const float* rhoCell)
{
    const long long bf = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (bf >= G.nBFaces) return;
    if (forceMask[bf] == 0) {
        fx[bf] = fy[bf] = fz[bf] = mx[bf] = my[bf] = mz[bf] = 0.0f;
        return;
    }
    const int f = G.nIntFaces + (int)bf;
    const int P = G.owner[f];
    const int n = G.nCells;
    const float ms = G.magSf[f];
    const float inv = ms > 0.0f ? 1.0f / ms : 0.0f;
    const float nx = G.Sfx[f] * inv, ny = G.Sfy[f] * inv, nz = G.Sfz[f] * inv;
    // OpenFOAM boundary snGrad: (phi_b - phi_P) * nonOrthDeltaCoeff (no boundary non-orth correction)
    const float deltaB = G.delta[f];
    const float snx = (Ubx[bf] - Ux[P]) * deltaB;
    const float sny = (Uby[bf] - Uy[P]) * deltaB;
    const float snz = (Ubz[bf] - Uz[P]) * deltaB;
    float gf[3][3];
    for (int i = 0; i < 3; ++i) {
        const float gix = gradU[(i * 3 + 0) * n + P];
        const float giy = gradU[(i * 3 + 1) * n + P];
        const float giz = gradU[(i * 3 + 2) * n + P];
        const float gdotn = gix * nx + giy * ny + giz * nz;
        const float sni = i == 0 ? snx : (i == 1 ? sny : snz);
        const float d = sni - gdotn;
        gf[i][0] = gix + d * nx;
        gf[i][1] = giy + d * ny;
        gf[i][2] = giz + d * nz;
    }
    const float tr = gf[0][0] + gf[1][1] + gf[2][2];
    const float rhoP = rhoCell ? rhoCell[P] : rho;
    const float mu = rhoP * (nu + nutB[bf]);
    float tx = 0.0f, ty = 0.0f, tz = 0.0f;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const float dev2 = gf[i][j] + gf[j][i] - (i == j ? (2.0f / 3.0f) * tr : 0.0f);
            const float sfj = j == 0 ? G.Sfx[f] : (j == 1 ? G.Sfy[f] : G.Sfz[f]);
            const float term = -mu * dev2 * sfj;
            if (i == 0) tx += term; else if (i == 1) ty += term; else tz += term;
        }
    }
    const float pfx = rhoP * pb[bf] * G.Sfx[f];
    const float pfy = rhoP * pb[bf] * G.Sfy[f];
    const float pfz = rhoP * pb[bf] * G.Sfz[f];
    float Fx = 0.0f, Fy = 0.0f, Fz = 0.0f;
    if (mode != 2) { Fx += pfx; Fy += pfy; Fz += pfz; }
    if (mode != 1) { Fx += tx; Fy += ty; Fz += tz; }
    const float dx = G.Cfx[f] - CofR[0], dy = G.Cfy[f] - CofR[1], dz = G.Cfz[f] - CofR[2];
    fx[bf] = Fx; fy[bf] = Fy; fz[bf] = Fz;
    mx[bf] = dy * Fz - dz * Fy;
    my[bf] = dz * Fx - dx * Fz;
    mz[bf] = dx * Fy - dy * Fx;
}

// ---------------------------------------------------------------------------
__global__ void k_force_sum(const float* fx, const float* fy, const float* fz,
                            const float* mx, const float* my, const float* mz,
                            long long n, float* out6)
{
    __shared__ float s[6][256];
    const int tid = threadIdx.x;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    for (long long i = tid; i < n; i += blockDim.x) {
        a0 += fx[i]; a1 += fy[i]; a2 += fz[i]; a3 += mx[i]; a4 += my[i]; a5 += mz[i];
    }
    s[0][tid] = a0; s[1][tid] = a1; s[2][tid] = a2; s[3][tid] = a3; s[4][tid] = a4; s[5][tid] = a5;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            for (int c = 0; c < 6; ++c) s[c][tid] += s[c][tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out6[0] = s[0][0]; out6[1] = s[1][0]; out6[2] = s[2][0];
        out6[3] = s[3][0]; out6[4] = s[4][0]; out6[5] = s[5][0];
    }
}

__global__ void k_fill(float* dst, float v, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = v;
}
__global__ void k_copy(const float* src, float* dst, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}
__global__ void k_negate_copy(const float* src, float* dst, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = -src[i];
}

}  // namespace

// ---------------------------------------------------------------------------
void launch_rotate_geometry(const float* axis, const float* origin, float theta,
                            int nFaces, int nCells,
                            const float* cf0x, const float* cf0y, const float* cf0z,
                            float* cfx, float* cfy, float* cfz,
                            const float* sf0x, const float* sf0y, const float* sf0z,
                            float* sfx, float* sfy, float* sfz,
                            const float* k0x, const float* k0y, const float* k0z,
                            float* kx, float* ky, float* kz,
                            const float* c0x, const float* c0y, const float* c0z,
                            float* cx, float* cy, float* cz)
{
    const float ax = axis[0], ay = axis[1], az = axis[2];
    const float len = sqrtf(ax * ax + ay * ay + az * az);
    const float inv = len > 0.0f ? 1.0f / len : 0.0f;
    Rot r;
    r.ax = ax * inv; r.ay = ay * inv; r.az = az * inv;
    r.c = cosf(theta); r.s = sinf(theta); r.omc = 1.0f - r.c;
    const float ox = origin[0], oy = origin[1], oz = origin[2];
    if (nFaces > 0) {
        const int g = gridFor(nFaces);
        k_rot_pos<<<g, kBlock>>>(nFaces, r, ox, oy, oz, cf0x, cf0y, cf0z, cfx, cfy, cfz);
        k_rot_vec<<<g, kBlock>>>(nFaces, r, sf0x, sf0y, sf0z, sfx, sfy, sfz);
        k_rot_vec<<<g, kBlock>>>(nFaces, r, k0x, k0y, k0z, kx, ky, kz);
    }
    if (nCells > 0) {
        k_rot_pos<<<gridFor(nCells), kBlock>>>(nCells, r, ox, oy, oz, c0x, c0y, c0z, cx, cy, cz);
    }
}

__global__ void k_translate_pos(int n, float dx, float dy, float dz,
                                const float* x0, const float* y0, const float* z0,
                                float* x, float* y, float* z)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = x0[i] + dx; y[i] = y0[i] + dy; z[i] = z0[i] + dz;
}

void launch_translate_geometry(float dx, float dy, float dz, int nFaces, int nCells,
                              const float* cf0x, const float* cf0y, const float* cf0z,
                              float* cfx, float* cfy, float* cfz,
                              const float* sf0x, const float* sf0y, const float* sf0z,
                              float* sfx, float* sfy, float* sfz,
                              const float* k0x, const float* k0y, const float* k0z,
                              float* kx, float* ky, float* kz,
                              const float* c0x, const float* c0y, const float* c0z,
                              float* cx, float* cy, float* cz)
{
    if (nFaces > 0) {
        const int g = gridFor(nFaces);
        k_translate_pos<<<g, kBlock>>>(nFaces, dx, dy, dz, cf0x, cf0y, cf0z, cfx, cfy, cfz);
        launch_copy(sf0x, sfx, nFaces); launch_copy(sf0y, sfy, nFaces); launch_copy(sf0z, sfz, nFaces);
        launch_copy(k0x, kx, nFaces); launch_copy(k0y, ky, nFaces); launch_copy(k0z, kz, nFaces);
    }
    if (nCells > 0) {
        k_translate_pos<<<gridFor(nCells), kBlock>>>(nCells, dx, dy, dz, c0x, c0y, c0z, cx, cy, cz);
    }
}

__global__ void k_mesh_velocity_translate(GpuGeom G, float vx, float vy, float vz,
                                          float* phiG, float* ugx, float* ugy, float* ugz)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= G.nFaces) return;
    phiG[i] = vx * G.Sfx[i] + vy * G.Sfy[i] + vz * G.Sfz[i];
    if (i >= G.nIntFaces) {
        const int bf = (int)(i - G.nIntFaces);
        ugx[bf] = vx; ugy[bf] = vy; ugz[bf] = vz;
    }
}

void launch_mesh_velocity_translate(const GpuGeom& G, float vx, float vy, float vz,
                                    float* phiG, float* ugx, float* ugy, float* ugz)
{
    k_mesh_velocity_translate<<<gridFor(G.nFaces), kBlock>>>(G, vx, vy, vz, phiG, ugx, ugy, ugz);
}

void launch_mesh_velocity(const GpuGeom& G, const float* omega, const float* origin,
                          float* phiG, float* ugx, float* ugy, float* ugz)
{
    k_mesh_velocity<<<gridFor(G.nFaces), kBlock>>>(G, omega[0], omega[1], omega[2],
                                                    origin[0], origin[1], origin[2],
                                                    phiG, ugx, ugy, ugz);
}

void launch_bc_u(const GpuGeom& G, const int* bcType,
                 const float* inRefx, const float* inRefy, const float* inRefz,
                 const float* Ux, const float* Uy, const float* Uz,
                 float* Ubx, float* Uby, float* Ubz,
                 float* vfU, float* refUx, float* refUy, float* refUz,
                 const float* phi, const float* ugx, const float* ugy, const float* ugz,
                 const float* rhoFace)
{
    k_bc_u<<<gridFor(G.nBFaces), kBlock>>>(G, bcType, inRefx, inRefy, inRefz,
                                           Ux, Uy, Uz, Ubx, Uby, Ubz, vfU, refUx, refUy, refUz,
                                           phi, ugx, ugy, ugz, rhoFace);
}

void launch_bc_p(const GpuGeom& G, const int* bcType, const float* inRef,
                 const float* p, float* pb, float* vfP, float* refP,
                 const float* Ux, const float* Uy, const float* Uz,
                 const float* Ubx, const float* Uby, const float* Ubz, float rho,
                 const float* rhoFace)
{
    k_bc_p<<<gridFor(G.nBFaces), kBlock>>>(G, bcType, inRef, p, pb, vfP, refP,
                                           Ux, Uy, Uz, Ubx, Uby, Ubz, rho, rhoFace);
}

void launch_bc_scalar(const GpuGeom& G, const int* bcType, const float* inRef,
                      const float* f, float* fb, float* vf, float* ref, const float* phi)
{
    k_bc_scalar<<<gridFor(G.nBFaces), kBlock>>>(G, bcType, inRef, f, fb, vf, ref, phi);
}

void launch_phi_from_u(const GpuGeom& G, const float* Ux, const float* Uy, const float* Uz,
                       const float* Ubx, const float* Uby, const float* Ubz, float* phi)
{
    k_phi_from_u<<<gridFor(G.nFaces), kBlock>>>(G, Ux, Uy, Uz, Ubx, Uby, Ubz, phi);
}

void launch_phi_abs_from_u(const GpuGeom& G, const float* Ux, const float* Uy, const float* Uz,
                           const float* Ubx, const float* Uby, const float* Ubz, float* phiAbs)
{
    k_phi_abs_from_u<<<gridFor(G.nFaces), kBlock>>>(G, Ux, Uy, Uz, Ubx, Uby, Ubz, phiAbs);
}

void launch_phi_sub_mesh(const GpuGeom& G, float* phi, const float* phiG)
{
    k_phi_sub_mesh<<<gridFor(G.nFaces), kBlock>>>(G, phi, phiG);
}

void launch_phi_divergence(const GpuGeom& G, const float* phi, float* div)
{
    k_phi_divergence<<<gridFor(G.nCells), kBlock>>>(G, phi, div);
}

void launch_phi_hbya(const GpuGeom& G, const float* Hx, const float* Hy, const float* Hz,
                     const float* Ubx, const float* Uby, const float* Ubz,
                     const float* Uox, const float* Uoy, const float* Uoz,
                     const float* phiOld, const float* phiGoldOld, const float* rAU,
                     float dt, int useDdtCorr, float* phiHbyA)
{
    k_phi_hbya<<<gridFor(G.nFaces), kBlock>>>(G, Hx, Hy, Hz, Ubx, Uby, Ubz,
                                              Uox, Uoy, Uoz, phiOld, phiGoldOld, rAU,
                                              dt, useDdtCorr, phiHbyA);
}

void launch_phi_correct(const GpuGeom& G, const float* phiHbyA, const float* rAU,
                        const float* p, const float* vfP, const float* refP,
                        const float* gradP, float* phi)
{
    k_phi_correct<<<gridFor(G.nFaces), kBlock>>>(G, phiHbyA, rAU, p, vfP, refP, gradP, phi);
}

void launch_grad_scalar(const GpuGeom& G, const float* f, const float* fb, float* grad)
{
    k_grad_scalar<<<gridFor(G.nCells), kBlock>>>(G, f, fb, grad);
}

void launch_grad_vector(const GpuGeom& G, const float* ux, const float* uy, const float* uz,
                        const float* ubx, const float* uby, const float* ubz, float* gradU)
{
    k_grad_vector<<<gridFor(G.nCells), kBlock>>>(G, ux, uy, uz, ubx, uby, ubz, gradU);
}

void launch_limit_grad_u(const GpuGeom& G, const float* ux, const float* uy, const float* uz,
                         const float* ubx, const float* uby, const float* ubz, float* gradU)
{
    k_limit_grad_u<<<gridFor(G.nCells), kBlock>>>(G, ux, uy, uz, ubx, uby, ubz, gradU);
}

void launch_momentum_assemble(const GpuGeom& G, const GpuU& U, const float* phi,
                              const float* gradU, const float* gradP, const float* nuEffCell,
                              const float* nutB, float nu,
                              float dt, int backward, int convScheme, float convK, float relax, int steady,
                              float* diag, float* upper, float* lower,
                              float* rhsX, float* rhsY, float* rhsZ, const float* rho, const float* rhoOld)
{
    k_momentum_assemble<<<gridFor(G.nCells), kBlock>>>(G, U, phi, gradU, gradP, nuEffCell, nutB,
                                                       nu, dt, backward, convScheme, convK, relax, steady,
                                                       diag, upper, lower, rhsX, rhsY, rhsZ, rho, rhoOld);
}

// SIMPLE explicit pressure field relaxation (OpenFOAM p.relax()):
// p = p_old + alpha * (p_solved - p_old), applied AFTER the flux correction.
__global__ void k_p_relax(GpuGeom G, float* p, const float* pOld, float alpha)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    p[P] = pOld[P] + alpha * (p[P] - pOld[P]);
}

void launch_p_relax(const GpuGeom& G, float* p, const float* pOld, float alpha)
{
    k_p_relax<<<gridFor(G.nCells), kBlock>>>(G, p, pOld, alpha);
}

void launch_make_solve_rhs(const GpuGeom& G, const float* rhsX, const float* rhsY, const float* rhsZ,
                           const float* gradP, float* ox, float* oy, float* oz)
{
    k_make_solve_rhs<<<gridFor(G.nCells), kBlock>>>(G, rhsX, rhsY, rhsZ, gradP, ox, oy, oz);
}

void launch_hbya(const GpuGeom& G, const float* Ux, const float* Uy, const float* Uz,
                 const float* diag, const float* upper, const float* lower,
                 const float* rhsX, const float* rhsY, const float* rhsZ,
                 float* Hx, float* Hy, float* Hz, float* rAU)
{
    k_hbya<<<gridFor(G.nCells), kBlock>>>(G, Ux, Uy, Uz, diag, upper, lower,
                                          rhsX, rhsY, rhsZ, Hx, Hy, Hz, rAU);
}

void launch_update_u(const GpuGeom& G, const float* Hx, const float* Hy, const float* Hz,
                     const float* rAU, const float* gradP, float* Ux, float* Uy, float* Uz)
{
    k_update_u<<<gridFor(G.nCells), kBlock>>>(G, Hx, Hy, Hz, rAU, gradP, Ux, Uy, Uz);
}

void launch_pressure_assemble(const GpuGeom& G, const float* rAU, const float* phiHbyA,
                              const float* vfP, const float* refP, const float* gradP,
                              float* diag, float* upper, float* lower, float* rhs,
                              float* aface, const float* srcCell,
                              const float* T, float Rgas, const float* pOld, float dt,
                              const float* phid, float pAbs,
                              const float* pField, float* wlimOut)
{
    k_pressure_assemble<<<gridFor(G.nCells), kBlock>>>(G, rAU, phiHbyA, vfP, refP, gradP,
                                                       diag, upper, lower, rhs, aface, srcCell,
                                                       T, Rgas, pOld, dt, phid, pAbs, pField, wlimOut);
}

__global__ void k_transonic_phid(GpuGeom G, const float* phiVolH, const float* T, float Rgas, float* phid)
{
    const long long f = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= G.nFaces) return;
    float psi;
    if (f < G.nIntFaces) {
        const int o = G.owner[f], nb = G.neighbour[f];
        const float w = G.w[f];
        const float pso = 1.0f / (Rgas * fmaxf(T[o], 1e-6f));
        const float psn = 1.0f / (Rgas * fmaxf(T[nb], 1e-6f));
        psi = w * pso + (1.0f - w) * psn;
    } else {
        const int P = G.owner[f];
        psi = 1.0f / (Rgas * fmaxf(T[P], 1e-6f));   // matches k_face_rho boundary (owner cell)
    }
    phid[f] = psi * phiVolH[f];
}

void launch_transonic_phid(const GpuGeom& G, const float* phiVolH, const float* T, float Rgas, float* phid)
{
    k_transonic_phid<<<gridFor(G.nFaces), kBlock>>>(G, phiVolH, T, Rgas, phid);
}

__global__ void k_phi_add_conv(GpuGeom G, const float* phid, const float* p,
                               const float* vfP, const float* refP, float pAbs, float* phi,
                               const float* wlim)
{
    const long long f = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= G.nFaces) return;
    if (f < G.nIntFaces) {
        const float F = phid[f];
        const float wf = wlim ? wlim[f] : ((F >= 0.0f) ? 1.0f : 0.0f);
        const float pu = wf * p[G.owner[f]] + (1.0f - wf) * p[G.neighbour[f]] + pAbs;
        phi[f] += F * pu;
    } else {
        const int bf = (int)(f - G.nIntFaces);
        const int P = G.owner[f];
        const float pface = vfP[bf] * refP[bf] + (1.0f - vfP[bf]) * p[P] + pAbs;
        phi[f] += phid[f] * pface;
    }
}

void launch_phi_add_conv(const GpuGeom& G, const float* phid, const float* p,
                         const float* vfP, const float* refP, float pAbs, float* phi,
                         const float* wlim)
{
    k_phi_add_conv<<<gridFor(G.nFaces), kBlock>>>(G, phid, p, vfP, refP, pAbs, phi, wlim);
}

__global__ void k_mesh_velocity_disp(GpuGeom G, const float* cfOldX, const float* cfOldY, const float* cfOldZ,
                                     float dt, float* phiG, float* ugx, float* ugy, float* ugz)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= G.nFaces) return;
    const float invdt = 1.0f / dt;
    const float ux = (G.Cfx[i] - cfOldX[i]) * invdt;
    const float uy = (G.Cfy[i] - cfOldY[i]) * invdt;
    const float uz = (G.Cfz[i] - cfOldZ[i]) * invdt;
    phiG[i] = ux * G.Sfx[i] + uy * G.Sfy[i] + uz * G.Sfz[i];
    if (i >= G.nIntFaces) {
        const int bf = (int)(i - G.nIntFaces);
        ugx[bf] = ux; ugy[bf] = uy; ugz[bf] = uz;
    }
}

void launch_mesh_velocity_disp(const GpuGeom& G, const float* cfOldX, const float* cfOldY, const float* cfOldZ,
                               float dt, float* phiG, float* ugx, float* ugy, float* ugz)
{
    k_mesh_velocity_disp<<<gridFor(G.nFaces), kBlock>>>(G, cfOldX, cfOldY, cfOldZ, dt, phiG, ugx, ugy, ugz);
}

__global__ void k_disp_laplace_assemble(GpuGeom G, const float* vfB, const float* refB,
                                        float* diag, float* upper, float* lower, float* rhs)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    float d = 0.0f, r = 0.0f;
    for (int idx = G.cfStart[P]; idx < G.cfStart[P + 1]; ++idx) {
        const int f = G.cfFaces[idx];
        if (G.mask[f] == 0.0f) continue;
        if (f < G.nIntFaces) {
            const int o = G.owner[f], nb = G.neighbour[f];
            const bool isOwn = (o == P);
            const float a = G.magSf[f] * G.delta[f];
            d += a;
            if (isOwn) upper[f] = -a; else lower[f] = -a;
        } else {
            const int bf = (int)(f - G.nIntFaces);
            const float a = G.magSf[f] * G.delta[f] * vfB[bf];
            d += a;
            r += a * refB[bf];
        }
    }
    diag[P] = d;
    rhs[P] = r;
}

void launch_disp_laplace_assemble(const GpuGeom& G, const float* vfB, const float* refB,
                                  float* diag, float* upper, float* lower, float* rhs)
{
    k_disp_laplace_assemble<<<gridFor(G.nCells), kBlock>>>(G, vfB, refB, diag, upper, lower, rhs);
}

void launch_pin_pressure(float* diag, float* rhs, int refCell, float refValue)
{
    k_pin_pressure<<<1, 1>>>(diag, rhs, refCell, refValue);
}

void launch_scalar_assemble(const GpuGeom& G, const GpuS& S, const float* phi,
                            const float* gradPhi, const float* diffCell, const float* nutB,
                            const float* srcExplicit, const float* sinkImplicit,
                            float dt, int backward, float relax, int steady,
                            float* diag, float* upper, float* lower, float* rhs,
                            const float* rho, const float* rhoOld,
                            int convScheme, float convK)
{
    (void)nutB;
    k_scalar_assemble<<<gridFor(G.nCells), kBlock>>>(G, S, phi, gradPhi, diffCell,
                                                     srcExplicit, sinkImplicit, dt, backward, relax, steady,
                                                     convScheme, convK,
                                                     diag, upper, lower, rhs, rho, rhoOld);
}

void launch_les_smagorinsky(const GpuGeom& G, const float* gradU, const float* lesDelta,
                            float cs, float* nut)
{
    k_les_smagorinsky<<<gridFor(G.nCells), kBlock>>>(G, gradU, lesDelta, cs, nut);
}

void launch_les_wale(const GpuGeom& G, const float* gradU, const float* lesDelta,
                     float cw, float* nut)
{
    k_les_wale<<<gridFor(G.nCells), kBlock>>>(G, gradU, lesDelta, cw, nut);
}

void launch_sst_eval(const GpuGeom& G, const float* k, const float* omega,
                     const float* nutOld, const float* gradU, const float* gradK,
                     const float* gradOmega, float nu,
                     float* nut, float* pk, float* gamma, float* beta,
                     float* alphaK, float* alphaOmega, float* pom, float* betaStarOmega,
                     float* betaOmega, float* crossDiff, float* gbyNu,
                     float* f23, float* sqrtS2)
{
    k_sst_eval<<<gridFor(G.nCells), kBlock>>>(G, k, omega, nutOld, gradU, gradK, gradOmega, nu,
                                              nut, pk, gamma, beta, alphaK, alphaOmega, pom,
                                              betaStarOmega, betaOmega, crossDiff, gbyNu,
                                              f23, sqrtS2);
}

void launch_sst_sources(const GpuGeom& G, const float* k, const float* omega,
                        const float* pk, const float* gamma, const float* beta,
                        const float* pom, const float* betaStarOmega, const float* betaOmega,
                        const float* crossDiff, const float* gbyNu, const float* divU,
                        float* srcK, float* sinkK, float* srcOmega, float* sinkOmega)
{
    k_sst_sources<<<gridFor(G.nCells), kBlock>>>(G, k, omega, pk, gamma, beta, pom,
                                                 betaStarOmega, betaOmega, crossDiff, gbyNu, divU,
                                                 srcK, sinkK, srcOmega, sinkOmega);
}

void launch_omega_wall_cells(const GpuGeom& G, const int* bcTypeOmega, const float* k,
                             float nu, float* omega)
{
    k_omega_wall_cells<<<gridFor(G.nBFaces), kBlock>>>(G, bcTypeOmega, k, nu, omega);
}

void launch_nut_boundary(const GpuGeom& G, const int* bcTypeNut, const float* nut, const float* k, float nu,
                         const float* Ux, const float* Uy, const float* Uz,
                         const float* Ubx, const float* Uby, const float* Ubz,
                         float* nutB, const float* ksB, const float* csB)
{
    k_nut_boundary<<<gridFor(G.nBFaces), kBlock>>>(G, bcTypeNut, nut, k, nu, Ux, Uy, Uz, Ubx, Uby, Ubz, nutB, ksB, csB);
}

void launch_sst_bounds(const GpuGeom& G, float* k, float* omega, float nu, float kMin)
{
    k_sst_bounds<<<gridFor(G.nCells), kBlock>>>(G, k, omega, nu, kMin);
}

void launch_k_sources(const GpuGeom& G, const float* k, const float* omega, const float* gbyNu,
                      const float* nutOld, const float* divU, float* srcK, float* sinkK)
{
    k_k_sources<<<gridFor(G.nCells), kBlock>>>(G, k, omega, gbyNu, nutOld, divU, srcK, sinkK);
}

void launch_nut_final(const GpuGeom& G, const float* k, const float* omega, const float* f23,
                      const float* sqrtS2, float a1, float b1, float* nut)
{
    k_nut_final<<<gridFor(G.nCells), kBlock>>>(G, k, omega, f23, sqrtS2, a1, b1, nut);
}

void launch_divu_abs(const GpuGeom& G, const float* phi, const float* phiG, float* divU, const float* rho)
{
    k_divu_abs<<<gridFor(G.nCells), kBlock>>>(G, phi, phiG, divU, rho);
}

void launch_courant_max(const GpuGeom& G, const float* phi, float dt, float* out)
{
    k_courant_max<<<1, 256>>>(G, phi, dt, out);
}

void launch_pin_omega_cells(const GpuGeom& G, const int* omegaWallCell, const float* k,
                            float nu, float* diag, float* upper, float* lower, float* rhs)
{
    k_pin_omega_cells<<<gridFor(G.nCells), kBlock>>>(G, omegaWallCell, k, nu, diag, upper, lower, rhs);
}

void launch_ke_eval(const GpuGeom& G, const float* gradU, const float* nutOld,
                    float* gbyNu, float* gProd)
{
    k_ke_gby_nu<<<gridFor(G.nCells), kBlock>>>(G, gradU, nutOld, gbyNu, gProd);
}

void launch_ke_wall_cells(const GpuGeom& G, const int* bcTypeEps, const float* k, float* eps,
                          const float* nutB, const float* Ux, const float* Uy, const float* Uz,
                          const float* Ubx, const float* Uby, const float* Ubz,
                          float nu, float* gProd)
{
    k_ke_wall_cells<<<gridFor(G.nBFaces), kBlock>>>(G, bcTypeEps, k, eps, nutB, Ux, Uy, Uz, Ubx, Uby, Ubz, nu, gProd);
}

void launch_ke_eps_sources(const GpuGeom& G, const float* k, const float* eps, const float* gProd,
                           const float* divU, float* srcEps, float* sinkEps,
                           float C1, float C2, float C3)
{
    k_ke_eps_sources<<<gridFor(G.nCells), kBlock>>>(G, k, eps, gProd, divU, srcEps, sinkEps, C1, C2, C3);
}

void launch_ke_k_sources(const GpuGeom& G, const float* k, const float* eps, const float* gProd,
                         const float* divU, float* srcK, float* sinkK)
{
    k_ke_k_sources<<<gridFor(G.nCells), kBlock>>>(G, k, eps, gProd, divU, srcK, sinkK);
}

void launch_ke_bounds(const GpuGeom& G, float* k, float* eps, float nu, float kMin)
{
    k_ke_bounds<<<gridFor(G.nCells), kBlock>>>(G, k, eps, nu, kMin);
}

void launch_ke_nut(const GpuGeom& G, const float* k, const float* eps, float* nut)
{
    k_ke_nut<<<gridFor(G.nCells), kBlock>>>(G, k, eps, nut);
}

void launch_pin_epsilon_cells(const GpuGeom& G, const int* epsWallCell, const float* k,
                              float nu, float* diag, float* upper, float* lower, float* rhs)
{
    k_pin_epsilon_cells<<<gridFor(G.nCells), kBlock>>>(G, epsWallCell, k, nu, diag, upper, lower, rhs);
}

void launch_sa_eval(const GpuGeom& G, const float* nuTilda, const float* gradU, const float* gradNuTilda,
                    float nu, float* nut, float* src, float* sink, float* diff)
{
    k_sa_eval<<<gridFor(G.nCells), kBlock>>>(G, nuTilda, gradU, gradNuTilda, nu, nut, src, sink, diff);
}

void launch_sa_bound(const GpuGeom& G, float* nuTilda)
{
    k_sa_bound<<<gridFor(G.nCells), kBlock>>>(G, nuTilda);
}

void launch_nu_plus_nut(const float* alpha, const float* nut, float nu, float* out, long long n)
{
    if (n > 0) k_nu_plus_nut<<<gridFor(n), kBlock>>>(alpha, nut, nu, out, n);
}

void launch_add_const(const float* a, float c, float* out, long long n)
{
    if (n > 0) k_add_const<<<gridFor(n), kBlock>>>(a, c, out, n);
}

void launch_force_sum(const float* fx, const float* fy, const float* fz,
                      const float* mx, const float* my, const float* mz, long long n, float* out6)
{
    k_force_sum<<<1, 256>>>(fx, fy, fz, mx, my, mz, n, out6);
}

void launch_force_faces(const GpuGeom& G, const float* pb, const float* Ux, const float* Uy,
                        const float* Uz, const float* Ubx, const float* Uby, const float* Ubz,
                        const float* gradU, const float* nuEffCell, const float* nutB,
                        float nu, float rho, const float* CofR, const int* forceMask, int mode,
                        float* fx, float* fy, float* fz, float* mx, float* my, float* mz,
                        const float* rhoCell)
{
    (void)nuEffCell;
    k_force_faces<<<gridFor(G.nBFaces), kBlock>>>(G, pb, Ux, Uy, Uz, Ubx, Uby, Ubz, gradU,
                                                  nuEffCell, nutB, nu, rho, CofR, forceMask, mode,
                                                  fx, fy, fz, mx, my, mz, rhoCell);
}

void launch_fill(float* dst, float v, long long n)
{
    if (n > 0) k_fill<<<gridFor(n), kBlock>>>(dst, v, n);
}

void launch_copy(const float* src, float* dst, long long n)
{
    if (n > 0) k_copy<<<gridFor(n), kBlock>>>(src, dst, n);
}

void launch_negate_copy(const float* src, float* dst, long long n)
{
    if (n > 0) k_negate_copy<<<gridFor(n), kBlock>>>(src, dst, n);
}



__global__ void k_momentum_source_box(GpuGeom G, const float* spec, int nSrc, float* rhsX, float* rhsY, float* rhsZ)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const float cx = G.Cx[P], cy = G.Cy[P], cz = G.Cz[P];
    for (int s = 0; s < nSrc; ++s) {
        const float* q = spec + 9 * s;
        if (cx >= q[0] && cx <= q[3] && cy >= q[1] && cy <= q[4] && cz >= q[2] && cz <= q[5]) {
            const float V = G.V[P];
            rhsX[P] += q[6] * V;
            rhsY[P] += q[7] * V;
            rhsZ[P] += q[8] * V;
        }
    }
}

void launch_momentum_source_box(const GpuGeom& G, const float* spec, int nSrc, float* rhsX, float* rhsY, float* rhsZ)
{
    if (nSrc <= 0) return;
    k_momentum_source_box<<<gridFor(G.nCells), kBlock>>>(G, spec, nSrc, rhsX, rhsY, rhsZ);
}


__global__ void k_porous_source_box(GpuGeom G, const float* spec, int nSrc, float mu, float rho,
                                    const float* Ux, const float* Uy, const float* Uz, float* diag)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const float cx = G.Cx[P], cy = G.Cy[P], cz = G.Cz[P];
    const float um = sqrtf(Ux[P] * Ux[P] + Uy[P] * Uy[P] + Uz[P] * Uz[P]);
    for (int s = 0; s < nSrc; ++s) {
        const float* q = spec + 8 * s;
        if (cx >= q[0] && cx <= q[3] && cy >= q[1] && cy <= q[4] && cz >= q[2] && cz <= q[5]) {
            const float c = (mu * q[6] + 0.5f * rho * q[7] * um) * G.V[P];
            diag[P] += c;
        }
    }
}

void launch_porous_source_box(const GpuGeom& G, const float* spec, int nSrc, float mu, float rho,
                              const float* Ux, const float* Uy, const float* Uz, float* diag)
{
    if (nSrc <= 0) return;
    k_porous_source_box<<<gridFor(G.nCells), kBlock>>>(G, spec, nSrc, mu, rho, Ux, Uy, Uz, diag);
}


__global__ void k_momentum_source_sel(GpuGeom G, const float* spec, const int* sel, int nSrc,
                                      float* rhsX, float* rhsY, float* rhsZ)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    for (int s = 0; s < nSrc; ++s) {
        if (!sel[(long long)s * G.nCells + P]) continue;
        const float* q = spec + 9 * s;
        const float V = G.V[P];
        rhsX[P] += q[6] * V;
        rhsY[P] += q[7] * V;
        rhsZ[P] += q[8] * V;
    }
}

void launch_momentum_source_sel(const GpuGeom& G, const float* spec, const int* sel, int nSrc,
                                float* rhsX, float* rhsY, float* rhsZ)
{
    if (nSrc <= 0) return;
    k_momentum_source_sel<<<gridFor(G.nCells), kBlock>>>(G, spec, sel, nSrc, rhsX, rhsY, rhsZ);
}

__global__ void k_porous_source_sel(GpuGeom G, const float* spec, const int* sel, int nSrc, float mu, float rho,
                                    const float* Ux, const float* Uy, const float* Uz, float* diag,
                                    const float* rhoCell)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const float um = sqrtf(Ux[P] * Ux[P] + Uy[P] * Uy[P] + Uz[P] * Uz[P]);
    const float rhoP = rhoCell ? rhoCell[P] : rho;
    const float muP = rhoCell ? mu * (rhoP / fmaxf(rho, 1e-30f)) : mu;   // mu was rho_ref*nu
    for (int s = 0; s < nSrc; ++s) {
        if (!sel[(long long)s * G.nCells + P]) continue;
        const float* q = spec + 8 * s;
        diag[P] += (muP * q[6] + 0.5f * rhoP * q[7] * um) * G.V[P];
    }
}

void launch_porous_source_sel(const GpuGeom& G, const float* spec, const int* sel, int nSrc, float mu, float rho,
                              const float* Ux, const float* Uy, const float* Uz, float* diag,
                              const float* rhoCell)
{
    if (nSrc <= 0) return;
    k_porous_source_sel<<<gridFor(G.nCells), kBlock>>>(G, spec, sel, nSrc, mu, rho, Ux, Uy, Uz, diag, rhoCell);
}

// Per-fan projection sum: one block per fan, grid-stride over the fan's cells,
// block tree reduction in double. Replaces the old 3*nCells host download.
__global__ void k_fan_projection(const int* fanOff, const int* fanIdx, const double* fanVol,
                                 const float* Ux, const float* Uy, const float* Uz,
                                 const double* axes, int nFan, double* out)
{
    const int k = (int)blockIdx.x;
    if (k >= nFan) return;
    const double ax = axes[3 * k], ay = axes[3 * k + 1], az = axes[3 * k + 2];
    double sum = 0.0;
    for (int t = fanOff[k] + (int)threadIdx.x; t < fanOff[k + 1]; t += (int)blockDim.x) {
        const int c = fanIdx[t];
        sum += (static_cast<double>(Ux[c]) * ax + static_cast<double>(Uy[c]) * ay +
                static_cast<double>(Uz[c]) * az) * fanVol[t];
    }
    __shared__ double sm[256];
    sm[threadIdx.x] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[k] = sm[0];
}

__global__ void k_fan_rho_avg(const int* fanOff, const int* fanIdx, const double* fanVol,
                              const float* rho, int nFan, double* out)
{
    const int k = (int)blockIdx.x;
    if (k >= nFan) return;
    double sum = 0.0;
    for (int t = fanOff[k] + (int)threadIdx.x; t < fanOff[k + 1]; t += (int)blockDim.x) {
        sum += static_cast<double>(rho[fanIdx[t]]) * fanVol[t];
    }
    __shared__ double sm[256];
    sm[threadIdx.x] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double vv = 0.0;
        for (int t = fanOff[k]; t < fanOff[k + 1]; ++t) vv += fanVol[t];
        out[k] = vv > 0.0 ? sm[0] / vv : 0.0;
    }
}

void launch_fan_rho_avg(const int* fanOff, const int* fanIdx, const double* fanVol,
                        const float* rho, int nFan, double* out)
{
    if (nFan <= 0) return;
    k_fan_rho_avg<<<nFan, 256>>>(fanOff, fanIdx, fanVol, rho, nFan, out);
}

void launch_fan_projection(const int* fanOff, const int* fanIdx, const double* fanVol,
                           const float* Ux, const float* Uy, const float* Uz,
                           const double* axes, int nFan, double* out)
{
    if (nFan <= 0) return;
    k_fan_projection<<<nFan, 256>>>(fanOff, fanIdx, fanVol, Ux, Uy, Uz, axes, nFan, out);
}


__global__ void k_thermo_rho(GpuGeom G, const float* p, const float* T, float pAbs, float Rgas, float* rho, float relax)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const float rhoNew = (p[P] + pAbs) / (Rgas * fmaxf(T[P], 1e-6f));
    rho[P] = rho[P] + relax * (rhoNew - rho[P]);
}

__global__ void k_buoyancy_source(GpuGeom G, const float* T, float TRef, float beta,
                                  float gx, float gy, float gz, float rho0,
                                  float* rhsX, float* rhsY, float* rhsZ)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const float f = -rho0 * beta * (T[P] - TRef) * G.V[P];
    rhsX[P] += f * gx; rhsY[P] += f * gy; rhsZ[P] += f * gz;
}

__global__ void k_face_rho(GpuGeom G, const float* rho, float* rhof)
{
    const long long f = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= G.nFaces) return;
    if (f < G.nIntFaces) {
        const int o = G.owner[f], nb = G.neighbour[f];
        const float w = G.w[f];
        rhof[f] = w * rho[o] + (1.0f - w) * rho[nb];
    } else {
        rhof[f] = rho[G.owner[f]];
    }
}

__global__ void k_mul_arr(long long n, const float* a, const float* b, float* out)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] * b[i];
}

__global__ void k_mu_b(GpuGeom G, const float* rho, const float* nutB, float nu, float* out)
{
    const long long bf = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (bf >= G.nBFaces) return;
    const int f = G.nIntFaces + (int)bf;
    out[bf] = rho[G.owner[f]] * (nu + nutB[bf]);
}

void launch_face_rho(const GpuGeom& G, const float* rho, float* rhof)
{
    k_face_rho<<<gridFor(G.nFaces), kBlock>>>(G, rho, rhof);
}

void launch_mul_arr(long long n, const float* a, const float* b, float* out)
{
    k_mul_arr<<<gridFor(n), kBlock>>>(n, a, b, out);
}

__global__ void k_ddt_rho_src(GpuGeom G, const float* p, const float* pOld, const float* rho, const float* rhoOld,
                              const float* T, float Rgas, float dt, float* out)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    // explicit part of ddt(rho): ddt(rho) - psi*ddt(p) = (rho-rhoOld - psi*(p-pOld))/dt
    const float psi = 1.0f / (Rgas * fmaxf(T[P], 1e-6f));
    out[P] = -G.V[P] * ((rho[P] - rhoOld[P]) - psi * (p[P] - pOld[P])) / dt;
}

__global__ void k_pressure_work(GpuGeom G, const float* p, const float* pOld, float dt, int steady,
                                const float* gradP, const float* Ux, const float* Uy, const float* Uz,
                                const float* rho, float cp, float* src)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= G.nCells) return;
    const int n = G.nCells;
    const float dpdt = steady ? 0.0f : (p[P] - pOld[P]) / dt;
    const float udp = Ux[P] * gradP[P] + Uy[P] * gradP[n + P] + Uz[P] * gradP[2 * n + P];
    src[P] = (dpdt + udp) / (fmaxf(rho[P], 1e-30f) * cp);
}

void launch_pressure_work(const GpuGeom& G, const float* p, const float* pOld, float dt, int steady,
                          const float* gradP, const float* Ux, const float* Uy, const float* Uz,
                          const float* rho, float cp, float* src)
{
    k_pressure_work<<<gridFor(G.nCells), kBlock>>>(G, p, pOld, dt, steady, gradP, Ux, Uy, Uz, rho, cp, src);
}

void launch_ddt_rho_src(const GpuGeom& G, const float* p, const float* pOld, const float* rho, const float* rhoOld,
                        const float* T, float Rgas, float dt, float* out)
{
    k_ddt_rho_src<<<gridFor(G.nCells), kBlock>>>(G, p, pOld, rho, rhoOld, T, Rgas, dt, out);
}

__global__ void k_div_arr(long long n, const float* a, const float* b, float* out)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = b[i] != 0.0f ? a[i] / b[i] : 0.0f;
}

void launch_div_arr(long long n, const float* a, const float* b, float* out)
{
    k_div_arr<<<gridFor(n), kBlock>>>(n, a, b, out);
}

void launch_mu_b(const GpuGeom& G, const float* rho, const float* nutB, float nu, float* out)
{
    k_mu_b<<<gridFor(G.nBFaces), kBlock>>>(G, rho, nutB, nu, out);
}

__global__ void k_ami_exchange_scalar(GpuGeom G, const int* bcType, int amiCode,
                                      const int* rowPtr, const int* col, const float* w,
                                      const float* dP, const float* dQ,
                                      const float* cellFld, float* inRef)
{
    const int bf = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (bf >= G.nBFaces) return;
    if (bcType[bf] != amiCode) return;
    const int f = G.nIntFaces + bf;
    const int b = rowPtr[f], e = rowPtr[f + 1];
    float sum = 0.0f;
    for (int k = b; k < e; ++k) sum += w[k] * cellFld[G.owner[col[k]]];
    const float own = cellFld[G.owner[f]];
    const float ddP = dP[f], ddQ = dQ[f];
    const float wOwn = ddQ / (ddP + ddQ), wTar = ddP / (ddP + ddQ);
    inRef[bf] = wOwn * own + wTar * sum;
}

__global__ void k_ami_exchange_vector(GpuGeom G, const int* bcType, int amiCode,
                                      const int* rowPtr, const int* col, const float* w,
                                      const float* dP, const float* dQ,
                                      const float* rotAxX, const float* rotAxY, const float* rotAxZ,
                                      const float* rotAng,
                                      const float* cellUx, const float* cellUy, const float* cellUz,
                                      float* inUx, float* inUy, float* inUz)
{
    const int bf = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (bf >= G.nBFaces) return;
    if (bcType[bf] != amiCode) return;
    const int f = G.nIntFaces + bf;
    const int b = rowPtr[f], e = rowPtr[f + 1];
    const float ang = rotAng ? rotAng[f] : 0.0f;
    const float ax = rotAxX ? rotAxX[f] : 0.0f, ay = rotAxY ? rotAxY[f] : 0.0f, az = rotAxZ ? rotAxZ[f] : 0.0f;
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    for (int k = b; k < e; ++k) {
        const int c = G.owner[col[k]];
        float vx = cellUx[c], vy = cellUy[c], vz = cellUz[c];
        if (ang != 0.0f) {
            float rx, ry, rz;
            rot_vec_f(ax, ay, az, ang, vx, vy, vz, rx, ry, rz);
            vx = rx; vy = ry; vz = rz;
        }
        sx += w[k] * vx; sy += w[k] * vy; sz += w[k] * vz;
    }
    const int cf = G.owner[f];
    const float ddP = dP[f], ddQ = dQ[f];
    const float wOwn = ddQ / (ddP + ddQ), wTar = ddP / (ddP + ddQ);
    inUx[bf] = wOwn * cellUx[cf] + wTar * sx;
    inUy[bf] = wOwn * cellUy[cf] + wTar * sy;
    inUz[bf] = wOwn * cellUz[cf] + wTar * sz;
}

void launch_ami_exchange_scalar(const GpuGeom& G, const int* bcType, int amiCode,
                                const int* rowPtr, const int* col, const float* w,
                                const float* dP, const float* dQ, const float* cellFld, float* inRef)
{
    k_ami_exchange_scalar<<<gridFor(G.nBFaces), kBlock>>>(G, bcType, amiCode, rowPtr, col, w, dP, dQ, cellFld, inRef);
}

void launch_ami_exchange_vector(const GpuGeom& G, const int* bcType, int amiCode,
                                const int* rowPtr, const int* col, const float* w,
                                const float* dP, const float* dQ,
                                const float* rotAxX, const float* rotAxY, const float* rotAxZ,
                                const float* rotAng,
                                const float* cellUx, const float* cellUy, const float* cellUz,
                                float* inUx, float* inUy, float* inUz)
{
    k_ami_exchange_vector<<<gridFor(G.nBFaces), kBlock>>>(G, bcType, amiCode, rowPtr, col, w, dP, dQ,
                                                          rotAxX, rotAxY, rotAxZ, rotAng,
                                                          cellUx, cellUy, cellUz, inUx, inUy, inUz);
}

void launch_buoyancy_source(const GpuGeom& G, const float* T, float TRef, float beta,
                            float gx, float gy, float gz, float rho0,
                            float* rhsX, float* rhsY, float* rhsZ)
{
    k_buoyancy_source<<<gridFor(G.nCells), kBlock>>>(G, T, TRef, beta, gx, gy, gz, rho0, rhsX, rhsY, rhsZ);
}

void launch_thermo_rho(const GpuGeom& G, const float* p, const float* T, float pAbs, float Rgas, float* rho, float relax)
{
    k_thermo_rho<<<gridFor(G.nCells), kBlock>>>(G, p, T, pAbs, Rgas, rho, relax);
}

void launch_phi_hbya_comp_ddtcorr(const GpuGeom& G, const float* phiHbyAvol, const float* phiOld,
                                  const float* Uox, const float* Uoy, const float* Uoz,
                                  const float* rhof, const float* rAUeff, float dt, float* out,
                                  const float* rhoOld)
{
    k_phi_hbya_comp_ddtcorr<<<gridFor(G.nFaces), kBlock>>>(G, phiHbyAvol, phiOld, Uox, Uoy, Uoz, rhof, rAUeff, dt, out, rhoOld);
}


__global__ void k_disp_point_accum(GpuGeom G, const int* fStart, const int* fVerts,
                                   const float* dX, const float* dY, const float* dZ,
                                   float* accX, float* accY, float* accZ, float* cnt)
{
    const long long f = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= G.nFaces) return;
    const int o = G.owner[f];
    const int nb = (f < G.nIntFaces) ? G.neighbour[f] : -1;
    for (int j = fStart[f]; j < fStart[f + 1]; ++j) {
        const int v = fVerts[j];
        float vx = dX[o], vy = dY[o], vz = dZ[o];
        if (nb >= 0) { vx = 0.5f * (vx + dX[nb]); vy = 0.5f * (vy + dY[nb]); vz = 0.5f * (vz + dZ[nb]); }
        atomicAdd(&accX[v], vx); atomicAdd(&accY[v], vy); atomicAdd(&accZ[v], vz);
        atomicAdd(&cnt[v], 1.0f);
    }
}

__global__ void k_disp_point_set(int nPts, const float* bx, const float* by, const float* bz,
                                 const float* accX, const float* accY, const float* accZ,
                                 const float* cnt, float* px, float* py, float* pz)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nPts) return;
    const float inv = cnt[i] > 0.0f ? 1.0f / cnt[i] : 0.0f;
    px[i] = bx[i] + accX[i] * inv;
    py[i] = by[i] + accY[i] * inv;
    pz[i] = bz[i] + accZ[i] * inv;
}

void launch_disp_point_accum(const GpuGeom& G, const int* fStart, const int* fVerts,
                             const float* dX, const float* dY, const float* dZ,
                             float* accX, float* accY, float* accZ, float* cnt)
{
    k_disp_point_accum<<<gridFor(G.nFaces), kBlock>>>(G, fStart, fVerts, dX, dY, dZ, accX, accY, accZ, cnt);
}

void launch_disp_point_set(int nPts, const float* bx, const float* by, const float* bz,
                           const float* accX, const float* accY, const float* accZ,
                           const float* cnt, float* px, float* py, float* pz)
{
    k_disp_point_set<<<gridFor(nPts), kBlock>>>(nPts, bx, by, bz, accX, accY, accZ, cnt, px, py, pz);
}

}  // namespace fvmcfd
