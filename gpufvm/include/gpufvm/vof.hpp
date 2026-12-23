// gpufvm - GPU VOF-FVM solver core (single-precision HIP)
// Launchers + POD parameter structs. Device-side geometry view = fvmcfd::GpuGeom.
#pragma once

#include "fvmcfd/kernels.hpp"
#include "fvmcfd/vof_io.hpp"

#include <cstddef>

namespace gpufvm {

using fvmcfd::GpuGeom;

enum VofBcU : int { VU_FIXED = 0, VU_ZEROGRAD = 1, VU_SLIP = 2, VU_EMPTY = 3 };
enum VofBcP : int { VP_FIXED = 0, VP_ZEROGRAD = 1, VP_EMPTY = 2 };
enum VofBcA : int { VA_FIXED = 0, VA_ZEROGRAD = 1, VA_CONTACT = 2, VA_EMPTY = 3 };

// POD rheology description passed to kernels (see PLAN.md A2/A3).
struct RheoParams {
    int model = 0;            // 0 constant, 1 muPhiGammaVoF, 2 DST (threshold ODE), 3 DSTrb
    int jumpSwitch = 0;
    int stressTrigger = 0;
    float rho1 = 1000.0f, rho2 = 1.0f;
    float nuAir = 1.5e-5f, nu1 = 0.0f;
    float nuAirArt = 0.0f;   // artificial air viscosity added as (1-alpha)*nuAirArt (stabilization)
    float nuL = 0.0f, phiMax = 0.64f, q = 2.0f, phi0 = 0.44f;
    float tau0 = 0.0f, kHB = 0.02f, nHB = 1.0f;
    float nuMax = 0.02f, srMin = 1e-6f;
    float jumpRatio = 1.0f, gammaOffRatio = 0.5f;
    float tauLambda = 0.02f, relaxFactor = 0.2f;
    float sigmaC = 0.0f;
    float rbCoeff = 0.0f, srRB = 1.0f;
    float lamA = 0.0f, lamM = 1.0f;
    float gammaC = 1e9f;      // rate trigger threshold (single value, table unused in v1)
    int lamTransport = 0;     // 1: advection+source transport (spec A3), 0: OF threshold ODE
};

// --- utilities ---------------------------------------------------------------
void launch_fill(float* d, float v, long long n);
void launch_copy_f(const float* s, float* d, long long n);
void launch_add(float* dst, const float* src, long long n);
void launch_negate_copy(const float* src, float* dst, long long n);
void launch_add_force(float* rhs, const float* F, const float* V, long long n);
void launch_face_sub(float* out, const float* a, const float* b, long long n);
void launch_face_add_scaled(float* out, const float* a, const float* b, const float* c, long long n);

// --- boundary face values ----------------------------------------------------
void launch_bc_u(const GpuGeom& G, const int* bc, const float* ufx, const float* ufy, const float* ufz,
                 const float* Ux, const float* Uy, const float* Uz,
                 float* Ubx, float* Uby, float* Ubz);
void launch_bc_p(const GpuGeom& G, const int* bc, const float* pfix, const float* p, float* pB);
void launch_bc_alpha(const GpuGeom& G, const int* bc, const float* afix, const float* alpha, float* aB);

// smoothing of a cell scalar (Jacobi): used for curvature from a smoothed alpha
void launch_smooth_field(const GpuGeom& G, float* f, float* tmp, long long n, int iters, float c);

// --- gradients / interface ---------------------------------------------------
void launch_vof_grad_scalar(const GpuGeom& G, const float* f, const float* fb, float* grad /*3*nCells*/);
void launch_vof_grad_vector(const GpuGeom& G, const float* ux, const float* uy, const float* uz,
                        const float* ubx, const float* uby, const float* ubz, float* gradU /*9*nCells*/);
// nHatf (nFaces), K (nCells)
void launch_interface(const GpuGeom& G, const float* gradAlpha, const int* bcA, const float* theta,
                      const float* aB, float deltaN, float* nHatf, float* K);

// --- properties / rheology ---------------------------------------------------
// gammaDot/rho/mu/nu for cell centres; boundary rhoB/muB from alphaB.
void launch_props(const GpuGeom& G, const float* alpha, const float* aB, const float* gradU,
                  const float* lam, RheoParams rp,
                  float* rho, float* mu, float* nu, float* gammaDot, float* nuBase, float* nuPaste,
                  float* rhoB, float* muB);
void launch_lambda_update(const GpuGeom& G, const float* alpha, const float* gradU,
                          const float* rho, const float* nu, const float* nuBase,
                          RheoParams rp, float dt, float* lam);
// advection + source transport: dlam/dt + div(phi*lam) = rbCoeff(1-lam)e^{-sr/srRB} - lamA*sr^lamM*lam
void launch_lambda_transport(const GpuGeom& G, const float* lam, const float* alpha, const float* phi,
                             const float* gradU, RheoParams rp, float dt, float* lamNew);

// --- momentum ----------------------------------------------------------------
void launch_momentum_vof(const GpuGeom& G, const float* rho, const float* mu,
                         const float* rhoB, const float* muB, const float* phi, const float* gradU,
                         const float* Ux, const float* Uy, const float* Uz,
                         const float* Uox, const float* Uoy, const float* Uoz,
                         const int* bcU, const float* Ubx, const float* Uby, const float* Ubz,
                         float dt, float* diag, float* upper, float* lower,
                         float* rhsX, float* rhsY, float* rhsZ);
// explicit div(mu*(grad U)^T) term added to the momentum RHS (OF divDevTau)
// clamp |U| in air cells (alpha < alphaClip) to umaxClip (air-phase stabilization)
// diagnostic sharpening filter for alpha (mass-nonconserving; test only)
void launch_sharpen_alpha(const GpuGeom& G, float* alpha, float gain);
void launch_clip_air_u(const GpuGeom& G, const float* alpha, float* Ux, float* Uy, float* Uz,
                       float alphaClip, float umaxClip);
void launch_momentum_transpose(const GpuGeom& G, const float* mu, const float* muB, const float* gradU,
                               float* rhsX, float* rhsY, float* rhsZ);
void launch_vof_hbya(const GpuGeom& G, const float* Ux, const float* Uy, const float* Uz,
                 const float* diag, const float* upper, const float* lower,
                 const float* rhsX, const float* rhsY, const float* rhsZ,
                 float* Hx, float* Hy, float* Hz, float* rAU);

// --- face forces / pressure --------------------------------------------------
// phiF (nFaces): (sigma*K_f*snGrad(alpha) - gh_f*snGrad(rho)) * magSf  (internal only)
void launch_phi_force(const GpuGeom& G, const float* K, const float* alpha, const float* rho,
                      float gx, float gy, float gz, float sigma, float sigCut, float* phiF);
void launch_phi_p(const GpuGeom& G, const float* p, const float* pB, const int* bcP, float* phiP);
// non-orthogonal corrected variants (K = |Sf|*(n - delta*d) from G.Kx/Ky/Kz)
void launch_phi_p_nc(const GpuGeom& G, const float* p, const float* pB, const int* bcP,
                     const float* gradP, float* phiP);
void launch_phi_force_nc(const GpuGeom& G, const float* K, const float* alpha, const float* rho,
                         const float* gradAlpha, const float* gradRho,
                         float gx, float gy, float gz, float sigma, float sigCut, float* phiF);
void launch_phi_nonorth(const GpuGeom& G, const float* rAUf, const float* gradP, float* phiN);
// Euler ddtCorr flux: coeff*(1/dt)*(phiOld - flux(Uold)), boundary 0 (non-coupled), multiplied by interp(rho*rAU)
void launch_ddtcorr(const GpuGeom& G, const float* rho, const float* diag,
                    const float* Uox, const float* Uoy, const float* Uoz,
                    const float* Ubx, const float* Uby, const float* Ubz, const int* bcU,
                    const float* phiOld, float dt, float* out);
void launch_phi_from_u(const GpuGeom& G, const float* Ux, const float* Uy, const float* Uz,
                       const float* Ubx, const float* Uby, const float* Ubz, const int* bcU, float* phi);
void launch_reconstruct(const GpuGeom& G, const float* flux, float* Fx, float* Fy, float* Fz);
void launch_interp_face(const GpuGeom& G, const float* cellF, float* faceF);
void launch_phi_hbya(const GpuGeom& G, const float* Hx, const float* Hy, const float* Hz,
                     const int* bcU, const float* Ubx, const float* Uby, const float* Ubz,
                     float* phiHbyA);
void launch_pressure_assemble(const GpuGeom& G, const float* rAUf, const float* phiR,
                              const int* bcP, const float* pB,
                              float* diag, float* upper, float* lower, float* rhs);
void launch_pin_pressure(float* diag, float* rhs, int refCell, float refValue);
void launch_phi_update(float* phi, const float* phiR, const float* rAUf, const float* phiP, long long nFaces);
void launch_u_update(float* Ux, float* Uy, float* Uz, const float* Hx, const float* Hy, const float* Hz,
                     const float* rAU, const float* Fx, const float* Fy, const float* Fz, long long nCells);

// --- alpha transport (explicit FCT/MULES-like, interface compression) --------
void launch_alpha_flux_prep(const GpuGeom& G, const float* alpha, const float* aB, const int* bcA,
                            const float* phi, const float* nHatf, float cAlpha, float dtSub,
                            float* fluxLow, float* Aanti, int maskComp);
// implicit upwind alpha step (Jacobi sweeps) for MULESCorr-like structure
void launch_alpha_upwind_jacobi(const GpuGeom& G, const float* aOld, const float* phi, float dtSub,
                                const float* aB, const int* bcA, const float* aCur, float* aOut);
void launch_freeze_gas(const float* alpha, float* ux, float* uy, float* uz, float thr, long long n);
void launch_alpha_bounds2(const GpuGeom& G, const float* f, float* aMax, float* aMin);
void launch_alpha_limits(const GpuGeom& G, const float* alpha, const float* fluxLow,
                         float* alphaLow, float* aMax, float* aMin);
void launch_alpha_limiter(const GpuGeom& G, const float* alphaLow, const float* aMax, const float* aMin,
                          const float* Aanti, float* cPlus, float* cMinus);
void launch_alpha_update(const GpuGeom& G, const float* alpha, const float* fluxLow, const float* Aanti,
                         const float* cPlus, const float* cMinus, float* alphaNew);
void launch_alpha_clamp(float* alpha, long long n, int* clamped);

// --- single-block Krylov solvers (device-side iteration loop, one host sync) ---
void launch_pcg_block(int n, int nInt, const int* cfStart, const int* cfFaces, const int* owner, const int* neighbour,
                      const float* diag, const float* upper, const float* lower,
                      float* x, const float* b, float* r, float* z, float* p, float* v,
                      int maxIter, float tol, float relTol, float* stats);
// multicolour symmetric Gauss-Seidel preconditioned PCG (single block)
void launch_pcg_sgs_block(int n, int nInt, const int* cfStart, const int* cfFaces, const int* owner, const int* neighbour,
                          const float* diag, const float* upper, const float* lower,
                          float* x, const float* b, float* r, float* z, float* p, float* v,
                          const int* colorStart, const int* colorCells, int nColors,
                          int maxIter, float tol, float relTol, int sgsSweeps, float* stats);
void launch_pcg_ssor_block(int n, int nInt, const int* cfStart, const int* cfFaces, const int* owner, const int* neighbour,
                           const float* diag, const float* upper, const float* lower,
                           float* x, const float* b, float* r, float* z, float* p, float* v, float* w,
                           int maxIter, float tol, float relTol, float omega, float* stats);
// multicolour SGS-preconditioned BiCGStab (momentum)
void launch_bicgstab_sgs_block(int n, int nInt, const int* cfStart, const int* cfFaces, const int* owner, const int* neighbour,
                               const float* diag, const float* upper, const float* lower,
                               float* x, const float* b, float* r, float* rhat, float* p, float* v,
                               float* s, float* t, float* phat, float* shat,
                               const int* colorStart, const int* colorCells, int nColors,
                               int maxIter, float tol, float relTol, float* stats);
void launch_bicgstab_block(int n, int nInt, const int* cfStart, const int* cfFaces, const int* owner, const int* neighbour,
                           const float* diag, const float* upper, const float* lower,
                           float* x, const float* b, float* r, float* rhat, float* p, float* v,
                           float* s, float* t, int maxIter, float tol, float relTol, float* stats);

void launch_minmax(const float* f, long long n, float* out2);
// symmetric diagonal scaling of the pressure system: diagS=1, afaceS = aface/(D_o D_n), rhsS = rhs/D, y0 = D*x
void launch_pressure_scale(const GpuGeom& G, const float* D, const float* diag, const float* aface, const float* rhs,
                           const float* x, float* diagS, float* afaceS, float* rhsS, float* y0);
void launch_pressure_unscale(const float* D, const float* y, float* x, long long n);

// multi-block (spin-barrier) SGS-PCG for pressure on larger meshes
void launch_pcg_sgs_grid(int n, int nInt, const int* cfStart, const int* cfFaces, const int* owner, const int* neighbour,
                         const float* diag, const float* upper, const float* lower,
                         float* x, const float* b, float* r, float* z, float* p, float* v,
                         const int* colorStart, const int* colorCells, int nColors,
                         int maxIter, float tol, float relTol, int sgsSweeps, float* gscal, int* gbar, int nBlocks, int* stats);

// --- diagnostics --------------------------------------------------------------
// out2[0]=max Co, out2[1]=max alphaCo (0.5*dt*max sum(|phi|*a(1-a))/V)
void launch_courant_vof(const GpuGeom& G, const float* phi, const float* alpha, float* aB,
                        const int* bcA, float dt, float* out2);


void launch_plic_recon(const GpuGeom& G, const int* polyStart, const float* polyX, const float* polyY,
                       const float* alpha, const float* gradA, float* nX, float* nY, float* dOut, int* has);
void launch_plic_flux(const GpuGeom& G, const int* polyStart, const float* polyX, const float* polyY,
                      const float* alpha, const float* nX, const float* nY, const float* dIn, const int* has,
                      const float* phi, float dtSub, const float* Ux, const float* Uy, float* dFlux);
void launch_plic_update(const GpuGeom& G, const float* dFlux, float* alphaNew);

void launch_plic_sums(const GpuGeom& G, const float* dFlux, float* outS, float* inS);
void launch_plic_limits(const GpuGeom& G, const float* alpha, const float* outS, const float* inS, float* fOut, float* fIn);
void launch_plic_scale(const GpuGeom& G, float* dFlux, const float* fOut, const float* fIn);
void launch_gas_diag_floor(const GpuGeom& G, const float* alpha, float* diag, float eps, float rel);
}  // namespace gpufvm
