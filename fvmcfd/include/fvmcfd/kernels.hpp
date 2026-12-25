// fvmcfd — HIP kernel launcher declarations + device structs (single precision)
#pragma once

#include <cstdint>

namespace fvmcfd {

enum BcCodeU : int {
    BCU_FIXED = 0, BCU_ZEROGRAD = 1, BCU_SLIP = 2, BCU_EMPTY = 3,
    BCU_FREESTREAM = 4, BCU_INLETOUTLET = 5, BCU_MOVINGWALL = 6, BCU_PRESSUREINLET = 7, BCU_AMI = 8
};
enum BcCodeP : int { BCP_FIXED = 0, BCP_ZEROGRAD = 1, BCP_EMPTY = 2, BCP_FREESTREAM = 3, BCP_INLETOUTLET = 4, BCP_TOTALPRESSURE = 5, BCP_AMI = 6 };
enum BcCodeS : int {
    BCS_FIXED = 0, BCS_ZEROGRAD = 1, BCS_EMPTY = 2, BCS_INLETOUTLET = 3, BCS_OMEGAWALL = 4, BCS_FIXEDGRADIENT = 5, BCS_AMI = 6
};
enum BcCodeNut : int { BCN_WALL = 0, BCN_NORMAL = 1, BCN_NUTK = 2, BCN_SPALDING = 3, BCN_NUTU = 4, BCN_NUTKROUGH = 5 };
// BCN_WALL = nutLowReWallFunction (nut=0 at wall); BCN_NORMAL = zeroGradient/pass-through;
// BCN_NUTK = nutkWallFunction (y+ from cell k; nutUSpalding currently uses the same k-based path)

// Non-owning device views of mesh geometry and per-face coefficients.
struct GpuGeom {
    int nCells = 0, nFaces = 0, nIntFaces = 0, nBFaces = 0;
    const int* owner = nullptr;
    const int* neighbour = nullptr;
    const int* cfStart = nullptr;
    const int* cfFaces = nullptr;
    const float* Sfx = nullptr;
    const float* Sfy = nullptr;
    const float* Sfz = nullptr;
    const float* magSf = nullptr;
    const float* Cfx = nullptr;
    const float* Cfy = nullptr;
    const float* Cfz = nullptr;
    const float* delta = nullptr;  // nonOrthDeltaCoeffs
    const float* Kx = nullptr;     // |Sf|*nonOrthCorrectionVector (internal; 0 boundary)
    const float* Ky = nullptr;
    const float* Kz = nullptr;
    const float* w = nullptr;      // owner interpolation weight
    const float* mask = nullptr;   // 1 active face, 0 empty-patch face
    const float* Cx = nullptr;
    const float* Cy = nullptr;
    const float* Cz = nullptr;
    const float* V = nullptr;      // cell volume
    const float* wallDist = nullptr;
    const float* phiG = nullptr;   // mesh flux (Ug.Sf) per face (nFaces)
    const float* ugx = nullptr;    // mesh velocity at boundary faces (nBFaces)
    const float* ugy = nullptr;
    const float* ugz = nullptr;
    const float* faceRotAxX = nullptr;    // rotational cyclic merged faces (null -> none)
    const float* faceRotAxY = nullptr;
    const float* faceRotAxZ = nullptr;
    const float* faceRotCx = nullptr;
    const float* faceRotCy = nullptr;
    const float* faceRotCz = nullptr;
    const float* faceRotAngle = nullptr;
    const float* faceShiftX = nullptr;
    const float* faceShiftY = nullptr;
    const float* faceShiftZ = nullptr;
};

struct GpuU {
    float* x = nullptr;
    float* y = nullptr;
    float* z = nullptr;
    const float* oldx = nullptr;
    const float* oldy = nullptr;
    const float* oldz = nullptr;
    const float* old2x = nullptr;
    const float* old2y = nullptr;
    const float* old2z = nullptr;
    float* bx = nullptr;
    float* by = nullptr;
    float* bz = nullptr;
    float* vf = nullptr;
    float* refx = nullptr;
    float* refy = nullptr;
    float* refz = nullptr;
};

struct GpuS {
    float* f = nullptr;
    const float* old = nullptr;
    const float* old2 = nullptr;
    float* face = nullptr;
    float* vf = nullptr;
    float* ref = nullptr;
};

// --- motion / geometry -------------------------------------------------------
void launch_rotate_geometry(const float* axis, const float* origin, float theta,
                            int nFaces, int nCells,
                            const float* cf0x, const float* cf0y, const float* cf0z,
                            float* cfx, float* cfy, float* cfz,
                            const float* sf0x, const float* sf0y, const float* sf0z,
                            float* sfx, float* sfy, float* sfz,
                            const float* k0x, const float* k0y, const float* k0z,
                            float* kx, float* ky, float* kz,
                            const float* c0x, const float* c0y, const float* c0z,
                            float* cx, float* cy, float* cz);

void launch_translate_geometry(float dx, float dy, float dz, int nFaces, int nCells,
                              const float* cf0x, const float* cf0y, const float* cf0z,
                              float* cfx, float* cfy, float* cfz,
                              const float* sf0x, const float* sf0y, const float* sf0z,
                              float* sfx, float* sfy, float* sfz,
                              const float* k0x, const float* k0y, const float* k0z,
                              float* kx, float* ky, float* kz,
                              const float* c0x, const float* c0y, const float* c0z,
                              float* cx, float* cy, float* cz);
void launch_mesh_velocity_translate(const GpuGeom& G, float vx, float vy, float vz,
                                    float* phiG, float* ugx, float* ugy, float* ugz);
void launch_mesh_velocity(const GpuGeom& G, const float* omega, const float* origin,
                          float* phiG, float* ugx, float* ugy, float* ugz);

// --- boundary conditions -----------------------------------------------------
void launch_bc_u(const GpuGeom& G, const int* bcType,
                 const float* inRefx, const float* inRefy, const float* inRefz,
                 const float* Ux, const float* Uy, const float* Uz,
                 float* Ubx, float* Uby, float* Ubz,
                 float* vfU, float* refUx, float* refUy, float* refUz,
                 const float* phi, const float* ugx, const float* ugy, const float* ugz, const float* rhoFace = nullptr);

void launch_bc_p(const GpuGeom& G, const int* bcType, const float* inRef,
                 const float* p, float* pb, float* vfP, float* refP,
                 const float* Ux, const float* Uy, const float* Uz,
                 const float* Ubx, const float* Uby, const float* Ubz, float rho, const float* rhoFace = nullptr);

void launch_bc_scalar(const GpuGeom& G, const int* bcType, const float* inRef,
                      const float* f, float* fb, float* vf, float* ref,
                      const float* phi);

// --- face flux ---------------------------------------------------------------
void launch_phi_from_u(const GpuGeom& G, const float* Ux, const float* Uy, const float* Uz,
                       const float* Ubx, const float* Uby, const float* Ubz, float* phi);
void launch_phi_abs_from_u(const GpuGeom& G, const float* Ux, const float* Uy, const float* Uz,
                           const float* Ubx, const float* Uby, const float* Ubz, float* phiAbs);
void launch_phi_sub_mesh(const GpuGeom& G, float* phi, const float* phiG);
void launch_phi_divergence(const GpuGeom& G, const float* phi, float* div);
void launch_phi_hbya(const GpuGeom& G, const float* Hx, const float* Hy, const float* Hz,
                     const float* Ubx, const float* Uby, const float* Ubz,
                     const float* Uox, const float* Uoy, const float* Uoz,
                     const float* phiOld, const float* phiGoldOld, const float* rAU,
                     float dt, int useDdtCorr, float* phiHbyA);
void launch_phi_hbya_comp_ddtcorr(const GpuGeom& G, const float* phiHbyAvol, const float* phiOld,
                                  const float* Uox, const float* Uoy, const float* Uoz,
                                  const float* rhof, const float* rAUeff, float dt, float* out,
                                  const float* rhoOld);
void launch_phi_correct(const GpuGeom& G, const float* phiHbyA, const float* rAU,
                        const float* p, const float* vfP, const float* refP,
                        const float* gradP, float* phi);

// --- gradients ---------------------------------------------------------------
void launch_grad_scalar(const GpuGeom& G, const float* f, const float* fb, float* grad);
void launch_grad_vector(const GpuGeom& G, const float* ux, const float* uy, const float* uz,
                        const float* ubx, const float* uby, const float* ubz, float* gradU);
void launch_limit_grad_u(const GpuGeom& G, const float* ux, const float* uy, const float* uz,
                         const float* ubx, const float* uby, const float* ubz, float* gradU);

// --- momentum / pressure -----------------------------------------------------
void launch_momentum_assemble(const GpuGeom& G, const GpuU& U, const float* phi,
                              const float* gradU, const float* gradP, const float* nuEffCell,
                              const float* nutB, float nu,
                              float dt, int backward, int convScheme, float convK, float relax, int steady,
                              float* diag, float* upper, float* lower,
                              float* rhsX, float* rhsY, float* rhsZ, const float* rho, const float* rhoOld);
void launch_p_relax(const GpuGeom& G, float* p, const float* pOld, float alpha);
void launch_make_solve_rhs(const GpuGeom& G, const float* rhsX, const float* rhsY, const float* rhsZ,
                           const float* gradP, float* outX, float* outY, float* outZ);
void launch_hbya(const GpuGeom& G, const float* Ux, const float* Uy, const float* Uz,
                 const float* diag, const float* upper, const float* lower,
                 const float* rhsX, const float* rhsY, const float* rhsZ,
                 float* Hx, float* Hy, float* Hz, float* rAU);
void launch_update_u(const GpuGeom& G, const float* Hx, const float* Hy, const float* Hz,
                     const float* rAU, const float* gradP, float* Ux, float* Uy, float* Uz);
void launch_pressure_assemble(const GpuGeom& G, const float* rAU, const float* phiHbyA,
                              const float* vfP, const float* refP, const float* gradP,
                              float* diag, float* upper, float* lower, float* rhs,
                              float* aface, const float* srcCell,
                              const float* T, float Rgas, const float* pOld, float dt,
                              const float* phid, float pAbs, const float* pField, float* wlimOut);
void launch_pin_pressure(float* diag, float* rhs, int refCell, float refValue);
void launch_disp_laplace_assemble(const GpuGeom& G, const float* vfB, const float* refB,
                                  float* diag, float* upper, float* lower, float* rhs);
void launch_mesh_velocity_disp(const GpuGeom& G, const float* cfOldX, const float* cfOldY, const float* cfOldZ,
                               float dt, float* phiG, float* ugx, float* ugy, float* ugz);
void launch_transonic_phid(const GpuGeom& G, const float* phiVolH, const float* T, float Rgas, float* phid);
void launch_phi_add_conv(const GpuGeom& G, const float* phid, const float* p,
                         const float* vfP, const float* refP, float pAbs, float* phi, const float* wlim);

// --- scalar transport & turbulence -------------------------------------------
void launch_scalar_assemble(const GpuGeom& G, const GpuS& S, const float* phi,
                            const float* gradPhi, const float* diffCell, const float* nutB,
                            const float* srcExplicit, const float* sinkImplicit,
                            float dt, int backward, float relax, int steady,
                            float* diag, float* upper, float* lower, float* rhs,
                            const float* rho, const float* rhoOld,
                            int convScheme, float convK);

void launch_les_smagorinsky(const GpuGeom& G, const float* gradU, const float* lesDelta,
                            float cs, float* nut);
void launch_les_wale(const GpuGeom& G, const float* gradU, const float* lesDelta,
                     float cw, float* nut);

void launch_sst_eval(const GpuGeom& G, const float* k, const float* omega,
                     const float* nutOld, const float* gradU, const float* gradK,
                     const float* gradOmega, float nu,
                     float* nut, float* pk, float* gamma, float* beta,
                     float* alphaK, float* alphaOmega, float* pom, float* betaStarOmega,
                     float* betaOmega, float* crossDiff, float* gbyNu,
                     float* f23, float* sqrtS2);
void launch_sst_sources(const GpuGeom& G, const float* k, const float* omega,
                        const float* pk, const float* gamma, const float* beta,
                        const float* pom, const float* betaStarOmega, const float* betaOmega,
                        const float* crossDiff, const float* gbyNu, const float* divU,
                        float* srcK, float* sinkK, float* srcOmega, float* sinkOmega);
void launch_omega_wall_cells(const GpuGeom& G, const int* bcTypeOmega, const float* k,
                             float nu, float* omega);
void launch_nut_boundary(const GpuGeom& G, const int* bcTypeNut, const float* nut, const float* k, float nu,
                         const float* Ux, const float* Uy, const float* Uz,
                         const float* Ubx, const float* Uby, const float* Ubz,
                         float* nutB, const float* ksB, const float* csB);
void launch_momentum_source_box(const GpuGeom& G, const float* spec, int nSrc, float* rhsX, float* rhsY, float* rhsZ);
void launch_porous_source_box(const GpuGeom& G, const float* spec, int nSrc, float mu, float rho,
                             const float* Ux, const float* Uy, const float* Uz, float* diag);
// Per-fan axial-velocity projection over the selected cells, summed on the device
// (double accumulation in fanCells order). One double per fan is copied back.
void launch_fan_rho_avg(const int* fanOff, const int* fanIdx, const double* fanVol,
                           const float* rho, int nFan, double* out);
void launch_fan_projection(const int* fanOff, const int* fanIdx, const double* fanVol,
                           const float* Ux, const float* Uy, const float* Uz,
                           const double* axes, int nFan, double* out);
void launch_face_rho(const GpuGeom& G, const float* rho, float* rhof);
void launch_div_arr(long long n, const float* a, const float* b, float* out);
void launch_mul_arr(long long n, const float* a, const float* b, float* out);
void launch_pressure_work(const GpuGeom& G, const float* p, const float* pOld, float dt, int steady,
                          const float* gradP, const float* Ux, const float* Uy, const float* Uz,
                          const float* rho, float cp, float* src);
void launch_ddt_rho_src(const GpuGeom& G, const float* p, const float* pOld, const float* rho, const float* rhoOld,
                        const float* T, float Rgas, float dt, float* out);
void launch_mu_b(const GpuGeom& G, const float* rho, const float* nutB, float nu, float* out);
void launch_ami_exchange_scalar(const GpuGeom& G, const int* bcType, int amiCode,
                                const int* rowPtr, const int* col, const float* w,
                                const float* dP, const float* dQ, const float* cellFld, float* inRef);
void launch_ami_exchange_vector(const GpuGeom& G, const int* bcType, int amiCode,
                                const int* rowPtr, const int* col, const float* w,
                                const float* dP, const float* dQ,
                                const float* rotAxX, const float* rotAxY, const float* rotAxZ,
                                const float* rotAng,
                                const float* cellUx, const float* cellUy, const float* cellUz,
                                float* inUx, float* inUy, float* inUz);
void launch_buoyancy_source(const GpuGeom& G, const float* T, float TRef, float beta,
                              float gx, float gy, float gz, float rho0,
                              float* rhsX, float* rhsY, float* rhsZ);
void launch_thermo_rho(const GpuGeom& G, const float* p, const float* T, float pAbs, float Rgas, float* rho, float relax);
void launch_momentum_source_sel(const GpuGeom& G, const float* spec, const int* sel, int nSrc, float* rhsX, float* rhsY, float* rhsZ);
void launch_porous_source_sel(const GpuGeom& G, const float* spec, const int* sel, int nSrc, float mu, float rho,
                              const float* Ux, const float* Uy, const float* Uz, float* diag,
                              const float* rhoCell = nullptr);
void launch_sst_bounds(const GpuGeom& G, float* k, float* omega, float nu, float kMin);
void launch_k_sources(const GpuGeom& G, const float* k, const float* omega, const float* gbyNu,
                      const float* nutOld, const float* divU, float* srcK, float* sinkK);
void launch_nut_final(const GpuGeom& G, const float* k, const float* omega, const float* f23,
                      const float* sqrtS2, float a1, float b1, float* nut);
void launch_divu_abs(const GpuGeom& G, const float* phi, const float* phiG, float* divU, const float* rho);
void launch_courant_max(const GpuGeom& G, const float* phi, float dt, float* out);
void launch_nu_plus_nut(const float* alpha, const float* nut, float nu, float* out, long long n);
void launch_add_const(const float* a, float c, float* out, long long n);
void launch_pin_omega_cells(const GpuGeom& G, const int* omegaWallCell, const float* k,
                            float nu, float* diag, float* upper, float* lower, float* rhs);
// --- k-epsilon (standard, OpenFOAM-12 kEpsilon) ---
// GbyNu = dev(twoSymm(gradU)) && gradU; G = nutOld*GbyNu.
void launch_ke_eval(const GpuGeom& G, const float* gradU, const float* nutOld,
                    float* gbyNu, float* gProd);
// epsilonWallFunction wall-cell treatment: recompute eps and G in wall-adjacent cells.
void launch_ke_wall_cells(const GpuGeom& G, const int* bcTypeEps, const float* k, float* eps,
                          const float* nutB, const float* Ux, const float* Uy, const float* Uz,
                          const float* Ubx, const float* Uby, const float* Ubz,
                          float nu, float* gProd);
void launch_ke_eps_sources(const GpuGeom& G, const float* k, const float* eps, const float* gProd,
                           const float* divU, float* srcEps, float* sinkEps,
                           float C1, float C2, float C3);
void launch_ke_k_sources(const GpuGeom& G, const float* k, const float* eps, const float* gProd,
                         const float* divU, float* srcK, float* sinkK);
void launch_ke_bounds(const GpuGeom& G, float* k, float* eps, float nu, float kMin);
void launch_ke_nut(const GpuGeom& G, const float* k, const float* eps, float* nut);
void launch_pin_epsilon_cells(const GpuGeom& G, const int* epsWallCell, const float* k,
                              float nu, float* diag, float* upper, float* lower, float* rhs);

// --- Spalart-Allmaras (OpenFOAM-12 SpalartAllmaras) ---
// Evaluates chi/fv1/fv2/Stilda/fw from the lagged nuTilda, gradU and wall distance;
// nut = fv1*nuTilda, explicit production+lateral diffusion, implicit destruction,
// effective diffusivity (nuTilda+nu)/sigmaNut.
void launch_sa_eval(const GpuGeom& G, const float* nuTilda, const float* gradU, const float* gradNuTilda,
                    float nu, float* nut, float* src, float* sink, float* diff);
void launch_sa_bound(const GpuGeom& G, float* nuTilda);

// --- forces ------------------------------------------------------------------
void launch_force_faces(const GpuGeom& G, const float* pb, const float* Ux, const float* Uy,
                        const float* Uz, const float* Ubx, const float* Uby, const float* Ubz,
                        const float* gradU, const float* nuEffCell, const float* nutB,
                        float nu, float rho, const float* CofR, const int* forceMask, int mode,
                        float* fx, float* fy, float* fz, float* mx, float* my, float* mz, const float* rhoCell = nullptr);
void launch_force_sum(const float* fx, const float* fy, const float* fz,
                      const float* mx, const float* my, const float* mz, long long n, float* out6);

// --- utilities ---------------------------------------------------------------
void launch_fill(float* dst, float v, long long n);
void launch_copy(const float* src, float* dst, long long n);
void launch_negate_copy(const float* src, float* dst, long long n);


void launch_disp_point_accum(const GpuGeom& G, const int* fStart, const int* fVerts,
                             const float* dX, const float* dY, const float* dZ,
                             float* accX, float* accY, float* accZ, float* cnt);
void launch_disp_point_set(int nPts, const float* bx, const float* by, const float* bz,
                           const float* accX, const float* accY, const float* accZ,
                           const float* cnt, float* px, float* py, float* pz);
}  // namespace fvmcfd
