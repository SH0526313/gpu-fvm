// gpufvm - host driver for the GPU VOF-FVM solver (time loop, I/O, diagnostics)
#include "fvmcfd/vof.hpp"
#include "fvmcfd/vof_run.hpp"

#include "fvmcfd/ldu.hpp"
#include "fvmcfd/agmg.hpp"
#include "fvmcfd/mesh_geom.hpp"
#include "fvmcfd/vof_io.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpufvm {

template <typename T>
struct DBuf {
    T* p = nullptr;
    size_t n = 0;
    int id = -1;
    const char* nm = "";
    static int& next_id() { static int c = 0; return c; }
    DBuf() { id = next_id()++; }
    ~DBuf() { if (p) hipFree(p); }
    DBuf(const DBuf&) = delete;
    DBuf& operator=(const DBuf&) = delete;
    void alloc(size_t count)
    {
        if (p) { hipFree(p); p = nullptr; }
        n = count;
        if (count && hipMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)) != hipSuccess)
            throw std::runtime_error("gpufvm: hipMalloc failed");
        if (count) {
            bool zero = std::getenv("GPUFVM_MEMSET_ALL") != nullptr;
            const char* zl = std::getenv("GPUFVM_ZERO_LO");
            const char* zh = std::getenv("GPUFVM_ZERO_HI");
            if (!zero && zl && zh) { const int lo = std::atoi(zl), hi = std::atoi(zh); zero = (id >= lo && id <= hi); }
            if (zero) hipMemset(p, 0, count * sizeof(T));
            if (std::getenv("GPUFVM_DBUF_PRINT")) std::printf("  [dbuf] id=%d n=%zu %s\n", id, count, nm);
        }
    }
    void up(const std::vector<T>& v)
    {
        if (p) { hipFree(p); p = nullptr; }
        n = v.size();
        if (v.empty()) return;
        if (hipMalloc(reinterpret_cast<void**>(&p), v.size() * sizeof(T)) != hipSuccess)
            throw std::runtime_error("gpufvm: hipMalloc failed");
        hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice);
    }
    void dl(void* dst) const
    {
        if (n && p) {
            const hipError_t e = hipMemcpy(dst, p, n * sizeof(T), hipMemcpyDeviceToHost);
            if (e != hipSuccess) {
                std::fprintf(stderr, "DBUF dl fail n=%zu: %s\n", n, hipGetErrorString(e));
                std::exit(4);
            }
        }
    }
    std::vector<T> toHost() const
    {
        std::vector<T> v(n);
        dl(v.data());
        return v;
    }
};


static void syncCheck(const char* where)
{
    if (!std::getenv("GPUFVM_SYNC")) return;
    static float* probe = nullptr;
    if (!probe) hipMalloc(reinterpret_cast<void**>(&probe), sizeof(float));
    const hipError_t e = hipDeviceSynchronize();
    float v = 0.0f;
    const hipError_t e2 = hipMemcpy(&v, probe, sizeof(float), hipMemcpyDeviceToHost);
    if (e != hipSuccess || e2 != hipSuccess) {
        std::fprintf(stderr, "GPUFVM_SYNC FAIL at %s: sync=%s memcpy=%s\n", where, hipGetErrorString(e), hipGetErrorString(e2));
        std::exit(3);
    }
    if (std::getenv("GPUFVM_SYNC")[0] == '2') { std::fprintf(stderr, "GPUFVM_SYNC ok %s\n", where); }
}

static inline float clamp01f(float v) { return std::min(std::max(v, 0.0f), 1.0f); }

static std::string lowerStr(std::string s)
{
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static int mapU(const std::string& raw)
{
    const std::string t = lowerStr(raw);
    if (t == "fixedvalue" || t == "noslip" || t == "rotatingwallvelocity") return VU_FIXED;
    if (t == "zerogradient" || t == "inletoutlet" || t == "pressureinletoutletvelocity") return VU_ZEROGRAD;
    if (t == "slip" || t == "symmetry" || t == "symmetryplane") return VU_SLIP;
    if (t == "empty") return VU_EMPTY;
    throw std::runtime_error("gpufvm: unsupported U BC type '" + raw + "'");
}
static int mapP(const std::string& raw)
{
    const std::string t = lowerStr(raw);
    if (t == "fixedvalue") return VP_FIXED;
    if (t == "zerogradient" || t == "fixedfluxpressure") return VP_ZEROGRAD;
    if (t == "empty") return VP_EMPTY;
    throw std::runtime_error("gpufvm: unsupported p_rgh BC type '" + raw + "'");
}
static int mapA(const std::string& raw)
{
    const std::string t = lowerStr(raw);
    if (t == "fixedvalue") return VA_FIXED;
    if (t == "zerogradient") return VA_ZEROGRAD;
    if (t == "contactangle" || t == "constantalphacontactangle") return VA_CONTACT;
    if (t == "empty") return VA_EMPTY;
    throw std::runtime_error("gpufvm: unsupported alpha BC type '" + raw + "'");
}

class VofSim {
public:
    VofSim(const fvmcfd::VofCaseData& fc, const RunCfg& cfg);
    void run();
    void writeJson();
    void writeFoamFields(const std::string& root);

private:
    fvmcfd::VofCaseData fc_;
    RunCfg cfg_;
    int nC_ = 0, nF_ = 0, nInt_ = 0, nBf_ = 0;
    fvmcfd::MeshGeom mg_;
    std::vector<int> ownerH_, neighH_, cfStartH_, cfFacesH_;
    std::vector<int> polyStartH_;
    std::vector<float> polyXH_, polyYH_;
    std::vector<double> Vh_, cxH_, cyH_, czH_;

    DBuf<int> owner_, neigh_, cfStart_, cfFaces_, bcU_, bcP_, bcA_, clamped_;
    DBuf<float> sfx_, sfy_, sfz_, magSf_, cfx_, cfy_, cfz_, delta_, w_, mask_, cx_, cy_, cz_, V_;
    DBuf<float> ufx_, ufy_, ufz_, pfix_, afix_, theta_, Ubx_, Uby_, Ubz_, pB_, aB_, rhoB_, muB_;
    DBuf<float> Ux_, Uy_, Uz_, Uox_, Uoy_, Uoz_, alpha_, alphaNew_, p_, lam_, phi_;
    DBuf<float> rho_, mu_, nu_, gammaDot_, nuBase_, nuPaste_, gradU_, gradAlpha_, nHatf_, K_;
    DBuf<float> diag_, upper_, lower_, rhsX_, rhsY_, rhsZ_, rhsSX_, rhsSY_, rhsSZ_, Hx_, Hy_, Hz_, rAU_, rAUf_;
    DBuf<float> phiF_, phiP_, phiR_, phiHbyA_, forceFlux_, Fx_, Fy_, Fz_;
    DBuf<float> pDiag_, pUpper_, pLower_, pRhs_, coOut_;
    DBuf<float> fluxLow_, Aanti_, aLow_, aMax_, aMin_, cPlus_, cMinus_;
    DBuf<float> ws1_, ws2_, ws3_, ws4_, ws5_, ws6_, ws7_, ws8_, stats_;
    DBuf<float> pAface_;
    DBuf<float> Dp_, pDiagS_, pAfaceS_, pRhsS_, pY_;
    DBuf<float> kx_, ky_, kz_, gradP_, gradRho_, gradAlphaN_, phiN_, phiRc_;
    DBuf<float> phiOld_, ddtCorrF_;
    DBuf<float> aL_, aLtmp_, zero_;
    DBuf<int> polyStart_, plicHas_;
    DBuf<float> polyX_, polyY_, plicNx_, plicNy_, plicD_, plicFlux_;
    DBuf<float> plicOut_, plicIn_, plicFout_, plicFin_;
    DBuf<float> gscal_;
    DBuf<int> gbar_;
    int nBlocksMB_ = 16;
    bool useTranspose_ = false;   // explicit div(mu*(gradU)^T): off by default (from-0 绋冲畾銆佸揩 5x)
    double maxDtOverride_ = 0.0;
    double debugUmaxThresh_ = 0.0;
    double airClip_ = 0.0;   // 0 = off
    double sharpenGain_ = 1.0;  // 1 = off (diagnostic)
    long long sharpenEvery_ = 200;
    int compMask_ = 0;
    int probeCompEvery_ = 0;
    std::vector<double> snapTimes_;
    size_t snapIdx_ = 0;
    double nextTripleCheck_ = 0.0;
    std::vector<double> refT_, refMz_;
    bool haveRef_ = false;
    bool noLimit_ = false;
    bool gasFreeze_ = false;
    double dtCap_ = 0.0, dtCapUntil_ = 0.0;
    bool geomVof_ = false;
    bool implicitAlpha_ = false;
    int jacobiIters_ = 20;
    DBuf<float> pUpperS_;
    int nNonOrth_ = 1;
    bool momentumPredictor_ = true;
    DBuf<int> colorStart_, colorCells_;
    int nColors_ = 0;
    std::unique_ptr<fvmcfd::AgmgSolver> agmg_;
    bool useAgmg_ = false;
    DBuf<float> alphaS_, aBS_, smoothTmp_;
    struct RotFace { int bf; float rx, ry, rz; };
    std::vector<RotFace> rotFaces_;
    std::vector<float> hUfx_, hUfy_, hUfz_;
    void updateRotatingWall(double time);

    struct Row { double t, dt, amin, amax, avol, drift, co, aco, umax, divmax, mass, ms; };
    std::vector<Row> series_;
    double t_ = 0.0, dt_ = 0.0, tEnd_ = 0.0, maxDeltaT_ = 0.01;
    bool adjust_ = true;
    int maxCo_ = 0.4, maxAlphaCo_ = 0.4; // replaced below (doubles)
    double maxCoD_ = 0.4, maxAlphaCoD_ = 0.4;
    double aVol0_ = 0.0, mass0_ = 0.0, totalV_ = 0.0;
    double aMinGlobal_ = 1e300, aMaxGlobal_ = -1e300, coMaxAll_ = 0.0, acoMaxAll_ = 0.0, driftMax_ = 0.0;
    RheoParams rp_;
    float gx_ = 0, gy_ = 0, gz_ = 0, sigma_ = 0, deltaN_ = 1e-8f, sigCut_ = 0.0f;
    int pRefCell_ = -1; float pRefValue_ = 0;
    float pRelTol_ = 1e-5f;
    int sgsSweeps_ = 1;
    int nAlphaCorr_ = 2, nAlphaSub_ = 2, nAlphaTotal_ = 4, nCorr_ = 2;
    float cAlpha_ = 0.7f;
    double wallS_ = 0.0, wallTot_ = 0.0;
    double nuClipFrac_ = 0.0, sigMin_ = 0.0, sigMax_ = 0.0, sigMed_ = 0.0;
    int wallPasteFaces_ = 0;
    double wallStuckFrac_ = 0.0;
    struct ForceRow { double t, fx, fy, fz, mx, my, mz; };
    std::vector<std::pair<std::string, std::vector<ForceRow>>> patchForces_;
    std::vector<int> wallPatchIdx_;
    std::vector<bool> fixedWallBc_;
    struct F6 { double a,b,c,d,e,f; };
    std::vector<F6> forceSplit_;
    std::vector<std::vector<F6>> patchSplit_;
    long long nStepsDone_ = 0;
    std::vector<float> hAlpha_, hUx_, hUy_, hUz_, hP_, hLam_;

    GpuGeom G() const
    {
        GpuGeom g;
        g.nCells = nC_; g.nFaces = nF_; g.nIntFaces = nInt_; g.nBFaces = nBf_;
        g.owner = owner_.p; g.neighbour = neigh_.p; g.cfStart = cfStart_.p; g.cfFaces = cfFaces_.p;
        g.Sfx = sfx_.p; g.Sfy = sfy_.p; g.Sfz = sfz_.p; g.magSf = magSf_.p;
        g.Cfx = cfx_.p; g.Cfy = cfy_.p; g.Cfz = cfz_.p;
        g.delta = delta_.p; g.w = w_.p; g.mask = mask_.p;
        g.Kx = kx_.p; g.Ky = ky_.p; g.Kz = kz_.p;
        g.Cx = cx_.p; g.Cy = cy_.p; g.Cz = cz_.p; g.V = V_.p;
        return g;
    }
    fvmcfd::LduMatrixView momView() const
    {
        fvmcfd::LduMatrixView v;
        v.nCells = nC_; v.nIntFaces = nInt_;
        v.cfStart = cfStart_.p; v.cfFaces = cfFaces_.p;
        v.owner = owner_.p; v.neighbour = neigh_.p;
        v.diag = diag_.p; v.upper = upper_.p; v.lower = lower_.p;
        return v;
    }
    fvmcfd::LduMatrixView pView() const
    {
        fvmcfd::LduMatrixView v;
        v.nCells = nC_; v.nIntFaces = nInt_;
        v.cfStart = cfStart_.p; v.cfFaces = cfFaces_.p;
        v.owner = owner_.p; v.neighbour = neigh_.p;
        v.diag = pDiag_.p; v.upper = pUpper_.p; v.lower = pLower_.p;
        return v;
    }
};

VofSim::VofSim(const fvmcfd::VofCaseData& fc, const RunCfg& cfg) : fc_(fc), cfg_(cfg)
{
    owner_.nm = "owner_";
    neigh_.nm = "neigh_";
    cfStart_.nm = "cfStart_";
    cfFaces_.nm = "cfFaces_";
    bcU_.nm = "bcU_";
    bcP_.nm = "bcP_";
    bcA_.nm = "bcA_";
    clamped_.nm = "clamped_";
    sfx_.nm = "sfx_";
    sfy_.nm = "sfy_";
    sfz_.nm = "sfz_";
    magSf_.nm = "magSf_";
    cfx_.nm = "cfx_";
    cfy_.nm = "cfy_";
    cfz_.nm = "cfz_";
    delta_.nm = "delta_";
    w_.nm = "w_";
    mask_.nm = "mask_";
    cx_.nm = "cx_";
    cy_.nm = "cy_";
    cz_.nm = "cz_";
    V_.nm = "V_";
    ufx_.nm = "ufx_";
    ufy_.nm = "ufy_";
    ufz_.nm = "ufz_";
    pfix_.nm = "pfix_";
    afix_.nm = "afix_";
    theta_.nm = "theta_";
    Ubx_.nm = "Ubx_";
    Uby_.nm = "Uby_";
    Ubz_.nm = "Ubz_";
    pB_.nm = "pB_";
    aB_.nm = "aB_";
    rhoB_.nm = "rhoB_";
    muB_.nm = "muB_";
    Ux_.nm = "Ux_";
    Uy_.nm = "Uy_";
    Uz_.nm = "Uz_";
    Uox_.nm = "Uox_";
    Uoy_.nm = "Uoy_";
    Uoz_.nm = "Uoz_";
    alpha_.nm = "alpha_";
    alphaNew_.nm = "alphaNew_";
    p_.nm = "p_";
    lam_.nm = "lam_";
    phi_.nm = "phi_";
    rho_.nm = "rho_";
    mu_.nm = "mu_";
    nu_.nm = "nu_";
    gammaDot_.nm = "gammaDot_";
    nuBase_.nm = "nuBase_";
    nuPaste_.nm = "nuPaste_";
    gradU_.nm = "gradU_";
    gradAlpha_.nm = "gradAlpha_";
    nHatf_.nm = "nHatf_";
    K_.nm = "K_";
    diag_.nm = "diag_";
    upper_.nm = "upper_";
    lower_.nm = "lower_";
    rhsX_.nm = "rhsX_";
    rhsY_.nm = "rhsY_";
    rhsZ_.nm = "rhsZ_";
    rhsSX_.nm = "rhsSX_";
    rhsSY_.nm = "rhsSY_";
    rhsSZ_.nm = "rhsSZ_";
    Hx_.nm = "Hx_";
    Hy_.nm = "Hy_";
    Hz_.nm = "Hz_";
    rAU_.nm = "rAU_";
    rAUf_.nm = "rAUf_";
    phiF_.nm = "phiF_";
    phiP_.nm = "phiP_";
    phiR_.nm = "phiR_";
    phiHbyA_.nm = "phiHbyA_";
    forceFlux_.nm = "forceFlux_";
    Fx_.nm = "Fx_";
    Fy_.nm = "Fy_";
    Fz_.nm = "Fz_";
    pDiag_.nm = "pDiag_";
    pUpper_.nm = "pUpper_";
    pLower_.nm = "pLower_";
    pRhs_.nm = "pRhs_";
    coOut_.nm = "coOut_";
    fluxLow_.nm = "fluxLow_";
    Aanti_.nm = "Aanti_";
    aLow_.nm = "aLow_";
    aMax_.nm = "aMax_";
    aMin_.nm = "aMin_";
    cPlus_.nm = "cPlus_";
    cMinus_.nm = "cMinus_";
    ws1_.nm = "ws1_";
    ws2_.nm = "ws2_";
    ws3_.nm = "ws3_";
    ws4_.nm = "ws4_";
    ws5_.nm = "ws5_";
    ws6_.nm = "ws6_";
    ws7_.nm = "ws7_";
    ws8_.nm = "ws8_";
    stats_.nm = "stats_";
    pAface_.nm = "pAface_";
    Dp_.nm = "Dp_";
    pDiagS_.nm = "pDiagS_";
    pAfaceS_.nm = "pAfaceS_";
    pRhsS_.nm = "pRhsS_";
    pY_.nm = "pY_";
    kx_.nm = "kx_";
    ky_.nm = "ky_";
    kz_.nm = "kz_";
    gradP_.nm = "gradP_";
    gradRho_.nm = "gradRho_";
    gradAlphaN_.nm = "gradAlphaN_";
    phiN_.nm = "phiN_";
    phiRc_.nm = "phiRc_";
    phiOld_.nm = "phiOld_";
    ddtCorrF_.nm = "ddtCorrF_";
    aL_.nm = "aL_";
    aLtmp_.nm = "aLtmp_";
    zero_.nm = "zero_";
    polyStart_.nm = "polyStart_";
    plicHas_.nm = "plicHas_";
    polyX_.nm = "polyX_";
    polyY_.nm = "polyY_";
    plicNx_.nm = "plicNx_";
    plicNy_.nm = "plicNy_";
    plicD_.nm = "plicD_";
    plicFlux_.nm = "plicFlux_";
    gscal_.nm = "gscal_";
    gbar_.nm = "gbar_";
    pUpperS_.nm = "pUpperS_";
    colorStart_.nm = "colorStart_";
    colorCells_.nm = "colorCells_";
    alphaS_.nm = "alphaS_";
    aBS_.nm = "aBS_";
    smoothTmp_.nm = "smoothTmp_";
    const fvmcfd::PolyMesh& m = fc_.mesh;
    nC_ = m.nCells; nF_ = m.nFaces; nInt_ = m.nInternalFaces; nBf_ = nF_ - nInt_;
    mg_ = fvmcfd::computeMeshGeom(m);
    ownerH_ = m.owner; neighH_ = m.neighbour; cfStartH_ = mg_.cfStart; cfFacesH_ = mg_.cfFaces;
    Vh_ = mg_.cellVolume;
    cxH_.resize(nC_); cyH_.resize(nC_); czH_.resize(nC_);
    for (int i = 0; i < nC_; ++i) {
        cxH_[i] = mg_.cellCentre[i].x; cyH_[i] = mg_.cellCentre[i].y; czH_[i] = mg_.cellCentre[i].z;
    }
    owner_.up(ownerH_); neigh_.up(neighH_); cfStart_.up(cfStartH_); cfFaces_.up(cfFacesH_);
    if (std::getenv("GPUFVM_VOF_GEOM") || std::getenv("GPUFVM_POLY_ALWAYS")) {
        // PLIC 2D cell polygons in x-y (used only when GPUFVM_VOF_GEOM=1; POLY_ALWAYS = hygiene A/B switch)
        polyStartH_.assign(nC_ + 1, 0);
        std::vector<std::pair<float, float>> vb;
        for (int c = 0; c < nC_; ++c) {
            vb.clear();
            for (int e = cfStartH_[c]; e < cfStartH_[c + 1]; ++e) {
                const int fi = cfFacesH_[e];
                for (int k = m.faceStart[fi]; k < m.faceStart[fi + 1]; ++k) {
                    const fvmcfd::Vec3& P = m.points[m.faceVerts[k]];
                    const float x = (float)P.x, y = (float)P.y;
                    bool dup = false;
                    for (const auto& q : vb) if (fabsf(q.first - x) < 1e-7f && fabsf(q.second - y) < 1e-7f) { dup = true; break; }
                    if (!dup) vb.push_back({x, y});
                }
            }
            double cx = 0.0, cy = 0.0;
            for (const auto& q : vb) { cx += q.first; cy += q.second; }
            if (!vb.empty()) { cx /= (double)vb.size(); cy /= (double)vb.size(); }
            std::sort(vb.begin(), vb.end(), [&](const std::pair<float, float>& a_, const std::pair<float, float>& b_) {
                return std::atan2((double)a_.second - cy, (double)a_.first - cx) < std::atan2((double)b_.second - cy, (double)b_.first - cx);
            });
            for (const auto& q : vb) { polyXH_.push_back(q.first); polyYH_.push_back(q.second); }
            polyStartH_[c + 1] = (int)polyXH_.size();
        }
        polyStart_.up(polyStartH_); polyX_.up(polyXH_); polyY_.up(polyYH_);
        if (std::getenv("GPUFVM_DEBUG_POLY")) {
            int maxv = 0; long long bad = 0;
            for (int c = 0; c < nC_; ++c) {
                const int s0 = polyStartH_[c], s1 = polyStartH_[c + 1], n = s1 - s0;
                if (n > maxv) maxv = n;
                double A2 = 0.0;
                for (int k = 0; k < n; ++k) { const int j = (k + 1 == n) ? 0 : k + 1;
                    A2 += (double)polyXH_[s0 + k] * polyYH_[s0 + j] - (double)polyXH_[s0 + j] * polyYH_[s0 + k]; }
                const double A = 0.5 * A2;
                if (n < 3 || A <= 0.0) ++bad;
                if (c < 5) std::printf("  [poly] c=%d n=%d area=%.4g V=%.4g dz=V/A=%.4g\n", c, n, A, Vh_[c], Vh_[c] / A);
            }
            std::printf("  [poly] maxv=%d bad=%lld\n", maxv, bad);
        }
    }
    {
        // greedy colouring of the cell adjacency graph (for the SGS preconditioner)
        std::vector<int> col(nC_, -1);
        int nc = 0;
        std::vector<int> used;
        for (int i = 0; i < nC_; ++i) {
            used.clear();
            for (int e = cfStartH_[i]; e < cfStartH_[i + 1]; ++e) {
                const int f = cfFacesH_[e];
                if (f >= nInt_) continue;
                const int o = ownerH_[f], nb = neighH_[f];
                const int j = (o == i) ? nb : o;
                if (col[j] >= 0) used.push_back(col[j]);
            }
            int c = 0;
            bool clash = true;
            while (clash) {
                clash = false;
                for (int u : used) if (u == c) { clash = true; break; }
                if (clash) ++c;
            }
            col[i] = c;
            if (c + 1 > nc) nc = c + 1;
        }
        nColors_ = nc;
        std::vector<int> cs(nc + 1, 0);
        for (int i = 0; i < nC_; ++i) cs[col[i] + 1]++;
        for (int c = 0; c < nc; ++c) cs[c + 1] += cs[c];
        std::vector<int> cc(nC_);
        std::vector<int> fillPos(cs.begin(), cs.end());
        for (int i = 0; i < nC_; ++i) cc[fillPos[col[i]]++] = i;
        colorStart_.up(cs);
        colorCells_.up(cc);
    }

    std::vector<double> sfx(nF_), sfy(nF_), sfz(nF_), cfx(nF_), cfy(nF_), cfz(nF_), delta(nF_), w(nF_), mag(nF_);
    std::vector<float> mask(nF_, 1.0f);
    for (int f = 0; f < nF_; ++f) {
        sfx[f] = mg_.faceArea[f].x; sfy[f] = mg_.faceArea[f].y; sfz[f] = mg_.faceArea[f].z;
        cfx[f] = mg_.faceCentre[f].x; cfy[f] = mg_.faceCentre[f].y; cfz[f] = mg_.faceCentre[f].z;
        delta[f] = mg_.delta[f]; w[f] = mg_.weight[f]; mag[f] = mg_.magSf[f];
    }
    std::vector<double> kx(nF_), ky(nF_), kz(nF_);
    for (int f = 0; f < nF_; ++f) {
        kx[f] = mg_.nonOrth[f].x; ky[f] = mg_.nonOrth[f].y; kz[f] = mg_.nonOrth[f].z;
    }
    for (const auto& P : m.patches) {
        if (lowerStr(P.type) != "empty") continue;
        for (int f = P.startFace; f < P.startFace + P.nFaces; ++f) { mask[f] = 0.0f; delta[f] = 0.0; kx[f] = ky[f] = kz[f] = 0.0; }
    }
    auto upF = [](DBuf<float>& b, const std::vector<double>& d) {
        std::vector<float> v(d.begin(), d.end()); b.up(v);
    };
    upF(sfx_, sfx); upF(sfy_, sfy); upF(sfz_, sfz); upF(cfx_, cfx); upF(cfy_, cfy); upF(cfz_, cfz);
    upF(delta_, delta); upF(w_, w); upF(magSf_, mag);
    upF(kx_, kx); upF(ky_, ky); upF(kz_, kz);
    upF(cx_, cxH_); upF(cy_, cyH_); upF(cz_, czH_); upF(V_, Vh_);
    mask_.up(mask);

    std::vector<int> bcU(nBf_, VU_ZEROGRAD), bcP(nBf_, VP_ZEROGRAD), bcA(nBf_, VA_ZEROGRAD);
    std::vector<float> ufx(nBf_, 0), ufy(nBf_, 0), ufz(nBf_, 0), pfix(nBf_, 0), afix(nBf_, 0),
        theta(nBf_, 0.5f * 3.14159265358979323846f);
    for (size_t pi = 0; pi < m.patches.size(); ++pi) {
        const auto& P = m.patches[pi];
        const int cu = mapU(fc_.U.bc[pi].type);
        const int cp = mapP(fc_.pRgh.bc[pi].type);
        const int ca = mapA(fc_.alpha.bc[pi].type);
        const int off = P.startFace - nInt_;
        for (int k = 0; k < P.nFaces; ++k) {
            const int bf = off + k;
            if (bf < 0 || bf >= nBf_) continue;
            bcU[bf] = cu; bcP[bf] = cp; bcA[bf] = ca;
            const auto& uv = fc_.U.bc[pi].value;
            if (cu == VU_FIXED && uv.size() >= static_cast<size_t>(3) * P.nFaces) {
                ufx[bf] = static_cast<float>(uv[3 * k + 0]);
                ufy[bf] = static_cast<float>(uv[3 * k + 1]);
                ufz[bf] = static_cast<float>(uv[3 * k + 2]);
            }
            const auto& pv = fc_.pRgh.bc[pi].value;
            if (pv.size() == static_cast<size_t>(P.nFaces)) pfix[bf] = static_cast<float>(pv[k]);
            const auto& av = fc_.alpha.bc[pi].value;
            if (av.size() == static_cast<size_t>(P.nFaces)) afix[bf] = static_cast<float>(av[k]);
            const auto& th = fc_.alpha.bc[pi].theta;
            if (th.size() == static_cast<size_t>(P.nFaces))
                theta[bf] = static_cast<float>(th[k] * 3.14159265358979323846 / 180.0);
        }
    }
    // rotating walls: U_b = omega(t) * (axis x (Cf - origin))
    for (const auto& rw : fc_.rotatingWalls) {
        int pi = -1;
        for (size_t q = 0; q < m.patches.size(); ++q) if (m.patches[q].name == rw.patchName) { pi = (int)q; break; }
        if (pi < 0) throw std::runtime_error("gpufvm: rotatingWall patch not found: " + rw.patchName);
        const double ax = rw.axis.x, ay = rw.axis.y, az = rw.axis.z;
        const double am = std::sqrt(ax * ax + ay * ay + az * az);
        if (am <= 0.0) throw std::runtime_error("gpufvm: rotatingWall axis is zero");
        const double nx = ax / am, ny = ay / am, nz = az / am;
        const auto& P = m.patches[pi];
        for (int k = 0; k < P.nFaces; ++k) {
            const int f = P.startFace + k;
            const int bf = f - nInt_;
            if (bf < 0 || bf >= nBf_) continue;
            bcU[bf] = VU_FIXED;
            const double dx = mg_.faceCentre[f].x - rw.origin.x;
            const double dy = mg_.faceCentre[f].y - rw.origin.y;
            const double dz = mg_.faceCentre[f].z - rw.origin.z;
            const double rx = ny * dz - nz * dy;
            const double ry = nz * dx - nx * dz;
            const double rz = nx * dy - ny * dx;
            rotFaces_.push_back({bf, (float)rx, (float)ry, (float)rz});
        }
    }
    bcU_.up(bcU); bcP_.up(bcP); bcA_.up(bcA);
    ufx_.up(ufx); ufy_.up(ufy); ufz_.up(ufz); pfix_.up(pfix); afix_.up(afix); theta_.up(theta);
    hUfx_ = ufx; hUfy_ = ufy; hUfz_ = ufz;

    std::vector<float> ux(nC_), uy(nC_), uz(nC_), a(nC_), p(nC_);
    for (int i = 0; i < nC_; ++i) {
        ux[i] = static_cast<float>(fc_.U.internal[3 * i + 0]);
        uy[i] = static_cast<float>(fc_.U.internal[3 * i + 1]);
        uz[i] = static_cast<float>(fc_.U.internal[3 * i + 2]);
        a[i] = static_cast<float>(fc_.alpha.internal[i]);
        p[i] = static_cast<float>(fc_.pRgh.internal[i]);
    }
    Ux_.up(ux); Uy_.up(uy); Uz_.up(uz); alpha_.up(a); p_.up(p);
    alphaNew_.alloc(nC_); aL_.alloc(nC_); aLtmp_.alloc(nC_); zero_.alloc(nC_); Uox_.alloc(nC_); Uoy_.alloc(nC_); Uoz_.alloc(nC_);
    lam_.alloc(nC_); rho_.alloc(nC_); mu_.alloc(nC_); nu_.alloc(nC_); gammaDot_.alloc(nC_); nuBase_.alloc(nC_); nuPaste_.alloc(nC_);
    gradU_.alloc(9 * (size_t)nC_); gradAlpha_.alloc(3 * (size_t)nC_); nHatf_.alloc(nF_); K_.alloc(nC_);
    diag_.alloc(nC_); upper_.alloc(nInt_); lower_.alloc(nInt_);
    rhsX_.alloc(nC_); rhsY_.alloc(nC_); rhsZ_.alloc(nC_);
    rhsSX_.alloc(nC_); rhsSY_.alloc(nC_); rhsSZ_.alloc(nC_);
    Hx_.alloc(nC_); Hy_.alloc(nC_); Hz_.alloc(nC_); rAU_.alloc(nC_); rAUf_.alloc(nF_);
    phiF_.alloc(nF_); phiP_.alloc(nF_); phiR_.alloc(nF_); phiHbyA_.alloc(nF_); forceFlux_.alloc(nF_);
    Fx_.alloc(nC_); Fy_.alloc(nC_); Fz_.alloc(nC_);
    pDiag_.alloc(nC_); pUpper_.alloc(nInt_); pLower_.alloc(nInt_); pRhs_.alloc(nC_); coOut_.alloc(2);
    fluxLow_.alloc(nF_); Aanti_.alloc(nF_); aLow_.alloc(nC_); aMax_.alloc(nC_); aMin_.alloc(nC_);
    plicHas_.alloc(nC_); plicNx_.alloc(nC_); plicNy_.alloc(nC_); plicD_.alloc(nC_); plicFlux_.alloc(nF_);
    plicOut_.alloc(nC_); plicIn_.alloc(nC_); plicFout_.alloc(nC_); plicFin_.alloc(nC_);
    ws1_.alloc(nC_); ws2_.alloc(nC_); ws3_.alloc(nC_); ws4_.alloc(nC_); ws5_.alloc(nC_); ws6_.alloc(nC_); ws7_.alloc(nC_); ws8_.alloc(nC_); stats_.alloc(8);
    pAface_.alloc(nInt_);
    kx_.alloc(nF_); ky_.alloc(nF_); kz_.alloc(nF_);
    upF(kx_, kx); upF(ky_, ky); upF(kz_, kz);  // FIX: alloc above wiped the geometry uploaded earlier (kx/ky/kz were garbage)
    gradP_.alloc(3 * (size_t)nC_); gradRho_.alloc(3 * (size_t)nC_); gradAlphaN_.alloc(3 * (size_t)nC_);
    phiN_.alloc(nF_); phiRc_.alloc(nF_); phiOld_.alloc(nF_); ddtCorrF_.alloc(nF_);
    gscal_.alloc(8); gbar_.alloc(2);
    pUpperS_.alloc(nInt_);
    Dp_.alloc(nC_); pDiagS_.alloc(nC_); pAfaceS_.alloc(nInt_); pRhsS_.alloc(nC_); pY_.alloc(nC_);
    alphaS_.alloc(nC_); aBS_.alloc(nBf_); smoothTmp_.alloc(nC_);
    cPlus_.alloc(nC_); cMinus_.alloc(nC_); phi_.alloc(nF_);
    Ubx_.alloc(nBf_); Uby_.alloc(nBf_); Ubz_.alloc(nBf_); pB_.alloc(nBf_); aB_.alloc(nBf_);
    rhoB_.alloc(nBf_); muB_.alloc(nBf_); clamped_.alloc(1);
    {
        int zero = 0;
        hipMemcpy(clamped_.p, &zero, sizeof(int), hipMemcpyHostToDevice);
    }

    const fvmcfd::VofRheologySettings& r = fc_.rheo;
    rp_.model = (r.model == "constant") ? 0
              : (r.model == "muPhiGammaVoFDST") ? 2
              : (r.model == "muPhiGammaVoFDSTrb") ? 3 : 1;
    rp_.rho1 = (float)fc_.ctrl.rho1; rp_.rho2 = (float)fc_.ctrl.rho2;
    rp_.nuAir = (float)fc_.ctrl.nu2; rp_.nu1 = (float)fc_.ctrl.nu1;
    rp_.nuL = (float)r.nuL; rp_.phiMax = (float)r.phiMax; rp_.q = (float)r.q; rp_.phi0 = (float)r.phi0;
    rp_.tau0 = (float)r.tau0; rp_.kHB = (float)r.kHB; rp_.nHB = (float)r.nHB;
    rp_.nuMax = (float)r.nuMax; rp_.srMin = (float)r.srMin;
    rp_.jumpSwitch = r.jumpSwitch ? 1 : 0; rp_.stressTrigger = r.stressTrigger ? 1 : 0;
    rp_.jumpRatio = (float)r.jumpRatio; rp_.gammaOffRatio = (float)r.gammaOffRatio;
    rp_.tauLambda = (float)r.tauLambda; rp_.relaxFactor = (float)r.relaxFactor;
    rp_.sigmaC = (float)r.sigmaC; rp_.rbCoeff = (float)r.rbCoeff; rp_.srRB = (float)r.srRB;
    rp_.lamA = (float)r.lamA; rp_.lamM = (float)r.lamM;
    rp_.lamTransport = r.lambdaTransport ? 1 : 0;
    gx_ = (float)fc_.ctrl.g.x; gy_ = (float)fc_.ctrl.g.y; gz_ = (float)fc_.ctrl.g.z;
    sigma_ = (float)fc_.ctrl.sigma;
    if (const char* e = std::getenv("GPUFVM_SIGCUT")) sigCut_ = (float)std::atof(e);
    pRefCell_ = fc_.ctrl.pRefCell; pRefValue_ = (float)fc_.ctrl.pRefValue;
    nAlphaCorr_ = std::max(1, fc_.ctrl.nAlphaCorr);
    if (const char* e = std::getenv("GPUFVM_NALPHACORR")) nAlphaCorr_ = std::max(1, std::atoi(e));
    nAlphaSub_ = std::max(1, fc_.ctrl.nAlphaSubCycles);
    if (const char* e = std::getenv("GPUFVM_NALPHASUB")) nAlphaSub_ = std::max(1, std::atoi(e));
    nAlphaTotal_ = nAlphaCorr_ * nAlphaSub_;
    nCorr_ = std::max(1, fc_.ctrl.nCorr);
    nNonOrth_ = std::max(1, fc_.ctrl.nNonOrth);
    momentumPredictor_ = fc_.ctrl.momentumPredictor;
    if (const char* e = std::getenv("GPUFVM_NCORR")) nCorr_ = std::max(1, std::atoi(e));
    if (const char* e = std::getenv("GPUFVM_NNONORTH")) nNonOrth_ = std::max(1, std::atoi(e));
    if (const char* e = std::getenv("GPUFVM_PTOL")) pRelTol_ = (float)std::atof(e);
    if (const char* e = std::getenv("GPUFVM_MBLOCKS")) nBlocksMB_ = std::atoi(e);
    if (const char* e = std::getenv("GPUFVM_SGS_SWEEPS")) sgsSweeps_ = std::max(1, std::atoi(e));
    if (std::getenv("GPUFVM_TRANSPOSE")) useTranspose_ = true;
    if (std::getenv("GPUFVM_NO_TRANSPOSE")) useTranspose_ = false;
    if (const char* e = std::getenv("GPUFVM_MAXDT")) maxDtOverride_ = std::atof(e);
    if (const char* e = std::getenv("GPUFVM_DEBUG_UMAX")) debugUmaxThresh_ = std::atof(e);
    if (const char* e = std::getenv("GPUFVM_AIRCLIP")) airClip_ = std::atof(e);
    if (const char* e = std::getenv("GPUFVM_SHARPEN")) sharpenGain_ = std::atof(e);
    if (const char* e = std::getenv("GPUFVM_SHARPEN_EVERY")) sharpenEvery_ = std::atoll(e);
    if (std::getenv("GPUFVM_COMPMASK")) compMask_ = 1;
    if (const char* e = std::getenv("GPUFVM_PROBE_COMP")) probeCompEvery_ = std::atoi(e);
    if (const char* e = std::getenv("GPUFVM_SNAP_TIMES")) {
        std::string str(e); size_t pos = 0;
        while (pos <= str.size()) {
            const size_t comma = str.find(',', pos);
            const std::string tok = str.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            if (!tok.empty()) snapTimes_.push_back(std::atof(tok.c_str()));
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        std::sort(snapTimes_.begin(), snapTimes_.end());
    }
    {
        const char* rp = std::getenv("GPUFVM_REF_FORCES");
        std::string path = rp ? rp
            : "D:\\_c_offload\\default-workspace\\fleet3\\work\\lagrangian\\vofs2\\cases\\vofs2_p2mid\\postProcessing\\forces_shell\\0\\forces.dat";
        std::ifstream rf(path);
        if (rf) {
            std::string ln;
            while (std::getline(rf, ln)) {
                if (ln.empty() || ln[0] == '#') continue;
                std::vector<double> v; v.reserve(24);
                const char* c = ln.c_str();
                while (*c) {
                    if (*c == '(' || *c == ')') { ++c; continue; }
                    if ((*c >= '0' && *c <= '9') || *c == '-' || *c == '+' || *c == '.') {
                        char* e = nullptr; const double d = std::strtod(c, &e);
                        if (e == c) break;
                        v.push_back(d); c = e;
                    } else ++c;
                }
                if (v.size() >= 13) { refT_.push_back(v[0]); refMz_.push_back(v[9] + v[12]); }
            }
            haveRef_ = !refT_.empty();
        }
    }
    if (std::getenv("GPUFVM_NOLIMIT")) noLimit_ = true;
    if (std::getenv("GPUFVM_GASFREEZE")) gasFreeze_ = true;
    if (std::getenv("GPUFVM_VOF_GEOM")) geomVof_ = true;
    if (const char* e = std::getenv("GPUFVM_DTCAP")) dtCap_ = std::atof(e);
    if (const char* e = std::getenv("GPUFVM_DTCAP_T")) dtCapUntil_ = std::atof(e);
    if (std::getenv("GPUFVM_IMPLICIT_ALPHA")) implicitAlpha_ = true;
    if (const char* e = std::getenv("GPUFVM_JAC_ITERS")) jacobiIters_ = std::max(1, std::atoi(e));
    if (const char* e = std::getenv("GPUFVM_AIRVISC")) rp_.nuAirArt = (float)std::atof(e);
    // fvmcfd VOF: interface compression coefficient comes from the case
    // (fvSolution alphaControls.cAlpha, or a solvers block named alpha*); 0 disables it.
    // GPUFVM_CALPHA=<val|case> overrides. Compression is applied only across the interface
    // band (0.05 < alpha_f < 0.95) when enabled: the unmasked flux destabilises the air side.
    cAlpha_ = (float)fc_.ctrl.cAlpha;
    if (cAlpha_ > 0.0f) compMask_ = 1;
    if (const char* e = std::getenv("GPUFVM_CALPHA")) {
        if (std::string(e) == "case") cAlpha_ = (float)fc_.ctrl.cAlpha;
        else cAlpha_ = (float)std::atof(e);
    }
    adjust_ = fc_.ctrl.adjustTimeStep;
    maxCoD_ = fc_.ctrl.maxCo; maxAlphaCoD_ = fc_.ctrl.maxAlphaCo; maxDeltaT_ = fc_.ctrl.maxDeltaT;
    if (maxDtOverride_ > 0.0) maxDeltaT_ = maxDtOverride_;
    t_ = fc_.ctrl.startTime;
    if (!cfg_.startTime.empty()) { try { t_ = std::stod(cfg_.startTime); } catch (...) {} }
    tEnd_ = cfg_.endTime >= 0.0 ? cfg_.endTime : fc_.ctrl.endTime;
    dt_ = cfg_.dt > 0.0 ? cfg_.dt : fc_.ctrl.deltaT;
    for (double v : Vh_) totalV_ += v;
    double avgV = totalV_ / nC_;
    deltaN_ = static_cast<float>(1e-8 / std::cbrt(std::max(avgV, 1e-30)));

    if (cfg_.verbose) {
        for (const auto& rw : fc_.rotatingWalls) {
            std::printf("rotwall '%s': n=%zu", rw.patchName.c_str(), rw.times.size());
            for (size_t q = 0; q < rw.times.size() && q < 4; ++q) std::printf(" (%.4g,%.4g)", rw.times[q], rw.omegas[q]);
            std::printf(" ...");
            if (!rw.times.empty()) std::printf(" last=(%.4g,%.4g)", rw.times.back(), rw.omegas.back());
            std::printf("\n");
        }
        std::printf("rotFaces=%zu t_=%.4g\n", rotFaces_.size(), t_);
    }
    updateRotatingWall(t_);
    if (cfg_.verbose && !rotFaces_.empty()) std::printf("wall vel sample: bf=%d U=(%.4g,%.4g)\n", rotFaces_[0].bf, hUfx_[rotFaces_[0].bf], hUfy_[rotFaces_[0].bf]);
    launch_bc_alpha(G(), bcA_.p, afix_.p, alpha_.p, aB_.p);
    syncCheck("s-bca");
    launch_bc_u(G(), bcU_.p, ufx_.p, ufy_.p, ufz_.p, Ux_.p, Uy_.p, Uz_.p, Ubx_.p, Uby_.p, Ubz_.p);
    syncCheck("s-bcu");
    launch_bc_p(G(), bcP_.p, pfix_.p, p_.p, pB_.p);
    syncCheck("s-bcp");
    launch_phi_from_u(G(), Ux_.p, Uy_.p, Uz_.p, Ubx_.p, Uby_.p, Ubz_.p, bcU_.p, phi_.p);
    syncCheck("s-phi");
    {
        std::vector<float> lam0(nC_, 0.0f);
        if (fc_.lambda.present) {
            for (int i = 0; i < nC_; ++i) lam0[i] = static_cast<float>(fc_.lambda.internal[i]);
        }
        lam_.up(lam0);
    }
    launch_vof_grad_vector(G(), Ux_.p, Uy_.p, Uz_.p, Ubx_.p, Uby_.p, Ubz_.p, gradU_.p);
    syncCheck("s-gradU");
    launch_props(G(), alpha_.p, aB_.p, gradU_.p, lam_.p, rp_, rho_.p, mu_.p, nu_.p, gammaDot_.p, nuBase_.p, nuPaste_.p,
                 rhoB_.p, muB_.p);
    syncCheck("s-props");
    hAlpha_ = alpha_.toHost();
    syncCheck("s-tohost");
    aVol0_ = 0.0; mass0_ = 0.0;
    for (int i = 0; i < nC_; ++i) {
        const double av = clamp01f(hAlpha_[i]);
        aVol0_ += av * Vh_[i];
        mass0_ += Vh_[i] * (av * rp_.rho1 + (1.0 - av) * rp_.rho2);
    }
}

void VofSim::updateRotatingWall(double time)
{
    if (rotFaces_.empty() || fc_.rotatingWalls.empty()) return;
    for (const auto& rw : fc_.rotatingWalls) {
        if (rw.times.empty()) continue;
        double om = rw.omegas.back();
        if (time <= rw.times.front()) om = rw.omegas.front();
        else {
            for (size_t i = 0; i + 1 < rw.times.size(); ++i) {
                if (time <= rw.times[i + 1]) {
                    const double t0 = rw.times[i], t1 = rw.times[i + 1];
                    const double w = (t1 > t0) ? (time - t0) / (t1 - t0) : 0.0;
                    om = rw.omegas[i] + w * (rw.omegas[i + 1] - rw.omegas[i]);
                    break;
                }
            }
        }
        for (const auto& rf : rotFaces_) {
            hUfx_[rf.bf] = (float)(om * rf.rx);
            hUfy_[rf.bf] = (float)(om * rf.ry);
            hUfz_[rf.bf] = (float)(om * rf.rz);
        }
    }
    hipMemcpy(ufx_.p, hUfx_.data(), nBf_ * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(ufy_.p, hUfy_.data(), nBf_ * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(ufz_.p, hUfz_.data(), nBf_ * sizeof(float), hipMemcpyHostToDevice);
}

void VofSim::run()
{
    syncCheck("run-start");
    using Clock = std::chrono::steady_clock;
    if (const char* e = std::getenv("GPUFVM_USE_AGMG")) useAgmg_ = (std::atoi(e) != 0);
    if (useAgmg_ && nInt_ > 0) agmg_ = std::make_unique<fvmcfd::AgmgSolver>(nC_, nInt_, ownerH_.data(), neighH_.data());
    const Clock::time_point wallStart = Clock::now();
    const long long maxSteps = cfg_.steps > 0 ? cfg_.steps : (long long)1e9;
    const int printEvery = cfg_.printEvery > 0 ? cfg_.printEvery : 50;
    if (cfg_.verbose) {
        // initial force balance diagnostic: buoyancy face force vs pressure face gradient
        launch_vof_grad_scalar(G(), alpha_.p, aB_.p, gradAlphaN_.p);
        launch_vof_grad_scalar(G(), rho_.p, rhoB_.p, gradRho_.p);
        launch_phi_force_nc(G(), K_.p, alpha_.p, rho_.p, gradAlphaN_.p, gradRho_.p, gx_, gy_, gz_, sigma_, sigCut_, phiF_.p);
        launch_bc_p(G(), bcP_.p, pfix_.p, p_.p, pB_.p);
        launch_vof_grad_scalar(G(), p_.p, pB_.p, gradP_.p);
        launch_phi_p_nc(G(), p_.p, pB_.p, bcP_.p, gradP_.p, phiP_.p);
        launch_face_sub(forceFlux_.p, phiF_.p, phiP_.p, nF_);
        std::vector<float> mm(2);
        launch_minmax(phiF_.p, nF_, coOut_.p); coOut_.dl(mm.data());
        std::printf("  init: phiF min/max = %.3g / %.3g\n", mm[0], mm[1]);
        launch_minmax(phiP_.p, nF_, coOut_.p); coOut_.dl(mm.data());
        std::printf("  init: phiP min/max = %.3g / %.3g\n", mm[0], mm[1]);
        launch_minmax(forceFlux_.p, nF_, coOut_.p); coOut_.dl(mm.data());
        std::printf("  init: phi(force-p) min/max = %.3g / %.3g\n", mm[0], mm[1]);
        launch_reconstruct(G(), forceFlux_.p, Fx_.p, Fy_.p, Fz_.p);
        std::vector<float> fx(nC_), fy(nC_), fz(nC_);
        Fx_.dl(fx.data()); Fy_.dl(fy.data()); Fz_.dl(fz.data());
        std::vector<float> ha = alpha_.toHost(), hp = p_.toHost(), hr = rho_.toHost();
        std::vector<int> idx(nC_);
        for (int i = 0; i < nC_; ++i) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](int a_, int b_) {
            return (double)fx[a_] * fx[a_] + (double)fy[a_] * fy[a_] > (double)fx[b_] * fx[b_] + (double)fy[b_] * fy[b_];
        });
        for (int k = 0; k < 5; ++k) {
            const int i = idx[k];
            std::printf("  init F[%d]=(%.3g,%.3g) |F|=%.3g alpha=%.4g rho=%.4g p=%.4g  at (%.5f,%.5f) V=%.3g\n", i, fx[i], fy[i],
                        std::sqrt((double)fx[i] * fx[i] + (double)fy[i] * fy[i]), ha[i], hr[i], hp[i],
                        cxH_[i], cyH_[i], Vh_[i]);
        }
    }

    for (long long step = 0; step < maxSteps; ++step) {
        if (t_ >= tEnd_ - 1e-15) break;
        const auto s0 = Clock::now();
        auto tick = s0;
        double tAlpha = 0, tProp = 0, tMom = 0, tCorr = 0, tDiag = 0;
        auto mark = [&](double& acc) { const auto t1 = Clock::now(); acc += std::chrono::duration<double, std::milli>(t1 - tick).count(); tick = t1; };
        double dtNew = dt_;
        // --- adaptive time step from the current flux and alpha ---
        if (adjust_ && step > 0) {
            launch_bc_alpha(G(), bcA_.p, afix_.p, alpha_.p, aB_.p);
            launch_courant_vof(G(), phi_.p, alpha_.p, aB_.p, bcA_.p, static_cast<float>(dt_), coOut_.p);
            std::vector<float> co(2);
            coOut_.dl(co.data());
            const double Co = co[0], aCo = co[1];
            double f = 1e30;
            if (Co > 1e-12) f = std::min(f, maxCoD_ / Co);
            if (aCo > 1e-12 && maxAlphaCoD_ > 0.0) f = std::min(f, maxAlphaCoD_ / aCo);
            double dtn = dt_ * std::min(f, 1.1);
            dtn = std::min(dtn, maxDeltaT_);
            dtn = std::max(dtn, 1e-12);
            if (t_ + dtn > tEnd_) dtn = tEnd_ - t_;
            dtNew = dtn;
        } else {
            if (t_ + dtNew > tEnd_) dtNew = tEnd_ - t_;
            if (dtNew <= 0.0) break;
        }
        if (dtCap_ > 0.0 && t_ < dtCapUntil_ && dtNew > dtCap_) dtNew = dtCap_;
        const double dt = dtNew;
        const float dtF = static_cast<float>(dt);
        launch_copy_f(phi_.p, phiOld_.p, nF_);

        // --- alpha transport (explicit FCT, sub-cycled, interface compression) ---
        {
            const int nSub = nAlphaTotal_;
            const float dtSub = static_cast<float>(dt / nSub);
            for (int s = 0; s < nSub; ++s) {
                syncCheck("pre-bc");
                launch_bc_alpha(G(), bcA_.p, afix_.p, alpha_.p, aB_.p);
                syncCheck("a-bc");
                launch_vof_grad_scalar(G(), alpha_.p, aB_.p, gradAlpha_.p);
                syncCheck("a-grad");
                launch_interface(G(), gradAlpha_.p, bcA_.p, theta_.p, aB_.p, deltaN_, nHatf_.p, K_.p);
                syncCheck("a-interface");
                if (geomVof_) {
                    // geometric VOF (2D PLIC): reconstruct plane, sweep-face flux, upwind update
                    launch_plic_recon(G(), polyStart_.p, polyX_.p, polyY_.p, alpha_.p, gradAlpha_.p,
                                      plicNx_.p, plicNy_.p, plicD_.p, plicHas_.p);
                    launch_plic_flux(G(), polyStart_.p, polyX_.p, polyY_.p, alpha_.p, plicNx_.p, plicNy_.p,
                                     plicD_.p, plicHas_.p, phi_.p, dtSub, Ux_.p, Uy_.p, plicFlux_.p);
                    {   // bound the geometric flux (per-cell [0,1]) so the update needs no clamping
                        launch_fill(plicOut_.p, 0.0f, nC_);
                        launch_fill(plicIn_.p, 0.0f, nC_);
                        launch_plic_sums(G(), plicFlux_.p, plicOut_.p, plicIn_.p);
                        launch_plic_limits(G(), alpha_.p, plicOut_.p, plicIn_.p, plicFout_.p, plicFin_.p);
                        launch_plic_scale(G(), plicFlux_.p, plicFout_.p, plicFin_.p);
                    }
                    launch_copy_f(alpha_.p, alphaNew_.p, nC_);
                    launch_plic_update(G(), plicFlux_.p, alphaNew_.p);
                    if (std::getenv("GPUFVM_DEBUG_PLIC")) {
                        std::vector<float> hfl = plicFlux_.toHost(), hphi = phi_.toHost();
                        double sumAbs = 0.0, sumFdt = 0.0; int shown = 0, big = 0;
                        for (int q = 0; q < nInt_; ++q) {
                            const double fdt = std::fabs((double)hphi[q]) * dtSub;
                            sumAbs += std::fabs((double)hfl[q]); sumFdt += fdt;
                            if (fdt > 0 && std::fabs((double)hfl[q]) > 1.000001 * fdt) ++big;
                            if (fdt > 1e-16 && shown < 4) { std::printf("  [plic-flux] f=%d |F|dt=%.4g vol=%.4g ratio=%.4g\n", q, fdt, (double)hfl[q], (double)hfl[q]/fdt); ++shown; }
                        }
                        std::printf("  [plic-flux] sum|vol|=%.4g sum|F|dt=%.4g big=%d\n", sumAbs, sumFdt, big);
                        std::vector<float> hn = alphaNew_.toHost();
                        double mn = 1e30, mx = -1e30; int neg = 0, gt1 = 0;
                        for (int q = 0; q < nC_; ++q) { mn = std::min(mn, (double)hn[q]); mx = std::max(mx, (double)hn[q]);
                            if (hn[q] < 0.0f) ++neg; if (hn[q] > 1.0f) ++gt1; }
                        std::printf("  [plic] step=%lld sub=%d alphaNew min=%.4g max=%.4g neg=%d gt1=%d\n",
                                    step, s, mn, mx, neg, gt1);
                    }
                } else if (implicitAlpha_) {
                    // MULESCorr-like: implicit upwind low-order solution (Jacobi sweeps), then limited correction
                    launch_copy_f(alpha_.p, aL_.p, nC_);
                    for (int it = 0; it < jacobiIters_; ++it) {
                        launch_alpha_upwind_jacobi(G(), alpha_.p, phi_.p, dtSub, aB_.p, bcA_.p, aL_.p, aLtmp_.p);
                        std::swap(aL_.p, aLtmp_.p);
                    }
                    launch_alpha_flux_prep(G(), aL_.p, aB_.p, bcA_.p, phi_.p, nHatf_.p, cAlpha_, dtSub,
                                           fluxLow_.p, Aanti_.p, compMask_);
                    launch_fill(zero_.p, 0.0f, nC_);
                    launch_alpha_limits(G(), aL_.p, zero_.p, aLow_.p, aMax_.p, aMin_.p);
                    launch_alpha_limiter(G(), aLow_.p, aMax_.p, aMin_.p, Aanti_.p, cPlus_.p, cMinus_.p);
                    if (noLimit_) { launch_fill(cPlus_.p, 1.0f, nC_); launch_fill(cMinus_.p, 1.0f, nC_); }
                    launch_alpha_update(G(), aL_.p, zero_.p, Aanti_.p, cPlus_.p, cMinus_.p, alphaNew_.p);
                } else {
                    launch_alpha_flux_prep(G(), alpha_.p, aB_.p, bcA_.p, phi_.p, nHatf_.p, cAlpha_, dtSub,
                                           fluxLow_.p, Aanti_.p, compMask_);
                    syncCheck("alpha-fluxprep");
                    launch_alpha_limits(G(), alpha_.p, fluxLow_.p, aLow_.p, aMax_.p, aMin_.p);
                    if (std::getenv("GPUFVM_BOUNDSLOW")) launch_alpha_bounds2(G(), aLow_.p, aMax_.p, aMin_.p);
                    if (std::getenv("GPUFVM_GLOBALBOUNDS")) { launch_fill(aMax_.p, 1.0f, nC_); launch_fill(aMin_.p, 0.0f, nC_); }
                    syncCheck("alpha-limits");
                    launch_alpha_limiter(G(), aLow_.p, aMax_.p, aMin_.p, Aanti_.p, cPlus_.p, cMinus_.p);
                    if (noLimit_) { launch_fill(cPlus_.p, 1.0f, nC_); launch_fill(cMinus_.p, 1.0f, nC_); }
                    syncCheck("alpha-limiter");
                    launch_alpha_update(G(), alpha_.p, fluxLow_.p, Aanti_.p, cPlus_.p, cMinus_.p, alphaNew_.p);
                    syncCheck("alpha-update");
                }
                syncCheck("pre-clamp");
                std::swap(alpha_.p, alphaNew_.p);
                if (!std::getenv("GPUFVM_NOCLAMP")) launch_alpha_clamp(alpha_.p, nC_, clamped_.p);
                syncCheck("post-clamp");
            }
            launch_bc_alpha(G(), bcA_.p, afix_.p, alpha_.p, aB_.p);
            // curvature from a smoothed alpha (spurious-current damping), force still from the sharp alpha
            launch_copy_f(alpha_.p, alphaS_.p, nC_);
            if (std::getenv("GPUFVM_SMOOTH")) launch_smooth_field(G(), alphaS_.p, smoothTmp_.p, nC_, 2, 0.5f);
            launch_bc_alpha(G(), bcA_.p, afix_.p, alphaS_.p, aBS_.p);
            launch_vof_grad_scalar(G(), alphaS_.p, aBS_.p, gradAlpha_.p);
            launch_interface(G(), gradAlpha_.p, bcA_.p, theta_.p, aBS_.p, deltaN_, nHatf_.p, K_.p);
        }

        if (sharpenGain_ > 1.0 && sharpenEvery_ > 0 && (step % sharpenEvery_ == 0)) launch_sharpen_alpha(G(), alpha_.p, (float)sharpenGain_);
        if (probeCompEvery_ > 0 && (step % probeCompEvery_ == 0)) {
            std::vector<float> hA = alpha_.toHost(), hAn = Aanti_.toHost(), hFl = fluxLow_.toHost(),
                                hCp = cPlus_.toHost(), hCm = cMinus_.toHost();
            long long nTail = 0, nFlip = 0, nAntiBig = 0;
            double maxComp = 0.0, sumCf = 0.0; long long nCf = 0; double minCf = 1.0;
            for (int fi = 0; fi < nInt_; ++fi) {
                const int o = ownerH_[fi], n = neighH_[fi];
                const float ao = hA[o], an = hA[n];
                const bool tail = (ao < 0.05f && an < 0.05f) || (ao > 0.95f && an > 0.95f);
                const float low = hFl[fi], anti = hAn[fi], high = low + anti;
                const float cf = (anti >= 0.0f) ? std::min(hCm[o], hCp[n]) : std::min(hCp[o], hCm[n]);
                if (cf < 1.0f) { sumCf += cf; ++nCf; minCf = std::min(minCf, (double)cf); }
                if (fabsf(anti) > 1e-12f) {
                    maxComp = std::max(maxComp, (double)std::fabs(anti));
                    if ((low > 0.0f) != (high > 0.0f) && low != 0.0f) ++nFlip;
                    if (tail) ++nTail;
                    if (std::fabs(high) > 2.0 * std::fabs(low) + 1e-30f) ++nAntiBig;
                }
            }
            double sumAbsA = 0.0, sumAbsLow = 0.0, maxRatio = 0.0; long long nNonzeroA = 0, nRatioBig = 0;
            double sumAbsA_sh = 0.0, sumAbsLow_sh = 0.0; long long nSharp = 0;
            for (int fi = 0; fi < nInt_; ++fi) {
                const float v = hAn[fi], lo = hFl[fi];
                sumAbsA += std::fabs(v); if (v != 0.0f) ++nNonzeroA;
                sumAbsLow += std::fabs(lo);
                if (std::fabs(lo) > 1e-30f) {
                    const double rr = std::fabs(v / lo);
                    if (rr > maxRatio) maxRatio = rr;
                    if (rr > 0.01) ++nRatioBig;
                }
                if (std::fabs(hA[ownerH_[fi]] - hA[neighH_[fi]]) > 0.05f) {
                    ++nSharp; sumAbsA_sh += std::fabs(v); sumAbsLow_sh += std::fabs(lo);
                }
            }
            std::printf("  [comp-probe-sharp] nSharp=%lld sum|Aanti|_sharp=%.3g sum|low|_sharp=%.3g\n", nSharp, sumAbsA_sh, sumAbsLow_sh);
            std::printf("  [comp-probe] step=%d t=%.4f nInt=%d hAn.size=%zu tailFaces=%lld flip=%lld antiBig=%lld max|Aanti|=%.3g sum|Aanti|=%.3g sum|fluxLow|=%.3g ratioMax=%.3g nRatio>1%%=%lld nonzeroA=%lld cfLimited=%lld (minCf=%.3g meanCf=%.3g)\n",
                        (int)step, t_, nInt_, hAn.size(), nTail, nFlip, nAntiBig, maxComp, sumAbsA, sumAbsLow, maxRatio, nRatioBig, nNonzeroA, nCf,
                        nCf ? minCf : 1.0, nCf ? (sumCf / nCf) : 1.0);
        }
        mark(tAlpha);
        // --- old-time velocity, boundary velocity values ---
        launch_copy_f(Ux_.p, Uox_.p, nC_);
        launch_copy_f(Uy_.p, Uoy_.p, nC_);
        launch_copy_f(Uz_.p, Uoz_.p, nC_);
        updateRotatingWall(t_);
        launch_bc_u(G(), bcU_.p, ufx_.p, ufy_.p, ufz_.p, Ux_.p, Uy_.p, Uz_.p, Ubx_.p, Uby_.p, Ubz_.p);

        // --- properties and rheology ---
        launch_vof_grad_vector(G(), Ux_.p, Uy_.p, Uz_.p, Ubx_.p, Uby_.p, Ubz_.p, gradU_.p);
        launch_props(G(), alpha_.p, aB_.p, gradU_.p, lam_.p, rp_, rho_.p, mu_.p, nu_.p, gammaDot_.p,
                     nuBase_.p, nuPaste_.p, rhoB_.p, muB_.p);
        if (rp_.lamTransport) {
            launch_lambda_transport(G(), lam_.p, alpha_.p, phi_.p, gradU_.p, rp_, dtF, alphaNew_.p);
            launch_copy_f(alphaNew_.p, lam_.p, nC_);
        } else {
            launch_lambda_update(G(), alpha_.p, gradU_.p, rho_.p, nu_.p, nuBase_.p, rp_, dtF, lam_.p);
        }
        syncCheck("props+lambda");

        mark(tProp);
        // --- momentum predictor ---
        launch_momentum_vof(G(), rho_.p, mu_.p, rhoB_.p, muB_.p, phi_.p, gradU_.p,
                            Ux_.p, Uy_.p, Uz_.p, Uox_.p, Uoy_.p, Uoz_.p,
                            bcU_.p, Ubx_.p, Uby_.p, Ubz_.p, dtF,
                            diag_.p, upper_.p, lower_.p, rhsX_.p, rhsY_.p, rhsZ_.p);
        if (useTranspose_) launch_momentum_transpose(G(), mu_.p, muB_.p, gradU_.p, rhsX_.p, rhsY_.p, rhsZ_.p);
        syncCheck("momentum-assemble");
        launch_vof_grad_scalar(G(), alpha_.p, aB_.p, gradAlphaN_.p);
        launch_vof_grad_scalar(G(), rho_.p, rhoB_.p, gradRho_.p);
        launch_phi_force_nc(G(), K_.p, alpha_.p, rho_.p, gradAlphaN_.p, gradRho_.p, gx_, gy_, gz_, sigma_, sigCut_, phiF_.p);
        syncCheck("phi_force");
        launch_bc_p(G(), bcP_.p, pfix_.p, p_.p, pB_.p);
        launch_phi_p(G(), p_.p, pB_.p, bcP_.p, phiP_.p);
        syncCheck("phi_p");
        launch_face_sub(forceFlux_.p, phiF_.p, phiP_.p, nF_);
        launch_reconstruct(G(), forceFlux_.p, Fx_.p, Fy_.p, Fz_.p);
        syncCheck("reconstruct");
        launch_copy_f(rhsX_.p, rhsSX_.p, nC_);
        launch_copy_f(rhsY_.p, rhsSY_.p, nC_);
        launch_copy_f(rhsZ_.p, rhsSZ_.p, nC_);
        launch_add_force(rhsSX_.p, Fx_.p, V_.p, nC_);
        launch_add_force(rhsSY_.p, Fy_.p, V_.p, nC_);
        launch_add_force(rhsSZ_.p, Fz_.p, V_.p, nC_);
        if (cfg_.verbose) {
            std::vector<float> dg(nC_), bx(nC_), bsx(nC_), fx(nC_), uoxh(nC_), rhoh(nC_);
            diag_.dl(dg.data()); rhsX_.dl(bx.data()); rhsSX_.dl(bsx.data()); Fx_.dl(fx.data());
            Uox_.dl(uoxh.data()); rho_.dl(rhoh.data());
            std::vector<int> ii(nC_);
            for (int i = 0; i < nC_; ++i) ii[i] = i;
            std::sort(ii.begin(), ii.end(), [&](int a_, int b_) { return std::fabs(bsx[a_] / dg[a_]) > std::fabs(bsx[b_] / dg[b_]); });
            for (int k = 0; k < 3; ++k) {
                const int i = ii[k];
                std::printf("  predRhs[%d]: diag=%.3g b0X=%.3g V*Fx=%.3g rhsS=%.3g U~%.3g alpha=%.4g V=%.3g rho=%.4g Uox=%.4g ddtU=%.3g\n", i, dg[i], bx[i],
                            (bsx[i] - bx[i]), bsx[i], bsx[i] / dg[i], alpha_.toHost()[i], Vh_[i], rhoh[i], uoxh[i], rhoh[i] * Vh_[i] / dtF * uoxh[i]);
                if (k == 0) {
                    std::vector<float> ph(nF_), ubx(nBf_), rhb(nBf_), mub(nBf_);
                    phi_.dl(ph.data()); Ubx_.dl(ubx.data()); rhoB_.dl(rhb.data()); muB_.dl(mub.data());
                    for (int e = cfStartH_[i]; e < cfStartH_[i + 1]; ++e) {
                        const int f = cfFacesH_[e];
                        if (f >= nInt_) {
                            const int bf = f - nInt_;
                            const double D = (double)mub[bf] * mg_.magSf[f] * mg_.delta[f];
                            std::printf("    face bnd bf=%d phi=%.3g mSf=%.3g delta=%.3g rhoB=%.3g muB=%.3g D=%.3g Ubx=%.3g D*Ub=%.3g\n",
                                        bf, ph[f], mg_.magSf[f], mg_.delta[f], rhb[bf], mub[bf], D, ubx[bf], D * ubx[bf]);
                        }
                    }
                }
            }
        }
        if (momentumPredictor_)
        for (int comp = 0; comp < 3; ++comp) {
            float* xs = comp == 0 ? Ux_.p : (comp == 1 ? Uy_.p : Uz_.p);
            const float* bs = comp == 0 ? rhsSX_.p : (comp == 1 ? rhsSY_.p : rhsSZ_.p);
            launch_bicgstab_sgs_block(nC_, nInt_, cfStart_.p, cfFaces_.p, owner_.p, neigh_.p,
                                      diag_.p, upper_.p, lower_.p, xs, bs,
                                      ws1_.p, ws2_.p, ws3_.p, ws4_.p, ws5_.p, ws6_.p, ws7_.p, ws8_.p,
                                      colorStart_.p, colorCells_.p, nColors_,
                                      1500, 1e-16f, 1e-4f, stats_.p);
            if (cfg_.verbose) {
                float st[4]; stats_.dl(st);
                std::printf("  mom solve[%d]: it=%d r0=%.3g r=%.3g conv=%d\n", comp, (int)st[0], st[1], st[2], (int)st[3]);
            }
        }
        if (cfg_.verbose) {
            launch_minmax(Ux_.p, nC_, coOut_.p); { std::vector<float> m2(2); coOut_.dl(m2.data()); std::printf("  after predictor: Ux min/max=%.3g/%.3g\n", m2[0], m2[1]); }
            launch_minmax(Uy_.p, nC_, coOut_.p); { std::vector<float> m2(2); coOut_.dl(m2.data()); std::printf("  after predictor: Uy min/max=%.3g/%.3g\n", m2[0], m2[1]); }
            launch_minmax(diag_.p, nC_, coOut_.p); { std::vector<float> m2(2); coOut_.dl(m2.data()); std::printf("  mom diag min/max=%.3g/%.3g\n", m2[0], m2[1]); }
        }
        mark(tMom);
        launch_ddtcorr(G(), rho_.p, diag_.p, Uox_.p, Uoy_.p, Uoz_.p, Ubx_.p, Uby_.p, Ubz_.p, bcU_.p,
                       phiOld_.p, dtF, ddtCorrF_.p);
        // --- pressure correctors: PISO + non-orthogonal iterations (per corrector) ---
        for (int c = 0; c < nCorr_; ++c) {
            launch_vof_hbya(G(), Ux_.p, Uy_.p, Uz_.p, diag_.p, upper_.p, lower_.p,
                            rhsX_.p, rhsY_.p, rhsZ_.p, Hx_.p, Hy_.p, Hz_.p, rAU_.p);
            launch_interp_face(G(), rAU_.p, rAUf_.p);
            launch_phi_hbya(G(), Hx_.p, Hy_.p, Hz_.p, bcU_.p, Ubx_.p, Uby_.p, Ubz_.p, phiHbyA_.p);
            launch_add(phiHbyA_.p, ddtCorrF_.p, nF_);
            launch_face_add_scaled(phiR_.p, phiHbyA_.p, rAUf_.p, phiF_.p, nF_);
            for (int k = 0; k < nNonOrth_; ++k) {
                launch_bc_p(G(), bcP_.p, pfix_.p, p_.p, pB_.p);
                launch_vof_grad_scalar(G(), p_.p, pB_.p, gradP_.p);
                launch_phi_p_nc(G(), p_.p, pB_.p, bcP_.p, gradP_.p, phiP_.p);
                launch_phi_nonorth(G(), rAUf_.p, gradP_.p, phiN_.p);
                launch_face_sub(phiRc_.p, phiR_.p, phiN_.p, nF_);
                launch_pressure_assemble(G(), rAUf_.p, phiRc_.p, bcP_.p, pB_.p,
                                         pDiag_.p, pUpper_.p, pLower_.p, pRhs_.p);
                if (std::getenv("GPUFVM_GASFLOOR")) {
                    const char* e = std::getenv("GPUFVM_GASFLOOR_REL");
                    const float rel = e ? (float)std::atof(e) : 1e-3f;
                    launch_gas_diag_floor(G(), alpha_.p, pDiag_.p, 1e-3f, rel);
                }
                if (pRefCell_ >= 0) {
                    if (std::getenv("GPUFVM_OLDPREF")) {
                        launch_pin_pressure(pDiag_.p, pRhs_.p, pRefCell_, pRefValue_);   // old: constant pRefValue
                    } else {
                        // OF-12 semantics: setReference(refCell, getRefCellValue(p_rgh, refCell)) - pin to the CURRENT value
                        std::vector<float> tmpP(nC_);
                        p_.dl(tmpP.data());
                        launch_pin_pressure(pDiag_.p, pRhs_.p, pRefCell_, tmpP[pRefCell_]);
                    }
                }
                if (useAgmg_ && agmg_) {
                    launch_negate_copy(pUpper_.p, pAface_.p, nInt_);
                    std::vector<float> dg(nC_);
                    pDiag_.dl(dg.data());
                    std::vector<float> D(nC_);
                    for (int i = 0; i < nC_; ++i) D[i] = std::sqrt(std::max(dg[i], 1e-30f));
                    Dp_.up(D);
                    launch_pressure_scale(G(), Dp_.p, pDiag_.p, pAface_.p, pRhs_.p, p_.p,
                                          pDiagS_.p, pAfaceS_.p, pRhsS_.p, pY_.p);
                    fvmcfd::AgmgParams ap;
                    ap.maxCycles = 400; ap.tolerance = 1e-14; ap.relTol = pRelTol_;
                    ap.preSweeps = 2; ap.postSweeps = 2; ap.omega = 0.6f;
                    ap.coarseMaxCells = 64; ap.cycleMode = 0;
                    if (const char* e = std::getenv("GPUFVM_AGMG_PRE")) ap.preSweeps = std::atoi(e);
                    if (const char* e = std::getenv("GPUFVM_AGMG_POST")) ap.postSweeps = std::atoi(e);
                    if (const char* e = std::getenv("GPUFVM_AGMG_OMEGA")) ap.omega = (float)std::atof(e);
                    if (const char* e = std::getenv("GPUFVM_AGMG_COARSE")) ap.coarseMaxCells = std::atoi(e);
                    if (const char* e = std::getenv("GPUFVM_AGMG_CYCLE")) ap.cycleMode = std::atoi(e);
                    if (const char* e = std::getenv("GPUFVM_AGMG_MAXCYC")) ap.maxCycles = std::atoi(e);
                    const fvmcfd::AgmgResult ar = agmg_->solve(pY_.p, pRhsS_.p, pDiagS_.p, pAfaceS_.p, ap);
                    launch_pressure_unscale(Dp_.p, pY_.p, p_.p, nC_);
                    if (cfg_.verbose) std::printf("  p solve(agmg+scale): cyc=%d r0=%.3g r=%.3g conv=%d\n",
                                                  ar.cycles, ar.initialResidual, ar.finalResidual, (int)ar.converged);
                } else {
                    // symmetric diagonal scaling D^-1 A D^-1 (float-arithmetic conditioning relief)
                    launch_negate_copy(pUpper_.p, pAface_.p, nInt_);
                    std::vector<float> dg(nC_);
                    pDiag_.dl(dg.data());
                    std::vector<float> D(nC_);
                    for (int i = 0; i < nC_; ++i) D[i] = std::sqrt(std::max(dg[i], 1e-30f));
                    Dp_.up(D);
                    launch_pressure_scale(G(), Dp_.p, pDiag_.p, pAface_.p, pRhs_.p, p_.p,
                                          pDiagS_.p, pAfaceS_.p, pRhsS_.p, pY_.p);
                    launch_negate_copy(pAfaceS_.p, pUpperS_.p, nInt_);
                    if (nInt_ > 0 && nBlocksMB_ > 0 && nC_ >= 2000) {
                        hipMemsetAsync(gscal_.p, 0, 8 * sizeof(float), 0);
                        hipMemsetAsync(gbar_.p, 0, 2 * sizeof(int), 0);
                        launch_pcg_sgs_grid(nC_, nInt_, cfStart_.p, cfFaces_.p, owner_.p, neigh_.p,
                                            pDiagS_.p, pUpperS_.p, pUpperS_.p, pY_.p, pRhsS_.p,
                                            ws1_.p, ws2_.p, ws3_.p, ws4_.p,
                                            colorStart_.p, colorCells_.p, nColors_,
                                            1500, 1e-14f, pRelTol_, sgsSweeps_, gscal_.p, gbar_.p, nBlocksMB_,
                                            reinterpret_cast<int*>(stats_.p));
                    } else {
                        launch_pcg_sgs_block(nC_, nInt_, cfStart_.p, cfFaces_.p, owner_.p, neigh_.p,
                                             pDiagS_.p, pUpperS_.p, pUpperS_.p, pY_.p, pRhsS_.p,
                                             ws1_.p, ws2_.p, ws3_.p, ws4_.p,
                                             colorStart_.p, colorCells_.p, nColors_, 1500, 1e-14f, pRelTol_, sgsSweeps_, stats_.p);
                    }
                    launch_pressure_unscale(Dp_.p, pY_.p, p_.p, nC_);
                    if (cfg_.verbose) {
                        float st[8]; stats_.dl(st);
                        if (nInt_ > 0 && nBlocksMB_ > 0 && nC_ >= 2000)
                            std::printf("  p solve(sgs+scale,mb): it=%d r0=%.3g r=%.3g conv=%d\n", (int)st[4], st[5], st[6], (int)st[7]);
                        else
                            std::printf("  p solve(sgs+scale): it=%d r0=%.3g r=%.3g conv=%d\n", (int)st[0], st[1], st[2], (int)st[3]);
                    }
                }
            }
            launch_bc_p(G(), bcP_.p, pfix_.p, p_.p, pB_.p);
            launch_phi_p_nc(G(), p_.p, pB_.p, bcP_.p, gradP_.p, phiP_.p);
            launch_phi_update(phi_.p, phiR_.p, rAUf_.p, phiP_.p, nF_);
            launch_face_sub(forceFlux_.p, phiF_.p, phiP_.p, nF_);
            launch_reconstruct(G(), forceFlux_.p, Fx_.p, Fy_.p, Fz_.p);
            launch_u_update(Ux_.p, Uy_.p, Uz_.p, Hx_.p, Hy_.p, Hz_.p, rAU_.p, Fx_.p, Fy_.p, Fz_.p, nC_);
        }
        if (cfg_.verbose) {
            launch_minmax(Ux_.p, nC_, coOut_.p); { std::vector<float> m2(2); coOut_.dl(m2.data()); std::printf("  after correctors: Ux min/max=%.3g/%.3g\n", m2[0], m2[1]); }
            launch_minmax(Uy_.p, nC_, coOut_.p); { std::vector<float> m2(2); coOut_.dl(m2.data()); std::printf("  after correctors: Uy min/max=%.3g/%.3g\n", m2[0], m2[1]); }
        }
        if (airClip_ > 0.0) launch_clip_air_u(G(), alpha_.p, Ux_.p, Uy_.p, Uz_.p, 0.01f, (float)airClip_);
        if (gasFreeze_) launch_freeze_gas(alpha_.p, Ux_.p, Uy_.p, Uz_.p, 1e-3f, nC_);
        launch_bc_u(G(), bcU_.p, ufx_.p, ufy_.p, ufz_.p, Ux_.p, Uy_.p, Uz_.p, Ubx_.p, Uby_.p, Ubz_.p);

        mark(tCorr);
        // --- diagnostics (host) ---
        hAlpha_ = alpha_.toHost();
        hUx_ = Ux_.toHost(); hUy_ = Uy_.toHost(); hUz_ = Uz_.toHost();
        hP_ = p_.toHost();
        hLam_ = lam_.toHost();
        std::vector<float> hNu = nu_.toHost(), hNuBase = nuBase_.toHost(), hNuP = nuPaste_.toHost(),
                            hRho = rho_.toHost(), hGd = gammaDot_.toHost();
        {
            int nPaste = 0, nClip = 0;
            std::vector<float> sig;
            for (int i = 0; i < nC_; ++i) {
                if (hAlpha_[i] > 0.9f) {
                    ++nPaste;
                    if (rp_.model != 0 && hNuP[i] >= 0.999f * rp_.nuMax) ++nClip;
                    sig.push_back(hRho[i] * hNuBase[i] * hGd[i]);
                }
            }
            nuClipFrac_ = nPaste > 0 ? (double)nClip / nPaste : 0.0;
            if (!sig.empty()) {
                std::sort(sig.begin(), sig.end());
                sigMin_ = sig.front(); sigMax_ = sig.back(); sigMed_ = sig[sig.size() / 2];
            }
        }
        std::vector<float> phi = phi_.toHost();
        {
            // wall adhesion diagnostic: paste faces at walls whose wall shear stress < yield stress stick
            std::vector<float> hMuB = muB_.toHost();
            int nWallPaste = 0, nStuck = 0;
            const double tauY = (double)rp_.tau0 * (double)rp_.rho1;
            double tauMaxSeen = 0.0, tauSum = 0.0;
            for (int bf = 0; bf < nBf_; ++bf) {
                const int f = nInt_ + bf;
                const int P = ownerH_[f];
                if (hAlpha_[P] <= 0.5f) continue;
                ++nWallPaste;
                // [regime: old form kept for the 03:25 formal run per M2 ruling; the deltaCoeffs-fixed form lives in branches/tauw_fix]
                const double d = 1.0 / std::max(mg_.delta[f], 1e-30);
                const double dux = hUx_[P] - hUfx_[bf], duy = hUy_[P] - hUfy_[bf], duz = hUz_[P] - hUfz_[bf];
                const double tauW = hMuB[bf] * std::sqrt(dux * dux + duy * duy + duz * duz) / std::max(d, 1e-30);
                tauSum += tauW; tauMaxSeen = std::max(tauMaxSeen, tauW);
                if (tauW < tauY) ++nStuck;
            }
            if (std::getenv("GPUFVM_DEBUG_TAUW") && nWallPaste > 0)
                std::printf("  [tauw] t=%.4f n=%d mean=%.4g max=%.4g tauY=%.4g stuck=%d\n",
                            t_, nWallPaste, tauSum / nWallPaste, tauMaxSeen, tauY, nStuck);
            wallPasteFaces_ = nWallPaste;
            wallStuckFrac_ = nWallPaste > 0 ? (double)nStuck / nWallPaste : 0.0;
        }
        // wall patch forces/moments (pressure + wall friction), time series for anchor metrics
        {
            std::vector<float> hPB = pB_.toHost(), hRB = rhoB_.toHost(), hMuB = muB_.toHost();
            std::vector<float> hUbx = Ubx_.toHost(), hUby = Uby_.toHost(), hUbz = Ubz_.toHost();
            std::vector<float> hG = gradU_.toHost();   // dU_i/dx_j at cell centres (k = comp*3 + dir)
            if (wallPatchIdx_.empty()) {
                for (size_t pi = 0; pi < fc_.mesh.patches.size(); ++pi) {
                    if (lowerStr(fc_.mesh.patches[pi].type) == "wall") wallPatchIdx_.push_back((int)pi);
                }
                for (int pi : wallPatchIdx_) {
                    patchForces_.push_back({fc_.mesh.patches[pi].name, {}});
                    forceSplit_.push_back({0,0,0,0,0,0});
                    patchSplit_.push_back({});
                    const std::string ty = lowerStr(fc_.U.bc[pi].type);
                    fixedWallBc_.push_back(ty == "fixedvalue" || ty == "noslip" || ty.find("rotating") != std::string::npos);
                }
            }
            for (size_t wi = 0; wi < wallPatchIdx_.size(); ++wi) {
                const auto& P = fc_.mesh.patches[wallPatchIdx_[wi]];
                double fx = 0, fy = 0, fz = 0, mx = 0, my = 0, mz = 0;
                double fpx = 0, fpy = 0, fpz = 0, fvx = 0, fvy = 0, fvz = 0;
                for (int k = 0; k < P.nFaces; ++k) {
                    const int f = P.startFace + k;
                    const int bf = f - nInt_;
                    const int own = ownerH_[f];
                    const double Sx = mg_.faceArea[f].x, Sy = mg_.faceArea[f].y, Sz = mg_.faceArea[f].z;
                    const double gx = (double)gx_, gy = (double)gy_, gz = (double)gz_;
                    const double gh = gx * mg_.faceCentre[f].x + gy * mg_.faceCentre[f].y + gz * mg_.faceCentre[f].z;
                    const double pabs = (double)hPB[bf] + (double)hRB[bf] * gh;
                    double Fx = pabs * Sx, Fy = pabs * Sy, Fz = pabs * Sz;
                    fpx += Fx; fpy += Fy; fpz += Fz;
                    // viscous wall force, OF forces style: fT = Sf & devTau, devTau = -mu*dev2(T(gradU_b))
                    // gradU boundary = cell grad with the normal component replaced by snGrad (OF gaussGrad::correctBoundaryConditions)
                    {
                        const double mu = hMuB[bf];
                        const int nc = nC_;
                        const double ms = mg_.magSf[f];
                        const double nx = Sx / ms, ny = Sy / ms, nz = Sz / ms;
                        const double delta = mg_.delta[f];
                        const bool fixedBc = fixedWallBc_[wi];
                        double gg[9];
                        for (int c2 = 0; c2 < 9; ++c2) gg[c2] = hG[c2 * nc + own];
                        if (fixedBc) {
                            const double Uc[3] = {hUx_[own], hUy_[own], hUz_[own]};
                            const double Ub[3] = {hUbx[bf], hUby[bf], hUbz[bf]};
                            for (int comp = 0; comp < 3; ++comp) {
                                const double sn = (Ub[comp] - Uc[comp]) * delta;
                                const double nDotG = gg[comp * 3 + 0] * nx + gg[comp * 3 + 1] * ny + gg[comp * 3 + 2] * nz;
                                gg[comp * 3 + 0] += nx * (sn - nDotG);
                                gg[comp * 3 + 1] += ny * (sn - nDotG);
                                gg[comp * 3 + 2] += nz * (sn - nDotG);
                            }
                        }
                        const double tr = gg[0] + gg[4] + gg[8];
                        Fx -= mu * (gg[0] * Sx + gg[1] * Sy + gg[2] * Sz);
                        Fy -= mu * (gg[3] * Sx + gg[4] * Sy + gg[5] * Sz);
                        Fz -= mu * (gg[6] * Sx + gg[7] * Sy + gg[8] * Sz);
                        const double trc = mu * (2.0 / 3.0) * tr;
                        Fx += trc * Sx; Fy += trc * Sy; Fz += trc * Sz;
                    }
                    fvx += Fx - (pabs * Sx); fvy += Fy - (pabs * Sy); fvz += Fz - (pabs * Sz);
                    fx += Fx; fy += Fy; fz += Fz;
                    const double rx = mg_.faceCentre[f].x, ry = mg_.faceCentre[f].y, rz = mg_.faceCentre[f].z;
                    mx += ry * Fz - rz * Fy;
                    my += rz * Fx - rx * Fz;
                    mz += rx * Fy - ry * Fx;
                }
                patchForces_[wi].second.push_back({t_ + dt, fx, fy, fz, mx, my, mz});
                forceSplit_[wi] = {fpx, fpy, fpz, fvx, fvy, fvz};
                patchSplit_[wi].push_back({fpx, fpy, fpz, fvx, fvy, fvz});
            }
        }
        double amin = 1e300, amax = -1e300, avol = 0.0, umax = 0.0, mass = 0.0;
        for (int i = 0; i < nC_; ++i) {
            const double a = hAlpha_[i];
            amin = std::min(amin, a); amax = std::max(amax, a);
            const double ac = clamp01f(hAlpha_[i]);
            avol += ac * Vh_[i];
            mass += Vh_[i] * (ac * rp_.rho1 + (1.0 - ac) * rp_.rho2);
            const double u2 = (double)hUx_[i] * hUx_[i] + (double)hUy_[i] * hUy_[i] + (double)hUz_[i] * hUz_[i];
            umax = std::max(umax, std::sqrt(u2));
        }
        if (debugUmaxThresh_ > 0.0 && umax > debugUmaxThresh_) {
            int im = 0; double um = -1.0;
            for (int i = 0; i < nC_; ++i) {
                const double u2 = (double)hUx_[i] * hUx_[i] + (double)hUy_[i] * hUy_[i] + (double)hUz_[i] * hUz_[i];
                if (u2 > um) { um = u2; im = i; }
            }
            std::vector<float> hMuD(nC_);
            { std::vector<float> nuD = nu_.toHost(); for (int i = 0; i < nC_; ++i) hMuD[i] = nuD[i]; }
            std::printf("  [spike] t=%.6g cell=%d C=(%.5g,%.5g,%.5g) |U|=%.4g U=(%.3g,%.3g,%.3g) alpha=%.4g nu=%.4g V=%.3g dt=%.3g Co=%.3g div=%.3g\n",
                        t_ + dt, im, cxH_[im], cyH_[im], czH_[im], std::sqrt(um), hUx_[im], hUy_[im], hUz_[im],
                        hAlpha_[im], (double)hMuD[im], Vh_[im], dt, (double)series_.empty() ? 0.0 : 0.0, 0.0);
        }
        if (!std::isfinite(amin) || !std::isfinite(amax) || !std::isfinite(umax) || !std::isfinite(avol)) {
            std::printf("gpufvm: non-finite state at t=%.6g (after step %lld) - stopping\n", t_, step + 1);
            {
                // diagnostic: first non-finite cell + its neighbours (alpha/|U|/p_rgh/Co)
                std::vector<float> hp = p_.toHost(), hph = phi_.toHost();
                int bad = -1;
                for (int i = 0; i < nC_; ++i) {
                    if (!std::isfinite(hAlpha_[i]) || !std::isfinite(hUx_[i]) || !std::isfinite(hUy_[i]) || !std::isfinite(hp[i])) { bad = i; break; }
                }
                if (bad >= 0) {
                    auto co = [&](int c) {
                        double sum = 0.0;
                        for (int e = cfStartH_[c]; e < cfStartH_[c + 1]; ++e) sum += std::fabs((double)hph[cfFacesH_[e]]);
                        return dt * sum / std::max(Vh_[c], 1e-30);
                    };
                    auto dumpc = [&](int c, const char* tag) {
                        const double uu = std::sqrt((double)hUx_[c] * hUx_[c] + (double)hUy_[c] * hUy_[c]);
                        std::printf("  [nonfin] cell=%d (%s) C=(%.4g,%.4g) alpha=%.4g |U|=%.4g p_rgh=%.4g Co=%.3g\n",
                                    c, tag, cxH_[c], cyH_[c], hAlpha_[c], uu, hp[c], co(c));
                    };
                    dumpc(bad, "self");
                    for (int e = cfStartH_[bad]; e < cfStartH_[bad + 1]; ++e) {
                        const int f2 = cfFacesH_[e];
                        if (f2 < nInt_) { const int o = ownerH_[f2], nb = neighH_[f2]; dumpc(o == bad ? nb : o, "nbr"); }
                    }
                }
                std::fflush(stdout);
            }
            break;
        }
        // divergence of the face flux (outward from owner)
        std::vector<double> divf(nC_, 0.0);
        for (int f = 0; f < nF_; ++f) divf[ownerH_[f]] += phi[f];
        for (int f = 0; f < nInt_; ++f) divf[neighH_[f]] -= phi[f];
        double divmax = 0.0;
        for (int i = 0; i < nC_; ++i) divmax = std::max(divmax, std::fabs(divf[i]) / Vh_[i]);
        const double dtUsed = dt;
        launch_bc_alpha(G(), bcA_.p, afix_.p, alpha_.p, aB_.p);
        launch_courant_vof(G(), phi_.p, alpha_.p, aB_.p, bcA_.p, static_cast<float>(dtUsed), coOut_.p);
        std::vector<float> co(2);
        coOut_.dl(co.data());
        const double elapsed = std::max(t_ + dtUsed - fc_.ctrl.startTime, 1e-12);
        const double drift = (aVol0_ > 0.0) ? (avol - aVol0_) / aVol0_ * 100.0 / elapsed : 0.0;
        mark(tDiag);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - s0).count();
        if (cfg_.verbose) std::printf("  timing: alpha=%.1f props=%.1f mom=%.1f corr=%.1f diag=%.1f ms\n", tAlpha, tProp, tMom, tCorr, tDiag);
        series_.push_back({t_ + dtUsed, dtUsed, amin, amax, avol, drift, co[0], co[1], umax, divmax, mass, ms});
        aMinGlobal_ = std::min(aMinGlobal_, amin);
        aMaxGlobal_ = std::max(aMaxGlobal_, amax);
        coMaxAll_ = std::max(coMaxAll_, (double)co[0]);
        acoMaxAll_ = std::max(acoMaxAll_, (double)co[1]);
        driftMax_ = std::max(driftMax_, std::fabs(drift));
        t_ += dtUsed;
        dt_ = dtUsed;
        ++nStepsDone_;
        if (std::getenv("GPUFVM_TRIPLECHECK") && t_ >= nextTripleCheck_ - 1e-9) {
            double nload = 0.0, mz = 0.0;
            for (auto& pr : patchForces_) {
                if (pr.first == "shell" && !pr.second.empty()) { nload = pr.second.back().fy; mz = pr.second.back().mz; }
            }
            double ratio = 0.0;
            if (haveRef_ && !refT_.empty()) {
                double r = 0.0;
                if (t_ <= refT_.front()) r = refMz_.front();
                else if (t_ >= refT_.back()) r = refMz_.back();
                else {
                    size_t lo = 0, hi = refT_.size() - 1;
                    while (hi - lo > 1) { const size_t mid = (lo + hi) / 2; if (refT_[mid] <= t_) lo = mid; else hi = mid; }
                    const double w = (t_ - refT_[lo]) / (refT_[hi] - refT_[lo]);
                    r = refMz_[lo] * (1.0 - w) + refMz_[hi] * w;
                }
                ratio = (r != 0.0) ? mz / r : 0.0;
            }
            double oob = 0.0;
            for (int i = 0; i < nC_; ++i) if (hAlpha_[i] < 0.0f || hAlpha_[i] > 1.0f) oob += 1.0;
            const double massErrPct = mass0_ > 0.0 ? (mass - mass0_) / mass0_ * 100.0 : 0.0;
            std::printf("[triplecheck] t=%.3f Umax=%.5g N=%.5g torque_ratio=%.4g alpha_oob=%.4g mass_err=%.4g\n",
                        t_, (double)umax, std::fabs(nload), ratio, oob, massErrPct);
            std::fflush(stdout);
            nextTripleCheck_ = std::floor(t_ / 5.0) * 5.0 + 5.0;
        }
        if (!snapTimes_.empty() && !cfg_.writeFieldsDir.empty()) {
            while (snapIdx_ < snapTimes_.size() && t_ >= snapTimes_[snapIdx_]) {
                writeFoamFields(cfg_.writeFieldsDir);
                ++snapIdx_;
            }
        }
        if (cfg_.verbose) {
            std::vector<int> ui(nC_);
            for (int i = 0; i < nC_; ++i) ui[i] = i;
            std::sort(ui.begin(), ui.end(), [&](int a_, int b_) {
                const double ua = (double)hUx_[a_] * hUx_[a_] + (double)hUy_[a_] * hUy_[a_];
                const double ub = (double)hUx_[b_] * hUx_[b_] + (double)hUy_[b_] * hUy_[b_];
                return ua > ub;
            });
            for (int k = 0; k < 3; ++k) {
                const int i = ui[k];
                std::printf("  topU[%d]=(%.3g,%.3g) at (%.5f,%.5f) alpha=%.4g p=%.4g V=%.3g\n", i, hUx_[i], hUy_[i],
                            cxH_[i], cyH_[i], hAlpha_[i], hP_[i], Vh_[i]);
            }
        }
        if (!cfg_.quiet && (step % printEvery == 0 || step + 1 == maxSteps)) {
            std::printf("step %lld  t=%.6g  dt=%.4g  alpha=[%.4g,%.4g]  Umax=%.4g  Co=%.3g aCo=%.3g  drift=%.3g%%/s  %.1f ms\n",
                        step + 1, t_, dtUsed, amin, amax, umax, co[0], co[1], drift, ms);
            std::fflush(stdout);
        }
    }
    wallTot_ = std::chrono::duration<double>(Clock::now() - wallStart).count();
    if (!cfg_.outJson.empty()) writeJson();
    if (!cfg_.writeFieldsDir.empty()) writeFoamFields(cfg_.writeFieldsDir);
    // legacy experiment self-judgement (survival / dip windows of the eccentric-gap study):
    // opt-in only, GPUFVM_TRIPLECHECK=1
    if (std::getenv("GPUFVM_TRIPLECHECK"))
    {
        const double umax0 = series_.empty() ? 0.0 : series_[0].umax;
        // GPU-D2 fix (M2 04:5x): a single-step spike must not pass the gate.
        // sustained Umax after 50 s = max over blocks of the block median (block = 200 samples)
        double umaxAfter50 = 0.0, umaxSpikeMax = 0.0, amaxAll = 0.0, aminAll = 1.0, massMaxErr = 0.0;
        {
            std::vector<double> u50;
            for (const auto& r : series_) if (r.t >= 50.0) u50.push_back(r.umax);
            for (double v : u50) umaxSpikeMax = std::max(umaxSpikeMax, v);
            const size_t blk = 200;
            for (size_t i = 0; i < u50.size(); i += blk) {
                const size_t j = std::min(u50.size(), i + blk);
                std::vector<double> v(u50.begin() + i, u50.begin() + j);
                std::sort(v.begin(), v.end());
                umaxAfter50 = std::max(umaxAfter50, v[v.size() / 2]);
            }
        }
        for (const auto& r : series_) {
            amaxAll = std::max(amaxAll, r.amax); aminAll = std::min(aminAll, r.amin);
            massMaxErr = std::max(massMaxErr, std::fabs(r.mass - mass0_) / std::max(mass0_, 1e-30) * 100.0);
        }
        const bool umaxEvaluated = (t_ >= 50.0);
        const bool umaxAlive = !umaxEvaluated || !(umax0 > 0.0 && umaxAfter50 < 0.1 * umax0);
        std::printf("[triplecheck-final] FATAL survival_umax=%s umax0=%.4g umax_sustained_after50(block-median max)=%.4g ratio=%.4g spike_max=%.4g (evaluated=%s)\n",
                    umaxAlive ? (umaxEvaluated ? "PASS" : "N/A") : "FAIL", umax0, umaxAfter50,
                    umax0 > 0 ? umaxAfter50 / umax0 : 0.0, umaxSpikeMax, umaxEvaluated ? "yes" : "no (t<50s)");
        // dip (M2 ruling 02:5x): FINAL uses the old window [122.983,142.933] (anchor_metrics definition);
        // the [111.6,136.4] window only reports the stall time (no ratio - it sits on the Mz zero crossing).
        std::vector<std::pair<double, double>> mzS;
        for (auto& pr : patchForces_) if (pr.first == "shell") for (auto& r : pr.second) mzS.push_back({r.t, r.mz});
        double pre = 0.0; int npre = 0; double mn = 1e300; double tmn = 0.0;
        double mnStall = 1e300; double tStall = 0.0;
        for (auto& kv : mzS) {
            if (kv.first >= 100.7 && kv.first <= 120.6) { pre += kv.second; ++npre; }
            if (kv.first >= 122.983 && kv.first <= 142.933 && std::fabs(kv.second) < mn) { mn = std::fabs(kv.second); tmn = kv.first; }
            if (kv.first >= 111.6 && kv.first <= 136.4 && std::fabs(kv.second) < mnStall) { mnStall = std::fabs(kv.second); tStall = kv.first; }
        }
        pre = npre ? pre / npre : 0.0;
        const double dipRatio = mn > 0 ? std::fabs(pre) / mn : 0.0;
        const bool dipAlive = dipRatio > 1.05;
        std::printf("[triplecheck-final] REPORT survival_dip_existence=%s dip_ratio=%.5f (dip demoted to REPORT per lead 01:2x revision)\n",
                    dipAlive ? "PASS" : "FAIL", dipRatio);
        const bool dipInWin = (tmn >= 122.983 && tmn <= 142.933);
        std::printf("[triplecheck-final] REPORT dip_t=%.2f in_window[122.983,142.933]=%s M_pre=%.4e (FINAL window, anchor_metrics definition)\n",
                    tmn, dipInWin ? "yes" : "no", pre);
        std::printf("[triplecheck-final] EVENT stall_t=%.2f (min |Mz| in [111.6,136.4], time only per M2 ruling)\n", tStall);
        const double loadRatio = std::fabs(pre) / 1.39591e-4;
        const bool loadAlive = (loadRatio >= 0.5 && loadRatio <= 2.0);
        std::printf("[triplecheck-final] REPORT torque_ratio_pre=%.4f in_band[0.5,2.0]=%s (old-geometry reference, report-level only)\n",
                    loadRatio, loadAlive ? "yes" : "no");
        const bool massOk = massMaxErr <= 1.0;
        const bool alphaOk = (amaxAll <= 1.0 + 1e-6 && aminAll >= -1e-6);
        std::printf("[triplecheck-final] FATAL conservation_mass=%s max_mass_err=%.4g%% alpha_bounds=%s [%.4g,%.4g]\n",
                    massOk ? "PASS" : "FAIL", massMaxErr, alphaOk ? "PASS" : "FAIL", aminAll, amaxAll);
        std::printf("[triplecheck-final] GATE1_FATAL=%s (Umax not collapsed only) GATE2_FATAL=%s REPORT_dip_existence=%s REPORT_dip_in_window=%s REPORT_torque_in_band=%s\n",
                    umaxAlive ? "PASS" : "FAIL", (massOk && alphaOk) ? "PASS" : "FAIL",
                    dipAlive ? "yes" : "no", dipInWin ? "yes" : "no", loadAlive ? "yes" : "no");
        std::fflush(stdout);
    }
}

void VofSim::writeJson()
{
    std::ofstream f(cfg_.outJson);
    if (!f) throw std::runtime_error("gpufvm: cannot open output " + cfg_.outJson);
    f << std::setprecision(10);
    f << "{\n";
    std::string caseEsc;
    for (char ch : fc_.caseDir) { if (ch == '\\') caseEsc += "\\\\"; else caseEsc += ch; }
    f << " \"meta\": {\"solver\": \"gpufvm\", \"case\": \"" << caseEsc << "\", \"cells\": " << nC_
      << ", \"faces\": " << nF_ << ", \"rho1\": " << rp_.rho1 << ", \"nu1\": " << rp_.nu1
      << ", \"rho2\": " << rp_.rho2 << ", \"nuAir\": " << rp_.nuAir
      << ", \"sigma\": " << sigma_ << ", \"g\": [" << gx_ << "," << gy_ << "," << gz_ << "]"
      << ", \"rheo_model\": " << rp_.model << ", \"steps\": " << nStepsDone_
      << ", \"wall_seconds\": " << wallTot_
      << ", \"switches\": {\"cAlpha\": " << cAlpha_ << ", \"compMask\": " << compMask_
      << ", \"airClip\": " << airClip_ << ", \"airVisc\": " << rp_.nuAirArt
      << ", \"smooth\": " << (std::getenv("GPUFVM_SMOOTH") ? 1 : 0)
      << ", \"transpose\": " << (useTranspose_ ? 1 : 0)
      << ", \"sigCut\": " << sigCut_ << ", \"gasFreeze\": " << (gasFreeze_ ? 1 : 0)
      << ", \"noLimit\": " << (noLimit_ ? 1 : 0) << ", \"implicitAlpha\": " << (implicitAlpha_ ? 1 : 0)
      << ", \"nAlphaCorr\": " << nAlphaCorr_ << ", \"nAlphaSub\": " << nAlphaSub_ << ", \"nAlphaTotal\": " << nAlphaTotal_
      << ", \"nCorr\": " << nCorr_ << ", \"pRelTol\": " << pRelTol_ << ", \"sgsSweeps\": " << sgsSweeps_
      << ", \"maxCo\": " << maxCoD_ << ", \"maxAlphaCo\": " << maxAlphaCoD_ << ", \"maxDeltaT\": " << maxDeltaT_
      << ", \"sharpenGain\": " << sharpenGain_ << ", \"sharpenEvery\": " << sharpenEvery_ << "}},\n";
    f << " \"columns\": [\"t\",\"dt\",\"alpha_min\",\"alpha_max\",\"alpha_vol\",\"drift_pct_per_s\",\"Co\",\"alphaCo\",\"Umax\",\"div_phi_max\",\"mass\",\"ms\"],\n";
    f << " \"data\": [\n";
    auto jsan = [](double v) { return std::isfinite(v) ? v : 0.0; };
    for (size_t i = 0; i < series_.size(); ++i) {
        const Row& r = series_[i];
        f << "  [" << jsan(r.t) << "," << jsan(r.dt) << "," << jsan(r.amin) << "," << jsan(r.amax) << "," << jsan(r.avol)
          << "," << jsan(r.drift) << "," << jsan(r.co) << "," << jsan(r.aco) << "," << jsan(r.umax) << ","
          << jsan(r.divmax) << "," << jsan(r.mass) << "," << jsan(r.ms) << "]" << (i + 1 < series_.size() ? "," : "") << "\n";
    }
    f << " ],\n";
    int ncl = 0;
    hipMemcpy(&ncl, clamped_.p, sizeof(int), hipMemcpyDeviceToHost);
    double lmin = 1e300, lmax = -1e300, lmean = 0.0;
    for (int i = 0; i < nC_; ++i) { const double v = hLam_.empty() ? 0.0 : hLam_[i]; lmin = std::min(lmin, v); lmax = std::max(lmax, v); lmean += v; }
    if (nC_ > 0) lmean /= nC_;
    const double finalDrift = (aVol0_ > 0.0) ? (series_.empty() ? 0.0 : (series_.back().avol - aVol0_) / aVol0_ * 100.0 /
                                                                     std::max(t_ - fc_.ctrl.startTime, 1e-12)) : 0.0;
    f << " \"summary\": {\"final_t\": " << jsan(t_) << ", \"alpha_min\": " << jsan(aMinGlobal_) << ", \"alpha_max\": " << jsan(aMaxGlobal_)
      << ", \"alpha_vol0\": " << aVol0_ << ", \"alpha_vol\": " << (series_.empty() ? aVol0_ : series_.back().avol)
      << ", \"drift_pct_per_s\": " << finalDrift << ", \"drift_max_abs_pct_per_s\": " << driftMax_
      << ", \"Co_max\": " << coMaxAll_ << ", \"alphaCo_max\": " << acoMaxAll_
      << ", \"clamped_count\": " << ncl << ", \"mass0\": " << mass0_
      << ", \"mass\": " << (series_.empty() ? mass0_ : series_.back().mass)
      << ", \"lam_min\": " << lmin << ", \"lam_max\": " << lmax << ", \"lam_mean\": " << lmean
      << ", \"nu_clipped_frac\": " << nuClipFrac_ << ", \"sigma_min\": " << sigMin_
      << ", \"sigma_median\": " << sigMed_ << ", \"sigma_max\": " << sigMax_
      << ", \"wall_paste_faces\": " << wallPasteFaces_ << ", \"wall_stuck_frac\": " << wallStuckFrac_;
    f << ", \"force_split\": {";
    for (size_t wi = 0; wi < forceSplit_.size(); ++wi) {
        const F6& q = forceSplit_[wi];
        f << (wi ? "," : "") << "\"" << patchForces_[wi].first << "\": [" << q.a << "," << q.b << "," << q.c << ","
          << q.d << "," << q.e << "," << q.f << "]";
    }
    f << "}},\n";
    f << " \"forces\": {";
    for (size_t wi = 0; wi < patchForces_.size(); ++wi) {
        const auto& pr = patchForces_[wi];
        f << (wi ? "," : "") << "\"" << pr.first << "\": {\"t\":[";
        for (size_t i = 0; i < pr.second.size(); ++i) f << (i ? "," : "") << pr.second[i].t;
        f << "],\"Fx\":[";
        for (size_t i = 0; i < pr.second.size(); ++i) f << (i ? "," : "") << pr.second[i].fx;
        f << "],\"Fy\":[";
        for (size_t i = 0; i < pr.second.size(); ++i) f << (i ? "," : "") << pr.second[i].fy;
        f << "],\"Fz\":[";
        for (size_t i = 0; i < pr.second.size(); ++i) f << (i ? "," : "") << pr.second[i].fz;
        f << "],\"Mx\":[";
        for (size_t i = 0; i < pr.second.size(); ++i) f << (i ? "," : "") << pr.second[i].mx;
        f << "],\"My\":[";
        for (size_t i = 0; i < pr.second.size(); ++i) f << (i ? "," : "") << pr.second[i].my;
        f << "],\"Mz\":[";
        for (size_t i = 0; i < pr.second.size(); ++i) f << (i ? "," : "") << pr.second[i].mz;
        f << "]}";
    }
    f << "},\n";
    f << " \"force_split_ts\": {";
    for (size_t wi = 0; wi < patchSplit_.size(); ++wi) {
        const auto& ps = patchSplit_[wi];
        const size_t stride = ps.size() > 3000 ? ps.size() / 2000 : 1;
        f << (wi ? "," : "") << "\"" << patchForces_[wi].first << "\": {\"t\":[";
        bool first = true;
        for (size_t i = 0; i < ps.size(); i += stride) { if (!first) f << ","; first = false; f << patchForces_[wi].second[i].t; }
        f << "],\"fp\":[";
        first = true;
        for (size_t i = 0; i < ps.size(); i += stride) { if (!first) f << ","; first = false;
            f << "[" << ps[i].a << "," << ps[i].b << "," << ps[i].c << "]"; }
        f << "],\"fv\":[";
        first = true;
        for (size_t i = 0; i < ps.size(); i += stride) { if (!first) f << ","; first = false;
            f << "[" << ps[i].d << "," << ps[i].e << "," << ps[i].f << "]"; }
        f << "]}";
    }
    f << "},\n";
    f << " \"fields\": {\"Cx\": [";
    for (int i = 0; i < nC_; ++i) f << (i ? "," : "") << cxH_[i];
    f << "], \"Cy\": [";
    for (int i = 0; i < nC_; ++i) f << (i ? "," : "") << cyH_[i];
    f << "], \"Cz\": [";
    for (int i = 0; i < nC_; ++i) f << (i ? "," : "") << czH_[i];
    f << "], \"alpha\": [";
    for (int i = 0; i < nC_; ++i) f << (i ? "," : "") << hAlpha_[i];
    f << "], \"p\": [";
    for (int i = 0; i < nC_; ++i) f << (i ? "," : "") << hP_[i];
    f << "], \"Ux\": [";
    for (int i = 0; i < nC_; ++i) f << (i ? "," : "") << hUx_[i];
    f << "], \"Uy\": [";
    for (int i = 0; i < nC_; ++i) f << (i ? "," : "") << hUy_[i];
    f << "], \"Uz\": [";
    for (int i = 0; i < nC_; ++i) f << (i ? "," : "") << hUz_[i];
    f << "], \"lam\": [";
    for (int i = 0; i < nC_; ++i) f << (i ? "," : "") << (hLam_.empty() ? 0.0 : hLam_[i]);
    f << "]}\n}\n";
}


void VofSim::writeFoamFields(const std::string& root)
{
    // write final fields as OpenFOAM-ASCII time directory <root>/<t>
    char tbuf[64];
    std::snprintf(tbuf, sizeof(tbuf), "%g", t_);
    const std::string dir = root + "/" + tbuf;
    std::filesystem::create_directories(dir);
    std::vector<float> hA = alpha_.toHost(), hU_x = Ux_.toHost(), hU_y = Uy_.toHost(), hU_z = Uz_.toHost(),
                        hP = p_.toHost();
    std::vector<float> hAB = aB_.toHost(), hPB = pB_.toHost(), hUbx = Ubx_.toHost(), hUby = Uby_.toHost(), hUbz = Ubz_.toHost();
    std::ofstream f;
    auto head = [&](const char* cls, const char* obj, const char* dims) {
        f << "FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       " << cls
          << ";\n    location    \"" << tbuf << "\";\n    object      " << obj << ";\n}\n"
          << "dimensions      " << dims << ";\n";
    };
    // alpha
    f.open(dir + "/alpha.water");
    head("volScalarField", "alpha.water", "[0 0 0 0 0 0 0]");
    f << "internalField   nonuniform List<scalar>\n" << nC_ << "\n(\n";
    for (int i = 0; i < nC_; ++i) f << hA[i] << "\n";
    f << ");\nboundaryField\n{\n";
    for (size_t pi = 0; pi < fc_.mesh.patches.size(); ++pi) {
        const auto& P = fc_.mesh.patches[pi];
        f << "    " << P.name << "\n    {\n        type            " << fc_.alpha.bc[pi].type << ";\n";
        const int nf = P.nFaces, off = P.startFace - nInt_;
        f << "        value           nonuniform List<scalar>\n" << nf << "\n(\n";
        for (int q = 0; q < nf; ++q) f << hAB[off + q] << "\n";
        f << ");\n    }\n";
    }
    f << "}\n"; f.close();
    // U
    f.open(dir + "/U");
    head("volVectorField", "U", "[0 1 -1 0 0 0 0]");
    f << "internalField   nonuniform List<vector>\n" << nC_ << "\n(\n";
    for (int i = 0; i < nC_; ++i) f << "(" << hU_x[i] << " " << hU_y[i] << " " << hU_z[i] << ")\n";
    f << ");\nboundaryField\n{\n";
    for (size_t pi = 0; pi < fc_.mesh.patches.size(); ++pi) {
        const auto& P = fc_.mesh.patches[pi];
        f << "    " << P.name << "\n    {\n        type            " << fc_.U.bc[pi].type << ";\n";
        const int nf = P.nFaces, off = P.startFace - nInt_;
        f << "        value           nonuniform List<vector>\n" << nf << "\n(\n";
        for (int q = 0; q < nf; ++q) f << "(" << hUbx[off + q] << " " << hUby[off + q] << " " << hUbz[off + q] << ")\n";
        f << ");\n    }\n";
    }
    f << "}\n"; f.close();
    // p_rgh
    f.open(dir + "/p_rgh");
    head("volScalarField", "p_rgh", "[1 -1 -2 0 0 0 0]");
    f << "internalField   nonuniform List<scalar>\n" << nC_ << "\n(\n";
    for (int i = 0; i < nC_; ++i) f << hP[i] << "\n";
    f << ");\nboundaryField\n{\n";
    for (size_t pi = 0; pi < fc_.mesh.patches.size(); ++pi) {
        const auto& P = fc_.mesh.patches[pi];
        f << "    " << P.name << "\n    {\n        type            " << fc_.pRgh.bc[pi].type << ";\n";
        const int nf = P.nFaces, off = P.startFace - nInt_;
        f << "        value           nonuniform List<scalar>\n" << nf << "\n(\n";
        for (int q = 0; q < nf; ++q) f << hPB[off + q] << "\n";
        f << ");\n    }\n";
    }
    f << "}\n"; f.close();
    // nu and rho (internal only, zeroGradient boundaries) for rheology comparison
    for (int which = 0; which < 2; ++which) {
        const std::vector<float> hV = which == 0 ? nu_.toHost() : rho_.toHost();
        f.open(dir + (which == 0 ? "/nu.water" : "/rho"));
        head("volScalarField", which == 0 ? "nu.water" : "rho", which == 0 ? "[0 2 -1 0 0 0 0]" : "[1 -3 0 0 0 0 0]");
        f << "internalField   nonuniform List<scalar>\n" << nC_ << "\n(\n";
        for (int i = 0; i < nC_; ++i) f << hV[i] << "\n";
        f << ");\nboundaryField\n{\n";
        for (size_t pi = 0; pi < fc_.mesh.patches.size(); ++pi) {
            const auto& P = fc_.mesh.patches[pi];
            f << "    " << P.name << "\n    {\n        type            zeroGradient;\n    }\n";
        }
        f << "}\n"; f.close();
    }
    // lambdaDST export (DST state comparison with OF)
    {
        const std::vector<float> hV = lam_.toHost();
        f.open(dir + "/lambdaDST");
        head("volScalarField", "lambdaDST", "[0 0 0 0 0 0 0]");
        f << "internalField   nonuniform List<scalar>\n" << nC_ << "\n(\n";
        for (int i = 0; i < nC_; ++i) f << hV[i] << "\n";
        f << ");\nboundaryField\n{\n";
        for (size_t pi = 0; pi < fc_.mesh.patches.size(); ++pi) {
            const auto& P = fc_.mesh.patches[pi];
            f << "    " << P.name << "\n    {\n        type            zeroGradient;\n    }\n";
        }
        f << "}\n"; f.close();
    }
    // face fields for the 5.2 s pressure/velocity diagnostics (plain text: one value per face)
    {
        std::ofstream pf(dir + "/phi_faces.txt");
        std::vector<float> hp = phi_.toHost();
        for (int i = 0; i < nF_; ++i) pf << hp[i] << "\n";
        std::ofstream rf(dir + "/rauf_faces.txt");
        std::vector<float> hr = rAUf_.toHost();
        for (int i = 0; i < nF_; ++i) rf << hr[i] << "\n";
    }
}

// public entry
int run_vof_case(const std::string& caseDir, const RunCfg& cfg)
{
    fvmcfd::VofCaseData fc = fvmcfd::readVofCase(caseDir, cfg.startTime.empty() ? "0" : cfg.startTime);
    VofSim sim(fc, cfg);
    sim.run();
    return 0;
}

}  // namespace gpufvm
