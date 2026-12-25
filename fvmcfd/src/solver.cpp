// fvmcfd - transient incompressible PIMPLE/PISO solver driver (host side)
#include "fvmcfd/solver.hpp"

#include "fvmcfd/agmg.hpp"
#include "fvmcfd/kernels.hpp"
#include "fvmcfd/ldu.hpp"
#include "fvmcfd/mesh_geom.hpp"

#include "../third_party/nlohmann/json.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fvmcfd {
namespace {

using Clock = std::chrono::steady_clock;
constexpr double kPi = 3.14159265358979323846;

inline double nowSec()
{
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

void hipCheck(hipError_t e, const char* what)
{
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("HIP error (") + what + "): " + hipGetErrorString(e));
    }
}

template <class T>
struct DBuf {
    T* p = nullptr;
    size_t n = 0;

    DBuf() = default;
    ~DBuf() { if (p) hipFree(p); }
    DBuf(const DBuf&) = delete;
    DBuf& operator=(const DBuf&) = delete;
    DBuf(DBuf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    DBuf& operator=(DBuf&& o) noexcept
    {
        if (this != &o) {
            if (p) hipFree(p);
            p = o.p; n = o.n; o.p = nullptr; o.n = 0;
        }
        return *this;
    }

    void alloc(size_t m, bool zero = false)
    {
        release();
        n = m;
        if (m) {
            hipCheck(hipMalloc(reinterpret_cast<void**>(&p), m * sizeof(T)), "hipMalloc");
            if (zero) hipCheck(hipMemset(p, 0, m * sizeof(T)), "hipMemset");
        }
    }
    void release()
    {
        if (p) { hipFree(p); p = nullptr; }
        n = 0;
    }
    void up(const T* src, size_t m)
    {
        if (n != m) alloc(m);
        if (m) hipCheck(hipMemcpy(p, src, m * sizeof(T), hipMemcpyHostToDevice), "hipMemcpy H2D");
    }
    void up(const std::vector<T>& v) { up(v.data(), v.size()); }
    void zero() { if (n) hipCheck(hipMemset(p, 0, n * sizeof(T)), "hipMemset"); }
    void dl(T* dst) const
    {
        if (n) hipCheck(hipMemcpy(dst, p, n * sizeof(T), hipMemcpyDeviceToHost), "hipMemcpy D2H");
    }
};

inline void upD(DBuf<float>& b, const std::vector<double>& v)
{
    std::vector<float> f(v.size());
    for (size_t i = 0; i < v.size(); ++i) f[i] = static_cast<float>(v[i]);
    b.up(f);
}

std::string lowerStr(std::string s)
{
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool contains(const std::string& s, const char* t)
{
    return s.find(t) != std::string::npos;
}

// Scalar convection scheme code (shared by the k/omega/epsilon/nuTilda/T transports).
// 0 upwind, 1 linear, 2 linearUpwind, 3 vanLeer, 4 limitedLinear<k>, 5 limitedLinearV<k>,
// 6 Minmod, 7 SuperBee, 8 vanAlbada. Matches fvmcfd_tvd_limiter in kernels.hip.
struct ScalarConv {
    int code = 0;
    float k = 1.0f;
};

ScalarConv parseScalarConv(const std::string& raw)
{
    const std::string d = lowerStr(raw);
    ScalarConv r;
    int code = 0;
    const char* key = nullptr;
    float k = 1.0f;
    if (contains(d, "linearupwind")) code = 2;
    else if (contains(d, "limitedlinearv")) { code = 5; key = "limitedlinearv"; }
    else if (contains(d, "limitedlinear")) { code = 4; key = "limitedlinear"; }
    else if (contains(d, "vanleer")) code = 3;
    else if (contains(d, "minmod")) code = 6;
    else if (contains(d, "superbee")) code = 7;
    else if (contains(d, "vanalbada")) code = 8;
    else if (contains(d, "upwind")) code = 0;
    else if (contains(d, "linear")) code = 1;
    if (code == 4 || code == 5) {
        const size_t pos = d.find(key) + std::strlen(key);
        try {
            size_t used = 0;
            const double v = std::stod(d.substr(pos), &used);
            if (used > 0) k = static_cast<float>(std::min(std::max(v, 0.0), 1.0));
        } catch (...) {}
    }
    r.code = code;
    r.k = k;
    return r;
}

const char* turbModelName(int model)
{
    switch (model) {
    case 1: return "kOmegaSST";
    case 2: return "Smagorinsky";
    case 3: return "WALE";
    case 4: return "kEpsilon";
    case 5: return "SpalartAllmaras";
    default: return "laminar";
    }
}

// ---------------------------------------------------------------------------
// Boundary condition mapping (OpenFOAM words -device codes)
// ---------------------------------------------------------------------------
int mapUbc(const std::string& raw)
{
    const std::string t = lowerStr(raw);
    if (t == "fixedvalue") return BCU_FIXED;
    if (t == "uniformfixedvalue") return BCU_FIXED;
    if (t == "flowrateinletvelocity") return BCU_FIXED;
    if (t == "noslip") return BCU_FIXED;
    if (t == "movingwallvelocity") return BCU_MOVINGWALL;
    if (t == "freestreamvelocity") return BCU_FREESTREAM;
    if (t == "inletoutlet") return BCU_INLETOUTLET;
    if (t == "pressureinletoutletvelocity") return BCU_INLETOUTLET;
    if (t == "pressureinletvelocity") return BCU_PRESSUREINLET;
    if (t == "cyclicami") return BCU_AMI;
    if (t == "zerogradient") return BCU_ZEROGRAD;
    if (t == "slip" || t == "symmetry" || t == "symmetryplane") return BCU_SLIP;
    if (t == "empty") return BCU_EMPTY;
    if (t == "calculated") return BCU_ZEROGRAD;
    throw std::runtime_error("unsupported U boundary condition type: '" + raw + "'");
}

int mapPbc(const std::string& raw)
{
    const std::string t = lowerStr(raw);
    if (t == "fixedvalue") return BCP_FIXED;
    if (t == "uniformfixedvalue") return BCP_FIXED;
    if (t == "freestreampressure") return BCP_FREESTREAM;
    if (t == "inletoutlet") return BCP_INLETOUTLET;
    if (t == "totalpressure") return BCP_TOTALPRESSURE;
    if (t == "cyclicami") return BCP_AMI;
    if (t == "zerogradient" || t == "fixedfluxpressure" || t == "symmetry" || t == "symmetryplane"
        || t == "calculated" || t == "slip") return BCP_ZEROGRAD;
    if (t == "empty") return BCP_EMPTY;
    throw std::runtime_error("unsupported p boundary condition type: '" + raw + "'");
}

int mapKbc(const std::string& raw)
{
    const std::string t = lowerStr(raw);
    if (t == "fixedvalue") return BCS_FIXED;
    if (t == "uniformfixedvalue") return BCS_FIXED;
    if (t == "inletoutlet") return BCS_INLETOUTLET;
    if (t == "kqrwallfunction") return BCS_ZEROGRAD;
    if (t == "fixedgradient") return BCS_FIXEDGRADIENT;
    if (t == "turbulentintensitykineticenergyinlet") return BCS_FIXED;
    if (t == "turbulentmixinglengthfrequencyinlet") return BCS_FIXED;
    if (t == "turbulentmixinglengthdissipationrateinlet") return BCS_FIXED;
    if (t == "cyclicami") return BCS_AMI;
    if (t == "zerogradient" || t == "symmetry" || t == "symmetryplane" || t == "calculated" || t == "slip")
        return BCS_ZEROGRAD;
    if (t == "empty") return BCS_EMPTY;
    throw std::runtime_error("unsupported k boundary condition type: '" + raw + "'");
}

int mapObc(const std::string& raw)
{
    const std::string t = lowerStr(raw);
    if (t == "fixedvalue") return BCS_FIXED;
    if (t == "uniformfixedvalue") return BCS_FIXED;
    if (t == "inletoutlet") return BCS_INLETOUTLET;
    if (t == "omegawallfunction") return BCS_OMEGAWALL;
    if (t == "fixedgradient") return BCS_FIXEDGRADIENT;
    if (t == "turbulentmixinglengthfrequencyinlet") return BCS_FIXED;
    if (t == "turbulentintensitykineticenergyinlet") return BCS_FIXED;
    if (t == "cyclicami") return BCS_AMI;
    if (t == "zerogradient" || t == "symmetry" || t == "symmetryplane" || t == "calculated" || t == "slip")
        return BCS_ZEROGRAD;
    if (t == "empty") return BCS_EMPTY;
    throw std::runtime_error("unsupported omega boundary condition type: '" + raw + "'");
}

int mapNutBc(const std::string& raw)
{
    const std::string t = lowerStr(raw);
    if (t == "nutlowrewallfunction") return BCN_WALL;
    if (t == "nutkwallfunction") return BCN_NUTK;
    if (t == "nutuspaldingwallfunction") return BCN_SPALDING;
    if (t == "nutuwallfunction") return BCN_NUTU;
    if (t == "nutkroughwallfunction") return BCN_NUTKROUGH;
    if (t == "empty" || t == "calculated" || t == "zerogradient" || t == "fixedvalue") return BCN_NORMAL;
    if (t == "cyclicami") return BCN_NORMAL;
    throw std::runtime_error("unsupported nut boundary condition type: '" + raw + "'");
}

// epsilon boundary conditions (construction-time only). epsilonWallFunction shares the
// wall-cell matrix-pinning mechanism of omegaWallFunction (BCS_OMEGAWALL).
int mapEpsBc(const std::string& raw)
{
    const std::string t = lowerStr(raw);
    if (t == "fixedvalue") return BCS_FIXED;
    if (t == "uniformfixedvalue") return BCS_FIXED;
    if (t == "inletoutlet") return BCS_INLETOUTLET;
    if (t == "epsilonwallfunction") return BCS_OMEGAWALL;
    if (t == "fixedgradient") return BCS_FIXEDGRADIENT;
    if (t == "turbulentmixinglengthdissipationrateinlet") return BCS_FIXED;
    if (t == "cyclicami") return BCS_AMI;
    if (t == "zerogradient" || t == "symmetry" || t == "symmetryplane" || t == "calculated" || t == "slip")
        return BCS_ZEROGRAD;
    if (t == "empty") return BCS_EMPTY;
    throw std::runtime_error("unsupported epsilon boundary condition type: '" + raw + "'");
}

struct BcHost {
    int nBF = 0;
    std::vector<int> typeU, typeP, typeK, typeOm, typeEps, typeNut, typeT, typeNuT, forceMask;
    std::vector<float> inT, tb;
    std::vector<float> inUx, inUy, inUz, inP, inK, inOm, inEps, inNuT;
    std::vector<float> ubx, uby, ubz, pb, kb, omb, epsb, nuTb;
    std::vector<float> ksB, csB;   // nutkRoughWallFunction per-face Ks/Cs
    // uniformFixedValue time tables: field 0=U,1=p,2=k,3=omega,4=T
    struct TimeBc { int field = 0; int off = 0; int nF = 0; int nComp = 1;
                    std::vector<double> times, vals; };
    std::vector<TimeBc> timeBcs;
};

void readVecSource(const PatchFieldData& d, int srcKind, int off, int nF,
                   std::vector<float>& X, std::vector<float>& Y, std::vector<float>& Z)
{
    if (srcKind < 0) return;
    const std::vector<double>* src = &d.value;
    if (srcKind == 1) src = &d.freestreamValue;
    else if (srcKind == 2) src = &d.inletValue;
    else if (srcKind == 3) src = &d.refValue;
    else if (srcKind == 4) src = &d.refGrad;
    if (src->size() != static_cast<size_t>(3 * nF) && srcKind != 0) src = &d.value;
    if (src->size() == static_cast<size_t>(3 * nF)) {
        for (int i = 0; i < nF; ++i) {
            X[off + i] = static_cast<float>((*src)[3 * i + 0]);
            Y[off + i] = static_cast<float>((*src)[3 * i + 1]);
            Z[off + i] = static_cast<float>((*src)[3 * i + 2]);
        }
    } else if (src->size() == 3) {
        for (int i = 0; i < nF; ++i) {
            X[off + i] = static_cast<float>((*src)[0]);
            Y[off + i] = static_cast<float>((*src)[1]);
            Z[off + i] = static_cast<float>((*src)[2]);
        }
    }
}

void readScalarSource(const PatchFieldData& d, int srcKind, int off, int nF, std::vector<float>& out)
{
    if (srcKind < 0) return;
    const std::vector<double>* src = &d.value;
    if (srcKind == 1) src = &d.freestreamValue;
    else if (srcKind == 2) src = &d.inletValue;
    else if (srcKind == 3) src = &d.refValue;
    else if (srcKind == 4) src = &d.refGrad;
    if (src->size() != static_cast<size_t>(nF) && srcKind != 0 && src->size() != 1) src = &d.value;
    if (src->size() == static_cast<size_t>(nF)) {
        for (int i = 0; i < nF; ++i) out[off + i] = static_cast<float>((*src)[i]);
    } else if (src->size() == 1) {
        for (int i = 0; i < nF; ++i) out[off + i] = static_cast<float>((*src)[0]);
    }
}

BcHost buildBcHost(const FoamCase& fc, int nInt, int nFaces, int model)
{
    BcHost b;
    b.nBF = nFaces - nInt;
    const int n = b.nBF;
    b.typeU.assign(n, BCU_ZEROGRAD);
    b.typeP.assign(n, BCP_ZEROGRAD);
    b.typeK.assign(n, BCS_ZEROGRAD);
    b.typeOm.assign(n, BCS_ZEROGRAD);
    b.typeEps.assign(n, BCS_ZEROGRAD);
    b.typeNut.assign(n, BCN_NORMAL);
    b.typeT.assign(n, BCS_ZEROGRAD);
    b.typeNuT.assign(n, BCS_ZEROGRAD);
    b.inT.assign(n, 0.f); b.tb.assign(n, 0.f);
    b.forceMask.assign(n, 0);
    b.ksB.assign(n, 0.f); b.csB.assign(n, 0.f);
    b.inUx.assign(n, 0.f); b.inUy.assign(n, 0.f); b.inUz.assign(n, 0.f);
    b.inP.assign(n, 0.f); b.inK.assign(n, 0.f); b.inOm.assign(n, 0.f);
    b.inEps.assign(n, 0.f);
    b.inNuT.assign(n, 0.f);
    b.ubx.assign(n, 0.f); b.uby.assign(n, 0.f); b.ubz.assign(n, 0.f);
    b.pb.assign(n, 0.f); b.kb.assign(n, 0.f); b.omb.assign(n, 0.f);
    b.epsb.assign(n, 0.f);
    b.nuTb.assign(n, 0.f);

    const auto& patches = fc.mesh.patches;
    for (size_t pi = 0; pi < patches.size(); ++pi) {
        const auto& P = patches[pi];
        const int nF = P.nFaces;
        if (nF == 0) continue;
        const int off = P.startFace - nInt;
        if (off < 0 || off + nF > n) {
            throw std::runtime_error("patch '" + P.name + "' face range is not on the boundary");
        }
        const PatchFieldData& ud = fc.U.bc.at(pi);
        const PatchFieldData& pd = fc.p.bc.at(pi);
        const PatchFieldData& kd = fc.k.bc.size() > pi ? fc.k.bc[pi] : PatchFieldData{};
        const PatchFieldData& od = fc.omega.bc.size() > pi ? fc.omega.bc[pi] : PatchFieldData{};
        const PatchFieldData& ed = fc.epsilon.bc.size() > pi ? fc.epsilon.bc[pi] : PatchFieldData{};
        const PatchFieldData& nd = fc.nut.bc.size() > pi ? fc.nut.bc[pi] : PatchFieldData{};
        const PatchFieldData& ntd = fc.nuTilda.bc.size() > pi ? fc.nuTilda.bc[pi] : PatchFieldData{};

        int tu = mapUbc(ud.type);
        int tp = mapPbc(pd.type);
        int tk = BCS_ZEROGRAD, to = BCS_ZEROGRAD, te = BCS_ZEROGRAD, tn = BCN_NORMAL, tnt = BCS_ZEROGRAD;
        if (model == 1) {
            tk = mapKbc(kd.type);
            to = mapObc(od.type);
            tn = mapNutBc(nd.type);
        } else if (model == 4) {
            tk = mapKbc(kd.type);
            te = mapEpsBc(ed.type);
            tn = mapNutBc(nd.type);
        } else if (model == 5) {
            tnt = mapKbc(ntd.type);
            tn = mapNutBc(nd.type);
        }
        int tt = BCS_ZEROGRAD;
        if (fc.T.present && fc.T.bc.size() > pi) tt = mapKbc(fc.T.bc[pi].type);
        if (P.type == "empty") {
            tu = BCU_EMPTY; tp = BCP_EMPTY; tk = BCS_EMPTY; to = BCS_EMPTY; te = BCS_EMPTY; tn = BCN_NORMAL; tt = BCS_EMPTY; tnt = BCS_EMPTY;
        }
        for (int i = 0; i < nF; ++i) {
            b.typeU[off + i] = tu;
            b.typeP[off + i] = tp;
            b.typeK[off + i] = tk;
            b.typeOm[off + i] = to;
            b.typeEps[off + i] = te;
            b.typeNut[off + i] = tn;
            b.typeT[off + i] = tt;
            b.typeNuT[off + i] = tnt;
        }
        if (P.type != "empty") {
            if (model == 1 && tn == BCN_NUTKROUGH) {
                auto fillP = [&](const std::vector<double>& src, std::vector<float>& dst) {
                    if (src.size() == static_cast<size_t>(nF))
                        for (int i = 0; i < nF; ++i) dst[static_cast<size_t>(off + i)] = static_cast<float>(src[static_cast<size_t>(i)]);
                    else if (src.size() == 1)
                        for (int i = 0; i < nF; ++i) dst[static_cast<size_t>(off + i)] = static_cast<float>(src[0]);
                };
                fillP(nd.Ks, b.ksB);
                fillP(nd.Cs, b.csB);
            }
            readVecSource(ud, tu == BCU_FIXED ? 0 : (tu == BCU_FREESTREAM ? 1 : (tu == BCU_INLETOUTLET ? 2 : -1)),
                          off, nF, b.inUx, b.inUy, b.inUz);
            readVecSource(ud, 0, off, nF, b.ubx, b.uby, b.ubz);
            if (lowerStr(ud.type) == "flowrateinletvelocity") {
                // OpenFOAM flowRateInletVelocity (no profile): U = -(Q/A) * n  (n = patch outward normal)
                const PolyMesh& mm = fc.mesh;
                double Atot = 0.0;
                std::vector<double> fx(nF, 0.0), fy(nF, 0.0), fz(nF, 0.0), fm(nF, 0.0);
                for (int i = 0; i < nF; ++i) {
                    const int face = P.startFace + i;
                    const int s0 = mm.faceStart[face], e0 = mm.faceStart[face + 1];
                    Vec3 c{0, 0, 0};
                    for (int j = s0; j < e0; ++j) c = c + mm.points[mm.faceVerts[j]];
                    c = c * (1.0 / (e0 - s0));
                    Vec3 sf{0, 0, 0};
                    for (int j = s0; j < e0; ++j) {
                        const Vec3& a0 = mm.points[mm.faceVerts[j]];
                        const Vec3& a1 = mm.points[mm.faceVerts[(j + 1 == e0) ? s0 : j + 1]];
                        sf = sf + cross(a0 - c, a1 - c) * 0.5;
                    }
                    double mg = std::sqrt(sf.x * sf.x + sf.y * sf.y + sf.z * sf.z);
                    fx[i] = sf.x; fy[i] = sf.y; fz[i] = sf.z; fm[i] = mg; Atot += mg;
                }
                double avgU = 0.0;
                if (ud.hasMeanVelocity) avgU = ud.meanVelocity;
                else if (ud.hasFlowRate) avgU = ud.flowRate / std::max(ud.flowRateMass ? (fc.transport.rho * Atot) : Atot, 1e-30);
                for (int i = 0; i < nF; ++i) {
                    const double mg = fm[i] > 0.0 ? fm[i] : 1.0;
                    b.inUx[off + i] = static_cast<float>(-avgU * fx[i] / mg);
                    b.inUy[off + i] = static_cast<float>(-avgU * fy[i] / mg);
                    b.inUz[off + i] = static_cast<float>(-avgU * fz[i] / mg);
                }
            }
            readScalarSource(pd, tp == BCP_FIXED ? 0 : (tp == BCP_FREESTREAM ? 1 : (tp == BCP_INLETOUTLET ? 2 : (tp == BCP_TOTALPRESSURE ? 3 : -1))), off, nF, b.inP);
            readScalarSource(pd, 0, off, nF, b.pb);
            if (ud.hasTimeTable) b.timeBcs.push_back({0, off, nF, 3, ud.timeTableTimes, ud.timeTableValues});
            if (pd.hasTimeTable) b.timeBcs.push_back({1, off, nF, 1, pd.timeTableTimes, pd.timeTableValues});
            if (kd.hasTimeTable) b.timeBcs.push_back({2, off, nF, 1, kd.timeTableTimes, kd.timeTableValues});
            if (od.hasTimeTable) b.timeBcs.push_back({3, off, nF, 1, od.timeTableTimes, od.timeTableValues});
            if (fc.T.present && fc.T.bc.size() > pi && fc.T.bc[pi].hasTimeTable)
                b.timeBcs.push_back({4, off, nF, 1, fc.T.bc[pi].timeTableTimes, fc.T.bc[pi].timeTableValues});
            if (fc.T.present && fc.T.bc.size() > pi) {
                const PatchFieldData& td = fc.T.bc[pi];
                readScalarSource(td, tt == BCS_FIXED ? 0 : (tt == BCS_INLETOUTLET ? 2 : (tt == BCS_FIXEDGRADIENT ? 4 : -1)), off, nF, b.inT);
                readScalarSource(td, 0, off, nF, b.tb);
            }
            if (model == 1) {
                readScalarSource(kd, tk == BCS_FIXED ? 0 : (tk == BCS_INLETOUTLET ? 2 : (tk == BCS_FIXEDGRADIENT ? 4 : -1)), off, nF, b.inK);
                if (lowerStr(kd.type) == "turbulentintensitykineticenergyinlet") {
                    for (int i = 0; i < nF; ++i) {
                        const double I = kd.intensity.empty() ? 0.05 : (kd.intensity.size() == 1 ? kd.intensity[0] : kd.intensity[static_cast<size_t>(i)]);
                        const double ux = b.inUx[off + i], uy = b.inUy[off + i], uz = b.inUz[off + i];
                        b.inK[off + i] = static_cast<float>(1.5 * I * I * (ux * ux + uy * uy + uz * uz));
                    }
                }
                readScalarSource(kd, 0, off, nF, b.kb);
                readScalarSource(od, to == BCS_FIXED ? 0 : (to == BCS_INLETOUTLET ? 2 : (to == BCS_FIXEDGRADIENT ? 4 : -1)), off, nF, b.inOm);
                readScalarSource(od, 0, off, nF, b.omb);
            } else if (model == 4) {
                readScalarSource(kd, tk == BCS_FIXED ? 0 : (tk == BCS_INLETOUTLET ? 2 : (tk == BCS_FIXEDGRADIENT ? 4 : -1)), off, nF, b.inK);
                readScalarSource(kd, 0, off, nF, b.kb);
                readScalarSource(ed, te == BCS_FIXED ? 0 : (te == BCS_INLETOUTLET ? 2 : (te == BCS_FIXEDGRADIENT ? 4 : -1)), off, nF, b.inEps);
                readScalarSource(ed, 0, off, nF, b.epsb);
            } else if (model == 5) {
                readScalarSource(ntd, tnt == BCS_FIXED ? 0 : (tnt == BCS_INLETOUTLET ? 2 : (tnt == BCS_FIXEDGRADIENT ? 4 : -1)), off, nF, b.inNuT);
                readScalarSource(ntd, 0, off, nF, b.nuTb);
            }
        }
    }

    if (fc.force.enabled) {
        for (const auto& name : fc.force.patches) {
            bool found = false;
            for (size_t pi = 0; pi < patches.size(); ++pi) {
                if (patches[pi].name != name) continue;
                found = true;
                const auto& P = patches[pi];
                const int off = P.startFace - nInt;
                if (off < 0 || off + P.nFaces > n) throw std::runtime_error("force patch range error: " + name);
                for (int i = 0; i < P.nFaces; ++i) b.forceMask[off + i] = 1;
                break;
            }
            if (!found) throw std::runtime_error("force patch not found: " + name);
        }
    }
    return b;
}

// ---------------------------------------------------------------------------
// Rigid-body motion model
// ---------------------------------------------------------------------------
struct MotionModel {
    bool enabled = false;
    double axis[3] = {0.0, 1.0, 0.0};
    double origin[3] = {0.0, 0.0, 0.0};
    int mode = 0;  // 0 table/constant from case, 2 ramp, 3 sine, 4 constant omega
    std::vector<std::pair<double, double>> table;
    bool hasTable = false;
    double omegaConst = 0.0;
    double omegaPitch = 0.0, tRamp = 0.0, alphaStart = 0.0, alphaEnd = 0.0;
    double omegaFreq = 0.0, alphaMean = 0.0, alphaAmp = 0.0;

    double omegaAt(double t) const
    {
        if (mode == 2) return (t >= 0.0 && t < tRamp) ? omegaPitch : 0.0;
        if (mode == 3) return alphaAmp * omegaFreq * std::cos(omegaFreq * t);
        if (mode == 4) return omegaConst;
        if (!hasTable) return enabled ? omegaConst : 0.0;
        if (table.empty()) return 0.0;
        if (t <= table.front().first) return table.front().second;
        if (t >= table.back().first) return table.back().second;
        for (size_t i = 0; i + 1 < table.size(); ++i) {
            const double t0 = table[i].first, t1 = table[i + 1].first;
            if (t >= t0 && t <= t1) {
                if (t1 <= t0) return table[i + 1].second;
                const double f = (t - t0) / (t1 - t0);
                return table[i].second + f * (table[i + 1].second - table[i].second);
            }
        }
        return table.back().second;
    }

    double angleAt(double t) const
    {
        if (!enabled) return 0.0;
        if (mode == 2) {
            if (t <= 0.0) return alphaStart;
            const double a = alphaStart + omegaPitch * std::min(t, tRamp);
            return omegaPitch >= 0.0 ? std::min(a, alphaEnd) : std::max(a, alphaEnd);
        }
        if (mode == 3) return alphaMean + alphaAmp * std::sin(omegaFreq * t);
        if (mode == 4) return omegaConst * t;
        if (!hasTable) return omegaConst * t;
        if (t <= 0.0) return 0.0;
        double ang = 0.0, ta = 0.0, wa = omegaAt(0.0);
        for (const auto& kv : table) {
            if (kv.first <= 0.0 || kv.first >= t) continue;
            const double tb = kv.first;
            ang += 0.5 * (wa + omegaAt(tb)) * (tb - ta);
            ta = tb; wa = omegaAt(tb);
        }
        ang += 0.5 * (wa + omegaAt(t)) * (t - ta);
        return ang;
    }
};

// ---------------------------------------------------------------------------
// Simulation
// ---------------------------------------------------------------------------
class Simulation {
public:
    Simulation(const FoamCase& fc, const RunOptions& opt);
    ~Simulation();
    void run();

private:
    const FoamCase& fc_;
    RunOptions opt_;
    MeshGeom mg_;

    // ---- configuration ----
    int nCells_ = 0, nFaces_ = 0, nInt_ = 0, nBF_ = 0;
    double nu_ = 0.0, rho_ = 1.0;
    double dt_ = 1e-3, startTime_ = 0.0;
    double curTime_ = 0.0;   // current physical time (adaptive dt)
    long long steps_ = 1;
    int nOuter_ = 1, nCorrectors_ = 1, nNonOrth_ = 0;
    bool steady_ = false;
    double relaxP_ = 1.0, relaxK_ = 1.0, relaxOm_ = 1.0, relaxEps_ = 1.0, relaxNuT_ = 1.0, relaxRho_ = 1.0;
    // solver tolerances resolved as: CLI flag > case fvSolution relTol > built-in default
    double pRelTol_ = 2e-2, pFinalRelTol_ = 2e-3;
    double uRelTol_ = 5e-2, uFinalRelTol_ = 1e-2;
    double turbRelTol_ = 1e-2, turbFinalRelTol_ = 1e-3;
    double epsRelTol_ = 1e-2, epsFinalRelTol_ = 1e-3;
    double nuTRelTol_ = 1e-2, nuTFinalRelTol_ = 1e-3;
    int model_ = 0;  // 0 laminar, 1 SST, 2 Smagorinsky, 3 WALE, 4 kEpsilon, 5 SpalartAllmaras
    int backward_ = 0, convU_ = 0;
    float convK_ = 1.0f;   // limitedLinear coefficient k (fvSchemes "Gauss limitedLinear <k>")
    ScalarConv cK_, cOm_, cEps_, cNuT_, cT_;   // scalar transport convection schemes
    bool limitGradU_ = false;
    float relaxU_ = 1.0f;
    // --- robustness knobs (env) ---
    long long warmupUpwind_ = 0, nonOrthDefer_ = 0, relaxRampSteps_ = 0;
    float relaxRampStart_ = 0.5f, relaxScale_ = 1.0f;
    bool rollback_ = false;
    int rollbackCount_ = 0;
    float relaxUe_ = 1.0f, relaxPe_ = 1.0f, relaxKe_ = 1.0f, relaxOme_ = 1.0f, relaxEpse_ = 1.0f, relaxNuTe_ = 1.0f;
    int convUe_ = 0, nNonOrthe_ = 0;
    DBuf<float> bkUx_, bkUy_, bkUz_, bkp_, bkk_, bkom_, bkEps_, bkphi_, bkNuT_;
    bool haveBackup_ = false;
    bool pSingular_ = false;
    int pRefCell_ = 0;
    float pRefValue_ = 0.0f;
    double magUInf_ = 0.0, chord_ = 1.0;
    MotionModel motion_;
    ForceSettings force_;
    float cs_ = 0.17f, cw_ = 0.325f;

    // ---- geometry (device) ----
    DBuf<int> owner_, neighbour_, cfStart_, cfFaces_;
    DBuf<float> cfx0_, cfy0_, cfz0_, cx0_, cy0_, cz0_;
    DBuf<float> sfx0_, sfy0_, sfz0_, kx0_, ky0_, kz0_;
    DBuf<float> cfx_, cfy_, cfz_, cx_, cy_, cz_;
    DBuf<float> fshx_, fshy_, fshz_;
    DBuf<float> frax_, fray_, fraz_, frcx_, frcy_, frcz_, frang_;
    bool haveFaceRot_ = false;
    bool amiOn_ = false;
    std::vector<int> amiBfs_;
    std::vector<std::pair<int, int>> amiPatchPairs_;
    std::vector<float> amiDP_, amiDQ_;   // cell->face distance and weighted target distance per AMI face
    DBuf<int> amiRowPtrD_, amiColD_;
    DBuf<float> amiWD_, amiDPD_, amiDQD_, amiRotAxD_, amirotAxYD_, amirotAxZD_, amiRotAngD_;
    DBuf<float> sfx_, sfy_, sfz_, kx_, ky_, kz_;
    DBuf<float> magSf_, delta_, w_, mask_, V_, wallDist_, lesDelta_;
    DBuf<float> phiG_, ugx_, ugy_, ugz_;
    DBuf<float> ksB_, csB_;

    // ---- fields (device) ----
    DBuf<float> Ux_, Uy_, Uz_, Uox_, Uoy_, Uoz_, Uo2x_, Uo2y_, Uo2z_;
    DBuf<float> Ubx_, Uby_, Ubz_, vfU_, rfx_, rfy_, rfz_, inUx_, inUy_, inUz_;
    DBuf<int> bcU_, bcP_, bcK_, bcOm_, bcEps_, bcNut_, forceMask_;
    DBuf<int> bcT_;
    DBuf<int> bcNuT_;
    std::vector<int> probeCell_;
    bool comp_ = false;
    bool transonic_ = false;
    DBuf<float> phid_, phidW_;
    DBuf<float> muEff_, muB_, rAUeff_, rhof_, rhoOld_, pSrc_, pOld_, pWorkSrc_;
    DBuf<float> phiVol_;
    std::ofstream probeFile_;
    DBuf<float> rhoThermo_;
    DBuf<float> inT_, T_, To_, To2_, Tb_, vfT_, refT_, gT_, alphaCell_, alphaB_, srcT_, sinkT_;
    bool haveT_ = false;
    bool translationalMotion_ = false;
    double transVel_[3] = {0.0, 0.0, 0.0};
    BcHost bch_;   // host BC state (time-table updates write into it)
    void updateTimeBcs(double t);
    bool deformMotion_ = false;
    double deformAmp_ = 0.0, deformOmega_ = 0.0;
    Vec3 deformDir_{1.0, 0.0, 0.0};
    PolyMesh deformMesh_;
    std::vector<Vec3> deformBasePoints_;
    DBuf<float> cfPreX_, cfPreY_, cfPreZ_;
    bool dispLaplaceMotion_ = false;
    std::vector<char> dlBcKind_;          // per boundary face: 0 empty, 1 fixed zero, 2 moving patch
    std::vector<int> dlBfTab_;            // per boundary face: per-patch displacement table index (-1 = shared)
    std::vector<float> dlVf_, dlRef_;
    DBuf<float> dlVfD_, dlRefD_, dispTmp_;
    DBuf<int> dlaFS_, dlaFV_;
    DBuf<float> disp3D_, dlaBaseX_, dlaBaseY_, dlaBaseZ_, dlaAccX_, dlaAccY_, dlaAccZ_, dlaCnt_, dlaPosX_, dlaPosY_, dlaPosZ_;
    std::vector<double> dlsDisp_;         // 3*nCells cell displacement (host)
    bool inverseDistanceMotion_ = false;
    std::vector<int> idMovingPatchIds_;
    std::vector<int> idMoveFaces_;
    std::vector<Vec3> idMoveCentres_;
    std::vector<char> idPointKind_;          // 0 interior, 1 moving patch point, 2 fixed boundary point
    std::vector<double> idWeights_;          // dense [nPoints * nMvFaces] (interior points)
    std::vector<double> idTimes_, idVals_;
    DBuf<float> volSrc_;   // ALE volume-change source: (Vold - Vnew)/dt for the pressure RHS
    DBuf<float> inP_, inK_, inOm_, inEps_, inNuT_;
    DBuf<float> p_, pb_, vfP_, refP_;
    DBuf<float> k_, ko_, ko2_, kb_, vfK_, refK_;
    DBuf<float> om_, omo_, omo2_, omb_, vfOm_, refOm_;
    DBuf<float> eps_, epso_, epso2_, epsb_, vfEps_, refEps_;
    DBuf<float> nuT_, nuTo_, nuTo2_, nuTb_, vfNuT_, refNuT_;
    DBuf<float> nut_, nut2_, nutB_;
    DBuf<float> gU_, gP_, gK_, gOm_, gEps_, gNuT_;
    DBuf<float> pk_, gamma_, beta_, alphaK_, alphaOmega_, pom_, bso_, bo_, crossDiff_, gbyNu_;
    DBuf<float> srcK_, sinkK_, srcOm_, sinkOm_, srcEps_, sinkEps_, srcNuT_, sinkNuT_, diffCell_, nuEff_;
    DBuf<float> mDiag_, mUpper_, mLower_, mRhsX_, mRhsY_, mRhsZ_;
    DBuf<float> srhsX_, srhsY_, srhsZ_, divTmp_;
    DBuf<float> pDiag_, pUpper_, pLower_, pRhs_;
    DBuf<float> scDiag_, scUpper_, scLower_, scRhs_;
    DBuf<float> Hx_, Hy_, Hz_, rAU_, phi_, phiHbyA_, phiOld_, phiGoldOld_, pcorr_, pcorrVf_, pcorrZero_;
    DBuf<int> omWallCell_;
    DBuf<float> pAface_;
    DBuf<float> forceSum_;
    DBuf<float> f23_, sqrtS2_, divU_;
    DBuf<float> pOldRelax_;
    bool fieldsPrepared_ = false;
    bool restartMode_ = false;   // --time with a non-zero numeric time directory
    double kPeakUsed_ = -1.0;    // k_peak = alpha_dot_peak*c/(2U) actually used
    double baseAlphaDeg_ = 0.0;
    double artifactRampTime_ = -1.0;
    DBuf<float> coSum_;
    int nArtifacts_ = 0;
    std::unique_ptr<AgmgSolver> agmg_;
    bool useAgmg_ = true;
    int agmgCoarse_ = 96, agmgPre_ = 1, agmgPost_ = 1, agmgCycle_ = 0;
    float agmgOmega_ = 0.8f;
    bool agmgPrinted_ = false;
    double prevTheta_ = 0.0;
    long long debugStep_ = -1;
    double tMom_ = 0.0, tPress_ = 0.0, tTurb_ = 0.0, tCorr_ = 0.0, tForce_ = 0.0;
    DBuf<float> fx_, fy_, fz_, mx_, my_, mz_, cofR_;
    std::vector<MomentumSourceSettings> sources_;
    std::vector<float> srcSpec_;
    DBuf<float> srcSpecD_;
    std::vector<PorousSourceSettings> porous_;
    std::vector<float> porSpec_;
    DBuf<float> porSpecD_;
    std::vector<FanSourceSettings> fan_;
    std::vector<std::vector<int>> fanCells_;
    std::vector<double> fanVbox_;
    std::vector<float> fanSpec_;
    DBuf<float> fanSpecD_;
    DBuf<int> fanOffD_, fanIdxD_;           // CSR of fan -> selected cells
    DBuf<double> fanVolD_, fanAxesD_, fanUnD_;
    DBuf<double> fanRhoD_;
    std::vector<int> srcSel_, porSel_, fanSel_;
    DBuf<int> srcSelD_, porSelD_, fanSelD_;

    GpuGeom G_;
    LduMatrixView momView_{}, pView_{}, scView_{};
    std::unique_ptr<LduSolver> ldu_;

    struct Series {
        std::vector<double> t, alpha, CL, CD, Cm, ms, Co;
        std::vector<int> pIters;
        std::vector<double> pResid;
        std::vector<double> resP, resU, resK, resOm, resEps;
    } series_;
    bool isArtifactSample(double t, double cl, double cd, double cm) const;
    double lastPRelResid_ = 0.0;
    double lastPInitResid_ = 0.0, lastUResid_ = 0.0, lastKResid_ = 0.0, lastOmResid_ = 0.0, lastEpsResid_ = 0.0, lastTResid_ = 0.0;
    bool residualControlOn_ = false, stoppedByResidual_ = false;
    long long stoppedStep_ = 0;
    double rcP_ = -1.0, rcU_ = -1.0, rcK_ = -1.0, rcOmega_ = -1.0, rcEps_ = -1.0, rcT_ = -1.0, rcNuT_ = -1.0;
    int lastPIters_ = 0;
    double totalWall_ = 0.0;
    long long curStep_ = 0;

    // ---- helpers ----
    void setupMeshAndFields(const BcHost& bc);
    GpuGeom buildGeomView() const;
    GpuU gpuU();
    GpuS gpuS(const DBuf<float>& f, const DBuf<float>& old, const DBuf<float>& old2,
              const DBuf<float>& face, const DBuf<float>& vf, const DBuf<float>& ref);
    void rotateTo(double theta);
    void translateTo(double t);
    void deformTo(double t);
    void inverseDistanceTo(double t);
    void displacementLaplacianTo(double t);
    void applyDeformedPoints();
    void updateRotDescriptors(double thetaMesh, double t);
    void amiConservePhi();
    void amiExchangeScalar(DBuf<float>& cellFld, DBuf<float>& inRef, const int* bc, int amiCode);
    void amiExchangeVector(DBuf<float>& cellUx, DBuf<float>& cellUy, DBuf<float>& cellUz,
                           DBuf<float>& irx, DBuf<float>& iry, DBuf<float>& irz,
                           const int* bc, int amiCode);
    void applyBcScalar(DBuf<int>& bc, DBuf<float>& inRef, DBuf<float>& fld, DBuf<float>& fb,
                       DBuf<float>& vf, DBuf<float>& ref, DBuf<float>& phi);
    void applyBcP(DBuf<int>& bc, DBuf<float>& inRef, DBuf<float>& fld, DBuf<float>& fb,
                  DBuf<float>& vf, DBuf<float>& ref, DBuf<float>& Ux, DBuf<float>& Uy, DBuf<float>& Uz,
                  DBuf<float>& Ubx, DBuf<float>& Uby, DBuf<float>& Ubz, float rho, const float* rhoFace);
    void applyBcU(DBuf<int>& bc, DBuf<float>& inUx, DBuf<float>& inUy, DBuf<float>& inUz,
                  DBuf<float>& Ux, DBuf<float>& Uy, DBuf<float>& Uz,
                  DBuf<float>& Ubx, DBuf<float>& Uby, DBuf<float>& Ubz,
                  DBuf<float>& vfU, DBuf<float>& rfx, DBuf<float>& rfy, DBuf<float>& rfz,
                  DBuf<float>& phi, DBuf<float>& ugx, DBuf<float>& ugy, DBuf<float>& ugz,
                  const float* rhof);
    void meshVelocity(double t, double thetaPrev = 0.0);
    void correctPhiForMesh();
    void gradientsAll(bool withTurbGrads);
    void gradUCompute();
    void refreshBcs(double t);
    void updateNu();
    void lesUpdate();
    void momentumSolve(bool finalOuter);
    void pressureCorrector(bool finalOuter, bool finalCorrector);
    void turbulenceCorrect(bool finalOuter);
    void computeForces(double& CL, double& CD, double& Cm);
    void debugScalar(const char* name, const DBuf<float>& b);
    void debugVec3(const char* name, const DBuf<float>& x, const DBuf<float>& y, const DBuf<float>& z);
    void writeProfiles();
    void sampleProbes(double t);
    void prepareFieldsDir(const std::string& dir);
    void writePolyMesh(const std::filesystem::path& dir);
    void writeFields(const std::string& dir, double time);
    void writeJson();
};

Simulation::Simulation(const FoamCase& fc, const RunOptions& opt)
    : fc_(fc), opt_(opt), mg_(computeMeshGeom(fc.mesh))
{
    if (!fc.U.present || !fc.p.present) throw std::runtime_error("case must contain U and p fields");
    nCells_ = fc.mesh.nCells;
    nFaces_ = fc.mesh.nFaces;
    nInt_ = fc.mesh.nInternalFaces;
    nBF_ = nFaces_ - nInt_;
    if (nCells_ <= 0 || nBF_ < 0) throw std::runtime_error("invalid mesh");
    if (std::getenv("FVMCFD_DEBUG_VOL")) {
        double sv = 0.0; for (double v : mg_.cellVolume) sv += v;
        std::printf("[dbg-vol] nCells=%d sumV=%.8g V[0]=%.6g V[last]=%.6g C[0].x=%.6g C[last].x=%.6g\n",
                    nCells_, sv, mg_.cellVolume[0], mg_.cellVolume[nCells_ - 1], mg_.cellCentre[0].x, mg_.cellCentre[nCells_ - 1].x);
    }

    if (!fc.transport.hasNu || fc.transport.nu <= 0.0) {
        throw std::runtime_error("missing/invalid nu in constant/physicalProperties");
    }
    nu_ = fc.transport.nu;
    rho_ = fc.transport.hasRho && fc.transport.rho > 0.0 ? fc.transport.rho : 1.0;
    if (fc.force.enabled && fc.force.rhoInf > 0.0) rho_ = fc.force.rhoInf;

    dt_ = opt.dt > 0.0 ? opt.dt : (fc.time.deltaT > 0.0 ? fc.time.deltaT : 1e-3);
    startTime_ = fc.time.startTime;
    // Restart: a non-zero numeric --time directory name becomes the start time (the
    // default "0" keeps controlDict startTime, which some cases set to a phase time).
    if (!fc.timeName.empty() && fc.timeName != "0") {
        try {
            size_t pos = 0;
            const double tv = std::stod(fc.timeName, &pos);
            if (pos == fc.timeName.size()) {
                startTime_ = tv;
                restartMode_ = true;
            }
        } catch (...) {
        }
    }
    // Static angle of attack from case metadata (case.spec.json), used by --motion none
    // and as the base angle for a moving mesh (0 when no metadata is present). Steady cases
    // without case.spec.json carry it in the lift direction: liftDir = (-sin a, 0, cos a).
    {
        bool fromSpec = false;
        std::ifstream spec(fc.caseDir + "/case.spec.json");
        if (spec) {
            try {
                nlohmann::json sj = nlohmann::json::parse(spec);
                if (sj.contains("alpha_deg") && sj["alpha_deg"].is_number()) {
                    baseAlphaDeg_ = sj["alpha_deg"].get<double>();
                    fromSpec = true;
                }
            } catch (...) {
            }
        }
        if (!fromSpec && fc.force.enabled && fc.force.hasLiftDir) {
            baseAlphaDeg_ = std::atan2(-fc.force.liftDir.x, fc.force.liftDir.z) * 180.0 / kPi;
        }
    }
    const double endT = opt.endTime >= 0.0 ? opt.endTime : fc.time.endTime;
    if (opt.maxSteps >= 0) steps_ = opt.maxSteps;
    else if (endT > startTime_) steps_ = static_cast<long long>(std::ceil((endT - startTime_) / dt_ - 1e-9));
    else steps_ = 50;
    if (steps_ < 1) steps_ = 1;

    if (const char* e = std::getenv("FVMCFD_NO_AGMG")) useAgmg_ = (std::atoi(e) == 0);
    if (const char* e = std::getenv("FVMCFD_DEBUG_STEP")) debugStep_ = std::atoll(e);
    if (const char* e = std::getenv("FVMCFD_AGMG_COARSE")) agmgCoarse_ = std::atoi(e);
    if (const char* e = std::getenv("FVMCFD_AGMG_PRE")) agmgPre_ = std::atoi(e);
    if (const char* e = std::getenv("FVMCFD_AGMG_POST")) agmgPost_ = std::atoi(e);
    if (const char* e = std::getenv("FVMCFD_AGMG_OMEGA")) agmgOmega_ = static_cast<float>(std::atof(e));
    if (const char* e = std::getenv("FVMCFD_AGMG_CYCLE")) agmgCycle_ = std::atoi(e);
    if (const char* e = std::getenv("FVMCFD_WARMUP_UPWIND")) warmupUpwind_ = std::atoll(e);
    if (const char* e = std::getenv("FVMCFD_NONORTH_DEFER")) nonOrthDefer_ = std::atoll(e);
    if (const char* e = std::getenv("FVMCFD_RELAX_RAMP")) relaxRampSteps_ = std::atoll(e);
    if (const char* e = std::getenv("FVMCFD_RELAX_RAMP_START")) relaxRampStart_ = static_cast<float>(std::atof(e));
    if (std::getenv("FVMCFD_ROLLBACK")) rollback_ = true;

    // end of the initial pitch ramp: the reference artifact rule excludes
    // [T_ramp, T_ramp + 3*dt] (the omega table jumps to zero there with a step discontinuity).
    artifactRampTime_ = -1.0;
    if (motion_.enabled) {
        if (motion_.mode == 2) {
            artifactRampTime_ = startTime_ + motion_.tRamp;
        } else if (motion_.mode == 0 && motion_.hasTable) {
            for (size_t i = 1; i < motion_.table.size(); ++i) {
                if (motion_.table[i].second <= 1e-12 && motion_.table[i - 1].second > 1e-12) {
                    artifactRampTime_ = motion_.table[i - 1].first;
                    break;
                }
            }
        }
    }

    nOuter_ = opt.nOuter > 0 ? opt.nOuter : std::max(1, fc.pimple.nOuterCorrectors);
    nCorrectors_ = opt.nCorrectors > 0 ? opt.nCorrectors : std::max(1, fc.pimple.nCorrectors);
    nNonOrth_ = std::max(0, fc.pimple.nNonOrthogonalCorrectors);
    steady_ = opt.steady || lowerStr(fc.schemes.ddt).find("steadystate") != std::string::npos;
    if (steady_) {
        // SIMPLE: one momentum predictor + one pressure corrector per outer iteration
        nOuter_ = 1;
        nCorrectors_ = 1;
        relaxP_ = fc.pimple.relaxP > 0.0 ? fc.pimple.relaxP : 1.0;
        relaxK_ = fc.pimple.relaxK > 0.0 ? fc.pimple.relaxK : 1.0;
        relaxOm_ = fc.pimple.relaxOmega > 0.0 ? fc.pimple.relaxOmega : 1.0;
        relaxEps_ = fc.pimple.relaxEpsilon > 0.0 ? fc.pimple.relaxEpsilon : 1.0;
        relaxNuT_ = fc.pimple.relaxNuTilda > 0.0 ? fc.pimple.relaxNuTilda : 1.0;
    }
    {
        // OpenFOAM relTol is a ratio to the initial residual, the same meaning as our
        // relative tolerance; use it when the CLI did not override. For the Final solvers
        // relTol is usually 0 (absolute tolerance); then use the case tolerance (normalised
        // residual) as a floor and 0.1 x the intermediate relTol as the relative target.
        auto interRel = [](bool setFlag, double cli, double caseRel, double fallback) {
            if (setFlag) return cli;
            if (std::isfinite(caseRel) && caseRel > 0.0) return std::min(caseRel, 1.0);
            return fallback;
        };
        auto finalRel = [](bool setFlag, double cli, double caseRel, double caseTol, double inter,
                           double fallback) {
            if (setFlag) return cli;
            if (std::isfinite(caseRel) && caseRel > 0.0) return std::min(caseRel, 1.0);
            double v = 0.1 * inter;
            if (std::isfinite(caseTol) && caseTol > 0.0 && caseTol > v) v = caseTol;
            if (v <= 0.0 || !std::isfinite(v)) v = fallback;
            return std::min(v, 0.1);
        };
        const auto& pp = fc.pimple.pSolver;
        const auto& ppf = fc.pimple.pSolverFinal;
        const auto& uu = fc.pimple.uSolver;
        const auto& uuf = fc.pimple.uSolverFinal;
        const auto& kk = fc.pimple.kSolver;
        const auto& kkf = fc.pimple.kSolverFinal;
        pRelTol_ = interRel(opt.pRelTolSet, opt.pRelTol, pp.relTol, pRelTol_);
        pFinalRelTol_ = finalRel(opt.pFinalRelTolSet, opt.pFinalRelTol, ppf.relTol, ppf.tolerance,
                                 pRelTol_, pFinalRelTol_);
        uRelTol_ = interRel(opt.uRelTolSet, opt.uRelTol, uu.relTol, uRelTol_);
        uFinalRelTol_ = finalRel(opt.uFinalRelTolSet, opt.uFinalRelTol, uuf.relTol, uuf.tolerance,
                                 uRelTol_, uFinalRelTol_);
        turbRelTol_ = interRel(opt.turbRelTolSet, opt.turbRelTol, kk.relTol, turbRelTol_);
        turbFinalRelTol_ = finalRel(opt.turbFinalRelTolSet, opt.turbFinalRelTol, kkf.relTol,
                                    kkf.tolerance, turbRelTol_, turbFinalRelTol_);
        const auto& ee = fc.pimple.epsilonSolver;
        const auto& eef = fc.pimple.epsilonSolverFinal;
        epsRelTol_ = interRel(opt.turbRelTolSet, opt.turbRelTol, ee.relTol, epsRelTol_);
        epsFinalRelTol_ = finalRel(opt.turbFinalRelTolSet, opt.turbFinalRelTol, eef.relTol,
                                   eef.tolerance, epsRelTol_, epsFinalRelTol_);
        const auto& nts = fc.pimple.nuTildaSolver;
        const auto& ntsf = fc.pimple.nuTildaSolverFinal;
        nuTRelTol_ = interRel(opt.turbRelTolSet, opt.turbRelTol, nts.relTol, turbRelTol_);
        nuTFinalRelTol_ = finalRel(opt.turbFinalRelTolSet, opt.turbFinalRelTol, ntsf.relTol,
                                   ntsf.tolerance, nuTRelTol_, nuTFinalRelTol_);
    }
    relaxU_ = static_cast<float>(fc.pimple.relaxU > 0.0 ? fc.pimple.relaxU : 1.0);
    relaxRho_ = fc.pimple.relaxRho > 0.0 ? fc.pimple.relaxRho : 1.0;
    residualControlOn_ = fc.pimple.hasResidualControl;
    rcP_ = fc.pimple.residP; rcU_ = fc.pimple.residU; rcK_ = fc.pimple.residK; rcOmega_ = fc.pimple.residOmega;
    rcEps_ = fc.pimple.residEpsilon;
    rcNuT_ = fc.pimple.residNuTilda;
    rcT_ = fc.pimple.residT;
    pRefCell_ = fc.pimple.pRefCell >= 0 && fc.pimple.pRefCell < nCells_ ? fc.pimple.pRefCell : 0;
    pRefValue_ = static_cast<float>(fc.pimple.pRefValue);

    // schemes
    backward_ = contains(lowerStr(fc.schemes.ddt), "backward") ? 1 : 0;
    limitGradU_ = contains(lowerStr(fc.schemes.gradU), "celllimited");
    {
        const std::string d = lowerStr(fc.schemes.divU);
        if (contains(d, "linearupwind")) convU_ = 2;
        else if (contains(d, "limitedlinearv")) convU_ = 5;
        else if (contains(d, "limitedlinear")) convU_ = 4;
        else if (contains(d, "vanleer")) convU_ = 3;
        else if (contains(d, "minmod")) convU_ = 6;
        else if (contains(d, "superbee")) convU_ = 7;
        else if (contains(d, "vanalbada")) convU_ = 8;
        else if (contains(d, "upwind")) convU_ = 0;
        else convU_ = 1;
        // limitedLinear / limitedLinearV take an optional coefficient k in [0,1] (default 1)
        convK_ = 1.0f;
        if (convU_ == 4 || convU_ == 5) {
            const std::string key = (convU_ == 5) ? "limitedlinearv" : "limitedlinear";
            size_t pos = d.find(key);
            if (pos != std::string::npos) {
                pos += key.size();
                while (pos < d.size() && std::isspace(static_cast<unsigned char>(d[pos]))) ++pos;
                if (pos < d.size()) {
                    try {
                        size_t used = 0;
                        const double v = std::stod(d.substr(pos), &used);
                        if (used > 0) convK_ = static_cast<float>(std::min(std::max(v, 0.0), 1.0));
                    } catch (...) {}
                }
            }
        }
    }
    cK_ = parseScalarConv(fc.schemes.divK);
    cOm_ = parseScalarConv(fc.schemes.divOmega);
    cEps_ = parseScalarConv(fc.schemes.divEpsilon);
    cNuT_ = parseScalarConv(fc.schemes.divNuTilda);
    cT_ = parseScalarConv(fc.schemes.divT);

    // turbulence model
    {
        const std::string m = lowerStr(opt.turbModel);
        if (m == "laminar") model_ = 0;
        else if (m == "komegasst") model_ = 1;
        else if (m == "smagorinsky") model_ = 2;
        else if (m == "wale") model_ = 3;
        else if (m == "kepsilon") model_ = 4;
        else if (m == "spalartallmaras" || m == "spalart-allmaras") model_ = 5;
        else if (m == "case" || m.empty()) {
            const std::string st = lowerStr(fc.turbulence.simulationType);
            const std::string mm = lowerStr(fc.turbulence.model);
            if (st == "les") {
                if (contains(mm, "wale")) model_ = 3;
                else model_ = 2;
                if (!contains(mm, "wale") && !contains(mm, "smagorinsky")) {
                    throw std::runtime_error("unsupported LES model in case: " + fc.turbulence.model);
                }
            } else if ((st == "ras" && contains(mm, "komegasst")) || contains(mm, "komegasst")) {
                model_ = 1;
            } else if ((st == "ras" && contains(mm, "kepsilon")) || contains(mm, "kepsilon")) {
                model_ = 4;
            } else if ((st == "ras" && contains(mm, "spalartallmaras")) || contains(mm, "spalartallmaras")) {
                model_ = 5;
            } else if (st == "laminar" || !fc.turbulence.turbulenceOn || mm.empty()) {
                model_ = 0;
            } else {
                throw std::runtime_error("unsupported turbulence model in case: " + fc.turbulence.model
                                         + " (use --turb laminar|kOmegaSST|kEpsilon|SpalartAllmaras|smagorinsky|wale)");
            }
        } else {
            throw std::runtime_error("unknown --turb value: " + opt.turbModel);
        }
    }
    if (model_ == 1 && (!fc.k.present || !fc.omega.present)) {
        throw std::runtime_error("kOmegaSST requires k and omega fields in the case");
    }
    if (model_ == 4 && (!fc.k.present || !fc.epsilon.present)) {
        throw std::runtime_error("kEpsilon requires k and epsilon fields in the case");
    }
    if (model_ == 5 && !fc.nuTilda.present) {
        throw std::runtime_error("SpalartAllmaras requires the nuTilda field in the case");
    }
    cs_ = static_cast<float>(opt.cs);
    cw_ = static_cast<float>(opt.cw);

    // forces
    force_ = fc.force;
    // volumetric momentum sources (constant/fvOptions; box or cellZone selection)
    sources_ = fc.sources;
    auto zoneCells = [&](const std::string& nm) -> const std::vector<int>* {
        if (nm.empty()) return nullptr;
        for (const auto& z : fc_.mesh.cellZones) if (z.name == nm) return &z.cells;
        return nullptr;
    };
    for (const auto& s : sources_) {
        const std::vector<int>* zc = zoneCells(s.cellZone);
        double vol = 0.0;
        std::vector<int> cells;
        if (zc) {
            for (int c : *zc) if (c >= 0 && c < nCells_) { cells.push_back(c); vol += mg_.cellVolume[c]; }
        } else {
            for (int ii = 0; ii < nCells_; ++ii) {
                const Vec3& c = mg_.cellCentre[ii];
                if (c.x >= s.boxMin.x && c.x <= s.boxMax.x && c.y >= s.boxMin.y && c.y <= s.boxMax.y &&
                    c.z >= s.boxMin.z && c.z <= s.boxMax.z) { cells.push_back(ii); vol += mg_.cellVolume[ii]; }
            }
        }
        if (vol <= 0.0) continue;
        const float d[9] = {static_cast<float>(s.boxMin.x), static_cast<float>(s.boxMin.y), static_cast<float>(s.boxMin.z),
                            static_cast<float>(s.boxMax.x), static_cast<float>(s.boxMax.y), static_cast<float>(s.boxMax.z),
                            static_cast<float>(s.force.x / vol), static_cast<float>(s.force.y / vol), static_cast<float>(s.force.z / vol)};
        const size_t sidx = srcSpec_.size() / 9;
        srcSpec_.insert(srcSpec_.end(), d, d + 9);
        srcSel_.insert(srcSel_.end(), (size_t)nCells_, 0);
        for (int c : cells) srcSel_[sidx * (size_t)nCells_ + c] = 1;
    }
    if (!srcSpec_.empty()) { srcSpecD_.up(srcSpec_); srcSelD_.up(srcSel_); }
    porous_ = fc.porous;
    for (const auto& ps : porous_) {
        const float d[8] = {static_cast<float>(ps.boxMin.x), static_cast<float>(ps.boxMin.y), static_cast<float>(ps.boxMin.z),
                            static_cast<float>(ps.boxMax.x), static_cast<float>(ps.boxMax.y), static_cast<float>(ps.boxMax.z),
                            static_cast<float>(ps.d), static_cast<float>(ps.f)};
        const size_t pidx = porSpec_.size() / 8;
        porSpec_.insert(porSpec_.end(), d, d + 8);
        porSel_.insert(porSel_.end(), (size_t)nCells_, 0);
        const std::vector<int>* zc = zoneCells(ps.cellZone);
        if (zc) {
            for (int c : *zc) if (c >= 0 && c < nCells_) porSel_[pidx * (size_t)nCells_ + (size_t)c] = 1;
        } else {
            for (int ii = 0; ii < nCells_; ++ii) {
                const Vec3& c = mg_.cellCentre[ii];
                if (c.x >= ps.boxMin.x && c.x <= ps.boxMax.x && c.y >= ps.boxMin.y && c.y <= ps.boxMax.y &&
                    c.z >= ps.boxMin.z && c.z <= ps.boxMax.z) porSel_[pidx * (size_t)nCells_ + (size_t)ii] = 1;
            }
        }
    }
    if (!porSpec_.empty()) { porSpecD_.up(porSpec_); porSelD_.up(porSel_); }
    fan_ = fc.fan;
    {
        std::vector<FanSourceSettings> fanActive;
        for (auto& fs : fan_) {
            const double an = std::sqrt(fs.axis.x * fs.axis.x + fs.axis.y * fs.axis.y + fs.axis.z * fs.axis.z);
            if (an > 0.0) { fs.axis.x /= an; fs.axis.y /= an; fs.axis.z /= an; }
            std::vector<int> cells; double vb = 0.0;
            const std::vector<int>* zc = zoneCells(fs.cellZone);
            if (zc) {
                for (int c : *zc) if (c >= 0 && c < nCells_) { cells.push_back(c); vb += mg_.cellVolume[c]; }
            } else {
                for (int ii = 0; ii < nCells_; ++ii) {
                    const Vec3& c = mg_.cellCentre[ii];
                    if (c.x >= fs.boxMin.x && c.x <= fs.boxMax.x && c.y >= fs.boxMin.y && c.y <= fs.boxMax.y &&
                        c.z >= fs.boxMin.z && c.z <= fs.boxMax.z) { cells.push_back(ii); vb += mg_.cellVolume[ii]; }
                }
            }
            if (fs.isJump) {
                // porous jump: thin band thickness h = V_box / area, mapped to an implicit
                // Darcy-Forchheimer porous sink with d' = d/h, f' = f/h.
                if (vb <= 0.0 || fs.area <= 0.0) continue;
                const double h = vb / fs.area;
                const float dd[8] = {static_cast<float>(fs.boxMin.x), static_cast<float>(fs.boxMin.y), static_cast<float>(fs.boxMin.z),
                                     static_cast<float>(fs.boxMax.x), static_cast<float>(fs.boxMax.y), static_cast<float>(fs.boxMax.z),
                                     static_cast<float>(fs.d / h), static_cast<float>(fs.f / h)};
                const size_t pidx = porSpec_.size() / 8;
                porSpec_.insert(porSpec_.end(), dd, dd + 8);
                porSel_.insert(porSel_.end(), (size_t)nCells_, 0);
                for (int c : cells) porSel_[pidx * (size_t)nCells_ + (size_t)c] = 1;
                continue;
            }
            fanActive.push_back(fs);
            fanCells_.push_back(cells); fanVbox_.push_back(vb);
        }
        fan_ = fanActive;
        if (!fan_.empty()) {
            fanSpec_.assign(9 * fan_.size(), 0.0f);
            fanSel_.assign((size_t)fan_.size() * (size_t)nCells_, 0);
            for (size_t k = 0; k < fan_.size(); ++k) {
                float* q = &fanSpec_[9 * k];
                q[0] = static_cast<float>(fan_[k].boxMin.x); q[1] = static_cast<float>(fan_[k].boxMin.y); q[2] = static_cast<float>(fan_[k].boxMin.z);
                q[3] = static_cast<float>(fan_[k].boxMax.x); q[4] = static_cast<float>(fan_[k].boxMax.y); q[5] = static_cast<float>(fan_[k].boxMax.z);
                for (int c : fanCells_[k]) fanSel_[k * (size_t)nCells_ + (size_t)c] = 1;
            }
            fanSpecD_.up(fanSpec_); fanSelD_.up(fanSel_);
            // CSR (fan -> cells + cell volumes in double) and per-fan axes for the
            // device-side projection sum: drops the per-outer 3*nCells D2H download.
            {
                std::vector<int> fanOff(1, 0), fanIdx;
                std::vector<double> fanVol, fanAxes;
                fanAxes.reserve(3 * fan_.size());
                for (size_t k = 0; k < fan_.size(); ++k) {
                    for (int c : fanCells_[k]) { fanIdx.push_back(c); fanVol.push_back(mg_.cellVolume[c]); }
                    fanOff.push_back(static_cast<int>(fanIdx.size()));
                    fanAxes.push_back(fan_[k].axis.x); fanAxes.push_back(fan_[k].axis.y); fanAxes.push_back(fan_[k].axis.z);
                }
                fanOffD_.up(fanOff); fanIdxD_.up(fanIdx);
                fanVolD_.up(fanVol); fanAxesD_.up(fanAxes);
                fanUnD_.alloc(fan_.size(), false);
                fanRhoD_.alloc(fan_.size(), false);
            }
        }
        if (!porSpec_.empty()) { porSpecD_.up(porSpec_); porSelD_.up(porSel_); }
    }
    if (opt.uInf >= 0.0) force_.magUInf = opt.uInf;

    // motion
    motion_.axis[0] = fc.motion.axis.x; motion_.axis[1] = fc.motion.axis.y; motion_.axis[2] = fc.motion.axis.z;
    motion_.origin[0] = fc.motion.origin.x; motion_.origin[1] = fc.motion.origin.y; motion_.origin[2] = fc.motion.origin.z;
    if (opt.hasAxis) { motion_.axis[0] = opt.axis[0]; motion_.axis[1] = opt.axis[1]; motion_.axis[2] = opt.axis[2]; }
    if (opt.hasOrigin) { motion_.origin[0] = opt.origin[0]; motion_.origin[1] = opt.origin[1]; motion_.origin[2] = opt.origin[2]; }
    {
        const double ax = motion_.axis[0], ay = motion_.axis[1], az = motion_.axis[2];
        const double al = std::sqrt(ax * ax + ay * ay + az * az);
        if (!(al > 1e-12)) throw std::runtime_error("motion axis is zero");
        motion_.axis[0] /= al; motion_.axis[1] /= al; motion_.axis[2] /= al;
    }
    // far-field magnitude (for generated motion and force normalisation)
    double uBase = 0.0;
    if (force_.magUInf > 0.0) uBase = force_.magUInf;
    if (opt.uInf >= 0.0) uBase = opt.uInf;
    if (uBase <= 0.0) {
        // fall back: maximum freestreamValue magnitude in 0/U, else 1
        double best = 0.0;
        for (const auto& ud : fc.U.bc) {
            for (size_t i = 0; i + 2 < ud.freestreamValue.size(); i += 3) {
                const double vx = ud.freestreamValue[i], vy = ud.freestreamValue[i + 1], vz = ud.freestreamValue[i + 2];
                best = std::max(best, std::sqrt(vx * vx + vy * vy + vz * vz));
            }
        }
        uBase = best > 0.0 ? best : 1.0;
    }
    magUInf_ = uBase;
    chord_ = opt.chord > 0.0 ? opt.chord : (force_.lRef > 0.0 ? force_.lRef : 1.0);

    motion_.mode = 0;
    if (opt.motionMode == 1) {
        motion_.enabled = false;
    } else if (opt.motionMode == 0) {
        motion_.enabled = fc.motion.enabled;
        translationalMotion_ = fc.motion.translational;
        transVel_[0] = fc.motion.translationVel.x; transVel_[1] = fc.motion.translationVel.y; transVel_[2] = fc.motion.translationVel.z;
        deformMotion_ = fc.motion.deformation;
        deformAmp_ = fc.motion.deformAmp; deformOmega_ = fc.motion.deformOmega; deformDir_ = fc.motion.deformDir;
        inverseDistanceMotion_ = fc.motion.inverseDistance;
        idTimes_ = fc.motion.idTimes; idVals_ = fc.motion.idVals;
        dispLaplaceMotion_ = fc.motion.displacementLaplacian;
        if (dispLaplaceMotion_) {
            deformMesh_ = fc.mesh;
            deformBasePoints_ = fc.mesh.points;
            const auto& mm = fc.mesh;
            dlBcKind_.assign(static_cast<size_t>(nFaces_ - nInt_), 0);
            std::vector<int> moveIds;
            for (const auto& mn : fc.motion.idMovingPatches) {
                int pid = -1;
                for (size_t pi = 0; pi < mm.patches.size(); ++pi)
                    if (mm.patches[pi].name == mn) { pid = static_cast<int>(pi); break; }
                if (pid < 0) throw std::runtime_error("displacementLaplacian: moving patch '" + mn + "' not found");
                moveIds.push_back(pid);
            }
            dlBfTab_.assign(static_cast<size_t>(nFaces_ - nInt_), -1);
            for (size_t pi = 0; pi < mm.patches.size(); ++pi) {
                int tidx = -1;
                for (size_t ti = 0; ti < fc.motion.dlPatchTableNames.size(); ++ti)
                    if (fc.motion.dlPatchTableNames[ti] == mm.patches[pi].name) tidx = static_cast<int>(ti);
                if (tidx < 0) continue;
                const auto& P = mm.patches[pi];
                for (int f = P.startFace; f < P.startFace + P.nFaces; ++f)
                    dlBfTab_[static_cast<size_t>(f - nInt_)] = tidx;
            }
            std::vector<std::string> freeNames = fc.motion.dlFreePatches;
            for (size_t pi = 0; pi < mm.patches.size(); ++pi) {
                const auto& P = mm.patches[pi];
                bool isMove = false;
                for (int idp : moveIds) if (idp == static_cast<int>(pi)) isMove = true;
                bool isFree = false;
                for (const auto& fn : freeNames) if (fn == P.name) isFree = true;
                const bool isEmpty = (lowerStr(P.type) == "empty");
                for (int f = P.startFace; f < P.startFace + P.nFaces; ++f) {
                    const int bf = f - nInt_;
                    dlBcKind_[static_cast<size_t>(bf)] = isMove ? 2 : (isEmpty ? 0 : (isFree ? 3 : 1));
                }
            }
            dlVf_.assign(static_cast<size_t>(nFaces_ - nInt_), 0.0f);
            dlRef_.assign(static_cast<size_t>(nFaces_ - nInt_), 0.0f);
            for (size_t bf = 0; bf < dlBcKind_.size(); ++bf)
                dlVf_[bf] = (dlBcKind_[bf] == 0 || dlBcKind_[bf] == 3) ? 0.0f : 1.0f;   // empty & free -> Neumann
            dlVfD_.up(dlVf_);
            dlRefD_.up(dlRef_);
            dispTmp_.alloc(static_cast<size_t>(nCells_), true);
            dlsDisp_.assign(static_cast<size_t>(3 * nCells_), 0.0);
            disp3D_.alloc(static_cast<size_t>(3 * nCells_), true);
            {
                std::vector<int> fs(static_cast<size_t>(nFaces_) + 1, 0), fv;
                for (int f = 0; f < nFaces_; ++f) {
                    for (int j = mm.faceStart[static_cast<size_t>(f)]; j < mm.faceStart[static_cast<size_t>(f) + 1]; ++j)
                        fv.push_back(mm.faceVerts[static_cast<size_t>(j)]);
                    fs[static_cast<size_t>(f + 1)] = static_cast<int>(fv.size());
                }
                dlaFS_.up(fs);
                dlaFV_.up(fv);
                const size_t npts = deformBasePoints_.size();
                std::vector<float> bx(npts), by(npts), bz(npts);
                for (size_t i = 0; i < npts; ++i) {
                    bx[i] = static_cast<float>(deformBasePoints_[i].x);
                    by[i] = static_cast<float>(deformBasePoints_[i].y);
                    bz[i] = static_cast<float>(deformBasePoints_[i].z);
                }
                dlaBaseX_.up(bx); dlaBaseY_.up(by); dlaBaseZ_.up(bz);
                dlaAccX_.alloc(npts, true); dlaAccY_.alloc(npts, true); dlaAccZ_.alloc(npts, true);
                dlaCnt_.alloc(npts, true);
                dlaPosX_.alloc(npts, true); dlaPosY_.alloc(npts, true); dlaPosZ_.alloc(npts, true);
            }
        }
        if (deformMotion_) { deformMesh_ = fc.mesh; deformBasePoints_ = fc.mesh.points; }
        if (inverseDistanceMotion_) {
            deformMesh_ = fc.mesh;
            deformBasePoints_ = fc.mesh.points;
            const auto& mm = fc.mesh;
            const size_t npts = deformBasePoints_.size();
            idPointKind_.assign(npts, 0);
            for (const auto& mn : fc.motion.idMovingPatches) {
                int pid = -1;
                for (size_t pi = 0; pi < mm.patches.size(); ++pi)
                    if (mm.patches[pi].name == mn) { pid = static_cast<int>(pi); break; }
                if (pid < 0) throw std::runtime_error("inverseDistance: moving patch '" + mn + "' not found");
                idMovingPatchIds_.push_back(pid);
            }
            for (size_t pi = 0; pi < mm.patches.size(); ++pi) {
                const auto& P = mm.patches[pi];
                bool isMove = false;
                for (int idp : idMovingPatchIds_) if (idp == static_cast<int>(pi)) isMove = true;
                const bool isFixedBoundary = !isMove && (lowerStr(P.type) != "empty");
                for (int f = P.startFace; f < P.startFace + P.nFaces; ++f) {
                    if (isMove) idMoveFaces_.push_back(f);
                    for (int j = mm.faceStart[f]; j < mm.faceStart[f + 1]; ++j) {
                        const int v = mm.faceVerts[j];
                        if (isMove) idPointKind_[static_cast<size_t>(v)] = 1;
                        else if (isFixedBoundary && idPointKind_[static_cast<size_t>(v)] == 0) idPointKind_[static_cast<size_t>(v)] = 2;
                    }
                }
            }
            for (int f : idMoveFaces_) {
                Vec3 c{0, 0, 0};
                const int s0 = mm.faceStart[f], e0 = mm.faceStart[f + 1];
                for (int j = s0; j < e0; ++j) c = c + deformBasePoints_[mm.faceVerts[j]];
                idMoveCentres_.push_back(c * (1.0 / (e0 - s0)));
            }
            const size_t nmv = idMoveFaces_.size();
            idWeights_.assign(npts * nmv, 0.0);
            for (size_t ip = 0; ip < npts; ++ip) {
                if (idPointKind_[ip] != 0 || nmv == 0) continue;
                double sum = 0.0;
                for (size_t kf = 0; kf < nmv; ++kf) {
                    const Vec3 dvp = deformBasePoints_[ip] - idMoveCentres_[kf];
                    const double d2 = dvp.x * dvp.x + dvp.y * dvp.y + dvp.z * dvp.z;
                    const double w = 1.0 / std::max(d2, 1e-30);
                    idWeights_[ip * nmv + kf] = w;
                    sum += w;
                }
                if (sum > 0.0) for (size_t kf = 0; kf < nmv; ++kf) idWeights_[ip * nmv + kf] /= sum;
            }
        }
        if ((deformMotion_ || inverseDistanceMotion_ || dispLaplaceMotion_) && (!fc.mesh.faceRotAngle.empty() || !fc.mesh.amiRowPtr.empty()))
            throw std::runtime_error("deformation motion is not supported together with rotational cyclic or cyclicAMI");
        if ((deformMotion_ || inverseDistanceMotion_ || dispLaplaceMotion_) && !fc.mesh.faceShift.empty())
            throw std::runtime_error("deformation motion is not supported together with translational cyclic (faceShift)");
        if (deformMotion_ || inverseDistanceMotion_ || dispLaplaceMotion_) {
            for (const auto& pd2 : fc.mesh.patches) { (void)pd2; }
            for (size_t pi2 = 0; pi2 < fc_.U.bc.size(); ++pi2)
                if (lowerStr(fc_.U.bc[pi2].type) == "flowrateinletvelocity")
                    throw std::runtime_error("flowRateInletVelocity together with mesh deformation is not supported (static patch area)");
        }
        if (deformMotion_) {
            if (!(std::fabs(fc.motion.deformAmp) < 0.95))
                throw std::runtime_error("deformation amplitude too large: |amplitude| must be < 0.95");
            const Vec3 dd = fc.motion.deformDir;
            if (dd.x * dd.x + dd.y * dd.y + dd.z * dd.z <= 0.0)
                throw std::runtime_error("deformation direction must be non-zero");
        }
        motion_.mode = 0;
        motion_.hasTable = fc.motion.hasOmegaTable && !fc.motion.omegaTable.empty();
        motion_.table = fc.motion.omegaTable;
        motion_.omegaConst = fc.motion.hasConstantOmega ? fc.motion.constantOmega : 0.0;
    } else if (opt.motionMode == 2) {
        if (!(opt.kReduced >= 0.0) || !(magUInf_ > 0.0) || !(chord_ > 0.0))
            throw std::runtime_error("ramp motion requires --k, U and chord > 0");
        motion_.enabled = true;
        motion_.mode = 2;
        motion_.alphaStart = opt.alphaStartDeg * kPi / 180.0;
        motion_.alphaEnd = opt.alphaEndDeg * kPi / 180.0;
        double wp = 2.0 * opt.kReduced * magUInf_ / chord_;
        if (motion_.alphaEnd < motion_.alphaStart) wp = -wp;
        motion_.omegaPitch = wp;
        motion_.tRamp = std::abs(wp) > 1e-30 ? (motion_.alphaEnd - motion_.alphaStart) / wp : 0.0;
    } else if (opt.motionMode == 3) {
        if (!((opt.kReduced >= 0.0) || (opt.kOmega >= 0.0)) || !(magUInf_ > 0.0) ||
            !(chord_ > 0.0) || !(opt.alphaAmpDeg > 0.0))
            throw std::runtime_error("sine motion requires --k (or --k-omega), --u, --chord and --alpha-amp > 0");
        motion_.enabled = true;
        motion_.mode = 3;
        motion_.alphaMean = opt.alphaMeanDeg * kPi / 180.0;
        motion_.alphaAmp = opt.alphaAmpDeg * kPi / 180.0;
        if (opt.kOmega >= 0.0) {
            // Leishman reduced frequency: omega_f = 2*k_omega*U/c
            motion_.omegaFreq = 2.0 * opt.kOmega * magUInf_ / chord_;
            kPeakUsed_ = opt.kOmega * motion_.alphaAmp;
        } else {
            motion_.omegaFreq = 2.0 * opt.kReduced * magUInf_ / (chord_ * motion_.alphaAmp);
            kPeakUsed_ = opt.kReduced;
        }
    } else if (opt.motionMode == 4) {
        motion_.enabled = true;
        motion_.mode = 4;
        motion_.omegaConst = opt.omega;
    } else {
        throw std::runtime_error("unknown motion mode");
    }
    if (kPeakUsed_ < 0.0) kPeakUsed_ = opt.kReduced;
    // If the case has no motion dict but a motion mode was requested, keep default axis/origin.
    if (opt.motionMode != 0 && !fc.motion.enabled) {
        if (!opt.hasAxis) { motion_.axis[0] = 0; motion_.axis[1] = 1; motion_.axis[2] = 0; }
    }

    // pressure singularity: no fixedValue / freestreamPressure anywhere
    {
        bool hasDirichlet = false;
        for (int t : buildBcHost(fc, nInt_, nFaces_, model_).typeP) {
            if (t == BCP_FIXED || t == BCP_FREESTREAM) { hasDirichlet = true; break; }
        }
        pSingular_ = !hasDirichlet;
    }

    if (!opt_.quiet) {
        std::printf("fvmcfd: cells=%d faces=%d internal=%d boundary=%d | nu=%.6g rho=%.6g | model=%s | motion=%s\n",
                    nCells_, nFaces_, nInt_, nBF_, nu_, rho_,
                    turbModelName(model_),
                    motion_.enabled ? (motion_.mode == 0 ? "table/const" : (motion_.mode == 2 ? "ramp" : (motion_.mode == 3 ? "sine" : "constant"))) : "none");
        std::printf("fvmcfd: dt=%.6g steps=%lld t0=%.6g nOuter=%d nCorrectors=%d pSingular=%d\n",
                    dt_, steps_, startTime_, nOuter_, nCorrectors_, pSingular_ ? 1 : 0);
    }
}

Simulation::~Simulation() = default;

GpuGeom Simulation::buildGeomView() const
{
    GpuGeom g;
    g.nCells = nCells_; g.nFaces = nFaces_; g.nIntFaces = nInt_; g.nBFaces = nBF_;
    g.owner = owner_.p; g.neighbour = neighbour_.p; g.cfStart = cfStart_.p; g.cfFaces = cfFaces_.p;
    g.Sfx = sfx_.p; g.Sfy = sfy_.p; g.Sfz = sfz_.p; g.magSf = magSf_.p;
    g.Cfx = cfx_.p; g.Cfy = cfy_.p; g.Cfz = cfz_.p;
    g.delta = delta_.p; g.Kx = kx_.p; g.Ky = ky_.p; g.Kz = kz_.p; g.w = w_.p; g.mask = mask_.p;
    g.Cx = cx_.p; g.Cy = cy_.p; g.Cz = cz_.p; g.V = V_.p; g.wallDist = wallDist_.p;
    g.phiG = phiG_.p; g.ugx = ugx_.p; g.ugy = ugy_.p; g.ugz = ugz_.p;
    g.faceShiftX = fshx_.p; g.faceShiftY = fshy_.p; g.faceShiftZ = fshz_.p;
    if (haveFaceRot_) {
        g.faceRotAxX = frax_.p; g.faceRotAxY = fray_.p; g.faceRotAxZ = fraz_.p;
        g.faceRotCx = frcx_.p; g.faceRotCy = frcy_.p; g.faceRotCz = frcz_.p;
        g.faceRotAngle = frang_.p;
    }
    return g;
}

GpuU Simulation::gpuU()
{
    GpuU u;
    u.x = Ux_.p; u.y = Uy_.p; u.z = Uz_.p;
    u.oldx = Uox_.p; u.oldy = Uoy_.p; u.oldz = Uoz_.p;
    u.old2x = Uo2x_.p; u.old2y = Uo2y_.p; u.old2z = Uo2z_.p;
    u.bx = Ubx_.p; u.by = Uby_.p; u.bz = Ubz_.p;
    u.vf = vfU_.p; u.refx = rfx_.p; u.refy = rfy_.p; u.refz = rfz_.p;
    return u;
}

GpuS Simulation::gpuS(const DBuf<float>& f, const DBuf<float>& old, const DBuf<float>& old2,
                      const DBuf<float>& face, const DBuf<float>& vf, const DBuf<float>& ref)
{
    GpuS s;
    s.f = f.p; s.old = old.p; s.old2 = old2.p; s.face = face.p; s.vf = vf.p; s.ref = ref.p;
    return s;
}

void Simulation::setupMeshAndFields(const BcHost& bc)
{
    const PolyMesh& m = fc_.mesh;
    const MeshGeom& mg = mg_;

    // topology
    owner_.up(m.owner);
    neighbour_.up(m.neighbour);
    cfStart_.up(mg.cfStart);
    cfFaces_.up(mg.cfFaces);

    // geometry copies; zero the coefficients of empty-patch faces
    MeshGeom g = mg;
    std::vector<float> mask(nFaces_, 1.0f);
    for (const auto& P : m.patches) {
        if (lowerStr(P.type) != "empty") continue;
        for (int f = P.startFace; f < P.startFace + P.nFaces; ++f) {
            mask[f] = 0.0f;
            g.delta[f] = 0.0;
            g.nonOrth[f] = Vec3{};
        }
    }
    // LES delta: 2D-aware (sqrt of in-plane cell area when the mesh has empty patches).
    // This matches OpenFOAM's cubeRootVolDelta, which for nD == 2 uses sqrt(V/thickness)
    // (V/thickness = in-plane cell area) and for nD == 3 uses cbrt(V).
    std::vector<double> lesDelta(nCells_, 0.0);
    for (const auto& P : m.patches) {
        if (lowerStr(P.type) != "empty") continue;
        for (int f = P.startFace; f < P.startFace + P.nFaces; ++f) {
            const int c = m.owner[f];
            lesDelta[c] = std::max(lesDelta[c], std::sqrt(g.magSf[f]));
        }
    }
    for (int c = 0; c < nCells_; ++c) {
        if (lesDelta[c] <= 0.0) lesDelta[c] = std::cbrt(g.cellVolume[c]);
    }

    std::vector<double> t;    auto d3 = [](const std::vector<Vec3>& v, int comp) {
        std::vector<double> o(v.size());
        for (size_t i = 0; i < v.size(); ++i) o[i] = comp == 0 ? v[i].x : (comp == 1 ? v[i].y : v[i].z);
        return o;
    };
    upD(cfx0_, d3(g.faceCentre, 0)); upD(cfy0_, d3(g.faceCentre, 1)); upD(cfz0_, d3(g.faceCentre, 2));
    upD(sfx0_, d3(g.faceArea, 0)); upD(sfy0_, d3(g.faceArea, 1)); upD(sfz0_, d3(g.faceArea, 2));
    upD(kx0_, d3(g.nonOrth, 0)); upD(ky0_, d3(g.nonOrth, 1)); upD(kz0_, d3(g.nonOrth, 2));
    upD(cx0_, d3(g.cellCentre, 0)); upD(cy0_, d3(g.cellCentre, 1)); upD(cz0_, d3(g.cellCentre, 2));
    // current geometry = base
    upD(cfx_, d3(g.faceCentre, 0)); upD(cfy_, d3(g.faceCentre, 1)); upD(cfz_, d3(g.faceCentre, 2));
    {
        std::vector<double> shx(nFaces_, 0.0), shy(nFaces_, 0.0), shz(nFaces_, 0.0);
        if (fc_.mesh.faceShift.size() == static_cast<size_t>(nFaces_)) {
            for (int f = 0; f < nFaces_; ++f) {
                shx[f] = fc_.mesh.faceShift[f].x; shy[f] = fc_.mesh.faceShift[f].y; shz[f] = fc_.mesh.faceShift[f].z;
            }
        }
        upD(fshx_, shx); upD(fshy_, shy); upD(fshz_, shz);
    }
    if (!fc_.mesh.faceRotAngle.empty() && fc_.mesh.faceRotAngle.size() != static_cast<size_t>(nFaces_))
        throw std::runtime_error("faceRot descriptor count does not match nFaces");
    if (fc_.mesh.faceRotAngle.size() == static_cast<size_t>(nFaces_)) {
        std::vector<double> ax(nFaces_, 0.0), ay(nFaces_, 0.0), az(nFaces_, 0.0);
        std::vector<double> cxq(nFaces_, 0.0), cyq(nFaces_, 0.0), czq(nFaces_, 0.0), an(nFaces_, 0.0);
        bool any = false;
        for (int f = 0; f < nFaces_; ++f) {
            const double ang = fc_.mesh.faceRotAngle[f];
            an[f] = ang;
            if (ang != 0.0) {
                any = true;
                const Vec3& A = fc_.mesh.faceRotAxis[f];
                const Vec3& C = fc_.mesh.faceRotCentre[f];
                ax[f] = A.x; ay[f] = A.y; az[f] = A.z;
                cxq[f] = C.x; cyq[f] = C.y; czq[f] = C.z;
            }
        }
        haveFaceRot_ = any;
        if (any) {
            upD(frax_, ax); upD(fray_, ay); upD(fraz_, az);
            upD(frcx_, cxq); upD(frcy_, cyq); upD(frcz_, czq); upD(frang_, an);
        }
    }
    upD(sfx_, d3(g.faceArea, 0)); upD(sfy_, d3(g.faceArea, 1)); upD(sfz_, d3(g.faceArea, 2));
    {
        const bool zno = std::getenv("FVMCFD_ZERO_NONORTH") != nullptr;
        std::vector<double> z(static_cast<size_t>(nFaces_), 0.0);
        upD(kx_, zno ? z : d3(g.nonOrth, 0)); upD(ky_, zno ? z : d3(g.nonOrth, 1)); upD(kz_, zno ? z : d3(g.nonOrth, 2));
        upD(kx0_, zno ? z : d3(g.nonOrth, 0)); upD(ky0_, zno ? z : d3(g.nonOrth, 1)); upD(kz0_, zno ? z : d3(g.nonOrth, 2));
    }
    upD(cx_, d3(g.cellCentre, 0)); upD(cy_, d3(g.cellCentre, 1)); upD(cz_, d3(g.cellCentre, 2));

    upD(magSf_, g.magSf); upD(delta_, g.delta); upD(w_, g.weight); upD(V_, g.cellVolume);
    amiOn_ = !fc_.mesh.amiRowPtr.empty();
    if (amiOn_) {
        for (int bf = 0; bf < nBF_; ++bf) {
            const int f = nInt_ + bf;
            if (f + 1 < static_cast<int>(fc_.mesh.amiRowPtr.size()) &&
                fc_.mesh.amiRowPtr[static_cast<size_t>(f + 1)] > fc_.mesh.amiRowPtr[static_cast<size_t>(f)])
                amiBfs_.push_back(bf);
        }
        for (size_t i = 0; i < fc_.mesh.patches.size(); ++i) {
            const auto& pi = fc_.mesh.patches[i];
            if (pi.type != "cyclicAMI" || pi.neighbourPatch.empty()) continue;
            for (size_t j = i + 1; j < fc_.mesh.patches.size(); ++j) {
                if (fc_.mesh.patches[j].name == pi.neighbourPatch &&
                    fc_.mesh.patches[j].type == "cyclicAMI")
                    amiPatchPairs_.emplace_back(static_cast<int>(i), static_cast<int>(j));
            }
        }        amiDP_.assign(static_cast<size_t>(nFaces_), 0.0f);
        amiDQ_.assign(static_cast<size_t>(nFaces_), 0.0f);
        for (int bf : amiBfs_) {
            const int f = nInt_ + bf;
            const Vec3& cf = g.faceCentre[static_cast<size_t>(f)];
            const double dP = mag(cf - g.cellCentre[static_cast<size_t>(fc_.mesh.owner[static_cast<size_t>(f)])]);
            const int b = fc_.mesh.amiRowPtr[static_cast<size_t>(f)];
            const int e = fc_.mesh.amiRowPtr[static_cast<size_t>(f + 1)];
            double dq = 0.0, ws = 0.0;
            for (int k = b; k < e; ++k) {
                const int tf = fc_.mesh.amiCol[static_cast<size_t>(k)];
                const double w = static_cast<double>(fc_.mesh.amiW[static_cast<size_t>(k)]);
                dq += w * mag(cf - g.cellCentre[static_cast<size_t>(fc_.mesh.owner[static_cast<size_t>(tf)])]);
                ws += w;
            }
            amiDP_[static_cast<size_t>(f)] = static_cast<float>(std::max(dP, 1e-30));
            amiDQ_[static_cast<size_t>(f)] = static_cast<float>(std::max(ws > 0.0 ? dq / ws : dP, 1e-30));
        }
        {
            std::vector<double> wv(fc_.mesh.amiW.begin(), fc_.mesh.amiW.end());
            upD(amiWD_, wv);
            std::vector<int> rp(fc_.mesh.amiRowPtr.begin(), fc_.mesh.amiRowPtr.end());
            amiRowPtrD_.up(rp);
            amiColD_.up(fc_.mesh.amiCol);
            std::vector<double> dv(amiDP_.begin(), amiDP_.end()), dqv(amiDQ_.begin(), amiDQ_.end());
            upD(amiDPD_, dv); upD(amiDQD_, dqv);
            std::vector<double> rax(nFaces_, 0.0), ray(nFaces_, 0.0), raz(nFaces_, 0.0), rang(nFaces_, 0.0);
            for (int f = 0; f < nFaces_; ++f) {
                if (!fc_.mesh.amiRotAxis.empty()) { rax[f] = fc_.mesh.amiRotAxis[f].x; ray[f] = fc_.mesh.amiRotAxis[f].y; raz[f] = fc_.mesh.amiRotAxis[f].z; }
                if (!fc_.mesh.amiRotAngle.empty()) rang[f] = fc_.mesh.amiRotAngle[f];
            }
            upD(amiRotAxD_, rax); upD(amirotAxYD_, ray); upD(amirotAxZD_, raz); upD(amiRotAngD_, rang);
        }
    }
    upD(wallDist_, g.wallDistance); upD(lesDelta_, lesDelta);
    mask_.up(mask);
    phiG_.alloc(nFaces_, true); ugx_.alloc(nBF_, true); ugy_.alloc(nBF_, true); ugz_.alloc(nBF_, true);

    // ---- fields ----
    auto split3 = [&](const std::vector<double>& v, std::vector<float>& x, std::vector<float>& y,
                      std::vector<float>& z) {
        if (v.size() != static_cast<size_t>(3 * nCells_)) throw std::runtime_error("U internal size mismatch");
        x.resize(nCells_); y.resize(nCells_); z.resize(nCells_);
        for (int i = 0; i < nCells_; ++i) {
            x[i] = static_cast<float>(v[3 * i]); y[i] = static_cast<float>(v[3 * i + 1]); z[i] = static_cast<float>(v[3 * i + 2]);
        }
    };
    std::vector<float> ux, uy, uz, pp(nCells_);
    split3(fc_.U.internal, ux, uy, uz);
    if (fc_.p.internal.size() != static_cast<size_t>(nCells_)) throw std::runtime_error("p internal size mismatch");
    for (int i = 0; i < nCells_; ++i) pp[i] = static_cast<float>(fc_.p.internal[i]);
    if (opt_.uniformInit) {
        const float u0 = static_cast<float>(magUInf_);
        for (int i = 0; i < nCells_; ++i) { ux[i] = u0; uy[i] = 0.0f; uz[i] = 0.0f; pp[i] = 0.0f; }
    }
    Ux_.up(ux); Uy_.up(uy); Uz_.up(uz);
    Uox_.up(ux); Uoy_.up(uy); Uoz_.up(uz);
    Uo2x_.up(ux); Uo2y_.up(uy); Uo2z_.up(uz);
    p_.up(pp);
    Ubx_.up(bc.ubx); Uby_.up(bc.uby); Ubz_.up(bc.ubz);
    inUx_.up(bc.inUx); inUy_.up(bc.inUy); inUz_.up(bc.inUz);
    pb_.up(bc.pb); inP_.up(bc.inP);
    vfU_.alloc(nBF_, true); rfx_.alloc(nBF_, true); rfy_.alloc(nBF_, true); rfz_.alloc(nBF_, true);
    vfP_.alloc(nBF_, true); refP_.alloc(nBF_, true);

    bcU_.up(bc.typeU); bcP_.up(bc.typeP);
    bcK_.up(bc.typeK); bcOm_.up(bc.typeOm); bcEps_.up(bc.typeEps); bcNut_.up(bc.typeNut); forceMask_.up(bc.forceMask);
    ksB_.up(bc.ksB); csB_.up(bc.csB);
    bcT_.up(bc.typeT);
    bcNuT_.up(bc.typeNuT);

    if (model_ == 1 || model_ == 4) {
        const FieldData& second = (model_ == 1) ? fc_.omega : fc_.epsilon;
        if (fc_.k.internal.size() != static_cast<size_t>(nCells_) || second.internal.size() != static_cast<size_t>(nCells_))
            throw std::runtime_error(model_ == 1 ? "k/omega internal size mismatch" : "k/epsilon internal size mismatch");
        std::vector<float> kk(nCells_), oo(nCells_), nn(nCells_, 0.0f);
        for (int i = 0; i < nCells_; ++i) {
            kk[i] = static_cast<float>(fc_.k.internal[i]);
            oo[i] = static_cast<float>(second.internal[i]);
            if (fc_.nut.present && fc_.nut.internal.size() == static_cast<size_t>(nCells_))
                nn[i] = static_cast<float>(fc_.nut.internal[i]);
        }
        k_.up(kk); ko_.up(kk); ko2_.up(kk);
        if (model_ == 1) { om_.up(oo); omo_.up(oo); omo2_.up(oo); }
        else { eps_.up(oo); epso_.up(oo); epso2_.up(oo); }
        nut_.up(nn); nut2_.up(nn);
        kb_.up(bc.kb); inK_.up(bc.inK); vfK_.alloc(nBF_, true); refK_.alloc(nBF_, true);
        if (model_ == 1) { omb_.up(bc.omb); inOm_.up(bc.inOm); vfOm_.alloc(nBF_, true); refOm_.alloc(nBF_, true); }
        else { epsb_.up(bc.epsb); inEps_.up(bc.inEps); vfEps_.alloc(nBF_, true); refEps_.alloc(nBF_, true); }
    } else if (model_ == 5) {
        if (fc_.nuTilda.internal.size() != static_cast<size_t>(nCells_))
            throw std::runtime_error("nuTilda internal size mismatch");
        std::vector<float> tt(nCells_), nn(nCells_, 0.0f);
        for (int i = 0; i < nCells_; ++i) {
            tt[i] = static_cast<float>(fc_.nuTilda.internal[i]);
            if (fc_.nut.present && fc_.nut.internal.size() == static_cast<size_t>(nCells_))
                nn[i] = static_cast<float>(fc_.nut.internal[i]);
        }
        nuT_.up(tt); nuTo_.up(tt); nuTo2_.up(tt);
        nuTb_.up(bc.nuTb); inNuT_.up(bc.inNuT); vfNuT_.alloc(nBF_, true); refNuT_.alloc(nBF_, true);
        nut_.up(nn); nut2_.up(nn);
        k_.alloc(nCells_, true);   // zero filler for the shared nut-boundary kernel (unused by BCN_WALL)
    } else {
        k_.alloc(nCells_, true); ko_.alloc(nCells_, true); ko2_.alloc(nCells_, true);
        om_.alloc(nCells_, true); omo_.alloc(nCells_, true); omo2_.alloc(nCells_, true);
        eps_.alloc(nCells_, true); epso_.alloc(nCells_, true); epso2_.alloc(nCells_, true);
        nut_.alloc(nCells_, true); nut2_.alloc(nCells_, true);
        kb_.alloc(nBF_, true); inK_.alloc(nBF_, true); vfK_.alloc(nBF_, true); refK_.alloc(nBF_, true);
        omb_.alloc(nBF_, true); inOm_.alloc(nBF_, true); vfOm_.alloc(nBF_, true); refOm_.alloc(nBF_, true);
        epsb_.alloc(nBF_, true); inEps_.alloc(nBF_, true); vfEps_.alloc(nBF_, true); refEps_.alloc(nBF_, true);
    }
    nutB_.alloc(nBF_, true);
    haveT_ = fc_.T.present;
    if (haveT_) {
        if (fc_.T.internal.size() != static_cast<size_t>(nCells_)) throw std::runtime_error("T internal size mismatch");
        std::vector<float> tt(nCells_);
        for (int i = 0; i < nCells_; ++i) tt[i] = static_cast<float>(fc_.T.internal[i]);
        T_.up(tt); To_.up(tt); To2_.up(tt);
        Tb_.up(bc.tb); inT_.up(bc.inT); vfT_.alloc(nBF_, true); refT_.alloc(nBF_, true);
        gT_.alloc(3ULL * nCells_, true);
        alphaCell_.alloc(nCells_, true); alphaB_.alloc(nBF_, true);
        srcT_.alloc(nCells_, true); sinkT_.alloc(nCells_, true);
        launch_fill(alphaCell_.p, static_cast<float>(fc_.alphaT), nCells_);
        launch_fill(alphaB_.p, static_cast<float>(fc_.alphaT), nBF_);
    }
    if (fc_.haveThermo) rhoThermo_.alloc(nCells_, true);
    comp_ = fc_.haveThermo && haveT_;
    // comp_ transient + deforming mesh: allowed; the ALE volume-change source (volSrc) is
    // used for the pressure equation (unscaled by rho; exact for the near-constant rho used
    // in the small-deformation test).
    transonic_ = comp_ && fc_.pimple.transonic;
    if (comp_) { muEff_.alloc(nCells_, true); muB_.alloc(nBF_, true); rAUeff_.alloc(nCells_, true); rhof_.alloc(nFaces_, true); rhoOld_.alloc(nCells_, true); pSrc_.alloc(nCells_, true); pOld_.alloc(nCells_, true); pWorkSrc_.alloc(nCells_, true); phiVol_.alloc(nFaces_, true); }

    gU_.alloc(9ULL * nCells_, true); gP_.alloc(3ULL * nCells_, true);
    gK_.alloc(3ULL * nCells_, true); gOm_.alloc(3ULL * nCells_, true); gEps_.alloc(3ULL * nCells_, true);
    gNuT_.alloc(3ULL * nCells_, true);

    gbyNu_.alloc(nCells_, true);
    f23_.alloc(nCells_, true); sqrtS2_.alloc(nCells_, true); divU_.alloc(nCells_, true);
    pk_.alloc(nCells_, true); gamma_.alloc(nCells_, true); beta_.alloc(nCells_, true);
    alphaK_.alloc(nCells_, true); alphaOmega_.alloc(nCells_, true);
    pom_.alloc(nCells_, true); bso_.alloc(nCells_, true); bo_.alloc(nCells_, true);
    crossDiff_.alloc(nCells_, true);
    srcK_.alloc(nCells_, true); sinkK_.alloc(nCells_, true);
    srcOm_.alloc(nCells_, true); sinkOm_.alloc(nCells_, true);
    srcEps_.alloc(nCells_, true); sinkEps_.alloc(nCells_, true);
    srcNuT_.alloc(nCells_, true); sinkNuT_.alloc(nCells_, true);
    diffCell_.alloc(nCells_, true); nuEff_.alloc(nCells_, true);

    mDiag_.alloc(nCells_, true); mUpper_.alloc(nInt_, true); mLower_.alloc(nInt_, true);
    mRhsX_.alloc(nCells_, true); mRhsY_.alloc(nCells_, true); mRhsZ_.alloc(nCells_, true);
    srhsX_.alloc(nCells_, true); srhsY_.alloc(nCells_, true); srhsZ_.alloc(nCells_, true);
    divTmp_.alloc(nCells_, true);
    pDiag_.alloc(nCells_, true); pUpper_.alloc(nInt_, true); pLower_.alloc(nInt_, true); pRhs_.alloc(nCells_, true);
    scDiag_.alloc(nCells_, true); scUpper_.alloc(nInt_, true); scLower_.alloc(nInt_, true); scRhs_.alloc(nCells_, true);
    Hx_.alloc(nCells_, true); Hy_.alloc(nCells_, true); Hz_.alloc(nCells_, true); rAU_.alloc(nCells_, true);
    phi_.alloc(nFaces_, true); phiHbyA_.alloc(nFaces_, true);
    phiOld_.alloc(nFaces_, true); phiGoldOld_.alloc(nFaces_, true);
    pcorr_.alloc(nCells_, true); pcorrVf_.alloc(nBF_, true); pcorrZero_.alloc(nBF_, true);
    pOldRelax_.alloc(nCells_, true);
    if (rollback_) { bkUx_.alloc(nCells_); bkUy_.alloc(nCells_); bkUz_.alloc(nCells_); bkp_.alloc(nCells_);
        bkphi_.alloc(nFaces_);
        if (model_ == 1) { bkk_.alloc(nCells_); bkom_.alloc(nCells_); }
        else if (model_ == 4) { bkk_.alloc(nCells_); bkEps_.alloc(nCells_); }
        else if (model_ == 5) { bkNuT_.alloc(nCells_); } }
    omWallCell_.alloc(nCells_, true);
    {
        std::vector<float> pcv(nBF_, 0.0f), pcz(nBF_, 0.0f);
        for (int i = 0; i < nBF_; ++i) {
            if (bc.typeP[i] == BCP_FIXED || bc.typeP[i] == BCP_FREESTREAM || bc.typeP[i] == BCP_AMI) pcv[i] = 1.0f;
        }
        pcorrVf_.up(pcv);
        pcorrZero_.up(pcz);
        std::vector<int> omw(nCells_, 0);
        for (int bf = 0; bf < nBF_; ++bf) {
            if (model_ == 1 && bc.typeOm[bf] == BCS_OMEGAWALL) omw[m.owner[nInt_ + bf]] = 1;
            if (model_ == 4 && bc.typeEps[bf] == BCS_OMEGAWALL) omw[m.owner[nInt_ + bf]] = 1;
        }
        omWallCell_.up(omw);
    }

    fx_.alloc(nBF_, true); fy_.alloc(nBF_, true); fz_.alloc(nBF_, true);
    mx_.alloc(nBF_, true); my_.alloc(nBF_, true); mz_.alloc(nBF_, true);
    cofR_.alloc(3, true);
    {
        const float cr[3] = {static_cast<float>(force_.CofR.x), static_cast<float>(force_.CofR.y), static_cast<float>(force_.CofR.z)};
        cofR_.up(cr, 3);
    }

    G_ = buildGeomView();
    momView_.nCells = nCells_; momView_.nIntFaces = nInt_;
    momView_.cfStart = cfStart_.p; momView_.cfFaces = cfFaces_.p; momView_.owner = owner_.p; momView_.neighbour = neighbour_.p;
    momView_.diag = mDiag_.p; momView_.upper = mUpper_.p; momView_.lower = mLower_.p;
    pView_ = momView_;
    pView_.diag = pDiag_.p; pView_.upper = pUpper_.p; pView_.lower = pLower_.p;
    scView_ = momView_;
    scView_.diag = scDiag_.p; scView_.upper = scUpper_.p; scView_.lower = scLower_.p;

    ldu_ = std::make_unique<LduSolver>(nCells_);
    pAface_.alloc(nInt_, true);
    forceSum_.alloc(6, true);
    coSum_.alloc(1, true);
    if (useAgmg_ && nInt_ > 0) {
        agmg_ = std::make_unique<AgmgSolver>(nCells_, nInt_, fc_.mesh.owner.data(), fc_.mesh.neighbour.data());
    }
}

void Simulation::rotateTo(double theta)
{
    if (!motion_.enabled) return;
    const float axisF[3] = {static_cast<float>(motion_.axis[0]), static_cast<float>(motion_.axis[1]), static_cast<float>(motion_.axis[2])};
    const float originF[3] = {static_cast<float>(motion_.origin[0]), static_cast<float>(motion_.origin[1]), static_cast<float>(motion_.origin[2])};
    launch_rotate_geometry(axisF, originF, static_cast<float>(theta),
                           nFaces_, nCells_,
                           cfx0_.p, cfy0_.p, cfz0_.p, cfx_.p, cfy_.p, cfz_.p,
                           sfx0_.p, sfy0_.p, sfz0_.p, sfx_.p, sfy_.p, sfz_.p,
                           kx0_.p, ky0_.p, kz0_.p, kx_.p, ky_.p, kz_.p,
                           cx0_.p, cy0_.p, cz0_.p, cx_.p, cy_.p, cz_.p);
}

void Simulation::translateTo(double t)
{
    if (!translationalMotion_) return;
    const double d = t - startTime_;
    const float dx = static_cast<float>(transVel_[0] * d);
    const float dy = static_cast<float>(transVel_[1] * d);
    const float dz = static_cast<float>(transVel_[2] * d);
    launch_translate_geometry(dx, dy, dz, nFaces_, nCells_,
                              cfx0_.p, cfy0_.p, cfz0_.p, cfx_.p, cfy_.p, cfz_.p,
                              sfx0_.p, sfy0_.p, sfz0_.p, sfx_.p, sfy_.p, sfz_.p,
                              kx0_.p, ky0_.p, kz0_.p, kx_.p, ky_.p, kz_.p,
                              cx0_.p, cy0_.p, cz0_.p, cx_.p, cy_.p, cz_.p);
}

void Simulation::deformTo(double t)
{
    if (!deformMotion_) return;
    const Vec3 dd0 = deformDir_;
    const double len = std::sqrt(dd0.x * dd0.x + dd0.y * dd0.y + dd0.z * dd0.z);
    const double dx = len > 0.0 ? dd0.x / len : 1.0, dy = len > 0.0 ? dd0.y / len : 0.0, dz = len > 0.0 ? dd0.z / len : 0.0;
    const double stretch = 1.0 + deformAmp_ * std::sin(deformOmega_ * t);
    const double f = stretch - 1.0;
    for (size_t i = 0; i < deformMesh_.points.size(); ++i) {
        const Vec3& p = deformBasePoints_[i];
        const double q = p.x * dx + p.y * dy + p.z * dz;
        deformMesh_.points[i] = Vec3{p.x + f * q * dx, p.y + f * q * dy, p.z + f * q * dz};
    }
    applyDeformedPoints();
}

void Simulation::inverseDistanceTo(double t)
{
    if (!inverseDistanceMotion_) return;
    double dv[3] = {0.0, 0.0, 0.0};
    const size_t nt = idTimes_.size();
    if (nt > 0) {
        if (t <= idTimes_[0]) { for (int c = 0; c < 3; ++c) dv[c] = idVals_[c]; }
        else if (t >= idTimes_[nt - 1]) { for (int c = 0; c < 3; ++c) dv[c] = idVals_[(nt - 1) * 3 + c]; }
        else {
            size_t k = 0;
            while (k + 1 < nt && idTimes_[k + 1] < t) ++k;
            const double t0 = idTimes_[k], t1 = idTimes_[k + 1];
            const double a = (t - t0) / std::max(t1 - t0, 1e-30);
            for (int c = 0; c < 3; ++c) {
                const double v0 = idVals_[k * 3 + c], v1 = idVals_[(k + 1) * 3 + c];
                dv[c] = v0 + a * (v1 - v0);
            }
        }
    }
    const size_t npts = deformBasePoints_.size();
    const size_t nmv = idMoveFaces_.size();
    for (size_t ip = 0; ip < npts; ++ip) {
        Vec3 d{0.0, 0.0, 0.0};
        if (idPointKind_[ip] == 1) {
            d = Vec3{dv[0], dv[1], dv[2]};
        } else if (idPointKind_[ip] == 0 && nmv > 0) {
            const double* w = &idWeights_[ip * nmv];
            double sx = 0.0, sy = 0.0, sz = 0.0;
            for (size_t kf = 0; kf < nmv; ++kf) { sx += w[kf] * dv[0]; sy += w[kf] * dv[1]; sz += w[kf] * dv[2]; }
            d = Vec3{sx, sy, sz};
        }
        deformMesh_.points[ip] = deformBasePoints_[ip] + d;
    }
    applyDeformedPoints();
}

void Simulation::displacementLaplacianTo(double t)
{
    if (!dispLaplaceMotion_) return;
    double dv[3] = {0.0, 0.0, 0.0};
    const size_t nt = idTimes_.size();
    if (nt > 0) {
        if (t <= idTimes_[0]) { for (int c = 0; c < 3; ++c) dv[c] = idVals_[c]; }
        else if (t >= idTimes_[nt - 1]) { for (int c = 0; c < 3; ++c) dv[c] = idVals_[(nt - 1) * 3 + c]; }
        else {
            size_t k = 0;
            while (k + 1 < nt && idTimes_[k + 1] < t) ++k;
            const double t0 = idTimes_[k], t1 = idTimes_[k + 1];
            const double a = (t - t0) / std::max(t1 - t0, 1e-30);
            for (int c = 0; c < 3; ++c) {
                const double v0 = idVals_[k * 3 + c], v1 = idVals_[(k + 1) * 3 + c];
                dv[c] = v0 + a * (v1 - v0);
            }
        }
    }
    // per-patch displacement tables (optional): evaluate each at time t
    std::vector<double> tabDv;
    {
        const size_t ntab = fc_.motion.dlPatchTableTimes.size();
        tabDv.assign(3 * ntab, 0.0);
        for (size_t ti = 0; ti < ntab; ++ti) {
            const auto& tt = fc_.motion.dlPatchTableTimes[ti];
            const auto& tv = fc_.motion.dlPatchTableVals[ti];
            const size_t m = tt.size();
            if (m == 0) continue;
            double d3[3] = {0, 0, 0};
            if (t <= tt[0]) { for (int c = 0; c < 3; ++c) d3[c] = tv[static_cast<size_t>(c)]; }
            else if (t >= tt[m - 1]) { for (int c = 0; c < 3; ++c) d3[c] = tv[(m - 1) * 3 + static_cast<size_t>(c)]; }
            else {
                size_t k = 0;
                while (k + 1 < m && tt[k + 1] < t) ++k;
                const double a = (t - tt[k]) / std::max(tt[k + 1] - tt[k], 1e-30);
                for (int c = 0; c < 3; ++c) {
                    const double v0 = tv[k * 3 + static_cast<size_t>(c)], v1 = tv[(k + 1) * 3 + static_cast<size_t>(c)];
                    d3[c] = v0 + a * (v1 - v0);
                }
            }
            for (int c = 0; c < 3; ++c) tabDv[ti * 3 + static_cast<size_t>(c)] = d3[c];
        }
    }
    // solve laplacian(1, disp_comp) = 0 with Dirichlet moving-patch value / fixed zero elsewhere
    for (int comp = 0; comp < 3; ++comp) {
        for (size_t bf = 0; bf < dlBcKind_.size(); ++bf) {
            if (dlBcKind_[bf] != 2) { dlRef_[bf] = 0.0f; continue; }
            const int ti = (bf < dlBfTab_.size()) ? dlBfTab_[bf] : -1;
            dlRef_[bf] = static_cast<float>(ti >= 0 ? tabDv[static_cast<size_t>(ti * 3 + comp)] : dv[comp]);
        }
        dlRefD_.up(dlRef_);
        launch_disp_laplace_assemble(G_, dlVfD_.p, dlRefD_.p, pDiag_.p, pUpper_.p, pLower_.p, pRhs_.p);
        launch_fill(dispTmp_.p, 0.0f, nCells_);
        LduSolverParams prm;
        prm.maxIter = std::max(500, opt_.maxIterP);
        prm.tolerance = 1e-9;
        prm.relTol = 1e-8;
        ldu_->pcg(pView_, dispTmp_.p, pRhs_.p, prm);
        std::vector<float> hc(static_cast<size_t>(nCells_));
        dispTmp_.dl(hc.data());
        for (int c = 0; c < nCells_; ++c) dlsDisp_[static_cast<size_t>(comp * nCells_ + c)] = hc[static_cast<size_t>(c)];
        unsigned char* dptr = reinterpret_cast<unsigned char*>(disp3D_.p) + static_cast<size_t>(comp * nCells_) * sizeof(float);
        std::vector<float> h3(static_cast<size_t>(nCells_));
        for (int c = 0; c < nCells_; ++c) h3[static_cast<size_t>(c)] = static_cast<float>(dlsDisp_[static_cast<size_t>(comp * nCells_ + c)]);
        hipCheck(hipMemcpy(dptr, h3.data(), h3.size() * sizeof(float), hipMemcpyHostToDevice), "disp3D");
    }
    // GPU: accumulate cell displacement to points (owner/neighbour average) and scatter back
    {
        const size_t npts = deformBasePoints_.size();
        launch_fill(dlaAccX_.p, 0.0f, static_cast<long long>(npts));
        launch_fill(dlaAccY_.p, 0.0f, static_cast<long long>(npts));
        launch_fill(dlaAccZ_.p, 0.0f, static_cast<long long>(npts));
        launch_fill(dlaCnt_.p, 0.0f, static_cast<long long>(npts));
        launch_disp_point_accum(G_, dlaFS_.p, dlaFV_.p, disp3D_.p, disp3D_.p + nCells_, disp3D_.p + 2 * nCells_,
                                dlaAccX_.p, dlaAccY_.p, dlaAccZ_.p, dlaCnt_.p);
        launch_disp_point_set(static_cast<int>(npts), dlaBaseX_.p, dlaBaseY_.p, dlaBaseZ_.p,
                              dlaAccX_.p, dlaAccY_.p, dlaAccZ_.p, dlaCnt_.p,
                              dlaPosX_.p, dlaPosY_.p, dlaPosZ_.p);
        std::vector<float> hx(npts), hy(npts), hz(npts);
        dlaPosX_.dl(hx.data()); dlaPosY_.dl(hy.data()); dlaPosZ_.dl(hz.data());
        for (size_t i = 0; i < npts; ++i)
            deformMesh_.points[i] = Vec3{static_cast<double>(hx[i]), static_cast<double>(hy[i]), static_cast<double>(hz[i])};
        applyDeformedPoints();
        return;
    }
    // interpolate cell displacement to points: average of adjacent cells (owner/neighbour)
    const PolyMesh& mm = deformMesh_;
    const size_t npts = deformBasePoints_.size();
    std::vector<double> acc(3 * npts, 0.0), cnt(npts, 0.0);
    for (int f = 0; f < nFaces_; ++f) {
        const int o = mm.owner[static_cast<size_t>(f)];
        const bool internal = (f < nInt_);
        const int nb = internal ? mm.neighbour[static_cast<size_t>(f)] : -1;
        for (int j = mm.faceStart[static_cast<size_t>(f)]; j < mm.faceStart[static_cast<size_t>(f) + 1]; ++j) {
            const int v = mm.faceVerts[static_cast<size_t>(j)];
            for (int c = 0; c < 3; ++c) {
                double val = dlsDisp_[static_cast<size_t>(c * nCells_ + o)];
                if (internal) val = 0.5 * (val + dlsDisp_[static_cast<size_t>(c * nCells_ + nb)]);
                acc[static_cast<size_t>(c * npts + v)] += val;
            }
            cnt[static_cast<size_t>(v)] += 1.0;
        }
    }
    for (size_t ip = 0; ip < npts; ++ip) {
        const double inv = cnt[ip] > 0.0 ? 1.0 / cnt[ip] : 0.0;
        Vec3 d{acc[ip] * inv, acc[npts + ip] * inv, acc[2 * npts + ip] * inv};
        deformMesh_.points[ip] = deformBasePoints_[ip] + d;
    }
    applyDeformedPoints();
}

void Simulation::applyDeformedPoints()
{
    MeshGeom g = computeMeshGeom(deformMesh_);
    for (const auto& P : deformMesh_.patches) {
        if (lowerStr(P.type) != "empty") continue;
        for (int face = P.startFace; face < P.startFace + P.nFaces; ++face) {
            g.delta[static_cast<size_t>(face)] = 0.0;
            g.nonOrth[static_cast<size_t>(face)] = Vec3{};
        }
    }
    auto d3 = [](const std::vector<Vec3>& v, int comp) {
        std::vector<float> o(v.size());
        for (size_t i = 0; i < v.size(); ++i)
            o[i] = static_cast<float>(comp == 0 ? v[i].x : (comp == 1 ? v[i].y : v[i].z));
        return o;
    };
    auto upD2 = [](DBuf<float>& d, const std::vector<double>& v) {
        std::vector<float> fv(v.begin(), v.end());
        d.up(fv);
    };
    cfx_.up(d3(g.faceCentre, 0)); cfy_.up(d3(g.faceCentre, 1)); cfz_.up(d3(g.faceCentre, 2));
    sfx_.up(d3(g.faceArea, 0)); sfy_.up(d3(g.faceArea, 1)); sfz_.up(d3(g.faceArea, 2));
    if (std::getenv("FVMCFD_ZERO_NONORTH")) {
        kx_.up(std::vector<float>(static_cast<size_t>(nFaces_), 0.0f));
        ky_.up(std::vector<float>(static_cast<size_t>(nFaces_), 0.0f));
        kz_.up(std::vector<float>(static_cast<size_t>(nFaces_), 0.0f));
    } else {
        kx_.up(d3(g.nonOrth, 0)); ky_.up(d3(g.nonOrth, 1)); kz_.up(d3(g.nonOrth, 2));
    }
    cx_.up(d3(g.cellCentre, 0)); cy_.up(d3(g.cellCentre, 1)); cz_.up(d3(g.cellCentre, 2));
    upD2(magSf_, g.magSf); upD2(delta_, g.delta); upD2(w_, g.weight); upD2(V_, g.cellVolume);
    upD2(wallDist_, g.wallDistance);
    {
        // LES delta: sqrt(face area) on empty patches (2D), cbrt(V) otherwise
        std::vector<float> ld(static_cast<size_t>(nCells_), 0.0f);
        for (const auto& P : deformMesh_.patches) {
            if (lowerStr(P.type) != "empty") continue;
            for (int face = P.startFace; face < P.startFace + P.nFaces; ++face) {
                const int c = deformMesh_.owner[static_cast<size_t>(face)];
                ld[static_cast<size_t>(c)] = std::max(ld[static_cast<size_t>(c)],
                                                      static_cast<float>(std::sqrt(g.magSf[static_cast<size_t>(face)])));
            }
        }
        for (int c = 0; c < nCells_; ++c)
            if (ld[static_cast<size_t>(c)] <= 0.0f) ld[static_cast<size_t>(c)] = static_cast<float>(std::cbrt(g.cellVolume[static_cast<size_t>(c)]));
        lesDelta_.up(ld);
    }
    {
        std::vector<float> src(static_cast<size_t>(nCells_), 0.0f);
        const double inv = 1.0 / std::max(dt_, 1e-30);
        for (int c = 0; c < nCells_; ++c)
            src[static_cast<size_t>(c)] = static_cast<float>((mg_.cellVolume[static_cast<size_t>(c)] - g.cellVolume[static_cast<size_t>(c)]) * inv);
        volSrc_.up(src);
        if (comp_) launch_mul_arr(nCells_, volSrc_.p, rhoThermo_.p, volSrc_.p);   // ALE mass source: rho*(Vold-Vnew)/dt
    }
    mg_ = g;
}

void Simulation::updateRotDescriptors(double thetaMesh, double t)
{
    if (!haveFaceRot_) return;
    // current mesh rigid motion: x -> R(thetaMesh about motion axis/origin) x + d
    const double axx = motion_.axis[0], axy = motion_.axis[1], axz = motion_.axis[2];
    const double alen = std::sqrt(axx * axx + axy * axy + axz * axz);
    const double kx = alen > 0.0 ? axx / alen : 0.0, ky = alen > 0.0 ? axy / alen : 0.0, kz = alen > 0.0 ? axz / alen : 0.0;
    const double ca = std::cos(thetaMesh), sa = std::sin(thetaMesh), omc = 1.0 - ca;
    auto rotv = [&](double vx, double vy, double vz, double& ox, double& oy, double& oz) {
        const double kdotv = kx * vx + ky * vy + kz * vz;
        const double cx = ky * vz - kz * vy, cy = kz * vx - kx * vz, cz = kx * vy - ky * vx;
        ox = vx * ca + cx * sa + kx * kdotv * omc;
        oy = vy * ca + cy * sa + ky * kdotv * omc;
        oz = vz * ca + cz * sa + kz * kdotv * omc;
    };
    const double ox0 = motion_.origin[0], oy0 = motion_.origin[1], oz0 = motion_.origin[2];
    double dx = 0.0, dy = 0.0, dz = 0.0;
    if (translationalMotion_) {
        const double d = t - startTime_;
        dx = transVel_[0] * d; dy = transVel_[1] * d; dz = transVel_[2] * d;
    }
    std::vector<double> ax(nFaces_, 0.0), ay(nFaces_, 0.0), az(nFaces_, 0.0);
    std::vector<double> cxq(nFaces_, 0.0), cyq(nFaces_, 0.0), czq(nFaces_, 0.0), an(nFaces_, 0.0);
    for (int f = 0; f < nFaces_; ++f) {
        const double ang = fc_.mesh.faceRotAngle.empty() ? 0.0 : fc_.mesh.faceRotAngle[static_cast<size_t>(f)];
        an[f] = ang;
        if (ang == 0.0) continue;
        const Vec3& A = fc_.mesh.faceRotAxis[static_cast<size_t>(f)];
        const Vec3& Cc = fc_.mesh.faceRotCentre[static_cast<size_t>(f)];
        double rx, ry, rz;
        rotv(A.x, A.y, A.z, rx, ry, rz);
        ax[f] = rx; ay[f] = ry; az[f] = rz;
        rotv(Cc.x - ox0, Cc.y - oy0, Cc.z - oz0, rx, ry, rz);
        cxq[f] = rx + ox0 + dx; cyq[f] = ry + oy0 + dy; czq[f] = rz + oz0 + dz;
    }
    upD(frax_, ax); upD(fray_, ay); upD(fraz_, az);
    upD(frcx_, cxq); upD(frcy_, cyq); upD(frcz_, czq); upD(frang_, an);
}

void Simulation::meshVelocity(double t, double thetaPrev)
{
    if (deformMotion_ || inverseDistanceMotion_ || dispLaplaceMotion_) {
        G_ = buildGeomView();
        launch_mesh_velocity_disp(G_, cfPreX_.p, cfPreY_.p, cfPreZ_.p, static_cast<float>(dt_),
                                  phiG_.p, ugx_.p, ugy_.p, ugz_.p);
        return;
    }
    if (translationalMotion_) {
        G_ = buildGeomView();
        launch_mesh_velocity_translate(G_, static_cast<float>(transVel_[0]), static_cast<float>(transVel_[1]),
                                       static_cast<float>(transVel_[2]), phiG_.p, ugx_.p, ugy_.p, ugz_.p);
        return;
    }
    float w[3] = {0.0f, 0.0f, 0.0f};
    if (motion_.enabled) {
        // average angular velocity over the last step: matches the swept-volume mesh
        // motion of a rigid rotation (points move by the angle increment, not omega(tNew)*dt)
        const double om = (motion_.angleAt(t) - thetaPrev) / dt_;
        w[0] = static_cast<float>(motion_.axis[0] * om);
        w[1] = static_cast<float>(motion_.axis[1] * om);
        w[2] = static_cast<float>(motion_.axis[2] * om);
    }
    float o[3] = {static_cast<float>(motion_.origin[0]), static_cast<float>(motion_.origin[1]), static_cast<float>(motion_.origin[2])};
    G_ = buildGeomView();
    launch_mesh_velocity(G_, w, o, phiG_.p, ugx_.p, ugy_.p, ugz_.p);
}

void Simulation::correctPhiForMesh()
{
    // OpenFOAM fv::correctPhi (continuous-mesh path): rebuild the absolute flux from
    // U + Uf, solve laplacian(1, pcorr) = div(phi) with pcorr = 0 on patches where p
    // fixes its value (fixedValue / freestreamPressure), then make the flux relative.
    G_ = buildGeomView();
    applyBcU(bcU_, inUx_, inUy_, inUz_, Ux_, Uy_, Uz_, Ubx_, Uby_, Ubz_, vfU_, rfx_, rfy_, rfz_, phi_, ugx_, ugy_, ugz_, (comp_ ? rhof_.p : nullptr));
    launch_phi_abs_from_u(G_, Ux_.p, Uy_.p, Uz_.p, Ubx_.p, Uby_.p, Ubz_.p, phiHbyA_.p);
    launch_fill(rAU_.p, 1.0f, nCells_);
    launch_fill(gP_.p, 0.0f, 3LL * nCells_);
    launch_pressure_assemble(G_, rAU_.p, phiHbyA_.p, pcorrVf_.p, pcorrZero_.p, gP_.p,
                             pDiag_.p, pUpper_.p, pLower_.p, pRhs_.p, pAface_.p, nullptr,
                             nullptr, 0.0f, nullptr, 1.0f, nullptr, 0.0f, nullptr, nullptr);
    if (pSingular_) launch_pin_pressure(pDiag_.p, pRhs_.p, pRefCell_, 0.0f);
    launch_fill(pcorr_.p, 0.0f, nCells_);
    LduSolverParams prm;
    prm.maxIter = std::max(100, opt_.maxIterP);
    prm.tolerance = opt_.absTol;
    prm.relTol = 1e-4;
    if (useAgmg_ && agmg_) {
        AgmgParams ap;
        ap.maxCycles = 16;
        ap.tolerance = opt_.absTol;
        ap.relTol = 3e-2;
        ap.preSweeps = agmgPre_; ap.postSweeps = agmgPost_; ap.omega = agmgOmega_;
        ap.coarseMaxCells = agmgCoarse_; ap.cycleMode = agmgCycle_;
        AgmgResult r0 = agmg_->solve(pcorr_.p, pRhs_.p, pDiag_.p, pAface_.p, ap);
        if (opt_.verbose && (debugStep_ > 0 ? curStep_ == debugStep_ : curStep_ <= 2)) {
            std::printf("  [pcorr] it=%d init=%.3e final=%.3e\n", r0.cycles, r0.initialResidual,
                        r0.finalResidual);
        }
        if (std::getenv("FVMCFD_DEBUG_AGMG") && !agmgPrinted_) {
            agmgPrinted_ = true;
            std::printf("  [agmg] levels=%d coarseMax=%d pre=%d post=%d omega=%.2f cycle=%d it=%d\n",
                        agmg_->numLevels(), agmgCoarse_, agmgPre_, agmgPost_, agmgOmega_, agmgCycle_, r0.cycles);
        }
    } else {
        ldu_->pcg(pView_, pcorr_.p, pRhs_.p, prm);
    }
    launch_phi_correct(G_, phiHbyA_.p, rAU_.p, pcorr_.p, pcorrVf_.p, pcorrZero_.p, gP_.p, phi_.p);
    launch_phi_sub_mesh(G_, phi_.p, phiG_.p);
    if (amiOn_) amiConservePhi();
    if (comp_) launch_mul_arr(nFaces_, phi_.p, rhof_.p, phi_.p);
    if (opt_.verbose && (debugStep_ > 0 ? curStep_ == debugStep_ : curStep_ <= 2)) {
        launch_phi_divergence(G_, phi_.p, divTmp_.p);
        std::vector<float> hd(nCells_);
        divTmp_.dl(hd.data());
        double mx = 0.0, sum = 0.0;
        for (float v : hd) { mx = std::max(mx, std::fabs((double)v)); sum += (double)v; }
        std::printf("  [correctPhi] max|sum(phi_rel)|=%.3e sum=%.3e\n", mx, sum);
    }
}

void Simulation::gradUCompute()
{
    G_ = buildGeomView();
    launch_grad_vector(G_, Ux_.p, Uy_.p, Uz_.p, Ubx_.p, Uby_.p, Ubz_.p, gU_.p);
    if (limitGradU_) {
        launch_limit_grad_u(G_, Ux_.p, Uy_.p, Uz_.p, Ubx_.p, Uby_.p, Ubz_.p, gU_.p);
    }
}

void Simulation::gradientsAll(bool withTurbGrads)
{
    gradUCompute();
    G_ = buildGeomView();
    launch_grad_scalar(G_, p_.p, pb_.p, gP_.p);
    if (model_ == 1 && withTurbGrads) {
        launch_grad_scalar(G_, k_.p, kb_.p, gK_.p);
        launch_grad_scalar(G_, om_.p, omb_.p, gOm_.p);
    } else if (model_ == 4 && withTurbGrads) {
        launch_grad_scalar(G_, k_.p, kb_.p, gK_.p);
        launch_grad_scalar(G_, eps_.p, epsb_.p, gEps_.p);
    } else if (model_ == 5 && withTurbGrads) {
        launch_grad_scalar(G_, nuT_.p, nuTb_.p, gNuT_.p);
    }
}

void Simulation::refreshBcs(double)
{
    G_ = buildGeomView();
    applyBcU(bcU_, inUx_, inUy_, inUz_, Ux_, Uy_, Uz_, Ubx_, Uby_, Ubz_, vfU_, rfx_, rfy_, rfz_, phi_, ugx_, ugy_, ugz_, (comp_ ? rhof_.p : nullptr));
    applyBcP(bcP_, inP_, p_, pb_, vfP_, refP_, Ux_, Uy_, Uz_, Ubx_, Uby_, Ubz_, static_cast<float>(rho_), (comp_ ? rhof_.p : nullptr));
    if (model_ == 1) {
        applyBcScalar(bcK_, inK_, k_, kb_, vfK_, refK_, phi_);
        applyBcScalar(bcOm_, inOm_, om_, omb_, vfOm_, refOm_, phi_);
    } else if (model_ == 4) {
        applyBcScalar(bcK_, inK_, k_, kb_, vfK_, refK_, phi_);
        applyBcScalar(bcEps_, inEps_, eps_, epsb_, vfEps_, refEps_, phi_);
    } else if (model_ == 5) {
        applyBcScalar(bcNuT_, inNuT_, nuT_, nuTb_, vfNuT_, refNuT_, phi_);
    }
}

void Simulation::updateNu()
{
    G_ = buildGeomView();
    launch_add_const(nut_.p, static_cast<float>(nu_), nuEff_.p, nCells_);
    launch_nut_boundary(G_, bcNut_.p, nut_.p, k_.p, static_cast<float>(nu_), Ux_.p, Uy_.p, Uz_.p, Ubx_.p, Uby_.p, Ubz_.p, nutB_.p, ksB_.p, csB_.p);
}

void Simulation::lesUpdate()
{
    G_ = buildGeomView();
    if (model_ == 2) launch_les_smagorinsky(G_, gU_.p, lesDelta_.p, cs_, nut_.p);
    else if (model_ == 3) launch_les_wale(G_, gU_.p, lesDelta_.p, cw_, nut_.p);
    launch_nut_boundary(G_, bcNut_.p, nut_.p, k_.p, static_cast<float>(nu_), Ux_.p, Uy_.p, Uz_.p, Ubx_.p, Uby_.p, Ubz_.p, nutB_.p, ksB_.p, csB_.p);
}


void Simulation::amiExchangeScalar(DBuf<float>& cellFld, DBuf<float>& inRef, const int* bc, int amiCode)
{
    if (!amiOn_) return;
    std::vector<float> hc(static_cast<size_t>(nCells_)), href(static_cast<size_t>(nBF_));
    cellFld.dl(hc.data()); inRef.dl(href.data());
    for (int bf : amiBfs_) {
        if (bc[bf] != amiCode) continue;
        const int f = nInt_ + bf;
        const int b = fc_.mesh.amiRowPtr[static_cast<size_t>(f)];
        const int e = fc_.mesh.amiRowPtr[static_cast<size_t>(f + 1)];
        double s = 0.0;
        for (int k = b; k < e; ++k) {
            const int tf = fc_.mesh.amiCol[static_cast<size_t>(k)];
            s += static_cast<double>(fc_.mesh.amiW[static_cast<size_t>(k)]) *
                 hc[static_cast<size_t>(fc_.mesh.owner[static_cast<size_t>(tf)])];
        }
        // distance-weighted face value: (dQ*own + dP*target)/(dP+dQ) so the boundary
        // conductance matches the two-point cell-to-cell distance
        const double ownv = static_cast<double>(hc[static_cast<size_t>(fc_.mesh.owner[static_cast<size_t>(f)])]);
        const double dP = amiDP_[static_cast<size_t>(f)], dQ = amiDQ_[static_cast<size_t>(f)];
        const double wOwn = dQ / (dP + dQ), wTar = dP / (dP + dQ);
        href[static_cast<size_t>(bf)] = static_cast<float>(wOwn * ownv + wTar * s);
    }
    inRef.up(href);
}

void Simulation::amiExchangeVector(DBuf<float>& cellUx, DBuf<float>& cellUy, DBuf<float>& cellUz,
                                   DBuf<float>& irx, DBuf<float>& iry, DBuf<float>& irz,
                                   const int* bc, int amiCode)
{
    if (!amiOn_) return;
    std::vector<float> hx(static_cast<size_t>(nCells_)), hy(static_cast<size_t>(nCells_)), hz(static_cast<size_t>(nCells_));
    std::vector<float> rx(static_cast<size_t>(nBF_)), ry(static_cast<size_t>(nBF_)), rz(static_cast<size_t>(nBF_));
    cellUx.dl(hx.data()); cellUy.dl(hy.data()); cellUz.dl(hz.data());
    irx.dl(rx.data()); iry.dl(ry.data()); irz.dl(rz.data());
    for (int bf : amiBfs_) {
        if (bc[bf] != amiCode) continue;
        const int f = nInt_ + bf;
        const int b = fc_.mesh.amiRowPtr[static_cast<size_t>(f)];
        const int e = fc_.mesh.amiRowPtr[static_cast<size_t>(f + 1)];
        double sx = 0.0, sy = 0.0, sz = 0.0;
        // per-row rotation (owner frame <- neighbour frame) for rotational AMI
        const double rang = fc_.mesh.amiRotAngle.empty() ? 0.0 : fc_.mesh.amiRotAngle[static_cast<size_t>(f)];
        const Vec3& rax = fc_.mesh.amiRotAxis.empty() ? Vec3{0, 0, 0} : fc_.mesh.amiRotAxis[static_cast<size_t>(f)];
        for (int k = b; k < e; ++k) {
            const int tf = fc_.mesh.amiCol[static_cast<size_t>(k)];
            const int c = fc_.mesh.owner[static_cast<size_t>(tf)];
            const double w = static_cast<double>(fc_.mesh.amiW[static_cast<size_t>(k)]);
            double vx = hx[static_cast<size_t>(c)], vy = hy[static_cast<size_t>(c)], vz = hz[static_cast<size_t>(c)];
            if (rang != 0.0) {
                const double len = std::sqrt(rax.x*rax.x + rax.y*rax.y + rax.z*rax.z);
                if (len > 0.0) {
                    const double kx = rax.x / len, ky = rax.y / len, kz = rax.z / len;
                    const double ca = std::cos(rang), sa = std::sin(rang), omc = 1.0 - ca;
                    const double kv = kx*vx + ky*vy + kz*vz;
                    const double cx = ky*vz - kz*vy, cy = kz*vx - kx*vz, cz = kx*vy - ky*vx;
                    const double nxv = vx*ca + cx*sa + kx*kv*omc;
                    const double nyv = vy*ca + cy*sa + ky*kv*omc;
                    const double nzv = vz*ca + cz*sa + kz*kv*omc;
                    vx = nxv; vy = nyv; vz = nzv;
                }
            }
            sx += w * vx;
            sy += w * vy;
            sz += w * vz;
        }
        const int cf = fc_.mesh.owner[static_cast<size_t>(f)];
        const double dP = amiDP_[static_cast<size_t>(f)], dQ = amiDQ_[static_cast<size_t>(f)];
        const double wOwn = dQ / (dP + dQ), wTar = dP / (dP + dQ);
        rx[static_cast<size_t>(bf)] = static_cast<float>(wOwn * hx[static_cast<size_t>(cf)] + wTar * sx);
        ry[static_cast<size_t>(bf)] = static_cast<float>(wOwn * hy[static_cast<size_t>(cf)] + wTar * sy);
        rz[static_cast<size_t>(bf)] = static_cast<float>(wOwn * hz[static_cast<size_t>(cf)] + wTar * sz);
    }
    irx.up(rx); iry.up(ry); irz.up(rz);
}

void Simulation::applyBcScalar(DBuf<int>& bc, DBuf<float>& inRef, DBuf<float>& fld, DBuf<float>& fb,
                               DBuf<float>& vf, DBuf<float>& ref, DBuf<float>& phi)
{
    launch_bc_scalar(G_, bc.p, inRef.p, fld.p, fb.p, vf.p, ref.p, phi.p);
    if (amiOn_) {
        launch_ami_exchange_scalar(G_, bc.p, BCS_AMI, amiRowPtrD_.p, amiColD_.p, amiWD_.p,
                                   amiDPD_.p, amiDQD_.p, fld.p, inRef.p);
        launch_bc_scalar(G_, bc.p, inRef.p, fld.p, fb.p, vf.p, ref.p, phi.p);
    }
}

void Simulation::applyBcP(DBuf<int>& bc, DBuf<float>& inRef, DBuf<float>& fld, DBuf<float>& fb,
                          DBuf<float>& vf, DBuf<float>& ref, DBuf<float>& Ux, DBuf<float>& Uy, DBuf<float>& Uz,
                          DBuf<float>& Ubx, DBuf<float>& Uby, DBuf<float>& Ubz, float rho, const float* rhoFace)
{
    launch_bc_p(G_, bc.p, inRef.p, fld.p, fb.p, vf.p, ref.p, Ux.p, Uy.p, Uz.p, Ubx.p, Uby.p, Ubz.p, rho, rhoFace);
    if (amiOn_) {
        launch_ami_exchange_scalar(G_, bc.p, BCP_AMI, amiRowPtrD_.p, amiColD_.p, amiWD_.p,
                                   amiDPD_.p, amiDQD_.p, fld.p, inRef.p);
        launch_bc_p(G_, bc.p, inRef.p, fld.p, fb.p, vf.p, ref.p, Ux.p, Uy.p, Uz.p, Ubx.p, Uby.p, Ubz.p, rho, rhoFace);
    }
}

void Simulation::applyBcU(DBuf<int>& bc, DBuf<float>& inUx, DBuf<float>& inUy, DBuf<float>& inUz,
                          DBuf<float>& Ux, DBuf<float>& Uy, DBuf<float>& Uz,
                          DBuf<float>& Ubx, DBuf<float>& Uby, DBuf<float>& Ubz,
                          DBuf<float>& vfU, DBuf<float>& rfx, DBuf<float>& rfy, DBuf<float>& rfz,
                          DBuf<float>& phi, DBuf<float>& ugx, DBuf<float>& ugy, DBuf<float>& ugz,
                          const float* rhof)
{
    launch_bc_u(G_, bc.p, inUx.p, inUy.p, inUz.p, Ux.p, Uy.p, Uz.p, Ubx.p, Uby.p, Ubz.p,
                vfU.p, rfx.p, rfy.p, rfz.p, phi.p, ugx.p, ugy.p, ugz.p, rhof);
    if (amiOn_) {
        launch_ami_exchange_vector(G_, bc.p, BCU_AMI, amiRowPtrD_.p, amiColD_.p, amiWD_.p,
                                   amiDPD_.p, amiDQD_.p, amiRotAxD_.p, amirotAxYD_.p, amirotAxZD_.p, amiRotAngD_.p,
                                   Ux.p, Uy.p, Uz.p, inUx.p, inUy.p, inUz.p);
        launch_bc_u(G_, bc.p, inUx.p, inUy.p, inUz.p, Ux.p, Uy.p, Uz.p, Ubx.p, Uby.p, Ubz.p,
                    vfU.p, rfx.p, rfy.p, rfz.p, phi.p, ugx.p, ugy.p, ugz.p, rhof);
    }
}

void Simulation::amiConservePhi()
{
    if (!amiOn_ || amiPatchPairs_.empty()) return;
    std::vector<float> hp(static_cast<size_t>(nFaces_));
    phi_.dl(hp.data());
    for (const auto& pr : amiPatchPairs_) {
        const auto& PA = fc_.mesh.patches[static_cast<size_t>(pr.first)];
        const auto& PB = fc_.mesh.patches[static_cast<size_t>(pr.second)];
        std::vector<double> acc(static_cast<size_t>(PA.nFaces), 0.0);
        // overwrite the (lower-index) A-side flux from the B-side fluxes so that the
        // total flux through the interface is conserved (weights = overlap/areaB)
        for (int k = 0; k < PB.nFaces; ++k) {
            const int fb = PB.startFace + k;
            const int b = fc_.mesh.amiRowPtr[static_cast<size_t>(fb)];
            const int e = fc_.mesh.amiRowPtr[static_cast<size_t>(fb + 1)];
            const double phib = hp[static_cast<size_t>(fb)];
            for (int idx = b; idx < e; ++idx) {
                const int fa = fc_.mesh.amiCol[static_cast<size_t>(idx)];
                acc[static_cast<size_t>(fa - PA.startFace)] -= static_cast<double>(fc_.mesh.amiW[static_cast<size_t>(idx)]) * phib;
            }
        }
        for (int k = 0; k < PA.nFaces; ++k) hp[static_cast<size_t>(PA.startFace + k)] = static_cast<float>(acc[static_cast<size_t>(k)]);
    }
    phi_.up(hp);
    if (std::getenv("FVMCFD_AMI_DEBUG")) {
        std::vector<float> hq(static_cast<size_t>(nFaces_));
        phi_.dl(hq.data());
        for (const auto& pr : amiPatchPairs_) {
            const auto& PA = fc_.mesh.patches[static_cast<size_t>(pr.first)];
            const auto& PB = fc_.mesh.patches[static_cast<size_t>(pr.second)];
            double sA = 0.0, sB = 0.0;
            for (int k = 0; k < PA.nFaces; ++k) sA += hq[static_cast<size_t>(PA.startFace + k)];
            for (int k = 0; k < PB.nFaces; ++k) sB += hq[static_cast<size_t>(PB.startFace + k)];
            std::printf("[ami] conserve A=%s B=%s sumA=%.4g sumB=%.4g sum=%.4g\n", PA.name.c_str(), PB.name.c_str(), sA, sB, sA + sB);
        }
    }
}

void Simulation::updateTimeBcs(double t)
{
    if (bch_.timeBcs.empty()) return;
    bool anyU = false, anyP = false, anyK = false, anyO = false, anyT = false;
    for (const auto& tb : bch_.timeBcs) {
        const size_t nt = tb.times.size();
        if (nt == 0) continue;
        std::vector<double> vv(static_cast<size_t>(tb.nComp), 0.0);
        if (t <= tb.times[0]) {
            for (int c = 0; c < tb.nComp; ++c) vv[c] = tb.vals[static_cast<size_t>(c)];
        } else if (t >= tb.times[nt - 1]) {
            for (int c = 0; c < tb.nComp; ++c) vv[c] = tb.vals[static_cast<size_t>((nt - 1) * tb.nComp + c)];
        } else {
            size_t k = 0;
            while (k + 1 < nt && tb.times[k + 1] < t) ++k;
            const double t0 = tb.times[k], t1 = tb.times[k + 1];
            const double a = (t - t0) / std::max(t1 - t0, 1e-30);
            for (int c = 0; c < tb.nComp; ++c) {
                const double v0 = tb.vals[static_cast<size_t>(k * tb.nComp + c)];
                const double v1 = tb.vals[static_cast<size_t>((k + 1) * tb.nComp + c)];
                vv[c] = v0 + a * (v1 - v0);
            }
        }
        for (int i = 0; i < tb.nF; ++i) {
            const size_t pos = static_cast<size_t>(tb.off + i);
            if (tb.field == 0) {
                bch_.inUx[pos] = static_cast<float>(vv[0]); bch_.inUy[pos] = static_cast<float>(vv[1]); bch_.inUz[pos] = static_cast<float>(vv[2]);
                anyU = true;
            } else if (tb.field == 1) { bch_.inP[pos] = static_cast<float>(vv[0]); anyP = true; }
            else if (tb.field == 2) { bch_.inK[pos] = static_cast<float>(vv[0]); anyK = true; }
            else if (tb.field == 3) { bch_.inOm[pos] = static_cast<float>(vv[0]); anyO = true; }
            else if (tb.field == 4) { bch_.inT[pos] = static_cast<float>(vv[0]); anyT = true; }
        }
    }
    if (anyU) { inUx_.up(bch_.inUx); inUy_.up(bch_.inUy); inUz_.up(bch_.inUz); }
    if (anyP) inP_.up(bch_.inP);
    if (anyK) inK_.up(bch_.inK);
    if (anyO) inOm_.up(bch_.inOm);
    if (anyT) inT_.up(bch_.inT);
}

void Simulation::momentumSolve(bool finalOuter)
{
    G_ = buildGeomView();
    GpuU U = gpuU();
    const float dt = static_cast<float>(dt_);
    const float relax = relaxUe_;
    if (comp_) {
        launch_mul_arr(nCells_, rhoThermo_.p, nuEff_.p, muEff_.p);
        launch_mu_b(G_, rhoThermo_.p, nutB_.p, static_cast<float>(nu_), muB_.p);
    }
    launch_momentum_assemble(G_, U, phi_.p, gU_.p, gP_.p, comp_ ? muEff_.p : nuEff_.p,
                             comp_ ? muB_.p : nutB_.p, comp_ ? 0.0f : static_cast<float>(nu_),
                             dt, backward_, convUe_, convK_, relax, steady_ ? 1 : 0,
                             mDiag_.p, mUpper_.p, mLower_.p, mRhsX_.p, mRhsY_.p, mRhsZ_.p,
                             comp_ ? rhoThermo_.p : nullptr, comp_ ? rhoOld_.p : nullptr);
    if (!srcSpec_.empty())
        launch_momentum_source_sel(G_, srcSpecD_.p, srcSelD_.p, static_cast<int>(srcSpec_.size() / 9), mRhsX_.p, mRhsY_.p, mRhsZ_.p);
    if (!porSpec_.empty())
        launch_porous_source_sel(G_, porSpecD_.p, porSelD_.p, static_cast<int>(porSpec_.size() / 8), static_cast<float>(rho_ * nu_), static_cast<float>(rho_), Ux_.p, Uy_.p, Uz_.p, mDiag_.p, comp_ ? rhoThermo_.p : nullptr);
    if (!fan_.empty()) {
        const int nFan = static_cast<int>(fan_.size());
        launch_fan_projection(fanOffD_.p, fanIdxD_.p, fanVolD_.p, Ux_.p, Uy_.p, Uz_.p,
                              fanAxesD_.p, nFan, fanUnD_.p);
        std::vector<double> hUn(static_cast<size_t>(nFan));
        fanUnD_.dl(hUn.data());
        std::vector<double> hRho(static_cast<size_t>(nFan), rho_);
        if (comp_) {
            launch_fan_rho_avg(fanOffD_.p, fanIdxD_.p, fanVolD_.p, rhoThermo_.p, nFan, fanRhoD_.p);
            fanRhoD_.dl(hRho.data());
        }
        for (int k = 0; k < nFan; ++k) {
            const FanSourceSettings& fs = fan_[k];
            const double Vb = fanVbox_[k];
            const double Un = (Vb > 0.0) ? (hUn[k] / Vb) : 0.0;
            const double Q = fs.area * Un;
            const double rhoF = comp_ ? hRho[k] : rho_;
            const double dp = fs.isJump
                ? -(rhoF * nu_ * fs.d + 0.5 * rhoF * fs.f * std::fabs(Un)) * Un
                : (fs.dp0 + fs.dp1 * Q + fs.dp2 * Q * Q);
            const double fd = (Vb > 0.0) ? dp * fs.area / Vb : 0.0;
            float* q = &fanSpec_[9 * k];
            q[6] = static_cast<float>(fd * fs.axis.x);
            q[7] = static_cast<float>(fd * fs.axis.y);
            q[8] = static_cast<float>(fd * fs.axis.z);
        }
        fanSpecD_.up(fanSpec_);
        launch_momentum_source_sel(G_, fanSpecD_.p, fanSelD_.p, static_cast<int>(fan_.size()), mRhsX_.p, mRhsY_.p, mRhsZ_.p);
    }
    if (fc_.haveBuoy && haveT_) {
        launch_buoyancy_source(G_, T_.p, static_cast<float>(fc_.TRef), static_cast<float>(fc_.beta),
                               static_cast<float>(fc_.gravity.x), static_cast<float>(fc_.gravity.y), static_cast<float>(fc_.gravity.z),
                               static_cast<float>(rho_), mRhsX_.p, mRhsY_.p, mRhsZ_.p);
    }
        launch_make_solve_rhs(G_, mRhsX_.p, mRhsY_.p, mRhsZ_.p, gP_.p, srhsX_.p, srhsY_.p, srhsZ_.p);
    LduSolverParams prm;
    prm.maxIter = opt_.maxIterU;
    prm.tolerance = opt_.absTol;
    prm.relTol = finalOuter ? uFinalRelTol_ : uRelTol_;
    LduSolveResult rx = ldu_->bicgstab(momView_, Ux_.p, srhsX_.p, prm);
    LduSolveResult ry = ldu_->bicgstab(momView_, Uy_.p, srhsY_.p, prm);
    LduSolveResult rz = ldu_->bicgstab(momView_, Uz_.p, srhsZ_.p, prm);
    if (std::getenv("FVMCFD_MOM_DEBUG") && curStep_ == 1) {
        std::vector<float> hr(static_cast<size_t>(nCells_)), hd(static_cast<size_t>(nCells_));
        std::vector<float> hcx(static_cast<size_t>(nCells_)), hcy(static_cast<size_t>(nCells_)), hcz(static_cast<size_t>(nCells_));
        srhsX_.dl(hr.data()); mDiag_.dl(hd.data());
        cx_.dl(hcx.data()); cy_.dl(hcy.data()); cz_.dl(hcz.data());
        std::vector<int> ord(static_cast<size_t>(nCells_));
        for (int i = 0; i < nCells_; ++i) ord[static_cast<size_t>(i)] = i;
        std::partial_sort(ord.begin(), ord.begin() + std::min<size_t>(5, ord.size()), ord.end(),
                          [&](int a_, int b_) { return std::fabs(hr[static_cast<size_t>(a_)]) > std::fabs(hr[static_cast<size_t>(b_)]); });
        for (size_t k = 0; k < std::min<size_t>(5, ord.size()); ++k) {
            const int c = ord[k];
            std::printf("[mom-dbg] cell %d pos=(%.4g %.4g %.4g) rhsX=%.4g diag=%.4g Ux=?(%.4g) \n", c,
                        hcx[static_cast<size_t>(c)], hcy[static_cast<size_t>(c)], hcz[static_cast<size_t>(c)],
                        hr[static_cast<size_t>(c)], hd[static_cast<size_t>(c)], 0.0);
        }
    }
    lastUResid_ = std::max(rx.initialResidual, std::max(ry.initialResidual, rz.initialResidual));
    if (opt_.verbose && (debugStep_ > 0 ? curStep_ == debugStep_ : curStep_ <= 2)) {
        std::printf("  [mom] it=%d/%d/%d res=%.3e/%.3e/%.3e init=%.3e conv=%d%d%d\n",
                    rx.iterations, ry.iterations, rz.iterations, rx.finalResidual, ry.finalResidual,
                    rz.finalResidual, rx.initialResidual, (int)rx.converged, (int)ry.converged, (int)rz.converged);
        debugVec3("U after mom", Ux_, Uy_, Uz_);
        debugScalar("mDiag", mDiag_);
        debugScalar("srhsX", srhsX_);
    }
}

void Simulation::pressureCorrector(bool finalOuter, bool finalCorrector)
{
    G_ = buildGeomView();
    if (comp_ && !steady_) {
        // Isothermal ideal gas: rho = psi*(p+pAbs) is linear in p, so ddt(rho) === psi*ddt(p)
        // exactly and the implicit psi*V/dt term already carries the full transient density
        // term. The explicit ddt(rho)-psi*ddt(p) source is evaluated with the stale inner-
        // corrector rho here and only injects a spurious pressure jump that destabilised at
        // high acoustic CFL (dt=1e-3 -> NaN); keep it at zero.
        launch_fill(pSrc_.p, 0.0f, nCells_);
    }
    // refresh BCs and pressure gradient for the current U
    applyBcU(bcU_, inUx_, inUy_, inUz_, Ux_, Uy_, Uz_, Ubx_, Uby_, Ubz_, vfU_, rfx_, rfy_, rfz_, phi_, ugx_, ugy_, ugz_, (comp_ ? rhof_.p : nullptr));
    applyBcP(bcP_, inP_, p_, pb_, vfP_, refP_, Ux_, Uy_, Uz_, Ubx_, Uby_, Ubz_, static_cast<float>(rho_), (comp_ ? rhof_.p : nullptr));
    launch_grad_scalar(G_, p_.p, pb_.p, gP_.p);

    // HbyA from current U and the momentum matrix
    launch_hbya(G_, Ux_.p, Uy_.p, Uz_.p, mDiag_.p, mUpper_.p, mLower_.p,
                mRhsX_.p, mRhsY_.p, mRhsZ_.p, Hx_.p, Hy_.p, Hz_.p, rAU_.p);
    if (opt_.verbose && (debugStep_ > 0 ? curStep_ == debugStep_ : curStep_ <= 2)) {
        debugVec3("HbyA", Hx_, Hy_, Hz_);
        debugScalar("rAU", rAU_);
    }
    if (comp_) launch_mul_arr(nCells_, rhoThermo_.p, rAU_.p, rAUeff_.p);
    launch_phi_hbya(G_, Hx_.p, Hy_.p, Hz_.p, Ubx_.p, Uby_.p, Ubz_.p,
                    Uox_.p, Uoy_.p, Uoz_.p, phiOld_.p, phiGoldOld_.p, rAU_.p,
                    static_cast<float>(dt_), comp_ ? 0 : (steady_ ? 0 : (backward_ ? 0 : 1)), phiHbyA_.p);
    if (comp_ && !steady_ && !std::getenv("FVMCFD_NO_DDTCORR")) {
        // OpenFOAM phiHbyA includes rhorAUf*fvc::ddtCorr(rho,U,phi) (transient compressible)
        launch_phi_hbya_comp_ddtcorr(G_, phiHbyA_.p, phiOld_.p, Uox_.p, Uoy_.p, Uoz_.p,
                                     rhof_.p, rAUeff_.p, static_cast<float>(dt_), phiHbyA_.p, rhoOld_.p);
    }
    if (transonic_) {
        if (!phid_.p) phid_.alloc(nFaces_, true);
        if (!phidW_.p) phidW_.alloc(nFaces_, true);
        launch_transonic_phid(G_, phiHbyA_.p, T_.p, static_cast<float>(fc_.Rgas), phid_.p);
        // phiHbyA_mass - interp(psi*p)*phidByPsi = 0 for a perfect gas
        launch_fill(phiHbyA_.p, 0.0f, nFaces_);
    } else if (comp_) launch_mul_arr(nFaces_, phiHbyA_.p, rhof_.p, phiHbyA_.p);
    // OpenFOAM nNonOrthogonalCorrectors: re-solve the pressure equation with the refreshed
    // non-orthogonal gradient before the final flux/velocity update.
    // SIMPLE relaxes the pressure FIELD after the solve (p.relax()), not the equation:
    // keep the pre-solve p for the explicit relaxation after the flux correction.
    const bool steadyPRelax = steady_ && relaxPe_ > 0.0 && relaxPe_ < 1.0;
    if (steadyPRelax) launch_copy(p_.p, pOldRelax_.p, nCells_);
    for (int no = 0; no <= nNonOrthe_; ++no) {
    launch_pressure_assemble(G_, comp_ ? rAUeff_.p : rAU_.p, phiHbyA_.p, vfP_.p, refP_.p, gP_.p,
                             pDiag_.p, pUpper_.p, pLower_.p, pRhs_.p, pAface_.p,
                             ((deformMotion_ || inverseDistanceMotion_ || dispLaplaceMotion_) ? volSrc_.p
                              : ((comp_ && !steady_) ? pSrc_.p : nullptr)),
                             (comp_ && !steady_) ? T_.p : nullptr, static_cast<float>(fc_.Rgas), pOld_.p,
                             static_cast<float>(dt_), transonic_ ? phid_.p : nullptr,
                             transonic_ ? static_cast<float>(fc_.pAbs) : 0.0f,
                             transonic_ ? p_.p : nullptr, transonic_ ? phidW_.p : nullptr);
    if (pSingular_) launch_pin_pressure(pDiag_.p, pRhs_.p, pRefCell_, pRefValue_);
    if (std::getenv("FVMCFD_PMAT_DEBUG") && curStep_ <= 1 && no == 0) {
        std::vector<float> hd(static_cast<size_t>(nCells_)), hr(static_cast<size_t>(nCells_));
        pDiag_.dl(hd.data()); pRhs_.dl(hr.data());
        double sd = 0.0, sr = 0.0, sabs = 0.0;
        for (int i = 0; i < nCells_; ++i) { sd += hd[i]; sr += hr[i]; sabs += std::fabs(hr[i]); }
        std::vector<float> hu(static_cast<size_t>(nInt_)), hl(static_cast<size_t>(nInt_));
        double su = 0.0, sl = 0.0, sud = 0.0;
        if (nInt_ > 0) {
            pUpper_.dl(hu.data()); pLower_.dl(hl.data());
            for (int i = 0; i < nInt_; ++i) { su += hu[i]; sl += hl[i]; sud += std::fabs(hu[i] - hl[i]); }
        }
        std::printf("[pmat] transonic=%d sumDiag=%.6g sumRhs=%.6g sum|rhs|=%.6g sumUpper=%.6g sumLower=%.6g sum|U-L|=%.6g\n",
                    (int)transonic_, sd, sr, sabs, su, sl, sud);
    }

    LduSolverParams prm;
    prm.maxIter = opt_.maxIterP;
    prm.tolerance = opt_.absTol;
    prm.relTol = (finalOuter && finalCorrector) ? pFinalRelTol_ : pRelTol_;
    if (useAgmg_ && agmg_ && !transonic_) {   // transonic matrix is nonsymmetric: AGMG operator is symmetric
        AgmgParams ap;
        ap.maxCycles = std::min(opt_.maxIterP, 80);
        ap.tolerance = opt_.absTol;
        ap.relTol = prm.relTol;
        ap.preSweeps = agmgPre_; ap.postSweeps = agmgPost_; ap.omega = agmgOmega_;
        ap.coarseMaxCells = agmgCoarse_; ap.cycleMode = agmgCycle_;
        AgmgResult r = agmg_->solve(p_.p, pRhs_.p, pDiag_.p, pAface_.p, ap);
        lastPIters_ = r.cycles;
        lastPRelResid_ = r.initialResidual > 0 ? r.finalResidual / r.initialResidual : r.finalResidual;
        lastPInitResid_ = r.initialResidual;
        if (opt_.verbose && (debugStep_ > 0 ? curStep_ == debugStep_ : curStep_ <= 2)) {
            std::printf("  [p-agmg] it=%d init=%.3e final=%.3e conv=%d\n", r.cycles,
                        r.initialResidual, r.finalResidual, (int)r.converged);
        }
        if (std::getenv("FVMCFD_DEBUG_AGMG")) {
            std::printf("  [p-dbg] step=%lld finalOuter=%d finalCorr=%d nonOrth=%d it=%d rel=%.3e final=%.3e conv=%d\n",
                        curStep_, finalOuter ? 1 : 0, finalCorrector ? 1 : 0, no, r.cycles,
                        r.initialResidual > 0 ? r.finalResidual / r.initialResidual : r.finalResidual,
                        r.finalResidual, (int)r.converged);
        }
    } else {
        LduSolveResult r = transonic_ ? ldu_->bicgstab(pView_, p_.p, pRhs_.p, prm)
                                      : ldu_->pcg(pView_, p_.p, pRhs_.p, prm);
        lastPIters_ = r.iterations;
        lastPRelResid_ = r.initialResidual > 0 ? r.finalResidual / r.initialResidual : r.finalResidual;
        lastPInitResid_ = r.initialResidual;
        if (opt_.verbose && (debugStep_ > 0 ? curStep_ == debugStep_ : curStep_ <= 2)) {
            std::printf("  [p]   it=%d init=%.3e final=%.3e conv=%d\n", r.iterations, r.initialResidual, r.finalResidual, (int)r.converged);
        }
    }
    if (no < nNonOrthe_) {
        applyBcP(bcP_, inP_, p_, pb_, vfP_, refP_, Ux_, Uy_, Uz_, Ubx_, Uby_, Ubz_, static_cast<float>(rho_), (comp_ ? rhof_.p : nullptr));
        launch_grad_scalar(G_, p_.p, pb_.p, gP_.p);
    }
    }

    launch_phi_correct(G_, phiHbyA_.p, comp_ ? rAUeff_.p : rAU_.p, p_.p, vfP_.p, refP_.p, gP_.p, phi_.p);
    if (transonic_) launch_phi_add_conv(G_, phid_.p, p_.p, vfP_.p, refP_.p, static_cast<float>(fc_.pAbs), phi_.p, phidW_.p);
    if (amiOn_) amiConservePhi();
    if (opt_.verbose && (debugStep_ > 0 ? curStep_ == debugStep_ : curStep_ <= 2)) {
        launch_phi_divergence(G_, phiHbyA_.p, divTmp_.p);
        debugScalar("div(phiHbyA)", divTmp_);
        launch_phi_divergence(G_, phi_.p, divTmp_.p);
        debugScalar("div(phi) after corr", divTmp_);
    }
    // SIMPLE: explicit pressure field relaxation before the velocity corrector
    // (OpenFOAM p.relax(); the flux above uses the unrelaxed solved p).
    if (steadyPRelax) launch_p_relax(G_, p_.p, pOldRelax_.p, relaxPe_);
    applyBcP(bcP_, inP_, p_, pb_, vfP_, refP_, Ux_, Uy_, Uz_, Ubx_, Uby_, Ubz_, static_cast<float>(rho_), (comp_ ? rhof_.p : nullptr));
    launch_grad_scalar(G_, p_.p, pb_.p, gP_.p);
    launch_update_u(G_, Hx_.p, Hy_.p, Hz_.p, rAU_.p, gP_.p, Ux_.p, Uy_.p, Uz_.p);
    if (opt_.verbose && (debugStep_ > 0 ? curStep_ == debugStep_ : curStep_ <= 2)) {
        debugScalar("p after solve", p_);
        debugScalar("|gradP| comp", gP_);
        debugVec3("U after project", Ux_, Uy_, Uz_);
    }
    applyBcU(bcU_, inUx_, inUy_, inUz_, Ux_, Uy_, Uz_, Ubx_, Uby_, Ubz_, vfU_, rfx_, rfy_, rfz_, phi_, ugx_, ugy_, ugz_, (comp_ ? rhof_.p : nullptr));
}

void Simulation::turbulenceCorrect(bool finalOuter)
{
    G_ = buildGeomView();
    const float dt = static_cast<float>(dt_);
    gradUCompute();

    if (model_ == 1) {
        // 1. gradients and wall-cell omega
        applyBcScalar(bcK_, inK_, k_, kb_, vfK_, refK_, phi_);
        applyBcScalar(bcOm_, inOm_, om_, omb_, vfOm_, refOm_, phi_);
        launch_omega_wall_cells(G_, bcOm_.p, k_.p, static_cast<float>(nu_), om_.p);
        applyBcScalar(bcOm_, inOm_, om_, omb_, vfOm_, refOm_, phi_);
        launch_grad_scalar(G_, k_.p, kb_.p, gK_.p);
        launch_grad_scalar(G_, om_.p, omb_.p, gOm_.p);

        // 2. evaluate SST (uses lagged nut), then sources for omega
        launch_divu_abs(G_, phi_.p, phiG_.p, divU_.p, comp_ ? rhoThermo_.p : nullptr);
        launch_sst_eval(G_, k_.p, om_.p, nut_.p, gU_.p, gK_.p, gOm_.p, static_cast<float>(nu_),
                        nut2_.p, pk_.p, gamma_.p, beta_.p, alphaK_.p, alphaOmega_.p,
                        pom_.p, bso_.p, bo_.p, crossDiff_.p, gbyNu_.p, f23_.p, sqrtS2_.p);
        launch_sst_sources(G_, k_.p, om_.p, pk_.p, gamma_.p, beta_.p, pom_.p, bso_.p, bo_.p,
                           crossDiff_.p, gbyNu_.p, divU_.p, srcK_.p, sinkK_.p, srcOm_.p, sinkOm_.p);

        LduSolverParams prm;
        prm.maxIter = opt_.maxIterTurb;
        prm.tolerance = opt_.absTol;
        prm.relTol = finalOuter ? turbFinalRelTol_ : turbRelTol_;

        if (comp_) launch_div_arr(nFaces_, phi_.p, rhof_.p, phiVol_.p);
        // 3. omega equation
        launch_nu_plus_nut(alphaOmega_.p, nut_.p, static_cast<float>(nu_), diffCell_.p, nCells_);
        GpuS sOm = gpuS(om_, omo_, omo2_, omb_, vfOm_, refOm_);
        launch_scalar_assemble(G_, sOm, phi_.p, gOm_.p, diffCell_.p, nutB_.p, srcOm_.p, sinkOm_.p,
                               dt, backward_, steady_ ? relaxOme_ : 1.0f,
                               steady_ ? 1 : 0, scDiag_.p, scUpper_.p, scLower_.p, scRhs_.p,
                               comp_ ? rhoThermo_.p : nullptr, comp_ ? rhoOld_.p : nullptr,
                               cOm_.code, cOm_.k);
        launch_pin_omega_cells(G_, omWallCell_.p, k_.p, static_cast<float>(nu_),
                               scDiag_.p, scUpper_.p, scLower_.p, scRhs_.p);
        { LduSolveResult rOm = ldu_->bicgstab(scView_, om_.p, scRhs_.p, prm); lastOmResid_ = rOm.initialResidual; }
        launch_sst_bounds(G_, k_.p, om_.p, static_cast<float>(nu_), 1e-15f);
        applyBcScalar(bcOm_, inOm_, om_, omb_, vfOm_, refOm_, phi_);
        launch_grad_scalar(G_, om_.p, omb_.p, gOm_.p);

        // 4. k equation (sources use updated omega)
        launch_k_sources(G_, k_.p, om_.p, gbyNu_.p, nut_.p, divU_.p, srcK_.p, sinkK_.p);
        launch_nu_plus_nut(alphaK_.p, nut_.p, static_cast<float>(nu_), diffCell_.p, nCells_);
        GpuS sK = gpuS(k_, ko_, ko2_, kb_, vfK_, refK_);
        launch_scalar_assemble(G_, sK, phi_.p, gK_.p, diffCell_.p, nutB_.p, srcK_.p, sinkK_.p,
                               dt, backward_, steady_ ? relaxKe_ : 1.0f,
                               steady_ ? 1 : 0, scDiag_.p, scUpper_.p, scLower_.p, scRhs_.p,
                               comp_ ? rhoThermo_.p : nullptr, comp_ ? rhoOld_.p : nullptr,
                               cK_.code, cK_.k);
        { LduSolveResult rK = ldu_->bicgstab(scView_, k_.p, scRhs_.p, prm); lastKResid_ = rK.initialResidual; }
        launch_sst_bounds(G_, k_.p, om_.p, static_cast<float>(nu_), 1e-15f);
        applyBcScalar(bcK_, inK_, k_, kb_, vfK_, refK_, phi_);
        launch_grad_scalar(G_, k_.p, kb_.p, gK_.p);
        launch_grad_scalar(G_, om_.p, omb_.p, gOm_.p);

        // 5. OpenFOAM correctNut(S2, F23) after both solves, with F23/S2 from BEFORE the solves
        launch_nut_final(G_, k_.p, om_.p, f23_.p, sqrtS2_.p, 0.31f, 1.0f, nut2_.p);
        std::swap(nut_, nut2_);
        launch_nut_boundary(G_, bcNut_.p, nut_.p, k_.p, static_cast<float>(nu_), Ux_.p, Uy_.p, Uz_.p, Ubx_.p, Uby_.p, Ubz_.p, nutB_.p, ksB_.p, csB_.p);
    } else if (model_ == 4) {
        // Standard k-epsilon (OpenFOAM-12 kEpsilon): Cmu=0.09, C1=1.44, C2=1.92,
        // C3=0, sigmak=1.0, sigmaEps=1.3; nut = Cmu*k^2/epsilon.
        applyBcScalar(bcK_, inK_, k_, kb_, vfK_, refK_, phi_);
        applyBcScalar(bcEps_, inEps_, eps_, epsb_, vfEps_, refEps_, phi_);

        // 1. production G = nut*GbyNu, then epsilonWallFunction wall-cell eps/G
        launch_ke_eval(G_, gU_.p, nut_.p, gbyNu_.p, pk_.p);
        launch_ke_wall_cells(G_, bcEps_.p, k_.p, eps_.p, nutB_.p, Ux_.p, Uy_.p, Uz_.p,
                             Ubx_.p, Uby_.p, Ubz_.p, static_cast<float>(nu_), pk_.p);
        applyBcScalar(bcEps_, inEps_, eps_, epsb_, vfEps_, refEps_, phi_);
        launch_grad_scalar(G_, k_.p, kb_.p, gK_.p);
        launch_grad_scalar(G_, eps_.p, epsb_.p, gEps_.p);

        // 2. sources (epsilon uses the lagged eps and k; k is recomputed after the eps solve)
        launch_divu_abs(G_, phi_.p, phiG_.p, divU_.p, comp_ ? rhoThermo_.p : nullptr);
        launch_ke_eps_sources(G_, k_.p, eps_.p, pk_.p, divU_.p, srcEps_.p, sinkEps_.p, 1.44f, 1.92f, 0.0f);
        launch_fill(alphaK_.p, 1.0f, nCells_);                 // 1/sigma_k
        launch_fill(alphaOmega_.p, 1.0f / 1.3f, nCells_);       // 1/sigma_eps (reuses the omega diffusion slot)

        LduSolverParams prmE;
        prmE.maxIter = opt_.maxIterTurb;
        prmE.tolerance = opt_.absTol;
        prmE.relTol = finalOuter ? epsFinalRelTol_ : epsRelTol_;
        LduSolverParams prm;
        prm.maxIter = opt_.maxIterTurb;
        prm.tolerance = opt_.absTol;
        prm.relTol = finalOuter ? turbFinalRelTol_ : turbRelTol_;

        if (comp_) launch_div_arr(nFaces_, phi_.p, rhof_.p, phiVol_.p);

        // 3. epsilon equation
        launch_nu_plus_nut(alphaOmega_.p, nut_.p, static_cast<float>(nu_), diffCell_.p, nCells_);
        GpuS sEps = gpuS(eps_, epso_, epso2_, epsb_, vfEps_, refEps_);
        launch_scalar_assemble(G_, sEps, phi_.p, gEps_.p, diffCell_.p, nutB_.p, srcEps_.p, sinkEps_.p,
                               dt, backward_, steady_ ? relaxEpse_ : 1.0f,
                               steady_ ? 1 : 0, scDiag_.p, scUpper_.p, scLower_.p, scRhs_.p,
                               comp_ ? rhoThermo_.p : nullptr, comp_ ? rhoOld_.p : nullptr,
                               cEps_.code, cEps_.k);
        launch_pin_epsilon_cells(G_, omWallCell_.p, k_.p, static_cast<float>(nu_),
                                 scDiag_.p, scUpper_.p, scLower_.p, scRhs_.p);
        { LduSolveResult rE = ldu_->bicgstab(scView_, eps_.p, scRhs_.p, prmE); lastEpsResid_ = rE.initialResidual; }
        launch_ke_bounds(G_, k_.p, eps_.p, static_cast<float>(nu_), 1e-15f);
        applyBcScalar(bcEps_, inEps_, eps_, epsb_, vfEps_, refEps_, phi_);
        launch_grad_scalar(G_, eps_.p, epsb_.p, gEps_.p);

        // 4. k equation (sources use the updated epsilon)
        launch_ke_k_sources(G_, k_.p, eps_.p, pk_.p, divU_.p, srcK_.p, sinkK_.p);
        launch_nu_plus_nut(alphaK_.p, nut_.p, static_cast<float>(nu_), diffCell_.p, nCells_);
        GpuS sK = gpuS(k_, ko_, ko2_, kb_, vfK_, refK_);
        launch_scalar_assemble(G_, sK, phi_.p, gK_.p, diffCell_.p, nutB_.p, srcK_.p, sinkK_.p,
                               dt, backward_, steady_ ? relaxKe_ : 1.0f,
                               steady_ ? 1 : 0, scDiag_.p, scUpper_.p, scLower_.p, scRhs_.p,
                               comp_ ? rhoThermo_.p : nullptr, comp_ ? rhoOld_.p : nullptr,
                               cK_.code, cK_.k);
        { LduSolveResult rK = ldu_->bicgstab(scView_, k_.p, scRhs_.p, prm); lastKResid_ = rK.initialResidual; }
        launch_ke_bounds(G_, k_.p, eps_.p, static_cast<float>(nu_), 1e-15f);
        applyBcScalar(bcK_, inK_, k_, kb_, vfK_, refK_, phi_);
        launch_grad_scalar(G_, k_.p, kb_.p, gK_.p);

        // 5. nut = Cmu*k^2/eps (correctNut)
        launch_ke_nut(G_, k_.p, eps_.p, nut2_.p);
        std::swap(nut_, nut2_);
        launch_nut_boundary(G_, bcNut_.p, nut_.p, k_.p, static_cast<float>(nu_), Ux_.p, Uy_.p, Uz_.p,
                            Ubx_.p, Uby_.p, Ubz_.p, nutB_.p, ksB_.p, csB_.p);
    } else if (model_ == 5) {
        // Spalart-Allmaras (OpenFOAM-12 SpalartAllmaras, freestream/trim-free: no ft1/ft2 trip terms).
        // nut = fv1*nuTilda; the nuTilda equation is assembled by scalar_assemble using
        // div(phi,nuTilda) for the optional limited-convection deferred correction.
        applyBcScalar(bcNuT_, inNuT_, nuT_, nuTb_, vfNuT_, refNuT_, phi_);
        launch_sa_bound(G_, nuT_.p);
        applyBcScalar(bcNuT_, inNuT_, nuT_, nuTb_, vfNuT_, refNuT_, phi_);
        launch_grad_scalar(G_, nuT_.p, nuTb_.p, gNuT_.p);

        launch_sa_eval(G_, nuT_.p, gU_.p, gNuT_.p, static_cast<float>(nu_),
                       nut2_.p, srcNuT_.p, sinkNuT_.p, diffCell_.p);

        LduSolverParams prm;
        prm.maxIter = opt_.maxIterTurb;
        prm.tolerance = opt_.absTol;
        prm.relTol = finalOuter ? nuTFinalRelTol_ : nuTRelTol_;
        if (comp_) launch_div_arr(nFaces_, phi_.p, rhof_.p, phiVol_.p);

        GpuS sNuT = gpuS(nuT_, nuTo_, nuTo2_, nuTb_, vfNuT_, refNuT_);
        launch_scalar_assemble(G_, sNuT, phi_.p, gNuT_.p, diffCell_.p, nutB_.p, srcNuT_.p, sinkNuT_.p,
                               dt, backward_, steady_ ? relaxNuTe_ : 1.0f,
                               steady_ ? 1 : 0, scDiag_.p, scUpper_.p, scLower_.p, scRhs_.p,
                               comp_ ? rhoThermo_.p : nullptr, comp_ ? rhoOld_.p : nullptr,
                               cNuT_.code, cNuT_.k);
        { LduSolveResult rN = ldu_->bicgstab(scView_, nuT_.p, scRhs_.p, prm); lastKResid_ = rN.initialResidual; }
        launch_sa_bound(G_, nuT_.p);
        applyBcScalar(bcNuT_, inNuT_, nuT_, nuTb_, vfNuT_, refNuT_, phi_);
        launch_grad_scalar(G_, nuT_.p, nuTb_.p, gNuT_.p);

        std::swap(nut_, nut2_);
        launch_nut_boundary(G_, bcNut_.p, nut_.p, k_.p, static_cast<float>(nu_), Ux_.p, Uy_.p, Uz_.p,
                            Ubx_.p, Uby_.p, Ubz_.p, nutB_.p, ksB_.p, csB_.p);
    } else if (model_ == 2 || model_ == 3) {
        lesUpdate();
    }
}

void Simulation::debugScalar(const char* name, const DBuf<float>& b)
{
    if (!opt_.verbose || (debugStep_ > 0 ? curStep_ != debugStep_ : curStep_ > 2)) return;
    std::vector<float> h(b.n);
    b.dl(h.data());
    double mx = 0.0, mn = 1e300, sum = 0.0; int bad = 0;
    for (float v : h) {
        if (!std::isfinite(v)) { ++bad; continue; }
        mx = std::max(mx, std::fabs((double)v)); mn = std::min(mn, std::fabs((double)v)); sum += v;
    }
    std::printf("    [%s] max|.|=%.4g min|.|=%.4g mean=%.4g bad=%d\n", name, mx, mn, sum / std::max<size_t>(1, h.size()), bad);
}

void Simulation::debugVec3(const char* name, const DBuf<float>& x, const DBuf<float>& y, const DBuf<float>& z)
{
    if (!opt_.verbose || (debugStep_ > 0 ? curStep_ != debugStep_ : curStep_ > 2)) return;
    std::vector<float> hx(x.n), hy(y.n), hz(z.n);
    x.dl(hx.data()); y.dl(hy.data()); z.dl(hz.data());
    double mx = 0.0, sum = 0.0; int bad = 0;
    for (size_t i = 0; i < hx.size(); ++i) {
        const double u = std::sqrt((double)hx[i] * hx[i] + (double)hy[i] * hy[i] + (double)hz[i] * hz[i]);
        if (!std::isfinite(u)) { ++bad; continue; }
        mx = std::max(mx, u); sum += u;
    }
    std::printf("    [%s] max=%.4g mean=%.4g bad=%d\n", name, mx, sum / std::max<size_t>(1, hx.size()), bad);
}

void Simulation::computeForces(double& CL, double& CD, double& Cm)
{
    CL = CD = Cm = 0.0;
    if (!force_.enabled || nBF_ <= 0) return;
    G_ = buildGeomView();
    if (model_ != 1) gradUCompute();   // kOmegaSST path already recomputed gradU for the final U
    launch_force_faces(G_, pb_.p, Ux_.p, Uy_.p, Uz_.p, Ubx_.p, Uby_.p, Ubz_.p,
                       gU_.p, nuEff_.p, nutB_.p, static_cast<float>(nu_),
                       static_cast<float>(rho_), cofR_.p, forceMask_.p, 0,
                       fx_.p, fy_.p, fz_.p, mx_.p, my_.p, mz_.p, comp_ ? rhoThermo_.p : nullptr);
    std::vector<int> mask;
    std::vector<float> FX, FY, FZ, MX, MY, MZ;
    launch_force_sum(fx_.p, fy_.p, fz_.p, mx_.p, my_.p, mz_.p, nBF_, forceSum_.p);
    float s6[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    forceSum_.dl(s6);
    const double Fx = s6[0], Fy = s6[1], Fz = s6[2], Mx = s6[3], My = s6[4], Mz = s6[5];
    const double u2 = force_.magUInf > 0.0 ? force_.magUInf : magUInf_;
    const double q = 0.5 * force_.rhoInf * u2 * u2;
    const double Aref = force_.Aref > 0.0 ? force_.Aref : 1.0;
    const double lRef = force_.lRef > 0.0 ? force_.lRef : 1.0;
    if (q > 0.0) {
        CL = (Fx * force_.liftDir.x + Fy * force_.liftDir.y + Fz * force_.liftDir.z) / (q * Aref);
        CD = (Fx * force_.dragDir.x + Fy * force_.dragDir.y + Fz * force_.dragDir.z) / (q * Aref);
        Cm = (Mx * force_.pitchAxis.x + My * force_.pitchAxis.y + Mz * force_.pitchAxis.z) / (q * Aref * lRef);
    }
    // ---- per-patch force/moment split + face-level p CSV (env FVMCFD_PATCHFORCES=1) ----
    if (std::getenv("FVMCFD_PATCHFORCES")) {
        const std::string base = opt_.outJson.empty() ? std::string(".")
            : std::filesystem::path(opt_.outJson).parent_path().string();
        if (!base.empty()) std::filesystem::create_directories(base);
        const std::string csv = base + "/patch_forces.csv";
        std::ofstream pf(csv, curStep_ == 1 ? std::ios::out : std::ios::app);
        if (curStep_ == 1)
            pf << "step,t,patch,fx_p,fy_p,fz_p,mx_p,my_p,mz_p,fx_v,fy_v,fz_v,mx_v,my_v,mz_v\n";
        const int nb = nBF_;
        std::vector<double> Pv(6 * (size_t)nb), Vv(6 * (size_t)nb);
        DBuf<int> maskAll;
        maskAll.alloc(nb);
        hipMemset(maskAll.p, 1, nb * sizeof(int));   // non-zero ints => include ALL boundary faces
        for (int mode = 1; mode <= 2; ++mode) {
            launch_force_faces(G_, pb_.p, Ux_.p, Uy_.p, Uz_.p, Ubx_.p, Uby_.p, Ubz_.p,
                               gU_.p, nuEff_.p, nutB_.p, static_cast<float>(nu_),
                               static_cast<float>(rho_), cofR_.p, maskAll.p, mode,
                               fx_.p, fy_.p, fz_.p, mx_.p, my_.p, mz_.p, comp_ ? rhoThermo_.p : nullptr);
            std::vector<float> hx(nb), hy(nb), hz(nb), hmx(nb), hmy(nb), hmz(nb);
            fx_.dl(hx.data()); fy_.dl(hy.data()); fz_.dl(hz.data());
            mx_.dl(hmx.data()); my_.dl(hmy.data()); mz_.dl(hmz.data());
            std::vector<double>& dstv = (mode == 1 ? Pv : Vv);
            for (int kk = 0; kk < nb; ++kk) {
                double* d = &dstv[6 * (size_t)kk];
                d[0] = hx[kk]; d[1] = hy[kk]; d[2] = hz[kk];
                d[3] = hmx[kk]; d[4] = hmy[kk]; d[5] = hmz[kk];
            }
        }
        const double tNow = steady_ ? startTime_ + static_cast<double>(curStep_) : curTime_;
        for (const auto& patch : fc_.mesh.patches) {
            double fp[6] = {0, 0, 0, 0, 0, 0}, fv[6] = {0, 0, 0, 0, 0, 0};
            for (int kk = 0; kk < patch.nFaces; ++kk) {
                const int bf = patch.startFace - nInt_ + kk;
                if (bf < 0 || bf >= nb) continue;
                for (int j = 0; j < 6; ++j) { fp[j] += Pv[6 * (size_t)bf + j]; fv[j] += Vv[6 * (size_t)bf + j]; }
            }
            pf << curStep_ << "," << tNow << "," << patch.name;
            for (int j = 0; j < 6; ++j) pf << "," << fp[j];
            for (int j = 0; j < 6; ++j) pf << "," << fv[j];
            pf << "\n";
        }
        if (curStep_ == steps_) {
            std::vector<float> hpb(nb);
            pb_.dl(hpb.data());
            for (const auto& patch : fc_.mesh.patches) {
                std::ofstream f(base + "/face_p_" + patch.name + ".csv");
                f << "x,y,z,area,p,Sfx,Sfy,Sfz\n";
                for (int kk = 0; kk < patch.nFaces; ++kk) {
                    const int f2 = patch.startFace + kk;
                    const int bf = f2 - nInt_;
                    const Vec3& c = mg_.faceCentre[f2];
                    const Vec3& S = mg_.faceArea[f2];
                    f << c.x << "," << c.y << "," << c.z << "," << mg_.magSf[f2] << "," << hpb[bf]
                      << "," << S.x << "," << S.y << "," << S.z << "\n";
                }
            }
        }
    }
    if (opt_.verbose && curStep_ <= 30) {
        for (int mode = 1; mode <= 2; ++mode) {
            launch_force_faces(G_, pb_.p, Ux_.p, Uy_.p, Uz_.p, Ubx_.p, Uby_.p, Ubz_.p,
                               gU_.p, nuEff_.p, nutB_.p, static_cast<float>(nu_),
                               static_cast<float>(rho_), cofR_.p, forceMask_.p, mode,
                               fx_.p, fy_.p, fz_.p, mx_.p, my_.p, mz_.p, comp_ ? rhoThermo_.p : nullptr);
            launch_force_sum(fx_.p, fy_.p, fz_.p, mx_.p, my_.p, mz_.p, nBF_, forceSum_.p);
            float v6[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            forceSum_.dl(v6);
            const double a = v6[0], b = v6[1], c = v6[2];
            const double lift = a * force_.liftDir.x + b * force_.liftDir.y + c * force_.liftDir.z;
            const double drag = a * force_.dragDir.x + b * force_.dragDir.y + c * force_.dragDir.z;
            std::printf("    [force %s] CL=%.5f CD=%.5f\n", mode == 1 ? "pressure" : "viscous",
                        lift / (q * Aref), drag / (q * Aref));
        }
        // restore total arrays for the caller's series (not needed further; recomputed next step)
    }
}

void Simulation::sampleProbes(double t)
{
    if (!fc_.probes.enabled || probeCell_.empty()) return;
    if (!probeFile_.is_open()) return;
    std::vector<float> ux(nCells_), uy(nCells_), uz(nCells_), pp(nCells_), tv;
    Ux_.dl(ux.data()); Uy_.dl(uy.data()); Uz_.dl(uz.data()); p_.dl(pp.data());
    if (haveT_) { tv.resize(nCells_); T_.dl(tv.data()); }
    probeFile_ << t;
    for (size_t k = 0; k < probeCell_.size(); ++k) {
        const int c = probeCell_[k];
        probeFile_ << ',' << ux[c] << ',' << uy[c] << ',' << uz[c] << ',' << pp[c] << ','
                   << (haveT_ ? tv[c] : 0.0f);
    }
    probeFile_ << '\n';
}

void Simulation::writeProfiles()
{
    if (nCells_ <= 0) return;
    std::vector<float> hx(nCells_), hy(nCells_);
    Ux_.dl(hx.data());
    Uy_.dl(hy.data());
    double xmin = 1e300, xmax = -1e300, ymin = 1e300, ymax = -1e300;
    for (const auto& c : mg_.cellCentre) {
        xmin = std::min(xmin, c.x); xmax = std::max(xmax, c.x);
        ymin = std::min(ymin, c.y); ymax = std::max(ymax, c.y);
    }
    const double xmid = 0.5 * (xmin + xmax), ymid = 0.5 * (ymin + ymax);
    std::map<long long, std::pair<double, int>> col, row;
    for (int i = 0; i < nCells_; ++i) {
        const Vec3& c = mg_.cellCentre[i];
        const long long ky = std::llround(c.y / 1e-6);
        const auto it = col.find(ky);
        const double d = std::fabs(c.x - xmid);
        if (it == col.end() || d < it->second.first) col[ky] = {d, i};
        const long long kx = std::llround(c.x / 1e-6);
        const auto it2 = row.find(kx);
        const double d2 = std::fabs(c.y - ymid);
        if (it2 == row.end() || d2 < it2->second.first) row[kx] = {d2, i};
    }
    const std::filesystem::path dir = std::filesystem::path(opt_.outJson).parent_path();
    if (!dir.empty()) std::filesystem::create_directories(dir);
    {
        std::ofstream f(dir / "profile_u.csv");
        f << "y,u\n";
        for (const auto& kv : col) {
            const int i = kv.second.second;
            f << mg_.cellCentre[i].y << "," << hx[i] << "\n";
        }
    }
    {
        std::ofstream f(dir / "profile_v.csv");
        f << "x,v\n";
        for (const auto& kv : row) {
            const int i = kv.second.second;
            f << mg_.cellCentre[i].x << "," << hy[i] << "\n";
        }
    }
}

// Writes the mesh in OpenFOAM ASCII polyMesh format (points/faces/owner/neighbour/boundary).
void Simulation::writePolyMesh(const std::filesystem::path& dir)
{
    namespace fs = std::filesystem;
    fs::create_directories(dir);
    auto hdr = [](std::ofstream& f, const char* cls, const char* obj) {
        f << "FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       " << cls
          << ";\n    location    \"constant/polyMesh\";\n    object      " << obj << ";\n}\n\n";
    };
    const PolyMesh& m = fc_.mesh;
    {
        std::ofstream f(dir / "points");
        hdr(f, "vectorField", "points");
        f << m.points.size() << "\n(\n";
        for (const auto& p : m.points) f << '(' << p.x << ' ' << p.y << ' ' << p.z << ")\n";
        f << ")\n";
    }
    {
        std::ofstream f(dir / "faces");
        hdr(f, "faceList", "faces");
        f << m.nFaces << "\n(\n";
        for (int i = 0; i < m.nFaces; ++i) {
            const int s = m.faceStart[i], e = m.faceStart[i + 1];
            f << (e - s) << '(';
            for (int k = s; k < e; ++k) f << m.faceVerts[k] << (k + 1 < e ? ' ' : ' ');
            f << ")\n";
        }
        f << ")\n";
    }
    {
        std::ofstream f(dir / "owner");
        hdr(f, "labelList", "owner");
        f << m.nFaces << "\n(\n";
        for (int i = 0; i < m.nFaces; ++i) f << m.owner[i] << '\n';
        f << ")\n";
    }
    {
        std::ofstream f(dir / "neighbour");
        hdr(f, "labelList", "neighbour");
        f << m.nInternalFaces << "\n(\n";
        for (int i = 0; i < m.nInternalFaces; ++i) f << m.neighbour[i] << '\n';
        f << ")\n";
    }
    {
        std::ofstream f(dir / "boundary");
        hdr(f, "polyBoundaryMesh", "boundary");
        f << m.patches.size() << "\n(\n";
        for (const auto& P : m.patches) {
            f << "    " << P.name << "\n    {\n        type            " << P.type
              << ";\n        nFaces          " << P.nFaces << ";\n        startFace       "
              << P.startFace << ";\n    }\n";
        }
        f << ")\n";
    }
    if (!m.faceShift.empty()) {
        std::ofstream f(dir / "faceShift");
        hdr(f, "vectorField", "faceShift");
        f << m.faceShift.size() << "\n(\n";
        for (const auto& sh : m.faceShift) f << '(' << sh.x << ' ' << sh.y << ' ' << sh.z << ")\n";
        f << ")\n";
    }
    if (!m.faceRotAngle.empty()) {
        std::ofstream f(dir / "faceRot");
        hdr(f, "vectorField", "faceRot");
        f << m.faceRotAngle.size() << "\n(\n";
        for (size_t i = 0; i < m.faceRotAngle.size(); ++i) {
            const Vec3& A = i < m.faceRotAxis.size() ? m.faceRotAxis[i] : Vec3{0, 0, 0};
            const Vec3& C = i < m.faceRotCentre.size() ? m.faceRotCentre[i] : Vec3{0, 0, 0};
            f << '(' << A.x << ' ' << A.y << ' ' << A.z << ' ' << C.x << ' ' << C.y << ' ' << C.z << ' '
              << m.faceRotAngle[i] << ")\n";
        }
        f << ")\n";
    }

}

// Makes <dir> a self-contained restart case: copies system/ and constant dictionaries
// from the source case and writes the polyMesh (fields are written per time by writeFields).
void Simulation::prepareFieldsDir(const std::string& dir)
{
    namespace fs = std::filesystem;
    const fs::path base(dir);
    fs::create_directories(base);
    std::error_code ec;
    const fs::path src(fc_.caseDir);
    bool same = false;
    if (fs::exists(src, ec)) same = fs::equivalent(base, src, ec);
    if (!same) {
        for (const char* sub : {"system", "constant"}) {
            const fs::path s = src / sub;
            const fs::path d = base / sub;
            fs::create_directories(d, ec);
            if (fs::exists(s, ec)) {
                for (const auto& e : fs::directory_iterator(s, ec)) {
                    if (!e.is_regular_file()) continue;
                    fs::copy_file(e.path(), d / e.path().filename(),
                                  fs::copy_options::overwrite_existing, ec);
                }
            }
        }
        writePolyMesh(base / "constant" / "polyMesh");
    }
    fieldsPrepared_ = true;
}

// Writes an OpenFOAM-readable time directory (U, p, and k/omega/nut for SST). Boundary
// entries keep the case's BC types; only the 'value' entries are replaced by the current
// face values (freestreamValue/inletValue/refValue/... come from the case/CLI references).
void Simulation::writeFields(const std::string& dir, double time)
{
    if (!fieldsPrepared_) prepareFieldsDir(dir);
    char tbuf[32];
    std::snprintf(tbuf, sizeof(tbuf), "%.6g", time);
    const std::filesystem::path out = std::filesystem::path(dir) / tbuf;
    std::filesystem::create_directories(out);
    std::vector<float> ux(nCells_), uy(nCells_), uz(nCells_), pp(nCells_), kk, oo, nutv;
    std::vector<float> Tv, Tbv, iTv;
    Ux_.dl(ux.data()); Uy_.dl(uy.data()); Uz_.dl(uz.data()); p_.dl(pp.data());
    std::vector<float> ubx(nBF_), uby(nBF_), ubz(nBF_), pbv(nBF_), kbv, obv, nutbv;
    Ubx_.dl(ubx.data()); Uby_.dl(uby.data()); Ubz_.dl(ubz.data()); pb_.dl(pbv.data());
    std::vector<float> iux(nBF_), iuy(nBF_), iuz(nBF_), ip(nBF_), ik, io;
    inUx_.dl(iux.data()); inUy_.dl(iuy.data()); inUz_.dl(iuz.data()); inP_.dl(ip.data());
    if (model_ == 1 || model_ == 4) {
        kk.resize(nCells_); oo.resize(nCells_);
        kbv.resize(nBF_); obv.resize(nBF_);
        ik.resize(nBF_); io.resize(nBF_);
        k_.dl(kk.data()); kb_.dl(kbv.data()); inK_.dl(ik.data());
        if (model_ == 1) { om_.dl(oo.data()); omb_.dl(obv.data()); inOm_.dl(io.data()); }
        else { eps_.dl(oo.data()); epsb_.dl(obv.data()); inEps_.dl(io.data()); }
    }
    std::vector<float> ntTv, ntTbv, ntTiv;
    if (model_ == 5) {
        ntTv.resize(nCells_); ntTbv.resize(nBF_); ntTiv.resize(nBF_);
        nuT_.dl(ntTv.data()); nuTb_.dl(ntTbv.data()); inNuT_.dl(ntTiv.data());
    }
    if (model_ >= 1) {
        nutv.resize(nCells_); nutbv.resize(nBF_);
        nut_.dl(nutv.data()); nutB_.dl(nutbv.data());
    }
    if (haveT_) {
        Tv.resize(nCells_); Tbv.resize(nBF_); iTv.resize(nBF_);
        T_.dl(Tv.data()); Tb_.dl(Tbv.data()); inT_.dl(iTv.data());
    }
    std::vector<float> rhov;
    if (fc_.haveThermo) { rhov.resize(nCells_); rhoThermo_.dl(rhov.data()); }
    auto hdr = [&](std::ofstream& f, const char* cls, const char* obj, const char* dims) {
        f << "FoamFile\n{\n    format ascii;\n    class " << cls << ";\n    location \"" << tbuf
          << "\";\n    object " << obj << ";\n}\n\ndimensions " << dims << ";\n";
    };
    auto writeField = [&](const char* name, const FieldData& srcField, const char* cls, const char* dims,
                          int nComp, const std::vector<float>& cellX, const std::vector<float>& cellY,
                          const std::vector<float>& cellZ, const std::vector<float>& bX,
                          const std::vector<float>& bY, const std::vector<float>& bZ,
                          const std::vector<float>& rX, const std::vector<float>& rY,
                          const std::vector<float>& rZ) {
        const char* lt = nComp == 3 ? "vector" : "scalar";
        std::ofstream f(out / name);
        hdr(f, cls, name, dims);
        f << "internalField nonuniform List<" << lt << "> " << nCells_ << "\n(\n";
        if (nComp == 3) {
            for (int i = 0; i < nCells_; ++i) f << '(' << cellX[i] << ' ' << cellY[i] << ' ' << cellZ[i] << ")\n";
        } else {
            for (int i = 0; i < nCells_; ++i) f << cellX[i] << '\n';
        }
        f << ");\nboundaryField\n{\n";
        for (size_t pi = 0; pi < fc_.mesh.patches.size(); ++pi) {
            const auto& P = fc_.mesh.patches[pi];
            f << "    " << P.name << "\n    {\n";
            const bool isPatchEmpty = lowerStr(P.type) == "empty";
            if (isPatchEmpty) {
                f << "        type empty;\n    }\n";
                continue;
            }
            const PatchFieldData* pf = (pi < srcField.bc.size()) ? &srcField.bc[pi] : nullptr;
            std::string type = pf ? pf->type : std::string();
            if (type.empty() || lowerStr(type) == "empty") type = "zeroGradient";
            f << "        type " << type << ";\n";
            const int off = P.startFace - nInt_;
            auto writeCur = [&](const char* key, const std::vector<float>& vx, const std::vector<float>& vy,
                                const std::vector<float>& vz) {
                f << "        " << key << " nonuniform List<" << lt << "> " << P.nFaces << "\n        (\n";
                if (nComp == 3) {
                    for (int k = 0; k < P.nFaces; ++k) {
                        const int b = off + k;
                        f << '(' << vx[b] << ' ' << vy[b] << ' ' << vz[b] << ")\n";
                    }
                } else {
                    for (int k = 0; k < P.nFaces; ++k) f << vx[off + k] << '\n';
                }
                f << "        );\n";
            };
            auto writeOrig = [&](const char* key, const std::vector<double>& d) {
                if (d.size() < static_cast<size_t>(P.nFaces) * nComp) return;
                f << "        " << key << " nonuniform List<" << lt << "> " << P.nFaces << "\n        (\n";
                if (nComp == 3) {
                    for (int k = 0; k < P.nFaces; ++k) {
                        f << '(' << d[static_cast<size_t>(k) * 3 + 0] << ' ' << d[static_cast<size_t>(k) * 3 + 1]
                          << ' ' << d[static_cast<size_t>(k) * 3 + 2] << ")\n";
                    }
                } else {
                    for (int k = 0; k < P.nFaces; ++k) f << d[static_cast<size_t>(k)] << '\n';
                }
                f << "        );\n";
            };
            const std::string ty = lowerStr(type);
            // Reference value for freestream-type BCs: freestreamValue for U / p. For p the
            // source file has no freestreamValue (the reference is its initial `value`, e.g.
            // p=0), so it must be written explicitly or a restart would use the current p.
            if (pf && !pf->freestreamValue.empty()) writeCur("freestreamValue", rX, rY, rZ);
            else if (ty.find("freestream") != std::string::npos) writeCur("freestreamValue", rX, rY, rZ);
            if (pf && !pf->inletValue.empty()) writeCur("inletValue", rX, rY, rZ);
            if (pf && !pf->refValue.empty()) writeOrig("refValue", pf->refValue);
            if (pf && !pf->refGrad.empty()) writeOrig("refGradient", pf->refGrad);
            if (pf && !pf->valueFraction.empty()) writeOrig("valueFraction", pf->valueFraction);
            const bool needsValue = (pf && !pf->value.empty()) || ty.find("fixedvalue") != std::string::npos ||
                                    ty.find("movingwallvelocity") != std::string::npos ||
                                    ty.find("freestream") != std::string::npos ||
                                    ty.find("inletoutlet") != std::string::npos ||
                                    ty.find("wallfunction") != std::string::npos;
            if (needsValue) writeCur("value", bX, bY, bZ);
            f << "    }\n";
        }
        f << "}\n";
    };
    std::vector<float> zero3(nBF_, 0.0f);
    const FieldData emptyField;
    writeField("U", fc_.U.present ? fc_.U : emptyField, "volVectorField", "[0 1 -1 0 0 0 0]", 3,
               ux, uy, uz, ubx, uby, ubz, iux, iuy, iuz);
    writeField("p", fc_.p.present ? fc_.p : emptyField, "volScalarField", "[0 2 -2 0 0 0 0]", 1,
               pp, zero3, zero3, pbv, zero3, zero3, ip, zero3, zero3);
    if (model_ == 1 || model_ == 4) {
        writeField("k", fc_.k.present ? fc_.k : emptyField, "volScalarField", "[0 2 -2 0 0 0 0]", 1,
                   kk, zero3, zero3, kbv, zero3, zero3, ik, zero3, zero3);
        if (model_ == 1) {
            writeField("omega", fc_.omega.present ? fc_.omega : emptyField, "volScalarField", "[0 0 -1 0 0 0 0]", 1,
                       oo, zero3, zero3, obv, zero3, zero3, io, zero3, zero3);
        } else {
            writeField("epsilon", fc_.epsilon.present ? fc_.epsilon : emptyField, "volScalarField", "[0 2 -3 0 0 0 0]", 1,
                       oo, zero3, zero3, obv, zero3, zero3, io, zero3, zero3);
        }
    }
    if (model_ == 5) {
        writeField("nuTilda", fc_.nuTilda.present ? fc_.nuTilda : emptyField, "volScalarField", "[0 2 -1 0 0 0 0]", 1,
                   ntTv, zero3, zero3, ntTbv, zero3, zero3, ntTiv, zero3, zero3);
    }
    if (model_ >= 1) {
        // SST and LES both write nut (LES has no k/omega transport equations).
        writeField("nut", fc_.nut.present ? fc_.nut : emptyField, "volScalarField", "[0 2 -1 0 0 0 0]", 1,
                   nutv, zero3, zero3, nutbv, zero3, zero3, zero3, zero3, zero3);
    }
    if (haveT_) {
        writeField("T", fc_.T.present ? fc_.T : emptyField, "volScalarField", "[0 0 0 1 0 0 0 0]", 1,
                   Tv, zero3, zero3, Tbv, zero3, zero3, iTv, zero3, zero3);
    }
    if (fc_.haveThermo) {
        writeField("rho", fc_.T.present ? fc_.T : emptyField, "volScalarField", "[1 -3 0 0 0 0 0]", 1,
                   rhov, zero3, zero3, Tbv, zero3, zero3, iTv, zero3, zero3);
    }
    // phi (relative face flux): lets a restart continue with the exact pressure-corrected
    // flux (OpenFOAM-style surfaceScalarField; internalField is what our reader uses).
    {
        std::vector<float> ph(nFaces_);
        phi_.dl(ph.data());
        std::ofstream f(out / "phi");
        f << "FoamFile\n{\n    format ascii;\n    class surfaceScalarField;\n    location \"" << tbuf
          << "\";\n    object phi;\n}\n\ndimensions "
          << (comp_ ? "[1 0 -1 0 0 0 0]" : "[0 3 -1 0 0 0 0]")
          << ";\ninternalField nonuniform List<scalar> " << nInt_ << "\n(\n";
        for (int i = 0; i < nInt_; ++i) f << ph[i] << '\n';
        f << ");\nboundaryField\n{\n";
        for (const auto& P : fc_.mesh.patches) {
            f << "    " << P.name << "\n    {\n";
            if (lowerStr(P.type) == "empty") {
                f << "        type empty;\n    }\n";
                continue;
            }
            const int off = P.startFace - nInt_;
            (void)off;
            f << "        type calculated;\n        value nonuniform List<scalar> " << P.nFaces
              << "\n        (\n";
            // ph is the full face array (internal first, then boundary): index by mesh face.
            for (int k = 0; k < P.nFaces; ++k) f << ph[P.startFace + k] << '\n';
            f << "        );\n    }\n";
        }
        f << "}\n";
    }
}

// Reads a surfaceScalarField 'phi' written by writeFields: internalField has nInternalFaces
// values (OpenFOAM layout), boundaryField patches carry the boundary-face values. Returns
// the full nFaces array (internal first, then patch faces in mesh order).
static bool readSurfaceScalar(const std::string& path, const PolyMesh& mesh, std::vector<float>& out)
{
    std::ifstream f(path);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string s = ss.str();
    const size_t i = s.find("internalField");
    if (i == std::string::npos) return false;
    out.assign(static_cast<size_t>(mesh.nFaces), 0.0f);
    // internal field
    {
        const size_t lp = s.find('(', i);
        if (lp == std::string::npos) return false;
        std::istringstream is(s.substr(lp + 1));
        double v;
        int k = 0;
        while (k < mesh.nInternalFaces && is >> v) out[static_cast<size_t>(k++)] = static_cast<float>(v);
        if (k != mesh.nInternalFaces) return false;
    }
    // boundary patches: locate each patch block after boundaryField and read its value list
    const size_t bf = s.find("boundaryField", i);
    if (bf == std::string::npos) return false;
    for (const auto& P : mesh.patches) {
        const size_t np = s.find("\n    " + P.name + "\n", bf);
        if (np == std::string::npos) continue;
        const size_t lb = s.find('{', np);
        const size_t le = s.find('}', lb);
        if (lb == std::string::npos || le == std::string::npos) continue;
        const std::string block = s.substr(lb, le - lb);
        const int off = P.startFace;
        const size_t vp = block.find("value");
        if (vp == std::string::npos) continue;
        const size_t nn = block.find("nonuniform", vp);
        const size_t lpp = block.find('(', vp);
        if (nn != std::string::npos && lpp != std::string::npos) {
            std::istringstream is(block.substr(lpp + 1));
            double v;
            int k = 0;
            while (k < P.nFaces && is >> v) out[static_cast<size_t>(off + k++)] = static_cast<float>(v);
            if (k != P.nFaces) return false;
        } else {
            const size_t un = block.find("uniform", vp);
            if (un == std::string::npos) continue;
            std::istringstream is(block.substr(un + 7));
            double v = 0.0;
            if (!(is >> v)) return false;
            for (int k = 0; k < P.nFaces; ++k) out[static_cast<size_t>(off + k)] = static_cast<float>(v);
        }
    }
    return true;
}

// Reference-benchmark artifact rule: startup window, the omega-table ramp-end window,
// and |CL|,|CD|,|Cm| > 5 isolated spikes. Used only to exclude samples from the summary.
bool Simulation::isArtifactSample(double t, double cl, double cd, double cm) const
{
    // Steady mode: t is an iteration number (no time window / ramp-end artifacts).
    if (steady_) return false;
    // absolute startup window (t < 2e-3), as in the reference artifact_rule (a restarted
    // run at a later time must not mark its first steps as startup artifacts)
    if (t < 2e-3 - 1e-15) return true;
    if (artifactRampTime_ > 0.0 && t >= artifactRampTime_ - 1e-12 &&
        t <= artifactRampTime_ + 3.0 * dt_ + 1e-12) return true;
    if (std::fabs(cl) > 5.0 || std::fabs(cd) > 5.0 || std::fabs(cm) > 5.0) return true;
    return false;
}

void Simulation::writeJson()
{
    using nlohmann::json;
    json j;
    json meta;
    meta["solver"] = "fvmcfd";
    meta["case"] = opt_.caseDir;
    meta["cells"] = nCells_;
    meta["faces"] = nFaces_;
    meta["turbulence"] = turbModelName(model_);
    meta["motion"] = !motion_.enabled ? "none" : (motion_.mode == 2 ? "ramp" : (motion_.mode == 3 ? "sine" : (motion_.mode == 4 ? "constant" : "table")));
    meta["U"] = magUInf_;
    meta["k"] = kPeakUsed_ >= 0.0 ? kPeakUsed_ : opt_.kReduced;
    meta["k_omega_leishman"] = (motion_.mode == 3 && motion_.alphaAmp > 0.0)
                                   ? kPeakUsed_ / motion_.alphaAmp
                                   : -1.0;
    meta["alpha_mean_deg"] = opt_.alphaMeanDeg;
    meta["alpha_amp_deg"] = opt_.alphaAmpDeg;
    meta["dt"] = dt_;
    meta["steps"] = steps_;
    meta["start_time"] = startTime_;
    meta["wall_seconds"] = totalWall_;
    meta["ms_per_step"] = steps_ > 0 ? 1000.0 * totalWall_ / static_cast<double>(steps_) : 0.0;
    meta["nu"] = nu_;
    meta["rho"] = rho_;
    meta["single_precision"] = true;
    if (opt_.verbose) {
        meta["nOuter"] = nOuter_;
        meta["nCorrectors"] = nCorrectors_;
        meta["scheme_divU"] = fc_.schemes.divU;
        meta["scheme_ddt"] = fc_.schemes.ddt;
    }
    {
        // per-patch flux sums (volumetric for incompressible, mass for comp_)
        std::vector<float> hp(static_cast<size_t>(nFaces_));
        phi_.dl(hp.data());
        json pf = json::object();
        for (const auto& P : fc_.mesh.patches) {
            double sm = 0.0;
            for (int f = P.startFace; f < P.startFace + P.nFaces; ++f)
                sm += static_cast<double>(hp[static_cast<size_t>(f)]);
            pf[P.name] = sm;
        }
        meta["patch_flux"] = pf;
        meta["patch_flux_note"] = "volume flux; mass flux for compressible; relative flux on moving mesh";
    }
    meta["residual_control"] = residualControlOn_;
    meta["stopped_by_residual"] = stoppedByResidual_;
    meta["stopped_at_step"] = stoppedStep_;
    j["meta"] = meta;
    j["columns"] = {"t", "alpha_deg", "CL", "CD", "Cm", "p_iters", "p_resid", "ms", "Co"};

    json data = json::array();
    json sT = json::array(), sA = json::array(), sCL = json::array(), sCD = json::array(),
         sCm = json::array(), sCo = json::array();
    std::vector<size_t> usable;
    json artifactIdx = json::array();
    for (size_t i = 0; i < series_.t.size(); ++i) {
        data.push_back(json::array({series_.t[i], series_.alpha[i], series_.CL[i], series_.CD[i], series_.Cm[i],
                                    series_.pIters[i], series_.pResid[i], series_.ms[i],
                                    series_.Co.empty() ? 0.0 : series_.Co[i]}));
        sT.push_back(series_.t[i]); sA.push_back(series_.alpha[i]);
        sCL.push_back(series_.CL[i]); sCD.push_back(series_.CD[i]); sCm.push_back(series_.Cm[i]);
        sCo.push_back(series_.Co.empty() ? 0.0 : series_.Co[i]);
        if (isArtifactSample(series_.t[i], series_.CL[i], series_.CD[i], series_.Cm[i])) {
            artifactIdx.push_back(i);
        } else {
            usable.push_back(i);
        }
    }
    j["data"] = data;
    json sResP = json::array(), sResU = json::array(), sResK = json::array(), sResOm = json::array(), sResEps = json::array();
    for (size_t i = 0; i < series_.resP.size(); ++i) {
        sResP.push_back(series_.resP[i]); sResU.push_back(series_.resU[i]);
        sResK.push_back(series_.resK[i]); sResOm.push_back(series_.resOm[i]);
        sResEps.push_back(series_.resEps[i]);
    }
    j["series"] = json{{"t", sT}, {"alpha_deg", sA}, {"CL", sCL}, {"CD", sCD}, {"Cm", sCm}, {"Co", sCo},
                       {"res_p", sResP}, {"res_U", sResU}, {"res_k", sResK}, {"res_omega", sResOm},
                       {"res_epsilon", sResEps}};
    j["artifact_index"] = artifactIdx;
    nArtifacts_ = static_cast<int>(artifactIdx.size());

    // Summary statistics are computed on the USABLE samples only (artifacts excluded), in
    // the same spirit as the reference benchmark's artifact_rule. For runs too short to
    // contain a usable sample the summary falls back to all samples and says so.
    const bool fallbackAll = usable.empty();
    if (fallbackAll) {
        usable.resize(series_.t.size());
        for (size_t i = 0; i < usable.size(); ++i) usable[i] = i;
    }
    json sum;
    double clMax = -1e300, alphaAtMax = 0.0;
    double cdMax = 0.0, cmMin = 1e300, cmMax = -1e300, coMax = 0.0;
    for (const size_t i : usable) {
        if (series_.CL[i] > clMax) { clMax = series_.CL[i]; alphaAtMax = series_.alpha[i]; }
        cdMax = std::max(cdMax, series_.CD[i]);
        cmMin = std::min(cmMin, series_.Cm[i]);
        cmMax = std::max(cmMax, series_.Cm[i]);
        if (!series_.Co.empty()) coMax = std::max(coMax, series_.Co[i]);
    }
    const size_t lastU = usable.back();
    sum["CL_max"] = series_.t.empty() ? 0.0 : clMax;
    sum["alpha_at_CL_max_deg"] = alphaAtMax;
    sum["CD_max"] = cdMax;
    sum["Cm_min"] = cmMin;
    sum["Cm_max"] = cmMax;
    sum["CL_end"] = series_.CL.empty() ? 0.0 : series_.CL[lastU];
    sum["CD_end"] = series_.CD.empty() ? 0.0 : series_.CD[lastU];
    sum["Cm_end"] = series_.Cm.empty() ? 0.0 : series_.Cm[lastU];
    sum["Co_max"] = coMax;
    sum["n_samples"] = series_.t.size();
    sum["n_usable"] = usable.size();
    sum["n_artifacts"] = artifactIdx.size();
    sum["summary_basis"] = fallbackAll ? "all (no usable sample)" : "usable (artifacts excluded)";
    sum["is_full_history"] = artifactIdx.empty() || fallbackAll;
    sum["window_start"] = series_.t.empty() ? 0.0 : series_.t[usable.front()];
    sum["window_end"] = series_.t.empty() ? 0.0 : series_.t[usable.back()];
    sum["note"] = "summary is computed on the artifact-filtered usable window, NOT the full time history; "
                  "all samples remain in data/series, artifacts are listed in artifact_index, "
                  "the unfiltered numbers are in summary_unfiltered";
    sum["artifact_rule"] = steady_
                               ? "none (steady: t = iteration number)"
                               : "t<2e-3 | t in [t_ramp, t_ramp+3dt] | |CL|,|CD|,|Cm|>5";
    // unfiltered (all-sample) summary, kept separately so nobody mistakes the filtered numbers
    // for the full history
    {
        double clMaxAll = -1e300, alphaAll = 0.0, cdMaxAll = 0.0, cmMinAll = 1e300, cmMaxAll = -1e300;
        for (size_t i = 0; i < series_.t.size(); ++i) {
            if (series_.CL[i] > clMaxAll) { clMaxAll = series_.CL[i]; alphaAll = series_.alpha[i]; }
            cdMaxAll = std::max(cdMaxAll, series_.CD[i]);
            cmMinAll = std::min(cmMinAll, series_.Cm[i]);
            cmMaxAll = std::max(cmMaxAll, series_.Cm[i]);
        }
        json unf;
        unf["CL_max"] = series_.t.empty() ? 0.0 : clMaxAll;
        unf["alpha_at_CL_max_deg"] = alphaAll;
        unf["CD_max"] = cdMaxAll;
        unf["Cm_min"] = cmMinAll;
        unf["Cm_max"] = cmMaxAll;
        unf["n_samples"] = series_.t.size();
        unf["note"] = "unfiltered over all samples (includes startup/ramp artifacts)";
        j["summary_unfiltered"] = unf;
    }
    // timing jitter self-check (per-step ms distribution)
    if (!series_.ms.empty()) {
        std::vector<double> v = series_.ms;
        std::sort(v.begin(), v.end());
        const double med = v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
        const size_t i95 = std::min(v.size() - 1, static_cast<size_t>(std::ceil(0.95 * v.size())) - 1);
        const double p95 = v[i95];
        double mean = 0.0;
        for (double x : series_.ms) mean += x;
        mean /= static_cast<double>(series_.ms.size());
        double var = 0.0;
        for (double x : series_.ms) var += (x - mean) * (x - mean);
        var /= static_cast<double>(series_.ms.size());
        sum["ms_min"] = v.front();
        sum["ms_median"] = med;
        sum["ms_p95"] = p95;
        sum["ms_max"] = v.back();
        sum["ms_std"] = std::sqrt(var);
        sum["jitter_ratio"] = med > 0.0 ? p95 / med : 0.0;
        sum["jitter_suspect"] = (med > 0.0 && (p95 > 1.5 * med || v.back() > 3.0 * med));
        sum["jitter_note"] = "jitter_ratio = ms_p95/ms_median; >1.5 or max>3*median suggests external GPU/CPU contention";
    }
    j["summary"] = sum;

    if (!opt_.outJson.empty()) {
        const std::filesystem::path p(opt_.outJson);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream f(opt_.outJson);
        if (!f) throw std::runtime_error("cannot open output json: " + opt_.outJson);
        f << j.dump(4) << "\n";
    }
}

void Simulation::run()
{
    // Build host BCs once
    BcHost bch = buildBcHost(fc_, nInt_, nFaces_, model_);
    if (opt_.uInf >= 0.0) {
        for (int i = 0; i < bch.nBF; ++i) {
            if (bch.typeU[i] == BCU_FREESTREAM) {
                bch.inUx[i] = static_cast<float>(opt_.uInf); bch.inUy[i] = 0.0f; bch.inUz[i] = 0.0f;
            }
        }
    }
    setupMeshAndFields(bch);
    bch_ = bch;

    // initial geometry at t = startTime
    const double theta0 = motion_.angleAt(startTime_);
    prevTheta_ = theta0;
    if (motion_.enabled) {
        if (deformMotion_ || inverseDistanceMotion_ || dispLaplaceMotion_) {
            cfPreX_.alloc(nFaces_, false); cfPreY_.alloc(nFaces_, false); cfPreZ_.alloc(nFaces_, false);
            if (deformMotion_) deformTo(startTime_);
            else if (inverseDistanceMotion_) inverseDistanceTo(startTime_);
            else displacementLaplacianTo(startTime_);
            launch_copy(cfx_.p, cfPreX_.p, nFaces_);
            launch_copy(cfy_.p, cfPreY_.p, nFaces_);
            launch_copy(cfz_.p, cfPreZ_.p, nFaces_);
        } else rotateTo(theta0);
    }
    if (motion_.enabled && haveFaceRot_ && !deformMotion_ && !inverseDistanceMotion_ && !dispLaplaceMotion_) updateRotDescriptors(theta0, startTime_);
    // Restart: reconstruct the mesh flux of the PREVIOUS time step (average angle velocity
    // over [startTime-dt, startTime], evaluated on the startTime geometry) so that the
    // ddtCorr flux of the first restarted step matches a continuous run.
    if (restartMode_ && motion_.enabled) {
        meshVelocity(startTime_, motion_.angleAt(startTime_ - dt_));
    } else {
        meshVelocity(startTime_, theta0);
    }

    // initial boundary conditions + flux
    bool havePhiFile = false;
    if (restartMode_ && !opt_.uniformInit) {
        std::vector<float> phiInit;
        if (readSurfaceScalar(fc_.caseDir + "/" + fc_.timeName + "/phi", fc_.mesh, phiInit) &&
            phiInit.size() == static_cast<size_t>(nFaces_)) {
            phi_.up(phiInit);
            havePhiFile = true;
        }
        if (opt_.verbose) {
            std::printf("  [restart] phi file %s (havePhi=%d)\n",
                        havePhiFile ? "loaded" : "missing/unparsable", (int)havePhiFile);
        }
    }
    G_ = buildGeomView();
    applyBcU(bcU_, inUx_, inUy_, inUz_, Ux_, Uy_, Uz_, Ubx_, Uby_, Ubz_, vfU_, rfx_, rfy_, rfz_, phi_, ugx_, ugy_, ugz_, (comp_ ? rhof_.p : nullptr));
    if (havePhiFile) {
        // phi read from the written time directory is the previous step's pressure-corrected
        // relative flux; keep it (exact continuation for stationary cases, and the ddtCorr
        // reference for moving cases where the step-1 correctPhi rebuilds phi from U).
    } else if (restartMode_) {
        launch_phi_from_u(G_, Ux_.p, Uy_.p, Uz_.p, Ubx_.p, Uby_.p, Ubz_.p, phi_.p);
        // A restart without a phi file: rebuild the corrected flux from U with the same
        // pcorr projection the continuous run applies before each moving step.
        correctPhiForMesh();
    } else {
        launch_phi_from_u(G_, Ux_.p, Uy_.p, Uz_.p, Ubx_.p, Uby_.p, Ubz_.p, phi_.p);
        applyBcU(bcU_, inUx_, inUy_, inUz_, Ux_, Uy_, Uz_, Ubx_, Uby_, Ubz_, vfU_, rfx_, rfy_, rfz_, phi_, ugx_, ugy_, ugz_, (comp_ ? rhof_.p : nullptr));
        launch_phi_from_u(G_, Ux_.p, Uy_.p, Uz_.p, Ubx_.p, Uby_.p, Ubz_.p, phi_.p);
    }
    applyBcP(bcP_, inP_, p_, pb_, vfP_, refP_, Ux_, Uy_, Uz_, Ubx_, Uby_, Ubz_, static_cast<float>(rho_), (comp_ ? rhof_.p : nullptr));
    if (model_ == 1) {
        applyBcScalar(bcK_, inK_, k_, kb_, vfK_, refK_, phi_);
        applyBcScalar(bcOm_, inOm_, om_, omb_, vfOm_, refOm_, phi_);
    } else if (model_ == 4) {
        applyBcScalar(bcK_, inK_, k_, kb_, vfK_, refK_, phi_);
        applyBcScalar(bcEps_, inEps_, eps_, epsb_, vfEps_, refEps_, phi_);
    } else if (model_ == 5) {
        applyBcScalar(bcNuT_, inNuT_, nuT_, nuTb_, vfNuT_, refNuT_, phi_);
    }
    gradientsAll(true);
    updateNu();
    launch_copy(phi_.p, phiOld_.p, nFaces_);
    launch_copy(phiG_.p, phiGoldOld_.p, nFaces_);

    curTime_ = startTime_;
    if (fc_.probes.enabled && !fc_.probes.points.empty()) {
        std::vector<float> hx(nCells_), hy(nCells_), hz(nCells_);
        cx_.dl(hx.data()); cy_.dl(hy.data()); cz_.dl(hz.data());
        probeCell_.resize(fc_.probes.points.size());
        for (size_t k = 0; k < fc_.probes.points.size(); ++k) {
            const Vec3& q = fc_.probes.points[k];
            double best = 1e300; int bi = 0;
            for (int c = 0; c < nCells_; ++c) {
                const double dx = hx[c] - q.x, dy = hy[c] - q.y, dz = hz[c] - q.z;
                const double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best) { best = d2; bi = c; }
            }
            probeCell_[k] = bi;
        }
        probeFile_.open(opt_.outJson + ".probes.csv");
        probeFile_ << "time";
        for (size_t k = 0; k < probeCell_.size(); ++k) probeFile_ << ",Ux" << k << ",Uy" << k << ",Uz" << k << ",p" << k << ",T" << k;
        probeFile_ << "\n";
    }
    if (comp_) {
        launch_thermo_rho(G_, p_.p, T_.p, static_cast<float>(fc_.pAbs), static_cast<float>(fc_.Rgas), rhoThermo_.p, 1.0f);
        launch_face_rho(G_, rhoThermo_.p, rhof_.p);
        if (!havePhiFile) launch_mul_arr(nFaces_, phi_.p, rhof_.p, phi_.p);
        launch_copy(rhoThermo_.p, rhoOld_.p, nCells_);
        launch_copy(p_.p, pOld_.p, nCells_);
    }
    double lastWriteT = startTime_;
    bool wroteLastStep = false;
    const auto wallStart = Clock::now();
    double lastStepMs = 0.0;

    for (long long step = 1; step <= steps_; ++step) {
        curStep_ = step;
        const double tNew = steady_
                                ? startTime_ + static_cast<double>(step)
                                : curTime_ + dt_;
        curTime_ = tNew;
        updateTimeBcs(tNew);
        if (comp_ && !steady_) launch_copy(rhoThermo_.p, rhoOld_.p, nCells_);
        if (comp_ && !steady_) launch_copy(p_.p, pOld_.p, nCells_);
        const auto s0 = Clock::now();
        {
            float f = 1.0f;
            if (relaxRampSteps_ > 0 && step <= relaxRampSteps_) {
                const float tt = static_cast<float>(step) / static_cast<float>(relaxRampSteps_);
                f = relaxRampStart_ + (1.0f - relaxRampStart_) * tt;
            }
            f *= relaxScale_;
            relaxUe_ = relaxU_ * f; relaxPe_ = relaxP_ * f;
            relaxKe_ = static_cast<float>(relaxK_) * f; relaxOme_ = static_cast<float>(relaxOm_) * f;
            relaxEpse_ = static_cast<float>(relaxEps_) * f;
            relaxNuTe_ = static_cast<float>(relaxNuT_) * f;
            convUe_ = (step <= warmupUpwind_) ? 0 : convU_;
            nNonOrthe_ = (step <= nonOrthDefer_) ? 0 : nNonOrth_;
        }
        double sMom = 0.0, sPress = 0.0, sTurb = 0.0, sCorr = 0.0, sForce = 0.0;
        if (opt_.verbose && (debugStep_ > 0 ? curStep_ == debugStep_ : curStep_ <= 2)) {
            std::vector<float> hx(nCells_), hy(nCells_), hz(nCells_), hp(nCells_);
            Ux_.dl(hx.data()); Uy_.dl(hy.data()); Uz_.dl(hz.data()); p_.dl(hp.data());
            double umax = 0.0, usum = 0.0, pmax = 0.0, psum = 0.0;
            for (int i = 0; i < nCells_; ++i) {
                const double u = std::sqrt((double)hx[i] * hx[i] + (double)hy[i] * hy[i] + (double)hz[i] * hz[i]);
                umax = std::max(umax, u); usum += u;
                pmax = std::max(pmax, std::fabs((double)hp[i])); psum += hp[i];
            }
            std::printf("  [state-before] max|U|=%.4g mean|U|=%.4g max|p|=%.4g mean-p=%.4g\n",
                        umax, usum / nCells_, pmax, psum / nCells_);
        }

        // --- mesh motion to tNew ---
        if (motion_.enabled) {
            const double thetaNew = motion_.angleAt(tNew);
            if (deformMotion_ || inverseDistanceMotion_ || dispLaplaceMotion_) {
                launch_copy(cfx_.p, cfPreX_.p, nFaces_);
                launch_copy(cfy_.p, cfPreY_.p, nFaces_);
                launch_copy(cfz_.p, cfPreZ_.p, nFaces_);
                if (deformMotion_) deformTo(tNew);
                else if (inverseDistanceMotion_) inverseDistanceTo(tNew);
                else displacementLaplacianTo(tNew);
            } else {
                rotateTo(thetaNew);
                if (translationalMotion_) translateTo(tNew);
                if (haveFaceRot_) updateRotDescriptors(thetaNew, tNew);
            }
            meshVelocity(tNew, prevTheta_);
            if (fc_.pimple.correctPhi && (std::fabs(thetaNew - prevTheta_) > 1e-12 || translationalMotion_ || deformMotion_ || inverseDistanceMotion_ || dispLaplaceMotion_)) {
                const auto tc0 = Clock::now();
                correctPhiForMesh();
                const double d = std::chrono::duration<double>(Clock::now() - tc0).count();
                tCorr_ += d; sCorr += d;
            }
            prevTheta_ = thetaNew;
        } else {
            G_ = buildGeomView();
            launch_fill(phiG_.p, 0.0f, nFaces_);
            launch_fill(ugx_.p, 0.0f, nBF_); launch_fill(ugy_.p, 0.0f, nBF_); launch_fill(ugz_.p, 0.0f, nBF_);
        }
        G_ = buildGeomView();
        // Keep the pressure-corrected relative flux phi from the previous time step
        // (OpenFOAM does the same; it is corrected by the pressure equation, not
        // re-interpolated from U).

        for (int outer = 0; outer < nOuter_; ++outer) {
            const bool finalOuter = (outer == nOuter_ - 1);
            if (comp_) {
                launch_thermo_rho(G_, p_.p, T_.p, static_cast<float>(fc_.pAbs), static_cast<float>(fc_.Rgas),
                                  rhoThermo_.p, static_cast<float>(relaxRho_));
                launch_face_rho(G_, rhoThermo_.p, rhof_.p);
            }
            refreshBcs(tNew);
            gradientsAll(true);
            updateNu();
            {
                const auto t0 = Clock::now();
                momentumSolve(finalOuter);
                const double d = std::chrono::duration<double>(Clock::now() - t0).count();
                tMom_ += d; sMom += d;
            }
            for (int c = 0; c < nCorrectors_; ++c) {
                const auto t0 = Clock::now();
                pressureCorrector(finalOuter, c == nCorrectors_ - 1);
                const double d = std::chrono::duration<double>(Clock::now() - t0).count();
                tPress_ += d; sPress += d;
            }
            if (comp_ && !steady_) {
                // OpenFOAM: thermo_.correctRho(psi*p - psip0) right after the pressure solve.
                // Without this rhoOld lags two time levels. Refreshing rho between the inner
                // correctors instead (per-corrector) was tried: dt=5e-4 survives but dt=1e-3
                // still diverges.
                launch_thermo_rho(G_, p_.p, T_.p, static_cast<float>(fc_.pAbs), static_cast<float>(fc_.Rgas),
                                  rhoThermo_.p, 1.0f);
                launch_face_rho(G_, rhoThermo_.p, rhof_.p);
            }
            if (finalOuter) {
                const auto t0 = Clock::now();
                turbulenceCorrect(true);
                const double d = std::chrono::duration<double>(Clock::now() - t0).count();
                tTurb_ += d; sTurb += d;
            }
        }

        if (haveT_ && comp_) {
            // conservative enthalpy form: diffusion flux is rho*alpha (mass diffusivity)
            launch_fill(alphaCell_.p, static_cast<float>(fc_.alphaT), nCells_);
            launch_mul_arr(nCells_, alphaCell_.p, rhoThermo_.p, alphaCell_.p);
            launch_fill(alphaB_.p, static_cast<float>(fc_.alphaT), nBF_);
            launch_mul_arr(nBF_, alphaB_.p, rhof_.p + nInt_, alphaB_.p);
        }
        if (haveT_) {
            applyBcScalar(bcT_, inT_, T_, Tb_, vfT_, refT_, phi_);
            launch_grad_scalar(G_, T_.p, Tb_.p, gT_.p);
            GpuS sT = gpuS(T_, To_, To2_, Tb_, vfT_, refT_);
            if (comp_) launch_div_arr(nFaces_, phi_.p, rhof_.p, phiVol_.p);
            if (comp_) {
                launch_pressure_work(G_, p_.p, pOld_.p, static_cast<float>(dt_), steady_ ? 1 : 0,
                                     gP_.p, Ux_.p, Uy_.p, Uz_.p, rhoThermo_.p,
                                     static_cast<float>(fc_.Cp > 0.0 ? fc_.Cp : 1004.5), srcT_.p);
                // conservative enthalpy form: ddt(rho*T)+div(phi*T) -> source (Dp/Dt)/cp
                launch_mul_arr(nCells_, srcT_.p, rhoThermo_.p, srcT_.p);
            }
            LduSolverParams prmT;
            prmT.maxIter = opt_.maxIterTurb;
            prmT.tolerance = opt_.absTol;
            prmT.relTol = turbRelTol_;
            launch_scalar_assemble(G_, sT, phi_.p, gT_.p, alphaCell_.p, alphaB_.p, srcT_.p, sinkT_.p,
                                   static_cast<float>(dt_), backward_, steady_ ? relaxUe_ : 1.0f, steady_ ? 1 : 0,
                                   scDiag_.p, scUpper_.p, scLower_.p, scRhs_.p,
                                   comp_ ? rhoThermo_.p : nullptr, comp_ ? rhoOld_.p : nullptr,
                                   cT_.code, cT_.k);
            { LduSolveResult rT = ldu_->bicgstab(scView_, T_.p, scRhs_.p, prmT); lastTResid_ = rT.initialResidual; }
            applyBcScalar(bcT_, inT_, T_, Tb_, vfT_, refT_, phi_);
            launch_grad_scalar(G_, T_.p, Tb_.p, gT_.p);
            if (comp_) {
                // OF fluid: thermo_.correct() right after the energy solve -> rho, psi follow T
                launch_thermo_rho(G_, p_.p, T_.p, static_cast<float>(fc_.pAbs), static_cast<float>(fc_.Rgas),
                                  rhoThermo_.p, 1.0f);
                launch_face_rho(G_, rhoThermo_.p, rhof_.p);
            }
        }

        // --- robustness: non-finite detection + rollback (FVMCFD_ROLLBACK=1) ---
        if (rollback_) {
            bool finite = true;
            {
                std::vector<float> h(nCells_);
                for (DBuf<float>* b : {&Ux_, &Uy_, &Uz_, &p_}) {
                    b->dl(h.data());
                    for (int i = 0; i < nCells_; ++i) if (!std::isfinite(h[i])) { finite = false; break; }
                    if (!finite) break;
                }
                if (finite && model_ == 1) {
                    for (DBuf<float>* b : {&k_, &om_}) {
                        b->dl(h.data());
                        for (int i = 0; i < nCells_; ++i) if (!std::isfinite(h[i])) { finite = false; break; }
                        if (!finite) break;
                    }
                } else if (finite && model_ == 4) {
                    for (DBuf<float>* b : {&k_, &eps_}) {
                        b->dl(h.data());
                        for (int i = 0; i < nCells_; ++i) if (!std::isfinite(h[i])) { finite = false; break; }
                        if (!finite) break;
                    }
                } else if (finite && model_ == 5) {
                    for (DBuf<float>* b : {&nuT_, &nut_}) {
                        b->dl(h.data());
                        for (int i = 0; i < nCells_; ++i) if (!std::isfinite(h[i])) { finite = false; break; }
                        if (!finite) break;
                    }
                }
            }
            if (!finite) {
                ++rollbackCount_;
                if (haveBackup_ && relaxScale_ > 1e-3f) {
                    launch_copy(bkUx_.p, Ux_.p, nCells_); launch_copy(bkUy_.p, Uy_.p, nCells_);
                    launch_copy(bkUz_.p, Uz_.p, nCells_); launch_copy(bkp_.p, p_.p, nCells_);
                    launch_copy(bkphi_.p, phi_.p, nFaces_);
                    if (model_ == 1) { launch_copy(bkk_.p, k_.p, nCells_); launch_copy(bkom_.p, om_.p, nCells_); }
                    else if (model_ == 4) { launch_copy(bkk_.p, k_.p, nCells_); launch_copy(bkEps_.p, eps_.p, nCells_); }
                    else if (model_ == 5) { launch_copy(bkNuT_.p, nuT_.p, nCells_); }
                    relaxScale_ *= 0.5f;
                    std::printf("[rollback] step %lld non-finite -> restored (count=%d), relaxScale=%.4f\n", step, rollbackCount_, relaxScale_);
                    std::fflush(stdout);
                    --step;
                    continue;
                }
                std::printf("[rollback] step %lld non-finite, no usable backup -> stop (count=%d)\n", step, rollbackCount_);
                break;
            } else {
                launch_copy(Ux_.p, bkUx_.p, nCells_); launch_copy(Uy_.p, bkUy_.p, nCells_);
                launch_copy(Uz_.p, bkUz_.p, nCells_); launch_copy(p_.p, bkp_.p, nCells_);
                launch_copy(phi_.p, bkphi_.p, nFaces_);
                if (model_ == 1) { launch_copy(k_.p, bkk_.p, nCells_); launch_copy(om_.p, bkom_.p, nCells_); }
                else if (model_ == 4) { launch_copy(k_.p, bkk_.p, nCells_); launch_copy(eps_.p, bkEps_.p, nCells_); }
                else if (model_ == 5) { launch_copy(nuT_.p, bkNuT_.p, nCells_); }
                haveBackup_ = true;
            }
        }

        // --- forces at tNew ---
        double cl = 0.0, cd = 0.0, cm = 0.0;
        {
            const auto t0 = Clock::now();
            computeForces(cl, cd, cm);
            const double d = std::chrono::duration<double>(Clock::now() - t0).count();
            tForce_ += d; sForce += d;
        }

        // --- remember the flux at the new time level for ddtCorr ---
        launch_copy(phi_.p, phiOld_.p, nFaces_);
        launch_copy(phiG_.p, phiGoldOld_.p, nFaces_);

        // --- shift old-time fields ---
        {
            launch_copy(Uox_.p, Uo2x_.p, nCells_); launch_copy(Uoy_.p, Uo2y_.p, nCells_); launch_copy(Uoz_.p, Uo2z_.p, nCells_);
            launch_copy(Ux_.p, Uox_.p, nCells_); launch_copy(Uy_.p, Uoy_.p, nCells_); launch_copy(Uz_.p, Uoz_.p, nCells_);
            if (model_ == 1) {
                launch_copy(ko_.p, ko2_.p, nCells_); launch_copy(k_.p, ko_.p, nCells_);
                launch_copy(omo_.p, omo2_.p, nCells_); launch_copy(om_.p, omo_.p, nCells_);
            } else if (model_ == 4) {
                launch_copy(ko_.p, ko2_.p, nCells_); launch_copy(k_.p, ko_.p, nCells_);
                launch_copy(epso_.p, epso2_.p, nCells_); launch_copy(eps_.p, epso_.p, nCells_);
            } else if (model_ == 5) {
                launch_copy(nuTo_.p, nuTo2_.p, nCells_); launch_copy(nuT_.p, nuTo_.p, nCells_);
            }
            if (haveT_) { launch_copy(To_.p, To2_.p, nCells_); launch_copy(T_.p, To_.p, nCells_); }
        }

        const double alphaDeg = baseAlphaDeg_ +
            (motion_.enabled ? motion_.angleAt(tNew) * 180.0 / kPi : 0.0);
        float coMax = 0.0f;
        if (!steady_) {
            if (comp_) launch_div_arr(nFaces_, phi_.p, rhof_.p, phiVol_.p);
            launch_courant_max(G_, comp_ ? phiVol_.p : phi_.p, static_cast<float>(dt_), coSum_.p);
            coSum_.dl(&coMax);
            // OpenFOAM controlDict adjustTimeStep: dt *= maxCo/Co (growth capped at 1.2x, min 0.2x)
            if (fc_.time.adjustTimeStep && coMax > 0.0f) {
                double fac = fc_.time.maxCo / static_cast<double>(coMax);
                fac = std::min(fac, 1.2);
                fac = std::max(fac, 0.2);
                dt_ = std::min(dt_ * fac, fc_.time.maxDeltaT);
            }
        }
        series_.t.push_back(tNew);
        series_.alpha.push_back(alphaDeg);
        series_.CL.push_back(cl);
        series_.CD.push_back(cd);
        series_.Cm.push_back(cm);
        series_.pIters.push_back(lastPIters_);
        series_.pResid.push_back(lastPRelResid_);
        series_.Co.push_back((double)coMax);
        series_.resP.push_back(lastPInitResid_);
        series_.resU.push_back(lastUResid_);
        series_.resK.push_back(lastKResid_);
        series_.resOm.push_back(lastOmResid_);
        series_.resEps.push_back(lastEpsResid_);

        hipCheck(hipDeviceSynchronize(), "sync");
        if (opt_.verbose && curStep_ <= 3) {
            std::vector<float> hx(nCells_), hy(nCells_), hz(nCells_), hp(nCells_);
            Ux_.dl(hx.data()); Uy_.dl(hy.data()); Uz_.dl(hz.data()); p_.dl(hp.data());
            double umax = 0.0, pmax = 0.0, usum = 0.0;
            for (int i = 0; i < nCells_; ++i) {
                const double u = std::sqrt((double)hx[i] * hx[i] + (double)hy[i] * hy[i] + (double)hz[i] * hz[i]);
                umax = std::max(umax, u); usum += u; pmax = std::max(pmax, std::fabs((double)hp[i]));
            }
            std::printf("  [state] max|U|=%.4g mean|U|=%.4g max|p|=%.4g\n", umax, usum / nCells_, pmax);
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - s0).count();
        lastStepMs = ms;
        series_.ms.push_back(ms);
        if (residualControlOn_) {
            const bool okP = rcP_ <= 0.0 || lastPInitResid_ < rcP_;
            const bool okU = rcU_ <= 0.0 || lastUResid_ < rcU_;
            const bool okK = model_ == 5 ? (rcNuT_ <= 0.0 || lastKResid_ < rcNuT_)
                                         : (rcK_ <= 0.0 || lastKResid_ < rcK_);
            const bool okO = rcOmega_ <= 0.0 || lastOmResid_ < rcOmega_;
            const bool okE = model_ != 4 || rcEps_ <= 0.0 || lastEpsResid_ < rcEps_;
            const bool okT = !haveT_ || rcT_ <= 0.0 || lastTResid_ < rcT_;
            if (okP && okU && okK && okO && okE && okT) {
                stoppedByResidual_ = true; stoppedStep_ = step;
                if (!opt_.quiet)
                    std::printf("fvmcfd: residualControl reached at step %lld (p=%.3e U=%.3e k=%.3e omega=%.3e T=%.3e)\n",
                                step, lastPInitResid_, lastUResid_, lastKResid_, lastOmResid_, lastTResid_);
                break;
            }
        }

        if (!opt_.quiet && (opt_.printEvery > 0) && (step % opt_.printEvery == 0 || step == steps_)) {
            if (steady_) {
                std::printf("iter %lld/%lld  alpha=%.4f  CL=%.5f  CD=%.5f  Cm=%.5f  pIt=%d  %.2f ms\n",
                            step, steps_, alphaDeg, cl, cd, cm, lastPIters_, ms);
            } else {
                std::printf("step %lld/%lld  t=%.6g  alpha=%.4f  CL=%.5f  CD=%.5f  Cm=%.5f  pIt=%d  %.2f ms\n",
                            step, steps_, tNew, alphaDeg, cl, cd, cm, lastPIters_, ms);
            }
            if (opt_.verbose) {
                std::printf("  [step-timing] mom=%.2f press=%.2f turb=%.2f correctPhi=%.2f force=%.2f (ms)\n",
                            1000.0 * sMom, 1000.0 * sPress, 1000.0 * sTurb, 1000.0 * sCorr, 1000.0 * sForce);
            }
            std::fflush(stdout);
        }
        wroteLastStep = false;
        if (!opt_.fieldsDir.empty()) {
            bool doWrite = false;
            if (opt_.writeFieldsEvery > 0) {
                doWrite = (step % opt_.writeFieldsEvery == 0);
            } else if (fc_.time.writeInterval > 0.0) {
                if (fc_.time.writeControl == "timeStep") {
                    const long long iv = static_cast<long long>(std::llround(fc_.time.writeInterval));
                    doWrite = (iv > 0) && (step % iv == 0);
                } else if (fc_.time.writeControl == "runTime" || fc_.time.writeControl == "adjustableRunTime") {
                    doWrite = (tNew >= lastWriteT + fc_.time.writeInterval - 1e-12);
                }
            }
            if (doWrite) { writeFields(opt_.fieldsDir, tNew); lastWriteT = tNew; wroteLastStep = true; }
            if (doWrite && fc_.probes.enabled) sampleProbes(tNew);
        }
    }

    totalWall_ = std::chrono::duration<double>(Clock::now() - wallStart).count();
    if (opt_.verbose && nCells_ > 0) {
        G_ = buildGeomView();
        launch_phi_divergence(G_, phi_.p, divTmp_.p);
        std::vector<float> h(nCells_);
        divTmp_.dl(h.data());
        double mx = 0.0, sum = 0.0; int bad = 0;
        for (float v : h) {
            if (!std::isfinite(v)) { ++bad; continue; }
            mx = std::max(mx, std::fabs((double)v));
            sum += (double)v;
        }
        std::printf("  [audit] final max|sum(phi)|=%.4g mean=%.4g bad=%d\n", mx, sum / nCells_, bad);
    }
    if (!opt_.fieldsDir.empty() && !wroteLastStep) {
        writeFields(opt_.fieldsDir, steady_ ? startTime_ + static_cast<double>(steps_)
                                            : curTime_);
    }
    if (fc_.probes.enabled) sampleProbes(steady_ ? startTime_ + static_cast<double>(steps_) : curTime_);
    if (opt_.writeProfiles) writeProfiles();
    writeJson();
    if (!opt_.quiet) {
        std::printf("fvmcfd: done in %.3f s (%.2f ms/step), wrote %s\n",
                    totalWall_, steps_ > 0 ? 1000.0 * totalWall_ / static_cast<double>(steps_) : 0.0,
                    opt_.outJson.c_str());
        if (opt_.verbose) {
            std::printf("fvmcfd timing (ms/step): momentum=%.2f pressure=%.2f turb=%.2f correctPhi=%.2f force=%.2f other=%.2f\n",
                        1000.0 * tMom_ / steps_, 1000.0 * tPress_ / steps_, 1000.0 * tTurb_ / steps_,
                        1000.0 * tCorr_ / steps_, 1000.0 * tForce_ / steps_,
                        1000.0 * (totalWall_ - tMom_ - tPress_ - tTurb_ - tCorr_ - tForce_) / steps_);
        }
    }
}

}  // namespace

void runSimulation(const FoamCase& fc, const RunOptions& opt)
{
    if (opt.device < 0) throw std::runtime_error("invalid device index");
    hipCheck(hipSetDevice(opt.device), "hipSetDevice");
    Simulation sim(fc, opt);
    sim.run();
    hipCheck(hipDeviceSynchronize(), "final sync");
}

void printDeviceInfo()
{
    int count = 0;
    hipError_t e = hipGetDeviceCount(&count);
    if (e != hipSuccess) {
        std::printf("HIP error: %s\n", hipGetErrorString(e));
        return;
    }
    std::printf("HIP devices: %d\n", count);
    for (int d = 0; d < count; ++d) {
        hipDeviceProp_t p{};
        if (hipGetDeviceProperties(&p, d) != hipSuccess) continue;
        std::printf("  [%d] %s | gfx%d%d | CUs=%d | global=%.2f GB | arch=%s\n",
                    d, p.name, p.major, p.minor, p.multiProcessorCount,
                    p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), p.gcnArchName);
    }
}

}  // namespace fvmcfd
