// gpufvm - GPU VOF-FVM engine CLI (GT: gpufvm run --case <dir> [options] | case-info <dir>)
#include "gpufvm/vof.hpp"
#include "gpufvm/run.hpp"
#include "fvmcfd/vof_io.hpp"
#include "fvmcfd/mesh_geom.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <pdh.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

using namespace fvmcfd;

static void print_case(const VofCaseData& fc)
{
    const PolyMesh& m = fc.mesh;
    std::printf("cells=%d faces=%d internal=%d boundary=%d patches=%zu\n",
                m.nCells, m.nFaces, m.nInternalFaces, m.nFaces - m.nInternalFaces, m.patches.size());
    double amin = 1e300, amax = -1e300, asum = 0.0;
    for (int i = 0; i < m.nCells; ++i) {
        const double a = fc.alpha.internal[i];
        amin = std::min(amin, a); amax = std::max(amax, a); asum += a;
    }
    std::printf("alpha: min=%.6g max=%.6g mean=%.6g\n", amin, amax, asum / m.nCells);
    std::printf("rho1=%.6g nu1=%.6g rho2=%.6g nu2=%.6g sigma=%.6g g=(%.4g %.4g %.4g)\n",
                fc.ctrl.rho1, fc.ctrl.nu1, fc.ctrl.rho2, fc.ctrl.nu2, fc.ctrl.sigma,
                fc.ctrl.g.x, fc.ctrl.g.y, fc.ctrl.g.z);
    std::printf("control: start=%.6g end=%.6g dt=%.6g adjust=%d maxCo=%.3g maxAlphaCo=%.3g maxDt=%.3g\n",
                fc.ctrl.startTime, fc.ctrl.endTime, fc.ctrl.deltaT, (int)fc.ctrl.adjustTimeStep,
                fc.ctrl.maxCo, fc.ctrl.maxAlphaCo, fc.ctrl.maxDeltaT);
    std::printf("PIMPLE: nOuter=%d nCorr=%d nNonOrth=%d pRefCell=%d pRefValue=%.4g | alpha: nAlphaCorr=%d nSub=%d cAlpha=%.3g\n",
                fc.ctrl.nOuter, fc.ctrl.nCorr, fc.ctrl.nNonOrth, fc.ctrl.pRefCell, fc.ctrl.pRefValue,
                fc.ctrl.nAlphaCorr, fc.ctrl.nAlphaSubCycles, fc.ctrl.cAlpha);
    std::printf("rheo: model=%s nuL=%.4g phiMax=%.4g q=%.4g tau0=%.4g kHB=%.4g nHB=%.4g nuMax=%.4g srMin=%.4g "
                "jump=%d ratio=%.4g off=%.3g tauLam=%.4g relax=%.4g stress=%d sigmaC=%.4g rb=%.4g srRB=%.4g\n",
                fc.rheo.model.c_str(), fc.rheo.nuL, fc.rheo.phiMax, fc.rheo.q, fc.rheo.tau0,
                fc.rheo.kHB, fc.rheo.nHB, fc.rheo.nuMax, fc.rheo.srMin, (int)fc.rheo.jumpSwitch,
                fc.rheo.jumpRatio, fc.rheo.gammaOffRatio, fc.rheo.tauLambda, fc.rheo.relaxFactor,
                (int)fc.rheo.stressTrigger, fc.rheo.sigmaC, fc.rheo.rbCoeff, fc.rheo.srRB);
    for (size_t i = 0; i < m.patches.size(); ++i) {
        std::printf("  patch %-14s type=%-8s nFaces=%d  U:%s  p:%s  alpha:%s\n",
                    m.patches[i].name.c_str(), m.patches[i].type.c_str(), m.patches[i].nFaces,
                    fc.U.bc[i].type.c_str(), fc.pRgh.bc[i].type.c_str(), fc.alpha.bc[i].type.c_str());
    }
    const MeshGeom g = computeMeshGeom(m);
    double vsum = 0.0;
    for (double v : g.cellVolume) vsum += v;
    std::printf("geom: totalVolume=%.9g minVol=%.4g maxVol=%.4g\n", vsum,
                *std::min_element(g.cellVolume.begin(), g.cellVolume.end()),
                *std::max_element(g.cellVolume.begin(), g.cellVolume.end()));
}

static bool read_commit_cim(double& chargeGB, double& limitTotalGB, double& limitPerfGB)
{
    // per M2 gate formula: charge = PerfOS.CommittedBytes; limits =
    //   Win32_OperatingSystem.TotalVirtualMemorySize*1024  and  PerfOS.CommittedLimit (0 = n/a)
    //   effective limit = min(the two, ignoring a zero CommittedLimit)
    const char* cmd = "powershell -NoProfile -Command \"$m=Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory; "
                      "$o=Get-CimInstance Win32_OperatingSystem; "
                      "Write-Output ('{0} {1} {2}' -f $m.CommittedBytes, $o.TotalVirtualMemorySize, $m.CommittedLimit)\"";
    FILE* fp = _popen(cmd, "r");
    if (!fp) return false;
    char buf[256] = {0};
    const bool got = fgets(buf, sizeof(buf), fp) != nullptr;
    _pclose(fp);
    if (!got) return false;
    unsigned long long cb = 0, limKB = 0, limPerf = 0;
    if (sscanf(buf, "%llu %llu %llu", &cb, &limKB, &limPerf) < 2 || limKB == 0) return false;
    chargeGB = (double)cb / 1073741824.0;
    limitTotalGB = (double)limKB * 1024.0 / 1073741824.0;
    limitPerfGB = (double)limPerf / 1073741824.0;   // 0 if the counter is unavailable
    return true;
}

static bool read_commit_pdh(double& chargeGB, double& limitGB)
{
    PDH_HQUERY q = nullptr;
    if (PdhOpenQueryW(nullptr, 0, &q) != ERROR_SUCCESS) return false;
    PDH_HCOUNTER c1 = nullptr, c2 = nullptr;
    bool ok = PdhAddEnglishCounterW(q, L"\\Memory\\Committed Bytes", 0, &c1) == ERROR_SUCCESS &&
              PdhAddEnglishCounterW(q, L"\\Memory\\Commit Limit", 0, &c2) == ERROR_SUCCESS &&
              PdhCollectQueryData(q) == ERROR_SUCCESS;
    if (ok) {
        PDH_FMT_COUNTERVALUE v1{}, v2{};
        ok = PdhGetFormattedCounterValue(c1, PDH_FMT_DOUBLE, nullptr, &v1) == ERROR_SUCCESS &&
             PdhGetFormattedCounterValue(c2, PDH_FMT_DOUBLE, nullptr, &v2) == ERROR_SUCCESS &&
             v1.CStatus == 0 && v2.CStatus == 0;
        if (ok) { chargeGB = v1.doubleValue / 1073741824.0; limitGB = v2.doubleValue / 1073741824.0; }
    }
    PdhCloseQuery(q);
    return ok;
}

static void log_commit_guard(bool guard)
{
    double chargeGB = 0.0, limitTotalGB = 0.0, limitPerfGB = 0.0;
    const char* api = "CIM CommittedBytes / TotalVirtualMemorySize / CommittedLimit";
    bool ok = read_commit_cim(chargeGB, limitTotalGB, limitPerfGB);
    if (!ok) { api = "PDH Memory\\Committed Bytes / Commit Limit (fallback)"; ok = read_commit_pdh(chargeGB, limitTotalGB); limitPerfGB = 0.0; }
    const double GB = 1073741824.0;
    if (!ok) {
        MEMORYSTATUSEX ms; ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            limitTotalGB = (double)ms.ullTotalPageFile / GB;
            chargeGB = (double)(ms.ullTotalPageFile - ms.ullAvailPageFile) / GB;
            api = "GlobalMemoryStatusEx (fallback)";
        }
    }
    double limitGB = limitTotalGB;
    if (limitPerfGB > 0.0) limitGB = std::min(limitTotalGB, limitPerfGB);
    const double pct = limitGB > 0 ? chargeGB / limitGB * 100.0 : 0.0;
    std::printf("commit: charge=%.2f GB limit_effective=%.2f GB (Total=%.2f, PerfLimit=%.2f) (%.1f%%)  [%s]\n",
                chargeGB, limitGB, limitTotalGB, limitPerfGB, pct, api);
    // disk free (the new cliff: automatic pagefile grows into disk)
    for (const char* drv : {"C", "D"}) {
        ULARGE_INTEGER av{}, tot{}, fr{};
        char root[8]; std::snprintf(root, sizeof(root), "%s:\\", drv);
        if (GetDiskFreeSpaceExA(root, &av, &tot, &fr))
            std::printf("  disk %s: free=%.1f GB total=%.1f GB\n", drv, (double)av.QuadPart / GB, (double)tot.QuadPart / GB);
    }
    std::fflush(stdout);
    if (guard && pct > 70.0)
        throw std::runtime_error("commit charge > 70% of effective limit (recovery discipline); "
                                 "set GPUFVM_NODISCIPLINE=1 to override");
}

int main(int argc, char** argv)
{
    try {
        if (argc >= 3 && std::strcmp(argv[1], "case-info") == 0) {
            const VofCaseData fc = readVofCase(argv[2], argc >= 4 ? argv[3] : "0");
            print_case(fc);
            return 0;
        }
        if (argc >= 3 && std::strcmp(argv[1], "run") == 0) {
            std::string caseDir;
            gpufvm::RunCfg cfg;
            for (int i = 2; i < argc; ++i) {
                const std::string a = argv[i];
                auto next = [&]() -> std::string {
                    if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
                    return argv[++i];
                };
                if (a == "--case") caseDir = next();
                else if (a == "--steps") cfg.steps = std::atoi(next().c_str());
                else if (a == "--end-time") cfg.endTime = std::atof(next().c_str());
                else if (a == "--dt") cfg.dt = std::atof(next().c_str());
                else if (a == "--time") cfg.startTime = next();
                else if (a == "--out") cfg.outJson = next();
                else if (a == "--write-fields") cfg.writeFieldsDir = next();
                else if (a == "--print-every") cfg.printEvery = std::atoi(next().c_str());
                else if (a == "--quiet") cfg.quiet = true;
                else if (a == "--verbose") cfg.verbose = true;
                else throw std::runtime_error("unknown option " + a);
            }
            if (caseDir.empty()) throw std::runtime_error("gpufvm run requires --case <dir>");
            if (cfg.outJson.empty()) cfg.outJson = caseDir + "/gpufvm_result.json";
            log_commit_guard(std::getenv("GPUFVM_NODISCIPLINE") == nullptr);
            return gpufvm::run_vof_case(caseDir, cfg);
        }
        std::printf("usage: gpufvm run --case <dir> [--steps N] [--end-time T] [--dt D] [--out json] [--print-every N] [--quiet]\n"
                    "       gpufvm case-info <dir> [timeName]\n");
        return 1;
    } catch (const std::exception& e) {
        std::printf("gpufvm error: %s\n", e.what());
        return 2;
    }
}
