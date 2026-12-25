// language: C++, file: src/main.cpp, target: Windows 11, MSVC (C++17)
// fvmcfd command-line front end: run | sweep | devices | --version | --help
#include "fvmcfd/cli.hpp"
#include "fvmcfd/amr.hpp"
#include "fvmcfd/foam_io.hpp"
#include "fvmcfd/mesh_tools.hpp"
#include "fvmcfd/solver.hpp"
#include "fvmcfd/vof_run.hpp"

#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace {

using json = nlohmann::json;
using namespace fvmcfd;
using namespace fvmcfd::cli;

const char* const kVersion = "fvmcfd 0.1";

void print_usage(std::ostream& os)
{
    os <<
        "fvmcfd 0.1 - transient incompressible PIMPLE/PISO solver (HIP)\n"
        "\n"
        "Usage:\n"
        "  fvmcfd run   --case <dir> [--time <t>] [--out <file.json>] [options]\n"
        "  fvmcfd vof   --case <dir> [--steps N] [--end-time T] [--dt D] [--out <json>]\n"
        "               [--write-fields <dir>] [--print-every N] [--quiet] [--verbose]\n"
        "  fvmcfd sweep --case <dir> --sweep <sweep.json> --outdir <dir> [options]\n"
        "  fvmcfd devices\n"
        "  fvmcfd refine  --case <dir> --out-case <dir> [--time 0] [--levels N] [--box ...] [--field F --threshold T]\n"
        "  fvmcfd checkmesh --case <dir> [--json <file>]\n"
        "  fvmcfd blockmesh (--dict <blockMeshDict> | --case <dir>) [--out <caseDir>]\n"
        "  fvmcfd --version\n"
        "  fvmcfd --help\n"
        "\n"
        "checkmesh: reads constant/polyMesh only (no fields); prints counts, bounding box,\n"
        "  volume/area stats, non-orthogonality, skewness, aspect ratio, patch table and\n"
        "  topology/patch checks. exit 0 = OK (warnings allowed), 1 = FAIL or read error.\n"
        "blockmesh: single-hex blockMeshDict subset -> <out>/constant/polyMesh (points, faces,\n"
        "  owner, neighbour, boundary). Supports vertices, blocks hex + simpleGrading (uniform\n"
        "  or one expansion ratio per direction), boundary faces, defaultPatch, scale; edges\n"
        "  and mergePatchPairs are parsed and ignored. --case reads <case>/system/blockMeshDict\n"
        "  and defaults --out to <case>.\n"
        "\n"
        "run / sweep options:\n"
        "  --case <dir>              OpenFOAM case directory (required)\n"
        "  --time <name>             time directory to read (default \"0\")\n"
        "  --out <file>              result JSON (default \"<cwd>/<caseName>.result.json\"); run only\n"
        "  --device <int>            HIP device index (default 0)\n"
        "  --dt <double>             time step override\n"
        "  --steps <int>             number of time steps override\n"
        "  --end-time <double>       end time override\n"
        "  --motion <mode>           case | none | ramp | sine | constant\n"
        "  --omega <double>          constant angular velocity [rad/s]\n"
        "  --axis <x> <y> <z>        rotation axis override\n"
        "  --origin <x> <y> <z>      rotation origin override\n"
        "  --u <double>              freestream velocity magnitude\n"
        "  --k <double>              k_peak = alpha_dot_peak*c/(2U) (benchmark U*/S* naming; ramp/sine)\n"
        "  --k-omega <double>        Leishman k_omega = omega_f*c/(2U) for sine (k_peak = k_omega*A_rad)\n"
        "  --alpha-mean <deg>        mean angle of attack\n"
        "  --alpha-amp <deg>         pitch amplitude\n"
        "  --alpha-start <deg>       start angle\n"
        "  --alpha-end <deg>         end angle\n"
        "  --chord <double>          reference chord\n"
        "  --turb <model>            case | laminar | kOmegaSST | kEpsilon | SpalartAllmaras | smagorinsky | wale\n"
        "  --cs <double>             Smagorinsky constant (default 0.17)\n"
        "  --cw <double>             WALE constant (default 0.325)\n"
        "  --n-outer <int>           outer correctors\n"
        "  --n-correctors <int>      pressure correctors\n"
        "  --max-iter-p <int>        max pressure iterations\n"
        "  --max-iter-u <int>        max velocity iterations\n"
        "  --max-iter-turb <int>     max turbulence iterations\n"
        "  --p-rel-tol <double>      pressure relative tolerance\n"
        "  --p-final-rel-tol <double> final pressure relative tolerance\n"
        "  --u-rel-tol <double>      velocity relative tolerance\n"
        "  --u-final-rel-tol <double> final velocity relative tolerance\n"
        "  --turb-rel-tol <double>   turbulence relative tolerance\n"
        "  --turb-final-rel-tol <double> final turbulence relative tolerance\n"
        "  --print-every <int>       progress print interval\n"
        "  --uniform-init            initialise U uniformly with the freestream\n"
        "  --steady                  steady SIMPLE mode (auto when fvSchemes ddt is steadyState)\n"
        "  --write-profiles          write 2D centerline profiles at the end\n"
        "  --fields-dir <dir>        write final OpenFOAM fields into this directory\n"
        "  --write-fields-every <int> write fields every N steps (0: final only)\n"
        "  --quiet | --verbose       solver output verbosity\n"
        "\n"
        "sweep:\n"
        "  --sweep <file.json>       {\"base\": {...}, \"grid\": {param: [v1, v2, ...]}} or\n"
        "                            flat {param: [v1, v2, ...]}\n"
        "  --outdir <dir>            output directory (created); per-case <label>.json and\n"
        "                            sweep_summary.json\n"
        "  --jobs <int>              sweep: run up to N cases concurrently as child processes\n"
        "                            (each on the same GPU; throughput path)\n"
        "  JSON params: u k alpha_mean alpha_amp alpha_start alpha_end dt steps end_time\n"
        "               motion omega turb cs cw chord n_outer n_correctors uniform_init\n"
        "               print_every device\n"
        "  CLI overrides apply on top of base; grid values apply last. Grid keys are\n"
        "  traversed sorted lexicographically, first key varies slowest.\n"
        "  exit: 0 all ok, 2 some cases failed, 1 fatal CLI/parse error\n"
        "\n"
        "Flags accept '--flag value' and '--flag=value'; single-dash long flags are accepted.\n";
}

std::string fmt_seconds(double s)
{
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f", s);
    return buf;
}

std::string quote_arg(const std::string& s)
{
    if (!s.empty() && s.find_first_of(" \t\"") == std::string::npos) return s;
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"') out += "\\\"";
        else out += c;
    }
    out += "\"";
    return out;
}

// Serialize a RunOptions into 'run' command-line arguments (used for parallel child
// processes in sweep). Every setting is emitted explicitly so the child is self-contained.
std::vector<std::string> options_to_args(const RunOptions& o)
{
    using cli::format_number;
    std::vector<std::string> a;
    auto add = [&](const std::string& s) { a.push_back(s); };
    auto addn = [&](const char* f, double v) { add(f); add(format_number(v)); };
    add("--case"); add(o.caseDir);
    add("--time"); add(o.timeName);
    add("--out"); add(o.outJson);
    add("--device"); add(std::to_string(o.device));
    if (o.dt > 0.0) addn("--dt", o.dt);
    if (o.maxSteps >= 0) { add("--steps"); add(std::to_string(o.maxSteps)); }
    if (o.endTime >= 0.0) addn("--end-time", o.endTime);
    static const char* const modes[] = {"case", "none", "ramp", "sine", "constant"};
    add("--motion"); add(modes[(o.motionMode >= 0 && o.motionMode <= 4) ? o.motionMode : 0]);
    addn("--omega", o.omega);
    if (o.hasAxis) { add("--axis"); add(format_number(o.axis[0])); add(format_number(o.axis[1])); add(format_number(o.axis[2])); }
    if (o.hasOrigin) { add("--origin"); add(format_number(o.origin[0])); add(format_number(o.origin[1])); add(format_number(o.origin[2])); }
    if (o.uInf >= 0.0) addn("--u", o.uInf);
    if (o.kReduced >= 0.0) addn("--k", o.kReduced);
    if (o.kOmega >= 0.0) addn("--k-omega", o.kOmega);
    addn("--alpha-mean", o.alphaMeanDeg);
    addn("--alpha-amp", o.alphaAmpDeg);
    addn("--alpha-start", o.alphaStartDeg);
    addn("--alpha-end", o.alphaEndDeg);
    if (o.chord >= 0.0) addn("--chord", o.chord);
    add("--turb"); add(o.turbModel);
    addn("--cs", o.cs);
    addn("--cw", o.cw);
    if (o.nOuter >= 0) { add("--n-outer"); add(std::to_string(o.nOuter)); }
    if (o.nCorrectors >= 0) { add("--n-correctors"); add(std::to_string(o.nCorrectors)); }
    add("--max-iter-p"); add(std::to_string(o.maxIterP));
    add("--max-iter-u"); add(std::to_string(o.maxIterU));
    add("--max-iter-turb"); add(std::to_string(o.maxIterTurb));
    addn("--p-rel-tol", o.pRelTol);
    addn("--p-final-rel-tol", o.pFinalRelTol);
    addn("--u-rel-tol", o.uRelTol);
    addn("--u-final-rel-tol", o.uFinalRelTol);
    addn("--turb-rel-tol", o.turbRelTol);
    addn("--turb-final-rel-tol", o.turbFinalRelTol);
    add("--print-every"); add(std::to_string(o.printEvery));
    if (o.quiet) add("--quiet");
    if (o.verbose) add("--verbose");
    if (o.uniformInit) add("--uniform-init");
    if (o.steady) add("--steady");
    if (o.writeFieldsEvery > 0) { add("--write-fields-every"); add(std::to_string(o.writeFieldsEvery)); }
    if (!o.fieldsDir.empty()) { add("--fields-dir"); add(o.fieldsDir); }
    if (o.writeProfiles) add("--write-profiles");
    return a;
}

int run_command(const ParsedCommand& pc, const std::function<int(const FoamCase&, const RunOptions&)>& runner)
{
    if (!pc.hasCase || pc.caseDir.empty()) throw std::runtime_error("missing required --case <dir>");
    if (pc.hasSweep) throw std::runtime_error("--sweep is only valid with the 'sweep' command");
    if (pc.hasOutDir) throw std::runtime_error("--outdir is only valid with the 'sweep' command");
    if (pc.jobs != 1) throw std::runtime_error("--jobs is only valid with the 'sweep' command");

    RunOptions opt;
    opt.caseDir = pc.caseDir;
    if (pc.hasTime) opt.timeName = pc.timeName;
    if (pc.hasOut) opt.outJson = pc.outJson;
    else {
        // Default output goes to the working directory, never into the case (would pollute it).
        std::string leaf = std::filesystem::path(pc.caseDir).filename().string();
        if (leaf.empty()) leaf = "fvmcfd";
        opt.outJson = (std::filesystem::current_path() / (leaf + ".result.json")).string();
    }
    apply_overrides(opt, pc.overrides);

    const std::filesystem::path out_parent = std::filesystem::path(opt.outJson).parent_path();
    if (!out_parent.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(out_parent, ec);
        if (ec) throw std::runtime_error("cannot create output directory '" + out_parent.string() + "': " + ec.message());
    }

    FoamCase fc = readFoamCase(pc.caseDir, opt.timeName);
    if (std::getenv("FVMCFD_AMI_ONLY")) {
        std::printf("[ami-only] case read ok, nFaces=%d\n", fc.mesh.nFaces);
        return 0;
    }
    const int rc = runner(fc, opt);
    return rc == 0 ? 0 : 1;
}

struct CaseResult {
    bool ok = false;
    std::string error;
    double seconds = 0.0;
};

int sweep_command(const ParsedCommand& pc, const std::function<int(const FoamCase&, const RunOptions&)>& runner)
{
    if (!pc.hasCase || pc.caseDir.empty()) throw std::runtime_error("missing required --case <dir>");
    if (!pc.hasSweep) throw std::runtime_error("missing required --sweep <file.json>");
    if (!pc.hasOutDir || pc.outDir.empty()) throw std::runtime_error("missing required --outdir <dir>");
    if (pc.hasOut) throw std::runtime_error("--out is not valid with 'sweep' (use --outdir)");

    std::ifstream in(pc.sweepFile, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open sweep file '" + pc.sweepFile + "'");
    json spec_json;
    try {
        spec_json = json::parse(in);
    } catch (const std::exception& e) {
        throw std::runtime_error("failed to parse sweep file '" + pc.sweepFile + "': " + e.what());
    }

    SweepSpec spec = parse_sweep_spec(spec_json);

    // sweep-level base: JSON base, then CLI overrides on top of it
    RunOptions base = spec.base;
    base.caseDir = pc.caseDir;
    if (pc.hasTime) base.timeName = pc.timeName;
    apply_overrides(base, pc.overrides);

    std::vector<SweepCase> cases = expand_sweep(base, spec.grid, pc.outDir);

    std::error_code ec;
    std::filesystem::create_directories(pc.outDir, ec);
    if (ec) throw std::runtime_error("cannot create outdir '" + pc.outDir + "': " + ec.message());

    std::cout << "sweep: " << cases.size() << " case(s) -> " << pc.outDir << "\n";
    for (size_t i = 0; i < cases.size(); ++i) {
        std::cout << "  [" << (i + 1) << "/" << cases.size() << "] " << cases[i].label
                  << " -> " << cases[i].opt.outJson << "\n";
    }
    std::cout << std::flush;

    std::vector<CaseResult> results(cases.size());
    if (pc.jobs > 1) {
#ifdef _WIN32
        using Clock = std::chrono::steady_clock;
        char exeBuf[MAX_PATH];
        const DWORD nExe = GetModuleFileNameA(nullptr, exeBuf, MAX_PATH);
        const std::string exePath(exeBuf, nExe);
        struct Child { HANDLE h; size_t idx; Clock::time_point start; };
        std::vector<Child> running;
        size_t next = 0, finished = 0;
        std::cout << "sweep: running with --jobs " << pc.jobs << " (child processes)\n" << std::flush;
        while (finished < cases.size()) {
            while (running.size() < static_cast<size_t>(pc.jobs) && next < cases.size()) {
                std::vector<std::string> args = options_to_args(cases[next].opt);
                args.push_back("--quiet");
                std::string cmd = quote_arg(exePath) + " run";
                for (const auto& s : args) { cmd += ' '; cmd += quote_arg(s); }
                if (std::getenv("FVMCFD_DEBUG_SWEEP")) std::cout << "  child: " << cmd << "\n" << std::flush;
                STARTUPINFOA si{};
                si.cb = sizeof(si);
                PROCESS_INFORMATION pi{};
                if (!CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
                                    nullptr, nullptr, &si, &pi)) {
                    results[next] = {false, "failed to spawn child process", 0.0};
                    std::cout << "  " << cases[next].label << " FAILED: spawn\n" << std::flush;
                    ++finished;
                    ++next;
                    continue;
                }
                CloseHandle(pi.hThread);
                running.push_back({pi.hProcess, next, Clock::now()});
                ++next;
            }
            if (running.empty()) break;
            std::vector<HANDLE> hs;
            hs.reserve(running.size());
            for (const auto& c : running) hs.push_back(c.h);
            const DWORD w = WaitForMultipleObjects(static_cast<DWORD>(hs.size()), hs.data(), FALSE, INFINITE);
            if (w < WAIT_OBJECT_0 || w >= WAIT_OBJECT_0 + hs.size()) {
                for (const auto& c : running) CloseHandle(c.h);
                throw std::runtime_error("WaitForMultipleObjects failed in sweep --jobs");
            }
            const size_t k = static_cast<size_t>(w - WAIT_OBJECT_0);
            DWORD code = 1;
            GetExitCodeProcess(running[k].h, &code);
            CloseHandle(running[k].h);
            const size_t idx = running[k].idx;
            results[idx].seconds = std::chrono::duration<double>(Clock::now() - running[k].start).count();
            results[idx].ok = (code == 0);
            if (!results[idx].ok) results[idx].error = "child exit code " + std::to_string(code);
            std::cout << "[" << (finished + 1) << "/" << cases.size() << "] " << cases[idx].label << " "
                      << (results[idx].ok ? "OK" : ("FAILED: " + results[idx].error))
                      << " (" << fmt_seconds(results[idx].seconds) << " s)\n" << std::flush;
            running.erase(running.begin() + static_cast<long long>(k));
            ++finished;
        }
#else
        throw std::runtime_error("sweep --jobs is implemented for Windows only");
#endif
    } else {
    // timeName is fixed across the sweep, so the case is read once
    FoamCase fc;
    std::string read_error;
    bool have_case = false;
    try {
        fc = readFoamCase(pc.caseDir, base.timeName);
        have_case = true;
    } catch (const std::exception& e) {
        read_error = e.what();
    }

    for (size_t i = 0; i < cases.size(); ++i) {
        const SweepCase& c = cases[i];
        std::cout << "[" << (i + 1) << "/" << cases.size() << "] " << c.label << " ... " << std::flush;
        if (!have_case) {
            results[i] = {false, read_error, 0.0};
            std::cout << "FAILED: " << read_error << "\n" << std::flush;
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const auto elapsed = [&]() {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        try {
            const int rc = runner(fc, c.opt);
            if (rc != 0) {
                const std::string msg = "runner returned exit code " + std::to_string(rc);
                results[i] = {false, msg, elapsed()};
                std::cout << "FAILED: " << msg << "\n" << std::flush;
            } else {
                const double secs = elapsed();
                results[i] = {true, "", secs};
                std::cout << "OK (" << fmt_seconds(secs) << " s)\n" << std::flush;
            }
        } catch (const std::exception& e) {
            const std::string msg = e.what();
            results[i] = {false, msg, elapsed()};
            std::cout << "FAILED: " << msg << "\n" << std::flush;
        } catch (...) {
            results[i] = {false, "unknown error", elapsed()};
            std::cout << "FAILED: unknown error\n" << std::flush;
        }
    }
    }

    int n_ok = 0;
    int n_failed = 0;
    for (const CaseResult& r : results) (r.ok ? n_ok : n_failed)++;

    json summary;
    summary["n_cases"] = cases.size();
    summary["n_ok"] = n_ok;
    summary["n_failed"] = n_failed;
    json arr = json::array();
    for (size_t i = 0; i < cases.size(); ++i) {
        json entry;
        entry["index"] = i;
        entry["label"] = cases[i].label;
        entry["out"] = cases[i].opt.outJson;
        entry["ok"] = results[i].ok;
        entry["error"] = results[i].error;
        entry["params"] = json(cases[i].params);
        entry["seconds"] = results[i].seconds;
        arr.push_back(std::move(entry));
    }
    summary["cases"] = std::move(arr);

    const std::filesystem::path summary_path = std::filesystem::path(pc.outDir) / "sweep_summary.json";
    {
        std::ofstream out(summary_path, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot write summary '" + summary_path.string() + "'");
        out << summary.dump(2) << "\n";
        out.flush();
        if (!out) throw std::runtime_error("failed writing summary '" + summary_path.string() + "'");
    }

    std::cout << "sweep done: " << n_ok << " ok, " << n_failed << " failed; summary: "
              << summary_path.string() << "\n";
    return n_failed == 0 ? 0 : 2;
}

int cli_main(int argc, char** argv, const std::function<int(const FoamCase&, const RunOptions&)>& runner)
{
    try {
        const ParsedCommand pc = parse_cli(argc, argv);
        if (pc.help) {
            print_usage(std::cout);
            return 0;
        }
        if (pc.version) {
            std::cout << kVersion << "\n";
            return 0;
        }
        if (pc.command == "devices") {
            printDeviceInfo();
            return 0;
        }
        if (pc.command == "run") return run_command(pc, runner);
        if (pc.command == "sweep") return sweep_command(pc, runner);
        throw std::runtime_error("no command given (try 'fvmcfd --help')");
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc > 1 && std::string(argv[1]) == "vof") {
        try {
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
                else if (a == "--help" || a == "-h") {
                    std::cout << "Usage: fvmcfd vof --case <dir> [--steps N] [--end-time T] [--dt D] [--time 0]\n"
                                 "                  [--out json] [--write-fields dir] [--print-every N] [--quiet] [--verbose]\n";
                    return 0;
                } else throw std::runtime_error("unknown vof option '" + a + "'");
            }
            if (caseDir.empty()) throw std::runtime_error("vof: --case <dir> is required");
            if (cfg.outJson.empty()) cfg.outJson = caseDir + "/vof_result.json";
            return gpufvm::run_vof_case(caseDir, cfg);
        } catch (const std::exception& e) {
            std::cerr << "error: " << e.what() << "\n";
            return 1;
        }
    }
    if (argc > 1 && std::string(argv[1]) == "checkmesh") {
        try {
            std::string caseDir, jsonFile;
            for (int i = 2; i < argc; ++i) {
                const std::string a = argv[i];
                auto next = [&]() -> std::string {
                    if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
                    return argv[++i];
                };
                if (a == "--case") caseDir = next();
                else if (a == "--json" || a == "--out") jsonFile = next();
                else if (a == "--help" || a == "-h") {
                    std::cout << "Usage: fvmcfd checkmesh --case <dir> [--json <file>]\n";
                    return 0;
                } else throw std::runtime_error("unknown checkmesh option '" + a + "'");
            }
            if (caseDir.empty()) throw std::runtime_error("checkmesh: --case <dir> is required");
            fvmcfd::CheckMeshOptions opt;
            opt.caseDir = caseDir;
            opt.jsonOut = jsonFile;
            return fvmcfd::checkMeshCase(opt);
        } catch (const std::exception& e) {
            std::cerr << "error: " << e.what() << "\n";
            return 1;
        }
    }
    if (argc > 1 && std::string(argv[1]) == "blockmesh") {
        try {
            std::string dictFile, outCase, caseDir;
            for (int i = 2; i < argc; ++i) {
                const std::string a = argv[i];
                auto next = [&]() -> std::string {
                    if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
                    return argv[++i];
                };
                if (a == "--dict") dictFile = next();
                else if (a == "--out") outCase = next();
                else if (a == "--case") caseDir = next();
                else if (a == "--help" || a == "-h") {
                    std::cout << "Usage: fvmcfd blockmesh (--dict <blockMeshDict> | --case <dir>) [--out <caseDir>]\n";
                    return 0;
                } else throw std::runtime_error("unknown blockmesh option '" + a + "'");
            }
            if (dictFile.empty()) {
                if (caseDir.empty())
                    throw std::runtime_error("blockmesh: --dict <blockMeshDict> or --case <dir> is required");
                dictFile = caseDir + "/system/blockMeshDict";
            }
            if (outCase.empty()) {
                if (caseDir.empty())
                    throw std::runtime_error("blockmesh: --out <caseDir> is required when --case is not given");
                outCase = caseDir;
            }
            return fvmcfd::blockMeshCase(dictFile, outCase);
        } catch (const std::exception& e) {
            std::cerr << "error: " << e.what() << "\n";
            return 1;
        }
    }
    if (argc > 1 && std::string(argv[1]) == "refine") {
        try {
            std::string caseDir, outCase, timeName = "0";
            int levels = 1;
            fvmcfd::RefineCriteria crit;
            for (int i = 2; i < argc; ++i) {
                const std::string a = argv[i];
                auto next = [&]() -> std::string {
                    if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
                    return argv[++i];
                };
                if (a == "--case") caseDir = next();
                else if (a == "--out-case") outCase = next();
                else if (a == "--time") timeName = next();
                else if (a == "--levels") levels = std::stoi(next());
                else if (a == "--box") {
                    crit.useBox = true;
                    double v6[6];
                    for (int k = 0; k < 6; ++k) v6[k] = std::stod(next());
                    crit.bmin[0] = v6[0]; crit.bmin[1] = v6[2]; crit.bmin[2] = v6[4];
                    crit.bmax[0] = v6[1]; crit.bmax[1] = v6[3]; crit.bmax[2] = v6[5];
                } else if (a == "--field") crit.field = next();
                else if (a == "--threshold") crit.threshold = std::stod(next());
                else if (a == "--help") {
                    std::cout << "Usage: fvmcfd refine --case <dir> --out-case <dir> [--time 0] [--levels N] [--box x0 x1 y0 y1 z0 z1] [--field U --threshold 0.5]\n";
                    return 0;
                } else throw std::runtime_error("unknown refine option '" + a + "'");
            }
            if (caseDir.empty() || outCase.empty()) throw std::runtime_error("refine: --case and --out-case are required");
            fvmcfd::writeRefinedCaseSelected(caseDir, timeName, outCase, levels, crit);
            std::cout << "refined: " << outCase << "\n";
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "error: " << e.what() << "\n";
            return 1;
        }
    }
    return cli_main(argc, argv, [](const FoamCase& fc, const RunOptions& opt) -> int {
        runSimulation(fc, opt);
        return 0;
    });
}
