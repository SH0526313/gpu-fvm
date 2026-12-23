// language: C++, file: tests/test_cli_sweep.cpp, host unit test for CLI parsing + sweep expansion (no solver link)
#include "fvmcfd/cli.hpp"

#include <iostream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const std::string& what)
{
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::cout << "FAIL: " << what << "\n";
    }
}

template <typename Fn>
void check_throws(Fn&& fn, const std::string& needle, const std::string& what)
{
    ++g_checks;
    try {
        fn();
        ++g_failures;
        std::cout << "FAIL: " << what << " (no exception thrown)\n";
    } catch (const std::exception& e) {
        const std::string msg = e.what();
        if (msg.find(needle) == std::string::npos) {
            ++g_failures;
            std::cout << "FAIL: " << what << " (message '" << msg << "' lacks '" << needle << "')\n";
        }
    }
}

fvmcfd::cli::ParsedCommand parse_args(const std::vector<std::string>& args)
{
    std::vector<std::string> store = args;
    std::vector<char*> argv;
    argv.reserve(store.size());
    for (auto& s : store) argv.push_back(&s[0]);
    return fvmcfd::cli::parse_cli(static_cast<int>(argv.size()), argv.data());
}

}  // namespace

int main()
{
    using namespace fvmcfd::cli;
    using fvmcfd::RunOptions;

    // ---- form A: base + grid -------------------------------------------------
    const char* spec_a = R"({
        "base": {"motion": "sine", "alpha_mean": 0, "steps": 100, "dt": 0.001},
        "grid": {"u": [3, 4], "k": [0.05, 0.1], "alpha_amp": [6]}
    })";
    const SweepSpec spec = parse_sweep_spec(json::parse(spec_a));
    check(spec.grid.size() == 3, "form A: 3 grid params");
    check(spec.grid[0].first == "alpha_amp" && spec.grid[1].first == "k" && spec.grid[2].first == "u",
          "form A: grid keys sorted lexicographically");
    check(spec.base.motionMode == 3, "form A: base motion sine -> mode 3");
    check(spec.base.alphaMeanDeg == 0.0, "form A: base alpha_mean = 0");
    check(spec.base.maxSteps == 100, "form A: base steps = 100");
    check(spec.base.dt == 0.001, "form A: base dt = 0.001");

    const std::vector<SweepCase> cases = expand_sweep(spec.base, spec.grid, "out");
    check(cases.size() == 4, "form A: 4 combinations");
    // product order: alpha_amp (slowest), k, u (fastest)
    const char* labels_a[4] = {"u3_k0.05_alpha_amp6", "u4_k0.05_alpha_amp6",
                               "u3_k0.1_alpha_amp6", "u4_k0.1_alpha_amp6"};
    const double u_a[4] = {3, 4, 3, 4};
    const double k_a[4] = {0.05, 0.05, 0.1, 0.1};
    for (int i = 0; i < 4; ++i) {
        const std::string tag = std::to_string(i);
        check(cases[i].label == labels_a[i],
              "form A label[" + tag + "] = " + labels_a[i] + " (got " + cases[i].label + ")");
        check(cases[i].opt.uInf == u_a[i], "form A uInf[" + tag + "]");
        check(cases[i].opt.kReduced == k_a[i], "form A kReduced[" + tag + "]");
        check(cases[i].opt.alphaAmpDeg == 6.0, "form A alphaAmpDeg[" + tag + "]");
        check(cases[i].opt.motionMode == 3, "form A motionMode carried from base[" + tag + "]");
        check(cases[i].opt.alphaMeanDeg == 0.0, "form A alphaMeanDeg carried from base[" + tag + "]");
        check(cases[i].opt.maxSteps == 100, "form A maxSteps carried from base[" + tag + "]");
        check(cases[i].opt.dt == 0.001, "form A dt carried from base[" + tag + "]");
        check(cases[i].opt.outJson == std::string("out/") + labels_a[i] + ".json",
              "form A outJson[" + tag + "] (got " + cases[i].opt.outJson + ")");
    }
    check(cases[0].params.size() == 3, "form A: params map has all grid keys");
    check(cases[0].params.at("k") == json(0.05) && cases[3].params.at("u") == json(4),
          "form A: params map stores the case's grid values");

    // ---- form B: flat {param: [values]} -------------------------------------
    const SweepSpec flat = parse_sweep_spec(json::parse(R"({"u":[3,4],"steps":[10,20]})"));
    check(flat.grid.size() == 2, "flat: 2 grid params");
    check(flat.grid[0].first == "steps" && flat.grid[1].first == "u", "flat: sorted keys steps,u");
    const std::vector<SweepCase> vs = expand_sweep(flat.base, flat.grid, "o");
    check(vs.size() == 4, "flat: 4 combinations");
    // steps varies slowest, u fastest: (10,3) (10,4) (20,3) (20,4)
    check(vs[0].label == "u3_steps10" && vs[1].label == "u4_steps10" &&
              vs[2].label == "u3_steps20" && vs[3].label == "u4_steps20",
          "flat: product order (first sorted key varies slowest)");
    check(vs[0].opt.maxSteps == 10 && vs[1].opt.maxSteps == 10 &&
              vs[2].opt.maxSteps == 20 && vs[3].opt.maxSteps == 20,
          "flat: steps values");
    check(vs[0].opt.uInf == 3.0 && vs[1].opt.uInf == 4.0 &&
              vs[2].opt.uInf == 3.0 && vs[3].opt.uInf == 4.0,
          "flat: u values");

    // ---- CLI parse + override precedence ------------------------------------
    const ParsedCommand pc = parse_args({"fvmcfd", "sweep", "--case", "caseA", "--sweep", "s.json",
                                         "--outdir", "out", "--time", "0.12", "--dt", "0.25", "--u", "5",
                                         "--motion", "sine", "--axis", "0", "1", "0", "--uniform-init",
                                         "--quiet", "--turb", "kOmegaSST", "--n-outer", "3",
                                         "--p-final-rel-tol", "1e-6", "--write-fields-every", "50"});
    check(pc.command == "sweep" && pc.hasCase && pc.caseDir == "caseA", "parse: sweep command + case");
    check(pc.hasSweep && pc.sweepFile == "s.json" && pc.hasOutDir && pc.outDir == "out", "parse: sweep/outdir");
    check(pc.hasTime && pc.timeName == "0.12", "parse: --time");
    check(pc.overrides.dt.has_value() && *pc.overrides.dt == 0.25, "parse: --dt");
    check(pc.overrides.uInf.has_value() && *pc.overrides.uInf == 5.0, "parse: --u");
    check(pc.overrides.motionMode.has_value() && *pc.overrides.motionMode == 3, "parse: --motion sine");
    check(pc.overrides.axis.has_value() && (*pc.overrides.axis)[0] == 0.0 &&
              (*pc.overrides.axis)[1] == 1.0 && (*pc.overrides.axis)[2] == 0.0,
          "parse: --axis triple");
    check(pc.overrides.uniformInit.has_value() && *pc.overrides.uniformInit, "parse: --uniform-init");
    check(pc.overrides.quiet.has_value() && *pc.overrides.quiet, "parse: --quiet");
    check(pc.overrides.turbModel.has_value() && *pc.overrides.turbModel == "kOmegaSST", "parse: --turb");
    check(pc.overrides.nOuter.has_value() && *pc.overrides.nOuter == 3, "parse: --n-outer");
    check(pc.overrides.pFinalRelTol.has_value() && *pc.overrides.pFinalRelTol == 1e-6, "parse: --p-final-rel-tol");
    check(pc.overrides.writeFieldsEvery.has_value() && *pc.overrides.writeFieldsEvery == 50,
          "parse: --write-fields-every");

    const SweepSpec base_spec = parse_sweep_spec(json::parse(R"({"base":{"u":9,"dt":0.5},"grid":{"u":[3,4]}})"));
    RunOptions base = base_spec.base;
    apply_overrides(base, pc.overrides);
    check(base.uInf == 5.0 && base.dt == 0.25, "override: CLI applied on top of JSON base");
    const std::vector<SweepCase> ov = expand_sweep(base, base_spec.grid, "out");
    check(ov.size() == 2, "override: 2 combinations");
    check(ov[0].opt.uInf == 3.0 && ov[1].opt.uInf == 4.0, "override: grid applied last over CLI");
    check(ov[0].opt.dt == 0.25, "override: non-grid CLI dt survives");
    check(ov[0].opt.motionMode == 3 && ov[0].opt.hasAxis, "override: CLI flags carried into cases");
    check(ov[0].opt.uniformInit && ov[0].opt.quiet, "override: CLI bool flags carried into cases");
    check(ov[0].opt.hasOrigin == false, "override: origin untouched when not passed");

    // ---- single-dash / inline forms -----------------------------------------
    const ParsedCommand single = parse_args({"fvmcfd", "run", "-case", "c1", "-dt", "0.01", "-steps", "7"});
    check(single.command == "run" && single.caseDir == "c1", "parse: single-dash flags accepted (-case)");
    check(single.overrides.dt.has_value() && *single.overrides.dt == 0.01 &&
              single.overrides.maxSteps.has_value() && *single.overrides.maxSteps == 7,
          "parse: single-dash numbers");
    const ParsedCommand inline_eq = parse_args({"fvmcfd", "run", "--case=c2", "--dt=0.02", "--quiet=false"});
    check(inline_eq.caseDir == "c2" && inline_eq.overrides.dt.has_value() && *inline_eq.overrides.dt == 0.02 &&
              inline_eq.overrides.quiet.has_value() && !*inline_eq.overrides.quiet,
          "parse: --flag=value form");

    // ---- errors --------------------------------------------------------------
    check_throws([] { parse_sweep_spec(json::parse(R"({"grid":{"bogus":[1]}})")); },
                 "unknown sweep parameter 'bogus'", "unknown grid param rejected");
    check_throws([] { parse_sweep_spec(json::parse(R"({"base":{"bogus":1},"grid":{"u":[1]}})")); },
                 "unknown sweep parameter 'bogus'", "unknown base param rejected");
    check_throws([] { parse_sweep_spec(json::parse(R"({"grid":{"u":[]}})")); },
                 "has no values", "empty grid list rejected");
    check_throws([] { parse_sweep_spec(json::parse(R"({"u":["fast"]})")); },
                 "must be a number", "string for numeric grid param rejected");
    check_throws([] { parse_sweep_spec(json::parse(R"({"steps":[1.5]})")); },
                 "must be an integer", "non-integer steps rejected");
    check_throws([] { parse_sweep_spec(json::parse(R"({"motion":["spin"]})")); },
                 "invalid motion mode 'spin'", "invalid motion rejected");
    check_throws([] { parse_sweep_spec(json::parse(R"({"uniform_init":[1]})")); },
                 "must be a boolean", "non-bool uniform_init rejected");
    check_throws([] { parse_sweep_spec(json::parse(R"({"u": 3})")); },
                 "must be an array", "scalar in flat form rejected");
    check_throws([] { parse_args({"fvmcfd", "run", "--bogus", "1"}); },
                 "unknown flag '--bogus'", "unknown flag rejected");
    check_throws([] { parse_args({"fvmcfd", "run", "--dt"}); },
                 "missing value for --dt", "missing value rejected");
    check_throws([] { parse_args({"fvmcfd", "run", "--dt", "abc"}); },
                 "invalid number for --dt", "invalid number rejected");
    check_throws([] { parse_args({"fvmcfd", "run", "--dt", "nan"}); },
                 "invalid number for --dt", "non-finite number rejected");
    check_throws([] { parse_args({"fvmcfd", "run", "--steps", "12x"}); },
                 "invalid integer for --steps", "invalid integer rejected");
    check_throws([] { parse_args({"fvmcfd", "run", "--motion", "spin"}); },
                 "invalid motion mode 'spin'", "invalid --motion rejected");
    check_throws([] { parse_args({"fvmcfd", "run", "--turb", "bogus"}); },
                 "invalid turbulence model 'bogus'", "invalid --turb rejected");
    check_throws([] { parse_args({"fvmcfd", "wild"}); },
                 "unknown command 'wild'", "unknown command rejected");

    // ---- help / version / devices --------------------------------------------
    check(parse_args({"fvmcfd", "--help"}).help, "parse: --help");
    check(parse_args({"fvmcfd", "run", "--help"}).help, "parse: run --help");
    check(parse_args({"fvmcfd", "--version"}).version, "parse: --version");
    check(parse_args({"fvmcfd", "devices"}).command == "devices", "parse: devices");

    // ---- label uniqueness + sanitize + number format -------------------------
    const std::vector<SweepCase> dup = expand_sweep(
        RunOptions{}, {std::make_pair(std::string("u"), std::vector<json>{0.1, 0.1})}, "o");
    check(dup.size() == 2, "dup: 2 cases");
    check(dup[0].label == "u0.1" && dup[1].label == "u0.1_1",
          "dup: second label gets index suffix (got " + dup[0].label + ", " + dup[1].label + ")");
    check(sanitize_label("a b/c*d") == "a-b-c-d", "sanitize_label replaces disallowed chars");
    check(format_number(4.0) == "4" && format_number(0.0001) == "0.0001" &&
              format_number(0.05) == "0.05" && format_number(0.1) == "0.1" && format_number(-2.5) == "-2.5",
          "format_number compact round-trip");

    std::cout << g_checks << " checks, " << g_failures << " failure(s)\n";
    return g_failures == 0 ? 0 : 1;
}
