// fvmcfd — CLI option parsing and sweep expansion (header-only, host side)
#pragma once

#include "fvmcfd/solver.hpp"

#include "../../third_party/nlohmann/json.hpp"

#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fvmcfd {
namespace cli {

using json = nlohmann::json;

// ---------------------------------------------------------------- scalars --

inline double parse_double_arg(const std::string& flag, const std::string& s)
{
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0])))
        throw std::runtime_error("invalid number for " + flag + ": '" + s + "'");
    try {
        size_t pos = 0;
        const double v = std::stod(s, &pos);
        if (pos != s.size() || !std::isfinite(v))
            throw std::runtime_error("invalid number for " + flag + ": '" + s + "'");
        return v;
    } catch (const std::runtime_error&) {
        throw;
    } catch (...) {
        throw std::runtime_error("invalid number for " + flag + ": '" + s + "'");
    }
}

inline long long parse_int_arg(const std::string& flag, const std::string& s)
{
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0])))
        throw std::runtime_error("invalid integer for " + flag + ": '" + s + "'");
    try {
        size_t pos = 0;
        const long long v = std::stoll(s, &pos, 10);
        if (pos != s.size())
            throw std::runtime_error("invalid integer for " + flag + ": '" + s + "'");
        return v;
    } catch (const std::runtime_error&) {
        throw;
    } catch (...) {
        throw std::runtime_error("invalid integer for " + flag + ": '" + s + "'");
    }
}

inline int parse_int32_arg(const std::string& flag, const std::string& s)
{
    const long long v = parse_int_arg(flag, s);
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max())
        throw std::runtime_error("integer out of 32-bit range for " + flag + ": '" + s + "'");
    return static_cast<int>(v);
}

inline bool parse_bool_arg(const std::string& flag, const std::string& s)
{
    if (s == "1" || s == "true" || s == "yes" || s == "on") return true;
    if (s == "0" || s == "false" || s == "no" || s == "off") return false;
    throw std::runtime_error("invalid boolean for " + flag + ": '" + s + "'");
}

inline int parse_motion_mode(const std::string& s)
{
    if (s == "case") return 0;
    if (s == "none") return 1;
    if (s == "ramp") return 2;
    if (s == "sine") return 3;
    if (s == "constant") return 4;
    throw std::runtime_error("invalid motion mode '" + s + "' (expected case|none|ramp|sine|constant)");
}

inline std::string parse_turb_model(const std::string& s)
{
    if (s == "case" || s == "laminar" || s == "kOmegaSST" || s == "kEpsilon" || s == "SpalartAllmaras"
        || s == "spalartAllmaras" || s == "smagorinsky" || s == "wale")
        return s;
    throw std::runtime_error("invalid turbulence model '" + s + "' (expected case|laminar|kOmegaSST|kEpsilon|SpalartAllmaras|smagorinsky|wale)");
}

// ------------------------------------------------------- CLI override set --

struct CliOverrides {
    std::optional<int> device;
    std::optional<double> dt;
    std::optional<long long> maxSteps;
    std::optional<double> endTime;
    std::optional<int> motionMode;
    std::optional<double> omega;
    std::optional<std::array<double, 3>> axis;
    std::optional<std::array<double, 3>> origin;
    std::optional<double> uInf;
    std::optional<double> kReduced;
    std::optional<double> kOmega;
    std::optional<double> alphaMeanDeg;
    std::optional<double> alphaAmpDeg;
    std::optional<double> alphaStartDeg;
    std::optional<double> alphaEndDeg;
    std::optional<double> chord;
    std::optional<std::string> turbModel;
    std::optional<double> cs;
    std::optional<double> cw;
    std::optional<int> nOuter;
    std::optional<int> nCorrectors;
    std::optional<int> maxIterP;
    std::optional<int> maxIterU;
    std::optional<int> maxIterTurb;
    std::optional<double> pRelTol;
    std::optional<double> pFinalRelTol;
    std::optional<double> uRelTol;
    std::optional<double> uFinalRelTol;
    std::optional<double> turbRelTol;
    std::optional<double> turbFinalRelTol;
    std::optional<int> printEvery;
    std::optional<bool> uniformInit;
    std::optional<bool> steady;
    std::optional<bool> writeProfiles;
    std::optional<std::string> fieldsDir;
    std::optional<int> writeFieldsEvery;
    std::optional<bool> quiet;
    std::optional<bool> verbose;
};

inline void apply_overrides(RunOptions& opt, const CliOverrides& ov)
{
    if (ov.device) opt.device = *ov.device;
    if (ov.dt) opt.dt = *ov.dt;
    if (ov.maxSteps) opt.maxSteps = *ov.maxSteps;
    if (ov.endTime) opt.endTime = *ov.endTime;
    if (ov.motionMode) opt.motionMode = *ov.motionMode;
    if (ov.omega) opt.omega = *ov.omega;
    if (ov.axis) {
        opt.hasAxis = true;
        for (int k = 0; k < 3; ++k) opt.axis[k] = (*ov.axis)[k];
    }
    if (ov.origin) {
        opt.hasOrigin = true;
        for (int k = 0; k < 3; ++k) opt.origin[k] = (*ov.origin)[k];
    }
    if (ov.uInf) opt.uInf = *ov.uInf;
    if (ov.kReduced) opt.kReduced = *ov.kReduced;
    if (ov.kOmega) opt.kOmega = *ov.kOmega;
    if (ov.alphaMeanDeg) opt.alphaMeanDeg = *ov.alphaMeanDeg;
    if (ov.alphaAmpDeg) opt.alphaAmpDeg = *ov.alphaAmpDeg;
    if (ov.alphaStartDeg) opt.alphaStartDeg = *ov.alphaStartDeg;
    if (ov.alphaEndDeg) opt.alphaEndDeg = *ov.alphaEndDeg;
    if (ov.chord) opt.chord = *ov.chord;
    if (ov.turbModel) opt.turbModel = *ov.turbModel;
    if (ov.cs) opt.cs = *ov.cs;
    if (ov.cw) opt.cw = *ov.cw;
    if (ov.nOuter) opt.nOuter = *ov.nOuter;
    if (ov.nCorrectors) opt.nCorrectors = *ov.nCorrectors;
    if (ov.maxIterP) opt.maxIterP = *ov.maxIterP;
    if (ov.maxIterU) opt.maxIterU = *ov.maxIterU;
    if (ov.maxIterTurb) opt.maxIterTurb = *ov.maxIterTurb;
    if (ov.pRelTol) { opt.pRelTol = *ov.pRelTol; opt.pRelTolSet = true; }
    if (ov.pFinalRelTol) { opt.pFinalRelTol = *ov.pFinalRelTol; opt.pFinalRelTolSet = true; }
    if (ov.uRelTol) { opt.uRelTol = *ov.uRelTol; opt.uRelTolSet = true; }
    if (ov.uFinalRelTol) { opt.uFinalRelTol = *ov.uFinalRelTol; opt.uFinalRelTolSet = true; }
    if (ov.turbRelTol) { opt.turbRelTol = *ov.turbRelTol; opt.turbRelTolSet = true; }
    if (ov.turbFinalRelTol) { opt.turbFinalRelTol = *ov.turbFinalRelTol; opt.turbFinalRelTolSet = true; }
    if (ov.printEvery) opt.printEvery = *ov.printEvery;
    if (ov.uniformInit) opt.uniformInit = *ov.uniformInit;
    if (ov.steady) opt.steady = *ov.steady;
    if (ov.writeProfiles) opt.writeProfiles = *ov.writeProfiles;
    if (ov.fieldsDir) opt.fieldsDir = *ov.fieldsDir;
    if (ov.writeFieldsEvery) opt.writeFieldsEvery = *ov.writeFieldsEvery;
    if (ov.quiet) opt.quiet = *ov.quiet;
    if (ov.verbose) opt.verbose = *ov.verbose;
}

// ------------------------------------------------------------ CLI parsing --

struct ParsedCommand {
    std::string command;  // "run" | "sweep" | "devices" | ""
    bool help = false;
    bool version = false;
    bool hasCase = false;
    std::string caseDir;
    bool hasTime = false;
    std::string timeName;
    bool hasOut = false;
    std::string outJson;
    bool hasSweep = false;
    std::string sweepFile;
    bool hasOutDir = false;
    std::string outDir;
    int jobs = 1;            // sweep: number of concurrent child processes
    CliOverrides overrides;
};

inline ParsedCommand parse_cli(int argc, char** argv)
{
    ParsedCommand pc;
    if (argc < 2) throw std::runtime_error("no command given (try 'fvmcfd --help')");
    const std::string cmd = argv[1];
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
        pc.help = true;
        return pc;
    }
    if (cmd == "--version" || cmd == "-V") {
        pc.version = true;
        return pc;
    }
    if (cmd == "run" || cmd == "sweep" || cmd == "devices") pc.command = cmd;
    else throw std::runtime_error("unknown command '" + cmd + "' (expected run | sweep | devices)");

    int i = 2;
    while (i < argc) {
        const std::string tok = argv[i++];
        if (tok == "--help" || tok == "-h") {
            pc.help = true;
            return pc;
        }
        if (tok == "--version") {
            pc.version = true;
            return pc;
        }
        if (pc.command == "devices") throw std::runtime_error("unexpected argument '" + tok + "' for 'devices'");

        std::string name = tok;
        if (tok.size() > 1 && tok[0] == '-' && tok[1] != '-') name = "-" + tok;  // -flag -> --flag
        std::string inline_val;
        bool has_inline = false;
        const auto eq = name.find('=');
        if (eq != std::string::npos) {
            inline_val = name.substr(eq + 1);
            name = name.substr(0, eq);
            has_inline = true;
        }

        auto need = [&](const std::string& flag) -> std::string {
            if (has_inline) return inline_val;
            if (i >= argc) throw std::runtime_error("missing value for " + flag);
            const std::string v = argv[i];
            if (v.size() > 2 && v[0] == '-' && v[1] == '-')
                throw std::runtime_error("missing value for " + flag + " (got option '" + v + "')");
            ++i;
            return v;
        };
        auto need_int = [&](const std::string& flag) -> int { return parse_int32_arg(flag, need(flag)); };
        auto need_ll = [&](const std::string& flag) -> long long { return parse_int_arg(flag, need(flag)); };
        auto need_dbl = [&](const std::string& flag) -> double { return parse_double_arg(flag, need(flag)); };
        auto need_bool = [&](const std::string& flag) -> bool {
            return has_inline ? parse_bool_arg(flag, inline_val) : true;
        };
        auto need_vec3 = [&](const std::string& flag) -> std::array<double, 3> {
            std::array<double, 3> a{};
            a[0] = parse_double_arg(flag, need(flag));
            for (int k = 1; k < 3; ++k) {
                if (i >= argc)
                    throw std::runtime_error("missing value for " + flag + " (need 3 numbers)");
                a[k] = parse_double_arg(flag, argv[i++]);
            }
            return a;
        };

        if (name == "--case") {
            pc.caseDir = need(name);
            pc.hasCase = true;
        } else if (name == "--time") {
            pc.timeName = need(name);
            pc.hasTime = true;
        } else if (name == "--out") {
            pc.outJson = need(name);
            pc.hasOut = true;
        } else if (name == "--sweep") {
            pc.sweepFile = need(name);
            pc.hasSweep = true;
        } else if (name == "--outdir") {
            pc.outDir = need(name);
            pc.hasOutDir = true;
        } else if (name == "--jobs") {
            pc.jobs = need_int(name);
            if (pc.jobs < 1) throw std::runtime_error("--jobs must be >= 1");
        } else if (name == "--device") {
            pc.overrides.device = need_int(name);
        } else if (name == "--dt") {
            pc.overrides.dt = need_dbl(name);
        } else if (name == "--steps") {
            pc.overrides.maxSteps = need_ll(name);
        } else if (name == "--end-time") {
            pc.overrides.endTime = need_dbl(name);
        } else if (name == "--motion") {
            pc.overrides.motionMode = parse_motion_mode(need(name));
        } else if (name == "--omega") {
            pc.overrides.omega = need_dbl(name);
        } else if (name == "--axis") {
            pc.overrides.axis = need_vec3(name);
        } else if (name == "--origin") {
            pc.overrides.origin = need_vec3(name);
        } else if (name == "--u") {
            pc.overrides.uInf = need_dbl(name);
        } else if (name == "--k") {
            pc.overrides.kReduced = need_dbl(name);
        } else if (name == "--k-omega") {
            pc.overrides.kOmega = need_dbl(name);
        } else if (name == "--alpha-mean") {
            pc.overrides.alphaMeanDeg = need_dbl(name);
        } else if (name == "--alpha-amp") {
            pc.overrides.alphaAmpDeg = need_dbl(name);
        } else if (name == "--alpha-start") {
            pc.overrides.alphaStartDeg = need_dbl(name);
        } else if (name == "--alpha-end") {
            pc.overrides.alphaEndDeg = need_dbl(name);
        } else if (name == "--chord") {
            pc.overrides.chord = need_dbl(name);
        } else if (name == "--turb") {
            pc.overrides.turbModel = parse_turb_model(need(name));
        } else if (name == "--cs") {
            pc.overrides.cs = need_dbl(name);
        } else if (name == "--cw") {
            pc.overrides.cw = need_dbl(name);
        } else if (name == "--n-outer") {
            pc.overrides.nOuter = need_int(name);
        } else if (name == "--n-correctors") {
            pc.overrides.nCorrectors = need_int(name);
        } else if (name == "--max-iter-p") {
            pc.overrides.maxIterP = need_int(name);
        } else if (name == "--max-iter-u") {
            pc.overrides.maxIterU = need_int(name);
        } else if (name == "--max-iter-turb") {
            pc.overrides.maxIterTurb = need_int(name);
        } else if (name == "--p-rel-tol") {
            pc.overrides.pRelTol = need_dbl(name);
        } else if (name == "--p-final-rel-tol") {
            pc.overrides.pFinalRelTol = need_dbl(name);
        } else if (name == "--u-rel-tol") {
            pc.overrides.uRelTol = need_dbl(name);
        } else if (name == "--u-final-rel-tol") {
            pc.overrides.uFinalRelTol = need_dbl(name);
        } else if (name == "--turb-rel-tol") {
            pc.overrides.turbRelTol = need_dbl(name);
        } else if (name == "--turb-final-rel-tol") {
            pc.overrides.turbFinalRelTol = need_dbl(name);
        } else if (name == "--print-every") {
            pc.overrides.printEvery = need_int(name);
        } else if (name == "--uniform-init") {
            pc.overrides.uniformInit = need_bool(name);
        } else if (name == "--steady") {
            pc.overrides.steady = need_bool(name);
        } else if (name == "--write-profiles") {
            pc.overrides.writeProfiles = need_bool(name);
        } else if (name == "--fields-dir") {
            pc.overrides.fieldsDir = need(name);
        } else if (name == "--write-fields-every") {
            pc.overrides.writeFieldsEvery = need_int(name);
        } else if (name == "--quiet") {
            pc.overrides.quiet = need_bool(name);
        } else if (name == "--verbose") {
            pc.overrides.verbose = need_bool(name);
        } else if (name.rfind("--", 0) != 0) {
            throw std::runtime_error("unexpected argument '" + tok + "'");
        } else {
            throw std::runtime_error("unknown flag '" + name + "'");
        }
    }
    return pc;
}

// --------------------------------------------------- sweep JSON parameters --

inline double param_as_double(const std::string& name, const json& v)
{
    if (!v.is_number()) throw std::runtime_error("sweep parameter '" + name + "' must be a number");
    const double d = v.get<double>();
    if (!std::isfinite(d)) throw std::runtime_error("sweep parameter '" + name + "' must be a finite number");
    return d;
}

inline long long param_as_integer(const std::string& name, const json& v)
{
    if (!v.is_number()) throw std::runtime_error("sweep parameter '" + name + "' must be an integer");
    if (v.is_number_unsigned()) {
        const unsigned long long u = v.get<unsigned long long>();
        if (u > static_cast<unsigned long long>(std::numeric_limits<long long>::max()))
            throw std::runtime_error("sweep parameter '" + name + "' is out of range");
        return static_cast<long long>(u);
    }
    if (v.is_number_integer()) return v.get<long long>();
    const double d = v.get<double>();
    if (!std::isfinite(d) || d != std::floor(d))
        throw std::runtime_error("sweep parameter '" + name + "' must be an integer");
    const double limit = std::ldexp(1.0, 63);
    if (d < -limit || d >= limit)
        throw std::runtime_error("sweep parameter '" + name + "' is out of range");
    return static_cast<long long>(d);
}

inline int param_as_int(const std::string& name, const json& v)
{
    const long long x = param_as_integer(name, v);
    if (x < std::numeric_limits<int>::min() || x > std::numeric_limits<int>::max())
        throw std::runtime_error("sweep parameter '" + name + "' is out of range for a 32-bit integer");
    return static_cast<int>(x);
}

inline std::string param_as_string(const std::string& name, const json& v)
{
    if (!v.is_string()) throw std::runtime_error("sweep parameter '" + name + "' must be a string");
    return v.get<std::string>();
}

inline bool param_as_bool(const std::string& name, const json& v)
{
    if (!v.is_boolean()) throw std::runtime_error("sweep parameter '" + name + "' must be a boolean");
    return v.get<bool>();
}

inline void apply_param_json(RunOptions& opt, const std::string& name, const json& v)
{
    if (name == "u") opt.uInf = param_as_double(name, v);
    else if (name == "k") opt.kReduced = param_as_double(name, v);
    else if (name == "k_omega") opt.kOmega = param_as_double(name, v);
    else if (name == "alpha_mean") opt.alphaMeanDeg = param_as_double(name, v);
    else if (name == "alpha_amp") opt.alphaAmpDeg = param_as_double(name, v);
    else if (name == "alpha_start") opt.alphaStartDeg = param_as_double(name, v);
    else if (name == "alpha_end") opt.alphaEndDeg = param_as_double(name, v);
    else if (name == "dt") opt.dt = param_as_double(name, v);
    else if (name == "steps") opt.maxSteps = param_as_integer(name, v);
    else if (name == "end_time") opt.endTime = param_as_double(name, v);
    else if (name == "motion") opt.motionMode = parse_motion_mode(param_as_string(name, v));
    else if (name == "omega") opt.omega = param_as_double(name, v);
    else if (name == "turb") opt.turbModel = parse_turb_model(param_as_string(name, v));
    else if (name == "cs") opt.cs = param_as_double(name, v);
    else if (name == "cw") opt.cw = param_as_double(name, v);
    else if (name == "chord") opt.chord = param_as_double(name, v);
    else if (name == "n_outer") opt.nOuter = param_as_int(name, v);
    else if (name == "n_correctors") opt.nCorrectors = param_as_int(name, v);
    else if (name == "uniform_init") opt.uniformInit = param_as_bool(name, v);
    else if (name == "print_every") opt.printEvery = param_as_int(name, v);
    else if (name == "device") opt.device = param_as_int(name, v);
    else throw std::runtime_error("unknown sweep parameter '" + name + "'");
}

inline void validate_param_json(const std::string& name, const json& v)
{
    RunOptions probe;
    apply_param_json(probe, name, v);
}

// ------------------------------------------------------------ sweep spec --

struct SweepSpec {
    RunOptions base;
    std::vector<std::pair<std::string, std::vector<json>>> grid;  // sorted by parameter name
};

inline std::vector<std::pair<std::string, std::vector<json>>> parse_grid_object(const json& g)
{
    if (!g.is_object()) throw std::runtime_error("sweep 'grid' must be an object");
    std::vector<std::pair<std::string, std::vector<json>>> out;
    for (auto it = g.begin(); it != g.end(); ++it) {
        const std::string& name = it.key();
        const json& v = it.value();
        if (!v.is_array())
            throw std::runtime_error("sweep grid parameter '" + name + "' must be an array of values");
        std::vector<json> vals;
        for (const json& e : v) {
            validate_param_json(name, e);
            vals.push_back(e);
        }
        if (vals.empty())
            throw std::runtime_error("sweep grid parameter '" + name + "' has no values");
        out.emplace_back(name, std::move(vals));
    }
    return out;
}

inline SweepSpec parse_sweep_spec(const json& j)
{
    if (!j.is_object()) throw std::runtime_error("sweep file must contain a JSON object");
    SweepSpec spec;
    const bool has_base = j.contains("base");
    const bool has_grid = j.contains("grid");
    if (has_base || has_grid) {
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() != "base" && it.key() != "grid")
                throw std::runtime_error("unknown top-level key '" + it.key() + "' in sweep file");
        }
        if (has_base) {
            const json& b = j.at("base");
            if (!b.is_object()) throw std::runtime_error("sweep 'base' must be an object");
            for (auto it = b.begin(); it != b.end(); ++it)
                apply_param_json(spec.base, it.key(), it.value());
        }
        if (has_grid) spec.grid = parse_grid_object(j.at("grid"));
    } else {
        spec.grid = parse_grid_object(j);
    }
    // grid keys sorted lexicographically; the first key varies slowest (itertools.product order)
    std::sort(spec.grid.begin(), spec.grid.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    return spec;
}

// -------------------------------------------------------------- labels --

inline std::string sanitize_label(const std::string& s)
{
    std::string out;
    out.reserve(s.size());
    for (const char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                        c == '_' || c == '.' || c == '+' || c == '-';
        out.push_back(ok ? static_cast<char>(c) : '-');
    }
    return out;
}

inline std::string format_number(double v)
{
    if (v == std::floor(v) && std::abs(v) < 1e15) {
        const long long iv = static_cast<long long>(v);
        if (static_cast<double>(iv) == v) return std::to_string(iv);
    }
    for (int prec = 1; prec <= 17; ++prec) {
        std::ostringstream os;
        os << std::setprecision(prec) << v;
        if (std::strtod(os.str().c_str(), nullptr) == v) return os.str();
    }
    std::ostringstream os;
    os << std::setprecision(17) << v;
    return os.str();
}

inline bool is_int_param(const std::string& name)
{
    return name == "steps" || name == "n_outer" || name == "n_correctors" ||
           name == "print_every" || name == "device";
}

inline std::string format_param_value(const std::string& name, const json& v)
{
    if (name == "motion" || name == "turb") return v.get<std::string>();
    if (name == "uniform_init") return v.get<bool>() ? "1" : "0";
    if (is_int_param(name)) return std::to_string(param_as_integer(name, v));
    return format_number(param_as_double(name, v));
}

// canonical order of parameters inside a label
inline const std::vector<std::string>& label_param_order()
{
    static const std::vector<std::string> kOrder = {
        "u", "k", "alpha_mean", "alpha_amp", "alpha_start", "alpha_end", "dt", "steps", "end_time",
        "motion", "omega", "turb", "cs", "cw", "chord", "n_outer", "n_correctors", "uniform_init",
        "print_every", "device"};
    return kOrder;
}

inline std::string build_label(const std::map<std::string, json>& params)
{
    std::string label;
    for (const std::string& key : label_param_order()) {
        const auto it = params.find(key);
        if (it == params.end()) continue;
        if (!label.empty()) label += "_";
        label += key;
        label += format_param_value(key, it->second);
    }
    return sanitize_label(label);
}

// -------------------------------------------------------- sweep expansion --

struct SweepCase {
    RunOptions opt;
    std::string label;
    std::map<std::string, json> params;
};

// Full Cartesian product over grid lists. grid must be sorted by key; the first key
// varies slowest (itertools.product order). Grid values are applied last, on top of
// sweepBase. outJson = <outDir>/<label>.json; labels are made unique by an index suffix.
inline std::vector<SweepCase> expand_sweep(
    const RunOptions& sweepBase,
    const std::vector<std::pair<std::string, std::vector<json>>>& grid,
    const std::string& outDir)
{
    for (const auto& kv : grid) {
        if (kv.second.empty())
            throw std::runtime_error("sweep grid parameter '" + kv.first + "' has no values");
    }
    std::string dir = outDir;
    if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir += '/';

    std::vector<SweepCase> cases;
    std::set<std::string> used;
    std::vector<size_t> pick(grid.size(), 0);

    std::function<void(size_t)> rec = [&](size_t depth) {
        if (depth == grid.size()) {
            SweepCase sc;
            sc.opt = sweepBase;
            for (size_t d = 0; d < grid.size(); ++d) {
                apply_param_json(sc.opt, grid[d].first, grid[d].second[pick[d]]);
                sc.params[grid[d].first] = grid[d].second[pick[d]];
            }
            std::string label = build_label(sc.params);
            if (label.empty()) label = "case";
            if (used.count(label) != 0) {
                const std::string base = label;
                std::string candidate = base + "_" + std::to_string(cases.size());
                while (used.count(candidate) != 0) candidate += "_";
                label = candidate;
            }
            used.insert(label);
            sc.label = label;
            sc.opt.outJson = dir + label + ".json";
            cases.push_back(std::move(sc));
            return;
        }
        for (size_t i = 0; i < grid[depth].second.size(); ++i) {
            pick[depth] = i;
            rec(depth + 1);
        }
    };
    rec(0);
    return cases;
}

}  // namespace cli
}  // namespace fvmcfd
