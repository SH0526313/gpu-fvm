// gpufvm - public run entry (used by gpufvm_main)
#pragma once

#include <string>

namespace gpufvm {

struct RunCfg {
    int steps = -1;
    double endTime = -1.0;
    double dt = -1.0;
    bool quiet = false;
    bool verbose = false;
    int printEvery = 0;
    std::string startTime;   // time directory name for restart (e.g. "142.03")
    std::string outJson;
    std::string writeFieldsDir;   // optional: write OpenFOAM-format fields here
};

int run_vof_case(const std::string& caseDir, const RunCfg& cfg);

}  // namespace gpufvm
