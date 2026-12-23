// fvmcfd — OpenFOAM case reader (ASCII polyMesh, fields, system/constant dicts)
#pragma once

#include "fvmcfd/types.hpp"

#include <string>

namespace fvmcfd {

// Reads an OpenFOAM case directory. Throws std::runtime_error with a
// descriptive message on malformed input or an unsupported required feature.
//   caseDir : directory containing constant/polyMesh, system/, and <time>/
//   timeName: time directory with the fields to load (default "0")
FoamCase readFoamCase(const std::string& caseDir, const std::string& timeName = "0");

}  // namespace fvmcfd
