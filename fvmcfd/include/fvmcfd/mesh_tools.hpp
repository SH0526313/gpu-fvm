// fvmcfd — mesh utilities: checkmesh (quality diagnostics) and blockmesh
// (single-hex blockMeshDict subset -> OpenFOAM ASCII polyMesh). Host-only.
#pragma once

#include "fvmcfd/types.hpp"

#include <string>

namespace fvmcfd {

struct CheckMeshOptions {
    std::string caseDir;
    std::string jsonOut;   // optional: write the full diagnostics report as JSON
};

// Reads constant/polyMesh only (points, faces, owner, neighbour, boundary).
// No fields, no system/constant dictionaries are read.
PolyMesh readPolyMeshOnly(const std::string& caseDir);

// Prints the mesh statistics / quality report for constant/polyMesh of a case.
// Exit code: 0 when no FAIL-level issue is found (WARNINGs allowed), 1 on a FAIL.
// Throws std::runtime_error on unreadable or structurally invalid meshes.
int checkMeshCase(const CheckMeshOptions& opt);

// Generates constant/polyMesh from a blockMeshDict subset into outCase.
// Single hex block, simpleGrading (uniform or a single expansion ratio per
// direction), boundary patch faces, defaultPatch; edges and mergePatchPairs
// are parsed and ignored with a note. Throws std::runtime_error on unsupported
// or malformed input.
int blockMeshCase(const std::string& dictFile, const std::string& outCase);

}  // namespace fvmcfd
