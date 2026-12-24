// fvmcfd — static uniform 2x mesh refinement (host side)
#pragma once
#include "fvmcfd/types.hpp"
#include <string>
#include <vector>

namespace fvmcfd {

struct RefinedMesh {
    PolyMesh mesh;
    std::vector<int> parentCell;   // size = new nCells; parent cell index of each child
};

// Uniformly split every hexahedral cell into 8 children (2x in each direction).
// Requires an all-hex mesh without cyclic/AMI/rotational-face data.
RefinedMesh refineUniform2x(const PolyMesh& m);

// Build a new case directory: refined polyMesh + field files (zero-order parent value
// for every child) copied from <srcCase>/<timeName>. system/ and constant/ dictionaries
// are copied verbatim. levels = number of repeated uniform refinements.
void writeRefinedCase(const std::string& srcCase, const std::string& timeName,
                      const std::string& outCase, int levels);

}  // namespace fvmcfd
