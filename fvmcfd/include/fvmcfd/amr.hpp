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

// Split only the marked cells (mark[c] != 0) into 8 children; unmarked cells are kept.
// Faces between refined and unrefined cells become hanging interfaces (multiple sub-faces
// owned by the refined children with the unrefined cell as neighbour).
RefinedMesh refineSelected2x(const PolyMesh& m, const std::vector<char>& mark);

// Build a new case directory: refined polyMesh + field files (zero-order parent value
// for every child) copied from <srcCase>/<timeName>. system/ and constant/ dictionaries
// are copied verbatim. levels = number of repeated uniform refinements.
void writeRefinedCase(const std::string& srcCase, const std::string& timeName,
                      const std::string& outCase, int levels);

// Selective refinement: cells whose centre is inside the box or whose |field| >= threshold
// are marked (both criteria can be combined). empty box / empty field disables that criterion.
struct RefineCriteria {
    bool useBox = false;
    double bmin[3] = {0, 0, 0};
    double bmax[3] = {0, 0, 0};
    std::string field;      // "", "U", "p", "T", "k", "omega", "nut"
    double threshold = 1e300;
};
void writeRefinedCaseSelected(const std::string& srcCase, const std::string& timeName,
                              const std::string& outCase, int levels, const RefineCriteria& crit);

}  // namespace fvmcfd
