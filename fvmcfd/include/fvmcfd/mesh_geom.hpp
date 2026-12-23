// fvmcfd — host-side polyMesh geometry preprocessing
#pragma once

#include "fvmcfd/types.hpp"

#include <vector>

namespace fvmcfd {

struct MeshGeom {
    std::vector<Vec3> faceCentre;     // nFaces = Cf
    std::vector<Vec3> faceArea;       // nFaces = Sf (outward from owner)
    std::vector<double> magSf;        // nFaces
    std::vector<Vec3> cellCentre;     // nCells = C
    std::vector<double> cellVolume;   // nCells = V

    // OpenFOAM surfaceInterpolation conventions:
    //   delta      = nonOrthDeltaCoeffs = 1/max(n.d, 0.05*|d|)
    //                internal: d = C[nei] - C[own]; boundary: d = Cf - C[own]
    //   nonOrth    = k = |Sf|*(n - delta*d)   (internal; boundary k = 0)
    //   weight     = owner interpolation weight w (face value = w*own + (1-w)*nei)
    std::vector<double> delta;        // nFaces
    std::vector<Vec3> nonOrth;        // nFaces
    std::vector<double> weight;       // nFaces
    std::vector<double> deltaCoeffs;  // nFaces = 1/|d| (OpenFOAM deltaCoeffs)

    // Cell -> face adjacency (CSR). Every cell's faces appear exactly once.
    std::vector<int> cfStart;         // nCells + 1
    std::vector<int> cfFaces;         // global face indices: 2*nInternal + nBoundary entries

    // Process tag: -1 internal, otherwise patch index (size nFaces).
    std::vector<int> facePatch;

    // Wall distance: minimum distance from each cell centre to any face on a
    // patch whose polyMesh type is "wall" (0 if there is no wall patch).
    std::vector<double> wallDistance; // nCells
    std::vector<int> wallFaces;       // global face indices on wall patches
};

MeshGeom computeMeshGeom(const PolyMesh& mesh);

}  // namespace fvmcfd
