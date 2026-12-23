// fvmcfd — tests for computeMeshGeom on hand-built OpenFOAM-form PolyMesh fixtures
// language: C++17, host-only. Optional real-case run: define FVMCFD_TEST_FOAM_IO and
// link src/foam_io.cpp (argv[1] = case dir, default G:\work\pp_unsteady\cases\U3_k020).
#include "fvmcfd/mesh_geom.hpp"
#ifdef FVMCFD_TEST_FOAM_IO
#include "fvmcfd/foam_io.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace fvmcfd;

namespace {

int g_checks = 0;
int g_failures = 0;

void reportFail(const std::string& what)
{
    ++g_failures;
    std::printf("FAIL: %s\n", what.c_str());
}

void check(bool ok, const std::string& what)
{
    ++g_checks;
    if (!ok) reportFail(what);
}

void checkNear(double got, double want, double tol, const std::string& what)
{
    ++g_checks;
    if (!(std::fabs(got - want) <= tol)) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), " got=%.17g want=%.17g tol=%.3g", got, want, tol);
        reportFail(what + buf);
    }
}

void checkVec(const Vec3& got, const Vec3& want, double tol, const std::string& what)
{
    ++g_checks;
    const double err = std::max(std::fabs(got.x - want.x),
                                std::max(std::fabs(got.y - want.y), std::fabs(got.z - want.z)));
    if (!(err <= tol)) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), " got=(%.17g,%.17g,%.17g) want=(%.17g,%.17g,%.17g) tol=%.3g",
                      got.x, got.y, got.z, want.x, want.y, want.z, tol);
        reportFail(what + buf);
    }
}

template <class Fn>
void checkThrows(Fn&& fn, const std::string& what)
{
    ++g_checks;
    try {
        fn();
        reportFail(what + " (no exception thrown)");
    } catch (const std::runtime_error&) {
    } catch (...) {
        reportFail(what + " (wrong exception type)");
    }
}

// ------------------------------------------------------------------ fixtures

struct MeshAssembler {
    std::vector<Vec3> points;
    std::vector<std::vector<int>> faces;
    std::vector<int> owners;
    std::vector<int> neighbours;
    std::vector<PolyMesh::Patch> patches;

    void addFace(std::vector<int> verts, int own, int nei = -1)
    {
        if (nei >= 0 && static_cast<int>(neighbours.size()) != static_cast<int>(faces.size()))
            throw std::logic_error("internal faces must be added before boundary faces");
        faces.push_back(std::move(verts));
        owners.push_back(own);
        if (nei >= 0) neighbours.push_back(nei);
    }
    void addFace(std::initializer_list<int> verts, int own, int nei = -1)
    {
        addFace(std::vector<int>(verts), own, nei);
    }
    void addPatch(const std::string& name, const std::string& type, int startFace, int nFaces)
    {
        patches.push_back(PolyMesh::Patch{name, type, startFace, nFaces});
    }
    PolyMesh build() const
    {
        PolyMesh m;
        m.points = points;
        m.nPoints = static_cast<int>(points.size());
        m.nFaces = static_cast<int>(faces.size());
        m.nInternalFaces = static_cast<int>(neighbours.size());
        m.owner = owners;
        m.neighbour = neighbours;
        m.faceStart.reserve(faces.size() + 1);
        m.faceStart.push_back(0);
        for (const auto& f : faces) {
            m.faceVerts.insert(m.faceVerts.end(), f.begin(), f.end());
            m.faceStart.push_back(static_cast<int>(m.faceVerts.size()));
        }
        int nCells = 0;
        for (int o : owners) nCells = std::max(nCells, o + 1);
        for (int n : neighbours) nCells = std::max(nCells, n + 1);
        m.nCells = nCells;
        m.patches = patches;
        return m;
    }
};

// Structured hex mesh (nx x ny x nz cells). Faces are emitted internal-first in
// OpenFOAM convention (owner = lower cell index, normal owner -> neighbour), then
// boundary patches: left(x=0), right(x=max), bottomWall(y=0, wall), topWall(y=max, wall),
// front(z=0), back(z=max). Vertex order gives outward normals on boundary faces.
PolyMesh makeGridMesh(int nx, int ny, int nz, const std::function<Vec3(int, int, int)>& map)
{
    MeshAssembler as;
    const int px = nx + 1;
    const int py = ny + 1;
    auto pid = [px, py](int i, int j, int k) { return i + px * (j + py * k); };
    auto cid = [nx, ny](int i, int j, int k) { return i + nx * (j + ny * k); };

    for (int k = 0; k <= nz; ++k)
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i)
                as.points.push_back(map(i, j, k));

    // x-internal faces: normal +x
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i + 1 < nx; ++i)
                as.addFace({pid(i + 1, j, k), pid(i + 1, j + 1, k), pid(i + 1, j + 1, k + 1), pid(i + 1, j, k + 1)},
                           cid(i, j, k), cid(i + 1, j, k));
    // y-internal faces: normal +y
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j + 1 < ny; ++j)
            for (int i = 0; i < nx; ++i)
                as.addFace({pid(i, j + 1, k), pid(i, j + 1, k + 1), pid(i + 1, j + 1, k + 1), pid(i + 1, j + 1, k)},
                           cid(i, j, k), cid(i, j + 1, k));
    // z-internal faces: normal +z
    for (int k = 0; k + 1 < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i)
                as.addFace({pid(i, j, k + 1), pid(i + 1, j, k + 1), pid(i + 1, j + 1, k + 1), pid(i, j + 1, k + 1)},
                           cid(i, j, k), cid(i, j, k + 1));

    int start = static_cast<int>(as.faces.size());
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            as.addFace({pid(0, j, k), pid(0, j, k + 1), pid(0, j + 1, k + 1), pid(0, j + 1, k)}, cid(0, j, k));
    as.addPatch("left", "patch", start, static_cast<int>(as.faces.size()) - start);

    start = static_cast<int>(as.faces.size());
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            as.addFace({pid(nx, j, k), pid(nx, j + 1, k), pid(nx, j + 1, k + 1), pid(nx, j, k + 1)}, cid(nx - 1, j, k));
    as.addPatch("right", "patch", start, static_cast<int>(as.faces.size()) - start);

    start = static_cast<int>(as.faces.size());
    for (int k = 0; k < nz; ++k)
        for (int i = 0; i < nx; ++i)
            as.addFace({pid(i, 0, k), pid(i + 1, 0, k), pid(i + 1, 0, k + 1), pid(i, 0, k + 1)}, cid(i, 0, k));
    as.addPatch("bottomWall", "wall", start, static_cast<int>(as.faces.size()) - start);

    start = static_cast<int>(as.faces.size());
    for (int k = 0; k < nz; ++k)
        for (int i = 0; i < nx; ++i)
            as.addFace({pid(i, ny, k), pid(i, ny, k + 1), pid(i + 1, ny, k + 1), pid(i + 1, ny, k)}, cid(i, ny - 1, k));
    as.addPatch("topWall", "wall", start, static_cast<int>(as.faces.size()) - start);

    start = static_cast<int>(as.faces.size());
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
            as.addFace({pid(i, j, 0), pid(i, j + 1, 0), pid(i + 1, j + 1, 0), pid(i + 1, j, 0)}, cid(i, j, 0));
    as.addPatch("front", "patch", start, static_cast<int>(as.faces.size()) - start);

    start = static_cast<int>(as.faces.size());
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
            as.addFace({pid(i, j, nz), pid(i + 1, j, nz), pid(i + 1, j + 1, nz), pid(i, j + 1, nz)}, cid(i, j, nz - 1));
    as.addPatch("back", "patch", start, static_cast<int>(as.faces.size()) - start);

    return as.build();
}

// ------------------------------------------------------------------- tests

void testCartesian()
{
    PolyMesh m = makeGridMesh(2, 2, 1, [](int i, int j, int k) { return Vec3{double(i), double(j), double(k)}; });
    std::printf("topology: nCells=%d nFaces=%d nInternal=%d nPoints=%d faceVerts=%zu\n",
                m.nCells, m.nFaces, m.nInternalFaces, m.nPoints, m.faceVerts.size());
    check(m.nCells == 4 && m.nFaces == 20 && m.nInternalFaces == 4 && m.nPoints == 18,
          "cartesian topology: 4 cells / 20 faces / 4 internal / 18 points");
    // A zero-face patch must be tolerated.
    m.patches.push_back(PolyMesh::Patch{"emptyPatch", "empty", m.nFaces, 0});

    const MeshGeom g = computeMeshGeom(m);

    double total = 0.0;
    for (int c = 0; c < 4; ++c) {
        checkNear(g.cellVolume[c], 1.0, 1e-13, "cartesian V[cell " + std::to_string(c) + "]");
        total += g.cellVolume[c];
    }
    checkNear(total, 4.0, 1e-12, "cartesian sum V = 4");
    std::printf("cartesian: sum V = %.15g, per-cell V = %.15g\n", total, g.cellVolume[0]);

    const Vec3 wantC[4] = {{0.5, 0.5, 0.5}, {1.5, 0.5, 0.5}, {0.5, 1.5, 0.5}, {1.5, 1.5, 0.5}};
    for (int c = 0; c < 4; ++c)
        checkVec(g.cellCentre[c], wantC[c], 1e-13, "cartesian C[cell " + std::to_string(c) + "]");

    // Face 0: internal face on x=1 between cell 0 (owner) and cell 1.
    checkVec(g.faceArea[0], {1, 0, 0}, 1e-13, "cartesian internal Sf[0] = (1,0,0)");
    checkVec(g.faceCentre[0], {1.0, 0.5, 0.5}, 1e-13, "cartesian Cf[0] = (1,0.5,0.5)");
    checkNear(g.magSf[0], 1.0, 1e-13, "cartesian |Sf|[0] = 1");
    checkNear(g.deltaCoeffs[0], 1.0, 1e-13, "cartesian deltaCoeffs[0] = 1");
    checkNear(g.delta[0], 1.0, 1e-13, "cartesian delta[0] = 1");
    checkVec(g.nonOrth[0], {0, 0, 0}, 1e-13, "cartesian nonOrth[0] = 0");
    checkNear(g.weight[0], 0.5, 1e-13, "cartesian weight[0] = 0.5");
    check(g.facePatch[0] == -1, "cartesian facePatch[0] == -1 (internal)");

    // Face 2: internal face on y=1 between cell 0 and cell 2.
    checkVec(g.faceArea[2], {0, 1, 0}, 1e-13, "cartesian internal Sf[2] = (0,1,0)");
    checkVec(g.faceCentre[2], {0.5, 1.0, 0.5}, 1e-13, "cartesian Cf[2] = (0.5,1,0.5)");
    checkNear(g.delta[2], 1.0, 1e-13, "cartesian delta[2] = 1");
    checkNear(g.weight[2], 0.5, 1e-13, "cartesian weight[2] = 0.5");
    checkVec(g.nonOrth[2], {0, 0, 0}, 1e-13, "cartesian nonOrth[2] = 0");

    // Face 4: boundary face on x=0, patch "left".
    checkVec(g.faceArea[4], {-1, 0, 0}, 1e-13, "cartesian boundary Sf[4] = (-1,0,0)");
    checkVec(g.faceCentre[4], {0.0, 0.5, 0.5}, 1e-13, "cartesian Cf[4] = (0,0.5,0.5)");
    checkNear(g.magSf[4], 1.0, 1e-13, "cartesian |Sf|[4] = 1");
    checkNear(g.deltaCoeffs[4], 2.0, 1e-13, "cartesian deltaCoeffs[4] = 2");
    checkNear(g.delta[4], 2.0, 1e-13, "cartesian delta[4] = 2");
    checkVec(g.nonOrth[4], {0, 0, 0}, 1e-13, "cartesian nonOrth[4] = 0");
    checkNear(g.weight[4], 1.0, 1e-13, "cartesian weight[4] = 1 (boundary)");
    check(g.facePatch[4] == 0 && g.facePatch[5] == 0, "cartesian facePatch left == 0");

    // Face 6: boundary face on x=2, patch "right", owner cell 1.
    checkVec(g.faceArea[6], {1, 0, 0}, 1e-13, "cartesian boundary Sf[6] = (1,0,0)");
    checkVec(g.faceCentre[6], {2.0, 0.5, 0.5}, 1e-13, "cartesian Cf[6] = (2,0.5,0.5)");
    checkNear(g.deltaCoeffs[6], 2.0, 1e-13, "cartesian deltaCoeffs[6] = 2");
    check(g.facePatch[6] == 1, "cartesian facePatch right == 1");
    check(g.facePatch[8] == 2 && g.facePatch[10] == 3 && g.facePatch[12] == 4 && g.facePatch[16] == 5,
          "cartesian facePatch bottomWall/topWall/front/back == 2/3/4/5");

    // Walls: bottom (faces 8..9) and top (faces 10..11).
    check(g.wallFaces.size() == 4, "cartesian wallFaces count == 4");
    check(g.wallFaces == std::vector<int>({8, 9, 10, 11}), "cartesian wallFaces == {8,9,10,11}");
    for (int c = 0; c < 4; ++c)
        checkNear(g.wallDistance[c], 0.5, 1e-13, "cartesian wallDistance[cell " + std::to_string(c) + "] = 0.5");

    // Cell -> face CSR.
    check(g.cfStart.size() == 5 && g.cfFaces.size() == 24, "cartesian CSR sizes: cfStart 5, cfFaces 24");
    const std::vector<std::vector<int>> wantFaces = {
        {0, 2, 4, 8, 12, 16},
        {0, 3, 6, 9, 13, 17},
        {1, 2, 5, 10, 14, 18},
        {1, 3, 7, 11, 15, 19}};
    for (int c = 0; c < 4; ++c) {
        std::vector<int> got(g.cfFaces.begin() + g.cfStart[c], g.cfFaces.begin() + g.cfStart[c + 1]);
        std::sort(got.begin(), got.end());
        check(got == wantFaces[c], "cartesian cfFaces[cell " + std::to_string(c) + "]");
    }
}

void testSkewed()
{
    // Top layer (z=1) shifted +0.3 in x: cells are sheared parallelepipeds, V stays 1.
    auto map = [](int i, int j, int k) { return Vec3{double(i) + (k == 1 ? 0.3 : 0.0), double(j), double(k)}; };
    const PolyMesh m = makeGridMesh(2, 2, 1, map);
    const MeshGeom g = computeMeshGeom(m);

    double total = 0.0;
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (int c = 0; c < 4; ++c) {
        checkNear(g.cellVolume[c], 1.0, 1e-12, "skew V[cell " + std::to_string(c) + "]");
        total += g.cellVolume[c];
        cx += g.cellVolume[c] * g.cellCentre[c].x;
        cy += g.cellVolume[c] * g.cellCentre[c].y;
        cz += g.cellVolume[c] * g.cellCentre[c].z;
    }
    checkNear(total, 4.0, 1e-12, "skew sum V = 4");
    std::printf("skewed: sum V = %.15g, V[0] = %.15g, C[0] = (%.6f,%.6f,%.6f)\n",
                total, g.cellVolume[0], g.cellCentre[0].x, g.cellCentre[0].y, g.cellCentre[0].z);

    checkVec(g.cellCentre[0], {0.65, 0.5, 0.5}, 1e-12, "skew C[0] = (0.65,0.5,0.5)");
    checkVec(g.cellCentre[1], {1.65, 0.5, 0.5}, 1e-12, "skew C[1] = (1.65,0.5,0.5)");
    checkVec(g.cellCentre[2], {0.65, 1.5, 0.5}, 1e-12, "skew C[2] = (0.65,1.5,0.5)");
    checkVec(g.cellCentre[3], {1.65, 1.5, 0.5}, 1e-12, "skew C[3] = (1.65,1.5,0.5)");
    checkNear(cx / total, 1.15, 1e-12, "skew domain centroid x = 1.15");
    checkNear(cy / total, 1.0, 1e-12, "skew domain centroid y = 1.0");
    checkNear(cz / total, 0.5, 1e-12, "skew domain centroid z = 0.5");

    // Face 0: internal x-face between cell 0 and cell 1, plane x = 1 + 0.3 z.
    // Sf = (1,0,-0.3), |Sf| = sqrt(1.09), Cf = (1.15,0.5,0.5), d = (1,0,0).
    const double area = std::sqrt(1.09);
    checkVec(g.faceArea[0], {1.0, 0.0, -0.3}, 1e-13, "skew internal Sf[0] = (1,0,-0.3)");
    checkVec(g.faceCentre[0], {1.15, 0.5, 0.5}, 1e-13, "skew Cf[0] = (1.15,0.5,0.5)");
    checkNear(g.magSf[0], area, 1e-13, "skew |Sf|[0] = sqrt(1.09)");
    checkNear(g.deltaCoeffs[0], 1.0, 1e-13, "skew deltaCoeffs[0] = 1");
    checkNear(g.weight[0], 0.5, 1e-13, "skew weight[0] = 0.5");

    // Independent hand calculation of the non-orthogonal correction.
    const Vec3 d{1.0, 0.0, 0.0};
    const Vec3 nHat = g.faceArea[0] * (1.0 / g.magSf[0]);
    const double handDelta = 1.0 / std::max(dot(nHat, d), 0.05 * mag(d));
    const Vec3 handNonOrth = g.faceArea[0] - d * (g.magSf[0] * handDelta);
    checkNear(handDelta, area, 1e-13, "skew hand delta = sqrt(1.09)");
    checkNear(g.delta[0], handDelta, 1e-13, "skew delta[0] matches hand calculation");
    checkVec(g.nonOrth[0], {-0.09, 0.0, -0.3}, 1e-13, "skew nonOrth[0] = (-0.09,0,-0.3)");
    checkVec(g.nonOrth[0], handNonOrth, 1e-13, "skew nonOrth[0] matches hand formula");
    checkNear(mag(g.nonOrth[0]), std::sqrt(0.09 * 0.09 + 0.3 * 0.3), 1e-13, "skew |nonOrth[0]| = sqrt(0.0981)");
    std::printf("skewed: |Sf[0]| = %.12g, delta[0] = %.12g, nonOrth[0] = (%.12g, %.12g, %.12g), weight[0] = %.12g\n",
                g.magSf[0], g.delta[0], g.nonOrth[0].x, g.nonOrth[0].y, g.nonOrth[0].z, g.weight[0]);

    // Face 2: internal y-face between cell 0 and cell 2 stays orthogonal (shear is x-z only).
    checkVec(g.faceArea[2], {0, 1, 0}, 1e-13, "skew internal Sf[2] = (0,1,0)");
    checkVec(g.faceCentre[2], {0.65, 1.0, 0.5}, 1e-13, "skew Cf[2] = (0.65,1,0.5)");
    checkNear(g.delta[2], 1.0, 1e-13, "skew delta[2] = 1");
    checkVec(g.nonOrth[2], {0, 0, 0}, 1e-13, "skew nonOrth[2] = 0");
    checkNear(g.weight[2], 0.5, 1e-13, "skew weight[2] = 0.5");

    // Face 4: boundary left face, plane x = 0.3 z, Sf = (-1,0,0.3), Cf = (0.15,0.5,0.5).
    checkVec(g.faceArea[4], {-1.0, 0.0, 0.3}, 1e-13, "skew boundary Sf[4] = (-1,0,0.3)");
    checkVec(g.faceCentre[4], {0.15, 0.5, 0.5}, 1e-13, "skew Cf[4] = (0.15,0.5,0.5)");
    checkNear(g.deltaCoeffs[4], 2.0, 1e-13, "skew deltaCoeffs[4] = 2");
    checkNear(g.delta[4], 2.0 * std::sqrt(1.09), 1e-13, "skew delta[4] = 2*sqrt(1.09)");
    checkVec(g.nonOrth[4], {0, 0, 0}, 1e-13, "skew nonOrth[4] = 0 (boundary)");
    checkNear(g.weight[4], 1.0, 1e-13, "skew weight[4] = 1 (boundary)");

    // Closed outer surface: sum of outward boundary area vectors == 0.
    Vec3 bsum{0, 0, 0};
    for (int f = m.nInternalFaces; f < m.nFaces; ++f) bsum = bsum + g.faceArea[f];
    checkVec(bsum, {0, 0, 0}, 1e-12, "skew boundary Sf sum = 0");

    // Walls are the y=0 / y=2 planes: distance 0.5 for every cell centre.
    for (int c = 0; c < 4; ++c)
        checkNear(g.wallDistance[c], 0.5, 1e-12, "skew wallDistance[cell " + std::to_string(c) + "] = 0.5");
}

void testPrism()
{
    // Single triangular prism: 2 triangular faces + 3 quad faces, V = 0.5.
    MeshAssembler as;
    as.points = {
        {0, 0, 0}, {1, 0, 0}, {0, 1, 0},   // 0 A, 1 B, 2 C  (z=0)
        {0, 0, 1}, {1, 0, 1}, {0, 1, 1}};  // 3 A', 4 B', 5 C' (z=1)
    as.addFace({0, 2, 1}, 0);              // z=0 triangle, outward -z
    as.addFace({3, 4, 5}, 0);              // z=1 triangle, outward +z
    as.addFace({0, 1, 4, 3}, 0);           // y=0 quad, outward -y
    as.addFace({0, 3, 5, 2}, 0);           // x=0 quad, outward -x
    as.addFace({1, 2, 5, 4}, 0);           // hypotenuse quad, outward (1,1,0)/sqrt2
    as.addPatch("zmin", "patch", 0, 1);
    as.addPatch("zmax", "patch", 1, 1);
    as.addPatch("sides", "wall", 2, 3);
    const PolyMesh m = as.build();
    check(m.nCells == 1 && m.nFaces == 5 && m.nInternalFaces == 0 && m.nPoints == 6, "prism topology: 1 cell / 5 faces / 0 internal");

    const MeshGeom g = computeMeshGeom(m);
    checkNear(g.cellVolume[0], 0.5, 1e-13, "prism V = 0.5");
    checkVec(g.cellCentre[0], {1.0 / 3.0, 1.0 / 3.0, 0.5}, 1e-13, "prism C = (1/3,1/3,1/2)");
    checkVec(g.faceArea[0], {0, 0, -0.5}, 1e-13, "prism Sf[zmin] = (0,0,-0.5)");
    checkVec(g.faceArea[1], {0, 0, 0.5}, 1e-13, "prism Sf[zmax] = (0,0,0.5)");
    checkVec(g.faceArea[2], {0, -1, 0}, 1e-13, "prism Sf[y=0] = (0,-1,0)");
    checkVec(g.faceArea[3], {-1, 0, 0}, 1e-13, "prism Sf[x=0] = (-1,0,0)");
    checkVec(g.faceArea[4], {1, 1, 0}, 1e-13, "prism Sf[hypotenuse] = (1,1,0)");
    checkNear(g.magSf[4], std::sqrt(2.0), 1e-13, "prism |Sf[hypotenuse]| = sqrt(2)");

    checkNear(g.deltaCoeffs[0], 2.0, 1e-13, "prism deltaCoeffs[zmin] = 2");
    checkNear(g.delta[0], 2.0, 1e-13, "prism delta[zmin] = 2");
    checkVec(g.faceCentre[4], {0.5, 0.5, 0.5}, 1e-13, "prism Cf[hypotenuse] = (0.5,0.5,0.5)");

    // x=0 face: Cf=(0,0.5,0.5), C=(1/3,1/3,0.5), d=(-1/3,1/6,0), |d|=sqrt(5)/6.
    checkVec(g.faceCentre[3], {0.0, 0.5, 0.5}, 1e-13, "prism Cf[x=0] = (0,0.5,0.5)");
    checkNear(g.deltaCoeffs[3], 6.0 / std::sqrt(5.0), 1e-13, "prism deltaCoeffs[x=0] = 6/sqrt(5)");
    checkNear(g.delta[3], 3.0, 1e-13, "prism delta[x=0] = 3");
    // hypotenuse: d=(1/6,1/6,0), n_hat.d = |d| = 1/(3 sqrt2) -> delta = 3 sqrt2.
    checkNear(g.deltaCoeffs[4], 3.0 * std::sqrt(2.0), 1e-13, "prism deltaCoeffs[hypotenuse] = 3*sqrt(2)");
    checkNear(g.delta[4], 3.0 * std::sqrt(2.0), 1e-13, "prism delta[hypotenuse] = 3*sqrt(2)");
    checkVec(g.nonOrth[4], {0, 0, 0}, 1e-13, "prism nonOrth[hypotenuse] = 0 (boundary)");

    // Wall = "sides": closest is the hypotenuse plane -> 1/(3 sqrt2).
    check(g.wallFaces == std::vector<int>({2, 3, 4}), "prism wallFaces == {2,3,4}");
    checkNear(g.wallDistance[0], 1.0 / (3.0 * std::sqrt(2.0)), 1e-13, "prism wallDistance = 1/(3*sqrt(2))");
    check(g.cfFaces.size() == 5 && g.cfStart[0] == 0 && g.cfStart[1] == 5, "prism CSR: 1 cell with 5 faces");
    check(g.facePatch[0] == 0 && g.facePatch[1] == 1 && g.facePatch[2] == 2 && g.facePatch[4] == 2, "prism facePatch tags");
    std::printf("prism: V = %.15g, C = (%.12g,%.12g,%.12g), wallDistance = %.12g\n",
                g.cellVolume[0], g.cellCentre[0].x, g.cellCentre[0].y, g.cellCentre[0].z, g.wallDistance[0]);
}

void testWallPolygonDistance()
{
    // Same grid, but the wall patch is a single face (face 8: y=0, x in [0,1], z in [0,1]).
    // Cells whose centre projects outside the face must get edge/vertex distances, not
    // the distance to the face centre.
    PolyMesh m = makeGridMesh(2, 2, 1, [](int i, int j, int k) { return Vec3{double(i), double(j), double(k)}; });
    m.patches.clear();
    m.patches.push_back({"left", "patch", 4, 2});
    m.patches.push_back({"right", "patch", 6, 2});
    m.patches.push_back({"back", "patch", 16, 4});
    m.patches.push_back({"front", "patch", 12, 4});
    m.patches.push_back({"top", "patch", 10, 2});
    m.patches.push_back({"wallPiece", "wall", 8, 1});
    m.patches.push_back({"rest", "patch", 9, 1});

    const MeshGeom g = computeMeshGeom(m);
    check(g.wallFaces.size() == 1 && g.wallFaces[0] == 8, "wall polygon: single wall face 8");
    checkNear(g.wallDistance[0], 0.5, 1e-13, "wall polygon distance cell 0 = 0.5 (interior projection)");
    checkNear(g.wallDistance[1], std::sqrt(0.5), 1e-13, "wall polygon distance cell 1 = sqrt(0.5) (closest on edge)");
    checkNear(g.wallDistance[2], 1.5, 1e-13, "wall polygon distance cell 2 = 1.5");
    checkNear(g.wallDistance[3], std::sqrt(2.5), 1e-13, "wall polygon distance cell 3 = sqrt(2.5) (closest on vertex)");
    check(g.facePatch[8] == 5 && g.facePatch[9] == 6, "wall polygon facePatch tags");
    std::printf("wall polygon: d = [%.12g, %.12g, %.12g, %.12g]\n",
                g.wallDistance[0], g.wallDistance[1], g.wallDistance[2], g.wallDistance[3]);
}

void testValidation()
{
    {
        const PolyMesh empty;
        checkThrows([&] { computeMeshGeom(empty); }, "empty mesh throws runtime_error");
    }
    {
        PolyMesh m = makeGridMesh(2, 2, 1, [](int i, int j, int k) { return Vec3{double(i), double(j), double(k)}; });
        // Collapse the first internal face onto a line: zero area.
        m.points[4] = m.points[1];    // pid(1,1,0) := pid(1,0,0)
        m.points[13] = m.points[10];  // pid(1,1,1) := pid(1,0,1)
        checkThrows([&] { computeMeshGeom(m); }, "collapsed face (zero Sf) throws runtime_error");
    }
    {
        PolyMesh m = makeGridMesh(2, 2, 1, [](int i, int j, int k) { return Vec3{double(i), double(j), double(k)}; });
        // Reverse every face: owner side sees an inward-facing closed surface -> V < 0.
        for (int f = 0; f < m.nFaces; ++f)
            std::reverse(m.faceVerts.begin() + m.faceStart[f], m.faceVerts.begin() + m.faceStart[f + 1]);
        checkThrows([&] { computeMeshGeom(m); }, "inverted face orientation (negative volume) throws runtime_error");
    }
    {
        PolyMesh m = makeGridMesh(2, 2, 1, [](int i, int j, int k) { return Vec3{double(i), double(j), double(k)}; });
        m.patches.pop_back();  // boundary faces no longer fully covered
        checkThrows([&] { computeMeshGeom(m); }, "uncovered boundary faces throw runtime_error");
    }
}

#ifdef FVMCFD_TEST_FOAM_IO
void testRealCase(const std::string& caseDir)
{
    std::printf("== real case: %s ==\n", caseDir.c_str());
    FoamCase cs;
    try {
        cs = readFoamCase(caseDir);
    } catch (const std::exception& e) {
        std::printf("SKIP real case (reader failed): %s\n", e.what());
        return;
    }
    const PolyMesh& m = cs.mesh;
    std::printf("mesh read: nCells=%d nFaces=%d nInternalFaces=%d nPoints=%d patches=%zu\n",
                m.nCells, m.nFaces, m.nInternalFaces, m.nPoints, m.patches.size());
    check(m.nCells == 18872, "U3_k020 nCells == 18872");

    const MeshGeom g = computeMeshGeom(m);

    double sumV = 0.0, minV = 1e300, maxV = -1e300;
    for (int c = 0; c < m.nCells; ++c) {
        sumV += g.cellVolume[c];
        minV = std::min(minV, g.cellVolume[c]);
        maxV = std::max(maxV, g.cellVolume[c]);
    }
    double maxNonOrth = 0.0, minDelta = 1e300, maxDelta = 0.0, maxDeltaCoeff = 0.0;
    for (int f = 0; f < m.nFaces; ++f) {
        maxNonOrth = std::max(maxNonOrth, mag(g.nonOrth[f]));
        minDelta = std::min(minDelta, g.delta[f]);
        maxDelta = std::max(maxDelta, g.delta[f]);
        maxDeltaCoeff = std::max(maxDeltaCoeff, g.deltaCoeffs[f]);
    }
    double minWD = 1e300, maxWD = 0.0;
    for (int c = 0; c < m.nCells; ++c) {
        minWD = std::min(minWD, g.wallDistance[c]);
        maxWD = std::max(maxWD, g.wallDistance[c]);
    }

    const double R = 1.7538;
    const double expectedV = 3.14159265358979323846 * R * R * 0.01;
    const double relErr = (sumV - expectedV) / expectedV;
    std::printf("nCells=%d sumV=%.12g expected(pi*R^2*0.01)=%.12g relErr=%.3e\n",
                m.nCells, sumV, expectedV, relErr);
    std::printf("cellV: min=%.6g max=%.6g | nonOrth: max|k|=%.6g | delta: [%.6g, %.6g] max deltaCoeff=%.6g\n",
                minV, maxV, maxNonOrth, minDelta, maxDelta, maxDeltaCoeff);
    std::printf("wallFaces=%zu wallDistance: min=%.6g max=%.6g\n", g.wallFaces.size(), minWD, maxWD);

    checkNear(sumV, expectedV, 0.01 * expectedV, "U3_k020 total volume within 1% of pi*R^2*0.01");
}
#endif

}  // namespace

int main(int argc, char** argv)
{
#ifndef FVMCFD_TEST_FOAM_IO
    (void)argc;
    (void)argv;
#endif
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // keep progress visible if a check aborts
    std::printf("== test_mesh_geom: Cartesian 2x2x1 ==\n");
    testCartesian();
    std::printf("== test_mesh_geom: skewed 2x2x1 (top layer +0.3 in x) ==\n");
    testSkewed();
    std::printf("== test_mesh_geom: triangular prism (triangles + quads) ==\n");
    testPrism();
    std::printf("== test_mesh_geom: wall polygon point-to-face distance ==\n");
    testWallPolygonDistance();
    std::printf("== test_mesh_geom: validation ==\n");
    testValidation();
#ifdef FVMCFD_TEST_FOAM_IO
    testRealCase(argc > 1 ? argv[1] : "G:\\work\\pp_unsteady\\cases\\U3_k020");
#endif

    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures == 0) std::printf("ALL TESTS PASSED\n");
    return g_failures == 0 ? 0 : 1;
}
