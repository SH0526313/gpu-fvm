// fvmcfd — host-side polyMesh geometry preprocessing
// language: C++17, host-only (no GPU, no external dependencies)
//
// Conventions follow OpenFOAM (surfaceInterpolation.C):
//   faces 0..nInternalFaces-1 are internal, neighbour[f] is the neighbour cell;
//   face normal Sf points outward from owner[f]; boundary faces are owned only.
//   deltaCoeffs[f]     = 1/|d|                    (d = C[nei]-C[own] or Cf-C[own])
//   delta[f]           = nonOrthDeltaCoeffs = 1/max(n_hat.d, 0.05*|d|)
//   nonOrth[f]         = |Sf|*(n_hat - delta*d)   (internal only; 0 on boundary)
//   weight[f]          = SfdNei/(SfdOwn + SfdNei) (internal only; 1 on boundary)
#include "fvmcfd/mesh_geom.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fvmcfd {
namespace {

// OpenFOAM vGreat analogue: SfdNei/vGreat < SfdOwnNei is the "denominator usable" test.
constexpr double kGreat = 1.0e150;
// OpenFOAM's stabilisation floor for bad meshes: 0.05*|d|.
constexpr double kNonOrthFloor = 0.05;

struct WallTriangle {
    Vec3 a, b, c;
    double minx, miny, minz, maxx, maxy, maxz;
};



// Closest point on triangle abc (Ericson, Real-Time Collision Detection, 5.1.5).
// Degenerate triangles fall back to the nearest edge/vertex.
Vec3 closestPointOnTriangle(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c)
{
    const Vec3 ab = b - a;
    const Vec3 ac = c - a;
    const Vec3 ap = p - a;

    const double d1 = dot(ab, ap);
    const double d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return a;

    const Vec3 bp = p - b;
    const double d3 = dot(ab, bp);
    const double d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return b;

    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double denom = d1 - d3;
        return (denom > 0.0) ? a + ab * (d1 / denom) : a;
    }

    const Vec3 cp = p - c;
    const double d5 = dot(ab, cp);
    const double d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return c;

    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double denom = d2 - d6;
        return (denom > 0.0) ? a + ac * (d2 / denom) : a;
    }

    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double denom = (d4 - d3) + (d5 - d6);
        return (denom > 0.0) ? b + (c - b) * ((d4 - d3) / denom) : b;
    }

    const double sum = va + vb + vc;
    if (sum <= 0.0) return a;
    const double inv = 1.0 / sum;
    return a + ab * (vb * inv) + ac * (vc * inv);
}

[[noreturn]] void fail(const std::string& msg)
{
    throw std::runtime_error("computeMeshGeom: " + msg);
}
struct BvhNode {
    double minx, miny, minz, maxx, maxy, maxz;
    int left = -1, right = -1, start = 0, count = 0;
};

struct BvhBuilder {
    static double boxDist2(const BvhNode& n, const Vec3& p) {
        double dx = 0.0, dy = 0.0, dz = 0.0;
        if (p.x < n.minx) dx = n.minx - p.x; else if (p.x > n.maxx) dx = p.x - n.maxx;
        if (p.y < n.miny) dy = n.miny - p.y; else if (p.y > n.maxy) dy = p.y - n.maxy;
        if (p.z < n.minz) dz = n.minz - p.z; else if (p.z > n.maxz) dz = p.z - n.maxz;
        return dx * dx + dy * dy + dz * dz;
    }
    static int build(std::vector<WallTriangle>& tris, std::vector<int>& order, std::vector<BvhNode>& nodes, int start, int count) {
        int id = (int)nodes.size();
        BvhNode nd;
        nd.minx = nd.miny = nd.minz = 1e300; nd.maxx = nd.maxy = nd.maxz = -1e300;
        for (int k = start; k < start + count; ++k) {
            const WallTriangle& t = tris[order[k]];
            nd.minx = std::min(nd.minx, t.minx); nd.maxx = std::max(nd.maxx, t.maxx);
            nd.miny = std::min(nd.miny, t.miny); nd.maxy = std::max(nd.maxy, t.maxy);
            nd.minz = std::min(nd.minz, t.minz); nd.maxz = std::max(nd.maxz, t.maxz);
        }
        nodes.push_back(nd);
        if (count <= 8) { nodes[id].start = start; nodes[id].count = count; return id; }
        double ex = nd.maxx - nd.minx, ey = nd.maxy - nd.miny, ez = nd.maxz - nd.minz;
        int ax = (ex >= ey && ex >= ez) ? 0 : ((ey >= ez) ? 1 : 2);
        auto cent = [&](int ti) {
            const WallTriangle& t = tris[ti];
            return ax == 0 ? (t.minx + t.maxx) : (ax == 1 ? (t.miny + t.maxy) : (t.minz + t.maxz));
        };
        std::nth_element(order.begin() + start, order.begin() + start + count / 2, order.begin() + start + count,
                         [&](int a, int b) { return cent(a) < cent(b); });
        int mid = count / 2;
        int l = build(tris, order, nodes, start, mid);
        int r = build(tris, order, nodes, start + mid, count - mid);
        nodes[id].left = l; nodes[id].right = r;
        return id;
    }
    static void nearest(const std::vector<WallTriangle>& tris, const std::vector<int>& order, const std::vector<BvhNode>& nodes,
                        int root, const Vec3& p, double& best2) {
        int stack[128]; int sp = 0;
        stack[sp++] = root;
        while (sp > 0) {
            const BvhNode& n = nodes[stack[--sp]];
            if (boxDist2(n, p) >= best2) continue;
            if (n.left < 0) {
                for (int k = n.start; k < n.start + n.count; ++k) {
                    const WallTriangle& t = tris[order[k]];
                    double dx = 0.0, dy = 0.0, dz = 0.0;
                    if (p.x < t.minx) dx = t.minx - p.x; else if (p.x > t.maxx) dx = p.x - t.maxx;
                    if (p.y < t.miny) dy = t.miny - p.y; else if (p.y > t.maxy) dy = p.y - t.maxy;
                    if (p.z < t.minz) dz = t.minz - p.z; else if (p.z > t.maxz) dz = p.z - t.maxz;
                    if (dx * dx + dy * dy + dz * dz >= best2) continue;
                    const Vec3 q = closestPointOnTriangle(p, t.a, t.b, t.c);
                    const Vec3 diff = p - q;
                    const double d2 = dot(diff, diff);
                    if (d2 < best2) best2 = d2;
                }
            } else {
                if (sp + 2 <= 128) {
                    const double dl = boxDist2(nodes[n.left], p), dr = boxDist2(nodes[n.right], p);
                    if (dl < dr) { stack[sp++] = n.right; stack[sp++] = n.left; }
                    else { stack[sp++] = n.left; stack[sp++] = n.right; }
                }
            }
        }
    }
};


}  // namespace

MeshGeom computeMeshGeom(const PolyMesh& mesh)
{
    const int nCells = mesh.nCells;
    const int nFaces = mesh.nFaces;
    const int nInternal = mesh.nInternalFaces;
    const int nPoints = mesh.nPoints;

    // ---------------------------------------------------------------- structure
    if (nCells <= 0) fail("mesh has no cells");
    if (nFaces <= 0) fail("mesh has no faces");
    if (nPoints <= 0) fail("mesh has no points");
    if (nInternal < 0 || nInternal > nFaces) fail("nInternalFaces out of range");
    if (static_cast<int>(mesh.owner.size()) != nFaces) fail("owner size != nFaces");
    if (static_cast<int>(mesh.neighbour.size()) != nInternal) fail("neighbour size != nInternalFaces");
    if (static_cast<int>(mesh.faceStart.size()) != nFaces + 1) fail("faceStart size != nFaces + 1");
    if (static_cast<int>(mesh.points.size()) < nPoints) fail("points shorter than nPoints");
    if (mesh.faceStart[0] != 0) fail("faceStart[0] != 0");
    if (static_cast<long long>(mesh.faceStart[nFaces]) > static_cast<long long>(mesh.faceVerts.size()))
        fail("faceStart beyond faceVerts");

    const int nFaceVerts = static_cast<int>(mesh.faceVerts.size());
    for (int f = 0; f < nFaces; ++f) {
        const int s = mesh.faceStart[f];
        const int e = mesh.faceStart[f + 1];
        if (s < 0 || e < s || e > nFaceVerts) fail("bad faceStart range at face " + std::to_string(f));
        if (e - s < 3) fail("face " + std::to_string(f) + " has fewer than 3 vertices");
        const int own = mesh.owner[f];
        if (own < 0 || own >= nCells) fail("owner out of range at face " + std::to_string(f));
        if (f < nInternal) {
            const int nei = mesh.neighbour[f];
            if (nei < 0 || nei >= nCells) fail("neighbour out of range at face " + std::to_string(f));
            if (nei == own) fail("owner == neighbour at face " + std::to_string(f));
        }
        for (int k = s; k < e; ++k) {
            const int pi = mesh.faceVerts[k];
            if (pi < 0 || pi >= nPoints) fail("vertex index out of range at face " + std::to_string(f));
        }
    }

    MeshGeom geom;
    geom.faceCentre.resize(nFaces);
    geom.faceArea.resize(nFaces);
    geom.magSf.resize(nFaces);

    // -------------------------------------------------------- face geometry
    // Triangle fan around r = average of face vertices. Sf = sum 0.5*(p_i x p_{i+1});
    // centre = r + sum |a_i|*(p_i+p_{i+1})/3 / sum |a_i|  (area-weighted, works for
    // non-planar faces too).
    for (int f = 0; f < nFaces; ++f) {
        const int s = mesh.faceStart[f];
        const int e = mesh.faceStart[f + 1];
        const int n = e - s;

        Vec3 r{0.0, 0.0, 0.0};
        for (int k = s; k < e; ++k) r = r + mesh.points[mesh.faceVerts[k]];
        r = r * (1.0 / static_cast<double>(n));

        Vec3 sf{0.0, 0.0, 0.0};
        Vec3 cAcc{0.0, 0.0, 0.0};
        double sumA = 0.0;
        for (int k = s; k < e; ++k) {
            const int next = (k + 1 == e) ? s : k + 1;
            const Vec3 p0 = mesh.points[mesh.faceVerts[k]] - r;
            const Vec3 p1 = mesh.points[mesh.faceVerts[next]] - r;
            const Vec3 a = cross(p0, p1) * 0.5;
            const double am = mag(a);
            sf = sf + a;
            if (am > 0.0 && std::isfinite(am)) {
                cAcc = cAcc + (p0 + p1) * (am / 3.0);
                sumA += am;
            }
        }

        const double m = mag(sf);
        if (!(m > 0.0) || !std::isfinite(m)) {
            fail("zero-area face at index " + std::to_string(f));
        }
        geom.faceArea[f] = sf;
        geom.magSf[f] = m;
        geom.faceCentre[f] = (sumA > 0.0 && std::isfinite(sumA)) ? r + cAcc * (1.0 / sumA) : r;
    }

    // ----------------------------------------------------- patch tags + walls
    geom.facePatch.assign(nFaces, -1);
    geom.wallFaces.clear();
    for (int p = 0; p < static_cast<int>(mesh.patches.size()); ++p) {
        const PolyMesh::Patch& patch = mesh.patches[p];
        if (patch.startFace < 0 || patch.nFaces < 0 ||
            static_cast<long long>(patch.startFace) + patch.nFaces > nFaces) {
            fail("patch '" + patch.name + "' range out of bounds");
        }
        if (patch.nFaces == 0) continue;  // empty patch: legal, ignore
        if (patch.startFace < nInternal) fail("patch '" + patch.name + "' covers internal faces");
        for (int f = patch.startFace; f < patch.startFace + patch.nFaces; ++f) {
            if (geom.facePatch[f] != -1) fail("face " + std::to_string(f) + " listed in two patches");
            geom.facePatch[f] = p;
            if (patch.type == "wall") geom.wallFaces.push_back(f);
        }
    }
    for (int f = nInternal; f < nFaces; ++f) {
        if (geom.facePatch[f] == -1) fail("boundary face " + std::to_string(f) + " not covered by any patch");
    }

    // ------------------------------------------------- cell -> face CSR (pass 1)
    geom.cfStart.assign(nCells + 1, 0);
    for (int f = 0; f < nFaces; ++f) {
        ++geom.cfStart[mesh.owner[f] + 1];
        if (f < nInternal) ++geom.cfStart[mesh.neighbour[f] + 1];
    }
    for (int c = 0; c < nCells; ++c) geom.cfStart[c + 1] += geom.cfStart[c];

    geom.cfFaces.assign(geom.cfStart[nCells], 0);
    {
        std::vector<int> pos(geom.cfStart.begin(), geom.cfStart.end() - 1);
        for (int f = 0; f < nFaces; ++f) {
            geom.cfFaces[pos[mesh.owner[f]]++] = f;
            if (f < nInternal) geom.cfFaces[pos[mesh.neighbour[f]]++] = f;
        }
    }

    auto rotateAbout = [](const Vec3& p, const Vec3& ax, const Vec3& cc, double ang) -> Vec3 {
        const double len = std::sqrt(dot(ax, ax));
        const Vec3 k = len > 0.0 ? ax * (1.0 / len) : ax;
        const Vec3 v = p - cc;
        const double ca = std::cos(ang), sa = std::sin(ang);
        return cc + v * ca + cross(k, v) * sa + k * (dot(k, v) * (1.0 - ca));
    };
    auto hasRot = [&](int f) {
        return f < static_cast<int>(mesh.faceRotAngle.size()) && mesh.faceRotAngle[f] != 0.0;
    };
    // owner frame -> neighbour frame (face image, face centroid, vertices)
    auto xformFace = [&](int f, const Vec3& p3) -> Vec3 {
        if (hasRot(f)) return rotateAbout(p3, mesh.faceRotAxis[f], mesh.faceRotCentre[f], mesh.faceRotAngle[f]);
        if (f < static_cast<int>(mesh.faceShift.size())) return p3 - mesh.faceShift[f];
        return p3;
    };
    // neighbour cell centre -> owner frame
    auto xformToOwner = [&](int f, const Vec3& c) -> Vec3 {
        if (hasRot(f)) return rotateAbout(c, mesh.faceRotAxis[f], mesh.faceRotCentre[f], -mesh.faceRotAngle[f]);
        if (f < static_cast<int>(mesh.faceShift.size())) return c + mesh.faceShift[f];
        return c;
    };

    // -------------------------------------------------------- cell geometry
    // Signed tetrahedron decomposition around r_c = average of the cell's face
    // centres. Owner side: face fan as given (+). Neighbour side: reversed (-).
    // The closed-surface sum is exact for any reference point.
    geom.cellCentre.resize(nCells);
    geom.cellVolume.resize(nCells);
    for (int c = 0; c < nCells; ++c) {
        const int begin = geom.cfStart[c];
        const int end = geom.cfStart[c + 1];
        const int nCf = end - begin;
        if (nCf < 4) fail("cell " + std::to_string(c) + " has fewer than 4 faces");

        auto shiftedFaceCentre = [&](int f) -> Vec3 {
            Vec3 cf = geom.faceCentre[f];
            if (f < nInternal && mesh.owner[f] != c) cf = xformFace(f, cf);   // neighbour side image
            return cf;
        };
        Vec3 rc{0.0, 0.0, 0.0};
        for (int k = begin; k < end; ++k) rc = rc + shiftedFaceCentre(geom.cfFaces[k]);
        rc = rc * (1.0 / static_cast<double>(nCf));

        double vSum = 0.0;
        Vec3 cAcc{0.0, 0.0, 0.0};
        for (int k = begin; k < end; ++k) {
            const int f = geom.cfFaces[k];
            // Orientation relative to this cell: owner as-is, neighbour reversed.
            const double sgn = (mesh.owner[f] == c) ? 1.0 : -1.0;
            const bool otherSide = (f < nInternal && mesh.owner[f] != c);
            const Vec3 rf = otherSide ? xformFace(f, geom.faceCentre[f]) : geom.faceCentre[f];
            const int s = mesh.faceStart[f];
            const int e = mesh.faceStart[f + 1];
            for (int j = s; j < e; ++j) {
                const int next = (j + 1 == e) ? s : j + 1;
                const Vec3 v0p = mesh.points[mesh.faceVerts[j]];
                const Vec3 v1p = mesh.points[mesh.faceVerts[next]];
                const Vec3 v0 = otherSide ? xformFace(f, v0p) : v0p;
                const Vec3 v1 = otherSide ? xformFace(f, v1p) : v1p;
                const double vol = sgn * dot(rf - rc, cross(v0 - rc, v1 - rc)) / 6.0;
                vSum += vol;
                cAcc = cAcc + (rc + rf + v0 + v1) * (vol * 0.25);
            }
        }
        if (!(vSum > 0.0) || !std::isfinite(vSum)) {
            fail("non-positive cell volume at cell " + std::to_string(c) + " (V=" + std::to_string(vSum) + ")");
        }
        geom.cellVolume[c] = vSum;
        geom.cellCentre[c] = cAcc * (1.0 / vSum);
    }

    // -------------------------------------------- surface interpolation coeffs
    geom.delta.resize(nFaces);
    geom.nonOrth.assign(nFaces, Vec3{0.0, 0.0, 0.0});
    geom.weight.resize(nFaces);
    geom.deltaCoeffs.resize(nFaces);

    for (int f = 0; f < nFaces; ++f) {
        const int own = mesh.owner[f];
        const Vec3& cOwn = geom.cellCentre[own];
        const Vec3& cf = geom.faceCentre[f];
        const Vec3& sf = geom.faceArea[f];
        const Vec3 nHat = sf * (1.0 / geom.magSf[f]);
        const bool internal = (f < nInternal);

        const int nei = internal ? mesh.neighbour[f] : own;
        Vec3 cNei = internal ? geom.cellCentre[nei] : cf;
        if (internal) cNei = xformToOwner(f, cNei);
        const Vec3 d = internal ? (cNei - cOwn) : (cf - cOwn);
        const double dm = mag(d);
        if (!(dm > 0.0) || !std::isfinite(dm)) {
            fail("zero cell-to-face delta at face " + std::to_string(f));
        }

        geom.deltaCoeffs[f] = 1.0 / dm;
        geom.delta[f] = 1.0 / std::max(dot(nHat, d), kNonOrthFloor * dm);

        if (internal) {
            geom.nonOrth[f] = (nHat - d * geom.delta[f]) * geom.magSf[f];

            // makeWeights: |Sf.(Cf-Cown)| / |Sf.(Cnei-Cf)|
            const double SfdOwn = std::fabs(dot(sf, cf - cOwn));
            const double SfdNei = std::fabs(dot(sf, cNei - cf));
            const double SfdOwnNei = SfdOwn + SfdNei;
            if (SfdNei / kGreat < SfdOwnNei) {
                geom.weight[f] = SfdNei / SfdOwnNei;
            } else {
                const double dOwn = mag(cf - cOwn);
                const double dNei = mag(cNei - cf);
                const double dOwnNei = dOwn + dNei;
                geom.weight[f] = (dOwnNei > 0.0) ? dNei / dOwnNei : 0.5;
            }
        } else {
            geom.nonOrth[f] = Vec3{0.0, 0.0, 0.0};
            geom.weight[f] = 1.0;  // not used on boundary
        }
    }

    // ------------------------------------------------------------ wall distance
    geom.wallDistance.assign(nCells, 0.0);
    if (!geom.wallFaces.empty()) {
        std::vector<WallTriangle> tris;
        for (int f : geom.wallFaces) {
            const Vec3 rf = geom.faceCentre[f];
            const int s = mesh.faceStart[f];
            const int e = mesh.faceStart[f + 1];
            for (int j = s; j < e; ++j) {
                const int next = (j + 1 == e) ? s : j + 1;
                const Vec3 a = rf;
                const Vec3 b = mesh.points[mesh.faceVerts[j]];
                const Vec3 c = mesh.points[mesh.faceVerts[next]];
                WallTriangle t;
                t.a = a;
                t.b = b;
                t.c = c;
                t.minx = std::min(a.x, std::min(b.x, c.x));
                t.maxx = std::max(a.x, std::max(b.x, c.x));
                t.miny = std::min(a.y, std::min(b.y, c.y));
                t.maxy = std::max(a.y, std::max(b.y, c.y));
                t.minz = std::min(a.z, std::min(b.z, c.z));
                t.maxz = std::max(a.z, std::max(b.z, c.z));
                tris.push_back(t);
            }
        }

        // BVH over wall triangles (was O(nCells * nTris) brute force: 627k x 306k = 6.5e11 for smooth3d)
        std::vector<int> orderBvh(tris.size());
        for (size_t k = 0; k < orderBvh.size(); ++k) orderBvh[k] = (int)k;
        std::vector<BvhNode> bvhNodes;
        bvhNodes.reserve(tris.size() * 2);
        int rootBvh = BvhBuilder::build(tris, orderBvh, bvhNodes, 0, (int)tris.size());
        for (int c = 0; c < nCells; ++c) {
            const Vec3 p = geom.cellCentre[c];
            double best2 = std::numeric_limits<double>::infinity();
            BvhBuilder::nearest(tris, orderBvh, bvhNodes, rootBvh, p, best2);
            geom.wallDistance[c] = (best2 > 0.0) ? std::sqrt(best2) : 0.0;
        }
    }

    return geom;
}

}  // namespace fvmcfd
