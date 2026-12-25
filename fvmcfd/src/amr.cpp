// fvmcfd — static 2x refinement of an all-hex polyMesh (host code): uniform and selective
// language: C++17, host-only
#include "fvmcfd/amr.hpp"
#include "fvmcfd/foam_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace fvmcfd {
namespace {

std::string faceKey(const std::vector<int>& vs)
{
    std::vector<int> s = vs;
    std::sort(s.begin(), s.end());
    std::string k;
    k.reserve(s.size() * 5);
    for (int v : s) { k += std::to_string(v); k += ','; }
    return k;
}

Vec3 faceCentreOf(const PolyMesh& m, int f)
{
    Vec3 c{0, 0, 0};
    int n = 0;
    for (int j = m.faceStart[f]; j < m.faceStart[f + 1]; ++j) {
        c.x += m.points[m.faceVerts[j]].x;
        c.y += m.points[m.faceVerts[j]].y;
        c.z += m.points[m.faceVerts[j]].z;
        ++n;
    }
    const double inv = n > 0 ? 1.0 / n : 0.0;
    return Vec3{c.x * inv, c.y * inv, c.z * inv};
}

Vec3 faceNormal(const std::vector<Vec3>& pts, const std::vector<int>& vs, const Vec3& c)
{
    Vec3 s{0, 0, 0};
    const int n = static_cast<int>(vs.size());
    for (int i = 0; i < n; ++i) {
        const Vec3& a = pts[vs[i]];
        const Vec3& b = pts[vs[(i + 1) % n]];
        Vec3 u{a.x - c.x, a.y - c.y, a.z - c.z};
        Vec3 w{b.x - c.x, b.y - c.y, b.z - c.z};
        s.x += 0.5 * (u.y * w.z - u.z * w.y);
        s.y += 0.5 * (u.z * w.x - u.x * w.z);
        s.z += 0.5 * (u.x * w.y - u.y * w.x);
    }
    return s;
}

struct FaceRec {
    std::vector<int> verts;
    int owner = -1;
    int neighbour = -1;
    int patch = -1;
};

}  // namespace

RefinedMesh refineSelectedTet(const PolyMesh& m, const std::vector<char>& mark);

RefinedMesh refineSelected2x(const PolyMesh& m, const std::vector<char>& mark)
{
    if (!m.faceShift.empty() || !m.faceRotAngle.empty() || !m.amiRowPtr.empty())
        throw std::runtime_error("refine: cyclic/AMI/rotated-face meshes are not supported");
    const int nC = m.nCells;

    // Only hexahedral cells can be split by the 8-corner scheme. A cell that became a
    // polyhedron because earlier selective refinement added hanging sub-faces is left
    // unrefined (its neighbours still build hanging faces against it).
    std::vector<char> markEff(static_cast<size_t>(m.nCells), 0);   // replaced below

    if (nC <= 0) throw std::runtime_error("refine: empty mesh");
    if (static_cast<int>(mark.size()) != nC) throw std::runtime_error("refine: mark size mismatch");
    {
        std::vector<std::vector<int>> cf2(static_cast<size_t>(m.nCells));
        for (int f = 0; f < m.nFaces; ++f) {
            cf2[static_cast<size_t>(m.owner[f])].push_back(f);
            if (f < m.nInternalFaces) cf2[static_cast<size_t>(m.neighbour[f])].push_back(f);
        }
        for (int c = 0; c < m.nCells; ++c) {
            if (!mark[static_cast<size_t>(c)]) continue;
            const auto& cfv = cf2[static_cast<size_t>(c)];
            bool hex = (cfv.size() == 6);
            if (hex) for (int f : cfv) if (m.faceStart[f + 1] - m.faceStart[f] != 4) { hex = false; break; }
            markEff[static_cast<size_t>(c)] = hex ? 1 : 0;
        }
    }

    std::vector<std::vector<int>> cellFaces(static_cast<size_t>(nC));
    for (int f = 0; f < m.nFaces; ++f) {
        cellFaces[static_cast<size_t>(m.owner[f])].push_back(f);
        if (f < m.nInternalFaces) cellFaces[static_cast<size_t>(m.neighbour[f])].push_back(f);
    }
    std::vector<int> facePatch(static_cast<size_t>(m.nFaces), -1);
    for (size_t pi = 0; pi < m.patches.size(); ++pi) {
        const auto& P = m.patches[pi];
        for (int f = P.startFace; f < P.startFace + P.nFaces; ++f)
            facePatch[static_cast<size_t>(f)] = static_cast<int>(pi);
    }

    std::vector<int> childStart(static_cast<size_t>(nC + 1), 0);
    for (int c = 0; c < nC; ++c) childStart[static_cast<size_t>(c + 1)] =
        childStart[static_cast<size_t>(c)] + (markEff[static_cast<size_t>(c)] ? 8 : 1);
    const int nNew = childStart[static_cast<size_t>(nC)];

    std::vector<Vec3> pts = m.points;
    std::unordered_map<std::uint64_t, int> edgeMid;
    auto ekey = [](int a, int b) -> std::uint64_t {
        if (a > b) std::swap(a, b);
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) |
               static_cast<std::uint32_t>(b);
    };
    auto getEdgeMid = [&](int a, int b) -> int {
        const std::uint64_t k = ekey(a, b);
        auto it = edgeMid.find(k);
        if (it != edgeMid.end()) return it->second;
        const Vec3& pa = pts[static_cast<size_t>(a)];
        const Vec3& pb = pts[static_cast<size_t>(b)];
        const int id = static_cast<int>(pts.size());
        pts.push_back(Vec3{0.5 * (pa.x + pb.x), 0.5 * (pa.y + pb.y), 0.5 * (pa.z + pb.z)});
        edgeMid[k] = id;
        return id;
    };
    std::vector<int> faceCentreId(static_cast<size_t>(m.nFaces), -1);
    auto getFaceCentre = [&](int f) -> int {
        if (faceCentreId[static_cast<size_t>(f)] >= 0) return faceCentreId[static_cast<size_t>(f)];
        const Vec3 c = faceCentreOf(m, f);
        const int id = static_cast<int>(pts.size());
        pts.push_back(c);
        faceCentreId[static_cast<size_t>(f)] = id;
        return id;
    };

    std::vector<FaceRec> outFaces;
    std::unordered_map<std::string, int> fdict;
    std::vector<int> parentCell(static_cast<size_t>(nNew), -1);
    outFaces.reserve(static_cast<size_t>(8 * m.nFaces));

    auto pushFaceRec = [&](std::vector<int> vs, int ownerChild, int neighbour, int patch) {
        FaceRec fr;
        fr.verts = std::move(vs);
        fr.owner = ownerChild;
        fr.neighbour = neighbour;
        fr.patch = patch;
        outFaces.push_back(std::move(fr));
    };
    auto insertKeyed = [&](std::vector<int> vs, int ownerChild, int patch) {
        const std::string key = faceKey(vs);
        auto it = fdict.find(key);
        if (it != fdict.end()) {
            FaceRec& fr = outFaces[static_cast<size_t>(it->second)];
            if (fr.neighbour >= 0 || fr.owner == ownerChild)
                throw std::runtime_error("refine: face matched more than twice");
            fr.neighbour = ownerChild;
            return;
        }
        FaceRec fr;
        fr.verts = std::move(vs);
        fr.owner = ownerChild;
        fr.neighbour = -1;
        fr.patch = patch;
        fdict.emplace(key, static_cast<int>(outFaces.size()));
        outFaces.push_back(std::move(fr));
    };

    for (int c = 0; c < nC; ++c) {
        const auto& cf = cellFaces[static_cast<size_t>(c)];
        if (!markEff[static_cast<size_t>(c)]) {
            const int me = childStart[static_cast<size_t>(c)];
            parentCell[static_cast<size_t>(me)] = c;
            // unchanged cell: keep parent faces unless the other side is refined
            for (int f : cf) {
                std::vector<int> vs;
                for (int j = m.faceStart[f]; j < m.faceStart[f + 1]; ++j) vs.push_back(m.faceVerts[j]);
                if (f < m.nInternalFaces) {
                    const int own = m.owner[f], nei = m.neighbour[f];
                    const int other = (own == c) ? nei : own;
                    if (markEff[static_cast<size_t>(other)]) continue;      // refined side generates the sub-faces
                    if (c != own) continue;                              // insert once (from the owner)
                    pushFaceRec(std::move(vs), me, childStart[static_cast<size_t>(nei)], -1);
                } else {
                    pushFaceRec(std::move(vs), me, -1, facePatch[static_cast<size_t>(f)]);
                }
            }
            continue;
        }
        // ---------- refined cell ----------
        if (cf.size() != 6) throw std::runtime_error("refine: cell is not a hexahedron");
        std::vector<int> cv;
        std::set<std::uint64_t> cellEdges;
        std::vector<std::vector<int>> faceVerts(6);
        for (size_t k = 0; k < cf.size(); ++k) {
            const int f = cf[k];
            for (int j = m.faceStart[f]; j < m.faceStart[f + 1]; ++j)
                faceVerts[k].push_back(m.faceVerts[j]);
            if (faceVerts[k].size() != 4) throw std::runtime_error("refine: cell face is not a quad");
            for (int j = 0; j < 4; ++j) {
                const int a = faceVerts[k][j], b = faceVerts[k][(j + 1) % 4];
                cellEdges.insert(ekey(a, b));
                cv.push_back(a);
            }
        }
        std::sort(cv.begin(), cv.end());
        cv.erase(std::unique(cv.begin(), cv.end()), cv.end());
        if (cv.size() != 8) throw std::runtime_error("refine: cell does not have 8 vertices");
        if (cellEdges.size() != 12) throw std::runtime_error("refine: cell does not have 12 edges");

        Vec3 cc{0, 0, 0};
        for (int v : cv) { cc.x += m.points[v].x; cc.y += m.points[v].y; cc.z += m.points[v].z; }
        cc.x /= 8.0; cc.y /= 8.0; cc.z /= 8.0;
        const int ccId = static_cast<int>(pts.size());
        pts.push_back(cc);
        const int cbase = childStart[static_cast<size_t>(c)];

        for (size_t ci = 0; ci < cv.size(); ++ci) {
            const int v = cv[ci];
            const int child = cbase + static_cast<int>(ci);
            parentCell[static_cast<size_t>(child)] = c;

            std::vector<std::pair<int, int>> incEdges;
            for (std::uint64_t ek : cellEdges) {
                const int a = static_cast<int>(ek >> 32);
                const int b = static_cast<int>(ek & 0xffffffffu);
                if (a == v) incEdges.push_back({b, getEdgeMid(a, b)});
                else if (b == v) incEdges.push_back({a, getEdgeMid(a, b)});
            }
            if (incEdges.size() != 3) throw std::runtime_error("refine: bad corner edges");
            std::vector<int> incFaces;
            for (size_t k = 0; k < cf.size(); ++k)
                if (std::find(faceVerts[k].begin(), faceVerts[k].end(), v) != faceVerts[k].end())
                    incFaces.push_back(static_cast<int>(k));
            if (incFaces.size() != 3) throw std::runtime_error("refine: bad corner faces");

            int mid[3] = {incEdges[0].second, incEdges[1].second, incEdges[2].second};
            int other[3] = {incEdges[0].first, incEdges[1].first, incEdges[2].first};
            int fcId[3];
            for (int i = 0; i < 3; ++i) fcId[i] = getFaceCentre(cf[static_cast<size_t>(incFaces[i])]);
            Vec3 cen = pts[static_cast<size_t>(v)];
            for (int i = 0; i < 3; ++i) {
                const Vec3& a = pts[static_cast<size_t>(mid[i])];
                const Vec3& b = pts[static_cast<size_t>(fcId[i])];
                cen.x += a.x + b.x; cen.y += a.y + b.y; cen.z += a.z + b.z;
            }
            cen.x += cc.x; cen.y += cc.y; cen.z += cc.z;
            cen.x /= 8.0; cen.y /= 8.0; cen.z /= 8.0;

            auto addOriented = [&](std::vector<int> vs, int patch, int nbHint) {
                Vec3 qc{0, 0, 0};
                for (int x : vs) { qc.x += pts[x].x; qc.y += pts[x].y; qc.z += pts[x].z; }
                qc.x /= vs.size(); qc.y /= vs.size(); qc.z /= vs.size();
                const Vec3 n = faceNormal(pts, vs, qc);
                const double dd = n.x * (qc.x - cen.x) + n.y * (qc.y - cen.y) + n.z * (qc.z - cen.z);
                if (dd < 0.0) std::reverse(vs.begin(), vs.end());
                if (nbHint >= 0) pushFaceRec(std::move(vs), child, nbHint, patch);
                else insertKeyed(std::move(vs), child, patch);
            };

            for (int fi = 0; fi < 3; ++fi) {
                const int k = incFaces[fi];
                int eA = -1, eB = -1;
                for (int ei = 0; ei < 3; ++ei) {
                    if (std::find(faceVerts[k].begin(), faceVerts[k].end(), other[ei]) != faceVerts[k].end()) {
                        if (eA < 0) eA = ei; else eB = ei;
                    }
                }
                if (eA < 0 || eB < 0) throw std::runtime_error("refine: face/edge pairing failed");
                const int f = cf[k];
                if (f < m.nInternalFaces) {
                    const int own = m.owner[f], nei = m.neighbour[f];
                    const int otherCell = (own == c) ? nei : own;
                    if (markEff[static_cast<size_t>(otherCell)]) {
                        addOriented({v, mid[eA], fcId[fi], mid[eB]}, -1, -1);   // matched with sibling side
                    } else {
                        // hanging interface: the refined child's quad has the unrefined cell as neighbour
                        addOriented({v, mid[eA], fcId[fi], mid[eB]}, -1, childStart[static_cast<size_t>(otherCell)]);
                    }
                } else {
                    addOriented({v, mid[eA], fcId[fi], mid[eB]}, facePatch[static_cast<size_t>(f)], -1);
                }
            }
            for (int ei = 0; ei < 3; ++ei) {
                int fA = -1, fB = -1;
                for (int fi = 0; fi < 3; ++fi) {
                    const int k = incFaces[fi];
                    const bool has = std::find(faceVerts[k].begin(), faceVerts[k].end(), other[ei]) != faceVerts[k].end();
                    if (has) { if (fA < 0) fA = fi; else fB = fi; }
                }
                if (fA < 0 || fB < 0) throw std::runtime_error("refine: edge/face pairing failed");
                addOriented({mid[ei], fcId[fA], ccId, fcId[fB]}, -1, -1);
            }
        }
    }

    // unmatched keyed faces (should not happen)
    for (const auto& kv : fdict) {
        const FaceRec& fr = outFaces[static_cast<size_t>(kv.second)];
        if (fr.neighbour < 0 && fr.patch < 0) {
            std::string msg = "refine: unmatched internal sub-face verts=";
            for (int v : fr.verts) msg += std::to_string(v) + " ";
            msg += " owner=" + std::to_string(fr.owner);
            for (int v : fr.verts) {
                msg += " | (" + std::to_string(pts[v].x) + "," + std::to_string(pts[v].y) + "," + std::to_string(pts[v].z) + ")";
            }
            throw std::runtime_error(msg);
        }
    }

    RefinedMesh out;
    out.parentCell = std::move(parentCell);
    PolyMesh& nm = out.mesh;
    nm.points = std::move(pts);
    nm.nPoints = static_cast<int>(nm.points.size());
    std::vector<FaceRec> internal, boundary;
    for (auto& fr : outFaces) {
        if (fr.neighbour >= 0) internal.push_back(std::move(fr));
        else boundary.push_back(std::move(fr));
    }
    for (auto& fr : internal) {
        if (fr.owner > fr.neighbour) {
            std::swap(fr.owner, fr.neighbour);
            std::reverse(fr.verts.begin(), fr.verts.end());
        }
    }
    nm.nCells = nNew;
    nm.nInternalFaces = static_cast<int>(internal.size());
    nm.faceStart.clear(); nm.faceStart.reserve(internal.size() + boundary.size() + 1);
    nm.faceVerts.clear();
    nm.owner.clear();
    nm.neighbour.clear();
    nm.faceStart.push_back(0);
    auto pushFace = [&](const FaceRec& fr) {
        for (int v : fr.verts) nm.faceVerts.push_back(v);
        nm.faceStart.push_back(static_cast<int>(nm.faceVerts.size()));
        nm.owner.push_back(fr.owner);
    };
    for (const auto& fr : internal) { pushFace(fr); nm.neighbour.push_back(fr.neighbour); }
    for (size_t pi = 0; pi < m.patches.size(); ++pi) {
        PolyMesh::Patch p = m.patches[pi];
        p.startFace = static_cast<int>(nm.owner.size());
        p.nFaces = 0;
        for (const auto& fr : boundary) {
            if (fr.patch != static_cast<int>(pi)) continue;
            pushFace(fr);
            ++p.nFaces;
        }
        nm.patches.push_back(p);
    }
    nm.nFaces = static_cast<int>(nm.owner.size());
    return out;
}


// Generic polyhedral refinement: split every marked cell into tetrahedra, one per
// (face, edge) pair (barycentric-style). Works for any face count, so it also
// splits polyhedral cells created by earlier hanging-face refinements.
RefinedMesh refineSelectedTet(const PolyMesh& m, const std::vector<char>& mark)
{
    if (!m.faceShift.empty() || !m.faceRotAngle.empty() || !m.amiRowPtr.empty())
        throw std::runtime_error("refine: cyclic/AMI/rotated-face meshes are not supported");
    const int nC = m.nCells;
    if (static_cast<int>(mark.size()) != nC) throw std::runtime_error("refine: mark size mismatch");

    std::vector<std::vector<int>> cellFaces(static_cast<size_t>(nC));
    for (int f = 0; f < m.nFaces; ++f) {
        cellFaces[static_cast<size_t>(m.owner[f])].push_back(f);
        if (f < m.nInternalFaces) cellFaces[static_cast<size_t>(m.neighbour[f])].push_back(f);
    }
    std::vector<int> facePatch(static_cast<size_t>(m.nFaces), -1);
    for (size_t pi = 0; pi < m.patches.size(); ++pi) {
        const auto& P = m.patches[pi];
        for (int f = P.startFace; f < P.startFace + P.nFaces; ++f)
            facePatch[static_cast<size_t>(f)] = static_cast<int>(pi);
    }
    std::vector<int> childStart(static_cast<size_t>(nC + 1), 0);
    for (int c = 0; c < nC; ++c) {
        int nch = 1;
        if (mark[static_cast<size_t>(c)]) {
            nch = 0;
            for (int f : cellFaces[static_cast<size_t>(c)])
                nch += (m.faceStart[f + 1] - m.faceStart[f]);
        }
        childStart[static_cast<size_t>(c + 1)] = childStart[static_cast<size_t>(c)] + nch;
    }
    const int nNew = childStart[static_cast<size_t>(nC)];

    std::vector<Vec3> pts = m.points;
    std::unordered_map<std::uint64_t, int> edgeMid;
    auto ekey = [](int a, int b) -> std::uint64_t {
        if (a > b) std::swap(a, b);
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) |
               static_cast<std::uint32_t>(b);
    };
    auto getEdgeMid = [&](int a, int b) -> int {
        const std::uint64_t k = ekey(a, b);
        auto it = edgeMid.find(k);
        if (it != edgeMid.end()) return it->second;
        const Vec3& pa = pts[static_cast<size_t>(a)];
        const Vec3& pb = pts[static_cast<size_t>(b)];
        const int id = static_cast<int>(pts.size());
        pts.push_back(Vec3{0.5 * (pa.x + pb.x), 0.5 * (pa.y + pb.y), 0.5 * (pa.z + pb.z)});
        edgeMid[k] = id;
        return id;
    };
    std::vector<int> faceCentreId(static_cast<size_t>(m.nFaces), -1);
    auto getFaceCentre = [&](int f) -> int {
        if (faceCentreId[static_cast<size_t>(f)] >= 0) return faceCentreId[static_cast<size_t>(f)];
        const Vec3 c = faceCentreOf(m, f);
        const int id = static_cast<int>(pts.size());
        pts.push_back(c);
        faceCentreId[static_cast<size_t>(f)] = id;
        return id;
    };

    std::vector<FaceRec> outFaces;
    std::unordered_map<std::string, int> fdict;
    std::vector<int> parentCell(static_cast<size_t>(nNew), -1);
    auto pushFaceRec = [&](std::vector<int> vs, int ownerChild, int neighbour, int patch) {
        FaceRec fr; fr.verts = std::move(vs); fr.owner = ownerChild; fr.neighbour = neighbour; fr.patch = patch;
        outFaces.push_back(std::move(fr));
    };
    auto insertKeyed = [&](std::vector<int> vs, int ownerChild, int patch) {
        const std::string key = faceKey(vs);
        auto it = fdict.find(key);
        if (it != fdict.end()) {
            FaceRec& fr = outFaces[static_cast<size_t>(it->second)];
            if (fr.neighbour >= 0 || fr.owner == ownerChild)
                throw std::runtime_error("refine: face matched more than twice");
            fr.neighbour = ownerChild;
            return;
        }
        FaceRec fr; fr.verts = std::move(vs); fr.owner = ownerChild; fr.neighbour = -1; fr.patch = patch;
        fdict.emplace(key, static_cast<int>(outFaces.size()));
        outFaces.push_back(std::move(fr));
    };

    for (int c = 0; c < nC; ++c) {
        const auto& cf = cellFaces[static_cast<size_t>(c)];
        if (!mark[static_cast<size_t>(c)]) {
            const int me = childStart[static_cast<size_t>(c)];
            parentCell[static_cast<size_t>(me)] = c;
            for (int f : cf) {
                std::vector<int> vs;
                for (int j = m.faceStart[f]; j < m.faceStart[f + 1]; ++j) vs.push_back(m.faceVerts[j]);
                if (f < m.nInternalFaces) {
                    const int own = m.owner[f], nei = m.neighbour[f];
                    const int other = (own == c) ? nei : own;
                    if (mark[static_cast<size_t>(other)]) continue;
                    if (c != own) continue;
                    pushFaceRec(std::move(vs), me, childStart[static_cast<size_t>(nei)], -1);
                } else {
                    pushFaceRec(std::move(vs), me, -1, facePatch[static_cast<size_t>(f)]);
                }
            }
            continue;
        }
        std::vector<int> cv;
        for (int f : cf)
            for (int j = m.faceStart[f]; j < m.faceStart[f + 1]; ++j) cv.push_back(m.faceVerts[j]);
        std::sort(cv.begin(), cv.end());
        cv.erase(std::unique(cv.begin(), cv.end()), cv.end());
        Vec3 cc{0, 0, 0};
        for (int v : cv) { cc.x += m.points[v].x; cc.y += m.points[v].y; cc.z += m.points[v].z; }
        const double invn = cv.empty() ? 0.0 : 1.0 / static_cast<double>(cv.size());
        cc.x *= invn; cc.y *= invn; cc.z *= invn;
        const int ccId = static_cast<int>(pts.size());
        pts.push_back(cc);

        int child = childStart[static_cast<size_t>(c)];
        for (int f : cf) {
            const int fs = m.faceStart[f], fe = m.faceStart[f + 1];
            const int fcId = getFaceCentre(f);
            const int own = m.owner[f];
            const int otherCell = (f < m.nInternalFaces) ? ((own == c) ? m.neighbour[f] : own) : -1;
            const bool hanging = (otherCell >= 0) && !mark[static_cast<size_t>(otherCell)];
            const int npf = fe - fs;
            for (int i = 0; i < npf; ++i) {
                const int a = m.faceVerts[static_cast<size_t>(fs + i)];
                const int b = m.faceVerts[static_cast<size_t>(fs + (i + 1) % npf)];
                const int tid = child++;
                parentCell[static_cast<size_t>(tid)] = c;
                Vec3 cen{pts[a].x + pts[b].x + pts[fcId].x + pts[ccId].x,
                         pts[a].y + pts[b].y + pts[fcId].y + pts[ccId].y,
                         pts[a].z + pts[b].z + pts[fcId].z + pts[ccId].z};
                cen.x *= 0.25; cen.y *= 0.25; cen.z *= 0.25;
                auto emit = [&](std::vector<int> vs) {
                    Vec3 qc{0, 0, 0};
                    for (int x : vs) { qc.x += pts[x].x; qc.y += pts[x].y; qc.z += pts[x].z; }
                    qc.x /= vs.size(); qc.y /= vs.size(); qc.z /= vs.size();
                    const Vec3 n = faceNormal(pts, vs, qc);
                    const double dd = n.x * (qc.x - cen.x) + n.y * (qc.y - cen.y) + n.z * (qc.z - cen.z);
                    if (dd < 0.0) std::reverse(vs.begin(), vs.end());
                    const bool onParentFace = (std::find(vs.begin(), vs.end(), a) != vs.end() &&
                                               std::find(vs.begin(), vs.end(), b) != vs.end() &&
                                               std::find(vs.begin(), vs.end(), fcId) != vs.end());
                    if (onParentFace) {
                        if (f >= m.nInternalFaces)
                            pushFaceRec(vs, tid, -1, facePatch[static_cast<size_t>(f)]);
                        else if (hanging)
                            pushFaceRec(vs, tid, childStart[static_cast<size_t>(otherCell)], -1);
                        else
                            insertKeyed(vs, tid, -1);
                    } else {
                        insertKeyed(vs, tid, -1);
                    }
                };
                emit({a, b, fcId});
                emit({a, b, ccId});
                emit({a, fcId, ccId});
                emit({b, fcId, ccId});
            }
        }
    }

    for (const auto& kv : fdict) {
        const FaceRec& fr = outFaces[static_cast<size_t>(kv.second)];
        if (fr.neighbour < 0 && fr.patch < 0) {
            std::string msg = "refine: unmatched internal sub-face verts=";
            for (int v : fr.verts) msg += std::to_string(v) + " ";
            msg += " owner=" + std::to_string(fr.owner);
            for (int v : fr.verts) msg += " | (" + std::to_string(pts[v].x) + "," + std::to_string(pts[v].y) + "," + std::to_string(pts[v].z) + ")";
            throw std::runtime_error(msg);
        }
    }

    RefinedMesh out;
    out.parentCell = std::move(parentCell);
    PolyMesh& nm = out.mesh;
    nm.points = std::move(pts);
    nm.nPoints = static_cast<int>(nm.points.size());
    std::vector<FaceRec> internal, boundary;
    for (auto& fr : outFaces) {
        if (fr.neighbour >= 0) internal.push_back(std::move(fr));
        else boundary.push_back(std::move(fr));
    }
    for (auto& fr : internal) {
        if (fr.owner > fr.neighbour) { std::swap(fr.owner, fr.neighbour); std::reverse(fr.verts.begin(), fr.verts.end()); }
    }
    nm.nCells = nNew;
    nm.nInternalFaces = static_cast<int>(internal.size());
    nm.faceStart.clear(); nm.faceStart.reserve(internal.size() + boundary.size() + 1);
    nm.faceVerts.clear(); nm.owner.clear(); nm.neighbour.clear();
    nm.faceStart.push_back(0);
    auto pushFace = [&](const FaceRec& fr) {
        for (int v : fr.verts) nm.faceVerts.push_back(v);
        nm.faceStart.push_back(static_cast<int>(nm.faceVerts.size()));
        nm.owner.push_back(fr.owner);
    };
    for (const auto& fr : internal) { pushFace(fr); nm.neighbour.push_back(fr.neighbour); }
    for (size_t pi = 0; pi < m.patches.size(); ++pi) {
        PolyMesh::Patch p = m.patches[pi];
        p.startFace = static_cast<int>(nm.owner.size());
        p.nFaces = 0;
        for (const auto& fr : boundary) {
            if (fr.patch != static_cast<int>(pi)) continue;
            pushFace(fr); ++p.nFaces;
        }
        nm.patches.push_back(p);
    }
    nm.nFaces = static_cast<int>(nm.owner.size());
    return out;
}

RefinedMesh refineUniform2x(const PolyMesh& m)
{
    std::vector<char> all(static_cast<size_t>(m.nCells), 1);
    return refineSelected2x(m, all);
}

namespace {

std::string readFile(const std::filesystem::path& p)
{
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + p.string());
    std::ostringstream ss; ss << f.rdbuf();
    return ss.str();
}

void writePolyMeshDir(const std::filesystem::path& dir, const PolyMesh& m)
{
    std::filesystem::create_directories(dir);
    auto hdr = [](std::ofstream& f, const char* cls, const char* obj) {
        f << "FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       " << cls
          << ";\n    location    \"constant/polyMesh\";\n    object      " << obj << ";\n}\n\n";
    };
    {
        std::ofstream f(dir / "points");
        hdr(f, "vectorField", "points");
        f << m.points.size() << "\n(\n";
        for (const auto& p : m.points) f << '(' << p.x << ' ' << p.y << ' ' << p.z << ")\n";
        f << ")\n";
    }
    {
        std::ofstream f(dir / "faces");
        hdr(f, "faceList", "faces");
        f << m.nFaces << "\n(\n";
        for (int i = 0; i < m.nFaces; ++i) {
            const int s = m.faceStart[i], e = m.faceStart[i + 1];
            f << (e - s) << '(';
            for (int k = s; k < e; ++k) f << m.faceVerts[k] << ' ';
            f << ")\n";
        }
        f << ")\n";
    }
    {
        std::ofstream f(dir / "owner");
        hdr(f, "labelList", "owner");
        f << m.nFaces << "\n(\n";
        for (int i = 0; i < m.nFaces; ++i) f << m.owner[i] << '\n';
        f << ")\n";
    }
    {
        std::ofstream f(dir / "neighbour");
        hdr(f, "labelList", "neighbour");
        f << m.nInternalFaces << "\n(\n";
        for (int i = 0; i < m.nInternalFaces; ++i) f << m.neighbour[i] << '\n';
        f << ")\n";
    }
    {
        std::ofstream f(dir / "boundary");
        hdr(f, "polyBoundaryMesh", "boundary");
        f << m.patches.size() << "\n(\n";
        for (const auto& P : m.patches) {
            f << "    " << P.name << "\n    {\n        type            " << P.type
              << ";\n        nFaces          " << P.nFaces << ";\n        startFace       "
              << P.startFace << ";\n    }\n";
        }
        f << ")\n";
    }
}

std::vector<std::vector<int>> buildBoundaryParentMap(const PolyMesh& oldM, const PolyMesh& newM)
{
    std::vector<std::vector<int>> out;
    for (size_t pi = 0; pi < oldM.patches.size() && pi < newM.patches.size(); ++pi) {
        const auto& OP = oldM.patches[pi];
        const auto& NP = newM.patches[pi];
        std::vector<Vec3> oc, nc;
        oc.reserve(static_cast<size_t>(OP.nFaces));
        nc.reserve(static_cast<size_t>(NP.nFaces));
        for (int f = OP.startFace; f < OP.startFace + OP.nFaces; ++f) oc.push_back(faceCentreOf(oldM, f));
        for (int f = NP.startFace; f < NP.startFace + NP.nFaces; ++f) nc.push_back(faceCentreOf(newM, f));
        std::vector<int> map(nc.size(), 0);
        for (size_t i = 0; i < nc.size(); ++i) {
            double best = 1e300; int bi = 0;
            for (size_t j = 0; j < oc.size(); ++j) {
                const double dx = nc[i].x - oc[j].x, dy = nc[i].y - oc[j].y, dz = nc[i].z - oc[j].z;
                const double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best) { best = d2; bi = static_cast<int>(j); }
            }
            map[i] = bi;
        }
        out.push_back(std::move(map));
    }
    return out;
}

// rewrite the boundaryField text: for each patch block containing a nonuniform list
// (value nonuniform ...) map the old per-face values to the new boundary faces.
std::string rewriteBoundaryField(const std::string& tail, const PolyMesh& m,
                                 const std::vector<std::vector<int>>& bmap)
{
    std::string out; out.reserve(tail.size() + 256);
    size_t pos = 0;
    for (size_t pi = 0; pi < m.patches.size(); ++pi) {
        const std::string& name = m.patches[pi].name;
        const size_t k = tail.find(name, pos);
        if (k == std::string::npos) break;
        const size_t lb = tail.find('{', k);
        if (lb == std::string::npos) break;
        const size_t rb = tail.find('}', lb);
        if (rb == std::string::npos) break;
        out += tail.substr(pos, k - pos);
        const std::string block = tail.substr(k, rb + 1 - k);
        const size_t np = block.find("nonuniform");
        if (np == std::string::npos || pi >= bmap.size()) {
            out += block;
            pos = rb + 1;
            continue;
        }
        const size_t lp = block.find('(', np);
        const size_t rp = block.find(')', lp);
        if (lp == std::string::npos || rp == std::string::npos) { out += block; pos = rb + 1; continue; }
        const bool isVec = block.find("List<vector>") != std::string::npos;
        std::vector<std::string> toks;
        if (isVec) {
            size_t q = lp;
            while (true) {
                q = block.find('(', q + 1);
                if (q == std::string::npos || q > rp) break;
                const size_t qe = block.find(')', q);
                if (qe == std::string::npos || qe > rp) break;
                toks.push_back(block.substr(q, qe - q + 1));
                q = qe;
            }
        } else {
            std::istringstream ss(block.substr(lp + 1, rp - lp - 1));
            std::string t;
            while (ss >> t) toks.push_back(t);
        }
        const std::vector<int>& map = bmap[pi];
        // rebuild: patch name + '{' + interior up to "nonuniform" + new list + '}'
        std::string nb = tail.substr(k, (lb + 1) - k);
        nb += block.substr(lb + 1 - k, np - (lb + 1 - k));
        nb += "nonuniform List<" + std::string(isVec ? "vector" : "scalar") + "> " + std::to_string(map.size()) + "\n        (\n";
        for (size_t ii = 0; ii < map.size(); ++ii) {
            const int src = (map[ii] >= 0 && map[ii] < static_cast<int>(toks.size())) ? map[ii] : 0;
            nb += (toks.empty() ? std::string("0") : toks[static_cast<size_t>(src)]) + "\n";
        }
        nb += "        );\n    }";
        out += nb;
        pos = rb + 1;
    }
    out += tail.substr(pos);
    return out;
}


std::string rewriteField(const std::string& text, const std::vector<int>& parentCell, int nOldCells, int nComp)
{
    const std::string::size_type ib = text.find("internalField");
    if (ib == std::string::npos) throw std::runtime_error("field has no internalField");
    const std::string::size_type bb = text.find("boundaryField", ib);
    if (bb == std::string::npos) throw std::runtime_error("field has no boundaryField");
    const std::string head = text.substr(0, ib);
    const std::string tail = text.substr(bb);

    std::vector<double> oldVals(static_cast<size_t>(nComp * nOldCells), 0.0);
    const auto upos = text.find("uniform", ib);
    const auto npos = text.find("nonuniform", ib);
    if (upos != std::string::npos && (npos == std::string::npos || upos < npos)) {
        const auto semi = text.find(';', upos);
        std::string sval = text.substr(upos + 7, semi - (upos + 7));
        for (char& ch : sval) if (ch == '(' || ch == ')') ch = ' ';
        std::istringstream ss(sval);
        double one[3] = {0, 0, 0};
        for (int k = 0; k < nComp; ++k) { if (!(ss >> one[k])) throw std::runtime_error("bad uniform internalField"); }
        for (int c = 0; c < nOldCells; ++c)
            for (int k = 0; k < nComp; ++k) oldVals[static_cast<size_t>(c * nComp + k)] = one[k];
    } else if (npos != std::string::npos) {
        const auto lp = text.find('(', npos);
        const auto rp = text.find(')', lp);
        if (lp == std::string::npos || rp == std::string::npos) throw std::runtime_error("bad nonuniform list");
        std::string sval = text.substr(lp + 1, rp - lp - 1);
        for (char& ch : sval) if (ch == '(' || ch == ')') ch = ' ';
        std::istringstream ss(sval);
        size_t idx = 0;
        double v;
        while (ss >> v) { if (idx < oldVals.size()) oldVals[idx++] = v; }
    } else throw std::runtime_error("unknown internalField value form");

    std::ostringstream o;
    o << head;
    o << "internalField   nonuniform List<" << (nComp == 3 ? "vector" : "scalar") << ">\n";
    o << parentCell.size() << "\n(\n";
    for (size_t c = 0; c < parentCell.size(); ++c) {
        const int pc = parentCell[c];
        if (nComp == 3)
            o << '(' << oldVals[static_cast<size_t>(pc * 3)] << ' ' << oldVals[static_cast<size_t>(pc * 3 + 1)]
              << ' ' << oldVals[static_cast<size_t>(pc * 3 + 2)] << ")\n";
        else
            o << oldVals[static_cast<size_t>(pc)] << '\n';
    }
    o << ")\n;\n";
    return o.str();
}

void writeRefinedOutput(const std::string& srcCase, const std::string& timeName, const std::string& outCase,
                        const PolyMesh& mesh, const std::vector<int>& parentCell, int nOldCells,
                        const PolyMesh& oldMesh)
{
    namespace fs = std::filesystem;
    const fs::path src(srcCase), dst(outCase);
    fs::create_directories(dst);
    std::error_code ec;
    const auto bmap = buildBoundaryParentMap(oldMesh, mesh);
    for (const char* sub : {"system", "constant"}) {
        const fs::path s = src / sub;
        if (!fs::exists(s, ec)) continue;
        const fs::path d = dst / sub;
        fs::create_directories(d, ec);
        for (const auto& e : fs::directory_iterator(s, ec)) {
            if (e.is_regular_file()) fs::copy_file(e.path(), d / e.path().filename(), fs::copy_options::overwrite_existing, ec);
        }
    }
    writePolyMeshDir(dst / "constant" / "polyMesh", mesh);
    const fs::path ts = src / timeName;
    if (fs::exists(ts, ec)) {
        const fs::path td = dst / timeName;
        fs::create_directories(td, ec);
        for (const auto& e : fs::directory_iterator(ts, ec)) {
            if (!e.is_regular_file()) continue;
            const std::string txt = readFile(e.path());
            const bool isVec = txt.find("volVectorField") != std::string::npos;
            const auto bb = txt.find("boundaryField");
            std::string outTxt = rewriteField(txt, parentCell, nOldCells, isVec ? 3 : 1);
            if (bb != std::string::npos)
                outTxt += rewriteBoundaryField(txt.substr(bb), mesh, bmap);
            std::ofstream f(td / e.path().filename(), std::ios::binary | std::ios::trunc);
            f << outTxt;
        }
    }
}

std::vector<Vec3> cellCentres(const PolyMesh& m)
{
    std::vector<Vec3> c(static_cast<size_t>(m.nCells), Vec3{0, 0, 0});
    std::vector<int> cnt(static_cast<size_t>(m.nCells), 0);
    for (int f = 0; f < m.nFaces; ++f) {
        const Vec3 fc = faceCentreOf(m, f);
        const int o = m.owner[f];
        c[static_cast<size_t>(o)].x += fc.x; c[static_cast<size_t>(o)].y += fc.y; c[static_cast<size_t>(o)].z += fc.z;
        ++cnt[static_cast<size_t>(o)];
        if (f < m.nInternalFaces) {
            const int n = m.neighbour[f];
            c[static_cast<size_t>(n)].x += fc.x; c[static_cast<size_t>(n)].y += fc.y; c[static_cast<size_t>(n)].z += fc.z;
            ++cnt[static_cast<size_t>(n)];
        }
    }
    for (int i = 0; i < m.nCells; ++i) {
        const double inv = cnt[static_cast<size_t>(i)] > 0 ? 1.0 / cnt[static_cast<size_t>(i)] : 0.0;
        c[static_cast<size_t>(i)].x *= inv; c[static_cast<size_t>(i)].y *= inv; c[static_cast<size_t>(i)].z *= inv;
    }
    return c;
}

}  // namespace

void writeRefinedCaseSelected(const std::string& srcCase, const std::string& timeName,
                              const std::string& outCase, int levels, const RefineCriteria& crit)
{
    if (levels < 1) throw std::runtime_error("levels must be >= 1");
    const FoamCase fc = readFoamCase(srcCase, timeName);
    const int nOld = fc.mesh.nCells;

    // optional field criterion (level 0 values)
    std::vector<double> critVal;
    if (!crit.field.empty()) {
        const FieldData* fd = nullptr;
        if (crit.field == "U") fd = &fc.U;
        else if (crit.field == "p") fd = &fc.p;
        else if (crit.field == "T") fd = &fc.T;
        else if (crit.field == "k") fd = &fc.k;
        else if (crit.field == "omega") fd = &fc.omega;
        else if (crit.field == "nut") fd = &fc.nut;
        if (!fd || !fd->present) throw std::runtime_error("refine: field '" + crit.field + "' not present");
        critVal.resize(static_cast<size_t>(nOld));
        for (int c = 0; c < nOld; ++c) {
            double v = 0.0;
            if (fd->nComp == 3) {
                const double a = fd->internal[static_cast<size_t>(c * 3)], b = fd->internal[static_cast<size_t>(c * 3 + 1)],
                             e = fd->internal[static_cast<size_t>(c * 3 + 2)];
                v = std::sqrt(a * a + b * b + e * e);
            } else v = std::fabs(fd->internal[static_cast<size_t>(c)]);
            critVal[static_cast<size_t>(c)] = v;
        }
    }

    PolyMesh cur = fc.mesh;
    std::vector<int> parentMap(static_cast<size_t>(nOld));
    for (int c = 0; c < nOld; ++c) parentMap[static_cast<size_t>(c)] = c;
    for (int l = 0; l < levels; ++l) {
        const std::vector<Vec3> cc = cellCentres(cur);
        std::vector<char> mark(static_cast<size_t>(cur.nCells), 0);
        const bool uniform = !crit.useBox && crit.field.empty();
        int nMarked = 0;
        for (int c = 0; c < cur.nCells; ++c) {
            bool hit = uniform;
            if (crit.useBox) {
                const Vec3& p = cc[static_cast<size_t>(c)];
                hit = (p.x >= crit.bmin[0] && p.x <= crit.bmax[0] && p.y >= crit.bmin[1] && p.y <= crit.bmax[1] &&
                       p.z >= crit.bmin[2] && p.z <= crit.bmax[2]);
            }
            if (!hit && !crit.field.empty())
                hit = critVal[static_cast<size_t>(parentMap[static_cast<size_t>(c)])] >= crit.threshold;
            mark[static_cast<size_t>(c)] = hit ? 1 : 0;
            if (hit) ++nMarked;
        }
        if (nMarked == 0 && l == 0) throw std::runtime_error("refine: criteria marked no cells");
        RefinedMesh one = refineSelected2x(cur, mark);
        std::vector<int> np(one.parentCell.size());
        for (size_t i = 0; i < np.size(); ++i)
            np[i] = parentMap[static_cast<size_t>(one.parentCell[i])];
        parentMap = std::move(np);
        cur = std::move(one.mesh);
    }
    writeRefinedOutput(srcCase, timeName, outCase, cur, parentMap, nOld, fc.mesh);
}

void writeRefinedCase(const std::string& srcCase, const std::string& timeName,
                      const std::string& outCase, int levels)
{
    RefineCriteria crit;
    writeRefinedCaseSelected(srcCase, timeName, outCase, levels, crit);
}

}  // namespace fvmcfd
