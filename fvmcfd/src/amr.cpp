// fvmcfd — static 2x refinement of an all-hex polyMesh (host code): uniform and selective
// language: C++17, host-only
#include "fvmcfd/amr.hpp"
#include "fvmcfd/foam_io.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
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

// ---------- logical-hex recognition for polyhedra with hanging sub-faces ----------
// Mirrors tools/amr_probe.py: a cell whose faces group into 6 coplanar planes
// (each plane = 1 quad, or 4 coplanar quads from a 2x2 hanging split) is a logical
// hex. The 8 logical corners and 12 logical edges are existing vertex ids; a refined
// plane exposes its 4 sub-faces and its existing centre vertex.
struct LogHex {
    std::vector<int> corners;                     // 8 distinct existing vertex ids
    std::vector<std::vector<int>> faceCorners;    // 6 x 4 corner ids
    std::vector<int> faceOne;                     // single face id, or -1 for a refined plane
    std::vector<char> faceRefined;                // plane holds 4 sub-faces
    std::vector<std::vector<int>> faceSub;        // sub-face ids of a refined plane
    std::vector<int> faceCentre;                  // existing centre vertex of a refined plane
    std::vector<std::pair<int,int>> edges;        // 12 logical edges (a < b)
    std::vector<int> edgeMid;                     // existing midpoint id, or -1
};

using QKey = std::array<long long, 3>;

QKey quantKey(const Vec3& p, double tol)
{
    const double q = 1.0 / tol;
    return QKey{static_cast<long long>(std::llround(p.x * q)),
                static_cast<long long>(std::llround(p.y * q)),
                static_cast<long long>(std::llround(p.z * q))};
}

double polygonArea(const std::vector<Vec3>& pts, const std::vector<int>& vs)
{
    if (vs.size() < 3) return 0.0;
    Vec3 s{0, 0, 0};
    const Vec3& p0 = pts[static_cast<size_t>(vs[0])];
    for (size_t k = 1; k + 1 < vs.size(); ++k)
        s = s + cross(pts[static_cast<size_t>(vs[k])] - p0, pts[static_cast<size_t>(vs[k + 1])] - p0);
    return 0.5 * mag(s);
}

std::vector<int> orderCyclic(const std::vector<int>& vs, const std::vector<Vec3>& pts, const Vec3& n)
{
    if (vs.size() < 3) return vs;
    Vec3 c{0, 0, 0};
    for (int v : vs) c = c + pts[static_cast<size_t>(v)];
    c = c * (1.0 / static_cast<double>(vs.size()));
    const Vec3 a = (std::fabs(n.x) < 0.9) ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
    Vec3 u = cross(n, a);
    u = u * (1.0 / mag(u));
    const Vec3 w = cross(n, u);
    std::vector<std::pair<double,int>> ang;
    ang.reserve(vs.size());
    for (int v : vs) {
        const Vec3 r = pts[static_cast<size_t>(v)] - c;
        ang.push_back({std::atan2(dot(r, w), dot(r, u)), v});
    }
    std::sort(ang.begin(), ang.end());
    std::vector<int> out;
    out.reserve(ang.size());
    for (const auto& kv : ang) out.push_back(kv.second);
    return out;
}

bool classifyLogicalHex(const PolyMesh& m, const std::vector<int>& cf, double tol, double diag, LogHex& out)
{
    const double scale = std::max(1.0, diag);
    struct Group { Vec3 n; double d; std::vector<int> faces; };
    std::vector<Group> groups;
    for (int f : cf) {
        const int s = m.faceStart[f], e = m.faceStart[f + 1];
        if (e - s != 4) return false;
        Vec3 nv{0, 0, 0};
        for (int j = s; j < e; ++j) {
            const Vec3& a = m.points[static_cast<size_t>(m.faceVerts[static_cast<size_t>(j)])];
            const Vec3& b = m.points[static_cast<size_t>(m.faceVerts[static_cast<size_t>(j + 1 == e ? s : j + 1)])];
            nv.x += (a.y - b.y) * (a.z + b.z);
            nv.y += (a.z - b.z) * (a.x + b.x);
            nv.z += (a.x - b.x) * (a.y + b.y);
        }
        const double len = mag(nv);
        if (len < 1e-12) return false;
        Vec3 n = nv * (1.0 / len);
        const int ax = (std::fabs(n.x) >= std::fabs(n.y) && std::fabs(n.x) >= std::fabs(n.z)) ? 0
                     : (std::fabs(n.y) >= std::fabs(n.z) ? 1 : 2);
        if ((ax == 0 ? n.x : ax == 1 ? n.y : n.z) < 0.0) n = n * -1.0;
        Vec3 c{0, 0, 0};
        for (int j = s; j < e; ++j) c = c + m.points[static_cast<size_t>(m.faceVerts[static_cast<size_t>(j)])];
        c = c * (1.0 / static_cast<double>(e - s));
        const double d = dot(n, c);
        bool placed = false;
        for (auto& g : groups) {
            if (std::fabs(dot(n, g.n)) > 1.0 - 1e-8 && std::fabs(d - g.d) <= tol * scale) {
                g.faces.push_back(f);
                placed = true;
                break;
            }
        }
        if (!placed) groups.push_back(Group{n, d, {f}});
    }
    if (groups.size() != 6) return false;

    struct GroupInfo {
        std::vector<int> corners;
        std::vector<std::pair<int,int>> edges;
        std::vector<int> edgeMid;
        int singleFace = -1;
        std::vector<int> subFaces;
        int centre = -1;
        bool refined = false;
    };
    std::vector<GroupInfo> gi(6);
    for (size_t k = 0; k < 6; ++k) {
        const auto& g = groups[k];
        GroupInfo& info = gi[k];
        for (int f : g.faces) {
            const int s = m.faceStart[f], e = m.faceStart[f + 1];
            if (e - s != 4) return false;
            for (int j = s; j < e; ++j)
                if (std::fabs(dot(g.n, m.points[static_cast<size_t>(m.faceVerts[static_cast<size_t>(j)])]) - g.d) >
                    10.0 * tol * scale)
                    return false;
        }
        const size_t mf = g.faces.size();
        if (mf == 1) {
            info.singleFace = g.faces[0];
            for (int j = m.faceStart[info.singleFace]; j < m.faceStart[info.singleFace + 1]; ++j)
                info.corners.push_back(m.faceVerts[static_cast<size_t>(j)]);
            for (size_t j = 0; j < info.corners.size(); ++j) {
                const int a = info.corners[j], b = info.corners[(j + 1) % info.corners.size()];
                info.edges.push_back({std::min(a, b), std::max(a, b)});
                info.edgeMid.push_back(-1);
            }
        } else if (mf == 4) {
            info.refined = true;
            info.subFaces = g.faces;
            std::map<QKey, int> cnt, idOf;
            for (int f : g.faces)
                for (int j = m.faceStart[f]; j < m.faceStart[f + 1]; ++j) {
                    const int v = m.faceVerts[static_cast<size_t>(j)];
                    const QKey key = quantKey(m.points[static_cast<size_t>(v)], tol);
                    ++cnt[key];
                    if (!idOf.count(key)) idOf[key] = v;
                }
            std::vector<QKey> cornerKeys, midKeys, centreKeys;
            for (const auto& kv : cnt) {
                if (kv.second == 1) cornerKeys.push_back(kv.first);
                else if (kv.second == 2) midKeys.push_back(kv.first);
                else if (kv.second == 4) centreKeys.push_back(kv.first);
                else return false;
            }
            if (cornerKeys.size() != 4 || midKeys.size() != 4 || centreKeys.size() != 1) return false;
            for (const QKey& ck : cornerKeys) info.corners.push_back(idOf[ck]);
            info.centre = idOf[centreKeys[0]];
            Vec3 cmean{0, 0, 0};
            for (const QKey& ck : cornerKeys) cmean = cmean + m.points[static_cast<size_t>(idOf[ck])];
            cmean = cmean * 0.25;
            if (mag(m.points[static_cast<size_t>(info.centre)] - cmean) > 10.0 * tol * scale) return false;
            double asub = 0.0;
            for (int f : g.faces) {
                std::vector<int> vs;
                for (int j = m.faceStart[f]; j < m.faceStart[f + 1]; ++j)
                    vs.push_back(m.faceVerts[static_cast<size_t>(j)]);
                asub += polygonArea(m.points, vs);
            }
            const double alog = polygonArea(m.points, orderCyclic(info.corners, m.points, g.n));
            if (std::fabs(asub - alog) > 1e-4 * std::max(1e-12, alog)) return false;
            // logical edges through the mult-2 edge midpoints (corner - mid - corner)
            std::map<QKey, std::set<QKey>> midCorners;
            const std::set<QKey> cks(cornerKeys.begin(), cornerKeys.end());
            for (int f : g.faces) {
                const int s = m.faceStart[f], e = m.faceStart[f + 1];
                for (int j = s; j < e; ++j) {
                    const int a = m.faceVerts[static_cast<size_t>(j)];
                    const int b = m.faceVerts[static_cast<size_t>(j + 1 == e ? s : j + 1)];
                    const QKey ka = quantKey(m.points[static_cast<size_t>(a)], tol);
                    const QKey kb = quantKey(m.points[static_cast<size_t>(b)], tol);
                    const bool ca = cks.count(ka) != 0, cb = cks.count(kb) != 0;
                    if (ca && !cb) midCorners[kb].insert(ka);
                    else if (cb && !ca) midCorners[ka].insert(kb);
                }
            }
            if (midCorners.size() != 4) return false;
            for (const auto& kv : midCorners) {
                if (kv.second.size() != 2) return false;
                const QKey x = *kv.second.begin();
                const QKey y = *std::next(kv.second.begin());
                const int a = idOf[x], b = idOf[y];
                info.edges.push_back({std::min(a, b), std::max(a, b)});
                info.edgeMid.push_back(idOf[kv.first]);
            }
            // each sub-face of a refined plane touches exactly one logical corner
            for (int f : g.faces) {
                int nc = 0;
                for (int j = m.faceStart[f]; j < m.faceStart[f + 1]; ++j)
                    if (cks.count(quantKey(m.points[static_cast<size_t>(m.faceVerts[static_cast<size_t>(j)])], tol)))
                        ++nc;
                if (nc != 1) return false;
            }
        } else {
            return false;
        }
    }

    std::vector<int> cv;
    for (const auto& info : gi)
        for (int v : info.corners) cv.push_back(v);
    std::sort(cv.begin(), cv.end());
    cv.erase(std::unique(cv.begin(), cv.end()), cv.end());
    if (cv.size() != 8) return false;

    std::map<std::pair<int,int>, int> einc;
    std::map<std::pair<int,int>, int> emid;
    for (const auto& info : gi)
        for (size_t j = 0; j < info.edges.size(); ++j) {
            const auto e = info.edges[j];
            ++einc[e];
            if (info.edgeMid[j] >= 0) {
                auto it = emid.find(e);
                if (it != emid.end() && it->second != info.edgeMid[j]) return false;
                emid[e] = info.edgeMid[j];
            }
        }
    if (einc.size() != 12) return false;
    for (const auto& kv : einc) if (kv.second != 2) return false;
    for (int v : cv) {
        int nf = 0, ne = 0;
        for (const auto& info : gi)
            if (std::find(info.corners.begin(), info.corners.end(), v) != info.corners.end()) ++nf;
        for (const auto& kv : einc)
            if (kv.first.first == v || kv.first.second == v) ++ne;
        if (nf != 3 || ne != 3) return false;
    }
    for (const auto& info : gi) {
        std::vector<int> u = info.corners;
        std::sort(u.begin(), u.end());
        u.erase(std::unique(u.begin(), u.end()), u.end());
        if (u.size() != 4) return false;
    }

    out.corners = cv;
    out.faceCorners.clear();
    out.faceOne.clear();
    out.faceRefined.clear();
    out.faceSub.clear();
    out.faceCentre.clear();
    for (const auto& info : gi) {
        out.faceCorners.push_back(info.corners);
        out.faceOne.push_back(info.singleFace);
        out.faceRefined.push_back(info.refined ? 1 : 0);
        out.faceSub.push_back(info.subFaces);
        out.faceCentre.push_back(info.centre);
    }
    out.edges.clear();
    out.edgeMid.clear();
    for (const auto& kv : einc) {
        out.edges.push_back(kv.first);
        auto it = emid.find(kv.first);
        out.edgeMid.push_back(it != emid.end() ? it->second : -1);
    }
    return true;
}

}  // namespace

RefinedMesh refineSelectedTet(const PolyMesh& m, const std::vector<char>& mark);

RefinedMesh refineSelected2x(const PolyMesh& m, const std::vector<char>& mark)
{
    if (!m.faceShift.empty() || !m.faceRotAngle.empty() || !m.amiRowPtr.empty())
        throw std::runtime_error("refine: cyclic/AMI/rotated-face meshes are not supported");
    const int nC = m.nCells;
    if (nC <= 0) throw std::runtime_error("refine: empty mesh");
    if (static_cast<int>(mark.size()) != nC) throw std::runtime_error("refine: mark size mismatch");

    double diag = 0.0;
    if (!m.points.empty()) {
        Vec3 lo = m.points[0], hi = m.points[0];
        for (const auto& p : m.points) {
            lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y); lo.z = std::min(lo.z, p.z);
            hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y); hi.z = std::max(hi.z, p.z);
        }
        diag = mag(hi - lo);
    }
    const double tol = 1e-6 * std::max(1.0, diag);

    std::vector<std::vector<int>> cellFaces(static_cast<size_t>(nC));
    for (int f = 0; f < m.nFaces; ++f) {
        cellFaces[static_cast<size_t>(m.owner[f])].push_back(f);
        if (f < m.nInternalFaces) cellFaces[static_cast<size_t>(m.neighbour[f])].push_back(f);
    }

    // Hexahedral cells are split by the plain 8-corner scheme. A polyhedron created by
    // earlier hanging-face refinements is split by the same scheme once its coplanar
    // sub-faces group into 6 logical quads (logical hex, 8 existing corner vertices).
    std::vector<char> markEff(static_cast<size_t>(nC), 0);
    std::vector<LogHex> lhex(static_cast<size_t>(nC));
    for (int c = 0; c < nC; ++c) {
        if (!mark[static_cast<size_t>(c)]) continue;
        const auto& cfv = cellFaces[static_cast<size_t>(c)];
        bool hex = (cfv.size() == 6);
        if (hex) for (int f : cfv) if (m.faceStart[f + 1] - m.faceStart[f] != 4) { hex = false; break; }
        if (hex) { markEff[static_cast<size_t>(c)] = 1; continue; }
        LogHex lh;
        if (classifyLogicalHex(m, cfv, tol, diag, lh)) {
            markEff[static_cast<size_t>(c)] = 1;
            lhex[static_cast<size_t>(c)] = std::move(lh);
        }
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
    // existing logical edge midpoints of recognized polyhedra are reused, never re-created
    for (int c = 0; c < nC; ++c) {
        if (!markEff[static_cast<size_t>(c)] || lhex[static_cast<size_t>(c)].faceCorners.size() != 6) continue;
        const LogHex& lh = lhex[static_cast<size_t>(c)];
        for (size_t e = 0; e < lh.edges.size(); ++e)
            if (lh.edgeMid[e] >= 0)
                edgeMid.emplace(ekey(lh.edges[e].first, lh.edges[e].second), lh.edgeMid[e]);
    }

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
        const bool logical = lhex[static_cast<size_t>(c)].faceCorners.size() == 6;
        std::vector<int> cv;
        std::vector<std::pair<int, int>> cellEdges;
        std::vector<int> edgeMidId;
        std::vector<std::vector<int>> faceVerts(6);
        std::vector<int> faceOne(6, -1);
        std::vector<char> faceRefined(6, 0);
        std::vector<int> faceCentreFix(6, -1);
        std::vector<std::vector<int>> faceSubs(6);
        if (logical) {
            const LogHex& lh = lhex[static_cast<size_t>(c)];
            cv = lh.corners;
            cellEdges = lh.edges;
            edgeMidId = lh.edgeMid;
            faceVerts = lh.faceCorners;
            faceOne = lh.faceOne;
            faceRefined = lh.faceRefined;
            faceCentreFix = lh.faceCentre;
            faceSubs = lh.faceSub;
        } else {
            if (cf.size() != 6) throw std::runtime_error("refine: cell is not a hexahedron");
            std::set<std::uint64_t> cellEdgeSet;
            for (size_t k = 0; k < cf.size(); ++k) {
                const int f = cf[k];
                for (int j = m.faceStart[f]; j < m.faceStart[f + 1]; ++j)
                    faceVerts[k].push_back(m.faceVerts[j]);
                if (faceVerts[k].size() != 4) throw std::runtime_error("refine: cell face is not a quad");
                for (int j = 0; j < 4; ++j)
                    cellEdgeSet.insert(ekey(faceVerts[k][j], faceVerts[k][(j + 1) % 4]));
                faceOne[k] = f;
            }
            for (int f : cf)
                for (int j = m.faceStart[f]; j < m.faceStart[f + 1]; ++j) cv.push_back(m.faceVerts[j]);
            std::sort(cv.begin(), cv.end());
            cv.erase(std::unique(cv.begin(), cv.end()), cv.end());
            if (cv.size() != 8) throw std::runtime_error("refine: cell does not have 8 vertices");
            if (cellEdgeSet.size() != 12) throw std::runtime_error("refine: cell does not have 12 edges");
            for (std::uint64_t ek : cellEdgeSet) {
                const int a = static_cast<int>(ek >> 32);
                const int b = static_cast<int>(ek & 0xffffffffu);
                cellEdges.push_back({a, b});
                edgeMidId.push_back(getEdgeMid(a, b));
            }
        }
        if (cv.size() != 8) throw std::runtime_error("refine: cell does not have 8 vertices");
        if (cellEdges.size() != 12) throw std::runtime_error("refine: cell does not have 12 edges");
        for (size_t e = 0; e < cellEdges.size(); ++e)
            if (edgeMidId[e] < 0) edgeMidId[e] = getEdgeMid(cellEdges[e].first, cellEdges[e].second);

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
            for (size_t e = 0; e < cellEdges.size(); ++e) {
                if (cellEdges[e].first == v) incEdges.push_back({cellEdges[e].second, edgeMidId[e]});
                else if (cellEdges[e].second == v) incEdges.push_back({cellEdges[e].first, edgeMidId[e]});
            }
            if (incEdges.size() != 3) throw std::runtime_error("refine: bad corner edges");
            std::vector<int> incFaces;
            for (int k = 0; k < 6; ++k)
                if (std::find(faceVerts[k].begin(), faceVerts[k].end(), v) != faceVerts[k].end())
                    incFaces.push_back(k);
            if (incFaces.size() != 3) throw std::runtime_error("refine: bad corner faces");

            int mid[3] = {incEdges[0].second, incEdges[1].second, incEdges[2].second};
            int other[3] = {incEdges[0].first, incEdges[1].first, incEdges[2].first};
            int fcId[3];
            for (int i = 0; i < 3; ++i) {
                const int k = incFaces[i];
                fcId[i] = faceRefined[k] ? faceCentreFix[k] : getFaceCentre(faceOne[k]);
            }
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
                if (!faceRefined[k]) {
                    const int f = faceOne[k];
                    if (f < m.nInternalFaces) {
                        const int own = m.owner[f], nei = m.neighbour[f];
                        const int otherCell = (own == c) ? nei : own;
                        if (markEff[static_cast<size_t>(otherCell)]) {
                            addOriented({v, mid[eA], fcId[fi], mid[eB]}, -1, -1);   // matched with sibling side
                        } else {
                            // hanging interface: the refined child's quad has the unrefined cell as neighbour
                            addOriented({v, mid[eA], fcId[fi], mid[eB]}, -1,
                                        childStart[static_cast<size_t>(otherCell)]);
                        }
                    } else {
                        addOriented({v, mid[eA], fcId[fi], mid[eB]}, facePatch[static_cast<size_t>(f)], -1);
                    }
                    continue;
                }
                // Refined (hanging) logical plane: this child sits on exactly one existing
                // sub-face. Reuse it; split it 4-way only when the other side is refined too.
                int g = -1;
                for (int sf : faceSubs[k]) {
                    for (int j = m.faceStart[sf]; j < m.faceStart[sf + 1]; ++j)
                        if (m.faceVerts[j] == v) { g = sf; break; }
                    if (g >= 0) break;
                }
                if (g < 0) throw std::runtime_error("refine: hanging sub-face not found for corner");
                if (g < m.nInternalFaces) {
                    const int own = m.owner[g], nei = m.neighbour[g];
                    const int otherCell = (own == c) ? nei : own;
                    if (markEff[static_cast<size_t>(otherCell)]) {
                        const int gs = m.faceStart[g], ge = m.faceStart[g + 1];
                        if (ge - gs != 4) throw std::runtime_error("refine: hanging sub-face is not a quad");
                        int rv[4];
                        for (int j = 0; j < 4; ++j) rv[j] = m.faceVerts[static_cast<size_t>(gs + j)];
                        const int gfc = getFaceCentre(g);
                        for (int j = 0; j < 4; ++j) {
                            const int a = rv[j], b = rv[(j + 1) % 4], d = rv[(j + 3) % 4];
                            addOriented({a, getEdgeMid(a, b), gfc, getEdgeMid(a, d)}, -1, -1);
                        }
                    } else {
                        std::vector<int> vs;
                        for (int j = m.faceStart[g]; j < m.faceStart[g + 1]; ++j) vs.push_back(m.faceVerts[j]);
                        addOriented(std::move(vs), -1, childStart[static_cast<size_t>(otherCell)]);
                    }
                } else {
                    std::vector<int> vs;
                    for (int j = m.faceStart[g]; j < m.faceStart[g + 1]; ++j) vs.push_back(m.faceVerts[j]);
                    addOriented(std::move(vs), facePatch[static_cast<size_t>(g)], -1);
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
