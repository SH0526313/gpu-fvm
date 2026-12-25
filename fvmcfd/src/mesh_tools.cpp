// language: C++, file: src/mesh_tools.cpp, target: Windows 11, MSVC (C++17)
// fvmcfd mesh utilities: `checkmesh` (mesh statistics + quality diagnostics) and
// `blockmesh` (single-hex blockMeshDict subset -> OpenFOAM ASCII polyMesh).
#include "fvmcfd/mesh_tools.hpp"
#include "../third_party/nlohmann/json.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fvmcfd {
namespace {

using json = nlohmann::json;

constexpr double kPi = 3.14159265358979323846;

// ------------------------------------------------------------------ reading --
std::string slurp(const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open '" + path + "'");
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

struct Token {
    std::string text;
    bool punct = false;
};

std::vector<Token> tokenize(const std::string& s)
{
    std::vector<Token> out;
    size_t p = 0;
    const size_t n = s.size();
    auto is_punct = [](char c) {
        return c == '(' || c == ')' || c == '{' || c == '}' || c == '[' || c == ']' || c == ';' || c == ',';
    };
    while (p < n) {
        const char c = s[p];
        if (std::isspace(static_cast<unsigned char>(c))) { ++p; continue; }
        if (c == '/' && p + 1 < n && s[p + 1] == '/') {
            while (p < n && s[p] != '\n') ++p;
            continue;
        }
        if (c == '/' && p + 1 < n && s[p + 1] == '*') {
            p += 2;
            while (p + 1 < n && !(s[p] == '*' && s[p + 1] == '/')) ++p;
            p = std::min(n, p + 2);
            continue;
        }
        if (is_punct(c)) {
            out.push_back(Token{std::string(1, c), true});
            ++p;
            continue;
        }
        if (c == '"') {
            ++p;
            const size_t b = p;
            while (p < n && s[p] != '"') ++p;
            out.push_back(Token{s.substr(b, p - b), false});
            if (p < n) ++p;
            continue;
        }
        const size_t b = p;
        while (p < n) {
            const char d = s[p];
            if (std::isspace(static_cast<unsigned char>(d)) || is_punct(d)) break;
            if (d == '/' && p + 1 < n && (s[p + 1] == '/' || s[p + 1] == '*')) break;
            ++p;
        }
        if (p == b) { ++p; continue; }   // never stall on an odd byte
        out.push_back(Token{s.substr(b, p - b), false});
    }
    return out;
}

struct TokenStream {
    std::vector<Token> tk;
    size_t i = 0;

    explicit TokenStream(const std::string& src) : tk(tokenize(src)) {}

    bool eof() const { return i >= tk.size(); }
    const Token& peek() const
    {
        static const Token end{};
        return i < tk.size() ? tk[i] : end;
    }
    bool peekPunct(char c) const
    {
        return !eof() && tk[i].punct && tk[i].text.size() == 1 && tk[i].text[0] == c;
    }
    bool peekWord(const std::string& w) const { return !eof() && !tk[i].punct && tk[i].text == w; }
    bool acceptPunct(char c)
    {
        if (peekPunct(c)) { ++i; return true; }
        return false;
    }
    Token pop(const std::string& what)
    {
        if (eof()) throw std::runtime_error("unexpected end of input while reading " + what);
        return tk[i++];
    }
    void expectPunct(char c, const std::string& what)
    {
        if (!peekPunct(c))
            throw std::runtime_error(std::string("expected '") + c + "' " + what + " (got '" +
                                     (eof() ? std::string("end of input") : peek().text) + "')");
        ++i;
    }
    std::string word(const std::string& what)
    {
        const Token t = pop(what);
        if (t.punct) throw std::runtime_error("expected " + what + " (got '" + t.text + "')");
        return t.text;
    }
    double number(const std::string& what)
    {
        const std::string w = word(what);
        char* end = nullptr;
        errno = 0;
        const double v = std::strtod(w.c_str(), &end);
        if (end == w.c_str() || *end != '\0' || !std::isfinite(v))
            throw std::runtime_error("invalid number '" + w + "' for " + what);
        return v;
    }
    long long integer(const std::string& what)
    {
        const std::string w = word(what);
        char* end = nullptr;
        errno = 0;
        const long long v = std::strtoll(w.c_str(), &end, 10);
        if (end == w.c_str() || *end != '\0' || errno == ERANGE)
            throw std::runtime_error("invalid integer '" + w + "' for " + what);
        return v;
    }
    // Consumes tokens through the closing counterpart of an already-consumed opener.
    void skipGroup(char open)
    {
        const char close = open == '(' ? ')' : (open == '{' ? '}' : ']');
        int depth = 1;
        while (depth > 0) {
            const Token t = pop("while balancing brackets");
            if (t.punct && t.text.size() == 1) {
                if (t.text[0] == open) ++depth;
                else if (t.text[0] == close) --depth;
            }
        }
    }
};

// Skips the optional FoamFile header dictionary at the start of a polyMesh file.
void skipFoamHeader(TokenStream& ts)
{
    if (!ts.peekWord("FoamFile")) return;
    ts.pop("FoamFile");
    ts.expectPunct('{', "after FoamFile");
    ts.skipGroup('{');
    ts.acceptPunct(';');
}

std::vector<Vec3> read_points_file(const std::string& path)
{
    TokenStream ts(slurp(path));
    skipFoamHeader(ts);
    const long long n = ts.integer("point count in " + path);
    if (n < 0 || n > 400000000) throw std::runtime_error(path + ": invalid point count");
    ts.expectPunct('(', "before point list");
    std::vector<Vec3> pts;
    pts.reserve(static_cast<size_t>(n));
    for (long long k = 0; k < n; ++k) {
        ts.expectPunct('(', "before point coordinates");
        Vec3 p;
        p.x = ts.number("point x");
        p.y = ts.number("point y");
        p.z = ts.number("point z");
        ts.expectPunct(')', "after point coordinates");
        pts.push_back(p);
    }
    ts.expectPunct(')', "after point list");
    return pts;
}

void read_faces_file(const std::string& path, PolyMesh& m)
{
    TokenStream ts(slurp(path));
    skipFoamHeader(ts);
    const long long n = ts.integer("face count in " + path);
    if (n < 0 || n > 400000000) throw std::runtime_error(path + ": invalid face count");
    ts.expectPunct('(', "before face list");
    m.faceStart.clear();
    m.faceVerts.clear();
    m.faceStart.reserve(static_cast<size_t>(n) + 1);
    m.faceStart.push_back(0);
    for (long long k = 0; k < n; ++k) {
        const long long nv = ts.integer("face vertex count");
        if (nv < 3 || nv > 1000000)
            throw std::runtime_error(path + ": face " + std::to_string(k) + " has invalid vertex count " +
                                     std::to_string(nv));
        ts.expectPunct('(', "before face vertex list");
        for (long long j = 0; j < nv; ++j) {
            const long long v = ts.integer("face vertex index");
            if (v < 0 || v >= m.nPoints)
                throw std::runtime_error(path + ": face " + std::to_string(k) + " vertex " + std::to_string(v) +
                                         " outside [0," + std::to_string(m.nPoints) + ")");
            m.faceVerts.push_back(static_cast<int>(v));
        }
        ts.expectPunct(')', "after face vertex list");
        m.faceStart.push_back(static_cast<int>(m.faceVerts.size()));
    }
    ts.expectPunct(')', "after face list");
    m.nFaces = static_cast<int>(n);
}

std::vector<int> read_labels_file(const std::string& path, const std::string& what)
{
    TokenStream ts(slurp(path));
    skipFoamHeader(ts);
    const long long n = ts.integer(what + " count in " + path);
    if (n < 0 || n > 400000000) throw std::runtime_error(path + ": invalid " + what + " count");
    ts.expectPunct('(', "before " + what + " list");
    std::vector<int> out;
    out.reserve(static_cast<size_t>(n));
    for (long long k = 0; k < n; ++k) {
        const long long v = ts.integer(what + " entry");
        if (v < -1 || v > (1ll << 30))
            throw std::runtime_error(path + ": " + what + " label " + std::to_string(v) + " out of range");
        out.push_back(static_cast<int>(v));
    }
    ts.expectPunct(')', "after " + what + " list");
    return out;
}

void read_boundary_file(const std::string& path, PolyMesh& m)
{
    TokenStream ts(slurp(path));
    skipFoamHeader(ts);
    const long long n = ts.integer("patch count in " + path);
    if (n < 0 || n > 1000000) throw std::runtime_error(path + ": invalid patch count");
    ts.expectPunct('(', "before patch list");
    m.patches.clear();
    for (long long k = 0; k < n; ++k) {
        PolyMesh::Patch p;
        p.name = ts.word("patch name");
        ts.expectPunct('{', "after patch name '" + p.name + "'");
        bool hasType = false, hasNFaces = false, hasStart = false;
        int depth = 0;
        while (true) {
            if (depth == 0 && ts.peekPunct('}')) { ts.pop("}"); break; }
            if (ts.eof()) throw std::runtime_error(path + ": unterminated patch '" + p.name + "'");
            const Token t = ts.pop("patch entry");
            if (t.punct) {
                if (t.text == "{") ++depth;
                else if (t.text == "}") --depth;
                continue;
            }
            if (depth != 0) continue;
            if (t.text == "type") {
                p.type = ts.word("type of patch '" + p.name + "'");
                hasType = true;
                ts.acceptPunct(';');
            } else if (t.text == "nFaces") {
                p.nFaces = static_cast<int>(ts.integer("nFaces of patch '" + p.name + "'"));
                hasNFaces = true;
                ts.acceptPunct(';');
            } else if (t.text == "startFace") {
                p.startFace = static_cast<int>(ts.integer("startFace of patch '" + p.name + "'"));
                hasStart = true;
                ts.acceptPunct(';');
            } else if (t.text == "neighbourPatch") {
                p.neighbourPatch = ts.word("neighbourPatch of patch '" + p.name + "'");
                ts.acceptPunct(';');
            } else if (t.text == "transformType") {
                p.transformType = ts.word("transformType of patch '" + p.name + "'");
                ts.acceptPunct(';');
            }
        }
        ts.acceptPunct(';');
        if (!hasType || !hasNFaces || !hasStart)
            throw std::runtime_error(path + ": patch '" + p.name + "' needs type, nFaces and startFace");
        m.patches.push_back(std::move(p));
    }
    ts.expectPunct(')', "after patch list");
}

// ------------------------------------------------------------------ geometry --
struct MeshGeo {
    Vec3 p0;                        // shift origin (bounding-box centre)
    Vec3 bbMin, bbMax;
    std::vector<Vec3> fC;           // face centres (shifted)
    std::vector<Vec3> fSf;          // face area vectors (outward from owner)
    std::vector<double> fMag;       // |Sf|
    std::vector<char> fDeg;         // degenerate face flag
    std::vector<Vec3> cC;           // cell centres (shifted)
    std::vector<double> cV;         // signed cell volumes
    std::vector<int> cfStart;       // cell -> faces CSR
    std::vector<int> cfFaces;
};

MeshGeo computeMeshGeo(const PolyMesh& m)
{
    const int nF = m.nFaces;
    const int nInt = m.nInternalFaces;
    const int nC = m.nCells;

    MeshGeo g;
    g.bbMin = g.bbMax = m.points[0];
    for (const Vec3& p : m.points) {
        g.bbMin.x = std::min(g.bbMin.x, p.x); g.bbMax.x = std::max(g.bbMax.x, p.x);
        g.bbMin.y = std::min(g.bbMin.y, p.y); g.bbMax.y = std::max(g.bbMax.y, p.y);
        g.bbMin.z = std::min(g.bbMin.z, p.z); g.bbMax.z = std::max(g.bbMax.z, p.z);
    }
    g.p0 = (g.bbMin + g.bbMax) * 0.5;
    auto shifted = [&](const Vec3& p) { return p - g.p0; };

    g.fC.resize(nF);
    g.fSf.resize(nF);
    g.fMag.assign(nF, 0.0);
    g.fDeg.assign(nF, 0);
    for (int f = 0; f < nF; ++f) {
        const int s = m.faceStart[f], e = m.faceStart[f + 1];
        const int nv = e - s;
        Vec3 r{0.0, 0.0, 0.0};
        for (int k = s; k < e; ++k) r = r + shifted(m.points[m.faceVerts[k]]);
        r = r * (1.0 / static_cast<double>(nv));
        Vec3 sf{0.0, 0.0, 0.0};
        Vec3 cAcc{0.0, 0.0, 0.0};
        double sumA = 0.0;
        for (int k = s; k < e; ++k) {
            const int kn = (k + 1 == e) ? s : k + 1;
            const Vec3 a = shifted(m.points[m.faceVerts[k]]) - r;
            const Vec3 b = shifted(m.points[m.faceVerts[kn]]) - r;
            const Vec3 tri = cross(a, b) * 0.5;
            const double am = mag(tri);
            sf = sf + tri;
            if (am > 0.0 && std::isfinite(am)) {
                cAcc = cAcc + (a + b) * (am / 3.0);
                sumA += am;
            }
        }
        const double mf = mag(sf);
        g.fSf[f] = sf;
        g.fMag[f] = mf;
        g.fC[f] = (sumA > 0.0 && std::isfinite(sumA)) ? r + cAcc * (1.0 / sumA) : r;
        if (!(mf > 0.0) || !std::isfinite(mf)) g.fDeg[f] = 1;
    }

    // cell -> face adjacency
    g.cfStart.assign(nC + 1, 0);
    for (int f = 0; f < nF; ++f) {
        ++g.cfStart[m.owner[f] + 1];
        if (f < nInt) ++g.cfStart[m.neighbour[f] + 1];
    }
    for (int c = 0; c < nC; ++c) g.cfStart[c + 1] += g.cfStart[c];
    g.cfFaces.assign(g.cfStart[nC], 0);
    {
        std::vector<int> pos(g.cfStart.begin(), g.cfStart.end() - 1);
        for (int f = 0; f < nF; ++f) {
            g.cfFaces[pos[m.owner[f]]++] = f;
            if (f < nInt) g.cfFaces[pos[m.neighbour[f]]++] = f;
        }
    }

    // signed cell volumes and centroids by closed-surface pyramid decomposition
    g.cC.resize(nC);
    g.cV.resize(nC);
    for (int c = 0; c < nC; ++c) {
        double v = 0.0;
        Vec3 mom{0.0, 0.0, 0.0};
        Vec3 fsum{0.0, 0.0, 0.0};
        int nfc = 0;
        for (int k = g.cfStart[c]; k < g.cfStart[c + 1]; ++k) {
            const int f = g.cfFaces[k];
            const double sgn = (m.owner[f] == c) ? 1.0 : -1.0;
            const double d = dot(g.fC[f], g.fSf[f]);
            v += sgn * d / 3.0;
            mom = mom + g.fC[f] * (sgn * d * 0.25);
            fsum = fsum + g.fC[f];
            ++nfc;
        }
        g.cV[c] = v;
        if (std::abs(v) > 1e-300 && std::isfinite(v)) g.cC[c] = mom * (1.0 / v);
        else g.cC[c] = fsum * (nfc > 0 ? 1.0 / static_cast<double>(nfc) : 0.0);
    }
    return g;
}

void sym_eigen3(double a[3][3], double ev[3])
{
    double A[3][3];
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) A[i][j] = a[i][j];
    for (int sweep = 0; sweep < 60; ++sweep) {
        const double off = std::fabs(A[0][1]) + std::fabs(A[0][2]) + std::fabs(A[1][2]);
        if (off < 1e-15) break;
        for (int p = 0; p < 2; ++p) {
            for (int q = p + 1; q < 3; ++q) {
                if (std::fabs(A[p][q]) < 1e-300) continue;
                const double th = 0.5 * std::atan2(2.0 * A[p][q], A[q][q] - A[p][p]);
                const double c = std::cos(th), s = std::sin(th);
                for (int k = 0; k < 3; ++k) {
                    const double akp = A[k][p], akq = A[k][q];
                    A[k][p] = c * akp - s * akq;
                    A[k][q] = s * akp + c * akq;
                }
                for (int k = 0; k < 3; ++k) {
                    const double apk = A[p][k], aqk = A[q][k];
                    A[p][k] = c * apk - s * aqk;
                    A[q][k] = s * apk + c * aqk;
                }
            }
        }
    }
    ev[0] = A[0][0];
    ev[1] = A[1][1];
    ev[2] = A[2][2];
}

// Aspect ratio: sqrt(lambda_max / lambda_min) of the vertex cloud of the cell,
// lambda = eigenvalues of the 3x3 covariance matrix (PCA-based, rotation invariant).
// An axis-aligned box a x b x c gives max(a,b,c)/min(a,b,c); a degenerate cell -> 1e30.
double cell_aspect_ratio(const PolyMesh& m, const MeshGeo& g, int c)
{
    std::vector<int> verts;
    verts.reserve(32);
    for (int k = g.cfStart[c]; k < g.cfStart[c + 1]; ++k) {
        const int f = g.cfFaces[k];
        for (int j = m.faceStart[f]; j < m.faceStart[f + 1]; ++j) {
            const int v = m.faceVerts[j];
            bool have = false;
            for (int u : verts) if (u == v) { have = true; break; }
            if (!have) verts.push_back(v);
        }
    }
    if (verts.size() < 4) return 1e30;
    double mean[3] = {0.0, 0.0, 0.0};
    for (int v : verts) {
        const Vec3 p = m.points[v] - g.p0;
        mean[0] += p.x; mean[1] += p.y; mean[2] += p.z;
    }
    const double inv = 1.0 / static_cast<double>(verts.size());
    for (int k = 0; k < 3; ++k) mean[k] *= inv;
    double cov[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    for (int v : verts) {
        const Vec3 p = m.points[v] - g.p0;
        const double d[3] = {p.x - mean[0], p.y - mean[1], p.z - mean[2]};
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) cov[a][b] += d[a] * d[b];
    }
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) cov[a][b] *= inv;
    double ev[3];
    sym_eigen3(cov, ev);
    double lmax = std::max(ev[0], std::max(ev[1], ev[2]));
    double lmin = std::min(ev[0], std::min(ev[1], ev[2]));
    if (!(lmax > 0.0) || !(lmin > 1e-300)) return 1e30;
    const double ar = std::sqrt(lmax / lmin);
    return std::isfinite(ar) ? ar : 1e30;
}

struct Metric {
    double minv = std::numeric_limits<double>::infinity();
    double maxv = -std::numeric_limits<double>::infinity();
    double sum = 0.0;
    long long n = 0;
    long long above = 0;
    void add(double v, double threshold)
    {
        if (!std::isfinite(v)) v = 1e30;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
        sum += v;
        ++n;
        if (v > threshold) ++above;
    }
    double mean() const { return n > 0 ? sum / static_cast<double>(n) : 0.0; }
};

struct Dsu {
    std::vector<int> p;
    explicit Dsu(int n) : p(static_cast<size_t>(n)) { for (int i = 0; i < n; ++i) p[i] = i; }
    int find(int x) { while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; } return x; }
    void unite(int a, int b) { a = find(a); b = find(b); if (a != b) p[a] = b; }
};

std::string num(double v)
{
    char b[64];
    std::snprintf(b, sizeof(b), "%.6g", v);
    return b;
}

json jnum(double v)
{
    return std::isfinite(v) ? json(v) : json(nullptr);
}

}  // namespace

// --------------------------------------------------------------- mesh reader --
PolyMesh readPolyMeshOnly(const std::string& caseDir)
{
    std::string dir = caseDir;
    while (!dir.empty() && (dir.back() == '/' || dir.back() == '\\')) dir.pop_back();
    if (dir.empty()) throw std::runtime_error("empty case directory");
    const std::filesystem::path pm = std::filesystem::path(dir) / "constant" / "polyMesh";
    std::error_code ec;
    if (!std::filesystem::is_directory(pm, ec))
        throw std::runtime_error("missing constant/polyMesh in case '" + dir + "'");

    PolyMesh m;
    m.points = read_points_file((pm / "points").string());
    m.nPoints = static_cast<int>(m.points.size());
    read_faces_file((pm / "faces").string(), m);

    const std::vector<int> own = read_labels_file((pm / "owner").string(), "owner");
    if (own.size() != static_cast<size_t>(m.nFaces))
        throw std::runtime_error((pm / "owner").string() + ": " + std::to_string(own.size()) +
                                 " entries but faces has " + std::to_string(m.nFaces));
    for (int o : own)
        if (o < 0) throw std::runtime_error((pm / "owner").string() + ": negative owner label");
    m.owner = own;

    std::vector<int> nb = read_labels_file((pm / "neighbour").string(), "neighbour");
    while (!nb.empty() && nb.back() == -1) nb.pop_back();
    for (int v : nb)
        if (v < 0) throw std::runtime_error((pm / "neighbour").string() + ": negative neighbour label");
    if (nb.size() > static_cast<size_t>(m.nFaces))
        throw std::runtime_error((pm / "neighbour").string() + ": more entries than faces");
    m.neighbour = std::move(nb);
    m.nInternalFaces = static_cast<int>(m.neighbour.size());

    read_boundary_file((pm / "boundary").string(), m);

    long long maxLabel = -1;
    for (int o : m.owner) maxLabel = std::max<long long>(maxLabel, o);
    for (int v : m.neighbour) maxLabel = std::max<long long>(maxLabel, v);
    if (maxLabel < 0) throw std::runtime_error("mesh has no cells");
    if (maxLabel > (1ll << 30)) throw std::runtime_error("cell label out of range");
    m.nCells = static_cast<int>(maxLabel + 1);
    return m;
}

// ------------------------------------------------------------------ checkmesh --
int checkMeshCase(const CheckMeshOptions& opt)
{
    const PolyMesh m = readPolyMeshOnly(opt.caseDir);
    const int nF = m.nFaces;
    const int nInt = m.nInternalFaces;
    const int nC = m.nCells;
    const int nP = m.nPoints;
    const int nB = nF - nInt;

    if (nC <= 0 || nF <= 0 || nP <= 0) throw std::runtime_error("checkmesh: empty mesh");
    if (static_cast<int>(m.owner.size()) != nF || nInt < 0 || nInt > nF ||
        static_cast<int>(m.neighbour.size()) != nInt ||
        static_cast<int>(m.faceStart.size()) != nF + 1 ||
        static_cast<int>(m.points.size()) != nP)
        throw std::runtime_error("checkmesh: inconsistent mesh arrays (owner/neighbour/faces/points)");

    std::vector<std::string> errors, warnings;
    auto err = [&](const std::string& s) { errors.push_back(s); };
    auto warn = [&](const std::string& s) { warnings.push_back(s); };

    // --- topology: face labels -----------------------------------------------
    for (int f = 0; f < nF; ++f) {
        const int s = m.faceStart[f], e = m.faceStart[f + 1];
        if (s < 0 || e < s || e > static_cast<int>(m.faceVerts.size()))
            throw std::runtime_error("checkmesh: bad faceStart range at face " + std::to_string(f));
        if (e - s < 3) throw std::runtime_error("checkmesh: face " + std::to_string(f) + " has fewer than 3 vertices");
        if (m.owner[f] < 0 || m.owner[f] >= nC)
            throw std::runtime_error("checkmesh: owner out of range at face " + std::to_string(f));
        for (int k = s; k < e; ++k) {
            const int v = m.faceVerts[k];
            if (v < 0 || v >= nP)
                throw std::runtime_error("checkmesh: vertex index out of range at face " + std::to_string(f));
        }
        if (f < nInt) {
            const int nb = m.neighbour[f];
            if (nb < 0 || nb >= nC)
                throw std::runtime_error("checkmesh: neighbour out of range at face " + std::to_string(f));
            if (nb == m.owner[f])
                err("face " + std::to_string(f) + ": owner == neighbour (" + std::to_string(nb) + ")");
            else if (nb < m.owner[f]) {
                // OpenFOAM requires owner < neighbour on internal faces (upper-triangular order)
                err("face " + std::to_string(f) + ": owner " + std::to_string(m.owner[f]) + " > neighbour " +
                    std::to_string(nb) + " (owner must be the lower cell label)");
            }
        }
    }
    // cell coverage: every cell must appear as owner or neighbour
    {
        std::vector<char> seen(static_cast<size_t>(nC), 0);
        for (int o : m.owner) seen[o] = 1;
        for (int v : m.neighbour) seen[v] = 1;
        int missing = 0, firstMissing = -1;
        for (int c = 0; c < nC; ++c) {
            if (!seen[c]) { ++missing; if (firstMissing < 0) firstMissing = c; }
        }
        if (missing > 0)
            err("cells never referenced by any face: " + std::to_string(missing) + " (first label " +
                std::to_string(firstMissing) + ")");
    }

    // --- patches ---------------------------------------------------------------
    {
        std::vector<int> facePatch(static_cast<size_t>(nF), -1);
        std::set<std::string> names;
        for (size_t pi = 0; pi < m.patches.size(); ++pi) {
            const PolyMesh::Patch& P = m.patches[pi];
            if (!names.insert(P.name).second)
                err("duplicate patch name '" + P.name + "'");
            if (P.type.empty()) warn("patch '" + P.name + "': empty type");
            const long long last = static_cast<long long>(P.startFace) + P.nFaces;
            if (P.nFaces < 0 || P.startFace < nInt || last > nF) {
                err("patch '" + P.name + "': face range [" + std::to_string(P.startFace) + ", " +
                    std::to_string(last) + ") outside boundary faces [" + std::to_string(nInt) + ", " +
                    std::to_string(nF) + ")");
                continue;
            }
            for (int f = P.startFace; f < P.startFace + P.nFaces; ++f) {
                if (facePatch[f] != -1) {
                    err("face " + std::to_string(f) + " is listed in both '" + m.patches[facePatch[f]].name +
                        "' and '" + P.name + "'");
                } else {
                    facePatch[f] = static_cast<int>(pi);
                }
            }
        }
        std::vector<int> uncovered;
        for (int f = nInt; f < nF; ++f) if (facePatch[f] == -1) uncovered.push_back(f);
        if (!uncovered.empty())
            err(std::to_string(uncovered.size()) + " boundary faces not assigned to any patch (first face " +
                std::to_string(uncovered.front()) + ")");
    }

    // --- geometry --------------------------------------------------------------
    const MeshGeo g = computeMeshGeo(m);

    double totalVol = 0.0;
    long long nNeg = 0, nZero = 0, nNonFinite = 0;
    Metric volStat;
    int firstNeg = -1;
    for (int c = 0; c < nC; ++c) {
        const double v = g.cV[c];
        totalVol += v;
        if (!std::isfinite(v)) { ++nNonFinite; continue; }
        if (v < 0.0) { ++nNeg; if (firstNeg < 0) firstNeg = c; }
        else if (v == 0.0) ++nZero;
        volStat.add(v, std::numeric_limits<double>::infinity());
    }
    if (nNeg > 0)
        err("negative cell volume in " + std::to_string(nNeg) + " cell(s) (first cell " + std::to_string(firstNeg) +
            ", V=" + num(g.cV[firstNeg]) + ")");
    if (nZero > 0) err("zero cell volume in " + std::to_string(nZero) + " cell(s)");
    if (nNonFinite > 0) err("non-finite cell volume in " + std::to_string(nNonFinite) + " cell(s)");

    // face area statistics
    Metric areaStat;
    long long nDegFace = 0;
    for (int f = 0; f < nF; ++f) {
        if (g.fDeg[f]) { ++nDegFace; continue; }
        areaStat.add(g.fMag[f], std::numeric_limits<double>::infinity());
    }
    if (nDegFace > 0) err("zero-area (degenerate) faces: " + std::to_string(nDegFace));

    // internal-face quality + normal direction
    Metric nonOrth, skew;
    long long nInvertedInternal = 0, firstInvertedInternal = -1;
    for (int f = 0; f < nInt; ++f) {
        const int o = m.owner[f], nb = m.neighbour[f];
        const Vec3 d = g.cC[nb] - g.cC[o];
        const double dm = mag(d);
        if (!g.fDeg[f] && dm > 0.0) {
            const Vec3 nHat = g.fSf[f] * (1.0 / g.fMag[f]);
            double cosv = dot(nHat, d) * (1.0 / dm);
            cosv = std::max(-1.0, std::min(1.0, cosv));
            nonOrth.add(std::acos(cosv) * 180.0 / kPi, 70.0);
            skew.add(mag(g.fC[f] - (g.cC[o] + g.cC[nb]) * 0.5) / dm, 4.0);
            if (dot(g.fSf[f], d) <= 0.0) {
                ++nInvertedInternal;
                if (firstInvertedInternal < 0) firstInvertedInternal = f;
            }
        } else {
            nonOrth.add(180.0, 70.0);
            skew.add(1e30, 4.0);
        }
    }
    if (nInvertedInternal > 0)
        err("internal faces whose normal points against owner->neighbour: " + std::to_string(nInvertedInternal) +
            " (first face " + std::to_string(firstInvertedInternal) + ")");

    // boundary-face normal direction (outward from owner)
    long long nInvertedBoundary = 0, firstInvertedBoundary = -1;
    for (int f = nInt; f < nF; ++f) {
        if (g.fDeg[f]) continue;
        const int o = m.owner[f];
        const Vec3 d = g.fC[f] - g.cC[o];
        if (dot(g.fSf[f], d) <= 0.0) {
            ++nInvertedBoundary;
            if (firstInvertedBoundary < 0) firstInvertedBoundary = f;
        }
    }
    if (nInvertedBoundary > 0)
        err("boundary faces with a normal pointing into the owner cell: " + std::to_string(nInvertedBoundary) +
            " (first face " + std::to_string(firstInvertedBoundary) + ")");

    // aspect ratio (PCA of cell vertices)
    Metric aspect;
    for (int c = 0; c < nC; ++c) aspect.add(cell_aspect_ratio(m, g, c), 1000.0);

    // duplicate faces (same unordered vertex set)
    long long nDuplicateFaces = 0;
    {
        std::map<std::vector<int>, int> seen;
        for (int f = 0; f < nF; ++f) {
            const int s = m.faceStart[f], e = m.faceStart[f + 1];
            std::vector<int> key(m.faceVerts.begin() + s, m.faceVerts.begin() + e);
            std::sort(key.begin(), key.end());
            if (!seen.emplace(std::move(key), f).second) ++nDuplicateFaces;
        }
        if (nDuplicateFaces > 0)
            err("duplicate faces: " + std::to_string(nDuplicateFaces) + " face(s) share the same vertex set");
    }

    // Edges. In a 3D hex mesh an interior edge is normally shared by 4 faces, so the
    // closed-surface test applies to the boundary face set: for a closed domain every
    // boundary edge is used by exactly two boundary faces (open = 1, non-manifold > 2).
    long long nOpenEdges = 0, nNonManifoldEdges = 0, nSelfEdges = 0;
    {
        std::unordered_map<unsigned long long, int> edgeCount;
        edgeCount.reserve(static_cast<size_t>(nB) * 2);
        for (int f = 0; f < nF; ++f) {
            const int s = m.faceStart[f], e = m.faceStart[f + 1];
            for (int k = s; k < e; ++k) {
                const int a = m.faceVerts[k];
                const int b = m.faceVerts[(k + 1 == e) ? s : k + 1];
                if (a == b) { ++nSelfEdges; continue; }
                if (f < nInt) continue;   // boundary surface only
                const unsigned long long lo = static_cast<unsigned long long>(std::min(a, b));
                const unsigned long long hi = static_cast<unsigned long long>(std::max(a, b));
                ++edgeCount[(lo << 32) | hi];
            }
        }
        for (const auto& kv : edgeCount) {
            if (kv.second == 1) ++nOpenEdges;
            else if (kv.second > 2) ++nNonManifoldEdges;
        }
        if (nSelfEdges > 0) err("faces with a repeated consecutive vertex: " + std::to_string(nSelfEdges));
        if (nOpenEdges > 0)
            warn("open boundary edges (used by only one boundary face): " + std::to_string(nOpenEdges) +
                 " - boundary is not closed; expected 0 for a single-region mesh");
        if (nNonManifoldEdges > 0)
            warn("non-manifold boundary edges (used by more than two boundary faces): " + std::to_string(nNonManifoldEdges));
    }

    // connected cell regions through internal faces
    long long nRegions = 0;
    {
        Dsu dsu(nC);
        for (int f = 0; f < nInt; ++f) dsu.unite(m.owner[f], m.neighbour[f]);
        std::set<int> roots;
        for (int c = 0; c < nC; ++c) roots.insert(dsu.find(c));
        nRegions = static_cast<long long>(roots.size());
        if (nRegions > 1)
            warn("mesh has " + std::to_string(nRegions) + " disconnected cell regions");
    }

    // empty patch consistency (2D meshes: exactly two empty faces per cell, normals parallel & opposed)
    long long nEmptyFaces = 0, nEmptyMismatch = 0;
    {
        std::vector<int> e1(static_cast<size_t>(nC), -1), e2(static_cast<size_t>(nC), -1), ec(static_cast<size_t>(nC), 0);
        Vec3 refN{0.0, 0.0, 0.0};
        bool haveRef = false;
        long long notParallel = 0;
        for (const PolyMesh::Patch& P : m.patches) {
            if (P.type != "empty") continue;
            const long long last = static_cast<long long>(P.startFace) + P.nFaces;
            if (P.startFace < nInt || last > nF || P.nFaces < 0) continue;
            for (int f = P.startFace; f < P.startFace + P.nFaces; ++f) {
                ++nEmptyFaces;
                if (g.fDeg[f]) continue;
                const Vec3 n = g.fSf[f] * (1.0 / g.fMag[f]);
                if (!haveRef) { refN = n; haveRef = true; }
                else if (std::fabs(dot(n, refN)) < 0.99) ++notParallel;
                const int c = m.owner[f];
                if (ec[c] == 0) e1[c] = f;
                else if (ec[c] == 1) e2[c] = f;
                ++ec[c];
            }
        }
        if (nEmptyFaces > 0) {
            if (notParallel > 0)
                warn("empty patches: " + std::to_string(notParallel) + " face(s) are not parallel to the first empty face");
            for (int c = 0; c < nC; ++c) {
                if (ec[c] == 0) continue;
                bool bad = (ec[c] != 2);
                if (!bad) {
                    const Vec3 n1 = g.fSf[e1[c]] * (1.0 / std::max(g.fMag[e1[c]], 1e-300));
                    const Vec3 n2 = g.fSf[e2[c]] * (1.0 / std::max(g.fMag[e2[c]], 1e-300));
                    bad = (dot(n1, n2) >= 0.0);
                }
                if (bad) ++nEmptyMismatch;
            }
            if (nEmptyMismatch > 0)
                warn("empty patches: " + std::to_string(nEmptyMismatch) +
                     " cell(s) do not have exactly two opposed empty faces (2D empty direction inconsistent)");
        }
    }

    // cyclic patch pairing
    {
        std::map<std::string, const PolyMesh::Patch*> byName;
        for (const PolyMesh::Patch& P : m.patches) byName[P.name] = &P;
        std::set<std::string> reported;
        for (const PolyMesh::Patch& P : m.patches) {
            if (P.type != "cyclic" && P.type != "cyclicAMI") continue;
            if (P.neighbourPatch.empty()) {
                warn("cyclic patch '" + P.name + "' has no neighbourPatch entry");
                continue;
            }
            const auto it = byName.find(P.neighbourPatch);
            if (it == byName.end()) {
                warn("cyclic patch '" + P.name + "': neighbourPatch '" + P.neighbourPatch + "' not found");
                continue;
            }
            if (it->second->nFaces != P.nFaces && reported.insert(P.name + "/" + P.neighbourPatch).second)
                warn("cyclic patches '" + P.name + "' (" + std::to_string(P.nFaces) + " faces) and '" +
                     P.neighbourPatch + "' (" + std::to_string(it->second->nFaces) + " faces) differ in size");
        }
    }

    // --- report -----------------------------------------------------------------
    const bool ok = errors.empty();
    std::ostream& os = std::cout;
    os << "checkMesh: case " << opt.caseDir << "\n";
    os << "  points            " << nP << "\n";
    os << "  faces             " << nF << " (internal " << nInt << ", boundary " << nB << ")\n";
    os << "  cells             " << nC << "\n";
    os << "  boundingBox       (" << num(g.bbMin.x) << " " << num(g.bbMin.y) << " " << num(g.bbMin.z) << ") .. ("
       << num(g.bbMax.x) << " " << num(g.bbMax.y) << " " << num(g.bbMax.z) << ")\n";
    os << "  totalVolume       " << num(totalVol) << "\n";
    os << "  cellVolume        min " << num(volStat.minv) << " max " << num(volStat.maxv) << " negative " << nNeg
       << " zero " << nZero << " nonFinite " << nNonFinite << "\n";
    os << "  faceArea          min " << num(areaStat.minv) << " max " << num(areaStat.maxv) << " degenerate "
       << nDegFace << "\n";
    os << "  nonOrthogonality  max " << num(nonOrth.maxv) << " deg mean " << num(nonOrth.mean()) << " deg (>70: "
       << nonOrth.above << ")\n";
    os << "  skewness          max " << num(skew.maxv) << " mean " << num(skew.mean()) << " (>4: " << skew.above
       << ")   |Cf-midpoint(Cown,Cnei)|/|d|\n";
    os << "  aspectRatio       max " << num(aspect.maxv) << " mean " << num(aspect.mean()) << " (>1000: "
       << aspect.above << ")   PCA sqrt(lmax/lmin)\n";
    os << "  boundaryEdges     open " << nOpenEdges << " nonManifold " << nNonManifoldEdges << " selfEdges "
       << nSelfEdges << "\n";
    os << "  duplicateFaces    " << nDuplicateFaces << "\n";
    os << "  regions           " << nRegions << "\n";
    os << "  emptyFaces        " << nEmptyFaces << " inconsistentCells " << nEmptyMismatch << "\n";
    os << "  invertedFaces     internal " << nInvertedInternal << " boundary " << nInvertedBoundary << "\n";
    os << "  patches           " << m.patches.size() << "\n";
    for (const PolyMesh::Patch& P : m.patches) {
        os << "    " << std::left << std::setw(20) << P.name << std::setw(14) << P.type << " nFaces " << std::setw(8)
           << P.nFaces << " startFace " << P.startFace;
        if (!P.neighbourPatch.empty()) os << " neighbourPatch " << P.neighbourPatch;
        os << "\n";
    }
    os << std::right;
    if (!warnings.empty()) {
        os << "  WARNING (" << warnings.size() << "):\n";
        for (const std::string& w : warnings) os << "    WARNING: " << w << "\n";
    }
    if (!errors.empty()) {
        os << "  FAIL (" << errors.size() << "):\n";
        for (const std::string& e : errors) os << "    FAIL: " << e << "\n";
    }
    os << "checkMesh RESULT: " << (ok ? "OK" : "FAIL") << " (" << errors.size() << " errors, " << warnings.size()
       << " warnings)\n";

    if (!opt.jsonOut.empty()) {
        json j;
        j["case"] = opt.caseDir;
        j["ok"] = ok;
        j["nCells"] = nC;
        j["nFaces"] = nF;
        j["nInternalFaces"] = nInt;
        j["nBoundaryFaces"] = nB;
        j["nPoints"] = nP;
        j["boundingBox"] = {{"min", {jnum(g.bbMin.x), jnum(g.bbMin.y), jnum(g.bbMin.z)}},
                            {"max", {jnum(g.bbMax.x), jnum(g.bbMax.y), jnum(g.bbMax.z)}}};
        j["totalVolume"] = jnum(totalVol);
        j["cellVolume"] = {{"min", jnum(volStat.minv)}, {"max", jnum(volStat.maxv)}, {"negative", nNeg},
                           {"zero", nZero}, {"nonFinite", nNonFinite}};
        j["faceArea"] = {{"min", jnum(areaStat.minv)}, {"max", jnum(areaStat.maxv)}, {"degenerate", nDegFace}};
        j["nonOrthogonality"] = {{"max", jnum(nonOrth.maxv)}, {"mean", jnum(nonOrth.mean())}, {"nAbove70", nonOrth.above}};
        j["skewness"] = {{"max", jnum(skew.maxv)}, {"mean", jnum(skew.mean())}, {"nAbove4", skew.above},
                         {"definition", "|Cf - 0.5*(Cown+Cnei)| / |Cnei-Cown| (internal faces)"}};
        j["aspectRatio"] = {{"max", jnum(aspect.maxv)}, {"mean", jnum(aspect.mean())}, {"nAbove1000", aspect.above},
                            {"definition", "sqrt(lambda_max/lambda_min) of the cell vertex covariance (PCA)"}};
        j["edges"] = {{"open", nOpenEdges}, {"nonManifold", nNonManifoldEdges}, {"selfEdges", nSelfEdges}};
        j["duplicateFaces"] = nDuplicateFaces;
        j["regions"] = nRegions;
        j["emptyFaces"] = nEmptyFaces;
        j["emptyInconsistentCells"] = nEmptyMismatch;
        j["invertedFaces"] = {{"internal", nInvertedInternal}, {"boundary", nInvertedBoundary}};
        json patches = json::array();
        for (const PolyMesh::Patch& P : m.patches) {
            json pj;
            pj["name"] = P.name;
            pj["type"] = P.type;
            pj["nFaces"] = P.nFaces;
            pj["startFace"] = P.startFace;
            if (!P.neighbourPatch.empty()) pj["neighbourPatch"] = P.neighbourPatch;
            patches.push_back(std::move(pj));
        }
        j["patches"] = std::move(patches);
        j["warnings"] = warnings;
        j["errors"] = errors;

        const std::filesystem::path outPath = opt.jsonOut;
        if (!outPath.parent_path().empty()) {
            std::error_code ec;
            std::filesystem::create_directories(outPath.parent_path(), ec);
        }
        std::ofstream out(outPath, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot write JSON '" + opt.jsonOut + "'");
        out << j.dump(2) << "\n";
        out.flush();
        if (!out) throw std::runtime_error("failed writing JSON '" + opt.jsonOut + "'");
    }
    return ok ? 0 : 1;
}

// ------------------------------------------------------------------ blockmesh --
namespace {

struct BlockDef {
    std::array<int, 8> v{};
    std::array<int, 3> n{};
    std::array<double, 3> g{1.0, 1.0, 1.0};
};

struct PatchDef {
    std::string name;
    std::string type;
    std::vector<std::array<int, 4>> faces;
};

struct DictSpec {
    std::vector<Vec3> vertices;
    std::vector<BlockDef> blocks;
    std::vector<PatchDef> patches;
    std::string defaultName = "defaultFaces";
    std::string defaultType = "empty";
    double scale = 1.0;
    bool hasEdges = false;
    bool hasMergePatchPairs = false;
};

void skipValue(TokenStream& ts)
{
    if (ts.peekPunct('{')) { ts.pop("{"); ts.skipGroup('{'); }
    else if (ts.peekPunct('(')) { ts.pop("("); ts.skipGroup('('); }
    else if (ts.peekPunct('[')) { ts.pop("["); ts.skipGroup('['); }
    else {
        while (!ts.eof() && !ts.peekPunct(';')) ts.pop("value");
    }
    ts.acceptPunct(';');
}

DictSpec parse_block_dict(const std::string& text, const std::string& path)
{
    TokenStream ts(text);
    DictSpec spec;
    while (!ts.eof()) {
        if (ts.acceptPunct(';')) continue;
        const std::string key = ts.word("blockMeshDict keyword");
        if (!key.empty() && (key[0] == '#' || key[0] == '$'))
            throw std::runtime_error(path + ": directive '" + key + "' is not supported");
        if (key == "FoamFile") {
            ts.expectPunct('{', "after FoamFile");
            ts.skipGroup('{');
            ts.acceptPunct(';');
        } else if (key == "vertices") {
            ts.expectPunct('(', "before vertices");
            spec.vertices.clear();
            while (!ts.peekPunct(')')) {
                if (ts.eof()) throw std::runtime_error(path + ": unterminated vertices list");
                ts.expectPunct('(', "before vertex");
                Vec3 p;
                p.x = ts.number("vertex x");
                p.y = ts.number("vertex y");
                p.z = ts.number("vertex z");
                ts.expectPunct(')', "after vertex");
                spec.vertices.push_back(p);
            }
            ts.pop(")");
            ts.acceptPunct(';');
        } else if (key == "blocks") {
            ts.expectPunct('(', "before blocks");
            spec.blocks.clear();
            while (!ts.peekPunct(')')) {
                if (ts.eof()) throw std::runtime_error(path + ": unterminated blocks list");
                const std::string kind = ts.word("block kind");
                if (kind != "hex")
                    throw std::runtime_error(path + ": block kind '" + kind + "' is not supported (only hex)");
                BlockDef b;
                ts.expectPunct('(', "before block vertices");
                for (int k = 0; k < 8; ++k) {
                    const long long v = ts.integer("block vertex index");
                    if (v < 0 || v > (1ll << 30))
                        throw std::runtime_error(path + ": block vertex index out of range");
                    b.v[k] = static_cast<int>(v);
                }
                ts.expectPunct(')', "after block vertices");
                ts.expectPunct('(', "before block cell counts");
                for (int k = 0; k < 3; ++k) {
                    const long long n = ts.integer("block cell count");
                    if (n < 1 || n > 100000000LL)
                        throw std::runtime_error(path + ": block cell count must be >= 1");
                    b.n[k] = static_cast<int>(n);
                }
                ts.expectPunct(')', "after block cell counts");
                b.g = {1.0, 1.0, 1.0};
                if (ts.peekWord("simpleGrading")) {
                    ts.pop("simpleGrading");
                    ts.expectPunct('(', "before simpleGrading");
                    for (int k = 0; k < 3; ++k) {
                        if (ts.peekPunct('('))
                            throw std::runtime_error(
                                path + ": multi-segment simpleGrading is not supported (one expansion ratio per direction)");
                        const double gr = ts.number("simpleGrading ratio");
                        if (!(gr > 0.0)) throw std::runtime_error(path + ": simpleGrading ratio must be > 0");
                        b.g[k] = gr;
                    }
                    ts.expectPunct(')', "after simpleGrading");
                } else if (ts.peekWord("edgeGrading")) {
                    throw std::runtime_error(path + ": edgeGrading is not supported");
                }
                spec.blocks.push_back(b);
            }
            ts.pop(")");
            ts.acceptPunct(';');
        } else if (key == "edges") {
            ts.expectPunct('(', "before edges");
            if (!ts.peekPunct(')')) {
                spec.hasEdges = true;
                ts.skipGroup('(');
            } else {
                ts.pop(")");
            }
            ts.acceptPunct(';');
        } else if (key == "boundary") {
            ts.expectPunct('(', "before boundary");
            spec.patches.clear();
            while (!ts.peekPunct(')')) {
                if (ts.eof()) throw std::runtime_error(path + ": unterminated boundary list");
                PatchDef pd;
                pd.name = ts.word("patch name");
                ts.expectPunct('{', "after patch name '" + pd.name + "'");
                bool hasType = false;
                while (!ts.peekPunct('}')) {
                    if (ts.eof()) throw std::runtime_error(path + ": unterminated patch '" + pd.name + "'");
                    if (ts.acceptPunct(';')) continue;
                    const std::string k = ts.word("patch entry");
                    if (k == "type") {
                        pd.type = ts.word("type of patch '" + pd.name + "'");
                        ts.expectPunct(';', "after patch type");
                        hasType = true;
                    } else if (k == "faces") {
                        ts.expectPunct('(', "before faces of patch '" + pd.name + "'");
                        while (!ts.peekPunct(')')) {
                            if (ts.eof()) throw std::runtime_error(path + ": unterminated faces of patch '" + pd.name + "'");
                            ts.expectPunct('(', "before patch face");
                            std::array<int, 4> f{};
                            for (int q = 0; q < 4; ++q) {
                                const long long v = ts.integer("patch face vertex index");
                                if (v < 0 || v > (1ll << 30))
                                    throw std::runtime_error(path + ": patch face vertex index out of range");
                                f[q] = static_cast<int>(v);
                            }
                            ts.expectPunct(')', "after patch face");
                            pd.faces.push_back(f);
                        }
                        ts.pop(")");
                        ts.acceptPunct(';');
                    } else {
                        skipValue(ts);
                    }
                }
                ts.pop("}");
                ts.acceptPunct(';');
                if (!hasType) throw std::runtime_error(path + ": patch '" + pd.name + "' has no type");
                if (pd.name.empty()) throw std::runtime_error(path + ": empty patch name");
                spec.patches.push_back(std::move(pd));
            }
            ts.pop(")");
            ts.acceptPunct(';');
        } else if (key == "defaultPatch") {
            ts.expectPunct('{', "after defaultPatch");
            while (!ts.peekPunct('}')) {
                if (ts.eof()) throw std::runtime_error(path + ": unterminated defaultPatch");
                if (ts.acceptPunct(';')) continue;
                const std::string k = ts.word("defaultPatch entry");
                if (k == "name") { spec.defaultName = ts.word("defaultPatch name"); ts.expectPunct(';', "after defaultPatch name"); }
                else if (k == "type") { spec.defaultType = ts.word("defaultPatch type"); ts.expectPunct(';', "after defaultPatch type"); }
                else skipValue(ts);
            }
            ts.pop("}");
            ts.acceptPunct(';');
        } else if (key == "mergePatchPairs") {
            ts.expectPunct('(', "before mergePatchPairs");
            if (!ts.peekPunct(')')) {
                spec.hasMergePatchPairs = true;
                ts.skipGroup('(');
            } else {
                ts.pop(")");
            }
            ts.acceptPunct(';');
        } else if (key == "scale" || key == "convertToMeters") {
            const double s = ts.number("scale");
            if (!(s > 0.0)) throw std::runtime_error(path + ": scale must be > 0");
            spec.scale *= s;
            ts.expectPunct(';', "after scale");
        } else {
            skipValue(ts);
        }
    }
    return spec;
}

std::vector<double> grading_fractions(int n, double g)
{
    std::vector<double> f(static_cast<size_t>(n) + 1, 0.0);
    if (n <= 1) { f[static_cast<size_t>(n)] = 1.0; return f; }
    if (g == 1.0) {
        for (int k = 1; k <= n; ++k) f[static_cast<size_t>(k)] = static_cast<double>(k) / static_cast<double>(n);
        return f;
    }
    // simpleGrading positive ratio: last cell width / first cell width = g, geometric progression
    const double r = std::pow(g, 1.0 / static_cast<double>(n - 1));
    double total = 0.0, w = 1.0;
    for (int k = 0; k < n; ++k) { total += w; w *= r; }
    double acc = 0.0;
    w = 1.0;
    for (int k = 0; k < n; ++k) {
        acc += w / total;
        f[static_cast<size_t>(k) + 1] = acc;
        w *= r;
    }
    f[static_cast<size_t>(n)] = 1.0;
    return f;
}

// Block-local side of a 4-vertex hex face. Side order: 0=xmin 1=xmax 2=ymin 3=ymax 4=zmin 5=zmax.
// Returns -1 when the face does not match any of the six block faces.
int block_face_side(const std::array<int, 4>& face, const std::array<int, 8>& bv)
{
    static const std::array<std::array<int, 4>, 6> kSides = {{
        {{0, 3, 4, 7}}, {{1, 2, 5, 6}}, {{0, 1, 4, 5}}, {{2, 3, 6, 7}}, {{0, 1, 2, 3}}, {{4, 5, 6, 7}},
    }};
    std::array<int, 4> local{};
    for (int k = 0; k < 4; ++k) {
        int loc = -1;
        for (int j = 0; j < 8; ++j) if (bv[j] == face[k]) { loc = j; break; }
        if (loc < 0) return -1;
        local[k] = loc;
    }
    std::sort(local.begin(), local.end());
    for (int s = 0; s < 6; ++s) {
        std::array<int, 4> ref = kSides[s];
        std::sort(ref.begin(), ref.end());
        if (local == ref) return s;
    }
    return -1;
}

void write_polymesh(const std::filesystem::path& dir, const PolyMesh& m)
{
    std::filesystem::create_directories(dir);
    auto hdr = [](std::ofstream& f, const char* cls, const char* obj) {
        f << "FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       " << cls
          << ";\n    location    \"constant/polyMesh\";\n    object      " << obj << ";\n}\n\n";
    };
    {
        std::ofstream f(dir / "points", std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("cannot write " + (dir / "points").string());
        hdr(f, "vectorField", "points");
        f << std::setprecision(15);
        f << m.points.size() << "\n(\n";
        for (const Vec3& p : m.points) f << '(' << p.x << ' ' << p.y << ' ' << p.z << ")\n";
        f << ")\n";
    }
    {
        std::ofstream f(dir / "faces", std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("cannot write " + (dir / "faces").string());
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
        std::ofstream f(dir / "owner", std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("cannot write " + (dir / "owner").string());
        hdr(f, "labelList", "owner");
        f << m.nFaces << "\n(\n";
        for (int i = 0; i < m.nFaces; ++i) f << m.owner[i] << '\n';
        f << ")\n";
    }
    {
        std::ofstream f(dir / "neighbour", std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("cannot write " + (dir / "neighbour").string());
        hdr(f, "labelList", "neighbour");
        f << m.nInternalFaces << "\n(\n";
        for (int i = 0; i < m.nInternalFaces; ++i) f << m.neighbour[i] << '\n';
        f << ")\n";
    }
    {
        std::ofstream f(dir / "boundary", std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("cannot write " + (dir / "boundary").string());
        hdr(f, "polyBoundaryMesh", "boundary");
        f << m.patches.size() << "\n(\n";
        for (const PolyMesh::Patch& P : m.patches) {
            f << "    " << P.name << "\n    {\n        type            " << P.type
              << ";\n        nFaces          " << P.nFaces << ";\n        startFace       " << P.startFace
              << ";\n    }\n";
        }
        f << ")\n";
    }
}

}  // namespace

int blockMeshCase(const std::string& dictFile, const std::string& outCase)
{
    const DictSpec spec = parse_block_dict(slurp(dictFile), dictFile);

    if (spec.blocks.empty()) throw std::runtime_error(dictFile + ": no blocks defined");
    if (spec.blocks.size() != 1)
        throw std::runtime_error(dictFile + ": only a single hex block is supported (got " +
                                 std::to_string(spec.blocks.size()) + " blocks)");
    const BlockDef& b = spec.blocks[0];
    for (int k = 0; k < 8; ++k) {
        if (b.v[k] < 0 || b.v[k] >= static_cast<int>(spec.vertices.size()))
            throw std::runtime_error(dictFile + ": block vertex " + std::to_string(k) + " references " +
                                     std::to_string(b.v[k]) + " outside the vertices list");
    }

    // patch side assignment
    std::vector<int> sidePatch(6, -1);
    for (size_t p = 0; p < spec.patches.size(); ++p) {
        for (const auto& face : spec.patches[p].faces) {
            const int side = block_face_side(face, b.v);
            if (side < 0)
                throw std::runtime_error(dictFile + ": patch '" + spec.patches[p].name +
                                         "' has a face that does not match any face of the block");
            if (sidePatch[side] != -1)
                throw std::runtime_error(dictFile + ": a block face is assigned to both '" +
                                         spec.patches[sidePatch[side]].name + "' and '" + spec.patches[p].name + "'");
            sidePatch[side] = static_cast<int>(p);
        }
    }
    const int defaultSlot = static_cast<int>(spec.patches.size());

    const int NX = b.n[0], NY = b.n[1], NZ = b.n[2];
    const long long nCellsLL = static_cast<long long>(NX) * NY * NZ;
    if (nCellsLL > 500000000LL) throw std::runtime_error(dictFile + ": too many cells requested");
    const int nCells = static_cast<int>(nCellsLL);

    const std::vector<double> fx = grading_fractions(NX, b.g[0]);
    const std::vector<double> fy = grading_fractions(NY, b.g[1]);
    const std::vector<double> fz = grading_fractions(NZ, b.g[2]);

    Vec3 corner[8];
    for (int k = 0; k < 8; ++k) {
        const Vec3& p = spec.vertices[b.v[k]];
        corner[k] = p * spec.scale;
    }
    auto trilinear = [&](double u, double v, double w) -> Vec3 {
        auto bilinear = [&](const Vec3& c0, const Vec3& c1, const Vec3& c2, const Vec3& c3) {
            return c0 * ((1.0 - u) * (1.0 - v)) + c1 * (u * (1.0 - v)) + c2 * (u * v) + c3 * ((1.0 - u) * v);
        };
        const Vec3 lo = bilinear(corner[0], corner[1], corner[2], corner[3]);
        const Vec3 hi = bilinear(corner[4], corner[5], corner[6], corner[7]);
        return lo * (1.0 - w) + hi * w;
    };

    auto node = [&](int i, int j, int k) {
        return i + (NX + 1) * (j + (NY + 1) * k);
    };
    std::vector<Vec3> points(static_cast<size_t>(NX + 1) * (NY + 1) * (NZ + 1));
    for (int k = 0; k <= NZ; ++k)
        for (int j = 0; j <= NY; ++j)
            for (int i = 0; i <= NX; ++i)
                points[static_cast<size_t>(node(i, j, k))] =
                    trilinear(fx[static_cast<size_t>(i)], fy[static_cast<size_t>(j)], fz[static_cast<size_t>(k)]);

    struct Face4 { int own; std::array<int, 4> v; };
    struct IFace { int own, nei; std::array<int, 4> v; };
    std::vector<IFace> internal;
    internal.reserve(static_cast<size_t>(nCells) * 3);
    std::array<std::vector<Face4>, 6> sideFaces;

    for (int k = 0; k < NZ; ++k) {
        for (int j = 0; j < NY; ++j) {
            for (int i = 0; i < NX; ++i) {
                const int c = i + NX * (j + NY * k);
                // x-min -x normal: (0 4 7 3) pattern
                if (i == 0)
                    sideFaces[0].push_back(Face4{c, {node(i, j, k), node(i, j, k + 1), node(i, j + 1, k + 1),
                                                     node(i, j + 1, k)}});
                // x-max +x normal: (1 2 6 5) pattern
                {
                    const std::array<int, 4> f = {node(i + 1, j, k), node(i + 1, j + 1, k),
                                                  node(i + 1, j + 1, k + 1), node(i + 1, j, k + 1)};
                    if (i == NX - 1) sideFaces[1].push_back(Face4{c, f});
                    else internal.push_back(IFace{c, c + 1, f});
                }
                // y-min -y normal: (0 1 5 4) pattern
                if (j == 0)
                    sideFaces[2].push_back(Face4{c, {node(i, j, k), node(i + 1, j, k), node(i + 1, j, k + 1),
                                                     node(i, j, k + 1)}});
                // y-max +y normal: (3 7 6 2) pattern
                {
                    const std::array<int, 4> f = {node(i, j + 1, k), node(i, j + 1, k + 1),
                                                  node(i + 1, j + 1, k + 1), node(i + 1, j + 1, k)};
                    if (j == NY - 1) sideFaces[3].push_back(Face4{c, f});
                    else internal.push_back(IFace{c, c + NX, f});
                }
                // z-min -z normal: (0 3 2 1) pattern
                if (k == 0)
                    sideFaces[4].push_back(Face4{c, {node(i, j, k), node(i, j + 1, k), node(i + 1, j + 1, k),
                                                     node(i + 1, j, k)}});
                // z-max +z normal: (4 5 6 7) pattern
                {
                    const std::array<int, 4> f = {node(i, j, k + 1), node(i + 1, j, k + 1),
                                                  node(i + 1, j + 1, k + 1), node(i, j + 1, k + 1)};
                    if (k == NZ - 1) sideFaces[5].push_back(Face4{c, f});
                    else internal.push_back(IFace{c, c + NX * NY, f});
                }
            }
        }
    }

    std::sort(internal.begin(), internal.end(), [](const IFace& a, const IFace& b) {
        if (a.own != b.own) return a.own < b.own;
        return a.nei < b.nei;
    });

    // group sides by patch slot; dict patch order first, default patch last
    struct OutPatch {
        std::string name, type;
        std::vector<Face4> faces;
    };
    std::vector<OutPatch> outPatches;
    std::vector<int> slotToOut(static_cast<size_t>(defaultSlot) + 1, -1);
    for (int p = 0; p < defaultSlot; ++p) {
        OutPatch op;
        op.name = spec.patches[static_cast<size_t>(p)].name;
        op.type = spec.patches[static_cast<size_t>(p)].type;
        std::vector<int> sides;
        for (int s = 0; s < 6; ++s) if (sidePatch[static_cast<size_t>(s)] == p) sides.push_back(s);
        for (int s : sides) op.faces.insert(op.faces.end(), sideFaces[static_cast<size_t>(s)].begin(),
                                            sideFaces[static_cast<size_t>(s)].end());
        if (op.faces.empty()) continue;
        std::sort(op.faces.begin(), op.faces.end(), [](const Face4& a, const Face4& c) { return a.own < c.own; });
        slotToOut[static_cast<size_t>(p)] = static_cast<int>(outPatches.size());
        outPatches.push_back(std::move(op));
    }
    {
        OutPatch op;
        op.name = spec.defaultName;
        op.type = spec.defaultType;
        for (int s = 0; s < 6; ++s) {
            if (sidePatch[static_cast<size_t>(s)] == -1)
                op.faces.insert(op.faces.end(), sideFaces[static_cast<size_t>(s)].begin(),
                                sideFaces[static_cast<size_t>(s)].end());
        }
        if (!op.faces.empty()) {
            std::sort(op.faces.begin(), op.faces.end(), [](const Face4& a, const Face4& c) { return a.own < c.own; });
            slotToOut[static_cast<size_t>(defaultSlot)] = static_cast<int>(outPatches.size());
            std::cout << "blockmesh: note: " << op.faces.size() << " unassigned boundary face(s) go to defaultPatch '"
                      << op.name << "' (type " << op.type << ")\n";
            outPatches.push_back(std::move(op));
        }
    }
    if (spec.hasEdges) std::cout << "blockmesh: note: edges block ignored (straight edges only)\n";
    if (spec.hasMergePatchPairs) std::cout << "blockmesh: note: mergePatchPairs ignored (single block)\n";

    PolyMesh m;
    m.nPoints = static_cast<int>(points.size());
    m.points = std::move(points);
    m.nInternalFaces = static_cast<int>(internal.size());
    long long nBnd = 0;
    for (const OutPatch& op : outPatches) nBnd += static_cast<long long>(op.faces.size());
    const long long nFacesLL = static_cast<long long>(m.nInternalFaces) + nBnd;
    if (nFacesLL > 2000000000LL) throw std::runtime_error(dictFile + ": too many faces");
    m.nFaces = static_cast<int>(nFacesLL);
    m.nCells = nCells;
    m.faceStart.reserve(static_cast<size_t>(m.nFaces) + 1);
    m.faceStart.push_back(0);
    m.faceVerts.reserve(static_cast<size_t>(m.nFaces) * 4);
    m.owner.reserve(static_cast<size_t>(m.nFaces));
    m.neighbour.reserve(internal.size());

    for (const IFace& f : internal) {
        for (int v : f.v) m.faceVerts.push_back(v);
        m.faceStart.push_back(static_cast<int>(m.faceVerts.size()));
        m.owner.push_back(f.own);
        m.neighbour.push_back(f.nei);
    }
    int startFace = m.nInternalFaces;
    for (OutPatch& op : outPatches) {
        PolyMesh::Patch P;
        P.name = op.name;
        P.type = op.type;
        P.startFace = startFace;
        P.nFaces = static_cast<int>(op.faces.size());
        for (const Face4& f : op.faces) {
            for (int v : f.v) m.faceVerts.push_back(v);
            m.faceStart.push_back(static_cast<int>(m.faceVerts.size()));
            m.owner.push_back(f.own);
        }
        startFace += P.nFaces;
        m.patches.push_back(std::move(P));
    }

    const std::filesystem::path pm = std::filesystem::path(outCase) / "constant" / "polyMesh";
    write_polymesh(pm, m);

    std::cout << "blockmesh: block hex (" << NX << " " << NY << " " << NZ << "), grading (" << num(b.g[0]) << " "
              << num(b.g[1]) << " " << num(b.g[2]) << ")\n";
    std::cout << "blockmesh: cells " << nCells << ", points " << m.nPoints << ", faces " << m.nFaces
              << " (internal " << m.nInternalFaces << ", boundary " << nBnd << ")\n";
    std::cout << "blockmesh: patches:";
    for (const PolyMesh::Patch& P : m.patches)
        std::cout << " " << P.name << "(" << P.type << "," << P.nFaces << ")";
    std::cout << "\n";
    std::cout << "blockmesh: wrote " << pm.string() << "\n";
    return 0;
}

}  // namespace fvmcfd
