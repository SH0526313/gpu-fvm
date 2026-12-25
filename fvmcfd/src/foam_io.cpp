// fvmcfd - OpenFOAM case reader: ASCII polyMesh, volFields, system/constant dicts
// language: C++17; host build (MSVC / GCC), no third-party dependencies
#include <functional>
#include "fvmcfd/foam_io.hpp"
#include "fvmcfd/vof_io.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <regex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <unordered_map>
#include <array>
#include <vector>

namespace fvmcfd {
namespace {

[[noreturn]] void fail(const std::string& ctx, const std::string& msg)
{
    throw std::runtime_error("fvmcfd foam_io: " + ctx + ": " + msg);
}

bool file_exists(const std::string& p)
{
    std::error_code ec;
    return std::filesystem::is_regular_file(p, ec);
}

bool read_file(const std::string& path, std::string& out)
{
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    f.seekg(0, std::ios::end);
    const std::streamoff sz = f.tellg();
    f.seekg(0, std::ios::beg);
    if (sz < 0) return false;
    out.resize(static_cast<size_t>(sz));
    if (sz > 0) f.read(&out[0], sz);
    if (!f && !f.eof()) fail(path, "read error");
    return true;
}

// ---------------------------------------------------------------------------
// Lexer: comments stripped, words / quoted strings / punctuation tokens.
// '(' is absorbed into a word when the word starts with a letter or '_'
// (so dictionary keys like grad(U) / div(phi,U) stay single tokens), and is
// a standalone token otherwise (so "4(0 1 2 3)" tokenizes as 4, (, ...
// ---------------------------------------------------------------------------

inline bool is_punct(char c)
{
    return c == '{' || c == '}' || c == '(' || c == ')' || c == '[' || c == ']' || c == ';';
}

struct Token {
    enum Kind { Word, String, Punct, End } kind = End;
    char punct = 0;
    std::string_view text;
    size_t begin = 0;
    size_t end = 0;
};

class Lexer {
public:
    Lexer(const std::string& src, const std::string& ctx) : src_(&src), ctx_(&ctx) {}

    size_t pos() const { return pos_; }
    void seek(size_t p) { pos_ = p; }

    Token next()
    {
        skip();
        Token t;
        t.begin = pos_;
        const std::string& s = *src_;
        const size_t n = s.size();
        if (pos_ >= n) {
            t.kind = Token::End;
            t.end = pos_;
            return t;
        }
        const char c = s[pos_];
        if (c == '"' || c == '\'') {
            const char q = c;
            size_t e = pos_ + 1;
            while (e < n && s[e] != q) {
                if (s[e] == '\\' && e + 1 < n) e += 2;
                else ++e;
            }
            if (e >= n) fail(*ctx_, "unterminated quoted string");
            t.kind = Token::String;
            t.text = std::string_view(s.data() + pos_ + 1, e - pos_ - 1);
            pos_ = e + 1;
            t.end = pos_;
            return t;
        }
        if (is_punct(c)) {
            t.kind = Token::Punct;
            t.punct = c;
            t.text = std::string_view(s.data() + pos_, 1);
            ++pos_;
            t.end = pos_;
            return t;
        }
        const size_t b = pos_;
        const bool alpha_start = (std::isalpha(static_cast<unsigned char>(c)) != 0) || c == '_';
        while (pos_ < n) {
            const char d = s[pos_];
            if (std::isspace(static_cast<unsigned char>(d)) || is_punct(d) || d == '"' || d == '\'') {
                if (d == '(' && alpha_start) {
                    int depth = 0;
                    while (pos_ < n) {
                        const char e = s[pos_];
                        if (e == '(') ++depth;
                        else if (e == ')') {
                            --depth;
                            if (depth == 0) { ++pos_; break; }
                        }
                        ++pos_;
                    }
                    if (depth != 0) fail(*ctx_, "unbalanced parentheses in word");
                    continue;
                }
                break;
            }
            ++pos_;
        }
        t.kind = Token::Word;
        t.text = std::string_view(s.data() + b, pos_ - b);
        t.end = pos_;
        return t;
    }

private:
    void skip()
    {
        const std::string& s = *src_;
        const size_t n = s.size();
        for (;;) {
            while (pos_ < n && std::isspace(static_cast<unsigned char>(s[pos_]))) ++pos_;
            if (pos_ + 1 < n && s[pos_] == '/' && s[pos_ + 1] == '/') {
                pos_ += 2;
                while (pos_ < n && s[pos_] != '\n') ++pos_;
                continue;
            }
            if (pos_ + 1 < n && s[pos_] == '/' && s[pos_ + 1] == '*') {
                const size_t e = s.find("*/", pos_ + 2);
                if (e == std::string::npos) fail(*ctx_, "unterminated /* comment");
                pos_ = e + 2;
                continue;
            }
            break;
        }
    }

    const std::string* src_;
    const std::string* ctx_;
    size_t pos_ = 0;
};

// ---------------------------------------------------------------------------
// Number / token helpers
// ---------------------------------------------------------------------------

bool to_double(std::string_view sv, double& v)
{
    if (sv.empty()) return false;
    const char* b = sv.data();
    const char* e = b + sv.size();
    const auto r = std::from_chars(b, e, v);
    if (r.ec == std::errc() && r.ptr == e) return true;
    std::string tmp(sv);  // fallback: leading '+', Fortran-ish forms
    char* endp = nullptr;
    const double d = std::strtod(tmp.c_str(), &endp);
    if (endp != tmp.c_str() && endp == tmp.c_str() + tmp.size()) {
        v = d;
        return true;
    }
    return false;
}

bool to_int(std::string_view sv, long long& v)
{
    if (sv.empty()) return false;
    const auto r = std::from_chars(sv.data(), sv.data() + sv.size(), v);
    return r.ec == std::errc() && r.ptr == sv.data() + sv.size();
}

long long expect_int(Lexer& lx, const std::string& ctx, const char* what)
{
    const Token t = lx.next();
    long long v = 0;
    if (!to_int(t.text, v))
        fail(ctx, std::string("expected integer for ") + what + ", got '" + std::string(t.text) + "'");
    return v;
}

double expect_double(Lexer& lx, const std::string& ctx, const char* what)
{
    const Token t = lx.next();
    double v = 0.0;
    if (!to_double(t.text, v))
        fail(ctx, std::string("expected number for ") + what + ", got '" + std::string(t.text) + "'");
    return v;
}

void expect_char(Lexer& lx, const std::string& ctx, char c, const char* what)
{
    const Token t = lx.next();
    if (!(t.kind == Token::Punct && t.punct == c))
        fail(ctx, std::string("expected '") + c + "' " + what + ", got '" + std::string(t.text) + "'");
}

// ---------------------------------------------------------------------------
// Dictionary tree
// ---------------------------------------------------------------------------

struct DictNode {
    std::string key;
    bool keyQuoted = false;
    bool isDict = false;
    std::vector<DictNode> sub;
    std::vector<std::string> toks;
};
using Dict = std::vector<DictNode>;

// Parses a dictionary body. The opening '{' (if any) must already be consumed;
// with expect_close the closing '}' is consumed by this call.
void parse_dict(Lexer& lx, const std::string& ctx, Dict& out, bool expect_close)
{
    for (;;) {
        const Token t = lx.next();
        if (t.kind == Token::End) {
            if (expect_close) fail(ctx, "unexpected end of file (missing '}')");
            return;
        }
        if (t.kind == Token::Punct) {
            if (t.punct == '}') {
                if (expect_close) return;
                fail(ctx, "unexpected '}' at top level");
            }
            if (t.punct == ';') continue;
            fail(ctx, std::string("unexpected character '") + t.punct + "' where a keyword was expected");
        }
        DictNode node;
        node.key = std::string(t.text);
        node.keyQuoted = (t.kind == Token::String);
        const Token v = lx.next();
        if (v.kind == Token::Punct && v.punct == '{') {
            node.isDict = true;
            parse_dict(lx, ctx + ": " + node.key, node.sub, true);
            out.push_back(std::move(node));
            continue;
        }
        if (v.kind == Token::End) {
            if (expect_close) fail(ctx, "unexpected end of file after key '" + node.key + "'");
            out.push_back(std::move(node));
            return;
        }
        lx.seek(v.begin);
        int par = 0, brk = 0, brc = 0;
        for (;;) {
            const Token x = lx.next();
            if (x.kind == Token::End) {
                if (expect_close) fail(ctx, "missing ';' after entry '" + node.key + "'");
                break;
            }
            if (x.kind == Token::Punct) {
                const char c = x.punct;
                if (c == '(') ++par;
                else if (c == ')') {
                    if (par == 0) fail(ctx, "unbalanced ')' in entry '" + node.key + "'");
                    --par;
                } else if (c == '[') ++brk;
                else if (c == ']') {
                    if (brk == 0) fail(ctx, "unbalanced ']' in entry '" + node.key + "'");
                    --brk;
                } else if (c == '{') ++brc;
                else if (c == '}') {
                    if (brc == 0) {
                        if (par != 0 || brk != 0)
                            fail(ctx, "unbalanced brackets before '}' in entry '" + node.key + "'");
                        lx.seek(x.begin);
                        break;
                    }
                    --brc;
                } else if (c == ';') {
                    if (par == 0 && brk == 0 && brc == 0) break;
                }
            }
            node.toks.emplace_back(x.text);
        }
        out.push_back(std::move(node));
    }
}

const DictNode* find_exact(const Dict& d, const std::string& key)
{
    for (size_t i = d.size(); i-- > 0;) {
        if (d[i].key == key) return &d[i];
    }
    return nullptr;
}

bool regex_key_match(const std::string& pattern, const std::string& name)
{
    try {
        const std::regex re(pattern, std::regex::ECMAScript);
        return std::regex_match(name, re);
    } catch (const std::regex_error&) {
        return pattern == name;
    }
}

std::string join_tokens(const std::vector<std::string>& toks)
{
    std::string out;
    size_t total = 0;
    for (const auto& t : toks) total += t.size() + 1;
    out.reserve(total);
    for (size_t i = 0; i < toks.size(); ++i) {
        if (i) out.push_back(' ');
        out += toks[i];
    }
    return out;
}

// ---------------------------------------------------------------------------
// $name macro expansion (fvSolution: $pcorr, $p, $U)
// ---------------------------------------------------------------------------

using ScopeList = std::vector<const Dict*>;

const DictNode* resolve_macro(const ScopeList& scopes, const std::string& name)
{
    // innermost scope first: exact key, then regex-matching key, then unique prefix
    for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
        const Dict& d = **it;
        for (size_t i = d.size(); i-- > 0;) {
            if (d[i].key == name && (d[i].key.empty() || d[i].key[0] != '$')) return &d[i];
        }
        for (const DictNode& n : d) {
            if (n.key.empty() || n.key[0] == '$' || n.key == name) continue;
            if (regex_key_match(n.key, name)) return &n;
        }
        const DictNode* prefix = nullptr;
        int prefix_count = 0;
        for (const DictNode& n : d) {
            if (n.key.empty() || n.key[0] == '$') continue;
            if (n.key.size() > name.size() && n.key.compare(0, name.size(), name) == 0) {
                prefix = &n;
                ++prefix_count;
            }
        }
        if (prefix_count == 1) return prefix;
    }
    return nullptr;
}

void expand_dict(Dict& nodes, ScopeList& scopes, const std::string& ctx, int depth)
{
    if (depth > 32) fail(ctx, "macro expansion nested too deeply");
    const Dict original = nodes;
    scopes.push_back(&original);
    Dict out;
    out.reserve(original.size());
    for (const DictNode& n : original) {
        if (!n.key.empty() && n.key[0] == '$' && !n.keyQuoted && !n.isDict && n.toks.empty()) {
            const std::string name = n.key.substr(1);
            const DictNode* target = resolve_macro(scopes, name);
            if (!target) fail(ctx, "unresolved macro '" + n.key + "'");
            DictNode copy = *target;
            if (copy.isDict) {
                expand_dict(copy.sub, scopes, ctx, depth + 1);
                for (DictNode& c : copy.sub) out.push_back(std::move(c));
            } else {
                out.push_back(std::move(copy));
            }
            continue;
        }
        if (n.isDict) {
            DictNode copy = n;
            expand_dict(copy.sub, scopes, ctx, depth + 1);
            out.push_back(std::move(copy));
        } else {
            out.push_back(n);
        }
    }
    scopes.pop_back();
    nodes = std::move(out);
}

void check_format_entry(const Dict& h, const std::string& ctx)
{
    const DictNode* fmt = find_exact(h, "format");
    if (!fmt) return;
    const std::string w = fmt->toks.empty() ? std::string() : fmt->toks[0];
    if (w == "binary") fail(ctx, "FoamFile format is 'binary'; only ASCII format is supported");
    if (!w.empty() && w != "ascii") fail(ctx, "unsupported FoamFile format '" + w + "'");
}

Dict read_dict_file(const std::string& path, bool required)
{
    if (!file_exists(path)) {
        if (required) fail(path, "file not found");
        return {};
    }
    std::string buf;
    if (!read_file(path, buf)) fail(path, "unable to read file");
    Lexer lx(buf, path);
    Dict d;
    parse_dict(lx, path, d, false);
    for (const DictNode& n : d) {
        if (n.key == "FoamFile" && n.isDict) check_format_entry(n.sub, path);
    }
    ScopeList scopes;
    expand_dict(d, scopes, path, 0);
    return d;
}

// Consumes and validates the leading FoamFile { ... } header.
void read_foamfile_header(Lexer& lx, const std::string& ctx)
{
    const Token t = lx.next();
    if (!(t.kind == Token::Word && t.text == "FoamFile"))
        fail(ctx, "missing FoamFile header (got '" + std::string(t.text) + "')");
    const Token b = lx.next();
    if (!(b.kind == Token::Punct && b.punct == '{'))
        fail(ctx, "malformed FoamFile header: expected '{'");
    Dict h;
    parse_dict(lx, ctx, h, true);
    check_format_entry(h, ctx);
}

// ---------------------------------------------------------------------------
// Dict value helpers
// ---------------------------------------------------------------------------

std::string node_word(const DictNode& n, const std::string& ctx)
{
    if (n.toks.empty()) fail(ctx, "entry '" + n.key + "' has no value");
    return n.toks[0];
}

double node_scalar(const DictNode& n, const std::string& ctx)
{
    for (size_t i = n.toks.size(); i-- > 0;) {
        double v = 0.0;
        if (to_double(n.toks[i], v)) return v;
    }
    fail(ctx, "entry '" + n.key + "' has no numeric value");
}

long long node_int(const DictNode& n, const std::string& ctx)
{
    for (size_t i = n.toks.size(); i-- > 0;) {
        long long v = 0;
        if (to_int(n.toks[i], v)) return v;
    }
    fail(ctx, "entry '" + n.key + "' has no integer value");
}

bool node_bool(const DictNode& n, const std::string& ctx)
{
    std::string w = node_word(n, ctx);
    for (char& c : w) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (w == "yes" || w == "true" || w == "on" || w == "1") return true;
    if (w == "no" || w == "false" || w == "off" || w == "0") return false;
    fail(ctx, "entry '" + n.key + "' is not a boolean: '" + w + "'");
}

Vec3 node_vec3(const DictNode& n, const std::string& ctx)
{
    const auto& t = n.toks;
    for (size_t i = 0; i + 4 < t.size(); ++i) {
        if (t[i] == "(" && t[i + 4] == ")") {
            double a = 0.0, b = 0.0, c = 0.0;
            if (to_double(t[i + 1], a) && to_double(t[i + 2], b) && to_double(t[i + 3], c))
                return {a, b, c};
        }
    }
    fail(ctx, "entry '" + n.key + "' has no 3-vector value");
}

std::vector<std::string> node_word_list(const DictNode& n, const std::string& ctx)
{
    std::vector<std::string> out;
    const auto& t = n.toks;
    size_t i = 0;
    while (i < t.size() && t[i] != "(") ++i;
    if (i >= t.size()) fail(ctx, "entry '" + n.key + "' is not a parenthesised list");
    ++i;
    for (; i < t.size() && t[i] != ")"; ++i) out.push_back(t[i]);
    if (i >= t.size()) fail(ctx, "entry '" + n.key + "' has an unterminated list");
    return out;
}

// ---------------------------------------------------------------------------
// polyMesh
// ---------------------------------------------------------------------------

void read_points(const std::string& path, PolyMesh& mesh)
{
    std::string buf;
    if (!read_file(path, buf)) fail(path, "file not found");
    Lexer lx(buf, path);
    read_foamfile_header(lx, path);
    const long long n = expect_int(lx, path, "number of points");
    if (n < 0 || n > (1ll << 31) - 1) fail(path, "invalid point count " + std::to_string(n));
    expect_char(lx, path, '(', "before point list");
    mesh.points.clear();
    mesh.points.reserve(static_cast<size_t>(n));
    for (long long i = 0; i < n; ++i) {
        expect_char(lx, path, '(', "before point coordinates");
        const double x = expect_double(lx, path, "point x");
        const double y = expect_double(lx, path, "point y");
        const double z = expect_double(lx, path, "point z");
        expect_char(lx, path, ')', "after point coordinates");
        mesh.points.push_back({x, y, z});
    }
    expect_char(lx, path, ')', "after point list");
    mesh.nPoints = static_cast<int>(n);
}

void read_faces(const std::string& path, PolyMesh& mesh)
{
    std::string buf;
    if (!read_file(path, buf)) fail(path, "file not found");
    Lexer lx(buf, path);
    read_foamfile_header(lx, path);
    const long long n = expect_int(lx, path, "number of faces");
    if (n < 0 || n > (1ll << 31) - 2) fail(path, "invalid face count " + std::to_string(n));
    expect_char(lx, path, '(', "before face list");
    mesh.faceStart.clear();
    mesh.faceVerts.clear();
    mesh.faceStart.reserve(static_cast<size_t>(n) + 1);
    mesh.faceStart.push_back(0);
    for (long long i = 0; i < n; ++i) {
        const long long k = expect_int(lx, path, "face vertex count");
        if (k < 0 || k > (1ll << 20)) fail(path, "invalid vertex count on face " + std::to_string(i));
        expect_char(lx, path, '(', "before face vertex list");
        for (long long j = 0; j < k; ++j) {
            const long long v = expect_int(lx, path, "face vertex index");
            if (v < 0 || v >= mesh.nPoints)
                fail(path, "face " + std::to_string(i) + " references vertex " + std::to_string(v) +
                               " outside [0," + std::to_string(mesh.nPoints) + ")");
            mesh.faceVerts.push_back(static_cast<int>(v));
        }
        expect_char(lx, path, ')', "after face vertex list");
        mesh.faceStart.push_back(static_cast<int>(mesh.faceVerts.size()));
    }
    expect_char(lx, path, ')', "after face list");
    mesh.nFaces = static_cast<int>(n);
}

void read_label_list(const std::string& path, std::vector<long long>& out, const char* what)
{
    std::string buf;
    if (!read_file(path, buf)) fail(path, "file not found");
    Lexer lx(buf, path);
    read_foamfile_header(lx, path);
    const long long n = expect_int(lx, path, what);
    if (n < 0 || n > (1ll << 31) - 1) fail(path, std::string("invalid ") + what + " count " + std::to_string(n));
    expect_char(lx, path, '(', "before label list");
    out.clear();
    out.reserve(static_cast<size_t>(n));
    for (long long i = 0; i < n; ++i) out.push_back(expect_int(lx, path, what));
    expect_char(lx, path, ')', "after label list");
}

void read_boundary(const std::string& path, PolyMesh& mesh)
{
    std::string buf;
    if (!read_file(path, buf)) fail(path, "file not found");
    Lexer lx(buf, path);
    read_foamfile_header(lx, path);
    const long long n = expect_int(lx, path, "number of patches");
    if (n < 0 || n > (1ll << 20)) fail(path, "invalid patch count " + std::to_string(n));
    expect_char(lx, path, '(', "before patch list");
    mesh.patches.clear();
    mesh.patches.reserve(static_cast<size_t>(n));
    for (long long i = 0; i < n; ++i) {
        const Token nt = lx.next();
        if (!(nt.kind == Token::Word || nt.kind == Token::String))
            fail(path, "expected patch name in boundary list, got '" + std::string(nt.text) + "'");
        const std::string name(nt.text);
        const Token b = lx.next();
        if (!(b.kind == Token::Punct && b.punct == '{'))
            fail(path, "patch '" + name + "': expected '{'");
        Dict pd;
        parse_dict(lx, path + ": patch " + name, pd, true);
        PolyMesh::Patch p;
        p.name = name;
        bool hasType = false, hasNFaces = false, hasStart = false;
        for (const DictNode& e : pd) {
            if (e.isDict || e.key.empty() || e.key[0] == '$') continue;
            if (e.key == "type") { p.type = node_word(e, path); hasType = true; }
            else if (e.key == "nFaces") { p.nFaces = static_cast<int>(node_int(e, path)); hasNFaces = true; }
            else if (e.key == "startFace") { p.startFace = static_cast<int>(node_int(e, path)); hasStart = true; }
            else if (e.key == "neighbourPatch") { p.neighbourPatch = node_word(e, path); }
            else if (e.key == "transformType") { p.transformType = node_word(e, path); }
            else if (e.key == "rotationAxis") { p.rotationAxis = node_vec3(e, path); p.hasRotationAxis = true; }
            else if (e.key == "rotationCentre") { p.rotationCentre = node_vec3(e, path); p.hasRotationCentre = true; }
            // inGroups, physicalType, ... ignored
        }
        if (!hasType) fail(path, "patch '" + name + "': missing 'type'");
        if (!hasNFaces) fail(path, "patch '" + name + "': missing 'nFaces'");
        if (!hasStart) fail(path, "patch '" + name + "': missing 'startFace'");
        mesh.patches.push_back(std::move(p));
    }
    expect_char(lx, path, ')', "after patch list");
}


// Merge 1-to-1 cyclic patch pairs into internal faces (translation-cyclic).
// The paired boundary faces are removed from the patch list and appended to the
// internal face set: face A keeps its vertices (normal points from owner A to owner B).
void merge_cyclic_patches(PolyMesh& m, const std::string& ctx)
{
    const int nInt0 = static_cast<int>(m.neighbour.size());
    if (nInt0 > m.nFaces || static_cast<int>(m.owner.size()) != m.nFaces)
        fail(ctx, "cyclic merge: owner/neighbour do not match the face count");

    // Validate patch ranges and build a face -> patch map before indexing anything.
    std::vector<char> cycFace(static_cast<size_t>(m.nFaces), 0);
    std::vector<int> facePatch(static_cast<size_t>(m.nFaces), -1);
    for (size_t i = 0; i < m.patches.size(); ++i) {
        const PolyMesh::Patch& p = m.patches[i];
        if (p.nFaces < 0 || p.startFace < nInt0 ||
            static_cast<long long>(p.startFace) + p.nFaces > m.nFaces)
            fail(ctx, "patch '" + p.name + "': face range outside the boundary faces");
        for (int f = p.startFace; f < p.startFace + p.nFaces; ++f) {
            if (facePatch[static_cast<size_t>(f)] != -1)
                fail(ctx, "patch '" + p.name + "': face " + std::to_string(f) +
                               " is already covered by patch '" +
                               m.patches[static_cast<size_t>(facePatch[static_cast<size_t>(f)])].name + "'");
            facePatch[static_cast<size_t>(f)] = static_cast<int>(i);
            if (p.type == "cyclic") cycFace[static_cast<size_t>(f)] = 1;
        }
    }
    for (size_t i = 0; i < m.patches.size(); ++i)
        for (size_t j = i + 1; j < m.patches.size(); ++j)
            if (m.patches[i].name == m.patches[j].name)
                fail(ctx, "duplicate patch name '" + m.patches[i].name + "'");

    struct Pair { int a, b; };
    std::vector<Pair> pairs;
    bool anyCyclic = false;
    for (size_t i = 0; i < m.patches.size(); ++i) {
        const PolyMesh::Patch& p = m.patches[i];
        if (p.type != "cyclic") continue;
        anyCyclic = true;
        if (p.neighbourPatch.empty())
            fail(ctx, "cyclic patch '" + p.name + "' has no neighbourPatch");
        int ib = -1;
        for (size_t j = 0; j < m.patches.size(); ++j)
            if (m.patches[j].name == p.neighbourPatch) { ib = static_cast<int>(j); break; }
        if (ib < 0)
            fail(ctx, "cyclic patch '" + p.name + "': neighbourPatch '" + p.neighbourPatch + "' not found");
        if (ib == static_cast<int>(i))
            fail(ctx, "cyclic patch '" + p.name + "' names itself as neighbourPatch");
        const PolyMesh::Patch& q = m.patches[static_cast<size_t>(ib)];
        if (q.type != "cyclic" || q.neighbourPatch != p.name)
            fail(ctx, "cyclic patch '" + p.name + "' is not paired reciprocally with '" + q.name + "'");
        if (static_cast<int>(i) < ib) pairs.push_back({static_cast<int>(i), ib});
    }
    if (!anyCyclic) return;

    auto faceCentre = [&](int f) -> Vec3 {
        const int s = m.faceStart[f], e = m.faceStart[f + 1];
        double cx = 0.0, cy = 0.0, cz = 0.0;
        for (int j = s; j < e; ++j) { const Vec3& q = m.points[m.faceVerts[j]]; cx += q.x; cy += q.y; cz += q.z; }
        const double n = std::max(1, e - s);
        return Vec3{cx / n, cy / n, cz / n};
    };
    auto faceArea = [&](int f) -> Vec3 {
        const int s = m.faceStart[f], e = m.faceStart[f + 1];
        Vec3 c{0, 0, 0};
        for (int j = s; j < e; ++j) c = c + m.points[m.faceVerts[j]];
        c = c * (1.0 / static_cast<double>(e - s));
        Vec3 sf{0, 0, 0};
        for (int j = s; j < e; ++j) {
            const Vec3& a = m.points[m.faceVerts[j]];
            const Vec3& b = m.points[m.faceVerts[(j + 1 == e) ? s : j + 1]];
            sf = sf + cross(a - c, b - c) * 0.5;
        }
        return sf;
    };
    // vertex-by-vertex equality of face fa translated by t and face fb (order may rotate)
    auto sameFaceTranslated = [&](int fa, int fb, const Vec3& t, double tol) -> bool {
        const int sa = m.faceStart[fa], ea = m.faceStart[fa + 1];
        const int sb = m.faceStart[fb], eb = m.faceStart[fb + 1];
        if (ea - sa != eb - sb) return false;
        std::vector<char> hit(static_cast<size_t>(eb - sb), 0);
        for (int j = sa; j < ea; ++j) {
            const Vec3 q = m.points[m.faceVerts[j]] + t;
            int found = -1;
            for (int k = sb; k < eb; ++k) {
                if (hit[static_cast<size_t>(k - sb)]) continue;
                const Vec3 diff = q - m.points[m.faceVerts[k]];
                if (dot(diff, diff) <= tol * tol) { found = k; break; }
            }
            if (found < 0) return false;
            hit[static_cast<size_t>(found - sb)] = 1;
        }
        return true;
    };

    auto rotAbout = [](const Vec3& p, Vec3 ax, const Vec3& cc, double ang) -> Vec3 {
        const double len = std::sqrt(dot(ax, ax));
        if (len > 0.0) ax = ax * (1.0 / len);
        const Vec3 v = p - cc;
        const double ca = std::cos(ang), sa = std::sin(ang);
        return cc + v * ca + cross(ax, v) * sa + ax * (dot(ax, v) * (1.0 - ca));
    };
    auto rotVec = [](const Vec3& v, Vec3 ax, double ang) -> Vec3 {
        const double len = std::sqrt(dot(ax, ax));
        if (len > 0.0) ax = ax * (1.0 / len);
        const double ca = std::cos(ang), sa = std::sin(ang);
        return v * ca + cross(ax, v) * sa + ax * (dot(ax, v) * (1.0 - ca));
    };
    auto sameFaceRotated = [&](int fa, int fb, const Vec3& ax, const Vec3& ccq, double ang, double tol) -> bool {
        const int sa = m.faceStart[fa], ea = m.faceStart[fa + 1];
        const int sb = m.faceStart[fb], eb = m.faceStart[fb + 1];
        if (ea - sa != eb - sb) return false;
        std::vector<char> hit(static_cast<size_t>(eb - sb), 0);
        for (int j = sa; j < ea; ++j) {
            const Vec3 q = rotAbout(m.points[m.faceVerts[j]], ax, ccq, ang);
            int found = -1;
            for (int k = sb; k < eb; ++k) {
                if (hit[static_cast<size_t>(k - sb)]) continue;
                const Vec3 diff = q - m.points[m.faceVerts[k]];
                if (dot(diff, diff) <= tol * tol) { found = k; break; }
            }
            if (found < 0) return false;
            hit[static_cast<size_t>(found - sb)] = 1;
        }
        return true;
    };

    std::vector<std::pair<int, int>> matched;  // (faceA, faceB)
    std::vector<Vec3> matchedShift;            // neighbour-centre shift (-translation) per matched face
    std::vector<Vec3> matchedRotAxis, matchedRotCentre;
    std::vector<double> matchedRotAngle;

    for (const Pair& pr : pairs) {
        const PolyMesh::Patch& pa = m.patches[pr.a];
        const PolyMesh::Patch& pb = m.patches[pr.b];
        if (pa.nFaces != pb.nFaces) fail(ctx, "cyclic patches '" + pa.name + "' / '" + pb.name + "' have different face counts");
        const int n = pa.nFaces;
        if (n == 0) continue;
        Vec3 ca{0, 0, 0}, cb{0, 0, 0};
        for (int k = 0; k < n; ++k) {
            ca = ca + faceCentre(pa.startFace + k);
            cb = cb + faceCentre(pb.startFace + k);
        }
        ca = ca * (1.0 / n);
        cb = cb * (1.0 / n);
        if (!pa.transformType.empty() && !pb.transformType.empty() && pa.transformType != pb.transformType)
            fail(ctx, "cyclic patches '" + pa.name + "' / '" + pb.name + "' declare different transformType");
        const bool rotational = (pa.transformType == "rotational" || pb.transformType == "rotational");
        if (rotational) {
            if (pa.hasRotationAxis && pb.hasRotationAxis &&
                mag(pa.rotationAxis - pb.rotationAxis) > 1e-9 * (1.0 + mag(pa.rotationAxis)))
                fail(ctx, "cyclic patches '" + pa.name + "' / '" + pb.name + "' declare different rotationAxis");
            if (pa.hasRotationCentre && pb.hasRotationCentre &&
                mag(pa.rotationCentre - pb.rotationCentre) > 1e-9 * (1.0 + mag(pa.rotationCentre)))
                fail(ctx, "cyclic patches '" + pa.name + "' / '" + pb.name + "' declare different rotationCentre");
            Vec3 ax = pa.hasRotationAxis ? pa.rotationAxis : (pb.hasRotationAxis ? pb.rotationAxis : Vec3{0.0, 0.0, 1.0});
            if (mag(ax) < 1e-12) ax = Vec3{0.0, 0.0, 1.0};
            ax = ax * (1.0 / mag(ax));
            const Vec3 ccq = pa.hasRotationCentre ? pa.rotationCentre : (pb.hasRotationCentre ? pb.rotationCentre : Vec3{0.0, 0.0, 0.0});
            const Vec3 va0 = ca - ccq, vb0 = cb - ccq;
            const Vec3 va = va0 - ax * dot(ax, va0), vb = vb0 - ax * dot(ax, vb0);   // perpendicular to axis
            const double theta = std::atan2(dot(ax, cross(va, vb)), dot(va, vb));
            const double tol = 1e-6 * (1.0 + mag(va) + mag(va - vb));
            std::vector<char> used(static_cast<size_t>(n), 0);
            for (int k = 0; k < n; ++k) {
                const int fa = pa.startFace + k;
                const Vec3 xa = faceCentre(fa);
                const Vec3 target = rotAbout(xa, ax, ccq, theta);
                int best = -1; double best2 = 1e300;
                for (int kk = 0; kk < n; ++kk) {
                    if (used[static_cast<size_t>(kk)]) continue;
                    const Vec3 xb = faceCentre(pb.startFace + kk);
                    const double dd = dot(xb - target, xb - target);
                    if (dd < best2) { best2 = dd; best = kk; }
                }
                if (best < 0 || best2 > tol * tol)
                    fail(ctx, "cyclic patches '" + pa.name + "' / '" + pb.name + "': cannot match face " +
                                   std::to_string(fa) + " by rotation");
                used[static_cast<size_t>(best)] = 1;
                const int fb = pb.startFace + best;
                if (!sameFaceRotated(fa, fb, ax, ccq, theta, tol))
                    fail(ctx, "cyclic patches '" + pa.name + "' / '" + pb.name + "': faces " +
                                   std::to_string(fa) + " / " + std::to_string(fb) +
                                   " do not match vertex by vertex under the rotation");
                if (dot(rotVec(faceArea(fa), ax, theta), faceArea(fb)) >= 0.0)
                    fail(ctx, "cyclic patches '" + pa.name + "' / '" + pb.name + "': face " +
                                   std::to_string(fa) + " normal orientation inconsistent with the paired face");
                matched.push_back({fa, fb});
                matchedShift.push_back(Vec3{0.0, 0.0, 0.0});
                matchedRotAxis.push_back(ax);
                matchedRotCentre.push_back(ccq);
                matchedRotAngle.push_back(theta);
            }
            continue;
        }
        const Vec3 d = cb - ca;   // translation A -> B
        const double tol = 1e-6 * (1.0 + mag(d));
        std::vector<char> used(static_cast<size_t>(n), 0);
        // match each A face to the unused B face whose centre equals centre(A) + d
        for (int k = 0; k < n; ++k) {
            const int fa = pa.startFace + k;
            const Vec3 target = faceCentre(fa) + d;
            int best = -1; double best2 = 1e300;
            for (int kk = 0; kk < n; ++kk) {
                if (used[static_cast<size_t>(kk)]) continue;
                const Vec3 xb = faceCentre(pb.startFace + kk);
                const double dd = dot(xb - target, xb - target);
                if (dd < best2) { best2 = dd; best = kk; }
            }
            if (best < 0 || best2 > tol * tol)
                fail(ctx, "cyclic patches '" + pa.name + "' / '" + pb.name + "': cannot match face " +
                               std::to_string(fa) + " by translation");
            used[static_cast<size_t>(best)] = 1;
            const int fb = pb.startFace + best;
            if (!sameFaceTranslated(fa, fb, d, tol))
                fail(ctx, "cyclic patches '" + pa.name + "' / '" + pb.name + "': faces " +
                               std::to_string(fa) + " / " + std::to_string(fb) +
                               " do not match vertex by vertex under the translation");
            // the outward normal of A must point away from the domain, i.e. opposite d
            if (dot(faceArea(fa), d) >= 0.0)
                fail(ctx, "cyclic patches '" + pa.name + "' / '" + pb.name + "': face " +
                               std::to_string(fa) + " normal is not outward (dot(Sf, translation) >= 0)");
            matched.push_back({fa, fb});
            matchedShift.push_back(Vec3{-d.x, -d.y, -d.z});
            matchedRotAxis.push_back(Vec3{0.0, 0.0, 0.0});
            matchedRotCentre.push_back(Vec3{0.0, 0.0, 0.0});
            matchedRotAngle.push_back(0.0);
        }
    }

    // rebuild: internal faces unchanged + matched cyc faces; remaining boundary faces after
    const int oldNFaces = m.nFaces;
    const int nM = static_cast<int>(matched.size());
    std::vector<int> keepB;  // boundary faces kept (non cyclic)
    for (int f = nInt0; f < m.nFaces; ++f) if (!cycFace[f]) keepB.push_back(f);

    std::vector<int> newStart; std::vector<int> newVerts; std::vector<int> newOwner; std::vector<int> newNeigh;
    newStart.reserve(nInt0 + nM + (int)keepB.size() + 1);
    newStart.push_back(0);
    auto addFace = [&](int f) {
        for (int j = m.faceStart[f]; j < m.faceStart[f + 1]; ++j) newVerts.push_back(m.faceVerts[j]);
        newStart.push_back(static_cast<int>(newVerts.size()));
    };
    for (int f = 0; f < nInt0; ++f) { addFace(f); newOwner.push_back(m.owner[f]); newNeigh.push_back(m.neighbour[f]); }
    for (size_t k = 0; k < matched.size(); ++k) {
        const auto& fp = matched[k];
        const int oa = m.owner[fp.first], ob = m.owner[fp.second];
        if (oa == ob)
            fail(ctx, "cyclic pair faces " + std::to_string(fp.first) + " / " + std::to_string(fp.second) +
                           " share one owner cell (one-cell-thick periodic direction is not supported by the merged representation)");
        if (oa <= ob) {
            // keep the A-face vertex order: its outward normal (owner A) points to the
            // shifted neighbour centre when faceShift = -translation is applied in mesh_geom
            addFace(fp.first);
            newOwner.push_back(oa);
            newNeigh.push_back(ob);
        } else {
            // swap so owner < neighbour (OpenFOAM upper-triangular order): use the B face
            // and the opposite shift (neighbour centre now shifted the other way)
            addFace(fp.second);
            newOwner.push_back(ob);
            newNeigh.push_back(oa);
            matchedShift[k] = Vec3{-matchedShift[k].x, -matchedShift[k].y, -matchedShift[k].z};
            matchedRotAngle[k] = -matchedRotAngle[k];
        }
    }
    for (int f : keepB) { addFace(f); newOwner.push_back(m.owner[f]); }

    m.faceStart = std::move(newStart);
    m.faceVerts = std::move(newVerts);
    m.owner = std::move(newOwner);
    m.neighbour = std::move(newNeigh);
    m.nInternalFaces = nInt0 + nM;
    m.nFaces = static_cast<int>(m.owner.size());
    m.faceShift.assign(static_cast<size_t>(m.nFaces), Vec3{0.0, 0.0, 0.0});
    for (int k = 0; k < nM; ++k) m.faceShift[nInt0 + k] = matchedShift[static_cast<size_t>(k)];
    m.faceRotAxis.assign(static_cast<size_t>(m.nFaces), Vec3{0.0, 0.0, 0.0});
    m.faceRotCentre.assign(static_cast<size_t>(m.nFaces), Vec3{0.0, 0.0, 0.0});
    m.faceRotAngle.assign(static_cast<size_t>(m.nFaces), 0.0);
    for (int k = 0; k < nM; ++k) {
        const size_t idx = static_cast<size_t>(nInt0 + k);
        m.faceRotAxis[idx] = matchedRotAxis[static_cast<size_t>(k)];
        m.faceRotCentre[idx] = matchedRotCentre[static_cast<size_t>(k)];
        m.faceRotAngle[idx] = matchedRotAngle[static_cast<size_t>(k)];
    }

    // patch list: drop cyclic patches, rebuild startFace/nFaces for the rest
    std::vector<PolyMesh::Patch> newPatches;
    std::vector<int> oldPatchIdx;
    for (size_t i = 0; i < m.patches.size(); ++i) {
        if (m.patches[i].type != "cyclic") {
            newPatches.push_back(m.patches[i]);
            oldPatchIdx.push_back(static_cast<int>(i));
        }
    }
    {
        // old face index -> new face index (boundary faces keep their relative order)
        std::vector<int> mapNew(static_cast<size_t>(oldNFaces), -1);
        for (size_t k = 0; k < keepB.size(); ++k)
            mapNew[static_cast<size_t>(keepB[k])] = nInt0 + nM + static_cast<int>(k);
        long long covered = 0;
        for (size_t pi = 0; pi < newPatches.size(); ++pi) {
            const PolyMesh::Patch& op = m.patches[static_cast<size_t>(oldPatchIdx[pi])];
            PolyMesh::Patch& np = newPatches[pi];
            // kept patches contain no cyclic faces, so their face count is unchanged
            np.nFaces = op.nFaces;
            if (op.nFaces > 0) {
                const int first = mapNew[static_cast<size_t>(op.startFace)];
                if (first < 0 ||
                    mapNew[static_cast<size_t>(op.startFace + op.nFaces - 1)] != first + op.nFaces - 1)
                    fail(ctx, "patch '" + op.name + "': kept faces are not contiguous after the merge");
                np.startFace = first;
                covered += op.nFaces;
            }
        }
        if (covered != static_cast<long long>(keepB.size()))
            fail(ctx, "cyclic merge: kept patches cover " + std::to_string(covered) + " faces, expected " +
                           std::to_string(keepB.size()));
        // empty patches borrow the next kept patch's start to preserve patch order
        int next = m.nFaces;
        for (size_t pi = newPatches.size(); pi-- > 0;) {
            if (newPatches[pi].nFaces == 0) newPatches[pi].startFace = next;
            else next = newPatches[pi].startFace;
        }
    }
    m.patches = std::move(newPatches);
}

void read_face_shift(const std::string& path, PolyMesh& mesh)
{
    std::string buf;
    if (!read_file(path, buf)) return;   // optional
    Lexer lx(buf, path);
    read_foamfile_header(lx, path);
    const long long n = expect_int(lx, path, "number of faceShift entries");
    expect_char(lx, path, '(', "before faceShift list");
    mesh.faceShift.assign(static_cast<size_t>(n), Vec3{0.0, 0.0, 0.0});
    for (long long i = 0; i < n; ++i) {
        expect_char(lx, path, '(', "before faceShift vector");
        Vec3 v;
        v.x = expect_double(lx, path, "faceShift x");
        v.y = expect_double(lx, path, "faceShift y");
        v.z = expect_double(lx, path, "faceShift z");
        expect_char(lx, path, ')', "after faceShift vector");
        mesh.faceShift[static_cast<size_t>(i)] = v;
    }
    expect_char(lx, path, ')', "after faceShift list");
}

void read_face_rot(const std::string& path, PolyMesh& mesh)
{
    std::string buf;
    if (!read_file(path, buf)) return;   // optional
    Lexer lx(buf, path);
    read_foamfile_header(lx, path);
    const long long n = expect_int(lx, path, "number of faceRot entries");
    if (n != static_cast<long long>(mesh.nFaces))
        fail(path, "faceRot entries (" + std::to_string(n) + ") do not match the face count (" + std::to_string(mesh.nFaces) + ")");
    expect_char(lx, path, '(', "before faceRot list");
    mesh.faceRotAxis.assign(static_cast<size_t>(n), Vec3{0.0, 0.0, 0.0});
    mesh.faceRotCentre.assign(static_cast<size_t>(n), Vec3{0.0, 0.0, 0.0});
    mesh.faceRotAngle.assign(static_cast<size_t>(n), 0.0);
    for (long long i = 0; i < n; ++i) {
        expect_char(lx, path, '(', "before faceRot entry");
        Vec3 A, Cc;
        A.x = expect_double(lx, path, "ax"); A.y = expect_double(lx, path, "ay"); A.z = expect_double(lx, path, "az");
        Cc.x = expect_double(lx, path, "cx"); Cc.y = expect_double(lx, path, "cy"); Cc.z = expect_double(lx, path, "cz");
        const double ang = expect_double(lx, path, "angle");
        expect_char(lx, path, ')', "after faceRot entry");
        mesh.faceRotAxis[static_cast<size_t>(i)] = A;
        mesh.faceRotCentre[static_cast<size_t>(i)] = Cc;
        mesh.faceRotAngle[static_cast<size_t>(i)] = ang;
    }
    expect_char(lx, path, ')', "after faceRot list");
}


// ---------------------------------------------------------------------------
// cyclicAMI weights (face-to-face overlap by polygon clipping in the face plane)
struct P2 { double x, y; };
static double poly_area2d(const std::vector<P2>& p)
{
    double s = 0.0;
    const size_t n = p.size();
    for (size_t i = 0; i < n; ++i) {
        const P2& a = p[i];
        const P2& b = p[(i + 1) % n];
        s += a.x * b.y - b.x * a.y;
    }
    return 0.5 * s;
}
static std::vector<P2> poly_clip(const std::vector<P2>& subject, const std::vector<P2>& clip)
{
    std::vector<P2> out = subject;
    const size_t n = clip.size();
    for (size_t e = 0; e < n && !out.empty(); ++e) {
        const P2 A = clip[e], B = clip[(e + 1) % n];
        auto side = [&](const P2& p) { return (B.x - A.x) * (p.y - A.y) - (B.y - A.y) * (p.x - A.x); };
        std::vector<P2> inp = out;
        out.clear();
        const size_t m = inp.size();
        for (size_t i = 0; i < m; ++i) {
            const P2 cur = inp[i], nxt = inp[(i + 1) % m];
            const double dc = side(cur), dn = side(nxt);
            const bool inc = dc >= 0.0, inn = dn >= 0.0;
            if (inc) out.push_back(cur);
            if (inc != inn) {
                const double t = dc / (dc - dn);
                out.push_back(P2{cur.x + t * (nxt.x - cur.x), cur.y + t * (nxt.y - cur.y)});
            }
        }
    }
    return out;
}
static bool poly_is_convex(const std::vector<P2>& p)
{
    const size_t n = p.size();
    if (n < 3) return false;
    const double a2 = std::fabs(poly_area2d(p));
    for (size_t i = 0; i < n; ++i) {
        const P2& a0 = p[i], a1 = p[(i + 1) % n], a2p = p[(i + 2) % n];
        const double cr = (a1.x - a0.x) * (a2p.y - a1.y) - (a1.y - a0.y) * (a2p.x - a1.x);
        if (cr < -1e-12 * std::max(a2, 1e-30)) return false;
    }
    return true;
}
// ear clipping triangulation for a simple (possibly concave) polygon; assumes CCW or fixes it
static std::vector<std::array<P2, 3>> poly_triangulate(std::vector<P2> poly)
{
    std::vector<std::array<P2, 3>> tris;
    if (poly.size() < 3) return tris;
    if (poly_area2d(poly) < 0.0) std::reverse(poly.begin(), poly.end());
    std::vector<int> idx(poly.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int>(i);
    auto cr = [](const P2& a, const P2& b, const P2& c) {
        return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    };
    auto inside = [&](const P2& p, const P2& a, const P2& b, const P2& c) {
        // count boundary-touching vertices as inside: a diagonal passing through a vertex
        // must also reject the ear (otherwise the clipped polygon becomes degenerate)
        const double c1 = cr(a, b, p), c2 = cr(b, c, p), c3 = cr(c, a, p);
        return (c1 >= -1e-14 && c2 >= -1e-14 && c3 >= -1e-14);
    };
    size_t guard = 0;
    while (idx.size() > 3 && guard++ < idx.size() * idx.size() + 16) {
        bool clipped = false;
        for (size_t i = 0; i < idx.size(); ++i) {
            const int ia = idx[(i + idx.size() - 1) % idx.size()], ib = idx[i], ic = idx[(i + 1) % idx.size()];
            const P2& a0 = poly[ia]; const P2& b0 = poly[ib]; const P2& c0 = poly[ic];
            if (cr(a0, b0, c0) <= 1e-18) continue;   // reflex / degenerate ear
            bool anyIn = false;
            for (int k : idx) {
                if (k == ia || k == ib || k == ic) continue;
                if (inside(poly[k], a0, b0, c0)) { anyIn = true; break; }
            }
            if (anyIn) continue;
            tris.push_back({a0, b0, c0});
            idx.erase(idx.begin() + static_cast<std::ptrdiff_t>(i));
            clipped = true;
            break;
        }
        if (!clipped) break;   // no ear found (self-intersecting / degenerate)
    }
    if (idx.size() == 3) {
        tris.push_back({poly[idx[0]], poly[idx[1]], poly[idx[2]]});
    }
    return tris;
}

void compute_ami_weights(PolyMesh& m, const std::string& ctx)
{
    if (std::getenv("FVMCFD_AMI_POLY_TEST")) {
        // L-shaped concave polygon (area 3) clipped by an axis square [0,1.5]^2
        std::vector<P2> L{{0, 0}, {2, 0}, {2, 1}, {1, 1}, {1, 2}, {0, 2}};
        std::vector<P2> sq{{0, 0}, {1.5, 0}, {1.5, 1.5}, {0, 1.5}};
        const bool convex = poly_is_convex(L);
        const auto tris = poly_triangulate(L);
        double triSum = 0.0;
        for (const auto& tr : tris) triSum += std::fabs(poly_area2d(std::vector<P2>{tr[0], tr[1], tr[2]}));
        double clipSum = 0.0;
        for (const auto& tr : tris) {
            std::vector<P2> tri{tr[0], tr[1], tr[2]};
            std::vector<P2> inter = poly_clip(sq, tri);
            if (inter.size() >= 3) clipSum += std::fabs(poly_area2d(inter));
        }
        std::printf("[ami-poly] L-shape: convex=%d area=%.6f triArea=%.6f triCount=%d clipArea=%.6f (expect 3,3,4 tris,2)\n",
                    (int)convex, poly_area2d(L), triSum, (int)tris.size(), clipSum);
    }
    struct Pair { int a, b; };
    std::vector<Pair> pairs;
    for (size_t i = 0; i < m.patches.size(); ++i) {
        const PolyMesh::Patch& p = m.patches[i];
        if (p.type != "cyclicAMI") continue;
        if (p.neighbourPatch.empty())
            fail(ctx, "cyclicAMI patch '" + p.name + "' has no neighbourPatch");
        int ib = -1;
        for (size_t j = 0; j < m.patches.size(); ++j)
            if (m.patches[j].name == p.neighbourPatch) { ib = static_cast<int>(j); break; }
        if (ib < 0) fail(ctx, "cyclicAMI patch '" + p.name + "': neighbourPatch not found");
        if (m.patches[static_cast<size_t>(ib)].type != "cyclicAMI")
            fail(ctx, "cyclicAMI patch '" + p.name + "': neighbourPatch '" + p.neighbourPatch + "' is not cyclicAMI");
        if (m.patches[static_cast<size_t>(ib)].neighbourPatch != p.name)
            fail(ctx, "cyclicAMI patch '" + p.name + "' is not paired reciprocally with '" + p.neighbourPatch + "'");
        if (static_cast<int>(i) < ib) pairs.push_back({static_cast<int>(i), ib});
    }
    if (pairs.empty()) return;

    auto faceCentre = [&](int f) -> Vec3 {
        const int s = m.faceStart[f], e = m.faceStart[f + 1];
        Vec3 c{0, 0, 0};
        for (int j = s; j < e; ++j) c = c + m.points[static_cast<size_t>(m.faceVerts[static_cast<size_t>(j)])];
        return c * (1.0 / static_cast<double>(e - s));
    };
    auto faceArea = [&](int f) -> Vec3 {
        const int s = m.faceStart[f], e = m.faceStart[f + 1];
        Vec3 c{0, 0, 0};
        for (int j = s; j < e; ++j) c = c + m.points[static_cast<size_t>(m.faceVerts[static_cast<size_t>(j)])];
        c = c * (1.0 / static_cast<double>(e - s));
        Vec3 sf{0, 0, 0};
        for (int j = s; j < e; ++j) {
            const Vec3& a = m.points[static_cast<size_t>(m.faceVerts[static_cast<size_t>(j)])];
            const Vec3& b = m.points[static_cast<size_t>(m.faceVerts[static_cast<size_t>((j + 1 == e) ? s : j + 1)])];
            sf = sf + cross(a - c, b - c) * 0.5;
        }
        return sf;
    };
    auto rotAbout = [](const Vec3& p, const Vec3& ax, const Vec3& cc, double ang) -> Vec3 {
        const double len = std::sqrt(dot(ax, ax));
        const Vec3 k = len > 0.0 ? ax * (1.0 / len) : ax;
        const Vec3 v = p - cc;
        const double ca = std::cos(ang), sa = std::sin(ang);
        return cc + v * ca + cross(k, v) * sa + k * (dot(k, v) * (1.0 - ca));
    };

    auto rotVec = [](const Vec3& x, const Vec3& a, double ang) -> Vec3 {
        const double c = std::cos(ang), s = std::sin(ang);
        return x * c + cross(a, x) * s + a * (dot(a, x) * (1.0 - c));
    };

    std::vector<std::vector<std::pair<int, double>>> rows(static_cast<size_t>(m.nFaces));
    std::vector<double> rotAngRow(static_cast<size_t>(m.nFaces), 0.0);
    std::vector<Vec3> rotAxRow(static_cast<size_t>(m.nFaces), Vec3{0.0, 0.0, 0.0});

    for (const Pair& pr : pairs) {
        const PolyMesh::Patch& pa = m.patches[static_cast<size_t>(pr.a)];
        const PolyMesh::Patch& pb = m.patches[static_cast<size_t>(pr.b)];
        const int na = pa.nFaces, nb = pb.nFaces;
        if (na == 0 || nb == 0) continue;
        Vec3 ca{0, 0, 0}, cb{0, 0, 0};
        for (int k = 0; k < na; ++k) ca = ca + faceCentre(pa.startFace + k);
        for (int k = 0; k < nb; ++k) cb = cb + faceCentre(pb.startFace + k);
        ca = ca * (1.0 / na);
        cb = cb * (1.0 / nb);
        if (!pa.transformType.empty() && !pb.transformType.empty() &&
            pa.transformType != pb.transformType)
            fail(ctx, "cyclicAMI patches '" + pa.name + "' / '" + pb.name + "' declare different transformType");
        bool rot = (pa.transformType == "rotational" || pb.transformType == "rotational");
        Vec3 ax{0, 0, 1}, ccq{0, 0, 0};
        double theta = 0.0;
        if (rot) {
            ax = pa.hasRotationAxis ? pa.rotationAxis : (pb.hasRotationAxis ? pb.rotationAxis : Vec3{0, 0, 1});
            ax = ax * (1.0 / std::sqrt(dot(ax, ax)));
            ccq = pa.hasRotationCentre ? pa.rotationCentre : (pb.hasRotationCentre ? pb.rotationCentre : Vec3{0, 0, 0});
            const Vec3 va0 = ca - ccq, vb0 = cb - ccq;
            const Vec3 va = va0 - ax * dot(ax, va0), vb = vb0 - ax * dot(ax, vb0);
            theta = std::atan2(dot(ax, cross(va, vb)), dot(va, vb));
        } else if (pa.transformType.empty() && pb.transformType.empty()) {
            // transformType omitted: infer a rotation from planar patch normals
            // (a periodic pair maps the outward normal nA onto -nB)
            Vec3 SA{0, 0, 0}, SB{0, 0, 0};
            double sumA = 0.0, sumB = 0.0;
            for (int k = 0; k < na; ++k) { const Vec3 v = faceArea(pa.startFace + k); SA = SA + v; sumA += mag(v); }
            for (int k = 0; k < nb; ++k) { const Vec3 v = faceArea(pb.startFace + k); SB = SB + v; sumB += mag(v); }
            const double mA = mag(SA), mB = mag(SB);
            if (mA > 1e-30 && mB > 1e-30 && mA / std::max(sumA, 1e-30) > 0.9 && mB / std::max(sumB, 1e-30) > 0.9) {
                const Vec3 nA = SA * (1.0 / mA), nB = SB * (1.0 / mB);
                const Vec3 tgt = nB * (-1.0);
                const double cs = dot(nA, tgt);
                const Vec3 cr = cross(nA, tgt);
                const double sn = mag(cr);
                if (cs < 0.99 && cs > -0.999 && sn > 1e-12) {
                    const Vec3 a = cr * (1.0 / sn);
                    const double th = std::atan2(sn, cs);
                    const Vec3 Rca = rotVec(ca, a, th);
                    const Vec3 bvec = cb - Rca;
                    Vec3 u = cross(a, Vec3{1.0, 0.0, 0.0});
                    if (mag(u) < 1e-6) u = cross(a, Vec3{0.0, 1.0, 0.0});
                    u = u * (1.0 / std::max(mag(u), 1e-30));
                    const Vec3 v = cross(a, u);
                    const double bx = dot(bvec, u), by = dot(bvec, v);
                    const double onec = 1.0 - cs;
                    const double Delta = 2.0 * onec;
                    if (Delta > 1e-14) {
                        const double cx = (onec * bx - sn * by) / Delta;
                        const double cy = (sn * bx + onec * by) / Delta;
                        const Vec3 ccor = u * cx + v * cy;
                        if (mag(rotAbout(ca, a, ccor, th) - cb) < 1e-6 * (1.0 + mag(cb))) {
                            ax = a; ccq = ccor; theta = th; rot = true;
                            if (std::getenv("FVMCFD_AMI_DEBUG"))
                                std::printf("[ami] inferred rotational transform '%s'->'%s': axis=(%.4g %.4g %.4g) centre=(%.4g %.4g %.4g) theta=%.4g rad\n",
                                            pa.name.c_str(), pb.name.c_str(), ax.x, ax.y, ax.z, ccq.x, ccq.y, ccq.z, theta);
                        }
                    }
                }
            }
        }
        const Vec3 d = cb - ca;   // translation A -> B
        auto transformBtoA = [&](const Vec3& x) -> Vec3 {
            return rot ? rotAbout(x, ax, ccq, -theta) : (x - d);
        };

        std::vector<double> areaA(static_cast<size_t>(na), 0.0), areaB(static_cast<size_t>(nb), 0.0);
        for (int k = 0; k < na; ++k) areaA[static_cast<size_t>(k)] = mag(faceArea(pa.startFace + k));
        for (int k = 0; k < nb; ++k) areaB[static_cast<size_t>(k)] = mag(faceArea(pb.startFace + k));
        // pre-transform the B face vertices once per pair + 3D bounding boxes for rejection
        std::vector<std::vector<Vec3>> bPts(static_cast<size_t>(nb));
        std::vector<double> bx0(nb, 1e300), bx1(nb, -1e300), by0(nb, 1e300), by1(nb, -1e300), bz0(nb, 1e300), bz1(nb, -1e300);
        for (int kb = 0; kb < nb; ++kb) {
            const int fb = pb.startFace + kb;
            for (int j = m.faceStart[fb]; j < m.faceStart[fb + 1]; ++j) {
                const Vec3 q = transformBtoA(m.points[static_cast<size_t>(m.faceVerts[static_cast<size_t>(j)])]);
                bPts[static_cast<size_t>(kb)].push_back(q);
                bx0[kb] = std::min(bx0[kb], q.x); bx1[kb] = std::max(bx1[kb], q.x);
                by0[kb] = std::min(by0[kb], q.y); by1[kb] = std::max(by1[kb], q.y);
                bz0[kb] = std::min(bz0[kb], q.z); bz1[kb] = std::max(bz1[kb], q.z);
            }
        }
        // uniform hash grid over the transformed B faces' bounding boxes (replaces O(na*nb) scan)
        double gx0 = 1e300, gx1 = -1e300, gy0 = 1e300, gy1 = -1e300, gz0 = 1e300, gz1 = -1e300;
        for (int kb = 0; kb < nb; ++kb) {
            gx0 = std::min(gx0, bx0[kb]); gx1 = std::max(gx1, bx1[kb]);
            gy0 = std::min(gy0, by0[kb]); gy1 = std::max(gy1, by1[kb]);
            gz0 = std::min(gz0, bz0[kb]); gz1 = std::max(gz1, bz1[kb]);
        }
        const double gmax = std::max(1e-30, std::max(gx1 - gx0, std::max(gy1 - gy0, gz1 - gz0)));
        const int ncell = std::max(1, static_cast<int>(std::cbrt(static_cast<double>(nb)) + 0.5));
        const double h = gmax / ncell;
        const double invh = 1.0 / h;
        auto cellRange = [&](double lo, double hi, double glo, int& c0, int& c1) {
            c0 = static_cast<int>((lo - glo) * invh);
            c1 = static_cast<int>((hi - glo) * invh);
            if (c0 < 0) c0 = 0;
            if (c1 >= ncell) c1 = ncell - 1;
            if (c1 < c0) c1 = c0;
        };
        auto keyOf = [&](int ix, int iy, int iz) { return ((static_cast<long long>(ix) * 4096 + iy) * 4096 + iz); };
        std::unordered_map<long long, std::vector<int>> grid;
        for (int kb = 0; kb < nb; ++kb) {
            int x0, x1, y0, y1, z0c, z1c;
            cellRange(bx0[kb], bx1[kb], gx0, x0, x1);
            cellRange(by0[kb], by1[kb], gy0, y0, y1);
            cellRange(bz0[kb], bz1[kb], gz0, z0c, z1c);
            for (int ix = x0; ix <= x1; ++ix)
                for (int iy = y0; iy <= y1; ++iy)
                    for (int iz = z0c; iz <= z1c; ++iz)
                        grid[keyOf(ix, iy, iz)].push_back(kb);
        }
        std::vector<int> candMark(static_cast<size_t>(nb), -1);
        std::vector<int> candList;

        // per-face 2D polygons (A in its own plane; B transformed into that plane)
        for (int ka = 0; ka < na; ++ka) {
            const int fa = pa.startFace + ka;
            const Vec3 nA = faceArea(fa);
            const double magA = mag(nA);
            if (magA <= 0.0) continue;
            const Vec3 nHat = nA * (1.0 / magA);
            const Vec3 o = faceCentre(fa);
            Vec3 u = cross(nHat, Vec3{1.0, 0.0, 0.0});
            if (mag(u) < 1e-12) u = cross(nHat, Vec3{0.0, 1.0, 0.0});
            u = u * (1.0 / mag(u));
            const Vec3 v = cross(nHat, u);
            auto proj = [&](const Vec3& x) -> P2 { const Vec3 r = x - o; return P2{dot(r, u), dot(r, v)}; };
            std::vector<P2> polyA;
            for (int j = m.faceStart[fa]; j < m.faceStart[fa + 1]; ++j)
                polyA.push_back(proj(m.points[static_cast<size_t>(m.faceVerts[static_cast<size_t>(j)])]));
            // bounding box of A in-plane
            double minx = 1e300, maxx = -1e300, miny = 1e300, maxy = -1e300;
            for (const P2& q : polyA) { minx = std::min(minx, q.x); maxx = std::max(maxx, q.x); miny = std::min(miny, q.y); maxy = std::max(maxy, q.y); }
            double ax0 = 1e300, ax1 = -1e300, ay0 = 1e300, ay1 = -1e300, az0 = 1e300, az1 = -1e300;
            for (int j = m.faceStart[fa]; j < m.faceStart[fa + 1]; ++j) {
                const Vec3& q = m.points[static_cast<size_t>(m.faceVerts[static_cast<size_t>(j)])];
                ax0 = std::min(ax0, q.x); ax1 = std::max(ax1, q.x);
                ay0 = std::min(ay0, q.y); ay1 = std::max(ay1, q.y);
                az0 = std::min(az0, q.z); az1 = std::max(az1, q.z);
            }
            std::vector<std::pair<int, double>> ov;
            int cx0, cx1, cy0, cy1, cz0, cz1;
            cellRange(ax0, ax1, gx0, cx0, cx1);
            cellRange(ay0, ay1, gy0, cy0, cy1);
            cellRange(az0, az1, gz0, cz0, cz1);
            candList.clear();
            for (int ix = cx0; ix <= cx1; ++ix)
                for (int iy = cy0; iy <= cy1; ++iy)
                    for (int iz = cz0; iz <= cz1; ++iz) {
                        auto it = grid.find(keyOf(ix, iy, iz));
                        if (it == grid.end()) continue;
                        for (int kb : it->second) {
                            if (candMark[static_cast<size_t>(kb)] == ka) continue;
                            candMark[static_cast<size_t>(kb)] = ka;
                            candList.push_back(kb);
                        }
                    }
            const double bev = 1e-12 * std::max(1.0, std::max(ax1 - ax0, std::max(ay1 - ay0, az1 - az0)));
            for (int kb : candList) {
                const int fb = pb.startFace + kb;
                if (bx1[kb] < ax0 - bev || bx0[kb] > ax1 + bev || by1[kb] < ay0 - bev || by0[kb] > ay1 + bev ||
                    bz1[kb] < az0 - bev || bz0[kb] > az1 + bev) continue;
                std::vector<P2> polyB;
                for (const Vec3& q : bPts[static_cast<size_t>(kb)]) polyB.push_back(proj(q));
                if (polyB.size() < 3) continue;
                double bminx = 1e300, bmaxx = -1e300, bminy = 1e300, bmaxy = -1e300;
                for (const P2& q : polyB) { bminx = std::min(bminx, q.x); bmaxx = std::max(bmaxx, q.x); bminy = std::min(bminy, q.y); bmaxy = std::max(bmaxy, q.y); }
                if (bmaxx < minx || bminx > maxx || bmaxy < miny || bminy > maxy) continue;
                if (poly_area2d(polyB) < 0.0) std::reverse(polyB.begin(), polyB.end());
                double a2 = 0.0;
                if (poly_is_convex(polyB)) {
                    std::vector<P2> inter = poly_clip(polyA, polyB);
                    if (inter.size() >= 3) a2 = std::fabs(poly_area2d(inter));
                } else {
                    // concave clip polygon: Sutherland-Hodgman needs convex clips, so
                    // triangulate B (ear clipping) and sum the clipped triangle areas
                    const auto tris = poly_triangulate(polyB);
                    if (tris.empty())
                        fail(ctx, "cyclicAMI face " + std::to_string(fb) + " is not convex and triangulation failed");
                    for (const auto& tr : tris) {
                        std::vector<P2> tri{tr[0], tr[1], tr[2]};
                        std::vector<P2> inter = poly_clip(polyA, tri);
                        if (inter.size() >= 3) a2 += std::fabs(poly_area2d(inter));
                    }
                }
                if (a2 <= 1e-12 * std::max(areaA[static_cast<size_t>(ka)], 1e-30)) continue;
                ov.push_back({fb, a2});
            }
            if (ov.empty()) continue;
            for (const auto& e : ov) {
                const double areaFb = areaB[static_cast<size_t>(e.first - pb.startFace)];
                rows[static_cast<size_t>(fa)].push_back({e.first, e.second / std::max(areaA[static_cast<size_t>(ka)], 1e-30)});
                rows[static_cast<size_t>(e.first)].push_back({fa, e.second / std::max(areaFb, 1e-30)});
                if (rot) {
                    rotAngRow[static_cast<size_t>(e.first)] = theta;   // B row: owner->neighbour is R(+theta)
                    rotAxRow[static_cast<size_t>(e.first)] = ax;
                }
            }
            if (rot) { rotAngRow[static_cast<size_t>(fa)] = -theta; rotAxRow[static_cast<size_t>(fa)] = ax; }
        }
    }
    // store area-normalised weights directly (no global renormalisation: missing
    // coverage stays visible in the row sum instead of being hidden)
    m.amiRowPtr.assign(static_cast<size_t>(m.nFaces) + 1, 0);
    m.amiCol.clear();
    m.amiW.clear();
    m.amiRotAxis.assign(static_cast<size_t>(m.nFaces), Vec3{0.0, 0.0, 0.0});
    m.amiRotAngle.assign(static_cast<size_t>(m.nFaces), 0.0);
    std::vector<double> rowCover;          // diagnostic: coverage per row (by face)
    rowCover.assign(static_cast<size_t>(m.nFaces), 0.0);
    for (int f = 0; f < m.nFaces; ++f) {
        m.amiRowPtr[static_cast<size_t>(f)] = static_cast<int>(m.amiCol.size());
        const auto& r = rows[static_cast<size_t>(f)];
        double ssum = 0.0;
        for (const auto& e : r) ssum += e.second;
        rowCover[static_cast<size_t>(f)] = ssum;
        for (const auto& e : r) {
            m.amiCol.push_back(e.first);
            m.amiW.push_back(static_cast<float>(e.second));
        }
    }
    m.amiRowPtr[static_cast<size_t>(m.nFaces)] = static_cast<int>(m.amiCol.size());
    m.amiRotAxis = rotAxRow;
    m.amiRotAngle = rotAngRow;

    // every cyclicAMI face must be covered by the overlap weights (catches a missing /
    // wrong transformType: a rotational pair treated as translation shows ~0 coverage)
    for (const Pair& pr : pairs) {
        for (int side = 0; side < 2; ++side) {
            const PolyMesh::Patch& P = m.patches[static_cast<size_t>(side == 0 ? pr.a : pr.b)];
            for (int k = 0; k < P.nFaces; ++k) {
                const int f = P.startFace + k;
                const double cov = rowCover[static_cast<size_t>(f)];
                if (cov <= 1e-8)
                    fail(ctx, "cyclicAMI face " + std::to_string(f) + " of patch '" + P.name +
                                   "' has no overlap (check transformType/rotationAxis)");
                if (cov < 0.90)
                    fail(ctx, "cyclicAMI face " + std::to_string(f) + " of patch '" + P.name +
                                   "': coverage " + std::to_string(cov) + " (check transformType/rotationAxis)");
            }
        }
    }
    if (std::getenv("FVMCFD_AMI_DEBUG")) {
        int nrows = 0, bad = 0;
        double cmin = 1e300, cmax = -1e300;
        for (int f = 0; f < m.nFaces; ++f) {
            const int b = m.amiRowPtr[static_cast<size_t>(f)], e = m.amiRowPtr[static_cast<size_t>(f + 1)];
            if (e > b) {
                ++nrows;
                const double c = rowCover[static_cast<size_t>(f)];
                cmin = std::min(cmin, c); cmax = std::max(cmax, c);
                if (std::fabs(c - 1.0) > 0.02) ++bad;
            }
        }
        std::printf("[ami] rows=%d entries=%d coverage=[%.4f,%.4f] rows_outside_2%%=%d\n",
                    nrows, static_cast<int>(m.amiW.size()), cmin, cmax, bad);
    }
    if (std::getenv("FVMCFD_AMI_FAIL_IF_PARTIAL")) {
        for (int f = 0; f < m.nFaces; ++f) {
            const int b = m.amiRowPtr[static_cast<size_t>(f)], e = m.amiRowPtr[static_cast<size_t>(f + 1)];
            if (e > b && std::fabs(rowCover[static_cast<size_t>(f)] - 1.0) > 0.02)
                fail(ctx, "cyclicAMI face " + std::to_string(f) + ": coverage " +
                              std::to_string(rowCover[static_cast<size_t>(f)]) + " (partial overlap)");
        }
    }
}

void read_cell_zones(const std::string& path, PolyMesh& mesh)
{
    std::string buf;
    if (!read_file(path, buf)) return;   // optional file
    Lexer lx(buf, path);
    read_foamfile_header(lx, path);
    const long long n = expect_int(lx, path, "number of cellZones");
    if (n < 0 || n > (1ll << 16)) fail(path, "invalid cellZone count");
    expect_char(lx, path, '(', "before cellZone list");
    mesh.cellZones.clear();
    for (long long z = 0; z < n; ++z) {
        const Token nt = lx.next();
        if (!(nt.kind == Token::Word || nt.kind == Token::String))
            fail(path, "expected cellZone name");
        const std::string name(nt.text);
        const Token b = lx.next();
        if (!(b.kind == Token::Punct && b.punct == '{')) fail(path, "cellZone '" + name + "': expected '{'");
        Dict zd;
        parse_dict(lx, path + ": cellZone " + name, zd, true);
        PolyMesh::CellZone cz; cz.name = name;
        for (const DictNode& e : zd) {
            if (e.isDict || e.key != "cellLabels") continue;
            // toks: may be ["List<label>", "<count>", "(", labels..., ")"]
            size_t i = 0;
            while (i < e.toks.size() && e.toks[i] != "(") ++i;
            if (i < e.toks.size()) {
                ++i;
                long long guard = 0;
                for (; i < e.toks.size() && e.toks[i] != ")"; ++i) {
                    long long v = 0;
                    if (to_int(e.toks[i], v)) { cz.cells.push_back(static_cast<int>(v)); ++guard; }
                }
            }
        }
        mesh.cellZones.push_back(std::move(cz));
    }
    expect_char(lx, path, ')', "after cellZone list");
}

void finalize_topology(PolyMesh& m, const std::string& ctx)
{
    if (m.nFaces != static_cast<int>(m.owner.size()))
        fail(ctx, "owner has " + std::to_string(m.owner.size()) + " entries but faces has " +
                       std::to_string(m.nFaces));
    long long ni = static_cast<long long>(m.neighbour.size());
    if (ni > static_cast<long long>(m.owner.size()))
        fail(ctx, "neighbour has more entries (" + std::to_string(ni) + ") than faces (" +
                       std::to_string(m.nFaces) + ")");

    long long max_owner = -1;
    for (const int o : m.owner) {
        if (o < 0) fail(ctx, "negative owner label");
        if (o > max_owner) max_owner = o;
    }
    if (max_owner < 0) fail(ctx, "mesh has no cells (empty owner)");
    if (max_owner > (1ll << 30)) fail(ctx, "owner label out of range");
    // AERO40 patch: a canonical OpenFOAM tet mesh may have cells that only ever appear as
    // neighbour (local label maxima / last cell).  nCells = max(owner, neighbour) + 1 and
    // every cell must appear as owner OR neighbour.
    long long max_label = max_owner;
    for (const int nb0 : m.neighbour) if (nb0 > max_label) max_label = nb0;
    if (max_label > (1ll << 30)) fail(ctx, "cell label out of range");
    const long long nc = max_label + 1;

    for (long long i = 0; i < ni; ++i) {
        const long long nb = m.neighbour[static_cast<size_t>(i)];
        if (nb < 0 || nb >= nc)
            fail(ctx, "internal face " + std::to_string(i) + ": neighbour label " + std::to_string(nb) +
                           " outside [0," + std::to_string(nc) + ")");
        if (nb == m.owner[static_cast<size_t>(i)])
            fail(ctx, "internal face " + std::to_string(i) + ": owner == neighbour (" + std::to_string(nb) + ")");
    }
    std::vector<char> seen(static_cast<size_t>(nc), 0);
    for (const int o : m.owner) {
        if (o >= nc) fail(ctx, "owner label outside cell range");
        seen[static_cast<size_t>(o)] = 1;
    }
    for (const int nb0 : m.neighbour) {
        if (nb0 >= nc) fail(ctx, "neighbour label outside cell range");
        seen[static_cast<size_t>(nb0)] = 1;
    }
    for (long long c = 0; c < nc; ++c) {
        if (!seen[static_cast<size_t>(c)])
            fail(ctx, "cell label " + std::to_string(c) + " never appears in owner or neighbour");
    }

    m.nCells = static_cast<int>(nc);
    m.nInternalFaces = static_cast<int>(ni);

    long long boundary_sum = 0;
    std::vector<std::pair<long long, long long>> intervals;
    for (const auto& p : m.patches) {
        if (p.nFaces < 0) fail(ctx, "patch '" + p.name + "': negative nFaces");
        if (p.startFace < m.nInternalFaces)
            fail(ctx, "patch '" + p.name + "': startFace " + std::to_string(p.startFace) +
                           " overlaps internal faces (nInternalFaces=" + std::to_string(m.nInternalFaces) + ")");
        const long long last = static_cast<long long>(p.startFace) + p.nFaces;
        if (last > m.nFaces)
            fail(ctx, "patch '" + p.name + "': faces extend past nFaces (" + std::to_string(last) + " > " +
                           std::to_string(m.nFaces) + ")");
        boundary_sum += p.nFaces;
        if (p.nFaces > 0) intervals.emplace_back(p.startFace, last);
    }
    if (boundary_sum != static_cast<long long>(m.nFaces) - m.nInternalFaces)
        fail(ctx, "boundary face count (" + std::to_string(boundary_sum) + ") + nInternalFaces (" +
                       std::to_string(m.nInternalFaces) + ") != nFaces (" + std::to_string(m.nFaces) + ")");
    std::sort(intervals.begin(), intervals.end());
    for (size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].first < intervals[i - 1].second)
            fail(ctx, "boundary patches overlap at face " + std::to_string(intervals[i].first));
    }
}

// ---------------------------------------------------------------------------
// Fields
// ---------------------------------------------------------------------------

Vec3 vec3_from_toks(const std::vector<std::string>& t, size_t& i, const std::string& ctx)
{
    if (i >= t.size() || t[i] != "(") fail(ctx, "expected '(' before vector components");
    ++i;
    if (i + 3 > t.size()) fail(ctx, "truncated vector value");
    double a = 0.0, b = 0.0, c = 0.0;
    if (!to_double(t[i], a) || !to_double(t[i + 1], b) || !to_double(t[i + 2], c))
        fail(ctx, "invalid vector component near '" + t[i] + "'");
    i += 3;
    if (i >= t.size() || t[i] != ")") fail(ctx, "expected ')' after vector components");
    ++i;
    return {a, b, c};
}

struct ParsedValue {
    bool is_ref = false;
    std::vector<double> values;  // expanded: entries * comp
};

// entries = number of list entries (faces or cells), comp = components per entry.
ParsedValue parse_value_tokens(const std::vector<std::string>& toks, int entries, int comp, const std::string& ctx)
{
    ParsedValue r;
    if (toks.empty()) fail(ctx, "empty field value");
    const std::string& head = toks[0];
    size_t i = 1;
    if (head == "uniform") {
        if (i >= toks.size()) fail(ctx, "truncated uniform value");
        if (comp == 1) {
            double v = 0.0;
            if (!to_double(toks[i], v)) fail(ctx, "invalid uniform scalar '" + toks[i] + "'");
            r.values.assign(static_cast<size_t>(entries), v);
        } else {
            const Vec3 v = vec3_from_toks(toks, i, ctx);
            r.values.resize(static_cast<size_t>(entries) * 3);
            for (int f = 0; f < entries; ++f) {
                r.values[static_cast<size_t>(f) * 3 + 0] = v.x;
                r.values[static_cast<size_t>(f) * 3 + 1] = v.y;
                r.values[static_cast<size_t>(f) * 3 + 2] = v.z;
            }
        }
        return r;
    }
    if (head == "nonuniform") {
        if (i >= toks.size()) fail(ctx, "truncated nonuniform value");
        int c = -1;
        long long n = -1;
        if (to_int(toks[i], n)) {
            c = comp;  // bare count without List<...>
            ++i;
        } else {
            const std::string lt = toks[i++];
            if (lt.find("vector") != std::string::npos) c = 3;
            else if (lt.find("scalar") != std::string::npos) c = 1;
            else if (lt == "List" && i < toks.size()) {
                const std::string lt2 = toks[i++];
                if (lt2.find("vector") != std::string::npos) c = 3;
                else if (lt2.find("scalar") != std::string::npos) c = 1;
            }
            if (c < 0) fail(ctx, "unsupported nonuniform list type '" + lt + "'");
            if (c != comp)
                fail(ctx, "nonuniform list has " + std::to_string(c) + " components, expected " + std::to_string(comp));
            if (i >= toks.size() || !to_int(toks[i], n)) fail(ctx, "invalid nonuniform list entry count");
            ++i;
        }
        if (n != entries)
            fail(ctx, "nonuniform list has " + std::to_string(n) + " entries, expected " + std::to_string(entries));
        if (i >= toks.size() || toks[i] != "(") fail(ctx, "expected '(' after nonuniform list entry count");
        ++i;
        r.values.reserve(static_cast<size_t>(n) * static_cast<size_t>(c));
        for (long long k = 0; k < n; ++k) {
            if (c == 1) {
                if (i >= toks.size()) fail(ctx, "truncated nonuniform list");
                double v = 0.0;
                if (!to_double(toks[i], v)) fail(ctx, "invalid number '" + toks[i] + "' in nonuniform list");
                ++i;
                r.values.push_back(v);
            } else {
                const Vec3 v = vec3_from_toks(toks, i, ctx);
                r.values.push_back(v.x);
                r.values.push_back(v.y);
                r.values.push_back(v.z);
            }
        }
        if (i >= toks.size() || toks[i] != ")") fail(ctx, "expected ')' after nonuniform list values");
        ++i;
        return r;
    }
    if (head == "$internalField") {
        r.is_ref = true;
        return r;
    }
    fail(ctx, "unsupported field value form '" + head + "'");
}

void collect_value_tokens(Lexer& lx, const std::string& ctx, const std::string& key, std::vector<std::string>& toks)
{
    int par = 0, brk = 0, brc = 0;
    for (;;) {
        const Token x = lx.next();
        if (x.kind == Token::End) {
            if (par != 0 || brk != 0 || brc != 0)
                fail(ctx, "unbalanced brackets in entry '" + key + "'");
            fail(ctx, "missing ';' after entry '" + key + "'");
        }
        if (x.kind == Token::Punct) {
            const char c = x.punct;
            if (c == '(') ++par;
            else if (c == ')') {
                if (par == 0) fail(ctx, "unbalanced ')' in entry '" + key + "'");
                --par;
            } else if (c == '[') ++brk;
            else if (c == ']') {
                if (brk == 0) fail(ctx, "unbalanced ']' in entry '" + key + "'");
                --brk;
            } else if (c == '{') ++brc;
            else if (c == '}') {
                if (brc == 0) fail(ctx, "unbalanced '}' in entry '" + key + "'");
                --brc;
            } else if (c == ';') {
                if (par == 0 && brk == 0 && brc == 0) return;
            }
        }
        toks.emplace_back(x.text);
    }
}

void skip_block(Lexer& lx, const std::string& ctx)
{
    int depth = 1;
    for (;;) {
        const Token x = lx.next();
        if (x.kind == Token::End) fail(ctx, "unexpected end of file inside a nested block");
        if (x.kind == Token::Punct && x.punct == '{') ++depth;
        else if (x.kind == Token::Punct && x.punct == '}') {
            --depth;
            if (depth == 0) return;
        }
    }
}

FieldData read_field_file(const std::string& path, const std::string& name, int nComp, const PolyMesh& mesh,
                          bool required)
{
    FieldData fld;
    fld.name = name;
    fld.nComp = nComp;
    fld.bc.resize(mesh.patches.size());

    if (!file_exists(path)) {
        if (required) fail(path, "required field file is missing");
        return fld;
    }
    std::string buf;
    if (!read_file(path, buf)) fail(path, "unable to read file");
    Lexer lx(buf, path);
    read_foamfile_header(lx, path);

    bool have_internal = false;
    bool have_boundary = false;
    Dict bc_dict;

    for (;;) {
        const Token k = lx.next();
        if (k.kind == Token::End) break;
        if (k.kind == Token::Punct) {
            if (k.punct == ';') continue;
            fail(path, std::string("unexpected '") + k.punct + "' at top level of field file");
        }
        const std::string key(k.text);
        const Token v = lx.next();
        if (key == "internalField") {
            std::vector<std::string> toks;
            if (!(v.kind == Token::Punct && v.punct == ';')) {
                if (v.kind == Token::Punct && v.punct == '{') fail(path, "internalField cannot be a dictionary");
                lx.seek(v.begin);
                collect_value_tokens(lx, path, key, toks);
            }
            ParsedValue pv = parse_value_tokens(toks, mesh.nCells, nComp, path + ": internalField");
            if (pv.is_ref) fail(path, "internalField cannot reference $internalField");
            if (static_cast<int>(pv.values.size()) != mesh.nCells * nComp)
                fail(path, "internalField has " + std::to_string(pv.values.size()) + " values, expected " +
                               std::to_string(mesh.nCells * nComp));
            fld.internal = std::move(pv.values);
            have_internal = true;
            continue;
        }
        if (key == "boundaryField") {
            if (!(v.kind == Token::Punct && v.punct == '{'))
                fail(path, "expected '{' after boundaryField");
            parse_dict(lx, path + ": boundaryField", bc_dict, true);
            have_boundary = true;
            continue;
        }
        // skip everything else (dimensions, note, ...)
        if (v.kind == Token::Punct && v.punct == ';') continue;
        if (v.kind == Token::Punct && v.punct == '{') {
            skip_block(lx, path);
            continue;
        }
        lx.seek(v.begin);
        std::vector<std::string> dummy;
        collect_value_tokens(lx, path, key, dummy);
    }

    if (!have_internal) fail(path, "missing internalField");
    if (!have_boundary) fail(path, "missing boundaryField");

    // Map boundaryField entries to mesh patches: exact name first, then regex match.
    std::vector<const DictNode*> assigned(mesh.patches.size(), nullptr);
    for (const DictNode& n : bc_dict) {
        if (!n.isDict || n.key.empty() || n.key[0] == '$') continue;
        bool exact = false;
        for (size_t pi = 0; pi < mesh.patches.size(); ++pi) {
            if (mesh.patches[pi].name == n.key) {
                if (assigned[pi]) fail(path, "duplicate boundaryField entry for patch '" + n.key + "'");
                assigned[pi] = &n;
                exact = true;
                break;
            }
        }
        if (exact) continue;
        for (size_t pi = 0; pi < mesh.patches.size(); ++pi) {
            if (!assigned[pi] && regex_key_match(n.key, mesh.patches[pi].name)) assigned[pi] = &n;
        }
    }
    for (size_t pi = 0; pi < mesh.patches.size(); ++pi) {
        if (assigned[pi]) continue;
        std::string names;
        for (const auto& p : mesh.patches) {
            if (!names.empty()) names += ' ';
            names += p.name;
        }
        fail(path, "boundaryField has no entry for mesh patch '" + mesh.patches[pi].name + "' (mesh patches: " +
                       names + ")");
    }

    for (size_t pi = 0; pi < mesh.patches.size(); ++pi) {
        const PolyMesh::Patch& mp = mesh.patches[pi];
        const DictNode& pn = *assigned[pi];
        PatchFieldData& out = fld.bc[pi];
        bool has_type = false;
        for (const DictNode& c : pn.sub) {
            if (c.isDict || c.key.empty() || c.key[0] == '$') continue;
            if (c.key == "type") {
                out.type = node_word(c, path);
                has_type = true;
                continue;
            }
            std::vector<double>* target = nullptr;
            int comp = nComp;
            if (c.key == "value" && out.type != "uniformFixedValue") target = &out.value;
            else if (c.key == "freestreamValue") target = &out.freestreamValue;
            else if (c.key == "inletValue") target = &out.inletValue;
            else if (c.key == "refValue") target = &out.refValue;
            else if (c.key == "p0") target = &out.refValue;   // totalPressure p0
            else if (c.key == "refGrad") target = &out.refGrad;
            else if (c.key == "gradient") target = &out.refGrad;   // fixedGradient
            else if ((c.key == "uniformValue" || (out.type == "uniformFixedValue" && c.key == "value"))) {
                // Function1 forms accepted: table ((t v) ...), constant v, bare scalar
                const auto& tk = c.toks;
                if (!tk.empty() && (tk[0] == "constant")) {
                    std::vector<std::string> t2{"uniform"};
                    for (size_t k = 1; k < tk.size(); ++k) t2.push_back(tk[k]);
                    ParsedValue pv = parse_value_tokens(t2, mp.nFaces, nComp, path + ": " + pn.key + "/" + c.key);
                    out.value = std::move(pv.values);
                    out.hasTimeTable = false;
                    continue;
                }
                if (!tk.empty() && tk[0] != "table" && tk[0] != "(" && !std::isalpha(static_cast<unsigned char>(tk[0][0]))) {
                    std::vector<std::string> t2{"uniform"};
                    for (size_t k = 0; k < tk.size(); ++k) t2.push_back(tk[k]);
                    ParsedValue pv = parse_value_tokens(t2, mp.nFaces, nComp, path + ": " + pn.key + "/" + c.key);
                    out.value = std::move(pv.values);
                    out.hasTimeTable = false;
                    continue;
                }
                if (!tk.empty() && tk[0] == "table") {
                    std::vector<double> times, vals;
                    size_t i = 1;
                    // skip to the entry list '('
                    while (i < tk.size() && tk[i] != "(") ++i;
                    ++i;  // now inside list of pairs
                    bool ok = true;
                    try {
                        while (i < tk.size() && tk[i] == "(") {
                            ++i;
                            double t0 = std::stod(tk[i++]);
                            if (!times.empty() && t0 <= times.back()) { ok = false; break; }
                            int nc = nComp;
                            std::vector<double> v;
                            if (i < tk.size() && tk[i] == "(") {
                                ++i; nc = 0;
                                while (i < tk.size() && tk[i] != ")") { v.push_back(std::stod(tk[i++])); ++nc; }
                                ++i;
                            } else {
                                v.push_back(std::stod(tk[i++])); nc = 1;
                            }
                            if (nc == nComp || (nComp == 1 && nc == 1)) {
                                times.push_back(t0);
                                for (double vv : v) vals.push_back(vv);
                            } else { ok = false; break; }
                            if (i < tk.size() && tk[i] == ")") ++i;
                            while (i < tk.size() && tk[i] == ",") ++i;
                        }
                    } catch (...) { ok = false; }
                    if (ok && !times.empty()) {
                        out.hasTimeTable = true; out.timeTableComp = nComp;
                        out.timeTableTimes = times; out.timeTableValues = vals;
                        // initial value = value at first time entry
                        std::vector<double> init(static_cast<size_t>(mp.nFaces) * nComp);
                        for (int f = 0; f < mp.nFaces; ++f)
                            for (int cc = 0; cc < nComp; ++cc)
                                init[static_cast<size_t>(f) * nComp + cc] = vals[static_cast<size_t>(cc)];
                        out.value = std::move(init);
                        continue;
                    }
                }
                target = &out.value;   // constant / bare value -> normal parse below
            }
            else if (c.key == "Ks" || c.key == "Cs") {
                auto& dst = (c.key == "Ks") ? out.Ks : out.Cs;
                double iv = 0.0;
                if (!c.toks.empty() && to_double(c.toks[0], iv)) { dst.assign(1, iv); continue; }
                target = &dst; comp = 1;
            }
            else if (c.key == "intensity") {
                double iv = 0.0;
                if (!c.toks.empty() && to_double(c.toks[0], iv)) { out.intensity.assign(1, iv); continue; }
                target = &out.intensity; comp = 1;
            }
            else if (c.key == "volumetricFlowRate" || c.key == "massFlowRate" || c.key == "meanVelocity") {
                double v0 = 0.0;
                if (!c.toks.empty() && to_double(c.toks[0], v0)) {
                    if (c.key == "meanVelocity") { out.hasMeanVelocity = true; out.meanVelocity = v0; }
                    else { out.hasFlowRate = true; out.flowRate = v0; out.flowRateMass = (c.key == "massFlowRate"); }
                    continue;
                }
            }
            else if (c.key == "valueFraction") { target = &out.valueFraction; comp = 1; }
            else if (c.key == "theta") target = &out.theta;
            else continue;
            const std::string pctx = path + ": " + pn.key + "/" + c.key;
            ParsedValue pv = parse_value_tokens(c.toks, mp.nFaces, comp, pctx);
            if (pv.is_ref) {
                // $internalField: copy the internal value of each patch face's owner cell
                pv.values.resize(static_cast<size_t>(mp.nFaces) * static_cast<size_t>(comp));
                for (int f = 0; f < mp.nFaces; ++f) {
                    const int cell = mesh.owner[static_cast<size_t>(mp.startFace + f)];
                    for (int cc = 0; cc < comp; ++cc) {
                        pv.values[static_cast<size_t>(f) * comp + cc] =
                            fld.internal[static_cast<size_t>(cell) * nComp + cc];
                    }
                }
            }
            *target = std::move(pv.values);
        }
        if (!has_type || out.type.empty()) fail(path, "patch '" + mp.name + "' has no BC 'type'");
    }

    fld.present = true;
    return fld;
}

// ---------------------------------------------------------------------------
// Settings: controlDict / dynamicMeshDict / momentumTransport / physicalProperties
// ---------------------------------------------------------------------------

void fill_force_settings(ForceSettings& f, const Dict& sub, const std::string& ctx, bool coeffs)
{
    if (const DictNode* n = find_exact(sub, "patches")) f.patches = node_word_list(*n, ctx);
    if (const DictNode* n = find_exact(sub, "rhoInf")) f.rhoInf = node_scalar(*n, ctx);
    if (const DictNode* n = find_exact(sub, "CofR")) f.CofR = node_vec3(*n, ctx);
    if (!coeffs) return;
    if (const DictNode* n = find_exact(sub, "lRef")) f.lRef = node_scalar(*n, ctx);
    if (const DictNode* n = find_exact(sub, "Aref")) f.Aref = node_scalar(*n, ctx);
    if (const DictNode* n = find_exact(sub, "liftDir")) { f.liftDir = node_vec3(*n, ctx); f.hasLiftDir = true; }
    if (const DictNode* n = find_exact(sub, "dragDir")) { f.dragDir = node_vec3(*n, ctx); f.hasDragDir = true; }
    if (const DictNode* n = find_exact(sub, "pitchAxis")) { f.pitchAxis = node_vec3(*n, ctx); f.hasPitchAxis = true; }
    if (const DictNode* n = find_exact(sub, "magUInf")) f.magUInf = node_scalar(*n, ctx);
}

void read_time_settings(FoamCase& c, const std::string& system_dir)
{
    const std::string path = system_dir + "/controlDict";
    const Dict d = read_dict_file(path, true);

    if (const DictNode* n = find_exact(d, "application")) c.time.application = node_word(*n, path);
    if (const DictNode* n = find_exact(d, "solver")) c.time.solverName = node_word(*n, path);
    if (const DictNode* n = find_exact(d, "startTime")) c.time.startTime = node_scalar(*n, path);
    if (const DictNode* n = find_exact(d, "endTime")) c.time.endTime = node_scalar(*n, path);
    if (const DictNode* n = find_exact(d, "deltaT")) c.time.deltaT = node_scalar(*n, path);
    if (const DictNode* n = find_exact(d, "adjustTimeStep")) c.time.adjustTimeStep = node_bool(*n, path);
    if (const DictNode* n = find_exact(d, "maxCo")) c.time.maxCo = node_scalar(*n, path);
    if (const DictNode* n = find_exact(d, "maxDeltaT")) c.time.maxDeltaT = node_scalar(*n, path);
    if (const DictNode* n = find_exact(d, "writeControl")) c.time.writeControl = node_word(*n, path);
    if (const DictNode* n = find_exact(d, "writeInterval")) c.time.writeInterval = node_scalar(*n, path);

    const DictNode* fns = find_exact(d, "functions");
    if (!fns || !fns->isDict) return;
    const DictNode* coeffs = nullptr;
    const DictNode* forces = nullptr;
    for (const DictNode& fn : fns->sub) {
        if (!fn.isDict) continue;
        const DictNode* ty = find_exact(fn.sub, "type");
        if (!ty) continue;
        const std::string t = node_word(*ty, path + ": functions/" + fn.key);
        if (t == "forceCoeffs" && !coeffs) coeffs = &fn;
        if (t == "forces" && !forces) forces = &fn;
        if (t == "probes" && !c.probes.enabled) {
            const DictNode* pts = find_exact(fn.sub, "points");
            if (pts) {
                c.probes.enabled = true;
                const auto& tk = pts->toks;
                size_t i = 0;
                while (i < tk.size() && tk[i] != "(") ++i;
                ++i;
                while (i < tk.size() && tk[i] == "(") {
                    ++i;
                    Vec3 p3{0, 0, 0};
                    try {
                        p3.x = std::stod(tk[i]); p3.y = std::stod(tk[i + 1]); p3.z = std::stod(tk[i + 2]);
                    } catch (...) { break; }
                    i += 3;
                    if (i < tk.size() && tk[i] == ")") ++i;
                    c.probes.points.push_back(p3);
                    while (i < tk.size() && tk[i] == ",") ++i;
                }
                if (const DictNode* fl = find_exact(fn.sub, "fields")) c.probes.fields = node_word_list(*fl, path);
            }
        }
    }
    if (coeffs) {
        c.force.enabled = true;
        fill_force_settings(c.force, coeffs->sub, path + ": functions/" + coeffs->key, true);
    } else if (forces) {
        fill_force_settings(c.force, forces->sub, path + ": functions/" + forces->key, false);
    }
}

bool declares_rotating(const Dict& d)
{
    for (const DictNode& n : d) {
        if (n.isDict) continue;
        if (n.key == "solidBodyMotionFunction" && !n.toks.empty() && n.toks[0] == "rotatingMotion") return true;
    }
    return false;
}

const DictNode* find_motion_subdict(Dict& d)
{
    for (DictNode& n : d) {
        if (!n.isDict) continue;
        if (declares_rotating(n.sub)) return &n;
        if (const DictNode* r = find_motion_subdict(n.sub)) return r;
    }
    return nullptr;
}

void parse_omega_entry(const DictNode& n, MotionSettings& m, const std::string& ctx)
{
    const auto& t = n.toks;
    if (t.empty()) fail(ctx, "omega has no value");
    if (t[0] == "table") {
        size_t i = 1;
        while (i < t.size() && t[i] != "(") ++i;
        if (i >= t.size()) fail(ctx, "omega table: missing '('");
        ++i;
        std::vector<std::pair<double, double>> tab;
        while (i < t.size() && t[i] != ")") {
            if (t[i] != "(") fail(ctx, "omega table: expected '(' at pair " + std::to_string(tab.size()));
            ++i;
            if (i + 2 >= t.size()) fail(ctx, "omega table: truncated pair");
            double tt = 0.0, ww = 0.0;
            if (!to_double(t[i], tt) || !to_double(t[i + 1], ww))
                fail(ctx, "omega table: invalid number in pair " + std::to_string(tab.size()));
            if (t[i + 2] != ")") fail(ctx, "omega table: expected ')' after pair " + std::to_string(tab.size()));
            i += 3;
            tab.emplace_back(tt, ww);
        }
        if (i >= t.size()) fail(ctx, "omega table: missing closing ')'");
        if (tab.empty()) fail(ctx, "omega table: empty table");
        m.hasOmegaTable = true;
        m.omegaTable = std::move(tab);
        return;
    }
    if (t[0] == "constant") {
        m.hasConstantOmega = true;
        m.constantOmega = node_scalar(n, ctx);
        return;
    }
    double w = 0.0;
    if (to_double(t[0], w)) {
        m.hasConstantOmega = true;
        m.constantOmega = w;
        return;
    }
    fail(ctx, "unsupported omega form '" + t[0] + "'");
}

void read_motion_settings(FoamCase& c, const std::string& constant_dir)
{
    const std::string path = constant_dir + "/dynamicMeshDict";
    if (!file_exists(path)) return;
    Dict d = read_dict_file(path, true);
    {
        // rigid translation: dynamicMeshDict with a vector `velocity (vx vy vz);`
        std::function<const DictNode*(const Dict&)> findVel = [&](const Dict& dd) -> const DictNode* {
            for (const DictNode& n : dd) {
                if (!n.isDict && n.key == "velocity") return &n;
                if (n.isDict) { if (const DictNode* r = findVel(n.sub)) return r; }
            }
            return nullptr;
        };
        if (const DictNode* v = findVel(d)) {
            c.motion.enabled = true;
            c.motion.translational = true;
            c.motion.translationVel = node_vec3(*v, path);
            return;
        }
    }
    for (const DictNode& n : d) {
        if (n.isDict && n.key == "displacementLaplacian") {
            c.motion.enabled = true;
            c.motion.displacementLaplacian = true;
            const DictNode* mp = find_exact(n.sub, "movingPatches");
            if (!mp) fail(path, "displacementLaplacian: missing movingPatches");
            c.motion.idMovingPatches = node_word_list(*mp, path);
            const DictNode* fp = find_exact(n.sub, "freePatches");
            if (fp) c.motion.dlFreePatches = node_word_list(*fp, path);
            const DictNode* pt = find_exact(n.sub, "patchTables");
            if (pt) {
                for (const DictNode& pn : pt->sub) {
                    if (!pn.isDict) continue;
                    const DictNode* tb = find_exact(pn.sub, "table");
                    std::vector<double> tt, tv;
                    if (tb) {
                        const auto& tk = tb->toks;
                        size_t i = 0;
                        if (i < tk.size() && tk[i] == "table") ++i;
                        while (i < tk.size() && tk[i] != "(") ++i;
                        ++i;
                        bool ok = true;
                        try {
                            while (i < tk.size() && tk[i] == "(") {
                                ++i;
                                const double t0 = std::stod(tk[i++]);
                                if (!tt.empty() && t0 <= tt.back()) { ok = false; break; }
                                if (i >= tk.size() || tk[i] != "(") { ok = false; break; }
                                ++i;
                                const double vx = std::stod(tk[i++]);
                                const double vy = std::stod(tk[i++]);
                                const double vz = std::stod(tk[i++]);
                                if (i < tk.size() && tk[i] == ")") ++i;
                                tt.push_back(t0); tv.push_back(vx); tv.push_back(vy); tv.push_back(vz);
                                if (i < tk.size() && tk[i] == ")") ++i;
                                while (i < tk.size() && tk[i] == ",") ++i;
                            }
                        } catch (...) { ok = false; }
                        if (!ok || tt.empty()) fail(path, "displacementLaplacian patchTables." + pn.key + ": bad table");
                    } else fail(path, "displacementLaplacian patchTables." + pn.key + ": missing table");
                    c.motion.dlPatchTableNames.push_back(pn.key);
                    c.motion.dlPatchTableTimes.push_back(tt);
                    c.motion.dlPatchTableVals.push_back(tv);
                }
            }
            const DictNode* disp = find_exact(n.sub, "displacement");
            if (!disp) fail(path, "displacementLaplacian: missing displacement");
            const auto& tk = disp->toks;
            size_t i = 0;
            if (i < tk.size() && tk[i] == "table") ++i;
            while (i < tk.size() && tk[i] != "(") ++i;
            ++i;
            bool ok = true;
            try {
                while (i < tk.size() && tk[i] == "(") {
                    ++i;
                    const double t0 = std::stod(tk[i++]);
                    if (!c.motion.idTimes.empty() && t0 <= c.motion.idTimes.back()) { ok = false; break; }
                    if (i >= tk.size() || tk[i] != "(") { ok = false; break; }
                    ++i;
                    const double vx = std::stod(tk[i++]);
                    const double vy = std::stod(tk[i++]);
                    const double vz = std::stod(tk[i++]);
                    if (i < tk.size() && tk[i] == ")") ++i;
                    c.motion.idTimes.push_back(t0);
                    c.motion.idVals.push_back(vx); c.motion.idVals.push_back(vy); c.motion.idVals.push_back(vz);
                    if (i < tk.size() && tk[i] == ")") ++i;
                    while (i < tk.size() && tk[i] == ",") ++i;
                }
            } catch (...) { ok = false; }
            if (!ok || c.motion.idTimes.empty())
                fail(path, "displacementLaplacian: bad displacement table (expect table ((t (x y z)) ...))");
            return;
        }
        if (n.isDict && n.key == "inverseDistance") {
            c.motion.enabled = true;
            c.motion.inverseDistance = true;
            const DictNode* mp = find_exact(n.sub, "movingPatches");
            if (!mp) fail(path, "inverseDistance: missing movingPatches");
            c.motion.idMovingPatches = node_word_list(*mp, path);
            const DictNode* disp = find_exact(n.sub, "displacement");
            if (!disp) fail(path, "inverseDistance: missing displacement");
            const auto& tk = disp->toks;
            size_t i = 0;
            if (i < tk.size() && tk[i] == "table") ++i;
            while (i < tk.size() && tk[i] != "(") ++i;
            ++i;
            bool ok = true;
            try {
                while (i < tk.size() && tk[i] == "(") {
                    ++i;
                    const double t0 = std::stod(tk[i++]);
                    if (!c.motion.idTimes.empty() && t0 <= c.motion.idTimes.back()) { ok = false; break; }
                    if (i >= tk.size() || tk[i] != "(") { ok = false; break; }
                    ++i;
                    Vec3 v{0, 0, 0};
                    double vx = std::stod(tk[i++]); double vy = std::stod(tk[i++]); double vz = std::stod(tk[i++]);
                    v.x = vx; v.y = vy; v.z = vz;
                    if (i < tk.size() && tk[i] == ")") ++i;
                    c.motion.idTimes.push_back(t0);
                    c.motion.idVals.push_back(v.x); c.motion.idVals.push_back(v.y); c.motion.idVals.push_back(v.z);
                    if (i < tk.size() && tk[i] == ")") ++i;
                    while (i < tk.size() && tk[i] == ",") ++i;
                }
            } catch (...) { ok = false; }
            if (!ok || c.motion.idTimes.empty())
                fail(path, "inverseDistance: bad displacement table (expect table ((t (x y z)) ...))");
            return;
        }
        if (n.isDict && n.key == "deformation") {
            c.motion.enabled = true;
            c.motion.deformation = true;
            if (const DictNode* a = find_exact(n.sub, "amplitude")) c.motion.deformAmp = node_scalar(*a, path);
            if (const DictNode* o = find_exact(n.sub, "omega")) c.motion.deformOmega = node_scalar(*o, path);
            if (const DictNode* dd = find_exact(n.sub, "direction")) c.motion.deformDir = node_vec3(*dd, path);
            return;
        }
    }
    const Dict* ms = nullptr;
    if (declares_rotating(d)) {
        ms = &d;
    } else {
        const DictNode* n = find_motion_subdict(d);
        if (n) ms = &n->sub;
    }
    if (!ms) return;

    const Dict* motion_scopes[2] = {ms, &d};
    for (const Dict* scope : motion_scopes) {
        if (const DictNode* msv = find_exact(*scope, "motionSolver")) {
            if (node_word(*msv, path) != "solidBody") return;
            break;
        }
    }

    MotionSettings& m = c.motion;
    m.enabled = true;
    const DictNode* origin = find_exact(*ms, "origin");
    if (!origin) origin = find_exact(d, "origin");
    if (origin) m.origin = node_vec3(*origin, path);
    const DictNode* axis = find_exact(*ms, "axis");
    if (!axis) axis = find_exact(d, "axis");
    if (axis) m.axis = node_vec3(*axis, path);
    const DictNode* omega = find_exact(*ms, "omega");
    if (!omega) omega = find_exact(d, "omega");
    if (omega) parse_omega_entry(*omega, m, path);
}

void read_turbulence_settings(FoamCase& c, const std::string& constant_dir)
{
    std::string path = constant_dir + "/momentumTransport";
    if (!file_exists(path)) path = constant_dir + "/turbulenceProperties";
    if (!file_exists(path)) return;
    const Dict d = read_dict_file(path, true);

    if (const DictNode* n = find_exact(d, "simulationType")) c.turbulence.simulationType = node_word(*n, path);
    if (const DictNode* n = find_exact(d, "turbulence")) c.turbulence.turbulenceOn = node_bool(*n, path);
    const std::string& sim = c.turbulence.simulationType;
    if (sim == "laminar" || sim == "off") c.turbulence.turbulenceOn = false;
    if (sim == "RAS" || sim == "LES") {
        const DictNode* node = find_exact(d, sim);
        if (node && node->isDict) {
            const DictNode* model = find_exact(node->sub, "model");
            if (!model) model = find_exact(node->sub, sim == "RAS" ? "RASModel" : "LESModel");
            if (!model) model = find_exact(node->sub, "RASModel");
            if (model) c.turbulence.model = node_word(*model, path + ": " + sim);
            if (const DictNode* tb = find_exact(node->sub, "turbulence"))
                c.turbulence.turbulenceOn = node_bool(*tb, path + ": " + sim);
        }
    }
}

void search_transport_phases(const Dict& d, TransportSettings& t, bool& got_nu, bool& got_rho, const std::string& path)
{
    if (!got_nu) {
        if (const DictNode* n = find_exact(d, "nu")) {
            t.nu = node_scalar(*n, path);
            t.hasNu = true;
            got_nu = true;
        }
    }
    if (!got_rho) {
        if (const DictNode* n = find_exact(d, "rho")) {
            t.rho = node_scalar(*n, path);
            t.hasRho = true;
            got_rho = true;
        }
    }
}

void read_transport_settings(FoamCase& c, const std::string& constant_dir)
{
    std::string path = constant_dir + "/physicalProperties";
    if (!file_exists(path)) path = constant_dir + "/transportProperties";
    if (!file_exists(path)) return;
    const Dict d = read_dict_file(path, true);

    TransportSettings& t = c.transport;
    bool got_nu = false, got_rho = false;
    search_transport_phases(d, t, got_nu, got_rho, path);
    if (!(got_nu && got_rho)) {
        // phase entries (e.g. water { nu ...; rho ...; }): take the first found values
        for (const DictNode& n : d) {
            if (!n.isDict) continue;
            search_transport_phases(n.sub, t, got_nu, got_rho, path + ": " + n.key);
            if (got_nu && got_rho) break;
        }
    }
}

// ---------------------------------------------------------------------------
// fvSchemes / fvSolution
// ---------------------------------------------------------------------------

std::string scheme_text(const Dict& d, const std::string& outer, const std::string& key, const std::string& path)
{
    const DictNode* o = find_exact(d, outer);
    if (!o || !o->isDict) return {};
    const DictNode* n = find_exact(o->sub, key);
    if (!n) {
        // regex keys such as "div(phi,U)" written quoted or patterns
        for (const DictNode& e : o->sub) {
            if (!e.isDict && e.key != key && regex_key_match(e.key, key)) {
                n = &e;
                break;
            }
        }
    }
    if (!n || n->isDict) return {};
    if (n->toks.empty()) fail(path, outer + "/" + key + " has an empty scheme");
    return join_tokens(n->toks);
}

void read_scheme_settings(FoamCase& c, const std::string& system_dir)
{
    const std::string path = system_dir + "/fvSchemes";
    const Dict d = read_dict_file(path, true);
    SchemeSettings& s = c.schemes;
    s.ddt = scheme_text(d, "ddtSchemes", "default", path);
    s.gradDefault = scheme_text(d, "gradSchemes", "default", path);
    s.gradU = scheme_text(d, "gradSchemes", "grad(U)", path);
    s.divU = scheme_text(d, "divSchemes", "div(phi,U)", path);
    s.divK = scheme_text(d, "divSchemes", "div(phi,k)", path);
    s.divOmega = scheme_text(d, "divSchemes", "div(phi,omega)", path);
    s.divEpsilon = scheme_text(d, "divSchemes", "div(phi,epsilon)", path);
    s.divNuTilda = scheme_text(d, "divSchemes", "div(phi,nuTilda)", path);
    s.divT = scheme_text(d, "divSchemes", "div(phi,T)", path);
    s.laplacian = scheme_text(d, "laplacianSchemes", "default", path);
    s.interpolation = scheme_text(d, "interpolationSchemes", "default", path);
    s.snGrad = scheme_text(d, "snGradSchemes", "default", path);
}

const DictNode* find_solver_entry(const Dict& solvers, const std::string& name)
{
    if (const DictNode* n = find_exact(solvers, name)) return n;
    for (const DictNode& n : solvers) {
        if (n.key.empty() || n.key[0] == '$') continue;
        if (regex_key_match(n.key, name)) return &n;
    }
    return nullptr;
}

void fill_solver(const DictNode* n, SolverTionSettings& out, const std::string& path)
{
    if (!n || !n->isDict) return;
    out = SolverTionSettings{};
    const std::string ctx = path + ": solvers/" + n->key;
    if (const DictNode* t = find_exact(n->sub, "tolerance")) out.tolerance = node_scalar(*t, ctx);
    if (const DictNode* t = find_exact(n->sub, "relTol")) out.relTol = node_scalar(*t, ctx);
    if (const DictNode* t = find_exact(n->sub, "maxIter")) out.maxIter = static_cast<int>(node_int(*t, ctx));
    if (const DictNode* t = find_exact(n->sub, "solver")) out.solver = node_word(*t, ctx);
    if (const DictNode* t = find_exact(n->sub, "preconditioner")) out.preconditioner = node_word(*t, ctx);
}

void read_solution_settings(FoamCase& c, const std::string& system_dir)
{
    const std::string path = system_dir + "/fvSolution";
    const Dict d = read_dict_file(path, true);
    PimpleSettings& p = c.pimple;

    const DictNode* solvers = find_exact(d, "solvers");
    if (solvers && solvers->isDict) {
        const Dict& sv = solvers->sub;
        auto lookupBase = [&](const std::string& base) -> const DictNode* {
            const DictNode* n = find_solver_entry(sv, base);
            if (!n) n = find_solver_entry(sv, base + "Final");
            return n;
        };
        auto lookupFinal = [&](const std::string& base) -> const DictNode* {
            return find_solver_entry(sv, base + "Final");
        };
        fill_solver(lookupBase("p"), p.pSolver, path);
        fill_solver(lookupBase("U"), p.uSolver, path);
        fill_solver(lookupBase("k"), p.kSolver, path);
        fill_solver(lookupBase("omega"), p.omegaSolver, path);
        fill_solver(lookupBase("epsilon"), p.epsilonSolver, path);
        fill_solver(lookupBase("nuTilda"), p.nuTildaSolver, path);
        if (p.epsilonSolver.solver.empty() && p.epsilonSolver.relTol <= 0.0) p.epsilonSolver = p.omegaSolver;
        if (p.nuTildaSolver.solver.empty() && p.nuTildaSolver.relTol <= 0.0) p.nuTildaSolver = p.kSolver;
        // Final-iteration solver settings are recorded separately: PIMPLE uses them for the
        // last corrector (often relTol 0 + a tight tolerance).
        p.pSolverFinal = p.pSolver;
        p.uSolverFinal = p.uSolver;
        p.kSolverFinal = p.kSolver;
        p.omegaSolverFinal = p.omegaSolver;
        p.epsilonSolverFinal = p.epsilonSolver;
        p.nuTildaSolverFinal = p.nuTildaSolver;
        if (lookupFinal("p")) fill_solver(lookupFinal("p"), p.pSolverFinal, path);
        if (lookupFinal("U")) fill_solver(lookupFinal("U"), p.uSolverFinal, path);
        if (lookupFinal("k")) fill_solver(lookupFinal("k"), p.kSolverFinal, path);
        if (lookupFinal("omega")) fill_solver(lookupFinal("omega"), p.omegaSolverFinal, path);
        if (lookupFinal("epsilon")) fill_solver(lookupFinal("epsilon"), p.epsilonSolverFinal, path);
        if (lookupFinal("nuTilda")) fill_solver(lookupFinal("nuTilda"), p.nuTildaSolverFinal, path);
    }

    const DictNode* pimple = find_exact(d, "PIMPLE");
    if (!pimple) {
        for (const DictNode& n : d) {
            if (n.isDict && n.key != "PIMPLE" && regex_key_match(n.key, "PIMPLE")) { pimple = &n; break; }
        }
    }
    // Steady (SIMPLE) cases: same nNonOrthogonalCorrectors / pRef keys live in a SIMPLE dict.
    const DictNode* simple = find_exact(d, "SIMPLE");
    if (!simple) {
        for (const DictNode& n : d) {
            if (n.isDict && n.key != "SIMPLE" && regex_key_match(n.key, "SIMPLE")) { simple = &n; break; }
        }
    }
    if (!pimple && simple && simple->isDict) pimple = simple;
    if (pimple && pimple->isDict) {
        const std::string ctx = path + ": PIMPLE";
        const Dict& ps = pimple->sub;
        if (const DictNode* t = find_exact(ps, "nOuterCorrectors")) p.nOuterCorrectors = static_cast<int>(node_int(*t, ctx));
        if (const DictNode* t = find_exact(ps, "nCorrectors")) p.nCorrectors = static_cast<int>(node_int(*t, ctx));
        if (const DictNode* t = find_exact(ps, "nNonOrthogonalCorrectors"))
            p.nNonOrthogonalCorrectors = static_cast<int>(node_int(*t, ctx));
        if (const DictNode* t = find_exact(ps, "consistent")) p.consistent = node_bool(*t, ctx);
        if (const DictNode* t = find_exact(ps, "correctPhi")) p.correctPhi = node_bool(*t, ctx);
        if (const DictNode* t = find_exact(ps, "correctMeshPhi")) p.correctMeshPhi = node_bool(*t, ctx);
        if (const DictNode* t = find_exact(ps, "transonic")) p.transonic = node_bool(*t, ctx);
        if (const DictNode* t = find_exact(ps, "pRefCell")) p.pRefCell = static_cast<int>(node_int(*t, ctx));
        if (const DictNode* t = find_exact(ps, "pRefValue")) p.pRefValue = node_scalar(*t, ctx);
    }
    // pRefCell / pRefValue may also sit at the top level of fvSolution
    if (const DictNode* t = find_exact(d, "pRefCell")) p.pRefCell = static_cast<int>(node_int(*t, path));
    if (const DictNode* t = find_exact(d, "pRefValue")) p.pRefValue = node_scalar(*t, path);

    const DictNode* rf = find_exact(d, "relaxationFactors");
    if (rf && rf->isDict) {
        auto relax_from = [&](const DictNode* grp, const std::string& name) -> double {
            if (!grp || !grp->isDict) return -1.0;
            if (const DictNode* t = find_exact(grp->sub, name))
                return node_scalar(*t, path + ": relaxationFactors/" + name);
            for (const DictNode& e : grp->sub) {
                if (e.isDict || e.key.empty() || e.key[0] == '$') continue;
                if (regex_key_match(e.key, name)) return node_scalar(e, path + ": relaxationFactors/" + name);
            }
            return -1.0;
        };
        // SIMPLE layout: fields { p ... } equations { U k omega ... }
        const DictNode* fields = find_exact(rf->sub, "fields");
        const DictNode* eq = find_exact(rf->sub, "equations");
        auto relax_for = [&](const std::string& name) -> double {
            double v = relax_from(eq, name);
            if (v < 0.0) v = relax_from(fields, name);
            if (v < 0.0) v = relax_from(rf, name);   // PIMPLE-style flat layout
            return v;
        };
        {
            const double v = relax_for("U"); if (v > 0.0) p.relaxU = v;
            const double vp = relax_for("p"); if (vp > 0.0) p.relaxP = vp;
            const double vk = relax_for("k"); if (vk > 0.0) p.relaxK = vk;
            const double vr = relax_for("rho"); if (vr > 0.0) p.relaxRho = vr;
            const double vo = relax_for("omega"); if (vo > 0.0) p.relaxOmega = vo;
            const double ve = relax_for("epsilon"); if (ve > 0.0) p.relaxEpsilon = ve;
            const double vn = relax_for("nuTilda"); if (vn > 0.0) p.relaxNuTilda = vn;
        }
    }
    // residualControl: dict of field -> tolerance (keys may be regex such as "(k|omega)")
    const DictNode* rc = find_exact(d, "residualControl");
    if (!rc && pimple && pimple->isDict) rc = find_exact(pimple->sub, "residualControl");
    if (rc && rc->isDict) {
        for (const DictNode& e : rc->sub) {
            if (e.isDict || e.key.empty() || e.key[0] == '$') continue;
            const double v = node_scalar(e, path + ": residualControl/" + e.key);
            if (regex_key_match(e.key, "p")) { p.hasResidualControl = true; p.residP = v; }
            else if (regex_key_match(e.key, "U")) { p.hasResidualControl = true; p.residU = v; }
            else if (regex_key_match(e.key, "k")) { p.hasResidualControl = true; p.residK = v; }
            else if (regex_key_match(e.key, "omega")) { p.hasResidualControl = true; p.residOmega = v; }
            else if (regex_key_match(e.key, "epsilon")) { p.hasResidualControl = true; p.residEpsilon = v; }
            else if (regex_key_match(e.key, "nuTilda")) { p.hasResidualControl = true; p.residNuTilda = v; }
            else if (regex_key_match(e.key, "T")) { p.hasResidualControl = true; p.residT = v; }
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

FoamCase readFoamCase(const std::string& caseDir, const std::string& timeName)
{
    FoamCase c;
    std::string dir = caseDir;
    while (!dir.empty() && (dir.back() == '/' || dir.back() == '\\')) dir.pop_back();
    if (dir.empty()) fail("readFoamCase", "empty case directory");
    c.caseDir = dir;
    c.timeName = timeName;

    const std::string constantDir = dir + "/constant";
    const std::string meshDir = constantDir + "/polyMesh";
    const std::string systemDir = dir + "/system";
    const std::string timeDir = dir + "/" + timeName;

    std::error_code ec;
    if (!std::filesystem::is_directory(meshDir, ec))
        fail(meshDir, "missing constant/polyMesh directory in case '" + dir + "'");
    if (!std::filesystem::is_directory(timeDir, ec))
        fail(timeDir, "missing time directory '" + timeName + "' in case '" + dir + "'");

    PolyMesh& m = c.mesh;
    read_points(meshDir + "/points", m);
    read_faces(meshDir + "/faces", m);

    {
        std::vector<long long> own;
        read_label_list(meshDir + "/owner", own, "owner");
        if (own.size() != static_cast<size_t>(m.nFaces))
            fail(meshDir + "/owner", "owner has " + std::to_string(own.size()) + " entries, faces has " +
                                           std::to_string(m.nFaces));
        m.owner.resize(own.size());
        for (size_t i = 0; i < own.size(); ++i) {
            if (own[i] < 0 || own[i] > (1ll << 30)) fail(meshDir + "/owner", "owner label out of range");
            m.owner[i] = static_cast<int>(own[i]);
        }
    }
    {
        std::vector<long long> nb;
        read_label_list(meshDir + "/neighbour", nb, "neighbour");
        // Some writers pad the neighbour list to the face count with trailing -1
        // sentinels (the U3_k020 case does this: 76238 entries, 36994 valid).
        size_t end = nb.size();
        while (end > 0 && nb[end - 1] == -1) --end;
        for (size_t i = 0; i < end; ++i) {
            if (nb[i] < 0 || nb[i] > (1ll << 30))
                fail(meshDir + "/neighbour", "invalid neighbour label at index " + std::to_string(i));
            m.neighbour.push_back(static_cast<int>(nb[i]));
        }
    }
    read_boundary(meshDir + "/boundary", m);
    merge_cyclic_patches(m, meshDir);
    read_face_shift(meshDir + "/faceShift", m);
    bool anyCyclicPatch = false;
    for (const auto& pp : m.patches) if (pp.type == "cyclic") { anyCyclicPatch = true; break; }
    if (!anyCyclicPatch) read_face_rot(meshDir + "/faceRot", m);
    read_cell_zones(meshDir + "/cellZones", m);
    finalize_topology(m, meshDir);
    compute_ami_weights(m, meshDir);

    c.U = read_field_file(timeDir + "/U", "U", 3, m, true);
    c.p = read_field_file(timeDir + "/p", "p", 1, m, true);
    c.k = read_field_file(timeDir + "/k", "k", 1, m, false);
    c.omega = read_field_file(timeDir + "/omega", "omega", 1, m, false);
    c.epsilon = read_field_file(timeDir + "/epsilon", "epsilon", 1, m, false);
    c.nut = read_field_file(timeDir + "/nut", "nut", 1, m, false);
    c.nuTilda = read_field_file(timeDir + "/nuTilda", "nuTilda", 1, m, false);
    c.T = read_field_file(timeDir + "/T", "T", 1, m, false);

    read_time_settings(c, systemDir);
    read_motion_settings(c, constantDir);
    read_turbulence_settings(c, constantDir);
    read_transport_settings(c, constantDir);
    read_scheme_settings(c, systemDir);
    read_solution_settings(c, systemDir);
    {
        const Dict d = read_dict_file(constantDir + "/temperatureProperties", false);
        if (const DictNode* v = find_exact(d, "alpha")) c.alphaT = node_scalar(*v, "temperatureProperties");
        if (const DictNode* v = find_exact(d, "beta")) c.beta = node_scalar(*v, "temperatureProperties");
        if (const DictNode* v = find_exact(d, "TRef")) c.TRef = node_scalar(*v, "temperatureProperties");
        const Dict gd = read_dict_file(constantDir + "/g", false);
        if (const DictNode* v = find_exact(gd, "value")) c.gravity = node_vec3(*v, "constant/g");
        c.haveBuoy = c.T.present && c.beta != 0.0;
    }
    {
        const Dict d = read_dict_file(constantDir + "/thermophysicalProperties", false);
        // flat or nested: accept R, Cp, molWeight (R = 8314.46/molWeight) anywhere in the tree
        std::function<const DictNode*(const Dict&, const char*)> findAny = [&](const Dict& dd, const char* key) -> const DictNode* {
            for (const DictNode& n : dd) {
                if (!n.isDict && n.key == key) return &n;
                if (n.isDict) { if (const DictNode* r = findAny(n.sub, key)) return r; }
            }
            return nullptr;
        };
        if (const DictNode* v = findAny(d, "R")) { c.Rgas = node_scalar(*v, "thermophysicalProperties"); c.haveThermo = true; }
        if (const DictNode* v = findAny(d, "Cp")) c.Cp = node_scalar(*v, "thermophysicalProperties");
        if (const DictNode* v = findAny(d, "pAbs")) c.pAbs = node_scalar(*v, "thermophysicalProperties");
        if (!c.haveThermo) {
            if (const DictNode* v = findAny(d, "molWeight")) { c.Rgas = 8314.462618 / node_scalar(*v, "thermophysicalProperties"); c.haveThermo = true; }
        }
    }

    // constant/fvOptions: minimal box momentum source subset
    {
        const Dict d = read_dict_file(constantDir + "/fvOptions", false);
        for (const DictNode& n : d) {
            if (!n.isDict || n.key.empty() || n.key[0] == '$') continue;
            MomentumSourceSettings s; s.name = n.key;
            const std::string ctx = "fvOptions:" + n.key;
            if (const DictNode* t = find_exact(n.sub, "type")) s.type = node_word(*t, ctx);
            if (const DictNode* v = find_exact(n.sub, "cellZone")) s.cellZone = node_word(*v, ctx);
            if (const DictNode* v = find_exact(n.sub, "boxMin")) s.boxMin = node_vec3(*v, ctx);
            if (const DictNode* v = find_exact(n.sub, "boxMax")) s.boxMax = node_vec3(*v, ctx);
            if (const DictNode* v = find_exact(n.sub, "force")) s.force = node_vec3(*v, ctx);
            if (s.type == "momentumSource") c.sources.push_back(s);
            if (s.type == "porousSource") {
                PorousSourceSettings ps; ps.name = n.key;
                if (const DictNode* v = find_exact(n.sub, "cellZone")) ps.cellZone = node_word(*v, ctx);
                if (const DictNode* v = find_exact(n.sub, "boxMin")) ps.boxMin = node_vec3(*v, ctx);
                if (const DictNode* v = find_exact(n.sub, "boxMax")) ps.boxMax = node_vec3(*v, ctx);
                if (const DictNode* v = find_exact(n.sub, "d")) ps.d = node_scalar(*v, ctx);
                if (const DictNode* v = find_exact(n.sub, "f")) ps.f = node_scalar(*v, ctx);
                c.porous.push_back(ps);
            }
            if (s.type == "fanSource" || s.type == "porousJumpSource") {
                FanSourceSettings fs; fs.name = n.key;
                fs.isJump = (s.type == "porousJumpSource");
                if (const DictNode* v = find_exact(n.sub, "cellZone")) fs.cellZone = node_word(*v, ctx);
                if (const DictNode* v = find_exact(n.sub, "boxMin")) fs.boxMin = node_vec3(*v, ctx);
                if (const DictNode* v = find_exact(n.sub, "boxMax")) fs.boxMax = node_vec3(*v, ctx);
                if (const DictNode* v = find_exact(n.sub, "axis")) fs.axis = node_vec3(*v, ctx);
                if (const DictNode* v = find_exact(n.sub, "area")) fs.area = node_scalar(*v, ctx);
                if (const DictNode* v = find_exact(n.sub, "dp0")) fs.dp0 = node_scalar(*v, ctx);
                if (const DictNode* v = find_exact(n.sub, "dp1")) fs.dp1 = node_scalar(*v, ctx);
                if (const DictNode* v = find_exact(n.sub, "dp2")) fs.dp2 = node_scalar(*v, ctx);
                if (const DictNode* v = find_exact(n.sub, "d")) fs.d = node_scalar(*v, ctx);
                if (const DictNode* v = find_exact(n.sub, "f")) fs.f = node_scalar(*v, ctx);
                c.fan.push_back(fs);
            }
        }
    }

    return c;
}

// ---------------------------------------------------------------------------
// VOF / two-phase case reader (additive, used by gpufvm)
// ---------------------------------------------------------------------------
VofCaseData readVofCase(const std::string& caseDir, const std::string& timeName)
{
    VofCaseData c;
    std::string dir = caseDir;
    while (!dir.empty() && (dir.back() == '/' || dir.back() == '\\')) dir.pop_back();
    if (dir.empty()) fail("readVofCase", "empty case directory");
    c.caseDir = dir;
    c.timeName = timeName;
    const std::string constantDir = dir + "/constant";
    const std::string meshDir = constantDir + "/polyMesh";
    const std::string systemDir = dir + "/system";
    const std::string timeDir = dir + "/" + timeName;

    auto lower = [](std::string s) {
        for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        return s;
    };
    auto toks_to_doubles = [](const std::vector<std::string>& toks) {
        std::vector<double> out;
        for (const auto& t : toks) {
            double v = 0.0;
            if (to_double(t, v)) out.push_back(v);
        }
        return out;
    };

    PolyMesh& m = c.mesh;
    read_points(meshDir + "/points", m);
    read_faces(meshDir + "/faces", m);
    {
        std::vector<long long> own;
        read_label_list(meshDir + "/owner", own, "owner");
        if (own.size() != static_cast<size_t>(m.nFaces))
            fail(meshDir + "/owner", "owner count mismatch");
        m.owner.resize(own.size());
        for (size_t i = 0; i < own.size(); ++i) m.owner[i] = static_cast<int>(own[i]);
    }
    {
        std::vector<long long> nb;
        read_label_list(meshDir + "/neighbour", nb, "neighbour");
        size_t end = nb.size();
        while (end > 0 && nb[end - 1] == -1) --end;
        for (size_t i = 0; i < end; ++i) m.neighbour.push_back(static_cast<int>(nb[i]));
    }
    read_boundary(meshDir + "/boundary", m);
    finalize_topology(m, meshDir);

    // controlDict
    {
        const Dict d = read_dict_file(systemDir + "/controlDict", true);
        auto sc = [&](const char* k, double& out) {
            if (const DictNode* n = find_exact(d, k)) out = node_scalar(*n, "controlDict");
        };
        auto bo = [&](const char* k, bool& out) {
            if (const DictNode* n = find_exact(d, k)) out = node_bool(*n, "controlDict");
        };
        sc("startTime", c.ctrl.startTime);
        sc("endTime", c.ctrl.endTime);
        sc("deltaT", c.ctrl.deltaT);
        sc("maxCo", c.ctrl.maxCo);
        sc("maxAlphaCo", c.ctrl.maxAlphaCo);
        sc("maxDeltaT", c.ctrl.maxDeltaT);
        bo("adjustTimeStep", c.ctrl.adjustTimeStep);
    }
    // fvSolution: PIMPLE + alpha controls
    {
        const Dict d = read_dict_file(systemDir + "/fvSolution", false);
        if (const DictNode* p = find_exact(d, "PIMPLE")) {
            if (p->isDict) {
                auto gi = [&](const char* k, int& out) {
                    if (const DictNode* n = find_exact(p->sub, k)) out = static_cast<int>(node_int(*n, "fvSolution:PIMPLE"));
                };
                auto gd = [&](const char* k, double& out) {
                    if (const DictNode* n = find_exact(p->sub, k)) out = node_scalar(*n, "fvSolution:PIMPLE");
                };
                gi("nOuterCorrectors", c.ctrl.nOuter);
                gi("nCorrectors", c.ctrl.nCorr);
                if (const DictNode* n = find_exact(p->sub, "momentumPredictor"))
                    c.ctrl.momentumPredictor = node_bool(*n, "fvSolution:PIMPLE");
                gi("nNonOrthogonalCorrectors", c.ctrl.nNonOrth);
                gi("pRefCell", c.ctrl.pRefCell);
                gd("pRefValue", c.ctrl.pRefValue);
            }
        }
        const DictNode* ac = find_exact(d, "alphaControls");
        if (!ac) {
            if (const DictNode* sv = find_exact(d, "solvers")) {
                if (sv->isDict) {
                    for (const DictNode& n : sv->sub) {
                        if (n.isDict && n.key.rfind("alpha", 0) == 0) { ac = &n; break; }
                    }
                }
            }
        }
        if (ac && ac->isDict) {
            if (const DictNode* n = find_exact(ac->sub, "nAlphaCorr")) c.ctrl.nAlphaCorr = static_cast<int>(node_int(*n, "alphaControls"));
            if (const DictNode* n = find_exact(ac->sub, "nAlphaSubCycles")) c.ctrl.nAlphaSubCycles = static_cast<int>(node_int(*n, "alphaControls"));
            if (const DictNode* n = find_exact(ac->sub, "cAlpha")) c.ctrl.cAlpha = node_scalar(*n, "alphaControls");
        }
    }
    // phaseProperties: phase list + sigma
    std::string phase1 = "water";
    {
        const Dict d = read_dict_file(constantDir + "/phaseProperties", true);
        if (const DictNode* n = find_exact(d, "phases")) {
            std::vector<std::string> ws = node_word_list(*n, "phaseProperties:phases");
            if (!ws.empty()) phase1 = ws[0];
        }
        if (const DictNode* s = find_exact(d, "sigma")) c.ctrl.sigma = node_scalar(*s, "phaseProperties:sigma");
    }
    // gravity
    {
        const Dict d = read_dict_file(constantDir + "/g", false);
        if (const DictNode* v = find_exact(d, "value")) {
            const std::vector<double> vals = toks_to_doubles(v->toks);
            if (vals.size() >= 3) c.ctrl.g = Vec3{vals[0], vals[1], vals[2]};
        }
    }
    // phase 2 (air) properties: try physicalProperties.air, else any other phase file
    {
        std::vector<std::string> files;
        if (file_exists(constantDir + "/physicalProperties.air"))
            files.push_back("physicalProperties.air");
        for (const auto& e : std::filesystem::directory_iterator(constantDir)) {
            const std::string fn = e.path().filename().string();
            if (fn.rfind("physicalProperties.", 0) == 0 && fn != "physicalProperties." + phase1 && fn != "physicalProperties.air")
                files.push_back(fn);
        }
        if (!files.empty()) {
            const Dict d = read_dict_file(constantDir + "/" + files[0], false);
            if (const DictNode* n = find_exact(d, "rho")) c.ctrl.rho2 = node_scalar(*n, files[0]);
            if (const DictNode* n = find_exact(d, "nu")) c.ctrl.nu2 = node_scalar(*n, files[0]);
        }
    }
    c.rheo.nuC = c.ctrl.nu2;
    // phase 1 (water/paste): density, base viscosity, rheology coefficients
    {
        const std::string p = constantDir + "/physicalProperties." + phase1;
        const Dict d = read_dict_file(p, true);
        if (const DictNode* n = find_exact(d, "viscosityModel")) c.rheo.model = node_word(*n, p);
        if (const DictNode* n = find_exact(d, "rho")) c.ctrl.rho1 = node_scalar(*n, p);
        if (const DictNode* n = find_exact(d, "nu")) c.ctrl.nu1 = node_scalar(*n, p);
        const DictNode* co = nullptr;
        for (const DictNode& n : d) {
            if (n.isDict && n.key.find("Coeffs") != std::string::npos) { co = &n; break; }
        }
        auto gs = [&](const char* k, double& out) {
            const DictNode* n = co ? find_exact(co->sub, k) : find_exact(d, k);
            if (n) out = node_scalar(*n, p);
        };
        gs("nuL", c.rheo.nuL);
        gs("phiMax", c.rheo.phiMax);
        gs("q", c.rheo.q);
        gs("phi0", c.rheo.phi0);
        gs("tau0", c.rheo.tau0);
        gs("kHB", c.rheo.kHB);
        gs("nHB", c.rheo.nHB);
        gs("nuMax", c.rheo.nuMax);
        gs("srMin", c.rheo.srMin);
        gs("jumpRatio", c.rheo.jumpRatio);
        gs("gammaOffRatio", c.rheo.gammaOffRatio);
        gs("tauLambda", c.rheo.tauLambda);
        gs("relaxFactor", c.rheo.relaxFactor);
        gs("sigmaC", c.rheo.sigmaC);
        gs("rbCoeff", c.rheo.rbCoeff);
        gs("srRB", c.rheo.srRB);
        gs("lamA", c.rheo.lamA);
        gs("lamM", c.rheo.lamM);
        if (const DictNode* n = co ? find_exact(co->sub, "jumpSwitch") : find_exact(d, "jumpSwitch"))
            c.rheo.jumpSwitch = node_bool(*n, p);
        if (const DictNode* n = co ? find_exact(co->sub, "lambdaTransport") : find_exact(d, "lambdaTransport"))
            c.rheo.lambdaTransport = node_bool(*n, p);
        if (const DictNode* n = co ? find_exact(co->sub, "jumpTrigger") : find_exact(d, "jumpTrigger")) {
            const std::string t = lower(node_word(*n, p));
            c.rheo.stressTrigger = (t == "stress");
        }
        const DictNode* gp = co ? find_exact(co->sub, "gammaCTablePhi") : find_exact(d, "gammaCTablePhi");
        const DictNode* gl = co ? find_exact(co->sub, "gammaCTableLn") : find_exact(d, "gammaCTableLn");
        if (gp) c.rheo.gammaCTablePhi = toks_to_doubles(gp->toks);
        if (gl) c.rheo.gammaCTableLn = toks_to_doubles(gl->toks);
    }
    c.rheo.rho = c.ctrl.rho1;
    c.rheo.nu = c.ctrl.nu1;
    if (c.rheo.model == "constant") { c.ctrl.nu1 = c.ctrl.nu1; }

    // fields
    c.U = read_field_file(timeDir + "/U", "U", 3, m, true);
    c.pRgh = read_field_file(timeDir + "/p_rgh", "p_rgh", 1, m, true);
    c.alpha = read_field_file(timeDir + "/alpha." + phase1, "alpha." + phase1, 1, m, true);
    c.lambda = read_field_file(timeDir + "/lambdaDST", "lambdaDST", 1, m, false);

    // rotatingWallVelocity patches: origin / axis / omega table from the U boundaryField
    {
        const Dict ud = read_dict_file(timeDir + "/U", false);
        if (const DictNode* bf = find_exact(ud, "boundaryField")) {
            if (bf->isDict) {
                for (const DictNode& pn : bf->sub) {
                    if (!pn.isDict) continue;
                    const DictNode* ty = find_exact(pn.sub, "type");
                    if (!ty) continue;
                    if (lower(node_word(*ty, "U:boundaryField")) != "rotatingwallvelocity") continue;
                    VofRotatingWall rw;
                    rw.patchName = pn.key;
                    if (const DictNode* o = find_exact(pn.sub, "origin")) {
                        const auto vv = toks_to_doubles(o->toks);
                        if (vv.size() >= 3) rw.origin = Vec3{vv[0], vv[1], vv[2]};
                    }
                    if (const DictNode* a = find_exact(pn.sub, "axis")) {
                        const auto vv = toks_to_doubles(a->toks);
                        if (vv.size() >= 3) rw.axis = Vec3{vv[0], vv[1], vv[2]};
                    }
                    const DictNode* om = find_exact(pn.sub, "omega");
                    if (om && om->isDict) {
                        const DictNode* vals = find_exact(om->sub, "values");
                        if (!vals) vals = find_exact(om->sub, "value");
                        if (vals) {
                            if (std::getenv("GPUFVM_DEBUG_U")) {
                                std::fprintf(stderr, "omega values toks (%zu):", vals->toks.size());
                                for (size_t q = 0; q < vals->toks.size(); ++q) std::fprintf(stderr, " [%d:%s]", (int)q, vals->toks[q].c_str());
                                std::fprintf(stderr, "\n");
                            }
                            std::vector<double> nums = toks_to_doubles(vals->toks);
                            if (nums.size() % 2 == 1) nums.erase(nums.begin());   // OpenFOAM table may carry a leading list count
                            if (std::getenv("GPUFVM_DEBUG_U")) {
                                std::fprintf(stderr, "omega nums (%zu):", nums.size());
                                for (size_t q = 0; q < nums.size() && q < 8; ++q) std::fprintf(stderr, " %.6g", nums[q]);
                                std::fprintf(stderr, "\n");
                            }
                            for (size_t i = 0; i + 1 < nums.size(); i += 2) {
                                rw.times.push_back(nums[i]);
                                rw.omegas.push_back(nums[i + 1]);
                            }
                        }
                    }
                    c.rotatingWalls.push_back(std::move(rw));
                }
            }
        }
    }
    return c;
}

}  // namespace fvmcfd
