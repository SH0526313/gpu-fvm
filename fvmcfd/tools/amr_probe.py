#!/usr/bin/env python3
"""amr_probe.py - standalone diagnostic for hanging-node (polyhedron) cells after
selective AMR refine.

Reads an OpenFOAM ASCII polyMesh (constant/polyMesh/{points,faces,owner,neighbour,
boundary}) with pure Python topology reconstruction. No fvmcfd dependency.

For every cell: counts faces, classifies hex (6 quads) vs polyhedron (>6 faces or
hanging sub-faces). For polyhedron cells: groups coplanar quad sub-faces by
vertex->face multiplicity (corner=1, edge-mid=2, face-centre=4), merges the 4
sub-faces of a refined side into one logical face, applies geometric checks
(coplanarity, 4-corner mean vs sub-face centre, area sum vs logical face area),
then checks 6 logical faces / 8 logical corner vertices / 12 logical edges with
each edge shared by 2 logical faces.

Usage:
  python tools/amr_probe.py <case_dir> [--json out.json] [--verbose]
"""
import argparse, collections, json, math, os, re, sys

TOL_REL = 1e-6  # relative geometric tolerance against mesh bounding-box diagonal


def _read_list(path):
    s = open(path, "r", errors="replace").read()
    i = s.find("("); j = s.rfind(")")
    if i < 0 or j < 0 or j <= i:
        raise ValueError("no list body in %s" % path)
    return s[i + 1:j]


def _read_int_list(path):
    return [int(x) for x in _read_list(path).split()]


def _parse_faces(path):
    out = []
    for m in re.finditer(r"(\d+)\(([^)]*)\)", _read_list(path)):
        out.append([int(x) for x in m.group(2).split()])
    return out


def _parse_points(path):
    out = []
    for m in re.finditer(r"\(([-0-9.eE+]+) ([-0-9.eE+]+) ([-0-9.eE+]+)\)",
                         _read_list(path)):
        out.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))
    return out


def parse_boundary(path):
    s = open(path, "r", errors="replace").read()
    s = re.sub(r"FoamFile\s*\{[^}]*\}", "", s)
    i = s.find("("); j = s.rfind(")")
    body = s[i + 1:j]
    patches = []
    for m in re.finditer(r"(\w+)\s*\{([^}]*)\}", body):
        name, b = m.group(1), m.group(2)
        def _f(key, default=None):
            mm = re.search(key + r"\s+([^;]+);", b)
            return mm.group(1).strip() if mm else default
        patches.append({"name": name, "type": _f("type", ""),
                        "startFace": int(_f("startFace", "0")),
                        "nFaces": int(_f("nFaces", "0"))})
    return patches


def parse_mesh(case):
    pm = os.path.join(case, "constant", "polyMesh")
    mesh = {
        "points": _parse_points(os.path.join(pm, "points")),
        "faces": _parse_faces(os.path.join(pm, "faces")),
        "owner": _read_int_list(os.path.join(pm, "owner")),
        "neighbour": _read_int_list(os.path.join(pm, "neighbour")),
        "boundary": parse_boundary(os.path.join(pm, "boundary")),
    }
    mesh["n_cells"] = max(mesh["owner"]) + 1 if mesh["owner"] else 0
    return mesh


def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def _dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def _norm(a): return math.sqrt(_dot(a, a))


def face_normal_centroid(verts, pts):
    """Newell normal (unit, un-oriented) and vertex-mean centroid."""
    cx = cy = cz = 0.0
    n = len(verts)
    nv = [0.0, 0.0, 0.0]
    for k in range(n):
        a = pts[verts[k]]; b = pts[verts[(k + 1) % n]]
        nv[0] += (a[1] - b[1]) * (a[2] + b[2])
        nv[1] += (a[2] - b[2]) * (a[0] + b[0])
        nv[2] += (a[0] - b[0]) * (a[1] + b[1])
        cx += a[0]; cy += a[1]; cz += a[2]
    L = _norm(nv)
    if L < 1e-30:
        return (0.0, 0.0, 0.0), (cx/n, cy/n, cz/n)
    return (nv[0]/L, nv[1]/L, nv[2]/L), (cx/n, cy/n, cz/n)


def _canonical_plane(n, c):
    """Orientation-free plane key: canonical normal (largest-|component| axis
    positive) and plane offset d = n.c."""
    nv = list(n)
    # pick dominant axis -> positive
    ax = max(range(3), key=lambda k: abs(nv[k]))
    if nv[ax] < 0:
        nv = [-x for x in nv]
    d = sum(nv[k] * c[k] for k in range(3))
    return (nv[0], nv[1], nv[2], d)


def _order_cyclic(vs, pts, normal):
    """Order coplanar vertices cyclically around their centroid (normal = plane normal)."""
    if len(vs) < 3:
        return list(vs)
    c = [sum(pts[v][i] for v in vs) / len(vs) for i in range(3)]
    nv = normal
    # build an orthonormal in-plane basis
    a = (1.0, 0.0, 0.0) if abs(nv[0]) < 0.9 else (0.0, 1.0, 0.0)
    u = _cross(nv, a)
    lu = _norm(u)
    u = (u[0]/lu, u[1]/lu, u[2]/lu)
    w = _cross(nv, u)
    def ang(v):
        r = _sub(pts[v], c)
        return math.atan2(_dot(r, w), _dot(r, u))
    return sorted(vs, key=ang)


def _polygon_area(verts, pts):
    n = len(verts)
    if n < 3:
        return 0.0
    s = [0.0, 0.0, 0.0]
    for k in range(1, n - 1):
        a = pts[verts[k]]; b = pts[verts[k + 1]]
        cr = _cross(_sub(a, pts[verts[0]]), _sub(b, pts[verts[0]]))
        s = [s[0] + cr[0], s[1] + cr[1], s[2] + cr[2]]
    return 0.5 * _norm(s)


def _coord_key(p, tol):
    # coarse quantization to identify coincident vertex positions
    q = 1.0 / tol
    return (int(round(p[0] * q)), int(round(p[1] * q)), int(round(p[2] * q)))


def classify_polyhedron(cell, cfaces, faces, pts, tol, diag):
    """Try to classify one polyhedron cell as a logical hex.

    Returns dict: ok (bool), k (int refined sides), reason (str or None),
    logical_vertices (int), logical_edges (int), edge_share_ok (bool),
    corner_ids (list), corner_ids_unique (bool), details.
    """
    res = {"ok": False, "k": 0, "reason": None, "logical_faces": 0,
           "logical_vertices": 0, "logical_edges": 0, "edge_share_ok": False,
           "corner_ids": 0, "corner_ids_unique": False}
    # collect planes of the cell's faces
    groups = []  # each: {"n": canon_normal, "d": offset, "faces": [face ids]}
    for f in cfaces[cell]:
        vs = faces[f]
        n, c = face_normal_centroid(vs, pts)
        if _norm(n) < 1e-12:
            res["reason"] = "degenerate_face"
            return res
        pl = _canonical_plane(n, c)
        placed = False
        for g in groups:
            # same plane? parallel normals and same offset
            if (abs(_dot(pl[:3], g["n"])) > 1.0 - 1e-8 and
                    abs(pl[3] - g["d"]) <= tol * max(1.0, diag)):
                g["faces"].append(f)
                placed = True
                break
        if not placed:
            groups.append({"n": pl[:3], "d": pl[3], "faces": [f]})
    if len(groups) != 6:
        res["reason"] = "plane_groups_%d" % len(groups)
        return res
    # per-group validation
    corners_by_group = []
    for g in groups:
        gf = g["faces"]
        # reject non-quad sub-faces
        if any(len(faces[f]) != 4 for f in gf):
            res["reason"] = "non_quad_subface"
            return res
        # coplanarity residual
        gn = g["n"]; gd = g["d"]
        if any(abs(_dot(gn, pts[v]) - gd) > 10.0 * tol * max(1.0, diag)
               for f in gf for v in faces[f]):
            res["reason"] = "coplanarity_residual"
            return res
        m = len(gf)
        if m == 1:
            cverts = list(faces[gf[0]])
            g["k_sub"] = 1
        elif m == 4:
            g["k_sub"] = 4
            # vertex -> how many sub-faces of this group hold it
            cnt = collections.Counter()
            cmap = {}
            for f in gf:
                for v in faces[f]:
                    key = _coord_key(pts[v], tol)
                    cnt[key] += 1
                    cmap.setdefault(key, []).append((f, v))
            ckeys = [k for k, c in cnt.items() if c == 1]
            if len(ckeys) != 4:
                res["reason"] = "subface_corner_count_%d" % len(ckeys)
                return res
            # corner ids: the unique vertex id at each corner position
            cids = []
            for k in ckeys:
                cids.append(cmap[k][0][1])
            cverts = cids
            # 4-corner mean vs the multiplicity-4 centre vertex
            cmean = [sum(pts[v][i] for v in cverts) / 4.0 for i in range(3)]
            centres = [cmap[k][0][1] for k, c in cnt.items() if c == 4]
            if len(centres) != 1:
                res["reason"] = "subface_centre_count_%d" % len(centres)
                return res
            if _norm(_sub(pts[centres[0]], cmean)) > 10.0 * tol * max(1.0, diag):
                res["reason"] = "subface_centre_off_mean"
                return res
            # area sum equals logical quad area (corners sorted cyclically)
            asub = sum(_polygon_area(faces[f], pts) for f in gf)
            alog = _polygon_area(_order_cyclic(cverts, pts, gn), pts)
            if abs(asub - alog) > 1e-4 * max(1e-12, alog):
                res["reason"] = "area_mismatch"
                return res
            # edge midpoints (mult 2) count must be 4
            if len([k for k, c in cnt.items() if c == 2]) != 4:
                res["reason"] = "subface_edge_mid_count"
                return res
        else:
            res["reason"] = "subface_count_%d" % m
            return res
        corners_by_group.append(cverts)
    res["k"] = sum(1 for g in groups if g["k_sub"] == 4)
    res["logical_faces"] = len(groups)
    # logical vertices: corner vertex ids deduped (should be 8)
    vset = set()
    for cg in corners_by_group:
        for v in cg:
            vset.add(v)
    res["logical_vertices"] = len(vset)
    res["corner_ids"] = len(vset)
    res["corner_ids_unique"] = (len(vset) == 8)
    # logical edges: corners pairs. On a coarse (1-subface) side the quad ring gives
    # the 4 edges directly. On a refined (4-subface) side each sub-face only touches
    # ONE corner, so the logical edge is recovered through the edge-midpoint vertex
    # (multiplicity 2): the two sub-face half-edges corner-mid / mid-corner pair up.
    edge_set = set()
    edge_inc = collections.Counter()
    for g, cverts in zip(groups, corners_by_group):
        cset = set(cverts)
        e_local = set()
        if g.get("k_sub", len(g["faces"])) == 1:
            vs = faces[g["faces"][0]]
            for i in range(len(vs)):
                a, b = vs[i], vs[(i + 1) % len(vs)]
                if a in cset and b in cset and a != b:
                    e_local.add((min(a, b), max(a, b)))
        else:
            mid_to_corners = collections.defaultdict(set)
            for f in g["faces"]:
                vs = faces[f]
                for i in range(len(vs)):
                    a, b = vs[i], vs[(i + 1) % len(vs)]
                    if a in cset and b not in cset:
                        mid_to_corners[b].add(a)
                    elif b in cset and a not in cset:
                        mid_to_corners[a].add(b)
            for mid, cs in mid_to_corners.items():
                if len(cs) == 2:
                    a, b = sorted(cs)
                    e_local.add((a, b))
        for e in e_local:
            edge_set.add(e)
            edge_inc[e] += 1
    res["logical_edges"] = len(edge_set)
    res["edge_share_ok"] = (len(edge_set) == 12 and
                            all(v == 2 for v in edge_inc.values()))
    if res["logical_vertices"] != 8:
        res["reason"] = "logical_vertices_%d" % res["logical_vertices"]
        return res
    if not res["edge_share_ok"]:
        res["reason"] = "logical_edges_%d" % len(edge_set)
        return res
    res["ok"] = True
    return res


def analyze_case(case):
    mesh = parse_mesh(case)
    pts = mesh["points"]
    faces = mesh["faces"]
    own = mesh["owner"]
    nb = mesh["neighbour"]
    nC = mesh["n_cells"]
    nInt = len(nb)
    cfaces = [[] for _ in range(nC)]
    for f in range(len(faces)):
        cfaces[own[f]].append(f)
        if f < nInt:
            cfaces[nb[f]].append(f)
    # bounding box diagonal for backtrack scale? diagonal
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]; zs = [p[2] for p in pts]
    diag = math.sqrt((max(xs)-min(xs))**2 + (max(ys)-min(ys))**2 + (max(zs)-min(zs))**2)
    tol = TOL_REL * max(1.0, diag)
    nf_hist = collections.Counter(len(cfaces[c]) for c in range(nC))
    hex_cells = nf_hist.get(6, 0)
    polys = [c for c in range(nC) if len(cfaces[c]) != 6]
    # face vertex-count hist
    fv_hist = collections.Counter(len(f) for f in faces)
    k_dist = collections.Counter()
    failures = collections.Counter()
    ok_cnt = 0
    corner_id_all_exist = True
    corner_ids_unique_cnt = 0
    detail_fail = []
    for c in polys:
        r = classify_polyhedron(c, cfaces, faces, pts, tol, diag)
        if r["ok"]:
            ok_cnt += 1
            k_dist[str(r["k"])] += 1
            if r["corner_ids_unique"]:
                corner_ids_unique_cnt += 1
        else:
            failures[r["reason"] or "unknown"] += 1
            if len(detail_fail) < 10:
                detail_fail.append({"cell": c, "faces": len(cfaces[c]),
                                    "reason": r["reason"]})
    return {
        "case": os.path.abspath(case),
        "n_cells": nC,
        "n_faces": len(faces),
        "n_internal_faces": nInt,
        "n_points": len(pts),
        "face_vertex_count_histogram": {str(k): v for k, v in sorted(fv_hist.items())},
        "cell_face_count_histogram": {str(k): v for k, v in sorted(nf_hist.items())},
        "hex_cells": hex_cells,
        "polyhedron_cells": len(polys),
        "polyhedron_share": (len(polys) / nC) if nC else 0.0,
        "logical_hex_success": ok_cnt,
        "logical_hex_fail": len(polys) - ok_cnt,
        "logical_hex_success_rate": (ok_cnt / len(polys)) if polys else 0.0,
        "k_distribution": {str(k): k_dist.get(str(k), 0) for k in (1, 2, 3)},
        "k_distribution_other": {k: v for k, v in k_dist.items() if k not in ("1", "2", "3")},
        "failure_reasons": dict(failures),
        "failure_cells_sample": detail_fail,
        "corner_ids_unique_cells": corner_ids_unique_cnt,
        "corner_id_vertex_reuse": corner_ids_unique_cnt == ok_cnt,
    }


def print_summary(res, verbose=False):
    print("case: %s (%.1f MB mesh)" % (res["case"], 0.0))
    print("cells=%d faces=%d internal=%d points=%d" %
          (res["n_cells"], res["n_faces"], res["n_internal_faces"], res["n_points"]))
    print("cell face-count histogram: %s" % res["cell_face_count_histogram"])
    print("face vertex-count histogram: %s" % res["face_vertex_count_histogram"])
    print("hex cells (6 faces): %d" % res["hex_cells"])
    print("polyhedron cells: %d (%.2f%% of cells)" %
          (res["polyhedron_cells"], 100.0 * res["polyhedron_share"]))
    print("logical hex recognized: %d / %d (success rate %.2f%%)" %
          (res["logical_hex_success"], res["polyhedron_cells"],
           100.0 * res["logical_hex_success_rate"]))
    print("hanging-side distribution k: %s" % res["k_distribution"])
    if res["k_distribution_other"]:
        print("k other: %s" % res["k_distribution_other"])
    print("failures: %s" % (res["failure_reasons"] or "none"))
    print("8 logical corner ids == 8 distinct existing mesh vertex ids: %s (%d/%d)" %
          (res["corner_id_vertex_reuse"], res["corner_ids_unique_cells"],
           res["logical_hex_success"]))
    if verbose and res["failure_cells_sample"]:
        print("failure sample: %s" % res["failure_cells_sample"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", help="case dir or polyMesh dir or any subdir")
    ap.add_argument("--json", default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    case = os.path.abspath(args.case)
    if os.path.basename(case) == "polyMesh":
        case = os.path.dirname(os.path.dirname(case))
    elif os.path.isdir(os.path.join(case, "polyMesh")):
        # maybe constant dir
        case = os.path.dirname(case) if os.path.basename(case) == "constant" else case
    res = analyze_case(case)
    print_summary(res, args.verbose)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=2, sort_keys=True)
        print("wrote %s" % args.json)


if __name__ == "__main__":
    main()
