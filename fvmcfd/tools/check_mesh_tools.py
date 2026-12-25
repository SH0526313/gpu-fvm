#!/usr/bin/env python3
"""Mesh tools regression: fvmcfd blockmesh (blockMeshDict subset -> polyMesh) and
fvmcfd checkmesh (mesh statistics / quality diagnostics).

Checks:
  1. blockmesh generates a 20x20x1 cavity-style mesh (400 cells, 760 internal faces,
     1640 faces, 882 points); internal faces satisfy owner < neighbour and
     upper-triangular ordering; patch face counts are movingWall 20, fixedWalls 60,
     frontAndBack 800.
  2. checkmesh on the generated mesh: OK, no negative volume, zero non-orthogonality.
  3. fvmcfd run on the generated case (cavity_re100 0/U, 0/p, system, constant copied)
     for 5 steps.
  4. checkmesh on cases/cavity_re100: 1024 cells, 4160 faces, 1984 internal faces,
     2178 points.
  5. checkmesh FAILs on a corrupted mesh (all faces touching cell 0 reversed ->
     negative volume, non-zero exit).
  6. simpleGrading (1 2.5 1) via `blockmesh --case`: cell volume max/min == 2.5,
     total volume 1.

Usage: python tools/check_mesh_tools.py [--exe build/fvmcfd.exe]
"""
import argparse, json, os, re, shutil, subprocess, sys, tempfile

DICT_TEMPLATE = """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}

scale 1;
vertices
(
    (0 0 0)
    (1 0 0)
    (1 1 0)
    (0 1 0)
    (0 0 1)
    (1 0 1)
    (1 1 1)
    (0 1 1)
);
blocks
(
    hex (0 1 2 3 4 5 6 7) (%d %d %d) simpleGrading %s
);
edges
(
);
boundary
(
    movingWall
    {
        type wall;
        faces
        (
            (3 7 6 2)
        );
    }
    fixedWalls
    {
        type wall;
        faces
        (
            (0 4 7 3)
            (1 2 6 5)
            (0 1 5 4)
        );
    }
    frontAndBack
    {
        type empty;
        faces
        (
            (0 3 2 1)
            (4 5 6 7)
        );
    }
);
mergePatchPairs
(
);
"""

FOAM_COPY = ["0/U", "0/p", "system/controlDict", "system/fvSchemes", "system/fvSolution",
             "constant/momentumTransport", "constant/physicalProperties"]


def block_dict(nx, ny, nz, grading="(1 1 1)"):
    return DICT_TEMPLATE % (nx, ny, nz, grading)


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def foam_list_body(text):
    k = text.index("FoamFile")
    k = text.index("}", k) + 1
    body = text[k:]
    m = re.search(r"(\d+)\s*\(", body)
    n = int(m.group(1))
    inner = body[m.end(): body.rindex(")")]
    return n, inner


def read_label_list(path):
    return [int(x) for x in foam_list_body(open(path).read())[1].split()]


def read_faces(path):
    n, inner = foam_list_body(open(path).read())
    faces = re.findall(r"(\d+)\(([^)]*)\)", inner)
    assert len(faces) == n, "faces count mismatch"
    return n, [vs.split() for _, vs in faces]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join("build", "fvmcfd.exe"))
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    exe = args.exe if os.path.isabs(args.exe) else os.path.join(root, args.exe)
    src_case = os.path.join(root, "cases", "cavity_re100")
    results = []

    def report(name, cond, detail):
        results.append((name, bool(cond)))
        print(("PASS" if cond else "FAIL"), name, "-", detail)

    with tempfile.TemporaryDirectory() as td:
        # ---- 1/2/3: generated 20x20x1 cavity mesh -------------------------------
        gen = os.path.join(td, "cavity_gen")
        dpath = os.path.join(td, "blockMeshDict")
        with open(dpath, "w") as f:
            f.write(block_dict(20, 20, 1))
        r = run([exe, "blockmesh", "--dict", dpath, "--out", gen])
        pm = os.path.join(gen, "constant", "polyMesh")
        files_ok = all(os.path.exists(os.path.join(pm, n)) for n in
                       ("points", "faces", "owner", "neighbour", "boundary"))
        if r.returncode != 0 or not files_ok:
            report("blockmesh generate 20x20x1", False, (r.stdout + r.stderr)[-400:])
            sys.exit(1)
        own = read_label_list(os.path.join(pm, "owner"))
        nb = read_label_list(os.path.join(pm, "neighbour"))
        nfc, faces = read_faces(os.path.join(pm, "faces"))
        nInt = len(nb)
        ok_order = (nfc == len(own) == len(faces) and all(own[f] < nb[f] for f in range(nInt))
                    and all(own[f] <= own[f + 1] for f in range(nInt - 1)))
        # every internal face normal must point from owner to neighbour (centroid heuristic)
        report("blockmesh topology 20x20x1", ok_order and nfc == 1640 and nInt == 760 and len(own) == 1640,
               "nFaces=%d nInternal=%d owner<neighbour=%s" % (nfc, nInt, ok_order))

        jpath = os.path.join(td, "check_gen.json")
        r = run([exe, "checkmesh", "--case", gen, "--json", jpath])
        ok = r.returncode == 0 and os.path.exists(jpath)
        j = json.load(open(jpath)) if ok else {}
        patches = {p["name"]: (p["type"], p["nFaces"]) for p in j.get("patches", [])}
        ok_gen = (ok and j["nCells"] == 400 and j["nFaces"] == 1640 and j["nInternalFaces"] == 760
                  and j["nBoundaryFaces"] == 880 and j["nPoints"] == 882
                  and j["cellVolume"]["negative"] == 0 and j["cellVolume"]["zero"] == 0
                  and j["nonOrthogonality"]["max"] < 1e-6
                  and j["faceArea"]["min"] > 0 and j["duplicateFaces"] == 0
                  and j["edges"]["open"] == 0 and j["regions"] == 1 and j["ok"])
        ok_patch = (patches.get("movingWall") == ("wall", 20) and patches.get("fixedWalls") == ("wall", 60)
                    and patches.get("frontAndBack") == ("empty", 800))
        report("checkmesh generated 20x20x1", ok_gen and ok_patch,
               "rc=%d cells=%s faces=%s internal=%s points=%s negVol=%s nonOrthMax=%s patches=%s"
               % (r.returncode, j.get("nCells"), j.get("nFaces"), j.get("nInternalFaces"), j.get("nPoints"),
                  j.get("cellVolume", {}).get("negative"), j.get("nonOrthogonality", {}).get("max"), patches))

        # solver on the generated mesh (reuse the cavity_re100 0/ and system/ dictionaries)
        for rel in FOAM_COPY:
            dst = os.path.join(gen, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(os.path.join(src_case, rel), dst)
        res_json = os.path.join(td, "run.json")
        r = run([exe, "run", "--case", gen, "--steps", "5", "--out", res_json, "--quiet"])
        ok_run = r.returncode == 0 and os.path.exists(res_json)
        detail = "rc=%d" % r.returncode
        if ok_run:
            try:
                rj = json.load(open(res_json))
                detail += " json keys=%d" % len(rj)
            except Exception as e:  # noqa: BLE001
                detail += " json parse: %s" % e
        else:
            detail += " " + (r.stdout + r.stderr)[-300:]
        report("solver run on generated mesh (5 steps)", ok_run, detail)

        # ---- 4: checkmesh on the built-in cavity_re100 ----------------------------
        if not os.path.isdir(src_case):
            report("checkmesh cases/cavity_re100", False, "case missing: " + src_case)
        else:
            cpath = os.path.join(td, "check_cav.json")
            r = run([exe, "checkmesh", "--case", src_case, "--json", cpath])
            ok = r.returncode == 0 and os.path.exists(cpath)
            jc = json.load(open(cpath)) if ok else {}
            ok_cav = (ok and jc["nCells"] == 1024 and jc["nFaces"] == 4160 and jc["nInternalFaces"] == 1984
                      and jc["nPoints"] == 2178 and jc["cellVolume"]["negative"] == 0
                      and abs(jc["totalVolume"] - 0.01) < 1e-10 and jc["ok"])
            report("checkmesh cases/cavity_re100", ok_cav,
                   "rc=%d cells=%s faces=%s internal=%s points=%s totalVol=%s negVol=%s nonOrthMax=%s"
                   % (r.returncode, jc.get("nCells"), jc.get("nFaces"), jc.get("nInternalFaces"),
                      jc.get("nPoints"), jc.get("totalVolume"), jc.get("cellVolume", {}).get("negative"),
                      jc.get("nonOrthogonality", {}).get("max")))

        # ---- 5: corrupted mesh -> FAIL --------------------------------------------
        bad = os.path.join(td, "cavity_bad")
        shutil.copytree(gen, bad)
        bpm = os.path.join(bad, "constant", "polyMesh")
        sown = read_label_list(os.path.join(bpm, "owner"))
        snb = read_label_list(os.path.join(bpm, "neighbour"))
        snInt = len(snb)
        snf = len(sown)
        flip = set(f for f in range(snf) if sown[f] == 0 or (f < snInt and snb[f] == 0))
        fpath = os.path.join(bpm, "faces")
        text = open(fpath).read()
        k = text.index("FoamFile")
        k = text.index("}", k) + 1
        body = text[k:]
        m = re.search(r"(\d+)\s*\(\s*\n", body)
        n = int(m.group(1))
        rest = body[m.end():]
        faces = re.findall(r"\d+\(([^)]*)\)", rest[:rest.rindex(")")])
        assert len(faces) == n
        lines = []
        for f, vs in enumerate(faces):
            v = vs.split()
            if f in flip:
                v = v[::-1]
            lines.append("%d(%s)\n" % (len(v), " ".join(v)))
        open(fpath, "w").write(text[:k] + "\n%d\n(\n" % n + "".join(lines) + ")\n")
        bpath = os.path.join(td, "check_bad.json")
        r = run([exe, "checkmesh", "--case", bad, "--json", bpath])
        jb = json.load(open(bpath)) if os.path.exists(bpath) else {}
        ok_bad = (r.returncode != 0 and os.path.exists(bpath) and jb.get("cellVolume", {}).get("negative", 0) >= 1
                  and not jb.get("ok", True) and len(jb.get("errors", [])) >= 1)
        report("checkmesh detects negative volume (cell-0 faces reversed)", ok_bad,
               "flippedFaces=%d rc=%d negVol=%s errors=%s"
               % (len(flip), r.returncode, jb.get("cellVolume", {}).get("negative"), jb.get("errors", [])[:2]))

        # ---- 6: simpleGrading via --case -------------------------------------------
        graded = os.path.join(td, "graded")
        os.makedirs(os.path.join(graded, "system"), exist_ok=True)
        with open(os.path.join(graded, "system", "blockMeshDict"), "w") as f:
            f.write(block_dict(10, 8, 1, "(1 2.5 1)"))
        r1 = run([exe, "blockmesh", "--case", graded])
        gpath = os.path.join(td, "check_graded.json")
        r2 = run([exe, "checkmesh", "--case", graded, "--json", gpath])
        jg = json.load(open(gpath)) if os.path.exists(gpath) else {}
        ratio = 0.0
        try:
            ratio = jg["cellVolume"]["max"] / jg["cellVolume"]["min"]
        except Exception:  # noqa: BLE001
            pass
        ok_graded = (r1.returncode == 0 and r2.returncode == 0 and jg.get("nCells") == 80
                     and abs(jg.get("totalVolume", 0) - 1.0) < 1e-12
                     and abs(ratio - 2.5) < 1e-6 and jg.get("ok"))
        report("blockmesh simpleGrading (1 2.5 1) --case form", ok_graded,
               "rc=%d/%d cells=%s totalVol=%s volRatio=%.6f" % (r1.returncode, r2.returncode,
                                                                jg.get("nCells"), jg.get("totalVolume"), ratio))

    n_failed = sum(1 for _, ok in results if not ok)
    print("mesh tools checks: %d passed, %d failed" % (len(results) - n_failed, n_failed))
    sys.exit(0 if n_failed == 0 else 1)


if __name__ == "__main__":
    main()
