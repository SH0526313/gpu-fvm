#!/usr/bin/env python3
"""Copy clean OpenFOAM case skeletons into the fvmcfd workspace cases/ tree.

Sources (read-only): G:\\work\\pp_unsteady\\cases
Targets (workspace): <repo>\\cases

Copied per case:
  constant/        all top-level dict files + polyMesh/{points,faces,owner,neighbour,boundary}
                   (constant/polyMesh/sets is skipped)
  system/          all regular files (controlDict, fvSchemes, fvSolution, ...)
  0/               U, p, k, omega, nut (only those that exist upstream)
  case.spec.json, mesh.meta.json (if present)

Never copied: time dirs other than 0, postProcessing/, log* files, polyMesh/sets.

Usage:
  python copy_bench_cases.py [--force] [--src-root PATH] [--dst-root PATH]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ZERO_FIELDS = ["U", "p", "k", "omega", "nut"]
SYSTEM_FILES = ["controlDict", "fvSchemes", "fvSolution"]
POLYMESH_FILES = ["points", "faces", "owner", "neighbour", "boundary"]
TOP_FILES = ["case.spec.json", "mesh.meta.json"]

# (source candidates in priority order, destination name, label)
CASE_JOBSPEC = [
    (["U3_k020"], "U3_k020", "ramp U3_k020"),
    (["mesh2d"], "bench_mesh2d", "mesh2d"),
    (["sine_S3_k015_a6", "S3_k015_a6", "sine_*", "S3_*"], "bench_sine_S3_k015_a6", "sine S3_k015_a6"),
]


def _mode_of(src: Path):
    p = src / "case.spec.json"
    if not p.is_file():
        return None
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            spec = json.load(fh)
        return str(spec.get("mode", "")).lower()
    except (OSError, ValueError, AttributeError):
        return None


def resolve_source(src_root: Path, candidates: list[str], is_sine: bool, mode_fallback: bool = False):
    """Return (chosen DirEntry, note string). Exact names first, then globs,
    then (only when mode_fallback) any case whose case.spec.json mode says sine."""
    dirs = {p.name: p for p in src_root.iterdir() if p.is_dir()}
    for cand in candidates:
        if "*" in cand:
            matches = sorted(p for name, p in dirs.items() if Path(name).match(cand))
            if is_sine:
                matches.sort(key=lambda p: (0 if _mode_of(p) == "sine" else 1, p.name))
            if matches:
                return matches[0], f"matched pattern {cand!r}"
            continue
        if cand in dirs:
            return dirs[cand], ("exact name" if cand == candidates[0] else f"fallback candidate {cand!r}")
    if is_sine and mode_fallback:
        sine_dirs = sorted(p for p in dirs.values() if _mode_of(p) == "sine")
        if sine_dirs:
            return sine_dirs[0], "first case.spec.json with mode=sine"
    return None, "no source candidate found"


def plan_copy(src: Path):
    """List of (src_path, rel_posix_path) to copy, plus skipped top-level entries."""
    plan: list[tuple[Path, str]] = []
    skipped: list[str] = []

    zero_dir = src / "0"
    if zero_dir.is_dir():
        for name in ZERO_FIELDS:
            f = zero_dir / name
            if f.is_file():
                plan.append((f, f"0/{name}"))
    else:
        skipped.append("0/ (missing)")

    sys_dir = src / "system"
    if sys_dir.is_dir():
        for f in sorted(sys_dir.iterdir()):
            if f.is_file() and not f.name.lower().startswith("log"):
                plan.append((f, f"system/{f.name}"))
            elif f.is_file():
                skipped.append(f"system/{f.name}")

    const_dir = src / "constant"
    if const_dir.is_dir():
        for f in sorted(const_dir.iterdir()):
            if f.is_file() and not f.name.lower().startswith("log"):
                plan.append((f, f"constant/{f.name}"))
        pm = const_dir / "polyMesh"
        if pm.is_dir():
            for f in sorted(pm.rglob("*")):
                if f.is_file():
                    rel = f.relative_to(pm).as_posix()
                    if rel.startswith("sets/") or rel == "sets":
                        skipped.append(f"constant/polyMesh/{rel}")
                        continue
                    if f.name.lower().startswith("log"):
                        skipped.append(f"constant/polyMesh/{rel}")
                        continue
                    plan.append((f, f"constant/polyMesh/{rel}"))

    for name in TOP_FILES:
        f = src / name
        if f.is_file():
            plan.append((f, name))
        else:
            skipped.append(f"{name} (absent)")

    # Anything else at top level is intentionally not copied.
    for entry in sorted(src.iterdir()):
        if entry.name in {"constant", "system", "0"} or entry.name in TOP_FILES:
            continue
        if entry.is_dir() and entry.name == "postProcessing":
            skipped.append("postProcessing/")
        elif entry.is_dir():
            skipped.append(f"{entry.name}/ (time dir)")
        else:
            skipped.append(entry.name)
    return plan, skipped


def requirements_for(src: Path):
    """Required relative paths for completeness = what exists upstream and is
    part of the clean skeleton. system/fvSchemes and fvSolution are mandatory."""
    req: list[str] = []
    for name in ZERO_FIELDS:
        if (src / "0" / name).is_file():
            req.append(f"0/{name}")
    for name in ["fvSchemes", "fvSolution", "controlDict"]:
        if (src / "system" / name).is_file():
            req.append(f"system/{name}")
    for name in POLYMESH_FILES:
        if (src / "constant" / "polyMesh" / name).is_file():
            req.append(f"constant/polyMesh/{name}")
    return req


def missing_required(dst: Path, required: list[str]):
    out = []
    for rel in required:
        p = dst / rel
        if not p.is_file() or p.stat().st_size == 0:
            out.append(rel)
    return out


def dir_stats(root: Path):
    files = [p for p in root.rglob("*") if p.is_file()]
    return len(files), sum(p.stat().st_size for p in files) / (1024.0 * 1024.0)


def copy_case(src: Path, dst: Path, plan: list[tuple[Path, str]], force: bool, required: list[str]):
    copied_files = 0
    copied_bytes = 0
    existed = dst.exists()
    if existed and not force:
        missing = missing_required(dst, required)
        if not missing and dst.is_dir():
            return {
                "action": "skip", "reason": "already complete (use --force to recopy)",
                "copied_files": 0, "copied_mb": 0.0, "missing": [],
            }
    if existed and force:
        shutil.rmtree(dst)
        existed = False

    dst.mkdir(parents=True, exist_ok=True)
    for s, rel in plan:
        d = dst / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
        copied_files += 1
        copied_bytes += d.stat().st_size
    missing = missing_required(dst, required)
    action = "recopied" if force else ("updated" if existed else "copied")
    return {
        "action": action, "reason": "",
        "copied_files": copied_files, "copied_mb": round(copied_bytes / (1024.0 * 1024.0), 3),
        "missing": missing,
    }


def main():
    here = Path(__file__).resolve().parent
    repo = here.parent
    ap = argparse.ArgumentParser(description="Copy clean OpenFOAM benchmark case skeletons into fvmcfd/cases.")
    ap.add_argument("--src-root", default=r"G:\work\pp_unsteady\cases", help="read-only source cases root")
    ap.add_argument("--dst-root", default=str(repo / "cases"), help="destination cases root")
    ap.add_argument("--force", action="store_true", help="overwrite an existing copy even if complete")
    args = ap.parse_args()

    src_root = Path(args.src_root)
    dst_root = Path(args.dst_root)
    if not src_root.is_dir():
        print(f"ERROR: source root not found: {src_root}", file=sys.stderr)
        return 2
    dst_root.mkdir(parents=True, exist_ok=True)

    total_copied = 0
    total_bytes = 0
    failures = 0
    print(f"source root: {src_root}")
    print(f"dest root:   {dst_root}")

    for candidates, dst_name, label in CASE_JOBSPEC:
        is_sine = dst_name.startswith("bench_sine")
        if is_sine:
            # brief: try sine_S3_k015_a6, otherwise the first existing sine_* case.
            # This workspace names its sine cases S3_k015_a6 (no sine_ prefix), so
            # fall back to the case matching the reference JSON name before any
            # generic mode=sine scan.
            chosen, note = resolve_source(src_root, ["sine_S3_k015_a6", "sine_*"], True)
            if chosen is None:
                chosen, note2 = resolve_source(src_root, ["S3_k015_a6", "S3_*"], True, mode_fallback=True)
                if chosen is not None:
                    note = f"no sine_* dir; chose matching reference case {chosen.name!r} ({note2})"
        else:
            chosen, note = resolve_source(src_root, candidates, False)
        if chosen is None:
            print(f"[MISS] {label}: no source found ({note})")
            failures += 1
            continue

        src = chosen
        dst = dst_root / dst_name
        plan, skipped = plan_copy(src)
        required = requirements_for(src)
        res = copy_case(src, dst, plan, args.force, required)
        total_files, total_mb = dir_stats(dst)
        src_files, src_mb = dir_stats(src)
        if res["action"] != "skip":
            total_copied += res["copied_files"]
            total_bytes += int(round(res["copied_mb"] * 1024 * 1024))
        print(f"\n[{res['action'].upper()}] {label}")
        print(f"  source: {src}  ({src_files} files, {src_mb:.2f} MB total)")
        print(f"  dest:   {dst}  ({total_files} files, {total_mb:.2f} MB total)")
        print(f"  selection: {note}")
        if res["reason"]:
            print(f"  note: {res['reason']}")
        print(f"  copied: {res['copied_files']} files, {res['copied_mb']:.2f} MB copied")
        if res["missing"]:
            failures += 1
            print(f"  MISSING REQUIRED: {res['missing']}")
        else:
            print(f"  completeness: OK ({len(required)} required paths present, polyMesh present)")
        print(f"  skipped: {', '.join(skipped) if skipped else '(none)'}")
        pm = dst / "constant" / "polyMesh"
        if pm.is_dir():
            pm_names = sorted(p.name for p in pm.iterdir() if p.is_file())
            print(f"  polyMesh: {', '.join(pm_names)}")

    print(f"\nTOTAL copied this run: {total_copied} files")
    if failures:
        print(f"FAILURES: {failures} case(s) with missing source or required files", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
