#!/usr/bin/env python3
"""Check amr_probe.py: 1-cycle selective refine must produce hanging-node cells,
and the logical-hex classifier must recognize all of them.

Usage: python tools/check_amr_probe.py [--exe build/fvmcfd.exe]
"""
import argparse, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import amr_probe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join("build", "fvmcfd.exe"))
    args = ap.parse_args()
    exe = args.exe if os.path.isabs(args.exe) else os.path.join(ROOT, args.exe)
    case = os.path.join(ROOT, "cases", "cavity_re100")
    ok = False
    res = None
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run(
            [sys.executable, os.path.join(HERE, "amr_drive.py"), "--exe", exe,
             "--case", case, "--outdir", td, "--cycles", "1", "--steps", "5",
             "--field", "p", "--threshold", "0.01"],
            capture_output=True, text=True)
        if r.returncode == 0:
            c1 = os.path.join(td, "case_1")
            if os.path.isdir(c1):
                res = amr_probe.analyze_case(c1)
                small_k = res["k_distribution"]["1"] + res["k_distribution"]["2"] + res["k_distribution"]["3"]
                ok = (res["polyhedron_cells"] > 0 and
                      res["logical_hex_success"] == res["polyhedron_cells"] and
                      res["logical_hex_success_rate"] >= 1.0 - 1e-12 and
                      small_k == res["logical_hex_success"])
    if res is not None:
        print(("PASS" if ok else "FAIL"),
              "amr_probe 1-cycle selective cavity: cells=%d polyhedron=%d logical_hex_ok=%d (%.1f%%) k=%s"
              % (res["n_cells"], res["polyhedron_cells"], res["logical_hex_success"],
                 100.0 * res["logical_hex_success_rate"], res["k_distribution"]))
    else:
        print("FAIL amr_probe: 1-cycle amr_drive did not produce case_1: %s"
              % (r.stdout + r.stderr)[-400:])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
