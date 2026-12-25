#!/usr/bin/env python3
"""Run every check script in tools/ with one executable and print a summary.

Scripts: regression.py (cavity_re100_20 / cavity_of_50 / bench3d_duct_30),
check_rotcyc.py (rotational cyclic conduction + solid-body rotation),
check_ami.py (AMI conduction + flux conservation),
check_deform.py (affine mesh deformation vs baseline),
check_transonic.py, check_amr.py, check_amr_probe.py (hanging-node polyhedron logical-hex
diagnostic after 1-cycle selective refine), check_vof.py, check_turb.py, check_limiters.py,
check_mesh_tools.py, check_sa.py (SpalartAllmaras RANS smoke),
check_scalar_limiters.py (TVD limiters on div(phi,k)).
check_verif.py (analytic solutions: Couette linear profile, Poiseuille parabola,
Taylor-Green vortex decay).

Usage: python tools/run_all_checks.py [--exe build/fvmcfd.exe]
"""
import argparse, os, subprocess, sys

SCRIPTS = ["regression.py", "check_rotcyc.py", "check_ami.py", "check_deform.py", "check_transonic.py", "check_amr.py", "check_amr_probe.py", "check_vof.py", "check_turb.py", "check_limiters.py", "check_mesh_tools.py", "check_sa.py", "check_scalar_limiters.py", "check_verif.py"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join("build", "fvmcfd.exe"))
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    exe = args.exe if os.path.isabs(args.exe) else os.path.join(root, args.exe)
    failed = []
    for name in SCRIPTS:
        script = os.path.join(here, name)
        print("== %s ==" % name, flush=True)
        r = subprocess.run([sys.executable, script, "--exe", exe], cwd=root)
        if r.returncode != 0:
            failed.append(name)
    # clean temporary baseline diffs left by regression.py
    base = os.path.join(here, "..", "tests", "baselines")
    if os.path.isdir(base):
        for f in os.listdir(base):
            if f.startswith("_cur_"):
                try: os.remove(os.path.join(base, f))
                except OSError: pass
    if failed:
        print("FAILED:", ", ".join(failed))
        sys.exit(1)
    print("ALL CHECKS PASSED")

if __name__ == "__main__":
    main()
