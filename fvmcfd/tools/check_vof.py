#!/usr/bin/env python3
"""VOF dam-break check (fvmcfd vof): two-phase alpha transport + interface compression
+ variable-density momentum.

Runs cases/vof_dambreak for a short window and verifies:
  - solver completes the requested steps and every reported value is finite
  - alpha stays bounded in [0, 1]
  - volume-weighted alpha mass and mixture mass are conserved (< 1 % drift)
  - the flow responds to gravity (water-phase speed grows, interface cells exist)
  - interface compression from fvSolution alphaControls.cAlpha is active

Usage: python tools/check_vof.py [--exe build/fvmcfd.exe]
"""
import argparse, json, math, os, subprocess, sys, tempfile

STEPS = 40
DRIFT_TOL_PCT = 1.0
UMIN = 0.1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join("build", "fvmcfd.exe"))
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    exe = args.exe if os.path.isabs(args.exe) else os.path.join(root, args.exe)
    case = os.path.join(root, "cases", "vof_dambreak")
    if not os.path.exists(os.path.join(case, "0", "alpha.water")):
        print("FAIL vof: case missing", case)
        sys.exit(1)

    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "vof.json")
        r = subprocess.run([exe, "vof", "--case", case, "--steps", str(STEPS),
                            "--out", out, "--quiet"], capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(out):
            print("FAIL vof: solver exited %d\n%s" % (r.returncode, (r.stdout + r.stderr)[-800:]))
            sys.exit(1)
        try:
            d = json.load(open(out))
        except Exception as e:
            print("FAIL vof: cannot parse output json:", e)
            sys.exit(1)

        meta = d.get("meta", {})
        summ = d.get("summary", {})
        rows = d.get("data", [])
        fld = d.get("fields", {})

        def finite_all():
            bad = []
            for row in rows:
                for v in row:
                    if not isinstance(v, (int, float)) or not math.isfinite(v):
                        bad.append(row)
                        break
            for k in ("alpha", "Ux", "Uy", "Uz", "p", "Cx", "Cy"):
                for v in fld.get(k, []):
                    if not math.isfinite(v):
                        bad.append(k)
                        break
            return not bad

        fin = finite_all()
        ran = (meta.get("steps") == STEPS and len(rows) == STEPS and summ.get("final_t", 0.0) > 0.0)
        amin = min([row[2] for row in rows] + [min(fld.get("alpha", [0.0]))])
        amax = max([row[3] for row in rows] + [max(fld.get("alpha", [0.0]))])
        bounds_ok = (amin >= -1e-6 and amax <= 1.0 + 1e-6)

        m0, m1 = summ.get("mass0", 0.0), summ.get("mass", 0.0)
        a0, a1 = summ.get("alpha_vol0", 0.0), summ.get("alpha_vol", 0.0)
        mass_err = abs(m1 - m0) / max(abs(m0), 1e-30) * 100.0
        amass_err = abs(a1 - a0) / max(abs(a0), 1e-30) * 100.0
        cons_ok = (mass_err < DRIFT_TOL_PCT and amass_err < DRIFT_TOL_PCT and a0 > 0.0)

        alpha = fld.get("alpha", [])
        ux, uy = fld.get("Ux", []), fld.get("Uy", [])
        water_speed = [math.hypot(ux[i], uy[i]) for i in range(len(alpha)) if alpha[i] > 0.5]
        uw = max(water_speed) if water_speed else 0.0
        uall = max([math.hypot(ux[i], uy[i]) for i in range(len(alpha))] or [0.0])
        iface = sum(1 for a in alpha if 0.05 < a < 0.95)
        motion_ok = (uw > UMIN and uall > UMIN and iface > 0)
        sw = meta.get("switches", {})
        comp_ok = (sw.get("cAlpha", 0.0) > 0.0 and int(sw.get("compMask", 0)) == 1)

        ok = fin and ran and bounds_ok and cons_ok and motion_ok and comp_ok
        print(("PASS" if (fin and ran) else "FAIL"),
              "vof dam-break run: steps=%d/%d t=%.4g cells=%d finite=%s"
              % (meta.get("steps", 0), STEPS, summ.get("final_t", 0.0), meta.get("cells", 0), fin))
        print(("PASS" if bounds_ok else "FAIL"),
              "vof alpha bounds: [%.6g, %.6g] in [0,1]" % (amin, amax))
        print(("PASS" if cons_ok else "FAIL"),
              "vof mass conservation: alpha_vol %.6g -> %.6g (%.4g%%), mixture mass %.6g -> %.6g (%.4g%%)"
              % (a0, a1, amass_err, m0, m1, mass_err))
        print(("PASS" if motion_ok else "FAIL"),
              "vof motion: water Umax=%.4g all Umax=%.4g interface_cells=%d" % (uw, uall, iface))
        print(("PASS" if comp_ok else "FAIL"),
              "vof interface compression: cAlpha=%.3g compMask=%s" % (sw.get("cAlpha", 0.0), sw.get("compMask", 0)))
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
