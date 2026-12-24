#!/usr/bin/env python3
"""cyclicAMI sanity checks.

  ami_conduction : two-block non-conformal annulus interface (8 vs 16 faces) pure conduction.
                   T must be theta-uniform on every ring and close to the rotcyc reference
                   (same mesh resolution, conformal rotational-cyclic result).
  ami_flow       : radial inflow through the same AMI interface. With FVMCFD_AMI_DEBUG=1 the
                   solver prints the AMI flux sums after the conservation mapping; sumA+sumB
                   must vanish.
Usage: python tools/check_ami.py [--exe build/fvmcfd.exe]
"""
import argparse, glob, math, os, re, subprocess, sys, tempfile

def run(exe, case, steps, outdir, env_extra=None):
    out = os.path.join(outdir, "res.json")
    fields = os.path.join(outdir, "fields")
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    cmd = [exe, "run", "--case", case, "--steps", str(steps), "--out", out,
           "--fields-dir", fields, "--quiet"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        print("FAIL run", case, (r.stdout + r.stderr)[-600:]); sys.exit(1)
    return fields, r.stdout + r.stderr

def last_field(fields_dir, name):
    return sorted(glob.glob(os.path.join(fields_dir, "*", name)))[-1]

def scalar_internal(path):
    s = open(path).read()
    i = s.find("internalField"); j = s.find("boundaryField")
    m = re.search(r"\(([^)]*)\)", s[i:j])
    return [float(x) for x in m.group(1).split()]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exe", default=os.path.join("build", "fvmcfd.exe"))
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
    exe = args.exe if os.path.isabs(args.exe) else os.path.join(root, args.exe)
    ok = True
    nr, nth, r1, r2 = 2, 8, 0.5, 0.75   # inner block: 2 radial x 8 theta cells (ring mid radii in [0.5625, 0.6875])

    with tempfile.TemporaryDirectory() as td:
        d, _ = run(exe, os.path.join(root, "cases", "ami_conduction"), 3000, os.path.join(td, "cond"))
        v = scalar_internal(last_field(d, "T"))
        if len(v) != 48:
            print("FAIL ami_conduction expected 48 cells, got", len(v)); ok = False
        else:
            # cells are laid out block-wise: inner 16 (2 rings x 8), outer 32 (2 rings x 16)
            rings = [
                [v[k * 8 + q] for q in range(8)] for k in range(2)
            ] + [
                [v[16 + k * 16 + q] for q in range(16)] for k in range(2)
            ]
            spread = max(max(r) - min(r) for r in rings)
            vals = [rings[0][0], rings[1][0], rings[2][0], rings[3][0]]
            ref = [0.186, 0.471, 0.709, 0.913]
            close = all(abs(a - b) < 0.05 for a, b in zip(vals, ref))
            good = spread < 0.01 and close
            print(("PASS" if good else "FAIL"), "ami_conduction theta-spread=%.3g rings=%s ref=%s" %
                  (spread, [round(x, 4) for x in vals], ref))
            ok &= good

        # rotational periodic AMI pair with transformType omitted (transform inferred from normals)
        d, out = run(exe, os.path.join(root, "cases", "ami_rotation"), 3000, os.path.join(td, "rot"))
        v = scalar_internal(last_field(d, "T"))
        if len(v) != 32:
            print("FAIL ami_rotation expected 32 cells, got", len(v)); ok = False
        else:
            # cells are ordered theta-major: 8 theta columns x 4 radial positions
            prof = [v[r] for r in range(4)]
            uniform = all(abs(v[i] - prof[i % 4]) < 1e-4 for i in range(32))
            ref = [0.186, 0.471, 0.7088, 0.9128]
            close = all(abs(a - b) < 0.02 for a, b in zip(prof, ref))
            good = uniform and close
            print(("PASS" if good else "FAIL"), "ami_rotation inferred rotational AMI T=%s ref=%s uniform=%s" %
                  ([round(x, 4) for x in prof], ref, uniform))
            ok &= good

        d, out = run(exe, os.path.join(root, "cases", "ami_flow"), 200, os.path.join(td, "flow"),
                     {"FVMCFD_AMI_DEBUG": "1"})
        m = None
        for line in out.splitlines():
            mm = re.search(r"\[ami\] conserve .*?sumA=([-0-9.eE+]+) sumB=([-0-9.eE+]+) sum=([-0-9.eE+]+)", line)
            if mm:
                m = mm
        if not m:
            print("FAIL ami_flow no conservation output found"); ok = False
        else:
            sumA, sumB, sm = float(m.group(1)), float(m.group(2)), float(m.group(3))
            good = abs(sm) < 1e-2 * max(abs(sumA), 1e-12) + 1e-12 and sumA > 0.0 and sumB < 0.0
            print(("PASS" if good else "FAIL"), "ami_flow sumA=%.4g sumB=%.4g sum=%.3g" % (sumA, sumB, sm))
            ok &= good
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
