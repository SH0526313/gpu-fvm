"""Gate-1 acceptance checks for gpufvm results (JSON from `gpufvm run`).

  gateway 1a: Newtonian Poiseuille  -> L2 velocity error vs analytic <= 2%
  gateway 1b: capillary column      -> Young-Laplace pressure jump <= 5% (and shape report)

Usage: python compare_gate1.py [--poiseuille runs/gate1_poiseuille.json] [--capillary runs/gate1_capillary.json]
"""
import argparse
import json
import math
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def check_poiseuille(path, tol_pct=2.0):
    d = json.load(open(path))
    f = d["fields"]
    cx, cy, ux = f["Cx"], f["Cy"], f["Ux"]
    info = json.load(open(os.path.join(ROOT, "cases", "gate1_poiseuille", "case_info.json")))
    L, H, mu = info["Lx"], info["Ly"], info["mu"]
    G = info["dp"] / L
    err2 = ref2 = 0.0
    emax = 0.0
    nx = info["nx"]
    ny = info["ny"]
    i0, i1 = int(0.2 * nx), int(0.8 * nx)
    for j in range(ny):
        y = cy[j * nx + 1]
        ua = G * y * (H - y) / (2.0 * mu)
        for i in range(i0, i1):
            k = j * nx + i
            e = ux[k] - ua
            err2 += e * e
            ref2 += ua * ua
            emax = max(emax, abs(e))
    rel = math.sqrt(err2 / ref2) * 100.0
    umax = max(ux)
    print("[gate1a] Poiseuille: L2 velocity error = %.3f%% (tol %.1f%%), max|du| = %.4g, umax = %.5g (analytic %.5g)  -> %s"
          % (rel, tol_pct, emax, umax, 1.25e-3, "PASS" if rel <= tol_pct else "FAIL"))
    print("         alpha_min=%.6g alpha_max=%.6g drift_pct_per_s=%.3g"
          % (d["summary"]["alpha_min"], d["summary"]["alpha_max"], d["summary"]["drift_pct_per_s"]))
    return rel <= tol_pct, {"poiseuille_l2_pct": rel}


def interface_heights(f, nx, ny):
    cy, a = f["Cy"], f["alpha"]
    hs = []
    for i in range(nx):
        as_ = [a[i + nx * j] for j in range(ny)]
        ys = [cy[i + nx * j] for j in range(ny)]
        h = None
        for j in range(1, ny):
            if as_[j - 1] > 0.5 >= as_[j]:
                t = (as_[j - 1] - 0.5) / (as_[j - 1] - as_[j])
                h = ys[j - 1] + t * (ys[j] - ys[j - 1])
                break
        hs.append(h)
    return hs


def check_capillary(path, tol_pct=5.0):
    d = json.load(open(path))
    f = d["fields"]
    info = json.load(open(os.path.join(ROOT, "cases", "gate1_capillary", "case_info.json")))
    nx, ny = info["nx"], info["ny"]
    p, a = f["p"], f["alpha"]
    sigma = info["sigma"]
    R = info["R"]
    dp_ref = sigma * math.cos(math.radians(info["theta_deg"])) / R
    # pressure jump at the interface: centre column, nearest liquid cell (alpha>0.99) and gas cell (alpha<0.01)
    jumps = []
    for i in range(nx // 4, 3 * nx // 4):
        col_a = [a[i + nx * j] for j in range(ny)]
        col_p = [p[i + nx * j] for j in range(ny)]
        j_if = next((j for j in range(1, ny) if col_a[j - 1] > 0.5 >= col_a[j]), None)
        if j_if is None:
            continue
        jl = max(j for j in range(j_if) if col_a[j] > 0.99)
        jg = min(j for j in range(j_if, ny) if col_a[j] < 0.01)
        jumps.append(col_p[jl] - col_p[jg])
    jump = sum(jumps) / len(jumps)
    err = abs(jump - dp_ref) / dp_ref * 100.0
    hs = interface_heights(f, nx, ny)
    h_center = hs[nx // 2]
    h_wall = 0.5 * (hs[0] + hs[-1])
    rise_ref = R * (1.0 - math.sin(math.radians(info["theta_deg"]))) / math.cos(math.radians(info["theta_deg"]))
    rise = h_wall - h_center
    print("[gate1b] capillary: p_rgh jump = %.3f Pa (analytic %.3f Pa, error %.2f%%, tol %.1f%%)  -> %s"
          % (jump, dp_ref, err, tol_pct, "PASS" if err <= tol_pct else "FAIL"))
    print("         interface: centre %.4f mm, wall %.4f mm, rise %.4f mm (analytic %.4f mm, %.1f%% off)"
          % (h_center * 1e3, h_wall * 1e3, rise * 1e3, rise_ref * 1e3, abs(rise - rise_ref) / rise_ref * 100))
    s = d["summary"]
    umax = max(math.sqrt(u * u + v * v) for u, v in zip(f["Ux"], f["Uy"]))
    print("         alpha=[%.4g,%.4g] drift_pct_per_s=%.3g Umax=%.3g Co_max=%.3g clamped=%d"
          % (s["alpha_min"], s["alpha_max"], s["drift_pct_per_s"], umax, s["Co_max"], s["clamped_count"]))
    return err <= tol_pct, {"capillary_jump_pct": err, "capillary_rise_pct": abs(rise - rise_ref) / rise_ref * 100}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--poiseuille", default=os.path.join(ROOT, "runs", "gate1_poiseuille.json"))
    ap.add_argument("--capillary", default=os.path.join(ROOT, "runs", "gate1_capillary.json"))
    args = ap.parse_args()
    ok1 = ok2 = None
    if os.path.exists(args.poiseuille):
        ok1, _ = check_poiseuille(args.poiseuille)
    if os.path.exists(args.capillary):
        ok2, _ = check_capillary(args.capillary)
    print("gate1 =", "PASS" if (ok1 is True) else ("FAIL" if ok1 is False else "n/a"),
          "| gate1b =", "PASS" if ok2 is True else ("FAIL" if ok2 is False else "n/a"))
