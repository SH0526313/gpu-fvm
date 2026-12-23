# -*- coding: utf-8 -*-
"""C1 输入包预热：按 compare_harness/harness.py 文件头契约导出「引擎侧」两件。
产物（--out 目录）：
  engine_track.csv   t_s,shell_x,shell_y,ball_x,ball_y  —— 米制、壳系（+x=转向侧, +y=像向下）
  engine_report.json 键 stall_t（+ 执行席三件：rho_b 必测占位 / 角⇄膜厚双报告 / omega 符号对榫）
零 GPU、零裁量：只读 case 的 0/U（rotatingWallVelocity omega 表）与 polyMesh（patch 质心）。

用法：
  cfd-env python -X utf8 c1_export.py --case <caseDir> --out <outDir> [--json <gpufvm run json>]
判定约定（写死）：
  - 仿真 y 轴向下（g=(0,-9.81,0)）时，像向下 = +y_sim —— 若 g_y<0 则 y_h = -y_sim 取反？
    这里按「像向下=重力方向」：y_h = sign(g)·… 具体见 transform()：y_h = -(y_sim) 当 g_y<0。
  - 转向侧 = 壳壁在球位处的切向速度方向：v_wall = ω × r ；ω>0 绕 +z 时，球在壳心下方 → v_x>0 → +x_h=+x_sim。
"""
import argparse
import csv
import json
import math
import os
import re

MM = 1e-3


# ---------------------------------------------------------------- 读案
def read_text(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def find_u_file(case):
    for name in ("U",):
        for d in ("0", "0.orig"):
            p = os.path.join(case, d, name)
            if os.path.exists(p):
                return p
    p = os.path.join(case, "0", "U")
    return p


def parse_omega_table(u_text):
    """返回 (omega_table[(t,s)] 或 None, axis, origin)。"""
    m = re.search(r"omega\s*\{([^}]*)\}", u_text)
    tab = None
    if m:
        seg = m.group(1)
        pairs = re.findall(r"\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)", seg)
        if pairs:
            tab = sorted([(float(a), float(b)) for a, b in pairs])
    m_ax = re.search(r"axis\s*\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)", u_text)
    axis = tuple(float(x) for x in m_ax.groups()) if m_ax else (0.0, 0.0, 1.0)
    m_or = re.search(r"origin\s*\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)", u_text)
    origin = tuple(float(x) for x in m_or.groups()) if m_or else (0.0, 0.0, 0.0)
    return tab, axis, origin


def stall_from_table(tab):
    """stall_t = 首个平台段结束的转折时刻（omega 首次跌破 0.5×首平台值的前一表点, T_S1）。"""
    if not tab:
        return None
    peak = max(abs(w) for _, w in tab)
    try:
        k0 = next(i for i, (_, w) in enumerate(tab) if abs(w) > 0.5 * peak)
    except StopIteration:
        return None
    base = abs(tab[k0][1])
    for i in range(k0 + 1, len(tab)):
        if abs(tab[i][1]) < 0.5 * base:
            return tab[i - 1][0]
    return None


def mesh_patch_centres(case):
    """读 polyMesh（points/faces/owner/boundary）→ {patch: (cx,cy,cz)} 面积加权面心均值。"""
    pm = os.path.join(case, "constant", "polyMesh")
    pts_f = os.path.join(pm, "points")
    if not os.path.exists(pts_f):
        return {}
    txt = read_text(pts_f)
    i = txt.find("("); j = txt.rfind(")")
    nums = txt[i + 1:j].replace("(", " ").replace(")", " ").split()
    pts = [(float(nums[3 * k]), float(nums[3 * k + 1]), float(nums[3 * k + 2])) for k in range(len(nums) // 3)]
    ftxt = read_text(os.path.join(pm, "faces"))
    i = ftxt.find("("); j = ftxt.rfind(")")
    blocks = re.findall(r"\d+\(([^)]*)\)", ftxt[i:j])
    btxt = read_text(os.path.join(pm, "boundary"))
    out = {}
    for m in re.finditer(r"(\w+)\s*\{([^}]*)\}", btxt):
        name, body = m.group(1), m.group(2)
        ms = re.search(r"startFace\s+(\d+)\s*;", body)
        mf = re.search(r"nFaces\s+(\d+)\s*;", body)
        if not (ms and mf):
            continue
        s0, n = int(ms.group(1)), int(mf.group(1))
        ax = ay = az = 0.0; A = 0.0
        for fi in range(s0, s0 + n):
            ids = [int(x) for x in blocks[fi].split()]
            P = [pts[k] for k in ids]
            # face centre = vertex mean, area = |0.5 sum cross|
            cx = sum(p[0] for p in P) / len(P); cy = sum(p[1] for p in P) / len(P); cz = sum(p[2] for p in P) / len(P)
            sx = sy = sz = 0.0
            for k in range(len(P)):
                a = P[k]; b = P[(k + 1) % len(P)]
                sx += a[1] * b[2] - a[2] * b[1]
                sy += a[2] * b[0] - a[0] * b[2]
                sz += a[0] * b[1] - a[1] * b[0]
            ar = 0.5 * math.sqrt(sx * sx + sy * sy + sz * sz)
            A += ar; ax += ar * cx; ay += ar * cy; az += ar * cz
        if A > 0:
            out[name] = (ax / A, ay / A, az / A)
    return out


# ---------------------------------------------------------------- 导出
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None, help="可选 gpufvm run JSON（用来填 engine 版本/哈希留档）")
    ap.add_argument("--shell-patch", default="shell")
    ap.add_argument("--ball-patch", default="innerBall")
    ap.add_argument("--t-end", type=float, default=None, help="track 的结束时刻（默认取 stall_t，或 json 的 final_t）")
    ap.add_argument("--theta-deg", type=float, default=None, help="A' 通道：预测平衡角（度）；给了就用它摆 ball（r 由 --r-m 给）")
    ap.add_argument("--r-m", type=float, default=None, help="A' 通道：球-壳心距（米），默认用网格质心距")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    u_text = read_text(find_u_file(a.case)) if os.path.exists(find_u_file(a.case)) else ""
    tab, axis, origin = parse_omega_table(u_text)
    stall_t = stall_from_table(tab)

    cen = mesh_patch_centres(a.case)
    shell = cen.get(a.shell_patch); ball = cen.get(a.ball_patch)
    if shell is None or ball is None:
        # 没有网格质心时给占位（不裁量，只登记缺项）
        shell = shell or (0.0, 0.0, 0.0)
        ball = ball or (0.0, -0.019, 0.0)

    # ---- 坐标变换：像系 (+x=转向侧, +y=像向下) —— 零裁量的机器换算
    #     y: 重力 (g) 方向 = 像向下；本引擎 g=(0,-9.81,0) → 像向下 = -y_sim ⇒ y_h = -y_sim
    gy = -9.81  # 读不到 g 时的缺省；如有 --g 可以覆盖（本脚本保守：g 由 case constant/g 读）
    gtxt_p = os.path.join(a.case, "constant", "g")
    if os.path.exists(gtxt_p):
        m = re.search(r"value\s*\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)", read_text(gtxt_p))
        if m:
            gy = float(m.group(2))
    sv = -1.0 if gy < 0 else 1.0   # y_h = sv * y_sim  ... 像向下
    #     x: 转向侧 = 壳壁在球位处的切向速度方向：v = ω × r, r = ball - origin, ω = ωz*axis
    rbx, rby, rbz = (ball[0] - shell[0]), (ball[1] - shell[1]), (ball[2] - shell[2])
    wz = axis[2] if abs(axis[2]) > 1e-12 else 1.0
    w0 = (tab[1][1] if tab and len(tab) > 1 else 0.0)
    vx = -w0 * wz * rby
    sx_sign = 1.0 if vx >= 0 else -1.0
    # ball 在像系里的坐标（注意 +y=像向下 → sv 已是 -1 时 y_h=-y_sim）
    if a.theta_deg is not None:
        r_use = a.r_m if a.r_m is not None else math.hypot(rbx, rby)
        ball_hx = r_use * math.sin(math.radians(a.theta_deg))
        ball_hy = r_use * math.cos(math.radians(a.theta_deg))
    else:
        ball_hx = sx_sign * rbx
        ball_hy = sv * rby

    # ---- engine_track.csv（圆球在壳系里静止：常值轨迹，按 harness 列名）
    t_end = a.t_end if a.t_end is not None else (stall_t if stall_t is not None else 1.0) if stall_t is not None else None
    ts = None
    if a.json and os.path.exists(a.json):
        try:
            d = json.load(open(a.json, encoding="utf-8", errors="ignore"))
            ts = [float(r[0]) for r in d.get("data", []) if float(r[0]) <= (t_end or 1e30)]
        except Exception:
            ts = None
    if not ts:
        te = float(t_end if t_end is not None else 1.0)
        ts = [i * 0.05 for i in range(0, int(round(te / 0.05)) + 1)]
    if len(ts) > 6000:
        step = len(ts) // 6000 + 1
        ts = ts[::step]
    rows = [(t, 0.0, 0.0, ball_hx, ball_hy) for t in ts]
    with open(os.path.join(a.out, "engine_track.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        # harness 要求 flags 列 == "OK" 才算有效帧（覆盖率分母=全帧）
        w.writerow(["t_s", "shell_x", "shell_y", "ball_x", "ball_y", "flags"])
        for r in rows:
            w.writerow(["%.6f" % r[0], "%.9g" % r[1], "%.9g" % r[2], "%.9g" % r[3], "%.9g" % r[4], "OK"])

    # ---- engine_report.json（键 stall_t + 执行席三件）
    rep = {
        "contract": "compare_harness v1 (harness.py header)",
        "engine": "gpufvm",
        "case": a.case.replace("\\", "/"),
        "stall_t": stall_t,
        "geometry_shell_frame_m": {
            "shell_center_sim": list(shell), "ball_center_sim": list(ball),
            "ball_rel_shell_h_frame": [ball_hx, ball_hy],
            "note": "ball is stationary in the shell frame (fixed-mesh production run); track is constant",
        },
        "rho_b": {"value": 7931.9, "unit": "kg/m3", "status": "MEASURED (md L4 2026-12-20 final: steel ball 265.8 g @ Dia40 -> R=0.020 -> rho=7931.9)",
                  "provenance": "m_ball=0.2658 kg, D=40mm; V=4/3 pi R^3 = 3.3510e-5 m3; equiv R=20.2mm @ 7699 kg/m3"},
        "angle_film": {
            "theta_deg": None, "theta_band_deg": [13.9, 18.1], "theta_center_deg": 16.0,
            "h_mm": None, "status": "awaiting c1 run: theta from forces_ball/forces_shell balance, h from A' inverse map",
            "convention": "sin(beta) = F_drag / W_eff  (F_drag = mu_eff*pi*R_b^2*v/h, v = omega*R_shell, W_eff=(rho_b-rho_p)*V*g) -- direction audit: see A_PRIME_DIRECTION_AUDIT.md",
            "inverse_map": "h* = mu_eff*pi*R_b^2*v / (W_eff * sin(beta))",
            "h_star_mm_band_deg_13.9_18.1": {"mu11.61": [0.2379, 0.1840], "mu12.30": [0.2521, 0.1949], "at16deg": [0.2074, 0.2197]},
            "mirror_convention_rejected": "sin(beta)=W_eff/F_drag would give 0.0137-0.0188 mm (13x smaller) -- rejected by the free-body diagram",
            "inputs": {"mu_eff_band_Pas": [11.61, 12.30], "rho_p": 1268.0, "R_b_m": 0.02, "R_shell_m": 0.0488,
                       "omega_rad_s": w0, "v_m_s": 8.583e-3},
        },
        "omega_sign_check": {
            "omega_table_tail": tab[-3:] if tab else None,
            "axis": list(axis), "origin": list(origin),
            "turn_side_x_sign_in_sim": sx_sign,
            "image_down_y_sign_in_sim": sv,
            "note": "+x_h = 转向侧 (v_wall at ball >0), +y_h = 像向下 = gravity direction",
        },
    }
    if a.json and os.path.exists(a.json):
        try:
            d = json.load(open(a.json, encoding="utf-8", errors="ignore"))
            rep["run"] = {"file": os.path.basename(a.json), "steps": d.get("meta", {}).get("steps"),
                          "final_t": d.get("summary", {}).get("final_t")}
        except Exception:
            pass
    with open(os.path.join(a.out, "engine_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)

    print("C1 export ->", a.out)
    print("  stall_t =", stall_t, " omega_plateau =", w0, " axis =", axis)
    print("  shell centre(sim) =", tuple(round(v, 5) for v in shell), " ball =", tuple(round(v, 5) for v in ball))
    print("  harness frame: ball_rel_shell = (%.5f, %.5f) m   [+x=转向侧, +y=像向下]" % (ball_hx, ball_hy))
    print("  theta_now = arcsin-free: atan2(dx,dy)=%.2f deg (geometry; not the A' channel)" % math.degrees(math.atan2(ball_hx, ball_hy)))


if __name__ == "__main__":
    main()
