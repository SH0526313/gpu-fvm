"""PLIC 的 CPU 参考实现 + 单元测（零 GPU）——几何 VOF 路线的前置验证代码。
单元：二维正方形网格（周期），单元多边形 = 正方形。实现：
  1) 平面重建 reconstruct_d：给定 alpha 与法向 n，二分求 d 使 {n·x>=d} 的面积占比 = alpha
  2) 扫掠通量 sweep_x/sweep_y：供体单元 PLIC 液体 ∩ 面扫掠条带 → 几何流出量
  3) 单元测：重建精度、刚性平移保形（界面对不扩散）、质量守恒
"""
import math
import random


def poly_area(P):
    s = 0.0
    for i in range(len(P)):
        x1, y1 = P[i]
        x2, y2 = P[(i + 1) % len(P)]
        s += x1 * y2 - x2 * y1
    return 0.5 * s


def clip_line(P, n, d, keep_ge=True):
    """用直线 n·x = d 裁剪凸多边形（保留 n·x>=d 侧，keep_ge=True）。"""
    out = []
    m = len(P)
    for i in range(m):
        a = P[i]; b = P[(i + 1) % m]
        fa = n[0] * a[0] + n[1] * a[1] - d
        fb = n[0] * b[0] + n[1] * b[1] - d
        ia = (fa >= 0) if keep_ge else (fa <= 0)
        ib = (fb >= 0) if keep_ge else (fb <= 0)
        if ia:
            out.append(a)
        if ia != ib:
            t = fa / (fa - fb)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def reconstruct_d(P, alpha, n):
    if alpha <= 0.0:
        return 1e30
    if alpha >= 1.0:
        return -1e30
    A = poly_area(P)
    vals = [n[0] * x + n[1] * y for x, y in P]
    lo, hi = min(vals), max(vals)
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        Q = clip_line(P, n, mid, True)
        f = poly_area(Q) / A if len(Q) >= 3 else 0.0
        if f > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def alpha_from_plane(P, n, d):
    Q = clip_line(P, n, d, True)
    return poly_area(Q) / poly_area(P) if len(Q) >= 3 else 0.0


def cell_poly(i, j, h):
    return [(i * h, j * h), ((i + 1) * h, j * h), ((i + 1) * h, (j + 1) * h), (i * h, (j + 1) * h)]


def normal_of(alpha, nx, ny, i, j, h):
    am = alpha[(i - 1) % nx][j]; ap = alpha[(i + 1) % nx][j]
    bm = alpha[i][(j - 1) % ny]; bp = alpha[i][(j + 1) % ny]
    gx = (ap - am) / (2 * h); gy = (bp - bm) / (2 * h)
    g = math.hypot(gx, gy)
    return (gx / g, gy / g) if g > 1e-12 else (0.0, 0.0)


def liquid_poly(alpha, nx, ny, i, j, h):
    a = alpha[i][j]
    P = cell_poly(i, j, h)
    n = normal_of(alpha, nx, ny, i, j, h)
    if n == (0.0, 0.0) or a <= 1e-12 or a >= 1 - 1e-12:
        return None, n
    d = reconstruct_d(P, a, n)
    return clip_line(P, n, d, True), n


def box_clip(Q, x0, x1, y0, y1):
    Q = clip_line(Q, (1, 0), x0, True)
    Q = clip_line(Q, (-1, 0), -x1, True)
    Q = clip_line(Q, (0, 1), y0, True)
    Q = clip_line(Q, (0, -1), -y1, True)
    return Q


def sweep_x(alpha, u, dt, h, use_plic=True):
    """x 向一步：周期、CFL<=1；返回新 alpha。"""
    nx = len(alpha); ny = len(alpha[0])
    out = [row[:] for row in alpha]
    if abs(u) < 1e-30:
        return out
    dis = abs(u) * dt
    for i in range(nx):
        for j in range(ny):
            a = alpha[i][j]
            if u > 0:
                donor = (i, j); nbr = ((i + 1) % nx, j)
                x1 = (i + 1) * h; x0 = x1 - dis
            else:
                donor = ((i + 1) % nx, j); nbr = (i, j)
                x0 = i * h; x1 = x0 + dis
            di, dj = donor
            ad = alpha[di][dj]
            if ad <= 1e-14:
                continue
            if use_plic:
                liq, n = liquid_poly(alpha, nx, ny, di, dj, h)
                if liq is None:
                    f = ad * dis * h
                else:
                    Q = box_clip(liq, x0, x1, dj * h, (dj + 1) * h)
                    f = poly_area(Q) if len(Q) >= 3 else 0.0
            else:
                f = ad * dis * h
            dv = f / (h * h)
            out[di][dj] -= dv
            out[nbr[0]][nbr[1]] += dv
    return out


def sweep_y(alpha, v, dt, h, use_plic=True):
    """y 向：转置复用 sweep_x。"""
    nx = len(alpha); ny = len(alpha[0])
    T = [[alpha[i][j] for i in range(nx)] for j in range(ny)]
    T = sweep_x(T, v, dt, h, use_plic)
    return [[T[j][i] for j in range(ny)] for i in range(nx)]


def advect(alpha, nx, ny, h, u, v, dt, use_plic=True):
    a = sweep_x(alpha, u, dt, h, use_plic)
    a = sweep_y(a, v, dt, h, use_plic)
    return a


def unit_tests():
    ok = True
    random.seed(7)
    err = 0.0
    for _ in range(200):
        a = random.random()
        th = random.random() * 2 * math.pi
        n = (math.cos(th), math.sin(th))
        P = [(0, 0), (1, 0), (1, 1), (0, 1)]
        d = reconstruct_d(P, a, n)
        err = max(err, abs(alpha_from_plane(P, n, d) - a))
    print("test1 reconstruct max|alpha_err| = %.3e" % err)
    ok &= err < 1e-9

    nx = ny = 40
    h = 1.0 / nx
    cx, cy, R = 0.5, 0.5, 0.18

    def circle_alpha():
        a = [[0.0] * ny for _ in range(nx)]
        for i in range(nx):
            for j in range(ny):
                x = (i + 0.5) * h; y = (j + 0.5) * h
                dx = min(abs(x - cx), 1 - abs(x - cx)); dy = min(abs(y - cy), 1 - abs(y - cy))
                a[i][j] = 1.0 if dx * dx + dy * dy < R * R else 0.0
        return a

    for use in (True, False):
        a = circle_alpha()
        m0 = sum(sum(r) for r in a) * h * h
        u = 0.6 * h
        for _ in range(200):
            a = advect(a, nx, ny, h, u, 0.0, 1.0, use_plic=use)
        m1 = sum(sum(r) for r in a) * h * h
        iface = sum(1 for i in range(nx) for j in range(ny) if 1e-3 < a[i][j] < 1 - 1e-3)
        print("test2 use_plic=%s  mass %.10f -> %.10f (drift %.2e)  iface_cells=%d" % (use, m0, m1, m1 - m0, iface))
        ok &= abs(m1 - m0) < 1e-12
    # test3：斜向刚性平移（u=0.4h, v=0.3h，200 步 → 总位移 (0.8,0.6)=整数格 → 回到初态）
    for use in (True, False):
        a0 = circle_alpha()
        a = [r[:] for r in a0]
        for _ in range(400):
            a = advect(a, nx, ny, h, 0.4 * h, 0.3 * h, 1.0, use_plic=use)
        err = sum(abs(a[i][j] - a0[i][j]) for i in range(nx) for j in range(ny)) / (nx * ny)
        print("test3 diag use_plic=%s  L1(alpha vs init)=%.3e" % (use, err))
        ok &= err < (0.03 if use else 0.20)
    print("UNIT TESTS", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    unit_tests()
