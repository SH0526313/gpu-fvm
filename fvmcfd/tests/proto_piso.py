import numpy as np

# Minimal 2D collocated FVM PISO prototype mirroring the fvmcfd algorithm:
# cell-centred U (2 comps), p; orthogonal uniform mesh; upwind implicit convection.
nx = ny = 20
dx = 1.0 / nx
dy = 1.0 / ny
V = dx * dy
N = nx * ny
nu = 0.01
dt = 0.005

def cid(i, j):
    return i + nx * j

# faces: (own, nei or -1, Sx, Sy, magSf, delta, kind)
faces = []
for j in range(ny):
    for i in range(1, nx):
        faces.append((cid(i - 1, j), cid(i, j), dy, 0.0, dy, 2.0 / dx, 0))  # x-face, delta=2/dx? no: internal delta=1/dx
for j in range(1, ny):
    for i in range(nx):
        faces.append((cid(i, j - 1), cid(i, j), 0.0, dx, dx, 1.0 / dy, 0))
# fix internal delta to 1/h (the above used 2/dx for x faces by mistake; set below)
faces = []
for j in range(ny):
    for i in range(1, nx):
        faces.append((cid(i - 1, j), cid(i, j), dy, 0.0, dy, 1.0 / dx, 0))
for j in range(1, ny):
    for i in range(nx):
        faces.append((cid(i, j - 1), cid(i, j), 0.0, dx, dx, 1.0 / dy, 0))
bnd = []
# kind: 0 fixed wall, 1 lid (U=(1,0)), 2 empty-ish
for j in range(ny):
    bnd.append((cid(0, j), -dy, 0.0, dy, 2.0 / dx, 0))  # left wall
    bnd.append((cid(nx - 1, j), dy, 0.0, dy, 2.0 / dx, 0))  # right wall
for i in range(nx):
    bnd.append((cid(i, 0), 0.0, -dx, dx, 2.0 / dy, 0))  # bottom wall
    bnd.append((cid(i, ny - 1), 0.0, dx, dx, 2.0 / dy, 1))  # top lid

nInt = len(faces)
own = np.array([f[0] for f in faces])
nei = np.array([f[1] for f in faces])
Sfx = np.array([f[2] for f in faces]); Sfy = np.array([f[3] for f in faces])
magSf = np.array([f[4] for f in faces]); deltaF = np.array([f[5] for f in faces])
bOwn = np.array([b[0] for b in bnd]); bSx = np.array([b[1] for b in bnd]); bSy = np.array([b[2] for b in bnd])
bArea = np.array([b[3] for b in bnd]); bDelta = np.array([b[4] for b in bnd]); bKind = np.array([b[5] for b in bnd])
bRefX = np.where(bKind == 1, 1.0, 0.0); bRefY = np.zeros_like(bRefX)

# cell centroids
cx = (np.arange(nx) + 0.5) * dx
cy = (np.arange(ny) + 0.5) * dy
CX = np.repeat(cx, ny); CY = np.tile(cy, nx)

# cell->face adjacency
cf = [[] for _ in range(N)]
for fi, (o, n) in enumerate(zip(own, nei)):
    cf[o].append(fi); cf[n].append(fi)
cfb = [[] for _ in range(N)]
for bi, o in enumerate(bOwn):
    cfb[o].append(bi)

def grad_scalar(pf):
    g = np.zeros((N, 3))
    for P in range(N):
        for fi in cf[P]:
            fv = 0.5 * (pf[own[fi]] + pf[nei[fi]])
            g[P] += np.array([Sfx[fi], Sfy[fi], 0.0]) * fv
        for bi in cfb[P]:
            g[P] += np.array([bSx[bi], bSy[bi], 0.0]) * pf[P]
        g[P] /= V
    return g

U = np.zeros((N, 2)); p = np.zeros(N)
Uold = U.copy()
phi = np.zeros(nInt)
phiOld = np.zeros(nInt)
phiB = np.zeros(len(bnd))

def conv(A, b, x):
    return np.linalg.solve(A, b)

for step in range(1, 11):
    # --- momentum assembly (Euler) ---
    diag = np.full(N, V / dt)
    Aoff = np.zeros((N, N))
    bx = V / dt * Uold[:, 0]; by = V / dt * Uold[:, 1]
    for fi in range(nInt):
        o = own[fi]; n = nei[fi]; F = phi[fi]
        D = nu * magSf[fi] * deltaF[fi]
        # upwind implicit
        if F >= 0:
            diag[o] += F; Aoff[n, o] += -F
        else:
            Aoff[o, n] += F; diag[n] += -F
        diag[o] += D; diag[n] += D; Aoff[o, n] -= D; Aoff[n, o] -= D
    for bi in range(len(bnd)):
        o = bOwn[bi]; F = phiB[bi]; D = nu * bArea[bi] * bDelta[bi]
        diag[o] += F  # vf=1 => (1-vf)=0
        bx[o] -= F * bRefX[bi]; by[o] -= F * bRefY[bi]
        diag[o] += D; bx[o] += D * bRefX[bi]; by[o] += D * bRefY[bi]
    A = Aoff + np.diag(diag)
    gp = grad_scalar(p)
    usx = np.linalg.solve(A, bx - V * gp[:, 0])
    usy = np.linalg.solve(A, by - V * gp[:, 1])
    # HbyA
    hx = (bx - Aoff @ usx) / diag
    hy = (by - Aoff @ usy) / diag
    rAU = V / diag
    # phiHbyA
    pH = np.zeros(nInt)
    for fi in range(nInt):
        o = own[fi]; n = nei[fi]
        rAUf = 0.5 * (rAU[o] + rAU[n])
        fluxUold = (0.5 * (Uold[o, 0] + Uold[n, 0])) * Sfx[fi] + (0.5 * (Uold[o, 1] + Uold[n, 1])) * Sfy[fi]
        corr = phiOld[fi] - fluxUold
        coeff = 1.0 - min(abs(corr) / (abs(phiOld[fi]) + 1e-15), 1.0)
        pH[fi] = rAUf * (corr / dt) * coeff
        pH[fi] += (0.5 * (hx[o] + hx[n])) * Sfx[fi] + (0.5 * (hy[o] + hy[n])) * Sfy[fi]
    pHB = np.zeros(len(bnd))
    for bi in range(len(bnd)):
        pHB[bi] = bRefX[bi] * bSx[bi] + bRefY[bi] * bSy[bi]  # U_b = 0 or (1,0)
    # pressure matrix
    pd = np.zeros(N); poff = np.zeros((N, N)); pr = np.zeros(N)
    for fi in range(nInt):
        o = own[fi]; n = nei[fi]
        rAUf = 0.5 * (rAU[o] + rAU[n])
        a = rAUf * magSf[fi] * deltaF[fi]
        pd[o] += a; pd[n] += a; poff[o, n] -= a; poff[n, o] -= a
        pr[o] += -pH[fi]; pr[n] += pH[fi]
    for bi in range(len(bnd)):
        o = bOwn[bi]
        pr[o] += -pHB[bi]
    P = poff + np.diag(pd)
    # pin p[0]
    P[0, 0] += 1e3 * pd[0] + 1e-30
    pnew = np.linalg.solve(P, pr)
    # flux correction
    phin = np.zeros(nInt)
    for fi in range(nInt):
        o = own[fi]; n = nei[fi]
        rAUf = 0.5 * (rAU[o] + rAU[n])
        phin[fi] = pH[fi] - rAUf * magSf[fi] * deltaF[fi] * (pnew[n] - pnew[o])
    phi = phin
    phiB = pHB.copy()
    phiOld = phi.copy()
    # U update
    gp = grad_scalar(pnew)
    U = np.stack([hx - rAU * gp[:, 0], hy - rAU * gp[:, 1]], axis=1)
    p = pnew
    umax = np.max(np.abs(U))
    div = np.zeros(N)
    for fi in range(nInt):
        div[own[fi]] += phi[fi]; div[nei[fi]] -= phi[fi]
    print(f"step {step} max|U|={umax:.4g} max|p|={np.max(np.abs(p)):.4g} maxdiv={np.max(np.abs(div)):.3g}")
    Uold = U.copy()
