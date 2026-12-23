import numpy as np

# 2D collocated FVM PISO prototype (ncorr pressure correctors per time step)
nx = ny = 20
dx = 1.0 / nx; dy = 1.0 / ny; V = dx * dy; nu = 1.0; dt = 0.001; ncorr = 2
N = nx * ny
def cid(i, j): return i + nx * j

own = []; nei = []; Sfx = []; Sfy = []; magSf = []; deltaF = []
for j in range(ny):
    for i in range(1, nx):
        own.append(cid(i - 1, j)); nei.append(cid(i, j)); Sfx.append(dy); Sfy.append(0.0); magSf.append(dy); deltaF.append(1.0 / dx)
for j in range(1, ny):
    for i in range(nx):
        own.append(cid(i, j - 1)); nei.append(cid(i, j)); Sfx.append(0.0); Sfy.append(dx); magSf.append(dx); deltaF.append(1.0 / dy)
own = np.array(own); nei = np.array(nei); Sfx = np.array(Sfx); Sfy = np.array(Sfy); magSf = np.array(magSf); deltaF = np.array(deltaF)
nInt = len(own)
bOwn = []; bSx = []; bSy = []; bArea = []; bDelta = []; bRef = []
for j in range(ny):
    bOwn.append(cid(0, j)); bSx.append(-dy); bSy.append(0.0); bArea.append(dy); bDelta.append(2.0 / dx); bRef.append((0.0, 0.0))
    bOwn.append(cid(nx - 1, j)); bSx.append(dy); bSy.append(0.0); bArea.append(dy); bDelta.append(2.0 / dx); bRef.append((0.0, 0.0))
for i in range(nx):
    bOwn.append(cid(i, 0)); bSx.append(0.0); bSy.append(-dx); bArea.append(dx); bDelta.append(2.0 / dy); bRef.append((0.0, 0.0))
    bOwn.append(cid(i, ny - 1)); bSx.append(0.0); bSy.append(dx); bArea.append(dx); bDelta.append(2.0 / dy); bRef.append((1.0, 0.0))
bOwn = np.array(bOwn); bSx = np.array(bSx); bSy = np.array(bSy); bArea = np.array(bArea); bDelta = np.array(bDelta)
nf = len(bOwn)
bRefX = np.array([r[0] for r in bRef]); bRefY = np.array([r[1] for r in bRef])
cf = [[] for _ in range(N)]; cfb = [[] for _ in range(N)]
for fi in range(nInt):
    cf[own[fi]].append(fi); cf[nei[fi]].append(fi)
for bi in range(nf):
    cfb[bOwn[bi]].append(bi)

def grad_scalar(pf):
    g = np.zeros((N, 2))
    for fi in range(nInt):
        o = own[fi]; n = nei[fi]; fv = 0.5 * (pf[o] + pf[n])
        g[o] += np.array([Sfx[fi], Sfy[fi]]) * fv; g[n] -= np.array([Sfx[fi], Sfy[fi]]) * fv
    for bi in range(nf):
        o = bOwn[bi]; g[o] += np.array([bSx[bi], bSy[bi]]) * pf[o]
    return g / V

U = np.zeros((N, 2)); p = np.zeros(N); Uold = U.copy()
phi = np.zeros(nInt); phiB = np.zeros(nf)
for step in range(1, 11):
    diag = np.full(N, V / dt); Aoff = np.zeros((N, N))
    bx = V / dt * Uold[:, 0]; by = V / dt * Uold[:, 1]
    for fi in range(nInt):
        o = own[fi]; n = nei[fi]; F = phi[fi]; D = nu * magSf[fi] * deltaF[fi]
        if F >= 0: diag[o] += F; Aoff[n, o] += -F
        else: Aoff[o, n] += F; diag[n] += -F
        diag[o] += D; diag[n] += D; Aoff[o, n] -= D; Aoff[n, o] -= D
    for bi in range(nf):
        o = bOwn[bi]; F = phiB[bi]; D = nu * bArea[bi] * bDelta[bi]
        diag[o] += F * 0.0; bx[o] -= F * bRefX[bi]; by[o] -= F * bRefY[bi]
        diag[o] += D; bx[o] += D * bRefX[bi]; by[o] += D * bRefY[bi]
    A = Aoff + np.diag(diag)
    rAU = V / diag
    gp = grad_scalar(p)
    usx = np.linalg.solve(A, bx - V * gp[:, 0]); usy = np.linalg.solve(A, by - V * gp[:, 1])
    pHB = (bRefX * bSx + bRefY * bSy)
    for c in range(ncorr):
        hx = (bx - Aoff @ usx) / diag; hy = (by - Aoff @ usy) / diag
        pH = np.zeros(nInt)
        for fi in range(nInt):
            o = own[fi]; n = nei[fi]
            pH[fi] = 0.5 * (hx[o] + hx[n]) * Sfx[fi] + 0.5 * (hy[o] + hy[n]) * Sfy[fi]
        pd = np.zeros(N); poff = np.zeros((N, N)); pr = np.zeros(N)
        for fi in range(nInt):
            o = own[fi]; n = nei[fi]; rAUf = 0.5 * (rAU[o] + rAU[n]); a = rAUf * magSf[fi] * deltaF[fi]
            pd[o] += a; pd[n] += a; poff[o, n] -= a; poff[n, o] -= a
            pr[o] += -pH[fi]; pr[n] += pH[fi]
        for bi in range(nf):
            pr[bOwn[bi]] += -pHB[bi]
        P = poff + np.diag(pd); P[0, 0] += 1e3 * pd[0] + 1e-30
        pnew = np.linalg.solve(P, pr)
        phin = np.zeros(nInt)
        for fi in range(nInt):
            o = own[fi]; n = nei[fi]; rAUf = 0.5 * (rAU[o] + rAU[n])
            phin[fi] = pH[fi] - rAUf * magSf[fi] * deltaF[fi] * (pnew[n] - pnew[o])
        gp = grad_scalar(pnew)
        usx = hx - rAU * gp[:, 0]; usy = hy - rAU * gp[:, 1]
        p = pnew; phi = phin; phiB = pHB.copy()
    U = np.stack([usx, usy], axis=1)
    Uold = U.copy()
    umax = np.max(np.abs(U))
    print(f"step {step} max|U|={umax:.4g} max|p|={np.max(np.abs(p)):.4g}")

