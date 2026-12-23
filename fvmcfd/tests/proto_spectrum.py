import numpy as np

nx = ny = 8
dx = 1.0 / nx; dy = 1.0 / ny; V = dx * dy
nu = 0.01; dt = 0.001
N = nx * ny
def cid(i, j): return i + nx * j

own = []; nei = []; Sfx = []; Sfy = []; magSf = []; deltaF = []
for j in range(ny):
    for i in range(1, nx):
        own.append(cid(i - 1, j)); nei.append(cid(i, j)); Sfx.append(dy); Sfy.append(0.0); magSf.append(dy); deltaF.append(1.0 / dx)
for j in range(1, ny):
    for i in range(nx):
        own.append(cid(i, j - 1)); nei.append(cid(i, j)); Sfx.append(0.0); Sfy.append(dx); magSf.append(dx); deltaF.append(1.0 / dy)
own = np.array(own); nei = np.array(nei); Sfx = np.array(Sfx); Sfy = np.array(Sfy)
magSf = np.array(magSf); deltaF = np.array(deltaF)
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

# momentum matrix A (Stokes, no convection)
A = np.zeros((N, N)); b = np.zeros((N, 2))
for P in range(N):
    A[P, P] += V / dt
for fi in range(nInt):
    o = own[fi]; n = nei[fi]; D = nu * magSf[fi] * deltaF[fi]
    A[o, o] += D; A[n, n] += D; A[o, n] -= D; A[n, o] -= D
for bi in range(nf):
    o = bOwn[bi]; D = nu * bArea[bi] * bDelta[bi]
    A[o, o] += D

diagA = np.diag(A).copy()
Aoff = A - np.diag(diagA)
rAU = V / diagA

def gradmat(comp):
    G = np.zeros((N, N))
    for P in range(N):
        pass
    # internal faces: face value = 0.5(p_o+p_n), Sf component
    for fi in range(nInt):
        o = own[fi]; n = nei[fi]
        g = 0.5 * (Sfx[fi] if comp == 0 else Sfy[fi]) / V
        G[o, o] += g; G[o, n] += g
        G[n, o] += g; G[n, n] += g
    for bi in range(nf):
        o = bOwn[bi]
        g = (bSx[bi] if comp == 0 else bSy[bi]) / V
        G[o, o] += g
    return G
Gx = gradmat(0); Gy = gradmat(1)
Gc = np.vstack([Gx, Gy])  # 2N x N, cell gradients

# face interpolation matrices for Ux, Uy (internal faces)
Ix = np.zeros((nInt, N)); Iy = np.zeros((nInt, N))
for fi in range(nInt):
    o = own[fi]; n = nei[fi]
    Ix[fi, o] = 0.5; Ix[fi, n] = 0.5
    Iy[fi, o] = 0.5; Iy[fi, n] = 0.5

# divergence map D: cell = sum outward face flux
D = np.zeros((N, nInt))
for fi in range(nInt):
    D[own[fi], fi] += 1.0; D[nei[fi], fi] -= 1.0
Db = np.zeros((N, nf))
for bi in range(nf):
    Db[bOwn[bi], bi] += 1.0

# face flux of HbyA: HbyA = U + rAU*grad p ; fluxH = (Ix*Sfx + Iy*Sfy) HbyA
Sx = np.diag(Sfx); Sy = np.diag(Sfy)
Fmap = Sx @ Ix + Sy @ Iy  # nInt x N, flux = Fmap * (component)
# U = -A^{-1} V G_cell p (per component)
Ainv = np.linalg.inv(A)
# HbyA_x = (-Ainv V Gx + diag(rAU) Gx) p
Hx = -Ainv @ (V * Gx) + np.diag(rAU) @ Gx
Hy = -Ainv @ (V * Gy) + np.diag(rAU) @ Gy
# flux of HbyA at internal faces
RHSmap = D @ (Fmap @ Hx + Fmap @ Hy)   # N x N (RHS = D flux)
# pressure operator L: laplacian(rAU, p) with rAUf = 0.5(rAU_o+rAU_n)
L = np.zeros((N, N))
for fi in range(nInt):
    o = own[fi]; n = nei[fi]
    a = 0.5 * (rAU[o] + rAU[n]) * magSf[fi] * deltaF[fi]
    L[o, o] += a; L[n, n] += a; L[o, n] -= a; L[n, o] -= a
# pin: add big to diag[0] and row/col? keep symmetric pin by adding big*e0 e0^T
pin = 1e3 * np.max(np.abs(np.diag(L)))
Lpin = L.copy(); Lpin[0, 0] += pin
# mapping p -> p_new = Lpin^{-1} RHSmap p, but rhs must satisfy pin consistency: for the map p_new, the pin row is enforced by Lpin
M = np.linalg.solve(Lpin, RHSmap)
# The map ignores the pin-induced inconsistency; look at eigenvalues
ev = np.linalg.eigvals(M)
print("max |eig(M)| =", np.max(np.abs(ev)))
print("top eigs:", np.sort(np.abs(ev))[-6:])
# also spectral radius of the correction map (I - M) should be small
ev2 = np.linalg.eigvals(np.eye(N) - M)
print("max |eig(I-M)| =", np.max(np.abs(ev2)))
