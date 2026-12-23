import numpy as np
exec(open(r'D:\_c_offload\default-workspace\fvmcfd\tests\proto_spectrum.py').read().split("# mapping p -> p_new")[0])
# State vector: [Ux (N), Uy (N), p (N)] -> corrector map (homogeneous, b = 0)
d = diagA
Dinv = np.diag(1.0 / d)
# H(U) = -Dinv Aoff U
HxU = -Dinv @ Aoff
HyU = -Dinv @ Aoff
# p' = Lpin^{-1} D F(H), with H = (HxU Ux, HyU Uy)
Px = np.linalg.solve(Lpin, D @ (Fmap @ HxU))
Py = np.linalg.solve(Lpin, D @ (Fmap @ HyU))
# Ux' = HxU Ux - rAU * Gx p'
# Uy' = HyU Uy - rAU * Gy p'
Z = np.zeros((N, N))
M = np.zeros((3 * N, 3 * N))
M[0:N, 0:N] = HxU; M[0:N, 2*N:3*N] = -np.diag(rAU) @ Gx @ Px
# Wait: p' depends on both Ux and Uy; Ux' = HxU Ux - diag(rAU) Gx (Px Ux + Py Uy)
M[0:N, 0:N] = HxU - np.diag(rAU) @ Gx @ Px
M[0:N, N:2*N] = -np.diag(rAU) @ Gx @ Py
M[N:2*N, 0:N] = -np.diag(rAU) @ Gy @ Px
M[N:2*N, N:2*N] = HyU - np.diag(rAU) @ Gy @ Py
M[2*N:3*N, 0:N] = Px
M[2*N:3*N, N:2*N] = Py
ev = np.linalg.eigvals(M)
print("corrector map spectral radius:", np.max(np.abs(ev)))
print("top:", np.sort(np.abs(ev))[-6:])
