import numpy as np
src = open(r'D:\_c_offload\default-workspace\fvmcfd\tests\proto_spectrum.py').read()
exec(src.split("# mapping p -> p_new")[0])

Ainv = np.linalg.inv(A)
rAUd = np.diag(rAU)
HxU = Ainv * (V / dt)          # H_x = HxU Ux_old + HxP p_old
HxP = (rAUd - Ainv * V) @ Gx
HyP = (rAUd - Ainv * V) @ Gy
Px = np.linalg.solve(Lpin, D @ (Fmap @ HxU))          # p_new from Ux_old
Pp = np.linalg.solve(Lpin, D @ (Fmap @ (HxP + HyP)))  # p_new from p_old

T = np.zeros((3 * N, 3 * N))
T[0:N, 0:N] = HxU - rAUd @ Gx @ Px
T[0:N, N:2*N] = -rAUd @ Gx @ Px
T[0:N, 2*N:3*N] = HxP - rAUd @ Gx @ Pp
T[N:2*N, 0:N] = -rAUd @ Gy @ Px
T[N:2*N, N:2*N] = HxU - rAUd @ Gy @ Px
T[N:2*N, 2*N:3*N] = HyP - rAUd @ Gy @ Pp
T[2*N:3*N, 0:N] = Px
T[2*N:3*N, N:2*N] = Px
T[2*N:3*N, 2*N:3*N] = Pp
ev = np.linalg.eigvals(T)
print("time-step map spectral radius:", np.max(np.abs(ev)))
print("top:", np.sort(np.abs(ev))[-8:])
