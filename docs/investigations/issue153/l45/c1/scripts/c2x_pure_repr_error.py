"""Pure representation error: solve each rep's f64-ROUNDED system (matrix and
rhs stored as f64) in 50-digit mpmath; forward-error vs exact-geometry ref.
Isolates entry-rounding amplification from factorization noise."""
import sys, json
sys.path.insert(0, 'scripts')
import numpy as np, mpmath as mp
mp.mp.dps = 50
import c2_checkpoint_replay as C
CAP, CAPB = C.CAP, C.CAPB
dims = C.parse_dims(C.CBF); blk_l = len(C.raw(CAP/'scaled_c')); soc = dims
m = blk_l + sum(soc); it = 20
s, z, x = (C.raw(CAP/f'it{it}_{v}') for v in ('s','z','x'))
rx64, rz64 = C.raw(CAP/f'it{it}_rx'), C.raw(CAP/f'it{it}_rz')
gcol, grow, gval = (C.raw(CAP/f'scaled_g_{k}') for k in ('col','row','val'))
gtrip = [(int(grow[k]), j, gval[k]) for j in range(blk_l) for k in range(int(gcol[j]), int(gcol[j+1]))]
s_mp, z_mp, x_mp = C.mp_vec(s), C.mp_vec(z), C.mp_vec(x)
Gmp = mp.zeros(m, blk_l)
for (r,c,v) in gtrip: Gmp[r,c]=mp.mpf(v)
cmp_ = C.mp_vec(C.raw(CAP/'scaled_c')); hmp = C.mp_vec(C.raw(CAP/'scaled_h'))
rx_ex = cmp_ + Gmp.T*z_mp; rz_ex = Gmp*x_mp + s_mp - hmp
W, Wi = C.geom_exact(s_mp, z_mp, blk_l, dims)
ow = mp.matrix([mp.sqrt(s_mp[i]/z_mp[i]) for i in range(blk_l)]); owi = mp.matrix([1/v for v in ow])
sysx = C.ExactSys(blk_l, dims, Gmp, rx_ex, rz_ex, W, Wi, ow, owi)
lam_ex = sysx.mul(Wi, s_mp); rc = mp.matrix([-v for v in lam_ex])
dxa_ex, dza_ex, dsa_ex = sysx.solve(rc)
out = {}
permD = [int(v) for v in C.raw(CAP/'kkt_order')]
permB = [int(v) for v in C.raw(CAPB/'kkt_order')]
nts = (('baseline', C.NTf64(blk_l, soc, s, z)),
       ('compensated', C.NTf64(blk_l, soc, s, z, det=C.jdet_comp_f)))
def col_f(v):
    c = mp.matrix(len(v),1)
    for i,xx in enumerate(v): c[i]=mp.mpf(xx)
    return c
ref = [float(v) for v in dxa_ex]+[float(v) for v in dza_ex]+[float(v) for v in dsa_ex]
for ntpol, nt in nts:
    for tag, w2pol, border, perm in (
        ('dense_baseline','dense_baseline',False,permD),
        ('dense_comp','dense_comp',False,permD),
        ('round_exact','round_exact',False,permD),
        ('eigen_jordan','eigen_jordan',False,permD),
        ('border', 'dense_baseline', True, permB)):
        A, total, n_e, m2, nb = C.build_kkt_matrix(nt, blk_l, soc, w2pol,
                                                   gtrip, 1e-10, border)
        Ap = A[np.ix_(perm, perm)]
        K = mp.matrix(Ap.tolist())
        wrc = nt.apply_w([float(v) for v in rc])
        rhs = np.zeros(total)
        for i in range(blk_l): rhs[i] = -rx64[i]
        for i in range(m): rhs[n_e+i] = -rz64[i] - wrc[i]
        sol = mp.lu_solve(K, col_f(rhs))
        dx = [float(sol[i]) for i in range(blk_l)]
        dz = [float(sol[n_e+i]) for i in range(m)]
        gdx = np.zeros(m)
        for (r,c,vv) in gtrip: gdx[r] += vv*dx[c]
        ds = [ -rz64[i] - gdx[i] for i in range(m)]
        fwd = C.rel(dx+dz+ds, ref)
        bnd_s, _ = sysx.step_bound(s_mp, C.mp_vec(ds))
        bnd_z, _ = sysx.step_bound(z_mp, C.mp_vec(dz))
        out[f'{ntpol}/{tag}'] = {'fwd_rel_l2_aff': fwd,
                                'bound_s': float(bnd_s), 'bound_z': float(bnd_z)}
        print(f'{ntpol}/{tag}: fwd={fwd:.3e} bd_s={float(bnd_s):.4f} bd_z={float(bnd_z):.4f}',
              flush=True)
json.dump(out, open('out/c2x_it20_pure_repr.json','w'), indent=1)
