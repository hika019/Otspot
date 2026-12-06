"""C-2 early/mid-trajectory sweep: replay the dense-run captured states
it0..it21, solve affine+corrector in f64 for (dense W2 baseline) and
(rank-1 border) at delta=1e-10, and measure vs the exact 60-digit reference
direction computed at the SAME state.

Outputs per state per rep: alpha_aff/alpha, fwd rel-l2 vs exact ref (affine
and corrector), resid vs exact-geometry eqs, pivot stats, direction error vs
the Rust-captured f64 direction.
"""
import sys
import os
import json
import math
import numpy as np
import mpmath as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c2_checkpoint_replay as C  # noqa: E402

mp.mp.dps = 60
CAP, CAPB = C.CAP, C.CAPB


def main():
    iters = [int(a) for a in sys.argv[1:]] or list(range(0, 22))
    dims = C.parse_dims(C.CBF)
    blk_l = len(C.raw(CAP / 'scaled_c'))
    soc = dims
    m = blk_l + sum(soc)
    nuz = blk_l + len(soc)
    gcol, grow, gval = (C.raw(CAP / f'scaled_g_{k}')
                        for k in ('col', 'row', 'val'))
    gtrip = [(int(grow[k]), j, gval[k])
             for j in range(blk_l)
             for k in range(int(gcol[j]), int(gcol[j + 1]))]
    permD = [int(v) for v in C.raw(CAP / 'kkt_order')]
    permB = [int(v) for v in C.raw(CAPB / 'kkt_order')]
    h = C.raw(CAP / 'scaled_h')
    out = {}
    for it in iters:
        s, z, x = (C.raw(CAP / f'it{it}_{v}') for v in ('s', 'z', 'x'))
        rx64, rz64 = C.raw(CAP / f'it{it}_rx'), C.raw(CAP / f'it{it}_rz')
        has_cap = (CAP / f'it{it}_dx_a').exists()
        rec = {}
        mp.mp.dps = 60
        s_mp, z_mp, x_mp = C.mp_vec(s), C.mp_vec(z), C.mp_vec(x)
        Gmp = mp.zeros(m, blk_l)
        for (r, c, v) in gtrip:
            Gmp[r, c] = mp.mpf(v)
        cmp_ = C.mp_vec(C.raw(CAP / 'scaled_c'))
        hmp = C.mp_vec(h)
        rx_ex = cmp_ + Gmp.T * z_mp
        rz_ex = Gmp * x_mp + s_mp - hmp
        try:
            W, Wi = C.geom_exact(s_mp, z_mp, blk_l, dims)
        except ValueError as e:
            out[f'it{it}'] = {'dead_raw': str(e)}
            continue
        ow = mp.matrix([mp.sqrt(s_mp[i] / z_mp[i]) for i in range(blk_l)])
        owi = mp.matrix([1 / v for v in ow])
        sysx = C.ExactSys(blk_l, dims, Gmp, rx_ex, rz_ex, W, Wi, ow, owi)
        lam_ex = sysx.mul(Wi, s_mp)
        rc_a = mp.matrix([-v for v in lam_ex])
        dxa, dza, dsa = sysx.solve(rc_a)
        bsa, isa = sysx.step_bound(s_mp, dsa)
        bza, iza = sysx.step_bound(z_mp, dza)
        a_aff = min(bsa, bza, mp.mpf(1))
        mu = mp.fdot(s_mp, z_mp) / nuz
        dsw, dzw = sysx.mul(Wi, dsa), sysx.mul(W, dza)
        corr = sysx.jprod(dsw, dzw)
        ll = sysx.jprod(lam_ex, lam_ex)
        mu_aff = mp.fdot(s_mp + a_aff * dsa, z_mp + a_aff * dza) / nuz
        sigma = (mu_aff / mu) ** 3
        tE = mp.zeros(m, 1)
        for i in range(blk_l):
            tE[i] = 1
        off = blk_l
        for d_ in dims:
            tE[off] = 1
            off += d_
        rc_c = sysx.jdiv_mp(lam_ex, sigma * mu * tE - ll - corr)
        dxc, dzc, dsc = sysx.solve(rc_c)
        bs, _ = sysx.step_bound(s_mp, dsc)
        bz, _ = sysx.step_bound(z_mp, dzc)
        alpha = min(C.THETA * min(bs, bz), mp.mpf(1))
        rec['exact'] = {
            'alpha_aff': float(a_aff), 'alpha': float(alpha),
            'sigma': float(sigma),
            'mu': float(mu), 'mu_aff': float(mu_aff)}
        ref_a = ([float(v) for v in dxa] + [float(v) for v in dza]
                 + [float(v) for v in dsa])
        ref_c = ([float(v) for v in dxc] + [float(v) for v in dzc]
                 + [float(v) for v in dsc])
        nt = C.NTf64(blk_l, soc, s, z)
        dead = nt.dead()
        rec['nt_dead'] = None if dead is None else str(dead)
        if dead is None:
            for tag, border, perm in (('dense', False, permD),
                                      ('border', True, permB)):
                st = C.f64_pipeline(nt, 'dense_baseline', border, blk_l,
                                    soc, gtrip, s, z, rx64, rz64, perm,
                                    delta=1e-10)
                if st.get('status') != 'ok':
                    rec[tag] = {'status': st['status']}
                    continue
                row = {'alpha_aff': st['alpha_aff'], 'alpha': st['alpha'],
                       'sigma': st['sigma'],
                       'piv_min_abs': st['piv_min_abs'],
                       'piv_reg': st['piv_reg_count']}
                row['fwd_a_vs_exact'] = C.rel(
                    st['dx_a'] + st['dz_a'] + st['ds_a'], ref_a)
                row['fwd_c_vs_exact'] = C.rel(
                    st['dx'] + st['dz'] + st['ds'], ref_c)
                if has_cap:
                    cap_dx_a = C.raw(CAP / f'it{it}_dx_a')
                    cap_dx = C.raw(CAP / f'it{it}_dx')
                    cap_dz = C.raw(CAP / f'it{it}_dz')
                    cap_ds = C.raw(CAP / f'it{it}_ds')
                    row['fwd_a_dx_vs_captured'] = C.rel(st['dx_a'],
                                                        list(cap_dx_a))
                    row['fwd_c_vs_captured'] = C.rel(
                        st['dx'] + st['dz'] + st['ds'],
                        list(cap_dx) + list(cap_dz) + list(cap_ds))
                rec[tag] = row
        if has_cap:
            aa, ac = C.raw(CAP / f'it{it}_alpha')
            rec['captured'] = {'alpha_aff': aa, 'alpha': ac}
        out[f'it{it}'] = rec
        print(f"it{it}: exact a_aff={rec['exact']['alpha_aff']:.6f} "
              f"a={rec['exact']['alpha']:.6f}"
              + (f" cap=({rec['captured']['alpha_aff']:.6f},"
                 f"{rec['captured']['alpha']:.6f})"
                 if 'captured' in rec else ''), flush=True)
        for tag in ('dense', 'border'):
            if tag in rec:
                if 'status' in rec[tag]:
                    print(f"   {tag}: {rec[tag]['status']}")
                else:
                    r = rec[tag]
                    print(f"   {tag}: a_aff={r['alpha_aff']:.6f} "
                          f"a={r['alpha']:.6f} "
                          f"fwdA={r.get('fwd_a_vs_exact', float('nan')):.2e} "
                          f"fwdC={r.get('fwd_c_vs_exact', float('nan')):.2e} "
                          f"fwdA_cap={r.get('fwd_a_dx_vs_captured', -1):.1e} "
                          f"pivmin={r['piv_min_abs']:.1e} nreg={r['piv_reg']}")
    with open(f'out/c2b_sweep_{iters[0]}_{iters[-1]}.json', 'w') as f:
        json.dump(out, f, indent=1)


main()
