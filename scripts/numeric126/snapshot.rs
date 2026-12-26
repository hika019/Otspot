fn snapshot(
    ctx: &FactorizeContext<'_>,
    k: &CscMatrix,
    pk: &CscMatrix,
    perm: &[usize],
    f: &KktFactor,
    rho: f64,
    delta: f64,
) {
    use otspot_num::linalg::kkt_solver::factorize_kkt_with_cached_perm_par as fresh;
    let eye: Vec<_> = (0..k.nrows()).collect();
    let mut dd = ctx.kkt_cfg;
    dd.dd_ldl = true;
    let identity = fresh(k, &eye, None, &ctx.kkt_cfg, Par::Seq).unwrap();
    let higher = fresh(k, perm, None, &dd, Par::Seq).unwrap();
    println!(
        "KKT {:?} {:?} {:?} {:?} {:?} {:?} {rho:?} {delta:?}",
        ctx.problem.q.to_dense_rows(),
        ctx.a_ext.to_dense_rows(),
        ctx.sigma_vec,
        k.to_dense_rows(),
        pk.to_dense_rows(),
        perm
    );
    for (name, factor) in [("amd", f), ("natural", &identity), ("dd", &higher)] {
        match factor {
            KktFactor::Direct(ldl) => ldl.record_factor(name),
            KktFactor::DirectDd(ldl) => ldl.record_factor(name),
        }
    }
    let mut rhs = ctx.r_d_pmm.to_vec();
    for (i, &r) in ctx.r_p_pmm.iter().enumerate() {
        rhs.push(if ctx.is_eq_ext[i] { r } else { r + ctx.s[i] });
    }
    for b in [rhs, eye.iter().map(|i| 1. / (i + 1) as f64).collect()] {
        let mut x = vec![0.; b.len()];
        for (name, factor) in [("amd", f), ("natural", &identity), ("dd", &higher)] {
            x.fill(f64::NAN);
            factor.solve_with_deadline(&b, &mut x, None).unwrap();
            println!("RHS {name} {b:?} {x:?}");
        }
    }
}
