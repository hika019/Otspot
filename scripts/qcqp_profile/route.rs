// Appended to an isolated copy of qp/qcqp_route.rs by the profiling harness.
// The two aliases select the adapter and solver used in the corresponding revision.
pub fn profile_route(
    src: &QpProblem,
    opts: &SolverOptions,
    storage_only: bool,
    stage: fn(&str),
) -> Option<SolverResult> {
    stage("adapter");
    let raw = profile_adapter(src);
    stage("");
    if PROFILE_DENSE && storage_only && src.num_vars == 100_000 {
        assert!(matches!(
            &raw,
            Err(QcqpConversionError::DenseBudgetExceeded(_))
        ));
        assert!(storage_only && dense_conversion_demand_bytes(src) > 4_u128 << 30);
        println!(
            "QCQP refused dense_bytes={}",
            dense_conversion_demand_bytes(src)
        );
        return None;
    }
    let raw = raw.unwrap();
    assert_eq!(
        raw.quad.len(),
        src.quadratic_constraints
            .iter()
            .filter(|r| r.nnz() > 0)
            .count()
    );
    println!(
        "QCQP storage quad_rows={} dense_bytes={}",
        raw.quad.len(),
        dense_conversion_demand_bytes(src)
    );
    drop(raw);
    let g = global_options(opts);
    stage("root_including_adapter");
    let (root, seed) = build_nonconvex_with_root_box(src, g.feas_tol).unwrap();
    stage("");
    if storage_only {
        return None;
    }
    stage("static_and_relax");
    let lp = conic::nonconvex::profile_relax(&root);
    stage("");
    println!(
        "QCQP LP cols={} rows={} nnz={}",
        lp.n(),
        lp.p() + lp.m(),
        lp.a.nnz() + lp.g.nnz()
    );
    drop(lp);
    let c = conic_options(opts, resolve_deadline(opts));
    stage("global_including_relax");
    let res = profile_global(&root, &c, &g, seed.as_ref());
    stage("");
    let lower = res.objective + src.obj_offset - res.gap;
    println!(
        "QCQP bound lower={lower} gap={} nodes={}",
        res.gap, res.nodes
    );
    assert!((lower - (3.0 - src.num_vars as f64)).abs() <= opts.ipm_eps());
    stage("recover");
    let answer = global_result_to_solver_result(res, src.obj_offset);
    stage("");
    Some(answer)
}
