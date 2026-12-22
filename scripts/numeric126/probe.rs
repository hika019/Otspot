#[test]
fn replay() {
    let mut opts = otspot_core::options::SolverOptions::default();
    opts.timeout_secs = Some(1000.);
    opts.threads = 1;
    #[cfg(instrument)]
    {
        opts.schur_hint = Some(false);
    }
    for (path, truth) in [
        ("lp_problems/pilot4", -2581.1392641),
        ("maros_meszaros/HS76", -4.681818181818),
    ] {
        let p =
            otspot_io::qps::parse_qps(std::path::Path::new(&format!("data/{path}.QPS"))).unwrap();
        let start = std::time::Instant::now();
        let res = otspot_core::qp::solve_qp_with(&p, &opts);
        println!(
            "RESULT {path} {:?} {} {} {:?}",
            res.status,
            res.iterations,
            res.objective,
            start.elapsed()
        );
        assert_eq!(res.status, otspot_core::SolveStatus::Optimal);
        assert!((res.objective / truth - 1.).abs() < 1e-6);
        #[cfg(instrument)]
        if path.starts_with("lp") {
            otspot_core::latency();
        }
    }
}
