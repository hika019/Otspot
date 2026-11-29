//! eps 単調性 sentinel (zero-Q lp-ipm crossover 経路)。
//!
//! 27e72910 で実測された逆転 (lp_problems bench, timeout 1000, jobs 6):
//! - dfl001: eps=1e-6 / 1e-8 で Optimal なのに eps=1e-4 では Stalled。ladder の
//!   最深 inner target が base cap で 1e-9 に止まり、crossover 認証可能な
//!   complementarity (comp 5.06e-6 ≤ LP_CERT_TOL 1e-4) に到達できる inner target
//!   1e-10 の attempt が ladder に存在しなかった。
//! - ken-18: eps=1e-6 で Optimal なのに eps=1e-4 では SuboptimalSolution。最初の
//!   rung が IPM native 座標で user_eps を証明して ladder が break した後、最終
//!   mint (payload 再構築後・固定 LP_CERT_TOL) が同一 iterate を demote した。
//!   (native comp 1.03e-7 / 変換後 reject — /tmp/opencode/epsmono 実測 trace)
//!
//! 修正 (`attempt.rs` ladder 絶対床 + `lp_dispatch.rs` mint 同一 predicate 受理)
//! により、いずれも eps=1e-4 で Optimal。より緩い eps がより厳しい eps より悪い
//! 結果にならないこと (eps 単調性) を実データで固定する。

use otspot::io::qps::parse_qps;
use otspot::options::{SolverOptions, Tolerance};
use otspot::problem::SolveStatus;
use otspot::qp::solve_qp_with;
use otspot_dev::bench_utils::{load_baseline_objectives, obj_within_tol, OBJ_MATCH_REL_TOL};
use std::path::Path;
use std::time::Instant;

const BASELINE_CSV: &str = "data/baseline_objectives/netlib_lp.csv";

fn solve_at_eps(qps: &str, eps: f64, budget_s: f64) -> (SolveStatus, f64, f64) {
    let path = Path::new(qps);
    assert!(
        path.exists(),
        "data missing: {qps} — lp_download script で取得"
    );
    let problem = parse_qps(path).expect("parse_qps");
    let mut opts = SolverOptions::default();
    opts.tolerance = Some(Tolerance::Custom(eps));
    opts.timeout_secs = Some(budget_s);
    let t0 = Instant::now();
    let result = solve_qp_with(&problem, &opts);
    (result.status, result.objective, t0.elapsed().as_secs_f64())
}

fn assert_matches_baseline(name: &str, obj: f64) {
    let baselines = load_baseline_objectives(Path::new(BASELINE_CSV)).expect("baseline csv");
    let expected = *baselines
        .get(name)
        .unwrap_or_else(|| panic!("baseline に {name} がない"));
    assert!(
        obj_within_tol(obj, expected, OBJ_MATCH_REL_TOL),
        "{name}: objective {obj:e} が baseline {expected:e} と不一致",
    );
}

#[test]
fn ken18_at_1e_minus4_not_suboptimal_via_mint_mismatch() {
    let (status, obj, wall) = solve_at_eps("data/lp_problems/ken-18.QPS", 1e-4, 300.0);
    eprintln!("[epsmono] ken-18 @1e-4: {status:?} obj={obj:e} wall={wall:.1}s");
    assert_matches_baseline("ken-18", obj);
    assert_eq!(
        status,
        SolveStatus::Optimal,
        "ken-18 @1e-4: ladder 受理と最終 mint の単一 certificate 化により Optimal \
         でなければならない (27e72910 では SuboptimalSolution に逆転していた)"
    );
}

#[test]
#[ignore = "heavy: dfl001 @1e-4 は ladder deep rung + crossover で実測 273s (budget 900s)"]
fn dfl001_at_1e_minus4_reaches_certifiable_inner_target() {
    let (status, obj, wall) = solve_at_eps("data/lp_problems/dfl001.QPS", 1e-4, 900.0);
    eprintln!("[epsmono] dfl001 @1e-4: {status:?} obj={obj:e} wall={wall:.1}s");
    assert_matches_baseline("dfl001", obj);
    assert_eq!(
        status,
        SolveStatus::Optimal,
        "dfl001 @1e-4: ladder 絶対床 (inner target 1e-10) により Optimal でなければ\n                             ならない (27e72910 では Stalled@1e-4、1e-6/1e-8 では\n                             Optimal という eps 単調性逆転が実測されていた)"
    );
}
