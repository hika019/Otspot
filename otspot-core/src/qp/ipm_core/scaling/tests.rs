//! Ruiz スケーリング単体テスト。
//!
//! `scripts/sentinel_red_green.py` の overlay 契約 (`/// sentinel:` テストは
//! 本番コードを含まないテスト定義ファイルで定義し base commit での red を
//! CI が検証できる位置に置く) に従い、scaling.rs から独立ファイルへ分離した。
//! `scaling.rs` 側の `mod tests;` 宣言によりモジュール経路
//! (`qp::ipm_core::scaling::tests`) は分離前と同一で、既存テスト名は変わらない。

use super::*;
use crate::problem::SolveStatus;
use otspot_num::linalg::ruiz::RuizScaler;

#[test]
fn compute_amplification_includes_dual_side() {
    let mut scaler = RuizScaler::new(2, 2);
    scaler.e = vec![0.01, 1.0];
    scaler.d = vec![0.001, 1.0];
    scaler.c = 0.1;
    let amp = compute_amplification(&scaler);
    assert!((amp - 10000.0).abs() < 1.0, "got {:.3e}", amp);
}

#[test]
fn compute_amplification_primal_dominant() {
    let mut scaler = RuizScaler::new(2, 2);
    scaler.e = vec![1e-5, 1.0];
    scaler.d = vec![0.5, 1.0];
    scaler.c = 1.0;
    let amp = compute_amplification(&scaler);
    assert!((amp - 1e5).abs() < 10.0, "got {:.3e}", amp);
}

fn one_var_problem() -> QpProblem {
    let q = otspot_num::sparse::CscMatrix::new(1, 1);
    let a = otspot_num::sparse::CscMatrix::new(0, 1);
    crate::qp::problem::QpProblem::new_all_le(
        q,
        vec![1.0],
        a,
        vec![],
        vec![(0.0_f64, f64::INFINITY)],
    )
    .unwrap()
}

/// Sentinel: unscale は status を書き換えない (旧実装の Suboptimal→Optimal 昇格 /
/// MaxIterations remap を復活させると FAIL する)。手計算オラクル:
/// d=[2], c=0.5 で x_orig = d·x_s = 2·3 = 6, obj_orig = obj_s / c = 1/0.5 = 2。
#[test]
fn unscale_is_pure_and_status_preserving() {
    let problem = one_var_problem();
    let mut scaler = RuizScaler::new(1, 0);
    scaler.d = vec![2.0];
    scaler.e = vec![];
    scaler.c = 0.5;
    for status in [
        SolveStatus::Optimal,
        SolveStatus::Stalled,
        SolveStatus::MaxIterations,
        SolveStatus::Timeout,
        SolveStatus::LocallyOptimal,
    ] {
        let result = SolverResult {
            status: status.clone(),
            objective: 1.0,
            solution: vec![3.0],
            dual_solution: vec![],
            bound_duals: vec![],
            ..Default::default()
        };
        let un = unscale_ipm_result(result, &scaler, &problem);
        assert_eq!(un.status, status, "status must pass through unchanged");
        assert!((un.solution[0] - 6.0).abs() < 1e-15, "x = d·x_s = 6");
        assert!((un.objective - 2.0).abs() < 1e-15, "obj = obj_s/c = 2");
    }
}

/// Sentinel: 解なし結果 (NumericalError 等) は無変換で返る。
#[test]
fn unscale_passes_through_empty_solution() {
    let problem = one_var_problem();
    let mut scaler = RuizScaler::new(1, 0);
    scaler.d = vec![2.0];
    scaler.e = vec![];
    scaler.c = 0.5;
    let result = SolverResult {
        status: SolveStatus::NumericalError,
        objective: f64::INFINITY,
        ..Default::default()
    };
    let un = unscale_ipm_result(result, &scaler, &problem);
    assert_eq!(un.status, SolveStatus::NumericalError);
    assert!(un.solution.is_empty());
    assert!(un.objective.is_infinite());
}

/// sentinel: scaled eps の商 inf 溢れ回帰を張る。scaled_eps_for の
/// is_finite 退避を revert (素の `(user_eps / amplification).max(EPS_FLOOR)`
/// 式へ戻す) と、溢れ入力で eps が +inf となり is_finite と退避値一致の
/// assert が即座に fail する (millisecond 規模。ハングではない)。
/// オラクル: IEEE 754 除算を手計算独立再計算 — 1e-6/1e-320 = 1e314 >
/// f64::MAX、1e-6/0 = +inf、1e303/3.16e-6 = 3.16e308 > f64::MAX。
#[test]
fn scaled_eps_finite_when_quotient_overflows() {
    // (user_eps, amplification)。監査実測の amp ~3.16e-6 (係数 ~1e-8 データ)
    // と Custom validate を通過する有限正値 eps の組み合わせ。
    for (user_eps, amp) in [(1e-6_f64, 1e-320_f64), (1e-6, 0.0), (1e303, 3.16e-6)] {
        // 入力が本当に溢れケースであることを先に固定 (定数 drift 防止)。
        assert!(
            !(user_eps / amp).is_finite(),
            "oracle input invalid: {user_eps}/{amp} は有限"
        );
        let eps = scaled_eps_for(user_eps, amp);
        assert!(
            eps.is_finite(),
            "商が溢れる ({user_eps}/{amp}) の eps が非有限: {eps} — \
             converged が初期点で自明成立する内部 eps の復活"
        );
        assert_eq!(
            eps,
            user_eps.max(EPS_FLOOR),
            "退避値は amplification 前の user eps (EPS_FLOOR 下限付き) のはず"
        );
    }
}

#[test]
fn scaled_eps_finite_path_matches_original_expression_bitwise() {
    // 修正前の式そのもの (有限商経路は byte-identical でなければならない)。
    let old_expr = |u: f64, a: f64| (u / a).max(EPS_FLOOR);
    for (u, a) in [
        (1e-6_f64, 1.0_f64),
        (1e-6, 100.0),
        (1e-6, 3.16e-6),
        (1e-6, 1e-300),
        (1e-4, 1e295),
        (1e-6, f64::MAX),
        (f64::MAX, 2.0),
    ] {
        assert!(
            (u / a).is_finite(),
            "oracle input invalid: {u}/{a} は非有限"
        );
        assert_eq!(
            scaled_eps_for(u, a),
            old_expr(u, a),
            "有限商 ({u}/{a}) の結果が修正前式と 비트単位で不一致"
        );
    }
}

#[test]
fn scaled_eps_no_upper_clamp_for_huge_finite_quotient() {
    // 修正は上限クランプを追加しない (amp<1 の緩みは本修正のスコープ外)。
    let eps = scaled_eps_for(f64::MAX, 2.0);
    assert!(eps.is_finite(), "f64::MAX/2 は有限: got {eps}");
    assert_eq!(eps, f64::MAX / 2.0);
}

#[test]
fn scaled_eps_floor_lower_bound_still_applied() {
    // EPS_FLOOR ≈ 2.22e-14 (100·f64::EPSILON) 下限は退避経路にも保持される。
    assert_eq!(scaled_eps_for(1e-20, 1.0), EPS_FLOOR);
    assert_eq!(scaled_eps_for(1e-300, 1e3), EPS_FLOOR);
    assert_eq!(scaled_eps_for(EPS_FLOOR, 1.0), EPS_FLOOR);
    assert!(
        scaled_eps_for(1e-6, 1e3) > EPS_FLOOR,
        "通常の tighten は floor に触れない"
    );
}

#[test]
fn ruiz_ray_recovery_is_independent_of_solution_storage() {
    use crate::problem::RayCertificate;
    let mut problem = one_var_problem();
    problem.c[0] = -1.;
    let mut scale = RuizScaler::new(1, 0);
    scale.d[0] = 2.;
    // min -x, x >= 0. Transform x = 2 x', including base and direction.
    let mut result = SolverResult::unbounded();
    result.stats.unbounded_ray_certified = true;
    result.ray_certificate = Some(RayCertificate {
        direction: vec![1.],
        base_point: vec![3.],
    });
    let unscaled = unscale_ipm_result(result.clone(), &scale, &problem);
    assert!(unscaled.solution.is_empty());
    let ray = unscaled.ray_certificate.unwrap();
    assert_eq!(ray.base_point, [6.]);
    assert_eq!(ray.direction, [2.]);
    // A finite upper bound excludes every positive direction.
    problem.bounds[0].1 = 8.;
    assert!(unscale_ipm_result(result, &scale, &problem)
        .ray_certificate
        .is_none());
}
