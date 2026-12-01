//! 成分分割入口の意味論ガード (レビュー P1/P2 の revert sentinel)。
//!
//! P2: 行なし (箱のみ) 分割は閉形式で完結し simplex::solve_with を通らないため、
//! 求解オプション検証は分割入口で dispatch より前に走る。不正オプションの扱いが
//! 問題の連結性に依存しないことを固定する (revert すると箱 LP が Optimal を返す)。
//! P1: 副 A 行列の再構築は元 CSC ストレージの列スライスで行い、|v| <= DROP_TOL
//! の構造的非ゼロも一字一句保持する。`from_triplets` 経由 (DROP_TOL 除外) へ
//! revert すると knife-edge 問題の最適値が 1 にズレて赤になる。
//!
//! 期待値はすべて独立計算 (手計算の箱最適値 / 標準形シフト b' = 1 - 1e-16·1e16
//! = 0) と分割なし参照ソルバ結果から導出し、ソルバ出力からは導出していない。

use otspot_core::lp::solve_lp_with;
use otspot_core::options::SolverOptions;
use otspot_core::problem::{ConstraintType, LpProblem, SolveStatus};
use otspot_core::qp::{solve_qp_with, QpProblem};
use otspot_core::sparse::CscMatrix;

const INF: f64 = f64::INFINITY;

/// SolverOptions は non_exhaustive なので default + 部分設定ヘルパ経由で作る。
fn opts_with(prep: impl FnOnce(&mut SolverOptions)) -> SolverOptions {
    let mut o = SolverOptions::default();
    prep(&mut o);
    o
}

/// 行なし LP: min x0 + x1, x ∈ [0,1]²。変数 2 つが各自独立成分で、
/// 両成分が行なし → 閉形式 (solve_box_component) 経路のみで完結する。
fn rowless_box_lp() -> LpProblem {
    LpProblem::new_general(
        vec![1.0, 1.0],
        CscMatrix::new(0, 2),
        vec![],
        vec![],
        vec![(0.0, 1.0), (0.0, 1.0)],
        None,
    )
    .unwrap()
}

/// P2 sentinel: 不正オプション (primal_tol<=0 / threads=0 / timeout_secs<0) を
/// 閉形式経路に突っ込んでも Optimal になってはならない。simplex::solve_with の
/// 文書化済み挙動 (options.validate() 失敗 → NumericalError, obj=+inf) と
/// 同一の扱いを、連結性に依存しない分割入口検証で実現する。
#[test]
fn lp_split_invalid_options_rejected_before_closed_form() {
    // 対照: 正規オプションでは同じ問題が閉形式 Optimal (obj=0, 手計算:
    // 各座標 c>0 → x=lb=0)、分割発火 components=2。
    let base = solve_lp_with(&rowless_box_lp(), &SolverOptions::default());
    assert!(
        matches!(base.status, SolveStatus::Optimal),
        "{:?}",
        base.status
    );
    assert_eq!(base.objective, 0.0);
    assert_eq!(base.stats.lp_split_components, 2);

    // 各不正オプションセットも分割発火と同じ入口を通る (検証が dispatch より
    // 前なので components 主張は立たない)。
    let invalid = [
        opts_with(|o| o.primal_tol = -1.0),
        opts_with(|o| o.threads = 0),
        opts_with(|o| o.timeout_secs = Some(-1.0)),
    ];
    for opts in &invalid {
        let r = solve_lp_with(&rowless_box_lp(), opts);
        assert!(
            matches!(r.status, SolveStatus::NumericalError),
            "不正オプション field={:?} に対し status={:?} (期待 NumericalError)",
            opts.validate().err().map(|e| e.field),
            r.status
        );
        // 主張しない status: 目的値は +inf (Optimal の obj=0 が出てはならない)。
        assert_eq!(r.objective, INF);
        assert!(r.solution.is_empty());
    }
}

/// P1 sentinel: A の行 [1, 1e-16, 0] を from_raw_parts で格納 (列 2 は格納エントリ
/// なし = 孤立変数)、制約 x0 + 1e-16·x1 >= 1、境界 x0 >= 0、x1 固定 1e16、
/// x2 固定 0。x2 が独立成分なので分割が発火し、成分 {x0,x1} の副 A 再構築が
/// from_triplets 経由だと 1e-16 が DROP_TOL で落ちる。
///
/// 期待値オラクル (2 系統、いずれもソルバ出力以外から):
/// 1. 手計算: no-presolve 標準形は固定変数を先にシフトして b' = 1 - 1e-16·1e16
///    = 1 - 1.0 = 0 (standard_form.rs の `b[row] -= vals[k] * offset`、f64 で
///    厳密に 1.0) → x0 >= 0 だけで決まり obj = 0。
/// 2. 分割なし参照: 同一問題を x2 なし (単一成分で分割不发火) で解いた結果。
#[test]
fn lp_split_preserved_sub_tol_coefficient_matches_unsplit() {
    let opts = opts_with(|o| o.presolve = false);

    // 分割版 (x2 固定 0 の孤立成分が発火トリガ)。Q=0 転送入口は presolve=false
    // でも分割する (lp_dispatch が段分工順上 presolve を落とす規約)。
    let a3 = CscMatrix::from_raw_parts(1, 3, vec![0, 1, 2, 2], vec![0, 0], vec![1.0, 1e-16]);
    let qp3 = QpProblem::new(
        CscMatrix::new(3, 3),
        vec![1.0, 0.0, 0.0],
        a3,
        vec![1.0],
        vec![(0.0, INF), (1e16, 1e16), (0.0, 0.0)],
        vec![ConstraintType::Ge],
    )
    .unwrap();
    let split = solve_qp_with(&qp3, &opts);
    assert!(
        matches!(split.status, SolveStatus::Optimal),
        "{:?}",
        split.status
    );
    assert_eq!(
        split.stats.lp_split_components, 2,
        "x2 孤立で分割発火が必須"
    );

    // 分割なし参照 (x2 なし 2 変数同一構造 → 単一成分で分割不发火)。
    let a2 = CscMatrix::from_raw_parts(1, 2, vec![0, 1, 2], vec![0, 0], vec![1.0, 1e-16]);
    let qp2 = QpProblem::new(
        CscMatrix::new(2, 2),
        vec![1.0, 0.0],
        a2,
        vec![1.0],
        vec![(0.0, INF), (1e16, 1e16)],
        vec![ConstraintType::Ge],
    )
    .unwrap();
    let unsplit = solve_qp_with(&qp2, &opts);
    assert!(
        matches!(unsplit.status, SolveStatus::Optimal),
        "{:?}",
        unsplit.status
    );
    assert_eq!(unsplit.stats.lp_split_components, 0);

    // シフト先行 + 小係数保持の意味論: b' = 0 → 最適値は手計算の 0。
    // from_triplets revert 版は 1e-16 が先に落ちて x0 >= 1 → obj = 1 で赤。
    assert!(
        split.objective.abs() <= 1e-9,
        "obj={} (期待 0: 1e-16·1e16 のシフトで b' = 0)",
        split.objective
    );
    assert!(
        (split.objective - unsplit.objective).abs() <= 1e-9,
        "split={} unsplit={}",
        split.objective,
        unsplit.objective
    );
    assert_eq!(unsplit.objective, 0.0, "参照側も手計算値 0");

    // 点の据わり: x0 = 0 (制約は x1 の寄与で満たされる)、x1 = 1e16 固定、
    // x2 = 0 固定。x1 は桁が 1e16 なので相対許容で比較する。
    assert_eq!(split.solution.len(), 3);
    assert!(split.solution[0].abs() <= 1e-9, "x0={}", split.solution[0]);
    assert!(
        (split.solution[1] - 1e16).abs() <= 1e-9 * 1e16,
        "x1={}",
        split.solution[1]
    );
    assert_eq!(split.solution[2], 0.0);
}
