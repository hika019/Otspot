//! Maros-Meszaros QPS ベンチマーク
//!
//! Usage: `qps_benchmark <data_dir> [--eps <value>] [--dual-advanced]`
//! 指定ディレクトリ内の全*.QPSファイルを parse_qps → solve_qp_with で実行し、
//! 結果テーブルをstdoutに出力する。
//!
//! 各問題に10秒のタイムアウトを設ける（solver内部の協調的タイムアウト機構を使用）。

#[global_allocator]
static GLOBAL: otspot_dev::allocstats::CountedMiMalloc = otspot_dev::allocstats::CountedMiMalloc;

use std::collections::HashMap;
use std::env;
use std::path::Path;
use std::time::Instant;

use otspot_core::options::{SimplexMethod, SolverOptions, Tolerance};
#[cfg(test)]
use otspot_core::problem::TimingBreakdown;
use otspot_core::problem::{ConstraintType, SolveStatus, SolverResult};
use otspot_core::qp::{solve_qp_with, QpProblem};
use otspot_dev::bench_utils::{
    check_baseline_objective, compute_dfeas_componentwise, compute_dfeas_orig,
    compute_pfeas_normalized, detect_csv_path, load_baseline_objectives, load_expected_statuses,
    ExpectedStatus, ObjCheckResult,
};
use otspot_io::qps::parse_qps;

/// pfeas両側チェック + bfeas
///
/// Eq制約: |Ax_i - b_i|（両方向）
/// Ge制約: max(0, b_i - Ax_i)（下方向）
/// Le制約: max(0, Ax_i - b_i)（上方向、デフォルト）
fn compute_primal_quality(prob: &QpProblem, solution: &[f64]) -> (f64, f64) {
    if solution.is_empty()
        || solution.len() != prob.num_vars
        || solution.iter().any(|v| !v.is_finite())
    {
        return (f64::NAN, f64::NAN);
    }

    let pfeas = match prob.a.mat_vec_mul(solution) {
        Ok(ax) => ax
            .iter()
            .zip(prob.b.iter())
            .enumerate()
            .map(|(i, (&ax_i, &b_i))| match prob.constraint_types.get(i) {
                Some(ConstraintType::Eq) => (ax_i - b_i).abs(),
                Some(ConstraintType::Ge) => (b_i - ax_i).max(0.0),
                _ => (ax_i - b_i).max(0.0),
            })
            .fold(0.0_f64, f64::max),
        Err(_) => f64::NAN,
    };

    // bfeas: component-wise bound feasibility. Global scaling can hide a
    // materially violated small bound when another variable is huge.
    let mut max_v = 0.0_f64;
    for (&xi, &(lb, ub)) in solution.iter().zip(prob.bounds.iter()) {
        let lb_viol = if lb.is_finite() {
            (lb - xi).max(0.0) / (1.0 + xi.abs() + lb.abs())
        } else {
            0.0
        };
        let ub_viol = if ub.is_finite() {
            (xi - ub).max(0.0) / (1.0 + xi.abs() + ub.abs())
        } else {
            0.0
        };
        max_v = max_v.max(lb_viol.max(ub_viol));
    }
    let bfeas = max_v;

    (pfeas, bfeas)
}

fn options_for_problem(
    opts: &SolverOptions,
    name: &str,
    baseline_objectives: &HashMap<String, f64>,
) -> SolverOptions {
    let mut solve_opts = opts.clone();
    if let Some(&known) = baseline_objectives.get(name) {
        solve_opts.known_optimal_obj = Some(known);
    }
    solve_opts
}

fn residual_exceeds_eps(value: f64, eps: f64) -> bool {
    !value.is_finite() || value > eps
}

fn dual_payload_summary(result: &otspot_core::problem::SolverResult) -> String {
    format!(
        "dual_len={} bd_len={} rc_len={}",
        result.dual_solution.len(),
        result.bound_duals.len(),
        result.reduced_costs.len()
    )
}

fn seconds_from_us(us: u64) -> f64 {
    us as f64 / 1_000_000.0
}

fn phase_timing_note(result: &SolverResult) -> String {
    let Some(tb) = result.timing_breakdown else {
        return String::new();
    };
    let mut fields = vec![
        format!("presolve={:.3}s", seconds_from_us(tb.presolve_us)),
        format!("core={:.3}s", seconds_from_us(tb.solve_us)),
        format!("postsolve={:.3}s", seconds_from_us(tb.postsolve_us)),
    ];
    if tb.ipm_factorize_us > 0 || tb.ipm_solve_us > 0 || tb.ipm_reg_retries > 0 {
        fields.push(format!(
            "ipm_factor={:.3}s",
            seconds_from_us(tb.ipm_factorize_us)
        ));
        fields.push(format!(
            "ipm_solve={:.3}s",
            seconds_from_us(tb.ipm_solve_us)
        ));
        fields.push(format!("ipm_reg_retries={}", tb.ipm_reg_retries));
    }
    if tb.postsolve_map_us > 0
        || tb.postsolve_lsq_us > 0
        || tb.postsolve_recovery_us > 0
        || tb.postsolve_refine_us > 0
        || tb.postsolve_krylov_ir_us > 0
    {
        fields.push(format!(
            "post_map={:.3}s",
            seconds_from_us(tb.postsolve_map_us)
        ));
        fields.push(format!(
            "post_lsq={:.3}s",
            seconds_from_us(tb.postsolve_lsq_us)
        ));
        fields.push(format!(
            "post_recovery={:.3}s",
            seconds_from_us(tb.postsolve_recovery_us)
        ));
        fields.push(format!(
            "post_refine={:.3}s",
            seconds_from_us(tb.postsolve_refine_us)
        ));
        fields.push(format!(
            "post_krylov={:.3}s",
            seconds_from_us(tb.postsolve_krylov_ir_us)
        ));
    }
    format!("phase=({})", fields.join(" "))
}

/// P0 診断ダンプ (dev bench 表示専用)。全 attempt・排他的 bucket・回数を、
/// 時間行と回数行を分けて描画する (count を µs と混在させない表示側の約束)。
fn solve_diagnostics_lines(diag: &otspot_core::qp::diagnostics::SolveDiagnostics) -> Vec<String> {
    let s = |us: u64| format!("{:.3}", us as f64 / 1_000_000.0);
    // R3: 公開 TimingBreakdown.postsolve_us は全 attempt 合計。診断 record 側の
    // 合計も併記して、公開集計との一致を確認できるようにする。
    let postsolve_all_us: u64 = diag.attempts.iter().map(|a| a.postsolve_us).sum();
    let postsolve_pub_us = diag
        .published_attempt()
        .and_then(|id| diag.attempts.iter().find(|a| a.id == id))
        .map_or(0, |a| a.postsolve_us);
    let mut out = vec![format!(
        "  solve_diag total={}s presolve={}s attempts={}s fverify={}s other={} pub={} neg_other_attempts={} postsolve_pub={}s postsolve_all={}s",
        s(diag.total_us),
        s(diag.presolve_us),
        s(diag.attempts_wall_sum_us()),
        s(diag.final_verification_us),
        diag.other_us(),
        diag.published_attempt()
            .map_or("-".to_string(), |i| i.to_string()),
        diag.inconsistent_attempt_count(),
        s(postsolve_pub_us),
        s(postsolve_all_us),
    )];
    for a in &diag.attempts {
        out.push(format!(
            "    #{} {} ruiz={} tighten={:.1}{} term={} iters={} wall={}s init={}s postsolve={}s verify={}s other={}",
            a.id,
            a.kind,
            a.use_ruiz,
            a.tighten,
            if a.published { "*" } else { "" },
            a.termination.map_or("-".to_string(), |t| format!("{t:?}")),
            a.iterations,
            s(a.wall_us),
            s(a.init_us),
            s(a.postsolve_us),
            s(a.verification_us),
            a.other_us(),
        ));
        out.push(format!(
            "      ipm total={}s asm={}s factor={}s probe={}s solve={}s resid={}s other={}",
            s(a.ipm.total_us),
            s(a.ipm.assembly_us),
            s(a.ipm.factor_us),
            s(a.ipm.probe_us),
            s(a.ipm.linear_solve_us),
            s(a.ipm.residual_update_us),
            a.ipm.other_us(),
        ));
        out.push(format!(
            "      counts iter={} reg={} probe={} factor={} mat_o={} mat_p={} schur={} psd={} transpose={} pg={} lsq={} ir={} refit={} irls={}",
            a.counts.ipm_iterations,
            a.counts.kkt_reg_retries,
            a.counts.kkt_health_probes,
            a.counts.kkt_factorize_attempts,
            a.counts.materialize_original_calls,
            a.counts.materialize_permuted_calls,
            a.counts.kkt_schur_builds,
            a.counts.psd_checks,
            a.counts.transpose_constructions,
            a.counts.postsolve_pg_iterations,
            a.counts.postsolve_lsq_iterations,
            a.counts.postsolve_ir_iterations,
            a.counts.postsolve_refit_iterations,
            a.counts.postsolve_irls_iterations,
        ));
    }
    out
}

fn append_phase_timing(mut note: String, result: &SolverResult) -> String {
    let timing = phase_timing_note(result);
    if timing.is_empty() {
        return note;
    }
    if !note.is_empty() {
        note.push(' ');
    }
    note.push_str(&timing);
    note
}

fn append_route_stats(mut note: String, result: &SolverResult) -> String {
    if result.stats.bounded_eq_ub_path {
        if !note.is_empty() {
            note.push(' ');
        }
        note.push_str("bounded_eq_ub=1");
    }
    if result.stats.lp_split_components >= 2 {
        if !note.is_empty() {
            note.push(' ');
        }
        note.push_str(&format!("lp_split={}", result.stats.lp_split_components));
    }
    note
}

#[allow(clippy::items_after_test_module)] // fn main() follows this module; reorganising is disruptive
#[cfg(test)]
mod tests {
    use super::*;
    use otspot_core::problem::ConstraintType;
    use otspot_core::sparse::CscMatrix;

    /// Eq制約の下方向違反がpfeasに反映される
    #[test]
    fn test_pfeas_eq_constraint_violation() {
        // Ax = b: A=[[1.0]], b=[5.0]
        // x=[3.0] → |1*3 - 5| = 2.0 (下方向違反)
        // x=[7.0] → |1*7 - 5| = 2.0 (上方向違反)
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let b = vec![5.0];
        let bounds = vec![(0.0, f64::INFINITY)];
        let mut prob = QpProblem::new(
            CscMatrix::new(1, 1),
            vec![1.0],
            a,
            b,
            bounds,
            vec![ConstraintType::Eq],
        )
        .unwrap();
        prob.obj_offset = 0.0;

        // 下方向違反: x=3 < b=5
        let (pfeas_down, _) = compute_primal_quality(&prob, &[3.0]);
        assert!(
            (pfeas_down - 2.0).abs() < 1e-10,
            "Eq下方向違反: expected pfeas=2.0, got {}",
            pfeas_down
        );

        // 上方向違反: x=7 > b=5
        let (pfeas_up, _) = compute_primal_quality(&prob, &[7.0]);
        assert!(
            (pfeas_up - 2.0).abs() < 1e-10,
            "Eq上方向違反: expected pfeas=2.0, got {}",
            pfeas_up
        );

        // 境界: x=5 → 違反なし
        let (pfeas_ok, _) = compute_primal_quality(&prob, &[5.0]);
        assert!(
            pfeas_ok < 1e-10,
            "Eq充足: expected pfeas≈0.0, got {}",
            pfeas_ok
        );
    }

    /// Ge制約の違反計算が正しい
    #[test]
    fn test_pfeas_ge_constraint() {
        // Ge制約: Ax >= b → A=[[1.0]], b=[5.0]
        // x=[3.0] → max(0, 5-3) = 2.0 (違反)
        // x=[7.0] → max(0, 5-7) = 0.0 (充足)
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let b = vec![5.0];
        let bounds = vec![(0.0, f64::INFINITY)];
        let prob = QpProblem::new(
            CscMatrix::new(1, 1),
            vec![1.0],
            a,
            b,
            bounds,
            vec![ConstraintType::Ge],
        )
        .unwrap();

        // 違反: x=3 < b=5
        let (pfeas_viol, _) = compute_primal_quality(&prob, &[3.0]);
        assert!(
            (pfeas_viol - 2.0).abs() < 1e-10,
            "Ge違反: expected pfeas=2.0, got {}",
            pfeas_viol
        );

        // 充足: x=7 >= b=5
        let (pfeas_ok, _) = compute_primal_quality(&prob, &[7.0]);
        assert!(
            pfeas_ok < 1e-10,
            "Ge充足: expected pfeas=0.0, got {}",
            pfeas_ok
        );
    }

    /// e226: the baseline holds the full objective (cᵀx* = -18.751929066 plus
    /// constant 7.113, HiGHS -11.638929066). The constant-free Netlib value must
    /// not pass.
    #[test]
    fn test_objective_check_compares_full_objective_verbatim() {
        let mut known = HashMap::new();
        known.insert("e226".to_string(), -11.638_929_066);

        let ok = check_baseline_objective("e226", -11.638_929_066, &known, 1e-9);
        assert!(matches!(ok, ObjCheckResult::Ok { .. }));
        let without_constant = check_baseline_objective("e226", -18.751_929_066, &known, 1e-9);
        assert!(matches!(without_constant, ObjCheckResult::Mismatch { .. }));
    }

    #[test]
    fn test_known_objective_passed_to_solver_verbatim() {
        let mut known = HashMap::new();
        known.insert("e226".to_string(), -11.638_929_066);

        let solve_opts = options_for_problem(&SolverOptions::default(), "e226", &known);
        assert_eq!(solve_opts.known_optimal_obj, Some(-11.638_929_066));
        let absent = options_for_problem(&SolverOptions::default(), "toy", &known);
        assert_eq!(absent.known_optimal_obj, None);
    }

    #[test]
    fn test_nonfinite_residuals_fail_quality_gate() {
        assert!(residual_exceeds_eps(f64::NAN, 1e-6));
        assert!(residual_exceeds_eps(f64::INFINITY, 1e-6));
        assert!(residual_exceeds_eps(1e-5, 1e-6));
        assert!(!residual_exceeds_eps(1e-7, 1e-6));
    }

    #[test]
    fn phase_timing_includes_ldl_retries_and_postsolve_stages() {
        let mut td = TimingBreakdown::default();
        td.presolve_us = 1_000;
        td.solve_us = 2_000;
        td.postsolve_us = 3_000;
        td.ipm_factorize_us = 4_000;
        td.ipm_solve_us = 5_000;
        td.ipm_reg_retries = 2;
        td.postsolve_map_us = 6_000;
        td.postsolve_lsq_us = 7_000;
        td.postsolve_recovery_us = 8_000;
        td.postsolve_refine_us = 9_000;
        td.postsolve_krylov_ir_us = 10_000;
        let mut result = SolverResult::default();
        result.timing_breakdown = Some(td);

        let note = phase_timing_note(&result);

        assert!(note.contains("phase=("));
        assert!(note.contains("presolve=0.001s"));
        assert!(note.contains("core=0.002s"));
        assert!(note.contains("postsolve=0.003s"));
        assert!(note.contains("ipm_factor=0.004s"));
        assert!(note.contains("ipm_solve=0.005s"));
        assert!(note.contains("ipm_reg_retries=2"));
        assert!(note.contains("post_map=0.006s"));
        assert!(note.contains("post_lsq=0.007s"));
        assert!(note.contains("post_recovery=0.008s"));
        assert!(note.contains("post_refine=0.009s"));
        assert!(note.contains("post_krylov=0.010s"));
    }

    /// load_expected_statuses が INFEASIBLE エントリを正しく読む
    #[test]
    fn test_expected_status_infeasible_loaded() {
        use otspot_dev::bench_utils::{load_expected_statuses, ExpectedStatus};
        use std::io::Write;

        let csv = "problem_name,optimal_obj,source\n\
            galenet,INFEASIBLE,https://www.netlib.org/lp/infeas/readme\n\
            klein1,INFEASIBLE,https://www.netlib.org/lp/infeas/readme\n\
            afiro,-4.6475314286e+02,https://www.netlib.org/lp/data/readme\n";

        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(csv.as_bytes()).unwrap();
        let statuses = load_expected_statuses(tmp.path());

        assert_eq!(statuses.get("galenet"), Some(&ExpectedStatus::Infeasible));
        assert_eq!(statuses.get("klein1"), Some(&ExpectedStatus::Infeasible));
        // 数値エントリは Optimal
        assert_eq!(statuses.get("afiro"), Some(&ExpectedStatus::Optimal));
        // 存在しない問題は None
        assert_eq!(statuses.get("nonexistent"), None);
    }
}

fn main() {
    // bench_parallel.sh 経由でのみ実行可能（直接実行禁止）
    if std::env::var("_BENCH_PARALLEL_CALLER").as_deref() != Ok("1") {
        eprintln!("[qps_benchmark] エラー: 直接実行禁止。bench_parallel.sh 経由で実行せよ。");
        eprintln!("[qps_benchmark] 使い方: bash scripts/bench_parallel.sh --data-dir DIR --timeout SEC --output FILE --jobs N");
        std::process::exit(1);
    }
    // issue 121 計測 MVP: alloc カウンタのゲートは環境変数で確定させる
    // (既定は無効 = ゲート off のまま。計装経路は alloc 1 回につき relaxed
    // load 1 + 分岐 1 回のみ、カウンタ領域には触れない)。有効時は各問題の
    // parse 直前にリセットし、SOLVE_DONE 直後へ `ALLOC_STATS:` 行を出す。
    // 計測ハーネス (scripts/measure_baseline.sh) は単一問題専用ディレクトリ
    // で 1 プロセス 1 問題実行するため、帰属は 1 問題に確定する。
    otspot_dev::allocstats::init_from_env();

    let args: Vec<String> = env::args().collect();

    // 引数パース: [data_dir] [--eps <value>] [--timeout <secs>] [--known-optimal <path>] [--dual-advanced]
    let mut data_dir = "data/maros_meszaros".to_string();
    let mut dual_advanced_mode = false;
    // P0 診断: 各 solve 直後に SolveDiagnostics (全 attempt・排他的 bucket) を
    // 追加行で出力する。集計書式には干渉しない (dev 診断専用)。
    let mut solve_diag_mode = false;
    let mut eps: f64 = 1e-6;
    let mut timeout_secs: f64 = 10.0;
    let mut baseline_override: Option<String> = None;
    // measurement-only: forwards to `opts.threads` to profile per-solve
    // factorization parallelism. Production default is threads=1 (serial).
    // Effect is problem-dependent: dense-KKT convex QPs (CVXQP*_L) speed up at
    // threads≥2, sparser/structured systems (CONT-201) regress, very sparse
    // ones are parity. Diagnostic knob, not a production path.
    let mut threads: usize = 1;

    let mut i = 1;
    while i < args.len() {
        if args[i] == "--help" || args[i] == "-h" {
            println!("Usage: qps_benchmark [data_dir] [--eps <value>] [--timeout <secs>] [--known-optimal <path>] [--dual-advanced]");
            println!("  --eps             Convergence tolerance (default: 1e-6)");
            println!("  --timeout         Solver timeout in seconds (default: 10.0)");
            println!("  --known-optimal   Path to known optimal values CSV (default: auto-detect)");
            println!("  --dual-advanced   LP は DualAdvanced simplex を使う (QP は無視)");
            println!(
                "  --solve-diagnostics 各問題の後に SolveDiagnostics (全 attempt 内訳) を出力\n                    (psd/transpose 回数はプロセス単調カウンタの差分: 1 プロセス内で\n                    問題を逐次実行する場合のみ正確。プロセス内他スレッドの並行 solve が\n                    混在すると差分に混入する)"
            );
            println!(
                "  --threads         Per-solve factorization parallelism (default: 1 = serial)"
            );
            std::process::exit(0);
        } else if args[i] == "--known-optimal" {
            i += 1;
            if i < args.len() {
                baseline_override = Some(args[i].clone());
            }
        } else if args[i] == "--eps" {
            i += 1;
            if i < args.len() {
                eps = args[i].parse().unwrap_or(1e-6);
            }
        } else if args[i] == "--timeout" {
            i += 1;
            if i < args.len() {
                timeout_secs = args[i].parse().unwrap_or(10.0);
            }
        } else if args[i] == "--threads" {
            i += 1;
            if i < args.len() {
                threads = args[i].parse().unwrap_or(1).max(1);
            }
        } else if args[i] == "--dual-advanced" {
            dual_advanced_mode = true;
        } else if args[i] == "--solve-diagnostics" {
            solve_diag_mode = true;
        } else if !args[i].starts_with("--") {
            data_dir = args[i].clone();
        }
        i += 1;
    }

    let dir = Path::new(&data_dir);
    if !dir.exists() {
        eprintln!("Directory not found: {}", data_dir);
        std::process::exit(1);
    }

    // 正解値CSV読み込み
    // バイナリの実行パスからCSVを探す（--known-optimal指定またはdata_dir名から自動選択）
    let baseline_csv = {
        let root = {
            let mut p = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(|pp| pp.to_path_buf()))
                .unwrap_or_default();
            // target/release から solver ルートに遡る
            p = p
                .parent()
                .and_then(|p| p.parent())
                .map(|p| p.to_path_buf())
                .unwrap_or_default();
            p
        };
        detect_csv_path(&data_dir, baseline_override.as_deref(), &root)
    };
    let baseline_objectives = load_baseline_objectives(&baseline_csv).unwrap_or_default();
    let expected_statuses = load_expected_statuses(&baseline_csv);
    eprintln!(
        "Baseline objectives loaded: {} problems",
        baseline_objectives.len()
    );
    let n_infeasible_baseline = expected_statuses
        .values()
        .filter(|s| **s == ExpectedStatus::Infeasible)
        .count();
    let n_unbounded_baseline = expected_statuses
        .values()
        .filter(|s| **s == ExpectedStatus::Unbounded)
        .count();
    if n_infeasible_baseline > 0 || n_unbounded_baseline > 0 {
        eprintln!(
            "  (うち INFEASIBLE: {}, UNBOUNDED: {})",
            n_infeasible_baseline, n_unbounded_baseline
        );
    }
    if baseline_objectives.is_empty() && expected_statuses.is_empty() {
        eprintln!(
            "WARNING: No known optimal values loaded. Optimal-feasible problems will be CHECKED[no_ref], not PASS."
        );
    }

    // QPSファイル一覧を取得（ファイル名でソート）
    let mut qps_files: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .expect("Failed to read directory")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("qps"))
                .unwrap_or(false)
        })
        .collect();
    qps_files.sort();

    println!("Maros-Meszaros QP Benchmark ({} files)", qps_files.len());
    println!();
    println!(
        "{:<20} {:>6} {:>6} {:>15} {:>10} Details",
        "Problem", "n", "m", "Status", "Time(s)"
    );
    println!("{}", "-".repeat(80));

    // 集計 — 7カテゴリ + 既存カテゴリ + infeasible/unbounded 正答
    let mut n_pass = 0usize;
    let mut n_checked_noref = 0usize;
    let mut n_pass_infeasible = 0usize; // 期待通り Infeasible と判定
    let mut n_pass_unbounded = 0usize; // 期待通り Unbounded と判定
    let mut n_pfeas_fail = 0usize;
    let mut n_dfeas_fail = 0usize;
    let mut n_obj_mismatch = 0usize;
    let mut n_fail = 0usize;
    let mut n_error = 0usize;
    let mut n_timeout = 0usize;
    let mut n_max_iter = 0usize;
    let mut n_stalled = 0usize;
    let mut n_nonconvex = 0usize;
    let mut n_nonconvex_local = 0usize;
    let mut n_suboptimal = 0usize;
    // solve_qp_with が out-of-scope と正しく declined したケース (n_fail とは別 bucket)。
    let mut n_not_supported = 0usize;

    let solver_label = if dual_advanced_mode {
        "DualAdvanced (LP) + IPPMM (QP)"
    } else {
        "IPPMM"
    };
    println!("Solver: {}", solver_label);

    let mut opts = SolverOptions::default();
    opts.timeout_secs = Some(timeout_secs);
    opts.ipm.eps = eps;
    opts.tolerance = Some(Tolerance::Custom(eps));
    opts.threads = threads;
    if dual_advanced_mode {
        opts.simplex_method = SimplexMethod::DualAdvanced;
    }

    // QP問題かどうかの判定用定数
    let eps_obj: f64 = 1e-2; // 目的関数照合の相対許容誤差: 1%

    for path in &qps_files {
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("?")
            .to_string();

        let parse_start = Instant::now();
        if otspot_dev::allocstats::enabled() {
            otspot_dev::allocstats::reset();
        }
        println!("PARSE_START: {}", name);

        let prob = match parse_qps(path).map_err(|e| e.to_string()) {
            Ok(p) => p,
            Err(note) => {
                println!(
                    "{:<20} {:>6} {:>6} {:>15} {:>10.3} {}",
                    name,
                    "?",
                    "?",
                    "PARSE_ERR",
                    0.0,
                    &note[..note.len().min(40)]
                );
                n_error += 1;
                continue;
            }
        };

        // 時間分解能は µs ({:.6}s): issue 121 計測ハーネス (measure_report.py) が
        // この行から parse_ms/solve_ms を導出するため、%.2s の 10ms 量子化は
        // 分解能不足。行の存在/キーだけ見る既存消費者 (bench_parallel.sh は
        // PARSE_/SOLVE_ 行を除外、solver_bench.sh は非消費) には桁数変更は無影響。
        println!(
            "PARSE_DONE: {} ({:.6}s)",
            name,
            parse_start.elapsed().as_secs_f64()
        );

        let n = prob.num_vars;
        let m = prob.num_constraints;
        let nnz_before = prob.q.nnz() + prob.a.nnz();
        let is_qp = prob.q.nnz() > 0;
        let solve_opts = options_for_problem(&opts, &name, &baseline_objectives);

        println!("SOLVE_START: {}", name);
        let start = Instant::now();
        let result = solve_qp_with(&prob, &solve_opts);
        let elapsed_s = start.elapsed().as_secs_f64();
        println!(
            "SOLVE_DONE: {} {:?} ({:.6}s)",
            name, result.status, elapsed_s
        );
        if otspot_dev::allocstats::enabled() {
            let a = otspot_dev::allocstats::snapshot();
            println!(
                "ALLOC_STATS: {} alloc_bytes={} alloc_count={} free_bytes={} free_count={}",
                name, a.alloc_bytes, a.alloc_count, a.free_bytes, a.free_count
            );
        }

        let method_label = if is_qp {
            "ipm"
        } else if result.stats.lp_ipm_path {
            "lp-ipm"
        } else {
            "lp-simplex"
        };
        let resid_str = match result.final_residuals {
            Some((pf, df, gap)) => format!("pf={:.1e} df={:.1e} gap={:.1e}", pf, df, gap),
            None => String::new(),
        };

        // 生ステータスをそのまま評価する。LocallyOptimal の暗黙昇格は行わない。
        // バグ隠蔽を避けるため、昇格よりも未証明状態の可視化を優先する。

        let timeout_overrun = elapsed_s > timeout_secs + 1.0;
        let (status_str, note) = match result.status {
            SolveStatus::Optimal => {
                if timeout_overrun {
                    n_timeout += 1;
                    (
                        "TIMEOUT_OVERRUN".to_string(),
                        format!(
                            "[{}] elapsed={:.3}s timeout={:.3}s",
                            method_label, elapsed_s, timeout_secs
                        ),
                    )
                } else if matches!(
                    expected_statuses.get(&name),
                    Some(ExpectedStatus::Infeasible | ExpectedStatus::Unbounded)
                ) {
                    n_fail += 1;
                    (
                        "FAIL:Optimal".to_string(),
                        format!(
                            "(expected {:?})",
                            expected_statuses.get(&name).cloned().unwrap()
                        ),
                    )
                } else {
                    // 判定フロー: pfeas → dfeas → 相補性 → 正解値照合

                    // Step 3: pfeas（行ノルム正規化版、本体ipm/mod.rsと同方式）
                    let (pfeas, bfeas) = compute_primal_quality(&prob, &result.solution);
                    let pfeas_normalized = compute_pfeas_normalized(&prob, &result.solution);

                    // Step 4: pfeasチェック（正規化済み違反 > eps で失敗）
                    if residual_exceeds_eps(pfeas_normalized, eps)
                        || residual_exceeds_eps(bfeas, eps)
                    {
                        n_pfeas_fail += 1;
                        (
                            "PFEAS_FAIL".to_string(),
                            format!(
                                "[{}] obj={:.2e} pf={:.1e} pfn={:.1e} bf={:.1e}",
                                method_label, result.objective, pfeas, pfeas_normalized, bfeas
                            ),
                        )
                    } else {
                        // Step 5: dfeas チェック（元空間 + 成分ごと相対化）
                        // 判定は dfeas_rel < eps (OSQP/Clarabel 流). dfeas_abs は表示用。
                        // 相対化により ill-conditioned 問題 (QFORPLAN: |Qx|≈|A^Ty|≈1e9 で
                        // キャンセル後の残差 1e3) でも妥当な精度を測れる。
                        let (dfeas_abs, dfeas_rel) = compute_dfeas_orig(
                            &prob,
                            &result.solution,
                            &result.dual_solution,
                            &result.bound_duals,
                            &result.reduced_costs,
                        );

                        if residual_exceeds_eps(dfeas_rel, eps) {
                            n_dfeas_fail += 1;
                            (
                                "DFEAS_FAIL".to_string(),
                                format!(
                                "[{}] obj={:.2e} pf={:.1e} df={:.1e} dfr={:.1e} (eps={:.1e}) {}",
                                method_label,
                                result.objective,
                                pfeas,
                                dfeas_abs,
                                dfeas_rel,
                                eps,
                                dual_payload_summary(&result)
                            ),
                            )
                        } else {
                            let dfeas = dfeas_abs;
                            // Step 9: 正解値照合
                            match check_baseline_objective(
                                &name,
                                result.objective,
                                &baseline_objectives,
                                eps_obj,
                            ) {
                                ObjCheckResult::Mismatch { rel_err } => {
                                    n_obj_mismatch += 1;
                                    (
                                        "OBJ_MISMATCH".to_string(),
                                        format!(
                                            "[{}] obj={:.2e} known={:.2e} err={:.1}%",
                                            method_label,
                                            result.objective,
                                            baseline_objectives.get(&name).unwrap(),
                                            rel_err * 100.0
                                        ),
                                    )
                                }
                                ObjCheckResult::Ok { rel_err } => {
                                    n_pass += 1;
                                    // 判定値 (pfn 全体相対化, dfr 全体相対化) と
                                    // 厳しい代替 (pfc, dfc 成分相対化) を併記し、
                                    // 同じ eps で見て componentwise も満たすか可視化する。
                                    let pfc = compute_pfeas_normalized(&prob, &result.solution);
                                    let dfc = compute_dfeas_componentwise(
                                        &prob,
                                        &result.solution,
                                        &result.dual_solution,
                                        &result.bound_duals,
                                        &result.reduced_costs,
                                    );
                                    let df_str = if dfeas.is_nan() {
                                        "df=NA dfr=NA dfc=NA".to_string()
                                    } else {
                                        format!(
                                            "df={:.1e} dfr={:.1e} dfc={:.1e}",
                                            dfeas, dfeas_rel, dfc
                                        )
                                    };
                                    (
                                        "PASS".to_string(),
                                        format!(
                                            "[{}] obj={:.2e} pf={:.1e} pfn={:.1e} pfc={:.1e} bf={:.1e} {} obj_err={:.3}%",
                                            method_label,
                                            result.objective,
                                            pfeas,
                                            pfeas_normalized,
                                            pfc,
                                            bfeas,
                                            df_str,
                                            rel_err * 100.0
                                        ),
                                    )
                                }
                                ObjCheckResult::NoRef => {
                                    n_checked_noref += 1;
                                    let pfc = compute_pfeas_normalized(&prob, &result.solution);
                                    let dfc = compute_dfeas_componentwise(
                                        &prob,
                                        &result.solution,
                                        &result.dual_solution,
                                        &result.bound_duals,
                                        &result.reduced_costs,
                                    );
                                    let df_str = if dfeas.is_nan() {
                                        "df=NA dfr=NA dfc=NA".to_string()
                                    } else {
                                        format!(
                                            "df={:.1e} dfr={:.1e} dfc={:.1e}",
                                            dfeas, dfeas_rel, dfc
                                        )
                                    };
                                    (
                                        "CHECKED[no_ref]".to_string(),
                                        format!(
                                            "[{}] obj={:.2e} pf={:.1e} pfn={:.1e} pfc={:.1e} bf={:.1e} {}",
                                            method_label,
                                            result.objective,
                                            pfeas,
                                            pfeas_normalized,
                                            pfc,
                                            bfeas,
                                            df_str
                                        ),
                                    )
                                }
                            }
                        }
                    }
                }
            }
            SolveStatus::Infeasible => {
                // CSV に INFEASIBLE が記載されていれば正答 → PASS:Infeasible
                // 記載なし (no_ref) または Optimal 期待の問題に Infeasible が返ったら FAIL
                match expected_statuses.get(&name) {
                    Some(ExpectedStatus::Infeasible) => {
                        n_pass_infeasible += 1;
                        ("PASS:Infeasible".to_string(), String::new())
                    }
                    Some(ExpectedStatus::Optimal) => {
                        // 最適を期待していたのに Infeasible → 解けていない
                        n_fail += 1;
                        (
                            "FAIL:Infeasible".to_string(),
                            "(expected Optimal)".to_string(),
                        )
                    }
                    _ => {
                        n_checked_noref += 1;
                        ("CHECKED[no_ref]:Infeasible".to_string(), String::new())
                    }
                }
            }
            SolveStatus::Unbounded => match expected_statuses.get(&name) {
                Some(ExpectedStatus::Unbounded) => {
                    n_pass_unbounded += 1;
                    ("PASS:Unbounded".to_string(), String::new())
                }
                Some(ExpectedStatus::Optimal) => {
                    n_fail += 1;
                    (
                        "FAIL:Unbounded".to_string(),
                        "(expected Optimal)".to_string(),
                    )
                }
                _ => {
                    n_checked_noref += 1;
                    ("CHECKED[no_ref]:Unbounded".to_string(), String::new())
                }
            },
            SolveStatus::MaxIterations => {
                n_max_iter += 1;
                (
                    "MAXITER".to_string(),
                    format!(
                        "[{}] iters={} {}",
                        method_label, result.iterations, resid_str
                    ),
                )
            }
            // Stalled は解を主張しない (診断 iterate のみ)。
            SolveStatus::Stalled => {
                n_stalled += 1;
                let obj_str = if result.solution.len() == prob.num_vars {
                    let pfn = compute_pfeas_normalized(&prob, &result.solution);
                    format!("obj={:.3e} pfn={:.1e}", result.objective, pfn)
                } else {
                    "obj=NA".to_string()
                };
                (
                    "STALLED".to_string(),
                    format!(
                        "[{}] iters={} {} {}",
                        method_label, result.iterations, obj_str, resid_str
                    ),
                )
            }
            SolveStatus::SuboptimalSolution => {
                n_suboptimal += 1;
                let obj_str = if result.solution.is_empty() {
                    "obj=NA solution=EMPTY".to_string()
                } else if result.solution.len() != prob.num_vars {
                    format!(
                        "obj={:.3e} sol_len={}/{}_MISMATCH",
                        result.objective,
                        result.solution.len(),
                        prob.num_vars
                    )
                } else {
                    let pfn = compute_pfeas_normalized(&prob, &result.solution);
                    format!("obj={:.3e} pfn={:.1e}", result.objective, pfn)
                };
                (
                    "SUBOPTIMAL".to_string(),
                    format!(
                        "[{}] iters={} {} {}",
                        method_label, result.iterations, obj_str, resid_str
                    ),
                )
            }
            SolveStatus::Timeout => {
                n_timeout += 1;
                // Timeout でも有効解があれば品質情報を表示（diagnostic 価値）
                // best-so-far 解を保持する `apply_api_boundary_conversion` 修正と組合せて、
                // 「真に解けていないのか、ほぼ解けているが時間切れなのか」を可視化する。
                let extra = if !result.solution.is_empty() && result.solution.len() == prob.num_vars
                {
                    let (_, bfeas) = compute_primal_quality(&prob, &result.solution);
                    let pfeas_norm = compute_pfeas_normalized(&prob, &result.solution);
                    let (df_abs, df_rel) = compute_dfeas_orig(
                        &prob,
                        &result.solution,
                        &result.dual_solution,
                        &result.bound_duals,
                        &result.reduced_costs,
                    );
                    let df_str = if df_abs.is_nan() {
                        "df=NA".to_string()
                    } else {
                        format!("df={:.1e} dfr={:.1e}", df_abs, df_rel)
                    };
                    format!(
                        " obj={:.2e} pfn={:.1e} bf={:.1e} {}",
                        result.objective, pfeas_norm, bfeas, df_str
                    )
                } else {
                    String::new()
                };
                (
                    "TIMEOUT".to_string(),
                    format!(
                        "[{}] {:.3}s iters={}{}",
                        method_label, elapsed_s, result.iterations, extra
                    ),
                )
            }
            SolveStatus::NumericalError => {
                n_fail += 1;
                (
                    "FAIL:NumericalError".to_string(),
                    format!("[{}]", method_label),
                )
            }
            SolveStatus::LocallyOptimal => {
                n_nonconvex_local += 1;
                (
                    "NONCONVEX_LOCAL".to_string(),
                    format!(
                        "[{method_label}] iters={} obj={:.12e}",
                        result.iterations, result.objective
                    ),
                )
            }
            SolveStatus::NonConvex(_) => {
                n_nonconvex += 1;
                (
                    "NONCONVEX".to_string(),
                    format!("[{}] Q not PSD", method_label),
                )
            }
            SolveStatus::NotSupported(ref msg) => {
                n_not_supported += 1;
                (
                    "NOT_SUPPORTED".to_string(),
                    format!("[{}] {}", method_label, msg),
                )
            }
            _ => {
                n_fail += 1;
                ("FAIL:Unknown".to_string(), format!("[{}]", method_label))
            }
        };
        let note = append_route_stats(append_phase_timing(note, &result), &result);
        println!(
            "{:<20} {:>6} {:>6} {:>15} {:>10.3} {}",
            name, n, m, status_str, elapsed_s, note
        );
        // 追加情報行: solver詳細 + 問題サイズ
        // (obj は %.9e の全精度: note 内の %.2e 表示では baseline 照合に必要な
        // 桁が落ちるため、計測ハーネスはこちらの桁を読む。)
        println!(
            "  => solver={} iters={} {} | n={} m={} nnz={} obj={:.9e}",
            method_label, result.iterations, resid_str, n, m, nnz_before, result.objective
        );
        // P0 診断: 採用/未採用を問わない全 attempt の排他的内訳 (--solve-diagnostics)。
        if solve_diag_mode {
            if let Some(diag) = otspot_core::qp::diagnostics::last_qp_solve_diagnostics() {
                for line in solve_diagnostics_lines(&diag) {
                    println!("{line}");
                }
            } else {
                println!("  solve_diag=(none: QP IPM 経路以外か診断未アクティブ)");
            }
        }
    }

    println!("{}", "-".repeat(80));
    println!();
    println!("=== Summary ===");
    println!("  PASS:              {}", n_pass);
    println!("  CHECKED[no_ref]:   {}", n_checked_noref);
    println!("  PASS:Infeasible:   {}", n_pass_infeasible);
    println!("  PASS:Unbounded:    {}", n_pass_unbounded);
    println!("  PFEAS_FAIL:        {}", n_pfeas_fail);
    println!("  DFEAS_FAIL:        {}", n_dfeas_fail);
    println!("  SUBOPTIMAL:        {}", n_suboptimal);
    println!("  OBJ_MISMATCH:      {}", n_obj_mismatch);
    println!("  MAXITER:           {}", n_max_iter);
    println!("  STALLED:           {}", n_stalled);
    println!("  TIMEOUT:           {}", n_timeout);
    println!("  NONCONVEX:         {}", n_nonconvex);
    println!("  NONCONVEX_LOCAL:   {}", n_nonconvex_local);
    println!("  NOT_SUPPORTED:     {}", n_not_supported);
    println!("  FAIL:              {}", n_fail);
    println!("  ERROR:             {}", n_error);
    println!(
        "  TOTAL:             {}",
        n_pass
            + n_checked_noref
            + n_pass_infeasible
            + n_pass_unbounded
            + n_pfeas_fail
            + n_dfeas_fail
            + n_obj_mismatch
            + n_fail
            + n_max_iter
            + n_stalled
            + n_suboptimal
            + n_timeout
            + n_nonconvex
            + n_nonconvex_local
            + n_not_supported
            + n_error
    );
}
