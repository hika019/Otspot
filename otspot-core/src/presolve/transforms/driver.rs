//! Orchestrator: fixpoint loop over Steps 1–12 and the final reduced-problem build.

use super::bounds::step5_bounds_tightening;
use super::dependent_eq::step12_dependent_equations;
use super::doubleton::step6_doubleton_equation;
use super::empty_redundant::{step3a_empty_row, step3b_empty_column, step4_redundant_constraint};
use super::fixed::step1_fixed_variable;
use super::forcing::step2b_forcing_row;
use super::free::{step7_free_var_substitution, step8_free_singleton_col};
use super::singleton::step2_singleton_row;
use super::state::POLL_ENTRIES;
use super::state::{PresolveFlags, PresolveResult, PresolveState, PresolveStatus};
use crate::problem::{ConstraintType, LpProblem};
use otspot_num::sparse::CscMatrix;
use otspot_num::{run_fixpoint, run_step, PipelineStop, SolveControl};
use std::sync::atomic::AtomicBool;

/// Test-only door into the reduced-matrix rebuild so the residency sentinel
/// in `state.rs` survives a revert of `build_reduced_result` itself (the
/// counter and the assertion live outside this file).
#[cfg(test)]
pub(crate) fn build_reduced_result_for_test(
    problem: &LpProblem,
    st: PresolveState,
    n: usize,
    m: usize,
    pass_limit_hit: bool,
) -> Result<PresolveResult, PresolveStatus> {
    build_reduced_result(problem, st, n, m, pass_limit_hit)
}

// Test-only observability: counts how many transforms actually ran in the
// current pass. Purely additive bookkeeping (never gates control flow on its
// own), and entirely `#[cfg(test)]` — both the definition and every call
// site below — so it has zero footprint in production builds.
//
// `CANCEL_AFTER_STEPS`/`CANCEL_SIGNAL` piggyback on the same counter to give
// tests a deterministic stand-in for a real expiring deadline: once the
// executed count reaches the configured target, `CANCEL_SIGNAL` flips, which
// a test feeds to `run_presolve_with_flags` as its `cancel` token. That
// drives the exact same `run_step`/`SolveControl::check()` path a real
// deadline would, without racing wall-clock time.
#[cfg(test)]
thread_local! {
    static STEPS_EXECUTED_TOTAL: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static CANCEL_AFTER_STEPS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static CANCEL_SIGNAL: std::sync::Arc<AtomicBool> = std::sync::Arc::new(AtomicBool::new(false));
}

#[cfg(test)]
fn test_record_step_executed() {
    let executed = STEPS_EXECUTED_TOTAL.with(|c| {
        c.set(c.get() + 1);
        c.get()
    });
    if CANCEL_AFTER_STEPS.with(std::cell::Cell::get) == Some(executed) {
        CANCEL_SIGNAL.with(|flag| flag.store(true, std::sync::atomic::Ordering::Relaxed));
    }
}

/// Run LP presolve with the default per-transform flags and the default
/// fixpoint pass cap (`crate::options::DEFAULT_PRESOLVE_MAX_PASS`, currently 10).
pub fn run_presolve(
    problem: &LpProblem,
    deadline: Option<std::time::Instant>,
) -> Result<PresolveResult, PresolveStatus> {
    run_presolve_with_flags(
        problem,
        deadline,
        crate::options::DEFAULT_PRESOLVE_MAX_PASS,
        None,
        PresolveFlags::default(),
    )
}

/// Variant of `run_presolve` with an explicit pass cap, cancel token, and
/// per-transform flags. Production callers thread
/// `SolverOptions::{presolve_max_pass, cancel_flag}` through `max_pass` /
/// `cancel` (same contract as `qp_transforms::driver::run_qp_presolve_phase1`);
/// sentinel / bench-gating callers vary `flags` to isolate each transform's
/// contribution.
pub fn run_presolve_with_flags(
    problem: &LpProblem,
    deadline: Option<std::time::Instant>,
    max_pass: usize,
    cancel: Option<&AtomicBool>,
    flags: PresolveFlags,
) -> Result<PresolveResult, PresolveStatus> {
    let control = SolveControl {
        deadline,
        cancel: cancel.map(|f| f as &dyn otspot_num::kkt::Cancellation),
    };
    run_presolve_controlled(problem, control, max_pass, flags)
}

pub(crate) fn run_presolve_controlled(
    problem: &LpProblem,
    control: SolveControl<'_>,
    max_pass: usize,
    flags: PresolveFlags,
) -> Result<PresolveResult, PresolveStatus> {
    let deadline = control.deadline;
    if control.check().is_err() {
        return Ok(PresolveResult::no_reduction(problem));
    }

    let n = problem.num_vars;
    let m = problem.num_constraints;
    let Some(mut st) = PresolveState::from_problem_controlled(problem, control) else {
        return Ok(PresolveResult::no_reduction(problem));
    };

    // Loop until reduction == 0. Each step removes finitely many elements.
    // `run_step` gives each transform below its own deadline/cancel check so a
    // slow pass can bail before running its remaining transforms, instead of
    // only at the next pass boundary.
    let mut interrupted = false;
    let pipeline = run_fixpoint(max_pass, control, |_| {
        let prev_removed = st.removed_cols.iter().filter(|&&r| r).count()
            + st.removed_rows.iter().filter(|&&r| r).count();
        let mut new_fixed_by_step5 = 0usize;
        let mut new_subst_steps = 0usize;

        macro_rules! run_or_stop {
            ($step:expr) => {{
                if !run_step(control, || $step)? {
                    interrupted = true;
                    return Ok(false);
                }
                #[cfg(test)]
                test_record_step_executed();
            }};
        }

        run_or_stop!(step1_fixed_variable(&mut st, deadline));
        run_or_stop!(step2_singleton_row(&mut st, deadline));
        run_or_stop!(step2b_forcing_row(&mut st, deadline));
        run_or_stop!(step3a_empty_row(&mut st, deadline));
        run_or_stop!(step3b_empty_column(&mut st, deadline));
        run_or_stop!(step4_redundant_constraint(&mut st, deadline));
        run_or_stop!(step5_bounds_tightening(
            &mut st,
            &mut new_fixed_by_step5,
            deadline
        ));
        run_or_stop!(step6_doubleton_equation(
            &mut st,
            &mut new_subst_steps,
            deadline
        ));
        run_or_stop!(step7_free_var_substitution(
            &mut st,
            &mut new_subst_steps,
            deadline
        ));
        run_or_stop!(step8_free_singleton_col(
            &mut st,
            &mut new_subst_steps,
            deadline
        ));

        if flags.enable_parallel_row {
            run_or_stop!(crate::presolve::transforms_dominance::step9_parallel_row(
                &mut st, control
            ));
        }
        if flags.enable_dup_dom_col {
            run_or_stop!(crate::presolve::transforms_dominance::step10_dup_dom_col(
                &mut st,
                &mut new_fixed_by_step5,
                control
            ));
        }
        if flags.enable_dual_fixing {
            run_or_stop!(crate::presolve::transforms_dominance::step11_dual_fixing(
                &mut st,
                &mut new_fixed_by_step5,
                deadline
            ));
        }
        // Rank discovery is the most expensive step; it runs last in the pass
        // so the cheap transforms shrink the Eq system before elimination,
        // and row removals feed back into the next pass's fixpoint.
        if flags.enable_dependent_eq {
            run_or_stop!(step12_dependent_equations(&mut st, deadline));
        }

        let curr_removed = st.removed_cols.iter().filter(|&&r| r).count()
            + st.removed_rows.iter().filter(|&&r| r).count();
        let reduction = curr_removed - prev_removed;
        Ok(reduction != 0 || new_fixed_by_step5 != 0 || new_subst_steps != 0)
    });
    let stop = pipeline?;
    if interrupted || stop == PipelineStop::Interrupted || control.check().is_err() {
        return Ok(PresolveResult::no_reduction(problem));
    }

    // `max_pass == 0` is a deliberate "disable the iterative loop" request
    // (see `SolverOptions::presolve_max_pass` doc), not an exhausted budget —
    // `run_fixpoint` trivially reports `PassLimit` for it without ever
    // running a pass, so exclude it from the loud "ran out of passes" signal.
    let pass_limit_hit = max_pass > 0 && stop == PipelineStop::PassLimit;
    if pass_limit_hit {
        log::warn!(
            "LP presolve hit presolve_max_pass={max_pass} without reaching a fixpoint \
             ({n} vars, {m} constraints); the emitted reduction may be incomplete"
        );
    }

    // Drop bound-tightening's redundant implied bounds before emitting, so the
    // simplex standard form does not materialize a UB row for every variable a
    // retained constraint row already bounds.
    super::bounds::revert_redundant_added_bounds(&mut st);

    build_reduced_result_controlled(problem, st, n, m, pass_limit_hit, control)
}

#[cfg(test)]
fn build_reduced_result(
    problem: &LpProblem,
    st: PresolveState,
    n: usize,
    m: usize,
    pass_limit_hit: bool,
) -> Result<PresolveResult, PresolveStatus> {
    build_reduced_result_controlled(problem, st, n, m, pass_limit_hit, SolveControl::default())
}

fn build_reduced_result_controlled(
    problem: &LpProblem,
    mut st: PresolveState,
    n: usize,
    m: usize,
    pass_limit_hit: bool,
    control: SolveControl<'_>,
) -> Result<PresolveResult, PresolveStatus> {
    let mut col_map = vec![None; n];
    let mut new_col_idx = 0usize;
    for j in 0..n {
        if !st.removed_cols[j] {
            col_map[j] = Some(new_col_idx);
            new_col_idx += 1;
        }
    }
    let n_new = new_col_idx;

    let mut row_map = vec![None; m];
    let mut new_row_idx = 0usize;
    for i in 0..m {
        if !st.removed_rows[i] {
            row_map[i] = Some(new_row_idx);
            new_row_idx += 1;
        }
    }
    let m_new = new_row_idx;

    let was_reduced = n_new < n || m_new < m;

    let mut c_new = vec![0.0f64; n_new];
    let mut bounds_new = vec![(0.0f64, f64::INFINITY); n_new];
    for j in 0..n {
        if let Some(jj) = col_map[j] {
            c_new[jj] = st.c[j];
            bounds_new[jj] = st.bounds[j];
        }
    }

    let mut b_new = vec![0.0f64; m_new];
    let mut ct_new = vec![ConstraintType::Le; m_new];
    for i in 0..m {
        if let Some(ii) = row_map[i] {
            b_new[ii] = st.b[i];
            ct_new[ii] = st.constraint_types[i];
        }
    }

    // The row side of the dual representation is dead from here on: the
    // emitted matrix is read exclusively from `col_entries` (column-major,
    // exactly like the CSC being built). Releasing it before any output
    // allocation is what keeps the rebuild from being resident at once with
    // both the retained original matrix and the reduced one.
    std::mem::take(&mut st.row_entries);

    // Reserve the visible nonzeros once. Canonical state columns are
    // sorted and unique. Coalescing hand-built columns can only shrink them.
    let mut total = 0;
    for (j, column) in st.col_entries.iter().enumerate() {
        if j.is_multiple_of(POLL_ENTRIES) && control.check().is_err() {
            return Ok(PresolveResult::no_reduction(problem));
        }
        if st.removed_cols[j] {
            continue;
        }
        for (k, &(row, val)) in column.iter().enumerate() {
            if k != 0 && k.is_multiple_of(POLL_ENTRIES) && control.check().is_err() {
                return Ok(PresolveResult::no_reduction(problem));
            }
            if !st.removed_rows[row] && val != 0. {
                if !val.is_finite() {
                    return Ok(PresolveResult::no_reduction(problem));
                }
                total += 1;
            }
        }
    }
    let mut row_ind = Vec::with_capacity(total);
    let mut values = Vec::with_capacity(total);
    let mut col_ptr = Vec::with_capacity(n_new + 1);
    col_ptr.push(0);
    for (j, mut column) in st.col_entries.into_iter().enumerate() {
        if j.is_multiple_of(POLL_ENTRIES) && control.check().is_err() {
            return Ok(PresolveResult::no_reduction(problem));
        }
        if st.removed_cols[j] {
            continue;
        }
        if !column.is_sorted_by_key(|e| e.0) {
            column.sort_by_key(|e| e.0);
        }
        let mut read = 0;
        while read < column.len() {
            if read != 0 && read.is_multiple_of(POLL_ENTRIES) && control.check().is_err() {
                return Ok(PresolveResult::no_reduction(problem));
            }
            let (row, mut val) = column[read];
            read += 1;
            let Some(index) = row_map[row] else {
                continue;
            };
            while read < column.len() && column[read].0 == row {
                let sum = twofloat::TwoFloat::new_add(val, column[read].1);
                if !sum.is_valid() || sum.lo() != 0. {
                    return Ok(PresolveResult::no_reduction(problem));
                }
                val = sum.hi();
                read += 1;
            }
            if val != 0. {
                row_ind.push(index);
                values.push(val);
            }
        }
        #[cfg(test)]
        super::count_rebuild_scratch_entry(values.len() - col_ptr.last().unwrap());
        col_ptr.push(values.len());
    }
    if control.check().is_err() {
        return Ok(PresolveResult::no_reduction(problem));
    }

    let a_new = CscMatrix::from_raw_parts(m_new, n_new, col_ptr, row_ind, values);

    let reduced_problem = match LpProblem::new_general(
        c_new,
        a_new,
        b_new,
        ct_new,
        bounds_new,
        problem.name.clone(),
    ) {
        Ok(reduced) => reduced,
        Err(_) => return Ok(PresolveResult::no_reduction(problem)),
    };

    Ok(PresolveResult {
        reduced_problem,
        postsolve_stack: st.postsolve_stack,
        orig_num_vars: n,
        orig_num_constraints: m,
        col_map,
        row_map,
        was_reduced,
        obj_offset: st.obj_offset,
        pass_limit_hit,
    })
}

#[cfg(test)]
mod failure_tests {
    use super::*;

    #[test]
    fn invalid_rebuild_rolls_back_instead_of_substituting_zero_matrix() {
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let mut problem = LpProblem::new(vec![0.0], a, vec![1.0]).unwrap();
        problem.obj_offset = 7.25;
        let mut state = PresolveState::from_problem(&problem);
        state.col_entries[0][0].1 = f64::INFINITY;

        let result = build_reduced_result(&problem, state, 1, 1, false).unwrap();

        assert!(!result.was_reduced);
        assert_eq!(result.reduced_problem.a.nnz(), 1);
        assert_eq!(result.reduced_problem.a.values(), [1.0]);
        assert!(result.postsolve_stack.is_empty());
        assert_eq!(result.obj_offset, problem.obj_offset);
        assert_eq!(result.reduced_problem.obj_offset, problem.obj_offset);
    }

    #[test]
    fn invalid_reduced_model_rolls_back_without_leaking_postsolve_state() {
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let mut problem = LpProblem::new(vec![2.0], a, vec![1.0]).unwrap();
        problem.obj_offset = -3.5;
        let mut state = PresolveState::from_problem(&problem);
        // Matrix reconstruction remains valid; only final model validation fails.
        state.c[0] = f64::INFINITY;
        state
            .postsolve_stack
            .push(super::super::state::PostsolveStep::BoundsTightened);

        let result = build_reduced_result(&problem, state, 1, 1, false).unwrap();

        assert!(!result.was_reduced);
        assert_eq!(result.reduced_problem.c, problem.c);
        assert_eq!(result.reduced_problem.a.values(), problem.a.values());
        assert_eq!(result.reduced_problem.b, problem.b);
        assert_eq!(result.obj_offset, problem.obj_offset);
        assert_eq!(result.reduced_problem.obj_offset, problem.obj_offset);
        assert!(result.postsolve_stack.is_empty());
    }
}

#[cfg(test)]
mod per_step_control_tests {
    //! Sentinels for the `run_step`-based per-step interruption wiring
    //! (`otspot_num::run_step`), which replaced the old local
    //! interrupt-checking macro.
    use super::*;
    use crate::problem::ConstraintType;
    use otspot_num::sparse::CscMatrix;
    use std::sync::atomic::Ordering;

    fn any_lp() -> LpProblem {
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        LpProblem::new_general(
            vec![1.0],
            a,
            vec![10.0],
            vec![ConstraintType::Le],
            vec![(0.0, 5.0)],
            None,
        )
        .unwrap()
    }

    /// Number of steps allowed to run before `CANCEL_SIGNAL` flips, chosen
    /// strictly between 0 and 13 so the test can distinguish "stopped
    /// mid-pass" from both "never started" and "ran to completion".
    const CANCEL_AFTER: usize = 5;

    /// Sentinel: a `SolveControl` whose `cancel` flag flips deterministically
    /// after `CANCEL_AFTER` steps (a mock-clock stand-in for a real expiring
    /// deadline) stops a pass partway through its transforms — proven by
    /// going through `run_step`'s actual `control.check()`, not a bypass.
    ///
    /// Mutation-fail (verified manually, see commit message): replacing the
    /// `control` argument fed to `run_step` inside `run_or_stop!` with
    /// `SolveControl::default()` (severing the wiring while leaving
    /// `run_fixpoint`'s own outer per-pass control check untouched) makes
    /// `executed` jump to 13 (all steps run) and the equality assertion
    /// fails, because `run_fixpoint`'s own check only fires once, before
    /// pass 0 starts (`CANCEL_SIGNAL` is not yet set at that point), and
    /// nothing else would stop the pass mid-flight.
    #[test]
    fn cancel_signal_stops_pass_before_all_steps_run_via_run_step() {
        let lp = any_lp();

        STEPS_EXECUTED_TOTAL.with(|c| c.set(0));
        CANCEL_AFTER_STEPS.with(|c| c.set(Some(CANCEL_AFTER)));
        CANCEL_SIGNAL.with(|flag| flag.store(false, Ordering::Relaxed));

        let result = CANCEL_SIGNAL
            .with(|flag| {
                run_presolve_with_flags(&lp, None, 1, Some(flag), PresolveFlags::default())
            })
            .expect("feasible");

        CANCEL_AFTER_STEPS.with(|c| c.set(None));
        let executed = STEPS_EXECUTED_TOTAL.with(|c| c.get());

        assert!(
            !result.was_reduced,
            "mid-pass cancellation must discard the transaction (no_reduction)"
        );
        assert_eq!(
            executed, CANCEL_AFTER,
            "the cancel signal flips right after step {CANCEL_AFTER} runs, so \
             run_step must let exactly that many steps through before \
             skipping the rest (out of 13), got {executed}"
        );
    }

    #[test]
    fn lp_extra_cancel_on_last_step_discards_reduction() {
        // The default pass runs ten unconditional steps and four optional ones.
        const LAST_STEP: usize = 14;
        let options = CANCEL_SIGNAL.with(|flag| {
            flag.store(false, Ordering::Release);
            crate::options::SolverOptions {
                presolve_max_pass: 1,
                extra_cancel_flags: vec![flag.clone()],
                ..Default::default()
            }
        });
        STEPS_EXECUTED_TOTAL.set(0);
        CANCEL_AFTER_STEPS.set(Some(LAST_STEP));
        let result = crate::presolve::run_presolve_for_options(
            &any_lp(),
            &options,
            PresolveFlags::default(),
        );
        CANCEL_AFTER_STEPS.set(None);
        assert!(options.cancel_requested());
        assert!(!result.unwrap().was_reduced);
    }

    /// Sentinel: without any interruption, all baseline steps of one pass run
    /// (parallel-row / dup-dom-col / dual-fixing / dependent-eq enabled by
    /// default too).
    ///
    /// Re-added (delete + add-new per AGENTS.md, count 13 -> 14) when Step 12
    /// `dependent_eq` joined the pass: the old assertion pinned the step count
    /// at 13 and every macro-wired step increments the counter, so an extra
    /// always-on step necessarily moves the exact-count sentinel. The
    /// semantics ("a full default pass runs exactly all baseline steps, no
    /// more, no fewer") are unchanged.
    #[test]
    fn no_interrupt_runs_all_steps_of_one_pass() {
        STEPS_EXECUTED_TOTAL.with(|c| c.set(0));

        let lp = any_lp();
        let _ = run_presolve_with_flags(&lp, None, 1, None, PresolveFlags::default()).unwrap();

        let executed = STEPS_EXECUTED_TOTAL.with(|c| c.get());
        assert_eq!(
            executed, 14,
            "one full pass with default flags runs 10 unconditional + 4 \
             flag-gated steps (parallel-row, dup-dom-col, dual-fixing, \
             dependent-eq)"
        );
    }

    /// Sentinel: `enable_dependent_eq` is a real gate — with the flag off,
    /// Step 12 must not execute even though every other default flag is on.
    /// Pairs with `no_interrupt_runs_all_steps_of_one_pass` (14) to pin the
    /// flag-to-step wiring: mutation that drops the `if` guard flips this
    /// count to 14, mutation that severs the call flips the sibling to 13.
    #[test]
    fn dependent_eq_flag_off_skips_step12() {
        STEPS_EXECUTED_TOTAL.with(|c| c.set(0));

        let lp = any_lp();
        let _ = run_presolve_with_flags(
            &lp,
            None,
            1,
            None,
            PresolveFlags {
                enable_dependent_eq: false,
                ..PresolveFlags::default()
            },
        )
        .unwrap();

        let executed = STEPS_EXECUTED_TOTAL.with(|c| c.get());
        assert_eq!(
            executed, 13,
            "with enable_dependent_eq=false the pass must run one step fewer \
             than the full default pass (14), got {executed}"
        );
    }

    /// Sentinel: `presolve_max_pass=1` really caps the fixpoint at one pass.
    ///
    /// `x0 + x1 = 5` is not a singleton row until Step 2 fixes `x1 = 3` from
    /// the second Eq row *within the same pass* — but Step 2 only scans rows
    /// in ascending index order once per pass, so the newly-singleton row 0
    /// (created by fixing row 1's variable) is left for the *next* pass.
    /// With `max_pass=1` that second pass never runs, so `x0` survives;
    /// with a larger cap it is fixed too.
    #[test]
    fn presolve_max_pass_1_stops_after_first_pass() {
        let a = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[1.0, 1.0, 1.0], 2, 2).unwrap();
        let lp = LpProblem::new_general(
            vec![1.0, 1.0],
            a,
            vec![5.0, 3.0],
            vec![ConstraintType::Eq, ConstraintType::Eq],
            vec![(0.0, f64::INFINITY), (0.0, f64::INFINITY)],
            None,
        )
        .unwrap();

        let capped = run_presolve_with_flags(&lp, None, 1, None, PresolveFlags::default())
            .expect("feasible");
        let uncapped = run_presolve_with_flags(
            &lp,
            None,
            crate::options::DEFAULT_PRESOLVE_MAX_PASS,
            None,
            PresolveFlags::default(),
        )
        .expect("feasible");

        assert!(
            uncapped.reduced_problem.num_vars < capped.reduced_problem.num_vars,
            "uncapped run must reduce further than a 1-pass-capped run \
             (capped={}, uncapped={})",
            capped.reduced_problem.num_vars,
            uncapped.reduced_problem.num_vars
        );
    }

    /// Sentinel: `presolve_max_pass = 0` is a documented "disable the
    /// iterative reduction loop" contract, distinct from `presolve = false`
    /// (which skips presolve's surrounding machinery entirely). `x0 = 2` (an
    /// Eq singleton row) is reducible in a single pass by Step 2, so it
    /// proves the loop never even ran once; `presolve_max_pass = 1` (any
    /// non-zero budget) must still reduce it.
    ///
    /// Revert-fails: an implementation that ran at least one pass
    /// unconditionally (ignoring `max_pass == 0`) would reduce `x0` away,
    /// flipping `was_reduced` to `true`.
    #[test]
    fn presolve_max_pass_0_disables_the_iterative_loop() {
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let lp = LpProblem::new_general(
            vec![1.0],
            a,
            vec![2.0],
            vec![ConstraintType::Eq],
            vec![(0.0, f64::INFINITY)],
            None,
        )
        .unwrap();

        let disabled = run_presolve_with_flags(&lp, None, 0, None, PresolveFlags::default())
            .expect("feasible");
        assert!(
            !disabled.was_reduced,
            "presolve_max_pass=0 must not run even a single reduction pass"
        );
        assert_eq!(disabled.reduced_problem.num_vars, 1);
        assert!(
            !disabled.pass_limit_hit,
            "max_pass=0 is a deliberate disable, not an exhausted budget; \
             pass_limit_hit must stay false"
        );

        let enabled = run_presolve_with_flags(&lp, None, 1, None, PresolveFlags::default())
            .expect("feasible");
        assert!(
            enabled.was_reduced,
            "presolve_max_pass=1 must still reduce the Eq singleton row"
        );
    }

    /// Sentinel: `pass_limit_hit` is `true` exactly when a genuine
    /// (non-zero) pass budget is exhausted before reaching a fixpoint — the
    /// `presolve_max_pass_1_stops_after_first_pass` chain needs 2 passes to
    /// fully converge, so a 1-pass cap must report the cap was hit.
    #[test]
    fn pass_limit_hit_true_when_nonzero_budget_exhausted() {
        let a = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[1.0, 1.0, 1.0], 2, 2).unwrap();
        let lp = LpProblem::new_general(
            vec![1.0, 1.0],
            a,
            vec![5.0, 3.0],
            vec![ConstraintType::Eq, ConstraintType::Eq],
            vec![(0.0, f64::INFINITY), (0.0, f64::INFINITY)],
            None,
        )
        .unwrap();

        let capped = run_presolve_with_flags(&lp, None, 1, None, PresolveFlags::default())
            .expect("feasible");
        assert!(
            capped.pass_limit_hit,
            "1-pass cap must not be enough to converge this 2-pass chain"
        );

        let uncapped = run_presolve_with_flags(
            &lp,
            None,
            crate::options::DEFAULT_PRESOLVE_MAX_PASS,
            None,
            PresolveFlags::default(),
        )
        .expect("feasible");
        assert!(
            !uncapped.pass_limit_hit,
            "a generous cap that reaches the fixpoint must not report pass_limit_hit"
        );
    }
}

#[cfg(test)]
mod workspace_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Interrupt(AtomicUsize);

    impl otspot_num::kkt::Cancellation for Interrupt {
        fn is_cancelled(&self) -> bool {
            self.0.fetch_add(1, Ordering::Relaxed) >= 1
        }
    }

    #[test]
    fn cancellation_in_hub_setup_and_rebuild_never_publishes_partial_indices() {
        let n = 4 * POLL_ENTRIES;
        let rows: Vec<_> = (0..n).collect();
        let a = CscMatrix::from_raw_parts(n, 1, vec![0, n], rows, vec![1.; n]);
        let p = LpProblem::new(vec![1.], a, vec![3.; n]).unwrap();
        let signal = Interrupt(AtomicUsize::new(0));
        let control = SolveControl {
            cancel: Some(&signal),
            deadline: None,
        };
        assert!(PresolveState::from_problem_controlled(&p, control).is_none());
        assert_eq!(signal.0.swap(0, Ordering::Relaxed), 2);
        let mut st = PresolveState::from_problem(&p);
        st.removed_rows[0] = true;
        st.postsolve_stack
            .push(super::super::state::PostsolveStep::RedundantConstraint { orig_row: 0 });
        let out = build_reduced_result_controlled(&p, st, 1, n, false, control).unwrap();
        assert_eq!(signal.0.load(Ordering::Relaxed), 2);
        assert!(!out.was_reduced);
        assert!(out.postsolve_stack.is_empty());
        assert_eq!(out.reduced_problem.a.row_ind(), p.a.row_ind());
        assert_eq!(out.row_map[0], Some(0));
    }
}
