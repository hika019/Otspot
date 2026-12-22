//! QP presolve Phase 2: certified sparse equality reduction and row preconditioning.

use super::qp_transforms::{QpPostsolveStep, QpPresolveResult, QpPresolveStatus};
use crate::options::SolverOptions;
use crate::qp::QpProblem;
use crate::tolerances::{SCALING_SIGMA_FLOOR, ZERO_TOL};
use otspot_num::sparse::CscMatrix;
#[cfg(test)]
use std::sync::atomic::AtomicBool;

// Test-only observability, entirely `#[cfg(test)]` (definition and every
// call site below), so it has zero footprint in production builds. Counts
// how many of `run_qp_presolve_phase2`'s 5 `cancellable`-guarded tail steps
// (q_preserved clone / rank reduction / CSC rebuild /
// constraint_precond / QpProblem::new) actually ran; mirrors
// `qp_transforms::driver`'s `STEPS_EXECUTED_TOTAL`.
//
// `PHASE2_CANCEL_AFTER_STEPS`/`PHASE2_CANCEL_SIGNAL` piggyback on the same
// counter for a deterministic stand-in for a real cancel/deadline race: once
// the executed count reaches the configured target, `PHASE2_CANCEL_SIGNAL`
// flips, fed to `run_qp_presolve_phase2` via `SolverOptions::cancel_flag`
// (an `Arc` clone of the same `AtomicBool`) -- the exact `cancellable`/
// `external_stop_requested` path a real deadline or `Ctrl-C` takes, without
// racing wall-clock time.
#[cfg(test)]
thread_local! {
    static PHASE2_STEPS_EXECUTED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PHASE2_CANCEL_AFTER_STEPS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static PHASE2_CANCEL_SIGNAL: std::sync::Arc<AtomicBool> = std::sync::Arc::new(AtomicBool::new(false));
}

#[cfg(test)]
fn test_record_phase2_step_executed() {
    let executed = PHASE2_STEPS_EXECUTED.with(|c| {
        c.set(c.get() + 1);
        c.get()
    });
    if PHASE2_CANCEL_AFTER_STEPS.with(std::cell::Cell::get) == Some(executed) {
        PHASE2_CANCEL_SIGNAL.with(|flag| flag.store(true, std::sync::atomic::Ordering::Relaxed));
    }
}

// Test-only observability for the mid-loop stop checks inside
// `equality_constraint_qr`: counts every work item its row-scan / grouping /
// Le-Le pair-test passes examine (one per scanned column, per grouped row, per
// pair-tested candidate row) and flips `QR_CANCEL_SIGNAL` once the configured
// target is reached. Entirely `#[cfg(test)]`, mirroring the
// `PHASE2_*`/step8 mechanisms, giving the sentinels a deterministic
// (work-count based, not wall-clock) stand-in for a real cancel/deadline race.
#[cfg(test)]
thread_local! {
    static QR_ROWS_EXAMINED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static QR_CANCEL_AFTER_ROWS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static QR_CANCEL_SIGNAL: std::sync::Arc<AtomicBool> = std::sync::Arc::new(AtomicBool::new(false));
}

#[cfg(test)]
fn test_record_qr_row_examined() {
    let examined = QR_ROWS_EXAMINED.with(|c| {
        c.set(c.get() + 1);
        c.get()
    });
    if QR_CANCEL_AFTER_ROWS.with(std::cell::Cell::get) == Some(examined) {
        QR_CANCEL_SIGNAL.with(|flag| flag.store(true, std::sync::atomic::Ordering::Relaxed));
    }
}

mod budget;
pub(super) mod dyadic;
mod pairs;
mod rank;
use budget::Budget;

/// A row's max absolute coefficient must exceed `1.0 + SCALE_EXCESS_TOL` to
/// trigger per-row normalisation; rows near 1.0 are left unscaled.
const SCALE_EXCESS_TOL: f64 = 1e-10;

// Legacy test entry point. Production distinguishes exhaustion from success.
#[cfg(test)]
fn equality_constraint_qr(p: &QpProblem, removed: &mut [bool], opts: &SolverOptions) -> bool {
    rank::reduce(p.into(), removed, &mut Budget::new(opts, p.a.nnz())).unwrap_or(true)
}

#[cfg(test)]
fn constraint_precond(a: &mut CscMatrix, b: &mut [f64]) -> Vec<f64> {
    precondition_rows(a, b, || Some(())).unwrap()
}

// The maximum magnitude is a nonzero reference on every scaled row.
// The effective ratio need not equal the rounded reciprocal (e.g. 1/1000).
fn proportional_scale(value: f64, pivot: f64, scale: f64) -> bool {
    use super::transforms_dominance::proportional::products;
    if scale == 1. || value == 0. {
        return true;
    }
    let scaled = value * scale;
    let reference = pivot * scale;
    scaled.is_finite()
        && scaled != 0.
        && reference.is_finite()
        && reference > 0.
        && products(scaled, pivot, value, reference).is_eq()
}

/// Normalise constraint rows by `σ_i = max|A[i,*]|⁻¹` (capped at `SCALING_SIGMA_FLOOR`).
/// Improves KKT-matrix conditioning. Returns per-row scales for dual unscaling.
fn precondition_rows(
    a: &mut CscMatrix,
    b: &mut [f64],
    mut tick: impl FnMut() -> Option<()>,
) -> Option<Vec<f64>> {
    let m = a.nrows();
    let n = a.ncols();

    let mut row_max = vec![0.0f64; m];
    for col in 0..n {
        let start = a.col_ptr()[col];
        let end = a.col_ptr()[col + 1];
        for k in start..end {
            tick()?;
            let row = a.row_ind()[k];
            let v = a.values()[k].abs();
            if v > row_max[row] {
                row_max[row] = v;
            }
        }
    }

    // SCALING_SIGMA_FLOOR caps the per-stage amplification at 1e3 so total
    // amp (phase1·phase2·Ruiz) stays within the IPM's achievable scaled tolerance.
    let mut sigmas: Vec<f64> = row_max
        .iter()
        .map(|&mx| {
            if mx > 1.0 + SCALE_EXCESS_TOL {
                (1.0 / mx).max(SCALING_SIGMA_FLOOR)
            } else {
                1.0
            }
        })
        .collect();

    let has_any = sigmas.iter().any(|&s| (s - 1.0).abs() > ZERO_TOL);
    if !has_any {
        return Some(sigmas);
    }

    // Validate the entire augmented row before writing any scaled values.
    for (&v, &row) in a.values().iter().zip(a.row_ind()) {
        tick()?;
        if !proportional_scale(v, row_max[row], sigmas[row]) {
            sigmas[row] = 1.;
        }
    }
    for ((scale, &pivot), &rhs) in sigmas.iter_mut().zip(&row_max).zip(b.iter()) {
        tick()?;
        if !proportional_scale(rhs, pivot, *scale) {
            *scale = 1.;
        }
    }

    for col in 0..n {
        let start = a.col_ptr()[col];
        let end = a.col_ptr()[col + 1];
        for k in start..end {
            tick()?;
            let row = a.row_ind()[k];
            a.values_mut()[k] *= sigmas[row];
        }
    }

    for i in 0..m {
        b[i] *= sigmas[i];
    }

    Some(sigmas)
}

/// Poll before and after each transactional stage, including library calls.
fn cancellable<T>(opts: &SolverOptions, work: impl FnOnce() -> T) -> Option<T> {
    if opts.external_stop_requested() {
        return None;
    }
    let result = work();
    if opts.external_stop_requested() {
        return None;
    }
    Some(result)
}

/// Remove proven dependent equality pairs and precondition the remaining rows.
pub fn run_qp_presolve_phase2(
    phase1_result: QpPresolveResult,
    opts: &SolverOptions,
) -> QpPresolveResult {
    let mut result = phase2(phase1_result, opts);
    // The witness is needed only for this attempt, including on rollback.
    // rank_input refuses a second proof on scaled rows without their source.
    result.rank_source = None;
    result
}

fn phase2(phase1_result: QpPresolveResult, opts: &SolverOptions) -> QpPresolveResult {
    let prob = &phase1_result.reduced;
    let n = prob.num_vars;
    let m = prob.num_constraints;

    if n == 0
        || m == 0
        || !prob.quadratic_constraints.is_empty()
        || prob.a.ncols() != n
        || prob.a.nrows() != m
        || prob.b.len() != m
        || prob.constraint_types.len() != m
    {
        return phase1_result;
    }

    let mut budget = Budget::new(opts, prob.a.nnz());
    if budget.tail(&phase1_result).is_none() {
        return phase1_result;
    }
    let q_preserved = match cancellable(opts, || prob.q.clone()) {
        Some(q) => q,
        None => return phase1_result,
    };
    #[cfg(test)]
    test_record_phase2_step_executed();

    let (removed_rows_phase2, eq_consistent) = match cancellable(opts, || {
        let mut removed = budget.filled(m, false)?;
        let consistent = if m > n.saturating_mul(2) {
            reduce_common(&phase1_result, &mut removed, &mut budget)?
        } else {
            true
        };
        budget.tick()?;
        Some((removed, consistent))
    })
    .flatten()
    {
        Some(r) => r,
        None => return phase1_result,
    };
    #[cfg(test)]
    test_record_phase2_step_executed();

    if !eq_consistent {
        return QpPresolveResult {
            presolve_status: QpPresolveStatus::Infeasible,
            ..phase1_result
        };
    }

    let Some((a_new, b_new, new_row_map)) =
        cancellable(opts, || rebuild(prob, &removed_rows_phase2, &mut budget)).flatten()
    else {
        return phase1_result;
    };
    let any_removed = b_new.len() != m;
    #[cfg(test)]
    test_record_phase2_step_executed();

    let mut a_precond = a_new;
    let mut b_precond = b_new;
    let sigmas = match cancellable(opts, || {
        precondition_rows(&mut a_precond, &mut b_precond, || budget.tick())
    })
    .flatten()
    {
        Some(s) => s,
        None => return phase1_result,
    };
    #[cfg(test)]
    test_record_phase2_step_executed();

    let reduced_new = match cancellable(opts, || {
        let mut constraint_types_new = Vec::with_capacity(b_precond.len());
        for (i, &removed) in removed_rows_phase2.iter().enumerate() {
            budget.tick()?;
            if !removed {
                constraint_types_new.push(prob.constraint_types[i]);
            }
        }
        let c_clone = prob.c.clone();
        let bounds_clone = prob.bounds.clone();
        QpProblem::new(
            q_preserved,
            c_clone,
            a_precond,
            b_precond,
            bounds_clone,
            constraint_types_new,
        )
        .ok()
    })
    .flatten()
    {
        Some(p) => p,
        None => return phase1_result,
    };
    #[cfg(test)]
    test_record_phase2_step_executed();

    let Some(recovery) = stage_recovery(
        &phase1_result,
        &new_row_map,
        any_removed,
        sigmas,
        &mut budget,
    ) else {
        return phase1_result;
    };
    if budget.tick().is_none() {
        return phase1_result;
    }
    let mut result = phase1_result;
    if any_removed {
        let mut mask = removed_rows_phase2.iter();
        result.substituted_rows.retain(|_| !*mask.next().unwrap());
    }
    result.reduced = reduced_new;
    result.was_reduced |= any_removed;
    if let Some(map) = recovery.map {
        result.row_map = map;
    }
    if let (Some(scaler), Some(e)) = (&mut result.ruiz_scaler, recovery.e) {
        scaler.e = e;
    }
    result.postsolve_stack.steps = recovery.steps;
    result
}

struct Recovery {
    map: Option<Vec<Option<usize>>>,
    e: Option<Vec<f64>>,
    steps: Vec<QpPostsolveStep>,
}

fn stage_recovery(
    phase1: &QpPresolveResult,
    map: &[Option<usize>],
    changed: bool,
    sigmas: Vec<f64>,
    budget: &mut Budget<'_>,
) -> Option<Recovery> {
    let compact = |s: &[f64], budget: &mut Budget<'_>| {
        if s.len() != map.len() {
            return None;
        }
        let mut out = budget.vector(sigmas.len())?;
        for (entry, &value) in map.iter().zip(s) {
            budget.tick()?;
            if entry.is_some() {
                out.push(value);
            }
        }
        Some(out)
    };
    let mut result = Recovery {
        map: None,
        e: None,
        steps: Vec::new(),
    };
    if changed {
        let mut composed = budget.vector(phase1.row_map.len())?;
        for &old in &phase1.row_map {
            budget.tick()?;
            composed.push(match old {
                Some(i) => *map.get(i)?,
                None => None,
            });
        }
        result.map = Some(composed);
        if let Some(scaler) = &phase1.ruiz_scaler {
            result.e = Some(compact(&scaler.e, budget)?);
        }
    }
    result
        .steps
        .try_reserve_exact(phase1.postsolve_stack.steps.len().checked_add(1)?)
        .ok()?;
    for step in &phase1.postsolve_stack.steps {
        budget.tick()?;
        result.steps.push(match step {
            QpPostsolveStep::LargeCoeffRowScale { row_scales } => {
                QpPostsolveStep::LargeCoeffRowScale {
                    row_scales: compact(row_scales, budget)?,
                }
            }
            other => other.clone(),
        });
    }
    if sigmas.iter().any(|&s| (s - 1.).abs() > ZERO_TOL) {
        result
            .steps
            .push(QpPostsolveStep::LargeCoeffRowScale { row_scales: sigmas });
    }
    Some(result)
}

type Rebuilt = (CscMatrix, Vec<f64>, Vec<Option<usize>>);

fn rebuild(prob: &QpProblem, removed: &[bool], budget: &mut Budget<'_>) -> Option<Rebuilt> {
    let mut map = Vec::with_capacity(removed.len());
    let mut b = Vec::with_capacity(removed.len());
    for (i, &drop) in removed.iter().enumerate() {
        budget.tick()?;
        map.push((!drop).then_some(b.len()));
        if !drop {
            b.push(prob.b[i])
        }
    }
    let n = prob.num_vars;
    let a =
        super::qp_transforms::restrict_matrix(&prob.a, &map, None, b.len(), n, || budget.tick())?;
    Some((a, b, map))
}

pub(super) fn can_retain(p: &QpProblem) -> bool {
    if p.num_vars == 0 || p.num_constraints <= p.num_vars.saturating_mul(2) {
        return false;
    }
    let bytes =
        p.a.nnz()
            .saturating_mul(size_of::<(usize, f64)>())
            .saturating_add(
                p.num_vars
                    .saturating_add(1)
                    .saturating_mul(size_of::<usize>()),
            )
            .saturating_add(p.b.len().saturating_mul(size_of::<f64>()));
    bytes <= budget::BYTE_LIMIT
}

/// The scaled proof must certify the entire raw removal set. Intersecting
/// masks could remove just one half when the pairing changed.
fn reduce_common(
    result: &QpPresolveResult,
    removed: &mut [bool],
    budget: &mut Budget<'_>,
) -> Option<bool> {
    let raw = rank_input(result, budget)?;
    if !rank::reduce(raw, removed, budget)? {
        return Some(false);
    }
    if result.rank_source.is_some() && removed.iter().any(|&v| v) {
        let mut scaled = budget.filled(removed.len(), false)?;
        let input = pairs::Input {
            substituted: &result.substituted_rows,
            ..(&result.reduced).into()
        };
        // Scaling alone cannot prove an original contradiction.
        let mut certified = rank::reduce(input, &mut scaled, budget)?;
        for (&drop, proven) in removed.iter().zip(scaled) {
            budget.tick()?;
            if drop && !proven {
                certified = false;
                break;
            }
        }
        if !certified {
            removed.fill(false);
        }
    }
    Some(true)
}

// Phase 1 may round away an independent coefficient or perturb an implied
// RHS during scaling. Prove dependence on the pre-scaling rows, and check
// the replay because callers may edit the public reduced problem.
fn rank_input<'a>(
    result: &'a QpPresolveResult,
    budget: &mut Budget<'_>,
) -> Option<pairs::Input<'a>> {
    let p = &result.reduced;
    let (m, n) = (p.num_constraints, p.num_vars);
    let substituted = &result.substituted_rows;
    if !substituted.is_empty() && substituted.len() != m {
        return None;
    }
    let row_scale = result
        .postsolve_stack
        .steps
        .iter()
        .find_map(|step| match step {
            QpPostsolveStep::LargeCoeffRowScale { row_scales } => Some(row_scales),
            _ => None,
        });
    let Some((a, b)) = result.rank_source.as_ref() else {
        return (result.ruiz_scaler.is_none() && row_scale.is_none()).then(|| pairs::Input {
            substituted,
            ..p.into()
        });
    };
    if b.len() != m || a.ncols() != n {
        return None;
    }
    let (e, d) = match (&result.ruiz_scaler, row_scale) {
        (Some(s), None) if s.d.len() == n => (&s.e, Some(&s.d)),
        (None, Some(e)) => (e, None),
        _ => return None,
    };
    if e.len() != m {
        return None;
    }
    for i in 0..m {
        budget.tick()?;
        if !(e[i] > 0. && e[i].is_finite()) || e[i] * b[i] != p.b[i] {
            return None;
        }
    }
    for j in 0..n {
        budget.tick()?;
        let scale = d.map_or(1., |v| v[j]);
        if !(scale > 0. && scale.is_finite()) || a.col_ptr()[j + 1] != p.a.col_ptr()[j + 1] {
            return None;
        }
        for k in a.col_ptr()[j]..a.col_ptr()[j + 1] {
            budget.tick()?;
            let i = a.row_ind()[k];
            if p.a.row_ind()[k] != i || e[i] * a.values()[k] * scale != p.a.values()[k] {
                return None;
            }
        }
    }
    Some(pairs::Input {
        a,
        b,
        types: &p.constraint_types,
        substituted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::SolverOptions;
    use crate::qp::QpProblem;
    use otspot_num::sparse::CscMatrix;

    fn make_qp_simple(n: usize, m: usize) -> QpProblem {
        // 対角 Q=2I, c=0, A=I (truncated), b=1, bounds無限
        let q = CscMatrix::from_triplets(
            &(0..n).collect::<Vec<_>>(),
            &(0..n).collect::<Vec<_>>(),
            &vec![2.0; n],
            n,
            n,
        )
        .unwrap();
        let a_m = m.min(n);
        let a = CscMatrix::from_triplets(
            &(0..a_m).collect::<Vec<_>>(),
            &(0..a_m).collect::<Vec<_>>(),
            &vec![1.0; a_m],
            m,
            n,
        )
        .unwrap();
        let b = vec![1.0; m];
        QpProblem::new_all_le(
            q,
            vec![0.0; n],
            a,
            b,
            vec![(f64::NEG_INFINITY, f64::INFINITY); n],
        )
        .unwrap()
    }

    #[test]
    fn test_constraint_precond_scales_large_rows() {
        // A行列の行1の係数が大きい場合にスケールされること
        let n = 2usize;
        let m = 2usize;
        let mut a = CscMatrix::from_triplets(
            &[0, 0, 1, 1],
            &[0, 1, 0, 1],
            &[1.0, 1.0, 1000.0, 1000.0],
            m,
            n,
        )
        .unwrap();
        let mut b = vec![1.0, 1000.0];
        let sigmas = constraint_precond(&mut a, &mut b);
        // 行0: max=1.0 → σ=1.0（変化なし）
        // 行1: max=1000.0 → σ=0.001
        assert!((sigmas[0] - 1.0).abs() < 1e-10, "row0 unchanged");
        assert!(
            (sigmas[1] - 0.001).abs() < 1e-7,
            "row1 scaled: σ={}",
            sigmas[1]
        );
        // b[1] がスケールされていること
        assert!((b[1] - 1.0).abs() < 1e-7, "b[1] scaled: {}", b[1]);
    }

    #[test]
    fn test_run_qp_presolve_phase2_no_crash() {
        let prob = make_qp_simple(3, 2);
        let opts = SolverOptions::default();
        let phase1 = crate::presolve::run_qp_presolve_phase1(&prob, &opts);
        let phase2 = run_qp_presolve_phase2(phase1, &opts);
        assert_eq!(
            phase2.orig_num_vars, 3,
            "orig_num_vars preserved through phase2"
        );
        assert_eq!(
            phase2.orig_num_constraints, 2,
            "orig_num_constraints preserved through phase2"
        );
    }

    /// `run_qp_presolve_phase2`'s CSC row-map rebuild, `constraint_precond`,
    /// and `QpProblem::new` validation ran unconditionally once
    /// `equality_constraint_qr`'s `cancellable` wrapper returned `Some`
    /// (Codex PR #31 review follow-up, on top of 0821b27d): none re-checked
    /// `external_stop_requested()`, so a cancellation in that window went
    /// unnoticed until this function's own return.
    ///
    /// Deterministic, not wall-clock: the original version of this sentinel
    /// raced a background thread's `sleep` against a 2,000,000-variable
    /// fixture's measured uncancelled duration and was reproducibly flaky
    /// under `nextest`'s parallel execution (`cancelled=113ms` against a
    /// `<103.7ms` threshold on one contended run, 73/73 moments later
    /// uncontended). `PHASE2_CANCEL_AFTER_STEPS`/`PHASE2_CANCEL_SIGNAL` (doc
    /// comment above `test_record_phase2_step_executed`) instead flip
    /// `cancel_flag` as a synchronous side effect of the `n`th guarded step
    /// completing -- no thread, no sleep, so the flip lands identically
    /// every run.
    ///
    /// For `cancel_after` in `1..=4` (of the 5 guarded steps), asserts
    /// execution stops at exactly that step count and the result is
    /// `phase1_result` unchanged (no unreached step's work leaked out). A
    /// trailing uncancelled run confirms all 5 steps execute normally.
    ///
    /// Sentinel: reverting the `cancellable` wrapping on any of the CSC
    /// rebuild / `constraint_precond` / `QpProblem::new` steps makes
    /// `cancel_after` in `{3, 4}` run past their target to 5, failing
    /// `executed == cancel_after`.
    //
    // Also supersedes the former test_run_qp_presolve_phase2_honors_preset_
    // cancel_flag (deleted, Codex PR #31 audit P3: its own functional
    // assertion overlapped this one, and its `elapsed < 1ms` wall-clock
    // assertion was environment-fragile with no counterpart here to replace
    // it with). A `cancel_flag` preset *before* `run_qp_presolve_phase2` is
    // ever called is exactly `cancellable`'s pre-check path, independently
    // covered by test_cancellable_skips_work_when_preset_before_call.
    #[test]
    fn test_run_qp_presolve_phase2_tail_stops_at_cancellation_point() {
        use std::sync::atomic::Ordering;
        use std::sync::Arc;

        // Same n=2/m=6 redundant-equality fixture as
        // `test_equality_constraint_qr_redundant_removal` (2 of the 6 rows
        // are an exact duplicate pair): `any_removed` is genuinely `true`
        // here, so `num_constraints` actually would drop from 6 if the CSC
        // rebuild (step 3) and its downstream steps ran to completion --
        // unlike a fixture with nothing to remove, where "unchanged" would
        // hold trivially regardless of whether the fix works.
        fn phase2_input() -> QpPresolveResult {
            let n = 2usize;
            let m = 6usize;
            let a = CscMatrix::from_triplets(
                &[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
                &[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
                &[
                    1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0,
                ],
                m,
                n,
            )
            .unwrap();
            let b = vec![1.0, -1.0, 1.0, -1.0, 0.0, 0.0];
            let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 2.0], n, n).unwrap();
            let prob = QpProblem::new_all_le(
                q,
                vec![0.0; n],
                a,
                b,
                vec![(f64::NEG_INFINITY, f64::INFINITY); n],
            )
            .unwrap();
            QpPresolveResult::no_reduction(&prob)
        }

        for cancel_after in 1..=4usize {
            PHASE2_STEPS_EXECUTED.with(|c| c.set(0));
            PHASE2_CANCEL_AFTER_STEPS.with(|c| c.set(Some(cancel_after)));
            PHASE2_CANCEL_SIGNAL.with(|flag| flag.store(false, Ordering::Relaxed));

            let phase1_result = phase2_input();
            let orig_num_constraints = phase1_result.reduced.num_constraints;
            let opts = PHASE2_CANCEL_SIGNAL.with(|flag| SolverOptions {
                cancel_flag: Some(Arc::clone(flag)),
                ..SolverOptions::default()
            });
            let phase2 = run_qp_presolve_phase2(phase1_result, &opts);

            let executed = PHASE2_STEPS_EXECUTED.with(|c| c.get());
            assert_eq!(
                executed, cancel_after,
                "cancel_flag flips right after step {cancel_after} of 5 completes, \
                 so run_qp_presolve_phase2 must stop there (not run the remaining \
                 steps), got {executed} steps executed"
            );
            assert_eq!(
                phase2.reduced.num_constraints, orig_num_constraints,
                "cancellation after step {cancel_after} must discard the tail's \
                 side effects entirely, returning phase1_result unchanged"
            );
        }

        PHASE2_STEPS_EXECUTED.with(|c| c.set(0));
        PHASE2_CANCEL_AFTER_STEPS.with(|c| c.set(None));
        let phase2 = run_qp_presolve_phase2(phase2_input(), &SolverOptions::default());
        let executed = PHASE2_STEPS_EXECUTED.with(|c| c.get());
        assert_eq!(
            executed, 5,
            "without cancellation all 5 guarded steps must run, got {executed}"
        );
        assert!(
            phase2.reduced.num_constraints < 6,
            "sanity: uncancelled run must actually remove the redundant pair \
             (num_constraints < 6), confirming the fixture's `any_removed=true` \
             premise the loop above depends on; got {}",
            phase2.reduced.num_constraints
        );
    }

    /// `cancellable` must not treat "cancellation wasn't requested before
    /// `work` started" as sufficient -- `work` itself may be the thing that
    /// makes cancellation true (standing in for any long `work` closure,
    /// where real wall-clock time passes between the entry check and the
    /// moment the caller finds out). A side-effecting
    /// closure makes this deterministic: no thread, no timing, no race --
    /// reverting the post-`work` check back out (leaving only the entry
    /// check) makes this assert `Some(42)` instead, since nothing before
    /// `work` runs ever observes the flag flipping during it.
    #[test]
    fn test_cancellable_rechecks_after_work_not_just_before() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        let cancel = Arc::new(AtomicBool::new(false));
        let opts = SolverOptions {
            cancel_flag: Some(Arc::clone(&cancel)),
            ..Default::default()
        };

        let result = cancellable(&opts, || {
            cancel.store(true, Ordering::Relaxed);
            42
        });

        assert_eq!(
            result, None,
            "cancellable must recheck after `work` completes, not only before it starts"
        );
    }

    #[test]
    fn test_cancellable_runs_work_when_never_cancelled() {
        let opts = SolverOptions::default();
        assert_eq!(
            cancellable(&opts, || 42),
            Some(42),
            "cancellable must return work's result when cancellation is never requested"
        );
    }

    #[test]
    fn test_cancellable_skips_work_when_preset_before_call() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        let opts = SolverOptions {
            cancel_flag: Some(Arc::new(AtomicBool::new(true))),
            ..Default::default()
        };
        let mut ran = false;
        let result = cancellable(&opts, || {
            ran = true;
            42
        });
        assert_eq!(result, None);
        assert!(
            !ran,
            "cancellable must not run work at all when already cancelled at entry"
        );
    }

    #[test]
    fn test_equality_constraint_qr_redundant_removal() {
        // m=6, n=2: 3 等式制約ペア。うち2つは冗長（同一）。→ 1ペアのみ残す
        // 等式: x+y=1 (redundant pair: 2つ), x-y=0 (1つ)
        // Le 制約として:  x+y<=1, -(x+y)<=-1 × 2, x-y<=0, -(x-y)<=0
        // → m=6 > n*2=4 → QR 適用
        let n = 2usize;
        let m = 6usize;
        // rows 0,1: x+y<=1 と -(x+y)<=-1
        // rows 2,3: x+y<=1 と -(x+y)<=-1 (重複)
        // rows 4,5: x-y<=0 と -(x-y)<=0
        let a = CscMatrix::from_triplets(
            &[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            &[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            &[
                1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0,
            ],
            m,
            n,
        )
        .unwrap();
        let b = vec![1.0, -1.0, 1.0, -1.0, 0.0, 0.0];
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 2.0], n, n).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0; n],
            a,
            b,
            vec![(f64::NEG_INFINITY, f64::INFINITY); n],
        )
        .unwrap();
        let mut removed = vec![false; m];
        assert!(
            equality_constraint_qr(&prob, &mut removed, &SolverOptions::default()),
            "duplicate-but-consistent equalities must not be reported infeasible"
        );
        // 少なくとも1行が除去されているべき（重複行）
        let removed_count = removed.iter().filter(|&&b| b).count();
        assert!(
            removed_count >= 2,
            "at least one redundant pair removed, got {}",
            removed_count
        );
    }

    /// Sentinel (P1): a 3-equation-in-2-unknown singleton system whose
    /// coefficients are pairwise dependent but whose RHS is not.
    ///
    /// Independent oracle (hand solve): pair A forces x1=5, pair B forces x2=7.
    /// Pair C's coefficients (1,1) equal A's (1,0) + B's (0,1), so a coefficient-only
    /// redundancy check sees it as implied — but its RHS=100 must then equal
    /// 5+7=12, which it does not. The system has no solution.
    ///
    /// Before the fix, `equality_constraint_qr` dropped whichever row lost the
    /// coefficient tie-break and returned `()` unconditionally, silently accepting
    /// the reduced (still-inconsistent) system as feasible.
    #[test]
    fn equality_constraint_qr_detects_inconsistent_singleton_triple() {
        let n = 2usize;
        let m = 6usize;
        let a = CscMatrix::from_triplets(
            &[0, 1, 2, 3, 4, 4, 5, 5],
            &[0, 0, 1, 1, 0, 1, 0, 1],
            &[1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0],
            m,
            n,
        )
        .unwrap();
        let b = vec![5.0, -5.0, 7.0, -7.0, 100.0, -100.0];
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 2.0], n, n).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0; n],
            a,
            b,
            vec![(f64::NEG_INFINITY, f64::INFINITY); n],
        )
        .unwrap();
        let mut removed = vec![false; m];
        assert!(
            !equality_constraint_qr(&prob, &mut removed, &SolverOptions::default()),
            "BUG: x1=5 & x2=7 force x1+x2=12, contradicting pair C's =100 \
             (hand oracle), but equality_constraint_qr reported the system \
             consistent. removed={:?}",
            removed
        );
    }

    /// Sentinel (P1): end-to-end `solve_qp` must report `Infeasible`,
    /// not silently solve a truncated-but-feasible-looking reduced system.
    ///
    /// Same hand oracle as `equality_constraint_qr_detects_inconsistent_singleton_triple`.
    #[test]
    fn solve_qp_reports_infeasible_for_inconsistent_singleton_triple() {
        let n = 2usize;
        let m = 6usize;
        let a = CscMatrix::from_triplets(
            &[0, 1, 2, 3, 4, 4, 5, 5],
            &[0, 0, 1, 1, 0, 1, 0, 1],
            &[1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0],
            m,
            n,
        )
        .unwrap();
        let b = vec![5.0, -5.0, 7.0, -7.0, 100.0, -100.0];
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 2.0], n, n).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0; n],
            a,
            b,
            vec![(f64::NEG_INFINITY, f64::INFINITY); n],
        )
        .unwrap();
        let result = crate::qp::solve_qp(&prob);
        assert_eq!(
            result.status,
            crate::problem::SolveStatus::Infeasible,
            "result={result:?}"
        );
    }

    /// Sentinel (P1): same inconsistency as the singleton triple above,
    /// but with every row carrying 2 nonzeros so Phase-1's singleton-row bound
    /// fixing never fires and `equality_constraint_qr` is the only thing that
    /// can catch it.
    ///
    /// Independent oracle (hand solve): Eq_A: x1+2x2=5, Eq_B: 3x1+x2=7 give the
    /// unique point x1=1.8, x2=1.6 (solve the 2x2 linear system by substitution:
    /// x1=5-2x2 into 3x1+x2=7 -> 15-6x2+x2=7 -> x2=1.6, x1=1.8). Eq_C's
    /// coefficients (4,3) equal Eq_A+Eq_B's (1,2)+(3,1), so a coefficient-only
    /// check sees it as implied, but 4*1.8+3*1.6=12, not the declared 999. No x
    /// satisfies all three.
    #[test]
    fn equality_constraint_qr_detects_inconsistent_nonsingleton_triple() {
        let n = 2usize;
        let m = 6usize;
        let a = CscMatrix::from_triplets(
            &[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            &[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            &[
                1.0, 2.0, -1.0, -2.0, 3.0, 1.0, -3.0, -1.0, 4.0, 3.0, -4.0, -3.0,
            ],
            m,
            n,
        )
        .unwrap();
        let b = vec![5.0, -5.0, 7.0, -7.0, 999.0, -999.0];
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 2.0], n, n).unwrap();
        let prob = QpProblem::new_all_le(q, vec![0.0; n], a, b, vec![(-1.0e6, 1.0e6); n]).unwrap();
        let mut removed = vec![false; m];
        assert!(
            !equality_constraint_qr(&prob, &mut removed, &SolverOptions::default()),
            "BUG: Eq_A & Eq_B force x1=1.8, x2=1.6 (hand oracle), giving \
             4x1+3x2=12, contradicting Eq_C's declared 999, but \
             equality_constraint_qr reported the system consistent. removed={:?}",
            removed
        );
    }

    /// Sentinel (P1, codex PR#32 review): a dependent equality reached via
    /// cancellation of large RHS values must not be flagged inconsistent by
    /// IEEE-754 rounding noise in the eliminated residual.
    ///
    /// Independent oracle (hand solve): `3x+y=4e12`, `x+3y=4e12`,
    /// `(x-y)/512=0` share the exact point x=y=1e12 (3e12+1e12=4e12,
    /// 1e12+3e12=4e12, (1e12-1e12)/512=0). Before the fix, eliminating the
    /// third (dependent) row against the first two pivot rows left a residual
    /// of ~4.77e-7 against a `ZERO_TOL * (1 + |beq|=0)` = 1e-12 threshold
    /// (observed exactly via a diagnostic print during triage), so
    /// `equality_constraint_qr` returned `false` (inconsistent) despite the
    /// system being satisfiable.
    #[test]
    fn equality_constraint_qr_large_rhs_cancellation_is_not_infeasible() {
        let n = 2usize;
        let m = 6usize;
        let a = CscMatrix::from_triplets(
            &[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            &[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            &[
                3.0,
                1.0,
                -3.0,
                -1.0,
                1.0,
                3.0,
                -1.0,
                -3.0,
                1.0 / 512.0,
                -1.0 / 512.0,
                -1.0 / 512.0,
                1.0 / 512.0,
            ],
            m,
            n,
        )
        .unwrap();
        let b = vec![4e12, -4e12, 4e12, -4e12, 0.0, 0.0];
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 2.0], n, n).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0; n],
            a,
            b,
            vec![(f64::NEG_INFINITY, f64::INFINITY); n],
        )
        .unwrap();
        let mut removed = vec![false; m];
        assert!(
            equality_constraint_qr(&prob, &mut removed, &SolverOptions::default()),
            "BUG: x=y=1e12 satisfies all three equalities exactly (hand oracle), \
             but equality_constraint_qr reported the system inconsistent \
             (false Infeasible from RHS-elimination rounding noise). removed={:?}",
            removed
        );
    }

    /// Negative control for the sentinel above: a *genuine* contradiction
    /// riding on the same large-magnitude cancellation must still be caught,
    /// so the relative-to-accumulated-scale threshold cannot have simply been
    /// widened into uselessness.
    ///
    /// Independent oracle: same pivot rows as above force x=y=1e12, so
    /// `(x-y)/512` must be exactly 0 — declaring it 5000 is unsatisfiable by
    /// any x,y and must be rejected regardless of the 4e12-scale cancellation
    /// in the pivot elimination.
    #[test]
    fn equality_constraint_qr_detects_inconsistency_amid_large_rhs_cancellation() {
        let n = 2usize;
        let m = 6usize;
        let a = CscMatrix::from_triplets(
            &[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            &[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            &[
                3.0,
                1.0,
                -3.0,
                -1.0,
                1.0,
                3.0,
                -1.0,
                -3.0,
                1.0 / 512.0,
                -1.0 / 512.0,
                -1.0 / 512.0,
                1.0 / 512.0,
            ],
            m,
            n,
        )
        .unwrap();
        let b = vec![4e12, -4e12, 4e12, -4e12, 5000.0, -5000.0];
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 2.0], n, n).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0; n],
            a,
            b,
            vec![(f64::NEG_INFINITY, f64::INFINITY); n],
        )
        .unwrap();
        let mut removed = vec![false; m];
        assert!(
            !equality_constraint_qr(&prob, &mut removed, &SolverOptions::default()),
            "BUG: x=y=1e12 (forced by the first two pivot rows, hand oracle) \
             makes (x-y)/512=0, contradicting the declared 5000, but \
             equality_constraint_qr reported the system consistent. \
             removed={:?}",
            removed
        );
    }

    /// Negative control at 1e10 scale (same pattern as a prior review round's
    /// scale check): `equality_constraint_qr_detects_inconsistent_nonsingleton_triple`
    /// scaled ×1e10 on every RHS. Coefficients are untouched, so the pivot
    /// system's residual-to-scale ratio is unchanged by the scaling — this
    /// confirms the accumulated-scale threshold does not lose genuine
    /// inconsistencies simply because the problem's RHS values are large.
    ///
    /// Independent oracle: scaling a consistent 2-unknown linear system's RHS
    /// by a constant `k` scales its unique solution by `k` (linearity), so
    /// Eq_A/Eq_B force x1=1.8e10, x2=1.6e10, giving 4x1+3x2=12e10 — Eq_C's
    /// declared 999e10 contradicts that by 987e10.
    #[test]
    fn equality_constraint_qr_detects_inconsistent_nonsingleton_triple_at_1e10_scale() {
        let n = 2usize;
        let m = 6usize;
        let a = CscMatrix::from_triplets(
            &[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            &[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            &[
                1.0, 2.0, -1.0, -2.0, 3.0, 1.0, -3.0, -1.0, 4.0, 3.0, -4.0, -3.0,
            ],
            m,
            n,
        )
        .unwrap();
        let b = vec![5.0e10, -5.0e10, 7.0e10, -7.0e10, 999.0e10, -999.0e10];
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 2.0], n, n).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0; n],
            a,
            b,
            vec![(f64::NEG_INFINITY, f64::INFINITY); n],
        )
        .unwrap();
        let mut removed = vec![false; m];
        assert!(
            !equality_constraint_qr(&prob, &mut removed, &SolverOptions::default()),
            "BUG: Eq_A & Eq_B force x1=1.8e10, x2=1.6e10 (hand oracle), giving \
             4x1+3x2=12e10, contradicting Eq_C's declared 999e10, but \
             equality_constraint_qr reported the system consistent at 1e10 \
             scale. removed={:?}",
            removed
        );
    }

    /// Sentinel (P1): `run_qp_presolve_phase2` must propagate the
    /// inconsistency as `QpPresolveStatus::Infeasible`, not hand the IPM a
    /// truncated reduced problem while still claiming `Feasible`.
    ///
    /// Same hand oracle as `equality_constraint_qr_detects_inconsistent_nonsingleton_triple`.
    /// Before the fix this asserted `phase2.presolve_status == Feasible` with a
    /// 4-row reduced problem containing only Eq_A/Eq_B — Eq_C silently dropped.
    #[test]
    fn run_qp_presolve_phase2_reports_infeasible_for_inconsistent_nonsingleton_triple() {
        use crate::presolve::run_qp_presolve_phase1;
        let n = 2usize;
        let m = 6usize;
        let a = CscMatrix::from_triplets(
            &[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            &[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            &[
                1.0, 2.0, -1.0, -2.0, 3.0, 1.0, -3.0, -1.0, 4.0, 3.0, -4.0, -3.0,
            ],
            m,
            n,
        )
        .unwrap();
        let b = vec![5.0, -5.0, 7.0, -7.0, 999.0, -999.0];
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 2.0], n, n).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0; n],
            a,
            b,
            vec![(f64::NEG_INFINITY, f64::INFINITY); n],
        )
        .unwrap();
        let opts = SolverOptions::default();
        let phase1 = run_qp_presolve_phase1(&prob, &opts);
        assert_eq!(
            phase1.presolve_status,
            QpPresolveStatus::Feasible,
            "phase1 (singleton/activity checks only) must not catch this \
             non-singleton inconsistency — phase2 is the frontier under test"
        );
        let phase2 = run_qp_presolve_phase2(phase1, &opts);
        assert_eq!(
            phase2.presolve_status,
            QpPresolveStatus::Infeasible,
            "BUG: phase2 dropped Eq_C as 'redundant' and kept presolve_status \
             Feasible on a hand-verified infeasible system"
        );
    }

    /// Test data for the determinism sentinel below: 3 equality candidates —
    /// Eq_A: x1+2x2=5, Eq_B: 3x1+x2=7, Eq_C: 4x1+3x2=12 (=Eq_A+Eq_B, consistent
    /// this time) — that hash into 3 distinct `(nnz, col-pattern, |b|)` buckets.
    /// n=2 pivots span 2 of the 3, so exactly one is dropped; *which* one
    /// depends on `groups`' iteration order.
    fn three_bucket_consistent_prob() -> QpProblem {
        let n = 2usize;
        let m = 6usize;
        let a = CscMatrix::from_triplets(
            &[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            &[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            &[
                1.0, 2.0, -1.0, -2.0, 3.0, 1.0, -3.0, -1.0, 4.0, 3.0, -4.0, -3.0,
            ],
            m,
            n,
        )
        .unwrap();
        let b = vec![5.0, -5.0, 7.0, -7.0, 12.0, -12.0];
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 2.0], n, n).unwrap();
        QpProblem::new_all_le(
            q,
            vec![0.0; n],
            a,
            b,
            vec![(f64::NEG_INFINITY, f64::INFINITY); n],
        )
        .unwrap()
    }

    /// Not a test on its own — invoked as a *child process* by
    /// `equality_constraint_qr_redundant_choice_is_deterministic` below, which
    /// filters to this exact name with `--nocapture` and parses its stdout.
    /// A `HashMap`'s hasher keys are seeded once per OS process (verified
    /// empirically: identical input, same already-compiled binary, gives
    /// `[true,true,false,false,false,false]` in one process invocation and
    /// `[false,false,true,true,false,false]` in the next), so the choice can
    /// only be observed to vary across separate process runs, not within one.
    #[test]
    #[allow(clippy::print_stdout)] // stdout is the IPC channel to the parent-process sentinel
    fn equality_constraint_qr_redundant_choice_probe() {
        let prob = three_bucket_consistent_prob();
        let mut removed = vec![false; prob.num_constraints];
        assert!(equality_constraint_qr(
            &prob,
            &mut removed,
            &SolverOptions::default()
        ));
        let encoded: String = removed.iter().map(|&b| if b { '1' } else { '0' }).collect();
        println!("QR_DET_PROBE_RESULT={encoded}");
    }

    /// Sentinel: the redundant-row choice must be identical across
    /// process runs on identical input — `groups` must use a
    /// deterministically-ordered map (`BTreeMap`), not `HashMap` (whose
    /// hasher keys are randomized per process).
    #[test]
    fn equality_constraint_qr_redundant_choice_is_deterministic() {
        let exe = std::env::current_exe().expect("current_exe");
        const RUNS: usize = 8;
        let mut results: Vec<String> = Vec::with_capacity(RUNS);
        for _ in 0..RUNS {
            let output = std::process::Command::new(&exe)
                .args([
                    "presolve::qp_phase2::tests::equality_constraint_qr_redundant_choice_probe",
                    "--exact",
                    "--nocapture",
                ])
                .output()
                .expect("spawn child test process");
            let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
            let encoded = stdout
                .lines()
                .find_map(|l| l.strip_prefix("QR_DET_PROBE_RESULT="))
                .unwrap_or_else(|| panic!("child probe did not print a result; stdout={stdout}"))
                .to_string();
            results.push(encoded);
        }
        let first = &results[0];
        for (i, r) in results.iter().enumerate() {
            assert_eq!(
                r, first,
                "BUG: redundant-row choice varies across process runs on \
                 identical input (run {i} vs 0) — all runs: {:?}",
                results
            );
        }
    }

    #[test]
    fn failed_constraint_rebuild_keeps_phase1_problem_intact() {
        let n = 2usize;
        let m = 5usize;
        let a = CscMatrix::from_triplets(
            &[0, 0, 1, 1, 2, 2, 3, 3, 4],
            &[0, 1, 0, 1, 0, 1, 0, 1, 0],
            &[1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0],
            m,
            n,
        )
        .unwrap();
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 2.0], n, n).unwrap();
        let mut prob = QpProblem::new_all_le(
            q,
            vec![0.0; n],
            a,
            vec![1.0, -1.0, 1.0, -1.0, 5.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY); n],
        )
        .unwrap();
        // Model a finite-input transform overflow after construction. Row 4 is
        // retained by QR, so rebuilding the reduced A must reject this value.
        let row4_pos = prob.a.row_ind().iter().position(|&row| row == 4).unwrap();
        prob.a.values_mut()[row4_pos] = f64::INFINITY;
        let phase1 = QpPresolveResult::no_reduction(&prob);

        let result = run_qp_presolve_phase2(phase1, &SolverOptions::default());

        assert_eq!(result.reduced.num_constraints, m);
        assert_eq!(result.reduced.a.nnz(), 9);
        assert!(result.reduced.a.values().iter().any(|v| v.is_infinite()));
        assert!(!result.was_reduced);
    }

    /// Sentinel: ROW_OVERDETERMINED_RATIO boundary — m = n*2 skips QR (skip path).
    ///
    /// **Sentinel**: changing ROW_OVERDETERMINED_RATIO from 2 to 1 activates QR at m=2n,
    /// which removes redundant rows → removed_count > 0 → this test FAIL.
    #[test]
    fn equality_constraint_qr_skip_at_boundary_m_eq_2n() {
        // n=2, m=4 = n*ROW_OVERDETERMINED_RATIO: condition `m <= n*2` is true → skip.
        // Even with a redundant Le-Le pair present, nothing is removed.
        let n = 2usize;
        let m = 4usize; // exactly n*ROW_OVERDETERMINED_RATIO
        let a = CscMatrix::from_triplets(
            &[0, 0, 1, 1, 2, 2, 3, 3],
            &[0, 1, 0, 1, 0, 1, 0, 1],
            &[1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0],
            m,
            n,
        )
        .unwrap();
        let b = vec![1.0, -1.0, 1.0, -1.0]; // rows 0,1 and rows 2,3 are the same Le-Le pair
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 2.0], n, n).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0; n],
            a,
            b,
            vec![(f64::NEG_INFINITY, f64::INFINITY); n],
        )
        .unwrap();
        let mut removed = vec![false; m];
        assert!(equality_constraint_qr(
            &prob,
            &mut removed,
            &SolverOptions::default()
        ));
        let removed_count = removed.iter().filter(|&&b| b).count();
        assert_eq!(
            removed_count, 0,
            "m=n*ROW_OVERDETERMINED_RATIO: QR is skipped, nothing removed (got {})",
            removed_count
        );
    }

    /// Sentinel: ROW_OVERDETERMINED_RATIO boundary — m = n*2+1 runs QR (run path).
    ///
    /// **Sentinel**: changing ROW_OVERDETERMINED_RATIO from 2 to 3 makes `m <= n*3` true
    /// for m=5, n=2 → skips QR → removed_count = 0 → this test FAIL.
    #[test]
    fn equality_constraint_qr_runs_at_boundary_m_eq_2n_plus_1() {
        // n=2, m=5 = n*ROW_OVERDETERMINED_RATIO + 1: condition `m <= n*2` is false → run.
        let n = 2usize;
        let m = 5usize; // n*ROW_OVERDETERMINED_RATIO + 1
                        // Rows 0,1: x+y<=1 / -(x+y)<=-1  (Le-Le pair 1)
                        // Rows 2,3: same pair (redundant)
                        // Row  4: lone x<=5 (no pair, not removed)
        let a = CscMatrix::from_triplets(
            &[0, 0, 1, 1, 2, 2, 3, 3, 4],
            &[0, 1, 0, 1, 0, 1, 0, 1, 0],
            &[1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0],
            m,
            n,
        )
        .unwrap();
        let b = vec![1.0, -1.0, 1.0, -1.0, 5.0];
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 2.0], n, n).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0; n],
            a,
            b,
            vec![(f64::NEG_INFINITY, f64::INFINITY); n],
        )
        .unwrap();
        let mut removed = vec![false; m];
        assert!(equality_constraint_qr(
            &prob,
            &mut removed,
            &SolverOptions::default()
        ));
        let removed_count = removed.iter().filter(|&&b| b).count();
        assert!(
            removed_count >= 2,
            "m > n*ROW_OVERDETERMINED_RATIO: QR runs and removes redundant rows (got {})",
            removed_count
        );
    }

    #[test]
    fn phase2_preserves_cross_terms_at_every_objective_unit_scale() {
        // Independent oracle for Q=s*[[2,1],[1,2]], c=s*[-3,0]:
        // Qx+c=0 gives x=(2,-1), objective=-3s. The cross term determines
        // both coordinates and is below the former absolute cutoff at s=1e-12.
        for scale in [1.0, 1e-12] {
            let q = CscMatrix::from_triplets(
                &[0, 1, 0, 1],
                &[0, 0, 1, 1],
                &[2.0 * scale, scale, scale, 2.0 * scale],
                2,
                2,
            )
            .unwrap();
            let prob = QpProblem::new_all_le(
                q.clone(),
                vec![-3.0 * scale, 0.0],
                CscMatrix::new(1, 2),
                vec![100.0],
                vec![(-10.0, 10.0); 2],
            )
            .unwrap();
            let phase1 = QpPresolveResult::no_reduction(&prob);
            let result = run_qp_presolve_phase2(phase1, &SolverOptions::default());

            assert_eq!(result.reduced.q.col_ptr(), q.col_ptr());
            assert_eq!(result.reduced.q.row_ind(), q.row_ind());
            assert_eq!(result.reduced.q.values(), q.values());
            assert_eq!(result.reduced.q.nnz(), 4);

            let x = [2.0, -1.0];
            let qx = result.reduced.q.mat_vec_mul(&x).unwrap();
            let objective = 0.5 * x.iter().zip(&qx).map(|(xj, qxj)| xj * qxj).sum::<f64>()
                + result
                    .reduced
                    .c
                    .iter()
                    .zip(x)
                    .map(|(cj, xj)| cj * xj)
                    .sum::<f64>();
            assert!((objective - (-3.0 * scale)).abs() <= scale * 1e-12);
        }
    }
}

#[cfg(test)]
mod qr_stop_sentinels;

#[cfg(test)]
mod rank_tests;
