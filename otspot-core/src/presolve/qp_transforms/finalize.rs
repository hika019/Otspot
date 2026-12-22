//! Post-loop construction of the reduced QP: index remapping, matrix rebuild,
//! large-coefficient rescaling, and optional Ruiz scaling.

use super::helpers::{apply_large_coeff_rescaling, count_block_components, is_diagonal_q};
use super::state::{QpPostsolveStep, QpPresolveResult, QpPresolveStatus, Workspace};
use crate::options::SolverOptions;
use crate::qp::QpProblem;
use otspot_num::linalg::ruiz::RuizScaler;
use otspot_num::sparse::CscMatrix;

pub(super) fn build_result(
    prob: &QpProblem,
    opts: &SolverOptions,
    mut ws: Workspace,
    pass_limit_hit: bool,
) -> QpPresolveResult {
    let n = prob.num_vars;
    let m = prob.num_constraints;

    let mut col_map = vec![None; n];
    let mut new_col_idx = 0usize;
    for j in 0..n {
        if !ws.removed_cols[j] {
            col_map[j] = Some(new_col_idx);
            new_col_idx += 1;
        }
    }
    let n_new = new_col_idx;

    let mut col_map_inv = vec![0usize; n_new];
    for (j, &maybe_jj) in col_map.iter().enumerate().take(n) {
        if let Some(jj) = maybe_jj {
            col_map_inv[jj] = j;
        }
    }

    let mut row_map = vec![None; m];
    let mut new_row_idx = 0usize;
    for i in 0..m {
        if !ws.removed_rows[i] {
            row_map[i] = Some(new_row_idx);
            new_row_idx += 1;
        }
    }
    let m_new = new_row_idx;

    let was_reduced = n_new < n || m_new < m;

    // Fold Kahan compensation into the final c / b / obj_offset.
    for j in 0..n {
        ws.c[j] += ws.c_comp[j];
    }
    for i in 0..m {
        ws.b[i] += ws.b_comp[i];
    }
    ws.obj_offset += ws.obj_offset_comp;

    let mut c_new = vec![0.0f64; n_new];
    let mut bounds_new = vec![(f64::NEG_INFINITY, f64::INFINITY); n_new];
    for j in 0..n {
        if let Some(jj) = col_map[j] {
            c_new[jj] = ws.c[j];
            bounds_new[jj] = ws.bounds[j];
        }
    }

    let mut b_new = vec![0.0f64; m_new];
    let mut substituted_rows = vec![false; m_new];
    for i in 0..m {
        if let Some(ii) = row_map[i] {
            b_new[ii] = ws.b[i];
            substituted_rows[ii] = ws.substituted_rows[i] || ws.b_comp[i] != 0.;
        }
    }

    let poll = || (!opts.external_stop_requested()).then_some(());
    let (Some(a_new), Some(q_new)) = (
        restrict_matrix(&prob.a, &row_map, Some(&col_map), m_new, n_new, poll),
        restrict_matrix(&prob.q, &col_map, Some(&col_map), n_new, n_new, poll),
    ) else {
        return QpPresolveResult::no_reduction(prob);
    };

    let q_linear_adjust = ws.c.clone();

    let mut constraint_types_new = vec![crate::problem::ConstraintType::Le; m_new];
    for (i, &maybe_ii) in row_map.iter().enumerate().take(m) {
        if let Some(ii) = maybe_ii {
            constraint_types_new[ii] = prob.constraint_types[i];
        }
    }

    let mut reduced =
        match QpProblem::new(q_new, c_new, a_new, b_new, bounds_new, constraint_types_new) {
            Ok(p) => p,
            Err(_) => return QpPresolveResult::no_reduction(prob),
        };

    let detected_diagonal_q = is_diagonal_q(&reduced.q, n_new);
    let detected_block_components = count_block_components(&reduced.q, &reduced.a, n_new);

    // Skip large-coeff rescaling when Ruiz is enabled — chaining the two makes the
    // composite amplification uncontrollable.
    let original = apply_large_coeff_if_needed(opts, &mut reduced, &mut ws.postsolve_stack);

    let (ruiz_scaler_opt, raw) = match maybe_apply_ruiz(opts, &mut reduced, n_new, m_new) {
        Some((scaler, raw)) => (Some(scaler), Some(raw)),
        None => (None, original),
    };
    let rank_source =
        raw.filter(|_| opts.presolve_phase2 && super::super::qp_phase2::can_retain(&reduced));

    QpPresolveResult {
        reduced,
        col_map,
        col_map_inv,
        row_map,
        obj_offset: ws.obj_offset,
        q_linear_adjust,
        postsolve_stack: ws.postsolve_stack,
        was_reduced,
        orig_num_vars: n,
        orig_num_constraints: m,
        presolve_status: QpPresolveStatus::Feasible,
        is_diagonal_q: detected_diagonal_q,
        block_components: detected_block_components,
        ruiz_scaler: ruiz_scaler_opt,
        substituted_rows,
        rank_source,
        pass_limit_hit,
    }
}

/// Stable deletion preserves canonical CSC order. Re-ingesting triplets
/// would discard nonzero coefficients below the input sparsity tolerance.
pub(in crate::presolve) fn restrict_matrix(
    a: &CscMatrix,
    rows: &[Option<usize>],
    cols: Option<&[Option<usize>]>,
    m: usize,
    n: usize,
    mut tick: impl FnMut() -> Option<()>,
) -> Option<CscMatrix> {
    if m == a.nrows() && n == a.ncols() {
        tick()?;
        return Some(a.clone());
    }
    let mut ptr = Vec::with_capacity(n.checked_add(1)?);
    ptr.push(0);
    let kept = |j: usize| cols.is_none_or(|map| map[j].is_some());
    let mut nnz = 0;
    for j in 0..a.ncols() {
        tick()?;
        if !kept(j) {
            continue;
        }
        for k in a.col_ptr()[j]..a.col_ptr()[j + 1] {
            tick()?;
            if rows[a.row_ind()[k]].is_some() {
                nnz += 1;
            }
        }
        ptr.push(nnz);
    }
    let mut index = Vec::with_capacity(nnz);
    let mut values = Vec::with_capacity(nnz);
    for j in 0..a.ncols() {
        tick()?;
        if !kept(j) {
            continue;
        }
        for k in a.col_ptr()[j]..a.col_ptr()[j + 1] {
            tick()?;
            if let Some(i) = rows[a.row_ind()[k]] {
                let v = a.values()[k];
                if !v.is_finite() {
                    return None;
                }
                index.push(i);
                values.push(v);
            }
        }
    }
    Some(CscMatrix::from_raw_parts(m, n, ptr, index, values))
}

type Constraints = (CscMatrix, Vec<f64>);

fn apply_large_coeff_if_needed(
    opts: &SolverOptions,
    reduced: &mut QpProblem,
    postsolve_stack: &mut super::state::QpPostsolveStack,
) -> Option<Constraints> {
    if opts.use_ruiz_scaling {
        return None;
    }

    let n_new = reduced.num_vars;
    let mut a_mut = reduced.a.clone();
    let mut b_mut = reduced.b.clone();
    let scales = apply_large_coeff_rescaling(&mut a_mut, &mut b_mut, n_new);
    let any_scaled = scales.iter().any(|&s| (s - 1.0).abs() > 1e-12);
    if any_scaled {
        if let Ok(p) = QpProblem::new(
            reduced.q.clone(),
            reduced.c.clone(),
            a_mut,
            b_mut,
            reduced.bounds.clone(),
            reduced.constraint_types.clone(),
        ) {
            let old = std::mem::replace(reduced, p);
            postsolve_stack.push(QpPostsolveStep::LargeCoeffRowScale { row_scales: scales });
            return Some((old.a, old.b));
        }
    }
    None
}

fn maybe_apply_ruiz(
    opts: &SolverOptions,
    reduced: &mut QpProblem,
    n_new: usize,
    m_new: usize,
) -> Option<(RuizScaler, Constraints)> {
    if !(opts.use_ruiz_scaling && n_new > 0) {
        return None;
    }
    let mut scaler = RuizScaler::new(n_new, m_new);
    scaler.compute_with_rhs(&reduced.q, &reduced.a, &reduced.c, &[]);
    let (q_s, a_s, c_s, b_s, bounds_s) = scaler.scale_problem(
        &reduced.q,
        &reduced.a,
        &reduced.c,
        &reduced.b,
        &reduced.bounds,
    );
    match QpProblem::new(
        q_s,
        c_s,
        a_s,
        b_s,
        bounds_s,
        reduced.constraint_types.clone(),
    ) {
        Ok(p) => {
            let old = std::mem::replace(reduced, p);
            Some((scaler, (old.a, old.b)))
        }
        Err(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::ConstraintType;

    fn one_by_one_problem() -> QpProblem {
        QpProblem::new(
            CscMatrix::from_triplets(&[0], &[0], &[2.0], 1, 1).unwrap(),
            vec![0.0],
            CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap(),
            vec![1.0],
            vec![(0.0, f64::INFINITY)],
            vec![ConstraintType::Le],
        )
        .unwrap()
    }

    #[test]
    fn invalid_a_rebuild_rolls_back_instead_of_substituting_zero_matrix() {
        let mut prob = one_by_one_problem();
        prob.a.values_mut()[0] = f64::INFINITY;
        let result = build_result(
            &prob,
            &SolverOptions::default(),
            Workspace::from_problem(&prob),
            false,
        );

        assert!(!result.was_reduced);
        assert_eq!(result.reduced.a.nnz(), 1);
        assert!(result.reduced.a.values()[0].is_infinite());
    }

    #[test]
    fn invalid_q_rebuild_rolls_back_instead_of_substituting_zero_matrix() {
        let mut prob = one_by_one_problem();
        prob.q.values_mut()[0] = f64::INFINITY;
        let result = build_result(
            &prob,
            &SolverOptions::default(),
            Workspace::from_problem(&prob),
            false,
        );

        assert!(!result.was_reduced);
        assert_eq!(result.reduced.q.nnz(), 1);
        assert!(result.reduced.q.values()[0].is_infinite());
    }

    #[test]
    fn large_coeff_rescaling_is_skipped_before_ruiz_without_touching_problem() {
        let q = CscMatrix::new(1, 1);
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0e12_f64], 1, 1).unwrap();
        let mut reduced = QpProblem::new(
            q,
            vec![0.0],
            a,
            vec![2.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
            vec![ConstraintType::Le],
        )
        .unwrap();
        let original_a = reduced.a.clone();
        let original_b = reduced.b.clone();
        let opts = SolverOptions {
            use_ruiz_scaling: true,
            ..SolverOptions::default()
        };
        let mut stack = super::super::state::QpPostsolveStack::new();

        apply_large_coeff_if_needed(&opts, &mut reduced, &mut stack);

        assert_eq!(reduced.a.values(), original_a.values());
        assert_eq!(reduced.a.col_ptr(), original_a.col_ptr());
        assert_eq!(reduced.a.row_ind(), original_a.row_ind());
        assert_eq!(reduced.b, original_b);
        assert!(stack.steps.is_empty());
    }

    #[test]
    fn large_coeff_rescaling_still_runs_without_ruiz() {
        let q = CscMatrix::new(1, 1);
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0e12_f64], 1, 1).unwrap();
        let mut reduced = QpProblem::new(
            q,
            vec![0.0],
            a,
            vec![2.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
            vec![ConstraintType::Le],
        )
        .unwrap();
        let opts = SolverOptions {
            use_ruiz_scaling: false,
            ..SolverOptions::default()
        };
        let mut stack = super::super::state::QpPostsolveStack::new();

        apply_large_coeff_if_needed(&opts, &mut reduced, &mut stack);

        assert!(reduced.a.values()[0] < 1.0e12);
        assert!(reduced.b[0] < 2.0);
        assert_eq!(stack.steps.len(), 1);
    }

    #[test]
    fn failed_large_coeff_model_rebuild_does_not_push_postsolve_step() {
        let mut reduced = one_by_one_problem();
        reduced.a.values_mut()[0] = 1.0e12;
        reduced.c[0] = f64::INFINITY;
        let original_a = reduced.a.clone();
        let original_b = reduced.b.clone();
        let opts = SolverOptions {
            use_ruiz_scaling: false,
            ..SolverOptions::default()
        };
        let mut stack = super::super::state::QpPostsolveStack::new();

        apply_large_coeff_if_needed(&opts, &mut reduced, &mut stack);

        assert_eq!(reduced.a.values(), original_a.values());
        assert_eq!(reduced.b, original_b);
        assert!(stack.steps.is_empty());
    }
}
