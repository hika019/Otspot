//! worst residual 列に接続する active cluster を局所的に再最適化。
//! [active row duals ; active bound duals] 連成で解く (row dual 単独では bound 押し返しで悪化)。

use crate::qp::kkt_resid;
use crate::qp::postsolve::dual_recovery::{
    compute_dual_recovery_row_activity, row_is_active_for_dual_recovery,
    select_dual_recovery_local_bounds, DUAL_RECOVERY_ACTIVE_TOL_REL,
};
use crate::qp::problem::QpProblem;
use crate::qp::FX_TOL;
use crate::tolerances::any_nonfinite;
use otspot_num::sparse::CscMatrix;

/// Maximum dense local normal-equation dimension for worst-active correction.
///
/// This stage is a local repair pass. Its cost is cubic in the number of active
/// row/bound variables in the selected cluster, so clusters above this bound are
/// not "local" in the algorithmic sense and must not monopolize postsolve until
/// the global deadline.
const WORST_ACTIVE_MAX_DENSE_DIM: usize = 256;

fn worst_active_dense_dim_allowed(dim: usize) -> bool {
    dim <= WORST_ACTIVE_MAX_DENSE_DIM
}

#[cfg(test)]
pub(crate) fn refine_dual_worst_active_block(
    problem: &QpProblem,
    result: &mut crate::problem::SolverResult,
    eliminated_cols: &[bool],
    opts: &crate::SolverOptions,
) {
    if result.solution.len() != problem.num_vars {
        return;
    }
    let qx = crate::qp::postsolve::FixedQx::new(problem, &result.solution);
    refine_dual_worst_active_block_at(&qx, problem, result, eliminated_cols, opts)
}

pub(crate) fn refine_dual_worst_active_block_at(
    fixed: &crate::qp::postsolve::FixedQx,
    problem: &QpProblem,
    result: &mut crate::problem::SolverResult,
    eliminated_cols: &[bool],
    opts: &crate::SolverOptions,
) {
    if opts.external_stop_requested() {
        return;
    }
    let n = problem.num_vars;
    let m = problem.num_constraints;
    if result.solution.len() != n || result.dual_solution.len() != m {
        return;
    }

    let qx = &fixed.native;
    // Aᵀy は元の CSC の列内積で直接計算する (評価ごとの転置構築を省く)。
    // a.nrows() == 0 でも全列が空内積となり aty はゼロで埋まる。
    let mut aty = vec![0.0_f64; n];
    otspot_num::sparse::mat_t_vec_mul_into(&problem.a, &result.dual_solution, &mut aty).expect(
        "a.nrows() == num_constraints == dual_solution.len() and a.ncols() == \
         num_vars == aty.len(): QpProblem::new() enforces a.nrows() == num_constraints \
         and a.ncols() == num_vars, and dual_solution.len() == m is checked above",
    );
    let (ax, row_abs_activity) = compute_dual_recovery_row_activity(problem, &result.solution);
    let bound_contrib = kkt_resid::bound_contrib(&problem.bounds, &result.bound_duals);

    let use_elim_mask = eliminated_cols.len() == n;
    let mut worst_j = None;
    let mut worst_rel = 0.0_f64;
    for j in 0..n {
        let (lb, ub) = problem.bounds[j];
        let is_fx = lb.is_finite() && ub.is_finite() && (lb - ub).abs() < FX_TOL;
        let is_eliminated = use_elim_mask && eliminated_cols[j];
        if is_fx || is_eliminated {
            continue;
        }
        let r = qx[j] + problem.c[j] + aty[j] + bound_contrib[j];
        let scale = 1.0 + qx[j].abs() + problem.c[j].abs() + aty[j].abs() + bound_contrib[j].abs();
        let rel = r.abs() / scale;
        if rel > worst_rel {
            worst_rel = rel;
            worst_j = Some(j);
        }
    }
    let Some(worst_j) = worst_j else {
        return;
    };
    let mut rows = Vec::new();
    for k in problem.a.col_ptr()[worst_j]..problem.a.col_ptr()[worst_j + 1] {
        let row = problem.a.row_ind()[k];
        if row_is_active_for_dual_recovery(
            problem,
            row,
            &ax,
            &row_abs_activity,
            DUAL_RECOVERY_ACTIVE_TOL_REL,
        ) {
            rows.push(row);
        }
    }
    if rows.is_empty() {
        return;
    }
    rows.sort_unstable();
    rows.dedup();
    let rlen = rows.len();
    if !worst_active_dense_dim_allowed(rlen) {
        return;
    }

    let mut row_pos = vec![usize::MAX; m];
    for (pos, &row) in rows.iter().enumerate() {
        row_pos[row] = pos;
    }

    let mut cols = Vec::new();
    let mut row_only_gram = vec![0.0_f64; rlen * rlen];
    let mut row_only_rhs = vec![0.0_f64; rlen];
    let mut current_local_residual = vec![0.0_f64; n];
    for col in 0..n {
        let residual = qx[col] + problem.c[col] + aty[col] + bound_contrib[col];
        current_local_residual[col] = residual;
        let mut col_vec = vec![0.0_f64; rlen];
        let mut touches = false;
        for k in problem.a.col_ptr()[col]..problem.a.col_ptr()[col + 1] {
            let row = problem.a.row_ind()[k];
            let pos = row_pos[row];
            if pos != usize::MAX {
                col_vec[pos] = problem.a.values()[k];
                touches = true;
            }
        }
        if !touches {
            continue;
        }
        cols.push(col);
        for i in 0..rlen {
            row_only_rhs[i] -= col_vec[i] * residual;
            for j in i..rlen {
                row_only_gram[i * rlen + j] += col_vec[i] * col_vec[j];
            }
        }
    }
    let row_only_sol = solve_gram(&row_only_gram, &row_only_rhs, opts);
    let mut provisional_residual = current_local_residual;
    if let Some(ref delta_row) = row_only_sol {
        for col in 0..n {
            let mut delta = 0.0_f64;
            for k in problem.a.col_ptr()[col]..problem.a.col_ptr()[col + 1] {
                let row = problem.a.row_ind()[k];
                let pos = row_pos[row];
                if pos != usize::MAX {
                    delta += problem.a.values()[k] * delta_row[pos];
                }
            }
            provisional_residual[col] += delta;
        }
    }

    if cols.is_empty() {
        return;
    }

    let (local_bounds, bound_pos_of_var) = select_dual_recovery_local_bounds(
        problem,
        &result.solution,
        &result.bound_duals,
        &cols,
        &provisional_residual,
    );

    let ulen = rlen + local_bounds.len();
    if ulen == 0 {
        return;
    }
    if !worst_active_dense_dim_allowed(ulen) {
        return;
    }
    if opts.external_stop_requested() {
        return;
    }
    let mut gram = vec![0.0_f64; ulen * ulen];
    let mut rhs = vec![0.0_f64; ulen];
    for &col in &cols {
        let residual = qx[col] + problem.c[col] + aty[col] + bound_contrib[col];
        let mut col_vec = vec![0.0_f64; ulen];
        for k in problem.a.col_ptr()[col]..problem.a.col_ptr()[col + 1] {
            let row = problem.a.row_ind()[k];
            let pos = row_pos[row];
            if pos != usize::MAX {
                col_vec[pos] = problem.a.values()[k];
            }
        }
        let bpos = bound_pos_of_var[col];
        if bpos != usize::MAX {
            col_vec[rlen + bpos] = local_bounds[bpos].coeff();
        }
        for i in 0..ulen {
            rhs[i] -= col_vec[i] * residual;
            for j in i..ulen {
                gram[i * ulen + j] += col_vec[i] * col_vec[j];
            }
        }
    }

    let Some(block_sol) = solve_gram(&gram, &rhs, opts) else {
        return;
    };
    apply_block(
        fixed,
        problem,
        result,
        eliminated_cols,
        opts,
        &rows,
        &row_pos,
        &local_bounds,
        &bound_pos_of_var,
        &block_sol,
    );
}

fn apply_block(
    fixed: &crate::qp::postsolve::FixedQx,
    problem: &QpProblem,
    result: &mut crate::problem::SolverResult,
    eliminated_cols: &[bool],
    opts: &crate::SolverOptions,
    rows: &[usize],
    row_pos: &[usize],
    local_bounds: &[crate::qp::postsolve::dual_recovery::DualRecoveryBoundVar],
    bound_pos_of_var: &[usize],
    block_sol: &[f64],
) {
    let n = problem.num_vars;
    let rlen = rows.len();
    let view = crate::qp::ipm_solver::outcome::ProblemView {
        q: &problem.q,
        a: &problem.a,
        c: &problem.c,
        b: &problem.b,
        bounds: &problem.bounds,
        constraint_types: &problem.constraint_types,
        eliminated_cols,
    };
    use crate::qp::ipm_solver::kkt::stationarity_given_qx;
    let pre = stationarity_given_qx(&view, &fixed.dd, &result.dual_solution, &result.bound_duals);
    let (row_lower, row_upper) = fixed.row_bounds(problem, &result.solution);
    let mut trial_y = result.dual_solution.clone();
    let mut trial_z = result.bound_duals.clone();
    // Projections are non-expansive. Once the entire possible change
    // in Aᵀy + z rounds away relative to the score, backtracking is done.
    let mut slope = 0.0_f64;
    for j in 0..n {
        let (ri, a) = problem.a.column(j);
        let mut value = 0.;
        for (&i, &v) in ri.iter().zip(a) {
            let pos = row_pos[i];
            if pos != usize::MAX {
                value += v.abs() * block_sol[pos].abs();
            }
        }
        let pos = bound_pos_of_var[j];
        if pos != usize::MAX {
            value += block_sol[rlen + pos].abs();
        }
        slope = slope.max(value);
    }
    let mut step = 1.0_f64;
    while step > 0.0 {
        if opts.external_stop_requested() {
            return;
        }
        let mut changed = false;
        for (pos, &row) in rows.iter().enumerate() {
            let mut v = result.dual_solution[row] + step * block_sol[pos];
            let lo = row_lower[row];
            let hi = row_upper[row];
            if lo <= hi {
                v = v.clamp(lo, hi);
            }
            changed |= result.dual_solution[row] != v;
            trial_y[row] = v;
        }
        for (pos, &bound) in local_bounds.iter().enumerate() {
            let slot = bound.slot();
            if slot >= trial_z.len() {
                continue;
            }
            let z = result.bound_duals[slot] + step * block_sol[rlen + pos];
            changed |= result.bound_duals[slot] != z.max(0.0);
            trial_z[slot] = z.max(0.0);
        }
        if !changed {
            break;
        }
        let post = stationarity_given_qx(&view, &fixed.dd, &trial_y, &trial_z);
        if post < pre {
            result.dual_solution = trial_y;
            result.bound_duals = trial_z;
            return;
        }
        if step * slope <= f64::EPSILON * pre {
            break;
        }
        let next_step = step * 0.5;
        if next_step == step {
            break;
        }
        step = next_step;
    }
}

fn solve_gram(gram: &[f64], rhs: &[f64], opts: &crate::SolverOptions) -> Option<Vec<f64>> {
    if opts.external_stop_requested() {
        return None;
    }
    let n = rhs.len();
    let diag_max = (0..n)
        .map(|i| gram[i * n + i].abs())
        .fold(0.0_f64, f64::max);
    let reg = f64::EPSILON * (1. + diag_max);
    let mut ptr = vec![0];
    let mut rows = Vec::new();
    let mut vals = Vec::new();
    for j in 0..n {
        for i in 0..=j {
            let value = gram[i * n + j] + if i == j { reg } else { 0. };
            if value != 0. {
                rows.push(i);
                vals.push(value);
            }
        }
        ptr.push(rows.len());
    }
    let mat = CscMatrix::from_raw_parts(n, n, ptr, rows, vals);
    let mut factor = crate::qp::postsolve::lsq_factor(mat, opts)?;
    let mut out = vec![0.; n];
    factor.solve(rhs, &mut out).ok()?;
    (!any_nonfinite(&out)).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::{worst_active_dense_dim_allowed, WORST_ACTIVE_MAX_DENSE_DIM};

    #[test]
    fn dense_cluster_cap_rejects_nonlocal_worst_active_blocks() {
        assert!(worst_active_dense_dim_allowed(WORST_ACTIVE_MAX_DENSE_DIM));
        assert!(
            !worst_active_dense_dim_allowed(WORST_ACTIVE_MAX_DENSE_DIM + 1),
            "worst-active local correction must not build an unbounded dense Gram"
        );
    }
}
