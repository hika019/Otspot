//! 元空間 双対ギャップ相対値計算。

use super::ProblemView;
use crate::problem::SolverResult;
use crate::qp::problem::QpProblem;

/// 元空間 双対ギャップ相対値: |primal_obj − dual_obj| / max(|p|, |d|, 1)。
/// QP 弱双対性 dual_obj = -1/2 x'Qx - b'y + lb'z_lb - ub'z_ub。rank-deficient Q の
/// 偽 Optimal (KKT 小だが gap 大) を弾く。FX 変数の bound 寄与は lb·停留性で解析的に置換。
/// p, d は目的定数 `obj_offset` を含めない: 定数は差では消え、分母にだけ入ると相対値が
/// 定数の平行移動で変わる (inner の IP-PMM の gap 判定も定数を持たない)。
/// 帰結として、定数が p と逆符号で |p + 定数| が |p| より小さい問題では、表示目的値
/// (定数込み) に対する相対精度はこの gap では保証されない。
pub(crate) fn compute_duality_gap_rel(problem: &QpProblem, result: &SolverResult) -> f64 {
    gap_from_view(
        &ProblemView::from_problem(problem),
        &result.solution,
        &result.dual_solution,
        &result.bound_duals,
    )
}

pub(in crate::qp::ipm_solver) fn gap_from_view(
    problem: &ProblemView<'_>,
    x: &[f64],
    y: &[f64],
    z: &[f64],
) -> f64 {
    gap_with_product(problem, x, y, z, None)
}

pub(super) fn gap_at(problem: &ProblemView, result: &SolverResult, qx: &[f64]) -> f64 {
    gap_with_product(
        problem,
        &result.solution,
        &result.dual_solution,
        &result.bound_duals,
        Some(qx),
    )
}

fn gap_with_product(
    problem: &ProblemView,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    cached: Option<&[f64]>,
) -> f64 {
    if x.len() != problem.bounds.len()
        || x.len() != problem.c.len()
        || x.len() != problem.q.nrows()
        || x.len() != problem.a.ncols()
        || y.len() != problem.a.nrows()
        || y.len() != problem.b.len()
    {
        return f64::INFINITY;
    }
    let product;
    let qx = if let Some(qx) = cached {
        qx
    } else {
        let Ok(v) = problem.q.mat_vec_mul(x) else {
            return f64::INFINITY;
        };
        product = v;
        &product
    };
    let xqx: f64 = qx.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
    let cx: f64 = problem.c.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
    let primal_obj = 0.5 * xqx + cx;

    let mut by: f64 = 0.0;
    for (&bi, &yi) in problem.b.iter().zip(y.iter()) {
        by += bi * yi;
    }

    // FX (lb=ub) は postsolve で z_lb,z_ub が 0 埋めされるため、
    // val * (z_lb - z_ub) = val * (qx + c + aty) で解析的に置換。
    let mut bnd_term: f64 = 0.0;
    let mut lb_idx = 0_usize;
    let mut ub_idx = problem
        .bounds
        .iter()
        .filter(|&&(lb, _)| lb.is_finite())
        .count();
    for (j, &(lb, ub)) in problem.bounds.iter().enumerate() {
        let lb_finite = lb.is_finite();
        let ub_finite = ub.is_finite();
        let is_fx = lb_finite && ub_finite && (lb - ub).abs() < crate::qp::FX_TOL;
        if is_fx {
            // Only fixed columns need Aᵀy. Preserve row order without
            // materializing the entire transpose at every verification.
            let (rows, values) = problem.a.column(j);
            let aty: f64 = rows.iter().zip(values).map(|(&i, &a)| a * y[i]).sum();
            let stat_no_bnd = qx[j] + problem.c[j] + aty;
            bnd_term += lb * stat_no_bnd;
            lb_idx += 1;
            ub_idx += 1;
        } else {
            if lb_finite {
                if lb_idx >= z.len() {
                    return f64::INFINITY;
                }
                bnd_term += lb * z[lb_idx];
                lb_idx += 1;
            }
            if ub_finite {
                if ub_idx >= z.len() {
                    return f64::INFINITY;
                }
                bnd_term -= ub * z[ub_idx];
                ub_idx += 1;
            }
        }
    }
    let dual_obj = -0.5 * xqx - by + bnd_term;
    let gap_abs = (primal_obj - dual_obj).abs();
    let denom = primal_obj.abs().max(dual_obj.abs()).max(1.0);
    if denom > 0.0 && gap_abs.is_finite() {
        gap_abs / denom
    } else {
        f64::INFINITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::ConstraintType;
    use otspot_num::sparse::CscMatrix;

    fn one_var_box_qp() -> QpProblem {
        QpProblem::new(
            CscMatrix::new(1, 1),
            vec![0.0],
            CscMatrix::new(0, 1),
            vec![],
            vec![(0.0, 1.0)],
            vec![],
        )
        .unwrap()
    }

    #[test]
    fn duality_gap_rejects_short_bound_duals() {
        let qp = one_var_box_qp();
        let r = SolverResult {
            solution: vec![0.0],
            bound_duals: vec![0.0], // box variable needs lb and ub slots
            ..Default::default()
        };
        assert!(
            compute_duality_gap_rel(&qp, &r).is_infinite(),
            "missing bound-dual slot must not be ignored in duality gap"
        );
    }

    #[test]
    fn duality_gap_rejects_missing_row_dual() {
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let qp = QpProblem::new(
            CscMatrix::new(1, 1),
            vec![0.0],
            a,
            vec![0.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
            vec![ConstraintType::Le],
        )
        .unwrap();
        let r = SolverResult {
            solution: vec![0.0],
            dual_solution: vec![],
            ..Default::default()
        };
        assert!(
            compute_duality_gap_rel(&qp, &r).is_infinite(),
            "missing row dual must not be treated as zero"
        );
    }

    /// min ½x² − x (x ∈ [0, 2]) の点 x=0.9, 双対 z=0 で gap を測る。目的定数を足しても
    /// 相対 gap は変わらない (定数を p, d に入れると分母だけが変わり、定数 1e3 で
    /// 0.09 が 0.09/1e3 程度へ縮む)。
    #[test]
    fn duality_gap_rel_is_invariant_to_objective_constant() {
        let mut qp = QpProblem::new(
            CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap(),
            vec![-1.0],
            CscMatrix::new(0, 1),
            vec![],
            vec![(0.0, 2.0)],
            vec![],
        )
        .unwrap();
        let r = SolverResult {
            solution: vec![0.9],
            bound_duals: vec![0.0, 0.0],
            ..Default::default()
        };
        let without = compute_duality_gap_rel(&qp, &r);
        qp.obj_offset = 1e3;
        let with = compute_duality_gap_rel(&qp, &r);
        // p = ½·0.81 − 0.9 = −0.495, d = −½·0.81 = −0.405: |p − d| / max(|p|, |d|, 1) = 0.09。
        assert!(
            (without - 0.09).abs() < 1e-12,
            "gap without constant {without}"
        );
        assert_eq!(with, without, "gap must not depend on obj_offset");
    }
}
