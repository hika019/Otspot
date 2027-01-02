//! QP postsolve: 元問題空間での dual recovery / refinement 集約。
//!
//! - `bound_dual`: bound dual の remap / 射影 / inactive zero
//! - `dual_recovery`: 共通 helper (active row 判定 / cluster / local bound 抽出)
//! - `refine/*`: dual / primal の反復精密化
//! - `postprocess`: LSQ y 計算 / dual-only IR / 全体 postprocess loop

pub(crate) mod bound_dual;
pub(crate) mod dual_recovery;
pub(crate) mod postprocess;
pub(crate) mod refine;

use otspot_num::linalg::kkt_solver::{
    factorize_kkt_with_cached_perm_par_with_context, KktConfig, KktError, KktFactor,
};
use otspot_num::linalg::ldl::ScopedLdl;
use otspot_num::sparse::CscMatrix;

/// Products shared by dual-only corrections at the same original x.
pub(crate) struct FixedQx {
    dd: Vec<twofloat::TwoFloat>,
    rounded: Vec<f64>,
    native: Vec<f64>,
    bounds: std::sync::OnceLock<(Vec<f64>, Vec<f64>)>,
}

impl FixedQx {
    pub(crate) fn new(p: &crate::qp::QpProblem, x: &[f64]) -> Self {
        use twofloat::TwoFloat;
        let mut dd = vec![TwoFloat::from(0.); p.num_vars];
        let mut native = vec![0.; p.num_vars];
        for (j, &v) in x.iter().enumerate() {
            let (rows, a) = p.q.column(j);
            for (&i, &value) in rows.iter().zip(a) {
                dd[i] += TwoFloat::new_mul(value, v);
                // Keep the original local LS weights and cluster ordering.
                native[i] += value * v;
            }
        }
        let rounded = dd.iter().copied().map(f64::from).collect();
        Self {
            dd,
            rounded,
            native,
            bounds: std::sync::OnceLock::new(),
        }
    }

    fn row_bounds(&self, p: &crate::qp::QpProblem, x: &[f64]) -> &(Vec<f64>, Vec<f64>) {
        self.bounds
            .get_or_init(|| dual_recovery::row_bounds(p, x, &self.native))
    }

    pub(crate) fn native(&self) -> &[f64] {
        &self.native
    }

    pub(crate) fn stationarity(
        &self,
        view: &crate::qp::ipm_solver::outcome::ProblemView,
        r: &crate::problem::SolverResult,
    ) -> f64 {
        crate::qp::ipm_solver::kkt::stationarity_given_qx(
            view,
            &self.dd,
            &r.dual_solution,
            &r.bound_duals,
        )
    }
}

pub(super) fn factor_settings(
    opts: &crate::SolverOptions,
) -> (usize, Option<std::time::Instant>, otspot_num::SolveContext) {
    (
        opts.ipm.effective_max_l_nnz(),
        opts.deadline,
        opts.kkt_context(),
    )
}

// Optional refinements may decline a correction if their workspace does not fit.
fn lsq_factor(mat: CscMatrix, opts: &crate::SolverOptions) -> Option<ScopedLdl> {
    let (cap, deadline, ctx) = factor_settings(opts);
    ScopedLdl::factorize(&mat, cap, deadline, &ctx).ok()?
}

fn factor_kkt(
    mat: &CscMatrix,
    perm: &[usize],
    opts: &crate::SolverOptions,
    dd_ldl: bool,
) -> Result<KktFactor, KktError> {
    let (max_l_nnz, deadline, ctx) = factor_settings(opts);
    let cfg = KktConfig { dd_ldl, max_l_nnz };
    factorize_kkt_with_cached_perm_par_with_context(mat, perm, deadline, &cfg, faer::Par::Seq, &ctx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projected_qp_postsolve_skips_unaffordable_correction_without_leaking() {
        // x = 2 projects to x = 1 for x <= 1.
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.], 1, 1).unwrap();
        let p = crate::qp::QpProblem::new_all_le(a.clone(), vec![0.], a, vec![1.], vec![(0., 3.)])
            .unwrap();
        for limit in [0, 1 << 20] {
            let root = otspot_num::SolveContext::root(
                otspot_num::ScopeBudget::new().with_memory_limit_bytes(limit),
            );
            let opts = crate::SolverOptions::default().with_context(&root).unwrap();
            let mut candidate = crate::SolverResult {
                solution: vec![2.],
                ..Default::default()
            };
            crate::qp::refine_primal_lsq(&p, &mut candidate, &opts);
            if limit == 0 {
                assert_eq!(candidate.solution, vec![2.]);
            } else {
                assert!((candidate.solution[0] - 1.).abs() <= opts.ipm_eps());
                assert!(root.memory_peak_bytes() > 0);
            }
            assert_eq!(root.memory_used_bytes(), 0);
        }
    }
}
