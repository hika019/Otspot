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

pub(super) fn factor_settings(
    opts: Option<&crate::SolverOptions>,
) -> (usize, Option<std::time::Instant>, otspot_num::SolveContext) {
    let default;
    let o = match opts {
        Some(o) => o,
        None => {
            default = crate::SolverOptions::default();
            &default
        }
    };
    (o.ipm.effective_max_l_nnz(), o.deadline, o.kkt_context())
}

// Optional refinements may decline a correction if their workspace does not fit.
fn lsq_factor(mat: CscMatrix, opts: Option<&crate::SolverOptions>) -> Option<ScopedLdl> {
    let (cap, deadline, ctx) = factor_settings(opts);
    ScopedLdl::factorize(&mat, cap, deadline, &ctx).ok()?
}

fn factor_kkt(mat: &CscMatrix, opts: Option<&crate::SolverOptions>) -> Result<KktFactor, KktError> {
    let (max_l_nnz, deadline, ctx) = factor_settings(opts);
    let perm = otspot_num::linalg::amd::amd_with_deadline(
        mat.nrows(),
        mat.col_ptr(),
        mat.row_ind(),
        deadline,
    );
    let cfg = KktConfig {
        dd_ldl: false,
        max_l_nnz,
    };
    factorize_kkt_with_cached_perm_par_with_context(
        mat,
        &perm,
        deadline,
        &cfg,
        faer::Par::Seq,
        &ctx,
    )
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
            crate::qp::refine_primal_lsq(&p, &mut candidate, Some(&opts));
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
