use super::{
    factorize_kkt_pre_permuted_cached_par_with_context, iterative_fallback, CscMatrix, Instant,
    KktConfig, KktError, KktFactor,
};

/// Like [`factorize_kkt_pre_permuted_cached_par_with_context`], but reserve one
/// direct solve before returning the factor. IPM health probes and Newton steps
/// can then share that space even if another worker consumes the remaining budget.
pub fn factorize_kkt_with_reserved_solve(
    pre_permuted_k: &CscMatrix,
    unpermuted_k: &CscMatrix,
    perm: &[usize],
    deadline: Option<Instant>,
    cfg: &KktConfig,
    n_top: Option<usize>,
    cached_symbolic: Option<
        std::sync::Arc<faer::sparse::linalg::cholesky::SymbolicCholesky<usize>>,
    >,
    par: faer::Par,
    ctx: &crate::SolveContext,
) -> Result<KktFactor, KktError> {
    let factor = factorize_kkt_pre_permuted_cached_par_with_context(
        pre_permuted_k,
        unpermuted_k,
        perm,
        deadline,
        cfg,
        n_top,
        cached_symbolic,
        par,
        ctx,
    )?;
    reserve_or_fallback(factor, unpermuted_k, n_top, cfg, deadline, ctx)
}

pub(super) fn reserve_or_fallback(
    mut factor: KktFactor,
    unpermuted_k: &CscMatrix,
    n_top: Option<usize>,
    cfg: &KktConfig,
    deadline: Option<Instant>,
    ctx: &crate::SolveContext,
) -> Result<KktFactor, KktError> {
    match factor.reserve_solve_workspace() {
        Ok(()) => {}
        Err(KktError::WouldExceedMemory) => {
            drop(factor);
            crate::linalg::ldl::check_ldl_stop(deadline, Some(ctx))
                .map_err(|_| KktError::DeadlineExceeded)?;
            factor = iterative_fallback(unpermuted_k, n_top, cfg);
        }
        Err(err) => return Err(err),
    }
    crate::linalg::ldl::check_ldl_stop(deadline, Some(ctx))
        .map_err(|_| KktError::DeadlineExceeded)?;
    Ok(factor)
}
