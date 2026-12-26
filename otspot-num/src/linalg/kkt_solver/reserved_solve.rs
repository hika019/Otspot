use super::{CscMatrix, Instant, KktConfig, KktError, KktFactor};
use crate::linalg::ldl::{self, LdlError};
use crate::linalg::verification::{check, csc_bytes, reserve};
use crate::{MemoryLease, SolveContext};
use std::mem::size_of_val;
type Plan = std::sync::Arc<faer::sparse::linalg::cholesky::SymbolicCholesky<usize>>;

/// Like [`super::factorize_kkt_pre_permuted_cached_par_with_context`], reserving one
/// direct solve for sequential IPM probes and Newton steps.
pub fn factorize_kkt_with_reserved_solve(
    pre_permuted_k: &CscMatrix,
    unpermuted_k: &CscMatrix,
    perm: &[usize],
    deadline: Option<Instant>,
    cfg: &KktConfig,
    cached_symbolic: Option<Plan>,
    par: faer::Par,
    ctx: &SolveContext,
) -> Result<KktFactor, KktError> {
    select(
        unpermuted_k,
        Some(pre_permuted_k),
        perm,
        deadline,
        cfg,
        cached_symbolic,
        par,
        Some(ctx),
        true,
    )
}

pub(super) fn ldl_error(e: LdlError) -> KktError {
    match e {
        LdlError::WouldExceedBudget { .. } => KktError::WouldExceedMemory,
        LdlError::DeadlineExceeded => KktError::DeadlineExceeded,
        LdlError::SingularOrIndefinite => KktError::SingularOrIndefinite,
    }
}

fn permuted(
    k: &CscMatrix,
    perm: &[usize],
    ctx: Option<&SolveContext>,
) -> Result<(Option<MemoryLease>, CscMatrix), KktError> {
    let retained = csc_bytes(k).ok_or(KktError::WouldExceedMemory)?;
    let mut lease = None;
    if let Some(ctx) = ctx {
        let bytes = retained
            .checked_add(size_of_val(perm))
            .and_then(|b| {
                b.checked_add(
                    k.values()
                        .len()
                        .checked_mul(size_of::<(usize, usize, f64)>())?,
                )
            })
            .ok_or(KktError::WouldExceedMemory)?;
        lease = reserve(Some(ctx), bytes)?;
    }
    let (cols, rows, vals) =
        crate::linalg::amd::permute_sym_upper(k.nrows, k.col_ptr(), k.row_ind(), k.values(), perm);
    if let Some(lease) = &mut lease {
        lease.shrink(retained);
    }
    Ok((
        lease,
        CscMatrix::from_raw_parts(k.nrows, k.ncols, cols, rows, vals),
    ))
}

pub(super) fn select(
    k: &CscMatrix,
    pre: Option<&CscMatrix>,
    perm: &[usize],
    deadline: Option<Instant>,
    cfg: &KktConfig,
    plan: Option<Plan>,
    par: faer::Par,
    ctx: Option<&SolveContext>,
    prepay: bool,
) -> Result<KktFactor, KktError> {
    check(deadline, ctx)?;
    if k.nrows() != k.ncols()
        || perm.len() != k.nrows()
        || pre.is_some_and(|v| v.nrows() != k.nrows() || v.ncols() != k.ncols())
    {
        return Err(KktError::SingularOrIndefinite);
    }
    let direct = (|| {
        let mut factor = {
            let (_lease, owned);
            let matrix = if let Some(mat) = pre {
                mat
            } else {
                (_lease, owned) = permuted(k, perm, ctx)?;
                &owned
            };
            let f = ldl::pre_permuted_attempt(
                matrix,
                perm,
                deadline,
                Some(cfg.max_l_nnz),
                plan,
                par,
                ctx,
                !cfg.dd_ldl,
            )
            .map_err(ldl_error)?
            .ok_or(KktError::WouldExceedMemory)?;
            if cfg.dd_ldl {
                drop(f);
                check(deadline, ctx)?;
                KktFactor::DirectDd(crate::linalg::ldl_dd::factorize_pre_permuted_dd(
                    matrix, perm, deadline, ctx,
                )?)
            } else {
                KktFactor::Direct(f)
            }
        };
        check(deadline, ctx)?;
        match &mut factor {
            KktFactor::Direct(f) => f.attach_verification(k, ctx)?,
            KktFactor::DirectDd(f) => f.attach_verification(k, ctx)?,
        }
        if prepay {
            factor.reserve_solve_workspace()?;
        }
        Ok(factor)
    })();
    check(deadline, ctx)?;
    direct
}
