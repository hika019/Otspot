//! CBF cone-domain tokens shared by the `VAR` and `CON` sections.

use super::token_stream::TokenStream;
use super::CbfError;

/// Minimum dimension of a (non-rotated) second-order cone `Q`
/// (CBF spec Appendix A.1: `n >= 1`; `Q^1` degenerates to `t >= 0`).
const SOC_MIN_DIM: usize = 1;
/// Minimum dimension of a rotated second-order cone `QR`
/// (CBF spec Appendix A.1: `n >= 2`; the `w` part may be empty).
const ROTATED_SOC_MIN_DIM: usize = 2;

/// The cone assigned to a contiguous block of variables or constraint rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ConeKind {
    /// `F`: unrestricted.
    Free,
    /// `L+`: nonnegative orthant.
    Lpos,
    /// `L-`: nonpositive orthant.
    Lneg,
    /// `L=`: fixed at zero.
    Lzero,
    /// `Q`: standard second-order cone.
    Soc,
    /// `QR`: rotated second-order cone.
    SocRotated,
    Exp,
    Psd(usize),
}

/// A contiguous block of `size` variables/rows assigned to `kind`.
#[derive(Debug, Clone, Copy)]
pub(super) struct ConeBlock {
    pub(super) kind: ConeKind,
    pub(super) size: usize,
}

fn parse_cone_token(tok: &str, size: usize) -> Result<ConeKind, CbfError> {
    match tok {
        "F" => Ok(ConeKind::Free),
        "L+" => Ok(ConeKind::Lpos),
        "L-" => Ok(ConeKind::Lneg),
        "L=" => Ok(ConeKind::Lzero),
        "EXP" if size == 3 => Ok(ConeKind::Exp),
        "EXP" => Err(CbfError::ParseError("EXP must have size 3".into())),
        "Q" => {
            if size < SOC_MIN_DIM {
                return Err(CbfError::ParseError(format!(
                    "Q cone size {size} < {SOC_MIN_DIM}"
                )));
            }
            Ok(ConeKind::Soc)
        }
        "QR" => {
            if size < ROTATED_SOC_MIN_DIM {
                return Err(CbfError::ParseError(format!(
                    "QR cone size {size} < {ROTATED_SOC_MIN_DIM}"
                )));
            }
            Ok(ConeKind::SocRotated)
        }
        other => Err(CbfError::Unsupported(format!(
            "cone type '{other}' is not supported (only F, L+, L-, L=, Q, QR, EXP)"
        ))),
    }
}

/// Reads a `VAR`/`CON`-style header: `<total> <num_blocks>` followed by
/// `<num_blocks>` lines of `<cone_token> <block_size>`.
pub(super) fn read_cone_blocks(ts: &mut TokenStream) -> Result<(usize, Vec<ConeBlock>), CbfError> {
    let total = ts.read_usize()?;
    let total = crate::size_limits::check_declared_size(
        total,
        crate::size_limits::MAX_DECLARED_DIMENSION,
        "VAR/CON total",
    )
    .map_err(CbfError::ParseError)?;
    let num_blocks = ts.read_usize()?;
    // A block can never usefully outnumber the variables/rows it partitions
    // (every block spans `size >= 0` of `total`), so the same dimension cap
    // applies here too. Not required for correctness -- `try_reserve_exact`
    // below already turns an unsatisfiable `num_blocks` into `Err`, and the
    // per-block loop is gated on real tokens so a small file cannot drive it
    // far regardless -- but it keeps this call site's failure mode
    // (immediate, cheap `Err`) symmetric with `total`'s guard above instead
    // of relying on a different mechanism.
    let num_blocks = crate::size_limits::check_declared_size(
        num_blocks,
        crate::size_limits::MAX_DECLARED_DIMENSION,
        "cone num_blocks",
    )
    .map_err(CbfError::ParseError)?;
    let mut blocks = Vec::new();
    blocks.try_reserve_exact(num_blocks).map_err(|e| {
        CbfError::ParseError(format!("cannot allocate {num_blocks} cone blocks: {e}"))
    })?;
    let mut sum = 0usize;
    for _ in 0..num_blocks {
        let tok = ts.read_string()?;
        let size = ts.read_usize()?;
        let kind = parse_cone_token(&tok, size)?;
        if size > total {
            return Err(CbfError::ParseError(format!(
                "cone block size {size} exceeds declared total {total}"
            )));
        }
        sum = sum.checked_add(size).ok_or_else(|| {
            CbfError::ParseError(format!(
                "cone block sizes overflow usize (declared total {total})"
            ))
        })?;
        if sum > total {
            return Err(CbfError::ParseError(format!(
                "cone block sizes exceed declared total {total}"
            )));
        }
        blocks.push(ConeBlock { kind, size });
    }
    if sum != total {
        return Err(CbfError::ParseError(format!(
            "cone block sizes sum to {sum}, expected {total}"
        )));
    }
    Ok((total, blocks))
}
