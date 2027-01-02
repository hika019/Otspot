//! Lower CBF matrix domains to svec rows and columns after all scalar blocks.
use super::{
    cone::{ConeBlock, ConeKind},
    token_stream::TokenStream,
    CbfError,
};
use crate::size_limits::{check_declared_size, MAX_DECLARED_DIMENSION};

pub(super) struct Matrices {
    blocks: Vec<ConeBlock>,
    offsets: Vec<usize>,
    size: usize,
}
impl Matrices {
    pub(super) fn read(ts: &mut TokenStream) -> Result<Self, CbfError> {
        let mut blocks = Vec::new();
        let mut offsets = Vec::new();
        let mut size = 0usize;
        let count = ts.read_usize()?;
        check_declared_size(count, MAX_DECLARED_DIMENSION, "PSD count")
            .map_err(CbfError::ParseError)?;
        for _ in 0..count {
            let n = ts.read_usize()?;
            let dim = otspot_core::conic::ConeBlock::Psd(n)
                .dim()
                .ok_or_else(|| CbfError::ParseError("invalid PSD order".into()))?;
            offsets.push(size);
            size = check_declared_size(
                size.saturating_add(dim),
                MAX_DECLARED_DIMENSION,
                "PSD entries",
            )
            .map_err(CbfError::ParseError)?;
            blocks.push(ConeBlock {
                kind: ConeKind::Psd(n),
                size: dim,
            });
        }
        Ok(Self {
            blocks,
            offsets,
            size,
        })
    }
    pub(super) fn append(
        self,
        total: &mut usize,
        blocks: &mut Vec<ConeBlock>,
    ) -> Result<(), CbfError> {
        *total = check_declared_size(
            *total + self.size,
            MAX_DECLARED_DIMENSION,
            "expanded PSD dimension",
        )
        .map_err(CbfError::ParseError)?;
        blocks.extend(self.blocks);
        Ok(())
    }
    pub(super) fn read_block(&self, ts: &mut TokenStream) -> Result<usize, CbfError> {
        ts.read_index_0based(self.blocks.len(), "PSD block")
    }
    pub(super) fn entry(&self, ts: &mut TokenStream, k: usize) -> Result<(usize, f64), CbfError> {
        let ConeKind::Psd(n) = self.blocks[k].kind else {
            unreachable!()
        };
        let i = ts.read_index_0based(n, "PSD row")?;
        let j = ts.read_index_0based(i + 1, "lower triangular PSD column")?;
        let weight = if i == j { 1. } else { std::f64::consts::SQRT_2 };
        let coefficient = ts.read_f64()? * weight;
        if !coefficient.is_finite() {
            return Err(CbfError::ParseError("PSD coefficient overflow".into()));
        }
        Ok((self.offsets[k] + i * (i + 1) / 2 + j, coefficient))
    }
}
