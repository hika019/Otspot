//! Row-local variable numbering for the global relaxation and its certificates.
use super::GQuadConstraint;
use std::borrow::Cow;

#[derive(Clone, Debug)]
pub(crate) struct CompactRow {
    /// Strictly increasing local-to-original variable map, including linear-only terms.
    pub(crate) vars: Vec<usize>,
    pub(crate) local: GQuadConstraint,
}

pub(crate) trait QuadRow {
    fn local(&self) -> &GQuadConstraint;
    fn vars(&self) -> Option<&[usize]>;

    fn global(&self, j: usize) -> usize {
        self.vars().map_or(j, |vars| vars[j])
    }

    fn project<'a>(&self, x: &'a [f64]) -> Cow<'a, [f64]> {
        match self.vars() {
            Some(vars) => Cow::Owned(vars.iter().map(|&j| x[j]).collect()),
            None => Cow::Borrowed(x),
        }
    }
}

impl QuadRow for GQuadConstraint {
    fn local(&self) -> &GQuadConstraint {
        self
    }

    fn vars(&self) -> Option<&[usize]> {
        None
    }
}

impl QuadRow for CompactRow {
    fn local(&self) -> &GQuadConstraint {
        &self.local
    }

    fn vars(&self) -> Option<&[usize]> {
        Some(&self.vars)
    }
}
