//! Conversion budget and original-to-local column mapping for the global QCQP route.
use super::{qcqp_matrix_to_csc, ConstraintType, GQuadConstraint, QcqpConversionError, QpProblem};
use crate::conic::{CompactRow, GlobalProblem};
use crate::qp::QcqpMatrix;
use std::mem::size_of;

pub(super) type CompactProblem = GlobalProblem<CompactRow>;

pub(super) struct Expansion {
    pub retained: usize,
    pub peak: usize,
}

/// Retained local rows plus the largest single conversion scratch. A linear
/// nonzero contributes at most one column per half of a split equality.
/// This bounds row expansion, not the LP solver's subsequent basis fill.
fn sizes(src: &QpProblem) -> (u128, u128) {
    let index = size_of::<usize>() as u128;
    let scalar = size_of::<f64>() as u128;
    let per_var = index * 2 + scalar; // vars, col_ptr, q
    let triplet = size_of::<(usize, usize, f64)>() as u128;
    let mut retained = 0;
    let mut linear_terms = 0;
    for &k in src.a.row_ind() {
        if src
            .quadratic_constraints
            .get(k)
            .is_some_and(|q| q.nnz() > 0)
        {
            linear_terms += 1;
            retained += if src.constraint_types[k] == ConstraintType::Eq {
                2 * per_var
            } else {
                per_var
            };
        }
    }
    // A single row touches at most this many linear columns. Count their
    // temporary index storage even if they never appear in a quadratic term.
    let linear_width = linear_terms.min(src.num_vars) as u128;
    let mut scratch = 0;
    for (qc, sense) in src.quadratic_constraints.iter().zip(&src.constraint_types) {
        let nnz = qc.nnz() as u128;
        if nnz == 0 {
            continue;
        }
        let support = (2 * nnz).min(src.num_vars as u128);
        let copies = if *sense == ConstraintType::Eq { 2 } else { 1 };
        let csc = index + nnz * (index + scalar);
        retained += copies * (size_of::<CompactRow>() as u128 + support * per_var + csc);
        // Support before dedup, local COO, split triplet arrays and CSC merge.
        let endpoints = (linear_width + 2 * nnz) * index;
        scratch = scratch.max(endpoints + nnz * (2 * triplet + 2 * index + scalar));
    }
    (retained, retained + scratch)
}

pub(super) fn expansion(src: &QpProblem, budget: usize) -> Result<Expansion, QcqpConversionError> {
    src.validate()
        .map_err(|e| QcqpConversionError::Rejection(e.to_string()))?;
    let (retained, peak) = sizes(src);
    if peak > budget as u128 {
        return Err(QcqpConversionError::DenseBudgetExceeded(format!(
            "qcqp_route compact row expansion {peak} bytes exceeds the {budget}-byte solver memory budget"
        )));
    }
    Ok(Expansion {
        retained: retained as usize,
        peak: peak as usize,
    })
}

#[cfg(test)]
pub(super) fn compact_conversion_demand_bytes(src: &QpProblem) -> u128 {
    sizes(src).1
}

#[cfg(test)]
pub(super) fn build_compact_raw(src: &QpProblem) -> Result<CompactProblem, QcqpConversionError> {
    build_with_budget(
        src,
        otspot_num::linalg::kkt_solver::memory_budget_bytes() as u128,
    )
}

#[cfg(test)]
pub(super) fn build_with_budget(
    src: &QpProblem,
    budget: u128,
) -> Result<CompactProblem, QcqpConversionError> {
    expansion(src, usize::try_from(budget).unwrap_or(usize::MAX))?;
    super::build_rows(src, compact_row)
}

pub(super) fn compact_row(
    qc: &QcqpMatrix,
    cols: &[usize],
    vals: &[f64],
    rhs: f64,
    negate: bool,
) -> CompactRow {
    let mut vars = Vec::with_capacity(cols.len() + 2 * qc.nnz());
    vars.extend_from_slice(cols);
    for &(i, j, v) in &qc.triplets {
        if v != 0.0 {
            vars.extend([i, j]);
        }
    }
    vars.sort_unstable();
    vars.dedup();
    vars.shrink_to_fit();
    let local = |j| vars.binary_search(&j).expect("column included in support");
    // Preserve source order and both triangles through the same CSC merge
    // as the dense adapter. Negation happens after duplicate summation.
    let mut triplets = Vec::with_capacity(qc.nnz());
    for &(i, j, v) in &qc.triplets {
        if v != 0.0 {
            triplets.push((local(i), local(j), v));
        }
    }
    let matrix = QcqpMatrix {
        n: vars.len(),
        triplets,
    };
    let mut q = vec![0.0; vars.len()];
    for (&j, &v) in cols.iter().zip(vals) {
        q[local(j)] = if negate { -v } else { v };
    }
    let mut p = qcqp_matrix_to_csc(&matrix);
    if negate {
        for v in p.values_mut() {
            *v = -*v;
        }
    }
    let local = GQuadConstraint {
        p,
        q,
        r: if negate { rhs } else { -rhs },
    };
    CompactRow { vars, local }
}
