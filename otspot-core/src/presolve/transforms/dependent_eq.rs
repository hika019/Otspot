//! Step 12: retain an equality unless elimination against retained rows
//! reduces every coefficient and the RHS to exact zero in binary64.

use super::state::{PostsolveStep, PresolveState, PresolveStatus};
use crate::presolve::transforms_dominance::proportional::products;
use crate::problem::ConstraintType;

/// Keep the existing sparse work limit of 8 times the original support,
/// capped at 4096 touched columns per candidate.
const DEP_EQ_MAX_WORK_FACTOR: usize = 8;
const DEP_EQ_ABS_WORK_CAP: usize = 4096;

pub(super) fn work_over_budget(touched_nnz: usize, orig_nnz: usize) -> bool {
    touched_nnz
        > orig_nnz
            .saturating_mul(DEP_EQ_MAX_WORK_FACTOR)
            .min(DEP_EQ_ABS_WORK_CAP)
}

fn exact_divide(value: f64, pivot: f64) -> Option<f64> {
    let quotient = value / pivot;
    (quotient.is_finite() && products(quotient, pivot, value, 1.).is_eq()).then_some(quotient)
}

fn eliminate(value: f64, ratio: f64, basis: f64) -> Option<f64> {
    let product = ratio * basis;
    if !product.is_finite() || !products(ratio, basis, product, 1.).is_eq() {
        return None;
    }
    let difference = twofloat::TwoFloat::new_add(value, -product);
    (difference.is_valid() && difference.lo() == 0.).then_some(difference.hi())
}

struct BasisRow {
    entries: Vec<(usize, f64)>,
    rhs: f64,
}

enum Verdict {
    Dependent,
    Independent(usize, BasisRow),
}

/// Reset only touched coordinates between candidates. Aborted reductions
/// never register a pivot, so the next generation can start independently.
struct ElimTracker {
    w: Vec<f64>,
    stamp: Vec<usize>,
    touched: Vec<usize>,
    generation: usize,
}

impl ElimTracker {
    fn new(n: usize) -> Self {
        Self {
            w: vec![0.; n],
            stamp: vec![0; n],
            touched: Vec::new(),
            generation: 0,
        }
    }

    #[inline]
    fn touch(&mut self, col: usize) {
        if self.stamp[col] != self.generation {
            self.stamp[col] = self.generation;
            self.w[col] = 0.;
            self.touched.push(col);
        }
    }

    fn reduce(
        &mut self,
        entries: &[(usize, f64)],
        mut rhs: f64,
        pivot_at: &[usize],
        basis: &[BasisRow],
    ) -> Option<Verdict> {
        self.generation += 1;
        self.touched.clear();
        if !rhs.is_finite() {
            return None;
        }
        for &(col, val) in entries {
            if !val.is_finite() || self.stamp[col] == self.generation {
                return None;
            }
            self.touch(col);
            self.w[col] = val;
        }

        // Each pivot is exactly one and its row excludes all earlier pivots.
        // Any pivot reintroduced by an update is therefore strictly later.
        loop {
            let mut eliminated = false;
            let mut k = 0;
            while k < self.touched.len() {
                let col = self.touched[k];
                k += 1;
                let slot = pivot_at[col];
                let ratio = self.w[col];
                if slot == usize::MAX || ratio == 0. {
                    continue;
                }
                eliminated = true;
                let row = &basis[slot];
                for &(j, a) in &row.entries {
                    self.touch(j);
                    if work_over_budget(self.touched.len(), entries.len()) {
                        return None;
                    }
                    self.w[j] = eliminate(self.w[j], ratio, a)?;
                }
                debug_assert_eq!(self.w[col], 0.);
                rhs = eliminate(rhs, ratio, row.rhs)?;
            }
            if !eliminated {
                break;
            }
        }
        let mut pivot_col = usize::MAX;
        for &col in &self.touched {
            let v = self.w[col].abs();
            if v > 0. && (pivot_col == usize::MAX || v > self.w[pivot_col].abs()) {
                pivot_col = col;
            }
        }
        if pivot_col == usize::MAX {
            return (rhs == 0.).then_some(Verdict::Dependent);
        }
        let pivot = self.w[pivot_col];
        let rhs = exact_divide(rhs, pivot)?;
        let mut norm = Vec::with_capacity(self.touched.len());
        for &col in &self.touched {
            let value = self.w[col];
            if value != 0. {
                norm.push((col, exact_divide(value, pivot)?));
            }
        }
        Some(Verdict::Independent(
            pivot_col,
            BasisRow { entries: norm, rhs },
        ))
    }
}

pub(super) fn step12_dependent_equations(
    st: &mut PresolveState,
    deadline: Option<std::time::Instant>,
) -> Result<(), PresolveStatus> {
    let mut candidates = Vec::new();
    for i in 0..st.b.len() {
        if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            return Ok(());
        }
        if st.removed_rows[i]
            || st.substituted_rows[i]
            || st.b_dd[i].lo() != 0.
            || st.constraint_types[i] != ConstraintType::Eq
        {
            continue;
        }
        let entries = st.active_row_entries(i);
        if !entries.is_empty() {
            candidates.push((i, entries));
        }
    }
    if candidates.len() < 2 {
        return Ok(());
    }
    candidates.sort_by_key(|(row, entries)| (entries.len(), *row));
    let n = st.bounds.len();
    let mut tracker = ElimTracker::new(n);
    let mut pivot_at = vec![usize::MAX; n];
    let mut basis = Vec::new();
    for (row, entries) in candidates {
        if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            return Ok(());
        }
        match tracker.reduce(&entries, st.b[row], &pivot_at, &basis) {
            Some(Verdict::Dependent) => {
                st.removed_rows[row] = true;
                st.postsolve_stack
                    .push(PostsolveStep::DependentEquation { orig_row: row });
            }
            Some(Verdict::Independent(pivot_col, basis_row)) => {
                pivot_at[pivot_col] = basis.len();
                basis.push(basis_row);
            }
            None => {}
        }
    }
    Ok(())
}
