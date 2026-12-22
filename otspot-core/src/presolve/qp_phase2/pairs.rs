use super::{budget::Budget, dyadic::Dyadic, QpProblem};
use crate::problem::ConstraintType;
use otspot_num::sparse::CscMatrix;
use std::hash::{DefaultHasher, Hash, Hasher};

pub(super) struct Input<'a> {
    pub(super) a: &'a CscMatrix,
    pub(super) b: &'a [f64],
    pub(super) types: &'a [ConstraintType],
    pub(super) substituted: &'a [bool],
}

impl<'a> From<&'a QpProblem> for Input<'a> {
    fn from(p: &'a QpProblem) -> Self {
        Self {
            a: &p.a,
            b: &p.b,
            types: &p.constraint_types,
            substituted: &[],
        }
    }
}

#[derive(Default)]
struct Row {
    start: usize,
    end: usize,
    bucket: usize,
    next: Option<usize>,
}

pub(super) struct Rows<'a> {
    index: Vec<Row>,
    entries: Vec<(usize, f64)>,
    pub(super) rhs: &'a [f64],
}

impl<'a> Rows<'a> {
    fn read(p: &Input<'a>, removed: &[bool], budget: &mut Budget<'_>) -> Option<Self> {
        let m = p.b.len();
        let mut index: Vec<Row> = budget.vector(m)?;
        index.resize_with(m, Row::default);
        for &r in p.a.row_ind() {
            budget.tick()?;
            index[r].end += 1;
        }
        let mut total = 0;
        for row in &mut index {
            budget.tick()?;
            total += row.end;
            row.start = total;
            row.end = total;
        }
        let mut entries = budget.filled(total, (0, 0.))?;
        for j in (0..p.a.ncols()).rev() {
            #[cfg(test)]
            super::test_record_qr_row_examined();
            budget.tick()?;
            for k in p.a.col_ptr()[j]..p.a.col_ptr()[j + 1] {
                budget.tick()?;
                let r = p.a.row_ind()[k];
                let val = p.a.values()[k];
                if !val.is_finite() {
                    return None;
                }
                if !removed[r]
                    && !p.substituted.get(r).copied().unwrap_or(false)
                    && p.types[r] == ConstraintType::Le
                    && val != 0.
                {
                    index[r].start -= 1;
                    entries[index[r].start] = (j, val);
                }
            }
        }
        Some(Self {
            index,
            entries,
            rhs: p.b,
        })
    }

    pub(super) fn get(&self, i: usize) -> &[(usize, f64)] {
        &self.entries[self.index[i].start..self.index[i].end]
    }

    fn matching(&self, i: usize, j: usize, budget: &mut Budget<'_>) -> Option<bool> {
        let (left, right) = (self.get(i), self.get(j));
        if left.len() != right.len() {
            return Some(false);
        }
        let u = Dyadic::from_finite(left[0].1);
        let v = Dyadic::from_finite(right[0].1);
        let proportional = |a, b| matches!((Dyadic::from_finite(a).mul(v),Dyadic::from_finite(b).mul(u)),(Some(x),Some(y)) if x==y);
        if !proportional(self.rhs[i], self.rhs[j]) {
            return Some(false);
        }
        for (&(x, a), &(y, b)) in left.iter().zip(right) {
            budget.tick()?;
            if x != y || !proportional(a, b) {
                return Some(false);
            }
        }
        Some(true)
    }
}

pub(super) fn detect<'a>(
    p: &Input<'a>,
    removed: &[bool],
    budget: &mut Budget<'_>,
) -> Option<(Rows<'a>, Vec<(usize, usize)>)> {
    let mut rows = Rows::read(p, removed, budget)?;
    let m = p.b.len();
    let mut heads = budget.filled(m, [None::<usize>; 2])?;
    let mut pairs = budget.vector(m / 2)?;
    for i in 0..m {
        #[cfg(test)]
        super::test_record_qr_row_examined();
        budget.tick()?;
        let row = rows.get(i);
        if row.is_empty() {
            continue;
        }
        if !p.b[i].is_finite() {
            return None;
        }
        // Ratios only select candidates. Sign-separated lists avoid scanning
        // previously paired rows, including large repeated duplicate blocks.
        let mut hash = DefaultHasher::new();
        let lead = row[0].1;
        for &(j, a) in row {
            budget.tick()?;
            j.hash(&mut hash);
            (a / lead).to_bits().hash(&mut hash);
        }
        if p.b[i] != 0. {
            (p.b[i] / lead).to_bits().hash(&mut hash);
        }
        rows.index[i].bucket = hash.finish() as usize % m;
    }
    for i in 0..m {
        #[cfg(test)]
        super::test_record_qr_row_examined();
        budget.tick()?;
        let Some(&(_, lead)) = rows.get(i).first() else {
            continue;
        };
        let sign = usize::from(lead < 0.);
        let bucket = &mut heads[rows.index[i].bucket];
        let mut prev: Option<usize> = None;
        let mut candidate = bucket[1 - sign];
        while let Some(j) = candidate {
            budget.tick()?;
            let next = rows.index[j].next;
            if rows.matching(i, j, budget)? {
                if let Some(k) = prev {
                    rows.index[k].next = next;
                } else {
                    bucket[1 - sign] = next;
                }
                pairs.push((j, i));
                break;
            }
            prev = Some(j);
            candidate = next;
        }
        if candidate.is_none() {
            rows.index[i].next = bucket[sign];
            bucket[sign] = Some(i);
        }
    }
    Some((rows, pairs))
}
