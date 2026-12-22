//! Sparse fraction-free elimination. Columns n+i carry the coefficient of
//! original row i. Pivots are never deleted; only candidates get discarded.
use super::{
    budget::Budget,
    dyadic::Dyadic,
    pairs::{self, Rows},
};

#[cfg(test)]
thread_local! {
    pub(super) static CANCEL_AFTER_PROOF: std::cell::RefCell<Option<std::sync::Arc<super::AtomicBool>>> = const { std::cell::RefCell::new(None) };
}

type Entry = (usize, Dyadic);

fn combine(left: &[Entry], right: &[Entry], budget: &mut Budget<'_>) -> Option<Option<Vec<Entry>>> {
    let (u, v) = (right[0].1, left[0].1.neg());
    let mut out = budget.vector(left.len().checked_add(right.len())?)?;
    let (mut i, mut j) = (1, 1);
    while i < left.len() || j < right.len() {
        budget.tick()?;
        let l = left.get(i).map_or(usize::MAX, |x| x.0);
        let r = right.get(j).map_or(usize::MAX, |x| x.0);
        let col = l.min(r);
        let a = if col == l {
            i += 1;
            left[i - 1].1
        } else {
            Dyadic::ZERO
        };
        let b = if col == r {
            j += 1;
            right[j - 1].1
        } else {
            Dyadic::ZERO
        };
        let Some(x) = a.mul(u).and_then(|x| x.add(b.mul(v)?)) else {
            return Some(None);
        };
        if x != Dyadic::ZERO {
            if r < l {
                budget.fill = budget.fill.checked_sub(1)?
            }
            out.push((col, x));
        }
    }
    Some(Some(out))
}

// Recompute the column sums and RHS from the original pairs. An exact
// nonzero RHS with zero coefficients proves inconsistency for either sign:
// every negative weight can use the opposite inequality divided by its scale.
fn verify(
    rows: &Rows<'_>,
    witness: &[Entry],
    candidate: usize,
    residual: &mut [Dyadic],
    budget: &mut Budget<'_>,
) -> Option<Option<bool>> {
    let mut rhs = Dyadic::ZERO;
    let mut present = false;
    let mut nonzero = 0usize;
    let mut exact = true;
    for &(k, w) in witness {
        budget.tick()?;
        let i = k - residual.len();
        present |= i == candidate && w != Dyadic::ZERO;
        let add = |x: Dyadic, a: f64| x.add(w.mul(Dyadic::from_finite(a))?);
        if let Some(b) = add(rhs, rows.rhs[i]) {
            rhs = b;
        } else {
            exact = false;
        }
        for &(j, a) in rows.get(i) {
            budget.tick()?;
            let old = residual[j];
            if let Some(sum) = add(old, a) {
                nonzero -= usize::from(old != Dyadic::ZERO);
                nonzero += usize::from(sum != Dyadic::ZERO);
                residual[j] = sum;
            } else {
                exact = false
            }
        }
    }
    if nonzero != 0 {
        for &(k, _) in witness {
            for &(j, _) in rows.get(k - residual.len()) {
                budget.tick()?;
                residual[j] = Dyadic::ZERO;
            }
        }
    }
    Some((present && exact && nonzero == 0).then_some(rhs == Dyadic::ZERO))
}

pub(super) fn reduce(
    p: pairs::Input<'_>,
    removed: &mut [bool],
    budget: &mut Budget<'_>,
) -> Option<bool> {
    let n = p.a.ncols();
    // More than n disjoint pairs are possible only above this boundary.
    if n == 0 || p.b.len() <= n.saturating_mul(2) {
        return Some(true);
    }
    let (rows, pairs) = pairs::detect(&p, removed, budget)?;
    if pairs.is_empty() {
        return Some(true);
    }
    let mut pivots: Vec<Vec<Entry>> = budget.filled(n, Vec::new())?;
    let mut residual = budget.filled(n, Dyadic::ZERO)?;
    let mut verified = budget.vector(pairs.len())?;
    'candidate: for (i, partner) in pairs {
        budget.tick()?;
        let mut row = budget.vector(rows.get(i).len().checked_add(1)?)?;
        for &(j, a) in rows.get(i) {
            budget.tick()?;
            row.push((j, Dyadic::from_finite(a)));
        }
        row.push((n.checked_add(i)?, Dyadic::ONE));
        while let Some(&(j, _)) = row.first() {
            budget.tick()?;
            if j >= n {
                break;
            }
            if pivots[j].is_empty() {
                pivots[j] = row;
                continue 'candidate;
            }
            let Some(next) = combine(&row, &pivots[j], budget)? else {
                continue 'candidate;
            };
            row = next;
        }
        match verify(&rows, &row, i, &mut residual, budget)? {
            Some(true) => {
                verified.push((i, partner));
                #[cfg(test)]
                CANCEL_AFTER_PROOF.with(|trigger| {
                    if let Some(flag) = trigger.take() {
                        flag.store(true, std::sync::atomic::Ordering::Release);
                    }
                });
            }
            Some(false) => return Some(false),
            None => (),
        }
    }
    budget.tick()?;
    for (i, partner) in verified {
        removed[i] = true;
        removed[partner] = true;
    }
    Some(true)
}
