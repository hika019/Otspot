//! Per-pass index over the active coefficients. Rounded ratios only select
//! candidates. A collision can miss a reduction but cannot justify one.

use crate::problem::ConstraintType;
use std::cmp::Ordering;
use std::collections::{hash_map::DefaultHasher, HashMap};
use std::hash::Hasher;
use std::ops::Range;

/// Poll at least once per 4 KiB of (index, coefficient) pairs.
const POLL_ENTRIES: usize = 4096 / size_of::<(usize, f64)>();

#[cfg(test)]
thread_local! {
    static SORTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PAIRS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static COMPARED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct Candidate {
    id: usize,
    entries: Range<usize>,
    key: u64,
}

#[derive(Default)]
pub(in crate::presolve) struct Index {
    data: Vec<(usize, f64)>,
    candidates: Vec<Candidate>,
}

impl Index {
    /// Append one active vector. Discard ambiguous duplicate coordinates.
    pub(in crate::presolve) fn push(
        &mut self,
        id: usize,
        entries: impl Iterator<Item = (usize, f64)>,
        removed: &[bool],
        sense: Option<ConstraintType>,
        stop: impl Fn() -> bool,
    ) -> bool {
        let start = self.data.len();
        let mut sorted = true;
        let mut prev = None;
        for (pos, (j, v)) in entries.enumerate() {
            if pos.is_multiple_of(POLL_ENTRIES) && stop() {
                return false;
            }
            if removed[j] || v == 0. {
                continue;
            }
            if !v.is_finite() {
                self.data.truncate(start);
                return true;
            }
            sorted &= prev.is_none_or(|k| k < j);
            prev = Some(j);
            self.data.push((j, v));
        }
        let range = start..self.data.len();
        let values = &mut self.data[range.clone()];
        if values.is_empty() {
            return true;
        }
        if !sorted {
            #[cfg(test)]
            SORTS.set(SORTS.get() + 1);
            values.sort_unstable_by_key(|v| v.0);
        }
        let mut hash = DefaultHasher::new();
        hash.write_u8(sense.map_or(u8::MAX, |s| s as u8));
        let pivot = values[0].1;
        hash.write_u8(pivot.is_sign_negative() as u8);
        for (pos, &(j, v)) in values.iter().enumerate() {
            if pos.is_multiple_of(POLL_ENTRIES) && stop() {
                return false;
            }
            if pos > 0 && values[pos - 1].0 == j {
                self.data.truncate(start);
                return true;
            }
            hash.write_usize(j);
            hash.write_u64((v / pivot).to_bits());
        }
        self.candidates.push(Candidate {
            id,
            entries: range,
            key: hash.finish(),
        });
        true
    }

    /// One live representative per key bounds comparisons by the number
    /// of candidates and verification work by the number of active entries.
    pub(in crate::presolve) fn visit<E>(
        &self,
        stop: impl Fn() -> bool,
        on_candidate: impl Fn(),
        mut choose: impl FnMut(usize, usize, f64, f64) -> Result<bool, E>,
    ) -> Result<(), E> {
        let mut leaders = HashMap::with_capacity(self.candidates.len());
        for current in &self.candidates {
            on_candidate();
            if stop() {
                break;
            }
            let leader = leaders.entry(current.key).or_insert(current);
            if leader.id == current.id {
                continue;
            }
            let left = &self.data[leader.entries.clone()];
            let right = &self.data[current.entries.clone()];
            #[cfg(test)]
            PAIRS.set(PAIRS.get() + 1);
            let a = left[0].1;
            let b = right[0].1;
            if left.len() != right.len() || a.is_sign_negative() != b.is_sign_negative() {
                continue;
            }
            let mut proportional = true;
            for (pos, (&(i, x), &(j, y))) in left.iter().zip(right).enumerate() {
                if pos.is_multiple_of(POLL_ENTRIES) && stop() {
                    return Ok(());
                }
                #[cfg(test)]
                COMPARED.set(COMPARED.get() + 1);
                if i != j || products(x, b, y, a) != Ordering::Equal {
                    proportional = false;
                    break;
                }
            }
            if proportional && choose(leader.id, current.id, a.abs(), b.abs())? {
                *leader = current;
            }
        }
        Ok(())
    }
}

/// Compare exact binary64 products. Rounding is monotone, so only rounded
/// ties (including overflow and underflow) need the 106-bit significands.
pub(in crate::presolve) fn products(a: f64, b: f64, c: f64, d: f64) -> Ordering {
    debug_assert!(a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite());
    let l = a * b;
    let r = c * d;
    if l != r {
        return if l < r {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    if (a == c && b == d) || (a == d && b == c) {
        return Ordering::Equal;
    }
    let left = product(a, b);
    let right = product(c, d);
    let order = left.cmp(&right);
    if left.0 < 0 && right.0 < 0 {
        order.reverse()
    } else {
        order
    }
}

/// Signed magnitude ordered by sign, exponent and left-aligned mantissa.
fn product(a: f64, b: f64) -> (i8, i32, u128) {
    if a == 0. || b == 0. {
        return (0, 0, 0);
    }
    let parts = |x: f64| {
        const HIDDEN: u64 = 1 << (f64::MANTISSA_DIGITS - 1);
        let bits = x.abs().to_bits();
        let e = (bits >> (f64::MANTISSA_DIGITS - 1)) as i32;
        let m = (bits & (HIDDEN - 1)) | if e == 0 { 0 } else { HIDDEN };
        (m as u128, e.max(1))
    };
    let (am, ae) = parts(a);
    let (bm, be) = parts(b);
    let m = am * bm;
    let shift = m.leading_zeros();
    let sign = if a.is_sign_negative() == b.is_sign_negative() {
        1
    } else {
        -1
    };
    (sign, ae + be - shift as i32, m << shift)
}

/// Returns whether to replace the earlier representative. Input vectors
/// have already been proven positively proportional. Never mix senses.
pub(in crate::presolve) fn row_choice(
    types: &[ConstraintType],
    rhs: &[f64],
    i: usize,
    k: usize,
    a: f64,
    b: f64,
) -> Result<Option<bool>, ()> {
    if types[i] != types[k] || !rhs[i].is_finite() || !rhs[k].is_finite() {
        return Ok(None);
    }
    let cmp = products(rhs[i], b, rhs[k], a);
    Ok(Some(match types[i] {
        ConstraintType::Eq if cmp != Ordering::Equal => return Err(()),
        ConstraintType::Eq => false,
        ConstraintType::Le => cmp == Ordering::Greater,
        ConstraintType::Ge => cmp == Ordering::Less,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn exact_product_order_resolves_rounding_and_exponent_extremes() {
        let n = 2f64.powi(27);
        let tiny = f64::from_bits(1);
        for (a, b, c, d) in [
            (n - 1., n + 1., n, n),
            (tiny, tiny, tiny, tiny * 2.),
            (f64::MAX, 2., f64::MAX, 3.),
            (0., 1., tiny, tiny),
        ] {
            assert_eq!(a * b, c * d);
            assert_eq!(products(a, b, c, d), Ordering::Less);
            assert_eq!(products(-a, b, -c, d), Ordering::Greater);
            assert_eq!(products(c, d, a, b), Ordering::Greater);
        }
        assert_eq!(products(tiny, 2., 2. * tiny, 1.), Ordering::Equal);
        assert_eq!(products(f64::MAX, 2., f64::MAX / 2., 4.), Ordering::Equal);
    }

    #[test]
    fn collision_forces_full_support_and_coefficient_verification() {
        let mut index = Index::default();
        let n = 2f64.powi(27);
        for (id, row) in [
            [(0, n), (1, n + 1.)],
            [(0, n - 1.), (1, n)],
            [(0, n), (2, n + 1.)],
            [(0, -n), (1, -n - 1.)],
            [(0, 2. * n), (1, 2. * (n + 1.))],
        ]
        .into_iter()
        .enumerate()
        {
            assert!(index.push(id, row.into_iter(), &[false; 3], None, || false));
            index.candidates[id].key = 0;
        }
        let mut matched = vec![];
        index
            .visit(
                || false,
                || {},
                |i, k, _, _| {
                    matched.push((i, k));
                    Ok::<_, ()>(false)
                },
            )
            .unwrap();
        assert_eq!(matched, [(0, 4)]);
    }

    #[test]
    fn same_support_and_star_rows_do_not_trigger_quadratic_pair_scans() {
        const N: usize = 1024;
        for same_support in [true, false] {
            SORTS.set(0);
            PAIRS.set(0);
            COMPARED.set(0);
            let mut idx = Index::default();
            let removed = vec![false; N + 1];
            for i in 0..N {
                let j = if same_support { 1 } else { i + 1 };
                let v = if same_support { (i + 1) as f64 } else { 1. };
                assert!(idx.push(i, [(j, v), (0, 1.)].into_iter(), &removed, None, || false));
            }
            idx.visit::<()>(|| false, || {}, |_, _, _, _| panic!("distinct rows"))
                .unwrap();
            assert_eq!(SORTS.get(), N);
            assert_eq!(PAIRS.get(), 0);
            assert_eq!(COMPARED.get(), 0);
            for c in &mut idx.candidates {
                c.key = 0;
            }
            idx.visit::<()>(|| false, || {}, |_, _, _, _| panic!("distinct rows"))
                .unwrap();
            assert_eq!(PAIRS.get(), N - 1);
            assert_eq!(COMPARED.get(), 2 * (N - 1));
        }
    }

    #[test]
    fn cancellation_inside_long_pair_skips_unverified_reduction() {
        let n = 4 * POLL_ENTRIES;
        let mut idx = Index::default();
        for i in 0..2 {
            assert!(idx.push(i, (0..n).map(|j| (j, 1.)), &vec![false; n], None, || false));
        }
        COMPARED.set(0);
        let calls = Cell::new(0);
        idx.visit::<()>(
            || COMPARED.get() >= POLL_ENTRIES,
            || calls.set(calls.get() + 1),
            |_, _, _, _| panic!("cancelled pair"),
        )
        .unwrap();
        assert_eq!(calls.get(), 2);
        assert_eq!(COMPARED.get(), POLL_ENTRIES);
    }
}
