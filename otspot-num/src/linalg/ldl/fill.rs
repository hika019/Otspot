//! Bound structural fill before asking faer for an uncached symbolic plan.
//! The plan and faer's own symbolic scratch are outside this reservation.

use super::{check_ldl_stop, CscMatrix, Instant, LdlError, SolveContext};
use crate::{ScopeBudget, StopReason};

/// Poll after a bounded number of operations, matching the conic ordering race.
const POLL_WORK: usize = 1 << 16;

fn triangular(n: usize) -> Option<usize> {
    if n.is_multiple_of(2) {
        (n / 2).checked_mul(n.checked_add(1)?)
    } else {
        n.checked_mul(n / 2 + 1)
    }
}

pub(super) fn fits(
    mat: &CscMatrix,
    perm_len: usize,
    max_l_nnz: Option<usize>,
    parent: &SolveContext,
    deadline: Option<Instant>,
) -> Result<bool, LdlError> {
    check_ldl_stop(deadline, Some(parent))?;
    let n = mat.nrows();
    let mut cap = max_l_nnz.unwrap_or(usize::MAX);
    if let Some(bytes) = parent.remaining_memory_bytes() {
        let Some(available) = perm_len
            .checked_mul(size_of::<usize>())
            .and_then(|p| bytes.checked_sub(p))
        else {
            return Ok(false);
        };
        cap = cap.min(available / size_of::<f64>());
    }
    if n > cap {
        return Ok(false);
    }
    if triangular(n).is_some_and(|dense| dense <= cap) {
        return Ok(true);
    }

    let Some(bytes) = std::alloc::Layout::array::<[usize; 2]>(n)
        .ok()
        .map(|layout| layout.size())
    else {
        return Ok(false);
    };
    let attempt = parent.child(ScopeBudget::new());
    let _lease = match attempt.try_reserve_memory(bytes) {
        Ok(lease) => lease,
        Err(StopReason::MemoryBudgetExceeded) => return Ok(false),
        Err(_) => return Err(LdlError::DeadlineExceeded),
    };
    check_ldl_stop(deadline, Some(parent))?;
    let mut tree = Vec::new();
    if tree.try_reserve_exact(n).is_err() {
        return Ok(false);
    }
    let mut work = POLL_WORK;
    let mut tick = || {
        work -= 1;
        if work == 0 {
            check_ldl_stop(deadline, Some(parent))?;
            work = POLL_WORK;
        }
        Ok::<_, LdlError>(())
    };
    // Each vertex stores its elimination parent and last visited column.
    // First reach from column j discovers one strict subdiagonal entry of L.
    let mut remaining = cap - n;
    for j in 0..n {
        tick()?;
        tree.push([usize::MAX, j]);
        for &row in &mat.row_ind()[mat.col_ptr()[j]..mat.col_ptr()[j + 1]] {
            tick()?;
            let mut i = row;
            while i < j && tree[i][1] != j {
                tick()?;
                if remaining == 0 {
                    return Ok(false);
                }
                remaining -= 1;
                let [next, mark] = &mut tree[i];
                *mark = j;
                if *next == usize::MAX {
                    *next = j;
                    break;
                }
                i = *next;
            }
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    // Explicit clique elimination, independent of the sparse tree walk.
    fn graph(mask: usize) -> (CscMatrix, usize) {
        const N: usize = 5;
        let mut edges = [[false; N]; N];
        let mut rows = Vec::new();
        let mut ptr = vec![0];
        let mut bit = 1;
        for j in 0..N {
            for i in 0..j {
                if mask & bit != 0 {
                    edges[i][j] = true;
                    rows.push(i);
                }
                bit <<= 1;
            }
            ptr.push(rows.len());
        }
        let mut total = N;
        for k in 0..N {
            for i in k + 1..N {
                if edges[k][i] {
                    total += 1;
                    for j in i + 1..N {
                        edges[i][j] |= edges[k][j];
                    }
                }
            }
        }
        // Structural zeros count and missing diagonals are implicit.
        let vals = vec![0.; rows.len()];
        (CscMatrix::from_raw_parts(N, N, ptr, rows, vals), total)
    }

    #[test]
    fn all_five_vertex_patterns_match_dense_elimination() {
        let ctx = SolveContext::default();
        for mask in 0..1 << 10 {
            let (mat, nnz) = graph(mask);
            assert!(fits(&mat, 5, Some(nnz), &ctx, None).unwrap(), "mask={mask}");
            assert!(
                !fits(&mat, 5, Some(nnz - 1), &ctx, None).unwrap(),
                "mask={mask}"
            );
            assert_eq!(ctx.memory_used_bytes(), 0);
        }
    }

    #[test]
    fn budget_counts_only_live_arrays_and_releases_the_walk() {
        // Eliminating the centre first fills the remaining four-node clique.
        let (mat, nnz) = graph(0b0001001011);
        assert_eq!(nnz, 15);
        let perm = 5 * size_of::<usize>();
        let bytes = perm + 15 * size_of::<f64>();
        let parent = SolveContext::root(ScopeBudget::new().with_memory_limit_bytes(bytes));
        assert!(fits(&mat, 5, None, &parent, None).unwrap());
        assert_eq!(parent.memory_peak_bytes(), 0);
        let held = parent.try_reserve_memory(1).unwrap();
        let ctx = parent.child(ScopeBudget::new());
        assert!(!fits(&mat, 5, None, &ctx, None).unwrap());
        assert_eq!(ctx.memory_peak_bytes(), 2 * perm);
        assert_eq!(parent.memory_used_bytes(), 1);
        assert_eq!(ctx.stop_reason(), None);
        drop(held);
        assert!(fits(&mat, 5, None, &ctx, None).unwrap());
        assert_eq!(parent.memory_used_bytes(), 0);
        assert_eq!(parent.stop_reason(), None);
    }

    #[test]
    fn uncached_attempt_stops_at_the_entry_cap_before_numeric() {
        let (mat, _) = graph(0b0001001011);
        let ctx = SolveContext::default();
        let factor = super::super::pre_permuted_attempt(
            &mat,
            &[0, 1, 2, 3, 4],
            None,
            Some(14),
            None,
            faer::Par::Seq,
            Some(&ctx),
            false,
        )
        .unwrap();
        assert!(factor.is_none());
        assert_eq!(ctx.memory_peak_bytes(), 10 * size_of::<usize>());
        assert_eq!(ctx.memory_used_bytes(), 0);
        assert_eq!(ctx.stop_reason(), None);
    }

    #[test]
    fn cancellation_and_expiry_during_count_drop_workspace() {
        #[derive(Debug)]
        struct ExpireDuringWalk {
            start: Instant,
            ctx: std::sync::Weak<SolveContext>,
            reserved: std::sync::atomic::AtomicBool,
        }
        impl crate::Clock for ExpireDuringWalk {
            fn now(&self) -> Instant {
                if self
                    .ctx
                    .upgrade()
                    .is_some_and(|ctx| ctx.memory_peak_bytes() > 0)
                    && self
                        .reserved
                        .swap(true, std::sync::atomic::Ordering::Relaxed)
                {
                    self.start + Duration::from_secs(1)
                } else {
                    self.start
                }
            }
        }
        let ctx = Arc::new_cyclic(|weak| {
            SolveContext::root_with_clock(
                ScopeBudget::new().with_timeout(Duration::from_secs(1)),
                Arc::new(ExpireDuringWalk {
                    start: Instant::now(),
                    ctx: weak.clone(),
                    reserved: std::sync::atomic::AtomicBool::new(false),
                }),
                None,
            )
        });
        let n = POLL_WORK + 1;
        let mat = CscMatrix::new(n, n);
        assert!(matches!(
            fits(&mat, n, Some(n), &ctx, None),
            Err(LdlError::DeadlineExceeded)
        ));
        assert_eq!(ctx.memory_peak_bytes(), 2 * n * size_of::<usize>());
        assert_eq!(ctx.memory_used_bytes(), 0);
        let cancelled = SolveContext::default();
        cancelled.cancel();
        assert!(matches!(
            fits(&mat, n, Some(0), &cancelled, None),
            Err(LdlError::DeadlineExceeded)
        ));
        assert_eq!(cancelled.memory_peak_bytes(), 0);
    }

    #[test]
    fn impossible_sizes_and_diagonal_minimum_skip_the_walk() {
        assert_eq!(triangular(usize::MAX), None);
        let (mat, _) = graph(0);
        let root = SolveContext::root(
            ScopeBudget::new()
                .with_memory_limit_bytes(5 * (size_of::<usize>() + size_of::<f64>()) - 1),
        );
        assert!(!fits(&mat, usize::MAX, None, &root, None).unwrap());
        assert!(!fits(&mat, 5, None, &root, None).unwrap());
        assert_eq!(root.memory_peak_bytes(), 0);
        assert_eq!(root.stop_reason(), None);
    }
}
