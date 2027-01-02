use super::*;

fn linked_cliques() -> CscMatrix {
    // Two cliques joined through a noncontiguous subset of the second.
    // Strict diagonal dominance gives an SPD oracle.
    let n = 453;
    let mut rows = vec![];
    let mut cols = vec![];
    let mut vals = vec![];
    for j in 0..n {
        for i in 0..=j {
            if i < 211 && j >= 211 && j % 3 == 0 {
                continue;
            }
            rows.push(i);
            cols.push(j);
            vals.push(if i == j { n as f64 } else { 1.0 });
        }
    }
    CscMatrix::from_triplets(&rows, &cols, &vals, n, n).unwrap()
}

#[test]
fn scoped_ldl_checks_clock_during_supernodal_work() {
    #[derive(Debug)]
    struct Tick(Instant, AtomicU64);
    impl crate::Clock for Tick {
        fn now(&self) -> Instant {
            self.0 + Duration::from_millis(self.1.fetch_add(1, Ordering::Relaxed))
        }
    }
    let clock = Arc::new(Tick(Instant::now(), AtomicU64::new(0)));
    let mat = linked_cliques();
    // Let scatter finish (one clock tick per column) before expiring.
    let context = SolveContext::root_with_clock(
        ScopeBudget::new().with_timeout(Duration::from_millis(mat.ncols() as u64 + 12)),
        clock,
        None,
    );
    let factor = ScopedLdl::factorize(&mat, usize::MAX, None, &context);
    assert!(matches!(factor, Err(LdlError::DeadlineExceeded)));
    assert_eq!(context.memory_used_bytes(), 0);
}

#[test]
fn scoped_ldl_solves_across_panels_and_sparse_supernodes() {
    let mat = linked_cliques();
    let context = SolveContext::default();
    let mut factor = ScopedLdl::factorize(&mat, usize::MAX, None, &context)
        .unwrap()
        .unwrap();
    let n = mat.ncols;
    let x: Vec<_> = (0..n).map(|i| (i % 11) as f64 - 5.0).collect();
    let mut rhs = vec![0.; n];
    for j in 0..n {
        for k in mat.col_ptr[j]..mat.col_ptr[j + 1] {
            let i = mat.row_ind[k];
            rhs[i] += mat.values[k] * x[j];
            if i != j {
                rhs[j] += mat.values[k] * x[i];
            }
        }
    }
    let mut sol = vec![0.; n];
    factor.solve(&rhs, &mut sol).unwrap();
    for (s, expected) in sol.iter().zip(x) {
        assert!((s - expected).abs() < 1e-10);
    }
    assert!(is_q_psd_by_cholesky(&mat));
    let mut nonconvex = mat;
    let k = nonconvex.col_ptr[n - 1];
    nonconvex.values[k] = 2.0 * n as f64;
    assert!(!is_q_psd_by_cholesky(&nonconvex));
}

#[test]
fn interrupted_psd_probe_cannot_claim_negative_curvature() {
    use std::cell::Cell;
    let q = linked_cliques();
    let ticks = Cell::new(0);
    let probe = is_q_psd_by_cholesky_with_stop(&q, || {
        ticks.set(ticks.get() + 1);
        ticks.get() > q.ncols() + 10
    });
    assert_eq!(probe, None);
}

#[test]
fn psd_shortcuts_recheck_stop_before_reporting() {
    use std::cell::Cell;
    for value in [0.0, -1.0] {
        let q = CscMatrix::from_triplets(&[0], &[0], &[value], 1, 1).unwrap();
        let entered = Cell::new(false);
        assert_eq!(
            is_q_psd_by_cholesky_with_stop(&q, || entered.replace(true)),
            None
        );
    }
}

#[test]
fn psd_probe_avoids_dense_fill_from_a_star_center() {
    let n = 512;
    let mut rows = vec![0];
    let mut cols = vec![0];
    let mut vals = vec![n as f64];
    for j in 1..n {
        rows.extend([0, j]);
        cols.extend([j, j]);
        vals.extend([1., 1.]);
    }
    let mut q = CscMatrix::from_triplets(&rows, &cols, &vals, n, n).unwrap();
    // Eliminating the leaves gives an identity block and scalar q00 - (n - 1).
    // The leaves stay independent, so there is no structural fill.
    let (_, symbolic) = psd_plan(q.clone(), &|| false).unwrap();
    assert_eq!(symbolic.len_val(), 2 * n - 1);
    for (offset, expected) in [(1., true), (0., true), (-1., false)] {
        q.values[0] = (n - 1) as f64 + offset;
        assert_eq!(is_q_psd_by_cholesky(&q), expected);
    }
}
