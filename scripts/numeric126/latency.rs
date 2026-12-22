static BASIS: std::sync::Mutex<Option<CscMatrix>> = std::sync::Mutex::new(None);
thread_local! {
    static TARGET: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    static FIRED: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
}

// 0 just before symbolic, 1..=m immediately after admission of a numeric column.
fn fire(ctx: &SolveContext, point: usize) {
    if TARGET.get() == point {
        let flag = ctx.external_cancel_flag().unwrap();
        FIRED.set(Some(Instant::now()));
        flag.store(true, std::sync::atomic::Ordering::Release);
    }
}

pub fn latency() {
    let basis = BASIS.lock().unwrap().take().unwrap();
    // A 3-D grid creates separator fill under COLAMD.
    let side = 13;
    let n = side * side * side;
    let (mut rows, mut cols, mut vals) = (vec![], vec![], vec![]);
    for j in 0..n {
        rows.push(j);
        cols.push(j);
        vals.push(7.);
        for step in [1, side, side * side] {
            if j / step % side != 0 {
                rows.extend([j - step, j]);
                cols.extend([j, j - step]);
                vals.extend([-1., -1.]);
            }
        }
    }
    let grid = CscMatrix::from_triplets(&rows, &cols, &vals, n, n).unwrap();
    for (name, a) in [("pilot4", &basis), ("grid", &grid)] {
        let m = a.nrows();
        let idx: Vec<_> = (0..m).collect();
        let plain = LuFactorization::factorize_timed(a, &idx, None).unwrap();
        let timed =
            LuFactorization::factorize_with_context(a, &idx, &SolveContext::default()).unwrap();
        let mut x: Vec<_> = (0..m).map(|j| (j % 13) as f64 - 6.).collect();
        let mut y = x.clone();
        solve_ftran(&plain, &mut x);
        solve_ftran(&timed, &mut y);
        assert!(x
            .iter()
            .zip(y)
            .all(|(v, w)| v.is_finite() && v.to_bits() == w.to_bits()));
        println!("BASIS {name} {m} {}", a.nnz());
        for workers in [1, 2] {
            let gate = std::sync::Barrier::new(workers);
            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(|| {
                        for i in 0..9 {
                            for col in [0, 1 + (m - 1) * i / 8] {
                                let ctx = SolveContext::root_with_cancel(
                                    ScopeBudget::new(),
                                    Some(std::sync::Arc::new(false.into())),
                                );
                                TARGET.set(col);
                                gate.wait();
                                let result = LuFactorization::factorize_with_context(a, &idx, &ctx);
                                let ns = FIRED.take().unwrap().elapsed().as_nanos();
                                assert!(matches!(result, Err(SolverError::DeadlineExceeded)));
                                assert_eq!(ctx.stop_reason(), Some(StopReason::Cancelled));
                                assert_eq!(ctx.memory_used_bytes(), 0);
                                println!("STOP {name} {workers} {col} {ns}");
                            }
                        }
                    });
                }
            });
        }
    }
}
