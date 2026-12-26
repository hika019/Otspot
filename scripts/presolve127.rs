// Append to mip/presolve.rs in an isolated source copy. nextest runs this
// test alone in its process so that the global work counters are exclusive.
#[test]
fn propagation127() {
    // Disjoint binary chains a=b=c=d. A branch on any member fixes exactly
    // its own component. The untouched components still admit either bit.
    const BLOCKS: usize = 256;
    const N: usize = BLOCKS * 4;
    const M: usize = BLOCKS * 3;
    let mask = [true; N];
    let b = [0.; M];
    let types = [ConstraintType::Eq; M];
    let base = [(0., 1.); N];
    for reverse in [false, true] {
        let mut r = Vec::new();
        let mut c = Vec::new();
        let mut a = Vec::new();
        for i in 0..M {
            let j = i + i / 3;
            r.extend([if reverse { M - 1 - i } else { i }; 2]);
            c.extend([j, j + 1]);
            a.extend([1., -1.]);
        }
        let matrix = CscMatrix::from_triplets(&r, &c, &a, M, N).unwrap();
        reset_mip_presolve_work_counters();
        let rows = LinearRows::build(N, &matrix, M);
        for dense in [false, true] {
            for seeded in [false, true] {
                let mut examined = 0;
                let mut visited = 0;
                let runs = if dense { 1 } else { BLOCKS };
                for block in 0..runs {
                    let mut input = base;
                    let mut expected = base;
                    let mut seed = Vec::new();
                    for k in 0..BLOCKS {
                        if dense || k == block {
                            let j = 4 * k + k % 4;
                            let bit = (k % 2) as f64;
                            input[j] = (bit, bit);
                            expected[4 * k..4 * k + 4].fill((bit, bit));
                            seed.push(j);
                        }
                    }
                    let run = |control| {
                        tighten_bounds_at_node_diff(
                            &rows,
                            &b,
                            &types,
                            &input,
                            seeded.then_some(seed.as_slice()),
                            &mask,
                            control,
                        )
                    };
                    let flag = test_arm_cancel_after_rows(2);
                    let interrupted = run(SolveControl {
                        deadline: None,
                        cancel: Some(&flag),
                    });
                    assert_eq!(interrupted.err(), Some(NodePropStop::Interrupted));
                    assert_eq!(test_node_rows_examined(), 2);
                    let before = mip_presolve_work_snapshot();
                    assert_eq!(run(SolveControl::default()).unwrap(), expected);
                    let after = mip_presolve_work_snapshot();
                    examined += after.node_prop_rows_examined - before.node_prop_rows_examined;
                    visited += after.node_prop_visited_nnz - before.node_prop_visited_nnz;
                }
                assert_eq!(visited, 2 * examined);
                if seeded && !dense {
                    assert!(examined < (runs * M) as u64);
                } else {
                    assert!(examined >= (runs * M) as u64);
                }
                println!("WORK reverse={reverse} dense={dense} seeded={seeded} runs={runs} rows={examined} nnz={visited}");
            }
        }
        let total = mip_presolve_work_snapshot();
        assert_eq!(total.build_rows_calls, 1);
        assert_eq!(total.incidence_builds, 1);
        assert_eq!(total.build_rows_scanned_nnz, matrix.nnz() as u64);
    }
}
