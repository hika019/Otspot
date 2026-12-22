use super::super::{
    driver::build_reduced_result_for_test, substitution::eliminate_variable_via_eq_row,
};
use super::*;
use otspot_num::sparse::CscMatrix;

fn check_dense(st: &PresolveState, dense: &[Vec<f64>]) {
    for (i, row) in dense.iter().enumerate() {
        if st.removed_rows[i] {
            continue;
        }
        let want: Vec<_> = row
            .iter()
            .copied()
            .enumerate()
            .filter(|&(j, x)| !st.removed_cols[j] && x != 0.)
            .collect();
        assert_eq!(st.active_row_entries(i), want, "row {i}");
        for (j, &value) in row.iter().enumerate() {
            if !st.removed_cols[j] {
                assert_eq!(st.coeff(i, j), value);
            }
        }
    }
    for j in 0..st.bounds.len() {
        if st.removed_cols[j] {
            continue;
        }
        let want: Vec<_> = dense
            .iter()
            .enumerate()
            .filter_map(|(i, r)| (!st.removed_rows[i] && r[j] != 0.).then_some((i, r[j])))
            .collect();
        assert_eq!(st.active_col_entries(j), want, "column {j}");
    }
}

#[test]
fn dual_views_match_dense_updates_and_removals() {
    const M: usize = 11;
    const N: usize = 13;
    let p = LpProblem::new(vec![0.; N], CscMatrix::new(M, N), vec![0.; M]).unwrap();
    for mut seed in [1_u64, 107, 391] {
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        let mut st = PresolveState::from_problem(&p);
        let mut dense = vec![vec![0.; N]; M];
        for _ in 0..1024 {
            let (i, j) = (next() % M, next() % N);
            let change = match next() % 5 {
                0 => -dense[i][j],
                1 => f64::from_bits(1),
                _ => (next() % 11) as f64 - 5.,
            };
            st.add_to_entry(i, j, change);
            dense[i][j] += change;
            st.removed_cols[next() % N] = next().is_multiple_of(5);
            st.removed_rows[next() % M] = next().is_multiple_of(5);
            check_dense(&st, &dense);
        }
    }
}

#[test]
fn nonzero_roundoff_reaches_both_indices_and_the_reduced_csc() {
    let p = LpProblem::new(vec![0., 0.], CscMatrix::new(1, 2), vec![1.]).unwrap();
    let mut st = PresolveState::from_problem(&p);
    st.add_to_entry(0, 1, 1f64.next_up());
    st.add_to_entry(0, 1, -1.);
    st.add_to_entry(0, 0, f64::from_bits(1));
    let exact = [f64::from_bits(1), f64::EPSILON];
    check_dense(&st, &[exact.to_vec()]);
    let out = build_reduced_result_for_test(&p, st, 2, 1, false).unwrap();
    assert_eq!(out.reduced_problem.a.values(), exact);
}

#[test]
fn rebuild_keeps_subnormal_raw_input_and_duplicate_sum() {
    let tiny = f64::from_bits(1);
    let a = CscMatrix::from_raw_parts(1, 2, vec![0, 1, 2], vec![0, 0], vec![tiny, 1.]);
    let p = LpProblem::new(vec![0.; 2], a, vec![1.]).unwrap();
    let mut st = PresolveState::from_problem(&p);
    st.col_entries[1] = vec![(0, 1f64.next_up()), (0, -1.)];
    let out = build_reduced_result_for_test(&p, st, 2, 1, false).unwrap();
    assert_eq!(out.reduced_problem.a.values(), [tiny, f64::EPSILON]);
}

#[test]
fn hub_elimination_reuses_the_column_snapshot_and_preserves_recovery() {
    const M: usize = 1025;
    let rows: Vec<_> = (0..M).chain([0]).collect();
    let cols: Vec<_> = std::iter::repeat_n(0, M).chain([1]).collect();
    let a = CscMatrix::from_triplets(&rows, &cols, &vec![1.; M + 1], M, 2).unwrap();
    let mut p = LpProblem::new(vec![2., 3.], a, vec![4.; M]).unwrap();
    p.constraint_types[0] = ConstraintType::Eq;
    let mut st = PresolveState::from_problem(&p);
    let storage = st.col_entries[0].as_ptr();
    eliminate_variable_via_eq_row(&mut st, 0, 0).unwrap();
    assert_eq!(st.c, [0., 1.]);
    assert_eq!(st.obj_offset, 8.);
    for i in 1..M {
        assert_eq!(st.active_row_entries(i), [(1, -1.)]);
        assert_eq!(st.b[i], 0.);
    }
    let PostsolveStep::LinearSubstitution {
        others,
        col_orig_entries,
        pivot,
        rhs,
        c_orig,
        ..
    } = &st.postsolve_stack[0]
    else {
        panic!()
    };
    assert_eq!((*pivot, *rhs, *c_orig), (1., 4., 2.));
    assert_eq!(others, &[(1, 1.)]);
    assert_eq!(col_orig_entries.len(), M - 1);
    assert_eq!(col_orig_entries.as_ptr(), storage);
    for (k, &pair) in col_orig_entries.iter().enumerate() {
        assert_eq!(pair, (k + 1, 1.));
    }
}

#[test]
fn initial_workspace_reserves_degrees_without_per_vector_slack() {
    const N: usize = 257;
    let idx: Vec<_> = (0..N).collect();
    let a = CscMatrix::from_triplets(&vec![0; N], &idx, &vec![1.; N], 1, N).unwrap();
    let p = LpProblem::new(vec![0.; N], a, vec![0.]).unwrap();
    let st = PresolveState::from_problem(&p);
    for v in st.row_entries.iter().chain(&st.col_entries) {
        assert_eq!(v.capacity(), v.len());
    }
}

#[test]
fn seeded_pivot_sequences_agree_with_dense_elimination_and_inverse_history() {
    const N: usize = 12;
    const PIVOTS: usize = 6;
    for mut seed in [19u64, 751, 5801] {
        let mut sample = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 5) as f64 - 2.
        };
        let mut dense = vec![vec![0.; N]; N];
        for (i, row) in dense.iter_mut().enumerate() {
            if i < PIVOTS {
                // Unit lower-triangular pivot block keeps every operation integral.
                for v in &mut row[..i] {
                    *v = sample();
                }
                row[i] = 1.;
                row[PIVOTS + i] = sample();
            } else {
                for x in row {
                    *x = sample();
                }
            }
        }
        let mut x: Vec<_> = (0..N).map(|_| sample()).collect();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(v, w)| v * w).sum::<f64>();
        let mut rhs: Vec<_> = dense.iter().map(|row| dot(row, &x)).collect();
        let mut costs: Vec<_> = (0..N).map(|_| sample()).collect();
        let mut p = LpProblem::new(costs.clone(), CscMatrix::new(N, N), rhs.clone()).unwrap();
        p.constraint_types.fill(ConstraintType::Eq);
        let mut st = PresolveState::from_problem(&p);
        for (i, row) in dense.iter().enumerate() {
            for (j, &value) in row.iter().enumerate().rev() {
                st.add_to_entry(i, j, value);
            }
        }
        let mut offset = 0.;
        for k in 0..PIVOTS {
            let pivot = dense[k].clone();
            for i in k + 1..N {
                let coeff = dense[i][k];
                for (v, &w) in dense[i].iter_mut().zip(&pivot) {
                    *v -= coeff * w;
                }
                rhs[i] -= coeff * rhs[k];
            }
            let cost = costs[k];
            for (v, &w) in costs.iter_mut().zip(&pivot) {
                *v -= cost * w;
            }
            offset += cost * rhs[k];
            eliminate_variable_via_eq_row(&mut st, k, k).unwrap();
            check_dense(&st, &dense);
            assert_eq!(st.b, rhs);
            assert_eq!(st.c, costs);
            assert_eq!(st.obj_offset, offset);
        }
        let expected = x.clone();
        x[..PIVOTS].fill(f64::NAN);
        for step in st.postsolve_stack.iter().rev() {
            let PostsolveStep::LinearSubstitution {
                orig_col,
                pivot,
                rhs,
                others,
                ..
            } = step
            else {
                panic!()
            };
            x[*orig_col] = (rhs - others.iter().map(|&(j, a)| a * x[j]).sum::<f64>()) / pivot;
        }
        assert_eq!(x, expected);
        assert_eq!(dot(&x, &p.c), offset + dot(&x, &st.c));
    }
}

#[test]
fn ambiguous_duplicate_sum_rolls_back_the_entire_rebuild() {
    let a = CscMatrix::from_triplets(&[0], &[0], &[7.], 1, 1).unwrap();
    let p = LpProblem::new(vec![0.], a, vec![1.]).unwrap();
    let mut st = PresolveState::from_problem(&p);
    st.postsolve_stack.push(PostsolveStep::BoundsTightened);
    st.col_entries[0] = vec![(0, 2f64.powi(53)), (0, 1.)];
    let out = build_reduced_result_for_test(&p, st, 1, 1, false).unwrap();
    assert!(out.postsolve_stack.is_empty());
    assert_eq!(out.reduced_problem.a.values(), [7.]);
}
