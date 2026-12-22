//! #153 review (C): the production `--dump` path writes the iterate in the
//! FULL CBF-file coordinates — `F` (free) VAR slots carry `s = x_j`,
//! `z = 0`; `L=` slots carry `s = 0`, `z = -y`; `Q`/`QR` cone slots are in
//! the verifier's standard-rotated order — and the dump's own residual
//! self-check (`Gx + s = h`, `c + G^T z`, `s . z`) proves the mapping.
//! A layout regression (the E-period "missing F entries" defect class)
//! surfaces as a failed residual, never as a silently misaligned dump.

use otspot_core::conic::{solve_socp, ConicOptions};
use otspot_core::problem::SolveStatus;
use otspot_io::cbf::dump::{write_dump, DumpRequest};
use otspot_io::cbf::{parse_cbf_str, CbfProblem};

/// min x0  s.t.  x0, x1 >= 0 (VAR L+), x2 free (VAR F);
/// CON (file order, CBF convention `a x + b` in the cone):  x0 + x2 + 3 = 0
/// (L=),  x1 + 1 >= 0 (L+),  (x1, x0, x2) in Q,  2*x1*2 >= 0 (QR).
/// Optimum: x0 = 0, x2 = -3, x1 = 3 (Q head >= |tail|), objective 0.
const CBF: &str = "\
VER
1
OBJSENSE
MIN
VAR
3 2
L+ 2
F 1
CON
7 4
L= 1
L+ 1
Q 3
QR 2
OBJACOORD
1
0 1
ACOORD
7
0 0 1
0 2 1
1 1 1
2 1 1
3 0 1
4 2 1
5 1 1
BCOORD
7
0 3
1 1
2 0
3 0
4 0
5 0
6 2
";

#[test]
fn full_layout_dump_covers_free_and_eq_slots_with_independent_residuals() {
    let cbf = parse_cbf_str(CBF).expect("synthetic CBF must parse");
    let CbfProblem::Socp { ref problem, .. } = cbf else {
        panic!("expected an SOCP")
    };
    let res = solve_socp(problem, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "status {:?}", res.status);

    let map = cbf.dump_map().expect("SOCP carries a dump map");
    // VAR slots (2 L+ + 1 F) then CON slots (1 + 1 + 3 + 2): 10 total.
    assert_eq!(map.len(), 10, "slot count = n_var + n_con rows");
    // File-layout sources: slot 2 is the free variable, slot 3 the `L=` row.
    use otspot_io::cbf::dump::{SlotKind, SlotValue};
    assert_eq!(map.slots[2].kind, SlotKind::Free);
    assert_eq!(map.slots[2].s, SlotValue::X(2));
    assert_eq!(map.slots[2].z, SlotValue::Zero);
    assert_eq!(map.slots[3].kind, SlotKind::Lzero);
    assert_eq!(map.slots[3].s, SlotValue::Zero);
    assert_eq!(map.slots[3].z, SlotValue::NegY(0));

    let dir = std::env::temp_dir().join(format!(
        "otspot-cbf-dump-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let req = DumpRequest {
        c: &problem.c,
        x: &res.x,
        y: &res.y,
        z: &res.z,
        s: &res.s,
        objective: res.objective,
        status: "Optimal",
        iterations: res.iterations as u64,
        map,
    };
    let r = write_dump(&dir, &req).expect("dump write");
    // The self-check residuals are computed by the writer from the MAP and
    // the raw data: a mis-mapped slot (wrong orthant index, missing F pad,
    // forgotten z = -y flip) blows them up to O(problem scale).
    assert!(r.primal <= 1e-9, "file-layout primal residual {}", r.primal);
    assert!(r.dual <= 1e-9, "file-layout dual residual {}", r.dual);
    assert!(r.comp <= 1e-9, "file-layout complementarity {}", r.comp);

    let txt = std::fs::read_to_string(dir.join("dump.txt.unscaled")).unwrap();
    let blocks: Vec<&str> = txt.trim().lines().collect();
    // header + 4 (tag,values) pairs.
    assert_eq!(blocks.len(), 9);
    for (i, want) in [(1, "@@ x"), (3, "@@ y"), (5, "@@ s"), (7, "@@ z")] {
        assert_eq!(blocks[i], want);
    }
    assert_eq!(blocks[6].split_whitespace().count(), 10, "s full layout");
    assert_eq!(blocks[8].split_whitespace().count(), 10, "z full layout");
    // F slot (index 2 of s is x_2 = 3; of z is exactly 0).
    let s_vals: Vec<f64> = blocks[6]
        .split_whitespace()
        .map(|v| v.parse::<f64>().expect("dump value"))
        .collect();
    let z_vals: Vec<f64> = blocks[8]
        .split_whitespace()
        .map(|v| v.parse::<f64>().expect("dump value"))
        .collect();
    assert!((s_vals[2] + 3.0).abs() <= 1e-6, "free VAR s = x_j");
    assert_eq!(z_vals[2], 0.0, "free VAR z = 0");
    assert_eq!(s_vals[3], 0.0, "L= slot s = 0");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `min x0` s.t. `x0 = 1` (`x0 >= 0` domain). The unique KKT point has
/// equality multiplier `y = -1` (stationarity `c + A^T y = 0`), unlike the
/// fixture above whose `L=` row carries `y = 0` and is therefore blind to
/// the equality-slot sign.
const CBF_ACTIVE_EQ: &str = "\
VER
1
OBJSENSE
MIN
VAR
1 1
L+ 1
CON
1 1
L= 1
OBJACOORD
1
0 1
ACOORD
1
0 0 1
BCOORD
1
0 -1
";

/// Sentinel (#153 review): the dump writer's dual self-check must re-derive
/// the solver stationarity `c + A^T y + G^T z`, which for the `L=` slot
/// means entering `z = -y` against the *negated* `A` row. Reverting that
/// flip reports `|2 a^T y| = 2` on this exact solve, so this test is
/// red without the fix (verified by reverting `write_dump`).
#[test]
fn dump_dual_residual_holds_with_active_equality_multiplier() {
    let cbf = parse_cbf_str(CBF_ACTIVE_EQ).expect("active-eq CBF must parse");
    let CbfProblem::Socp { ref problem, .. } = cbf else {
        panic!("expected an SOCP");
    };
    let res = solve_socp(problem, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "status {:?}", res.status);
    // The sentinel only exercises the y != 0 path if the solve really
    // carries the hand-derived multiplier y = -1.
    assert!(
        (res.y[0] + 1.0).abs() <= 1e-6,
        "equality multiplier y = {:?}, expected -1",
        res.y[0]
    );

    let map = cbf.dump_map().expect("SOCP carries a dump map");
    assert_eq!(map.len(), 2, "slot count = n_var + n_con rows");
    let dir = std::env::temp_dir().join(format!(
        "otspot-cbf-dump-eq-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let req = DumpRequest {
        c: &problem.c,
        x: &res.x,
        y: &res.y,
        z: &res.z,
        s: &res.s,
        objective: res.objective,
        status: "Optimal",
        iterations: res.iterations as u64,
        map,
    };
    let r = write_dump(&dir, &req).expect("dump write");
    assert!(r.primal <= 1e-6, "file-layout primal residual {}", r.primal);
    assert!(r.dual <= 1e-6, "file-layout dual residual {}", r.dual);
    assert!(r.comp <= 1e-6, "file-layout complementarity {}", r.comp);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `min x0` s.t. `x0 <= 0` (`VAR L-`), `x0 + 1 >= 0` (`CON L+`).
/// Exact KKT solution: `x0 = -1`, nonnegative orthant slack for `L-` is
/// `-x0 = +1`, paired with solver row `G = +e_0, h = 0`.
const CBF_VAR_LNEG: &str = "\
VER
1
OBJSENSE
MIN
VAR
1 1
L- 1
CON
1 1
L+ 1
OBJACOORD
1
0 1
ACOORD
1
0 0 1
BCOORD
1
0 1
";

#[test]
fn dump_primal_residual_holds_for_var_lneg_slot() {
    let cbf = parse_cbf_str(CBF_VAR_LNEG).expect("L- CBF must parse");
    let CbfProblem::Socp { ref problem, .. } = cbf else {
        panic!("expected an SOCP");
    };
    let res = solve_socp(problem, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "status {:?}", res.status);
    assert!(
        (res.x[0] + 1.0).abs() <= 1e-6,
        "x0 = {:?}, expected -1",
        res.x[0]
    );

    let map = cbf.dump_map().expect("SOCP carries a dump map");
    use otspot_io::cbf::dump::{SlotKind, SlotValue};
    assert_eq!(map.slots[0].kind, SlotKind::Lneg);
    assert!(
        matches!(map.slots[0].s, SlotValue::Orth(_)),
        "VAR L- slack must come from solver orthant entry, got {:?}",
        map.slots[0].s
    );

    let dir = std::env::temp_dir().join(format!(
        "otspot-cbf-dump-lneg-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let req = DumpRequest {
        c: &problem.c,
        x: &res.x,
        y: &res.y,
        z: &res.z,
        s: &res.s,
        objective: res.objective,
        status: "Optimal",
        iterations: res.iterations as u64,
        map,
    };
    let r = write_dump(&dir, &req).expect("dump write");
    assert!(r.primal <= 1e-6, "file-layout primal residual {}", r.primal);
    assert!(r.dual <= 1e-6, "file-layout dual residual {}", r.dual);
    assert!(r.comp <= 1e-6, "file-layout complementarity {}", r.comp);
    let _ = std::fs::remove_dir_all(&dir);
}

fn dump_test_dir() -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "otspot-cbf-layout-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ))
}

#[test]
fn exhausted_solver_has_no_iterate_to_dump() {
    use otspot_core::conic::solve_socp_with_context;
    use otspot_num::{ScopeBudget, SolveContext};

    let cbf = parse_cbf_str(CBF).unwrap();
    let CbfProblem::Socp { ref problem, .. } = cbf else {
        panic!("expected SOCP")
    };
    let ctx = SolveContext::root(ScopeBudget::new().with_memory_limit_bytes(0));
    let res = solve_socp_with_context(problem, &ConicOptions::default(), &ctx);
    assert_eq!(res.status, SolveStatus::ResourceExhausted);
    assert!(res.x.is_empty() && res.y.is_empty() && res.z.is_empty() && res.s.is_empty());
    let dir = dump_test_dir();
    let req = DumpRequest {
        c: &problem.c,
        x: &res.x,
        y: &res.y,
        z: &res.z,
        s: &res.s,
        objective: res.objective,
        status: "ResourceExhausted",
        iterations: res.iterations as u64,
        map: cbf.dump_map().unwrap(),
    };
    assert_eq!(
        write_dump(&dir, &req).unwrap_err().kind(),
        std::io::ErrorKind::InvalidInput
    );
    assert!(!dir.exists());
}

#[test]
fn dump_rejects_inconsistent_dimensions_and_invalid_sources_before_writing() {
    use otspot_io::cbf::dump::SlotValue;
    let cbf = parse_cbf_str(CBF).unwrap();
    let map = cbf.dump_map().unwrap();
    let dir = dump_test_dir();
    let req = DumpRequest {
        c: &[1., 0., 0.],
        x: &[0.; 3],
        y: &[0.],
        z: &[0.; 8],
        s: &[0.; 8],
        objective: 0.,
        status: "MaxIterations",
        iterations: 1,
        map,
    };
    let reject = |bad: DumpRequest<'_>| {
        assert_eq!(
            write_dump(&dir, &bad).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        assert!(!dir.exists());
    };
    reject(DumpRequest { x: &[], ..req });
    reject(DumpRequest { c: &[], ..req });
    reject(DumpRequest { y: &[], ..req });
    reject(DumpRequest { z: &[], ..req });
    reject(DumpRequest { s: &[], ..req });
    reject(DumpRequest {
        s: &[0.; 9],
        z: &[0.; 9],
        ..req
    });
    let mut bad = map.clone();
    bad.slots[2].g_row.push((3, 1.));
    reject(DumpRequest { map: &bad, ..req });
    for src in [
        SlotValue::X(3),
        SlotValue::NegY(1),
        SlotValue::Orth(8),
        SlotValue::Soc(0),
    ] {
        let mut bad = map.clone();
        bad.slots[0].s = src;
        reject(DumpRequest { map: &bad, ..req });
    }
}

#[test]
fn empty_problem_can_dump_a_zero_dimensional_solution() {
    let dir = dump_test_dir();
    let req = DumpRequest {
        c: &[],
        x: &[],
        y: &[],
        z: &[],
        s: &[],
        objective: 0.,
        status: "Optimal",
        iterations: 0,
        map: &otspot_io::cbf::dump::CbfDump { slots: vec![] },
    };
    write_dump(&dir, &req).unwrap();
    assert!(std::fs::read_to_string(dir.join("dump.txt.unscaled"))
        .unwrap()
        .contains("nx=0 ny=0 nslots=0"));
    std::fs::remove_dir_all(dir).unwrap();
}
