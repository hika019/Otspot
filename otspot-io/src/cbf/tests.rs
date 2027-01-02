use super::*;
use otspot_core::conic::{solve_misocp, solve_socp, BbOptions, ConicOptions};
use otspot_core::problem::SolveStatus;

const TOL: f64 = 1e-6;

fn unwrap_socp(p: CbfProblem) -> otspot_core::conic::ConicProblem {
    match p {
        CbfProblem::Socp { problem, .. } => problem,
        CbfProblem::Misocp { .. } => panic!("expected Socp, got Misocp"),
    }
}

fn unwrap_misocp(p: CbfProblem) -> otspot_core::conic::MisocpProblem {
    match p {
        CbfProblem::Misocp { problem, .. } => problem,
        CbfProblem::Socp { .. } => panic!("expected Misocp, got Socp"),
    }
}

// ---------------------------------------------------------------------
// Cone-type correctness: parse -> solve_socp -> compare to hand optimum.
// ---------------------------------------------------------------------

#[test]
fn soc_cone_con_block_matches_hand_optimum() {
    // min x0 s.t. x1 = 1, (x0, x1) in Q  =>  x0* = 1.
    let cbf = "\
VER
3

OBJSENSE
MIN

VAR
2 1
F 2

CON
3 2
L= 1
Q 2

OBJACOORD
1
0 1.0

ACOORD
3
0 1 1.0
1 0 1.0
2 1 1.0

BCOORD
1
0 -1.0
";
    let problem = unwrap_socp(parse_cbf_str(cbf).unwrap());
    let res = solve_socp(&problem, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    assert!((res.objective - 1.0).abs() < TOL, "obj={}", res.objective);
    assert!((res.x[0] - 1.0).abs() < 1e-5);
    assert!((res.x[1] - 1.0).abs() < 1e-5);
}

#[test]
fn rotated_soc_var_block_matches_hand_optimum() {
    // (u, v, w) in QR, v = 1, w = 1, min u  =>  2*u*1 >= 1^2  =>  u* = 0.5.
    let cbf = "\
VER
3

OBJSENSE
MIN

VAR
3 1
QR 3

CON
2 1
L= 2

OBJACOORD
1
0 1.0

ACOORD
2
0 1 1.0
1 2 1.0

BCOORD
2
0 -1.0
1 -1.0
";
    let problem = unwrap_socp(parse_cbf_str(cbf).unwrap());
    let res = solve_socp(&problem, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    assert!((res.objective - 0.5).abs() < TOL, "obj={}", res.objective);
    assert!((res.x[1] - 1.0).abs() < 1e-5);
    assert!((res.x[2] - 1.0).abs() < 1e-5);
}

#[test]
fn q1_cone_accepted_var_and_con_matches_hand_optimum() {
    // CBF spec allows Q with n >= 1: Q^1 = {t : t >= 0}.
    // x0 in Q^1 (VAR side), x0 - 2 in Q^1 (CON side => x0 >= 2), min x0 => 2.
    let cbf = "\
VER
3

OBJSENSE
MIN

VAR
1 1
Q 1

CON
1 1
Q 1

OBJACOORD
1
0 1.0

ACOORD
1
0 0 1.0

BCOORD
1
0 -2.0
";
    let problem = unwrap_socp(parse_cbf_str(cbf).unwrap());
    assert_eq!(problem.cone.soc, vec![1, 1]);
    let res = solve_socp(&problem, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    assert!((res.objective - 2.0).abs() < TOL, "obj={}", res.objective);
    assert!((res.x[0] - 2.0).abs() < 1e-5);
}

#[test]
fn qr2_cone_accepted_matches_hand_optimum() {
    // CBF spec allows QR with n >= 2 (empty w): (u, v) in QR^2 <=> u, v >= 0.
    // u >= 3 (L+ CON row), min u + v  =>  u* = 3, v* = 0, obj* = 3.
    let cbf = "\
VER
3

OBJSENSE
MIN

VAR
2 1
QR 2

CON
1 1
L+ 1

OBJACOORD
2
0 1.0
1 1.0

ACOORD
1
0 0 1.0

BCOORD
1
0 -3.0
";
    let problem = unwrap_socp(parse_cbf_str(cbf).unwrap());
    assert_eq!(problem.cone.soc, vec![2]);
    let res = solve_socp(&problem, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    assert!((res.objective - 3.0).abs() < TOL, "obj={}", res.objective);
    assert!((res.x[0] - 3.0).abs() < 1e-5);
    assert!(res.x[1].abs() < 1e-5);
}

#[test]
fn rotated_soc_con_block_affine_rows_match_hand_optimum() {
    // CON-side QR with a non-identity affine map: (2*x0, 3*x1, x2) in QR,
    // x1 = 1, x2 = 2 (L= rows)  =>  2*(2*x0)*(3*x1) >= x2^2  =>  x0* = 1/3.
    let cbf = "\
VER
3

OBJSENSE
MIN

VAR
3 1
F 3

CON
5 2
L= 2
QR 3

OBJACOORD
1
0 1.0

ACOORD
5
0 1 1.0
1 2 1.0
2 0 2.0
3 1 3.0
4 2 1.0

BCOORD
2
0 -1.0
1 -2.0
";
    let problem = unwrap_socp(parse_cbf_str(cbf).unwrap());
    let res = solve_socp(&problem, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    let expected = 1.0 / 3.0;
    assert!(
        (res.objective - expected).abs() < TOL,
        "obj={}",
        res.objective
    );
    assert!((res.x[0] - expected).abs() < 1e-5);
    assert!((res.x[1] - 1.0).abs() < 1e-5);
    assert!((res.x[2] - 2.0).abs() < 1e-5);
}

#[test]
fn variable_domain_soc_matches_hand_optimum() {
    // (x0, x1) in Q directly (VAR-side cone), x1 = 1, min x0  =>  x0* = 1.
    let cbf = "\
VER
3

OBJSENSE
MIN

VAR
2 1
Q 2

CON
1 1
L= 1

OBJACOORD
1
0 1.0

ACOORD
1
0 1 1.0

BCOORD
1
0 -1.0
";
    let problem = unwrap_socp(parse_cbf_str(cbf).unwrap());
    let res = solve_socp(&problem, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    assert!((res.objective - 1.0).abs() < TOL, "obj={}", res.objective);
}

#[test]
fn l_minus_con_block_upper_bound() {
    // min -x0 s.t. x0 - 5 <= 0  =>  x0* = 5, obj* = -5.
    let cbf = "\
VER
3

OBJSENSE
MIN

VAR
1 1
F 1

CON
1 1
L- 1

OBJACOORD
1
0 -1.0

ACOORD
1
0 0 1.0

BCOORD
1
0 -5.0
";
    let problem = unwrap_socp(parse_cbf_str(cbf).unwrap());
    assert_eq!(problem.cone.l, 1);
    let res = solve_socp(&problem, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    assert!(
        (res.objective - (-5.0)).abs() < TOL,
        "obj={}",
        res.objective
    );
    assert!((res.x[0] - 5.0).abs() < 1e-5);
}

#[test]
fn l_minus_var_block_matches_hand_optimum() {
    // x0 in L- (x0 <= 0), x0 + 3 >= 0 (L+ CON row)  =>  min x0 => x0* = -3.
    let cbf = "\
VER
3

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
0 1.0

ACOORD
1
0 0 1.0

BCOORD
1
0 3.0
";
    let problem = unwrap_socp(parse_cbf_str(cbf).unwrap());
    let res = solve_socp(&problem, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    assert!(
        (res.objective - (-3.0)).abs() < TOL,
        "obj={}",
        res.objective
    );
}

#[test]
fn l_zero_var_block_fixes_variable_via_equality() {
    // x0 in L= (x0 == 0): must become an equality row, not a cone row.
    let cbf = "\
VER
3

OBJSENSE
MIN

VAR
1 1
L= 1

OBJACOORD
1
0 1.0
";
    let problem = unwrap_socp(parse_cbf_str(cbf).unwrap());
    assert_eq!(problem.p(), 1, "L= must produce one equality row");
    assert_eq!(problem.m(), 0, "L= must not produce a cone row");
    assert_eq!(problem.a.nnz(), 1);
    assert!((problem.b[0] - 0.0).abs() < 1e-12);

    let res = solve_socp(&problem, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    assert!(res.objective.abs() < TOL);
    assert!(res.x[0].abs() < 1e-6);
}

// ---------------------------------------------------------------------
// Objective sense / constant handling.
// ---------------------------------------------------------------------

#[test]
fn maximize_negates_objective_and_true_objective_recovers_value() {
    // max x0 + 10 s.t. x0 - 5 <= 0  =>  x0* = 5, true objective = 15.
    let cbf = "\
VER
3

OBJSENSE
MAX

VAR
1 1
F 1

CON
1 1
L- 1

OBJACOORD
1
0 1.0

OBJBCOORD
10.0

ACOORD
1
0 0 1.0

BCOORD
1
0 -5.0
";
    let meta = parse_cbf_str(cbf).unwrap();
    assert!(meta.maximize());
    assert!((meta.obj_offset() - 10.0).abs() < 1e-12);

    let problem = unwrap_socp(parse_cbf_str(cbf).unwrap());
    assert!((problem.c[0] - (-1.0)).abs() < 1e-12, "MAX must negate c");

    let res = solve_socp(&problem, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    let true_obj = meta.true_objective(res.objective);
    assert!((true_obj - 15.0).abs() < TOL, "true_obj={true_obj}");
}

// ---------------------------------------------------------------------
// INT section -> MisocpProblem.
// ---------------------------------------------------------------------

#[test]
fn int_section_builds_misocp_with_expected_integer_optimum() {
    // x0 integer, x0 >= 0 (L+), x0 <= 3.7 (L- CON row), min -x0 => x0* = 3.
    let cbf = "\
VER
3

OBJSENSE
MIN

VAR
1 1
L+ 1

INT
1
0

CON
1 1
L- 1

OBJACOORD
1
0 -1.0

ACOORD
1
0 0 1.0

BCOORD
1
0 -3.7
";
    let problem = unwrap_misocp(parse_cbf_str(cbf).unwrap());
    assert_eq!(problem.integers, vec![0]);
    assert_eq!(problem.int_lb[0], 0.0);
    assert!(
        (problem.int_ub[0] - 3.7).abs() < 1e-12,
        "ub must be tightened from the single-variable L- CON row, got {}",
        problem.int_ub[0]
    );

    let res = solve_misocp(&problem, &ConicOptions::default(), &BbOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    assert!(
        (res.objective - (-3.0)).abs() < TOL,
        "obj={}",
        res.objective
    );
    assert!((res.x[0] - 3.0).abs() < 1e-6);
}

#[test]
fn int_variable_with_no_finite_bound_is_unsupported_error() {
    // x0 integer, F domain (unbounded), no CON row bounds it at all.
    let cbf = "\
VER
3

OBJSENSE
MIN

VAR
1 1
F 1

INT
1
0

OBJACOORD
1
0 1.0
";
    match parse_cbf_str(cbf) {
        Err(CbfError::Unsupported(_)) => {}
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn int_variable_bound_tightened_by_multiple_single_var_rows() {
    // x0 integer, F domain; x0 >= 2 (L+ row) and x0 <= 9 (L- row) => bounds [2, 9].
    let cbf = "\
VER
3

OBJSENSE
MIN

VAR
1 1
F 1

INT
1
0

CON
2 2
L+ 1
L- 1

OBJACOORD
1
0 1.0

ACOORD
2
0 0 1.0
1 0 1.0

BCOORD
2
0 -2.0
1 -9.0
";
    let problem = unwrap_misocp(parse_cbf_str(cbf).unwrap());
    assert!(
        (problem.int_lb[0] - 2.0).abs() < 1e-12,
        "lb={}",
        problem.int_lb[0]
    );
    assert!(
        (problem.int_ub[0] - 9.0).abs() < 1e-12,
        "ub={}",
        problem.int_ub[0]
    );
}

#[test]
fn int_variable_bound_derived_from_negative_coefficient_rows() {
    // Negative-coefficient single-variable rows:
    //   -2*x0 + 10 >= 0 (L+, val<0)  =>  x0 <= 5
    //    3*x0 -  6 <= 0 (L-, val>0)  =>  x0 <= 2
    //      x0 -  1 >= 0 (L+, val>0)  =>  x0 >= 1
    // =>  bounds [1, 2]; min -x0 with x0 integer  =>  x0* = 2.
    let cbf = "\
VER
3

OBJSENSE
MIN

VAR
1 1
F 1

INT
1
0

CON
3 3
L+ 1
L- 1
L+ 1

OBJACOORD
1
0 -1.0

ACOORD
3
0 0 -2.0
1 0 3.0
2 0 1.0

BCOORD
3
0 10.0
1 -6.0
2 -1.0
";
    let problem = unwrap_misocp(parse_cbf_str(cbf).unwrap());
    assert!(
        (problem.int_lb[0] - 1.0).abs() < 1e-12,
        "lb={}",
        problem.int_lb[0]
    );
    assert!(
        (problem.int_ub[0] - 2.0).abs() < 1e-12,
        "ub must come from the tightest row (3*x0 <= 6), got {}",
        problem.int_ub[0]
    );

    let res = solve_misocp(&problem, &ConicOptions::default(), &BbOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    assert!(
        (res.objective - (-2.0)).abs() < TOL,
        "obj={}",
        res.objective
    );
    assert!((res.x[0] - 2.0).abs() < 1e-6);
}

// ---------------------------------------------------------------------
// Duplicate coordinates are a spec violation -> ParseError.
// ---------------------------------------------------------------------

#[test]
fn duplicate_objacoord_entry_is_error() {
    assert_parse_error_contains(
        "\
VER
3

OBJSENSE
MIN

VAR
1 1
F 1

OBJACOORD
2
0 2.0
0 3.0
",
        "OBJACOORD: duplicate entry for variable 0",
    );
}

#[test]
fn duplicate_acoord_entry_is_error() {
    assert_parse_error_contains(
        "\
VER
3

OBJSENSE
MIN

VAR
1 1
F 1

CON
1 1
L+ 1

ACOORD
2
0 0 2.0
0 0 3.0
",
        "ACOORD: duplicate entry at (row 0, var 0)",
    );
}

#[test]
fn duplicate_bcoord_entry_is_error() {
    assert_parse_error_contains(
        "\
VER
3

OBJSENSE
MIN

VAR
1 1
F 1

CON
1 1
L+ 1

BCOORD
2
0 2.0
0 3.0
",
        "BCOORD: duplicate entry for row 0",
    );
}

#[test]
fn duplicate_int_entry_is_error() {
    assert_parse_error_contains(
        "\
VER
3

OBJSENSE
MIN

VAR
2 1
F 2

INT
2
0
0

OBJACOORD
1
0 1.0
",
        "INT: duplicate entry for variable 0",
    );
}

#[test]
fn duplicate_objbcoord_section_is_error() {
    assert_parse_error_contains(
        "\
VER
3

OBJSENSE
MIN

VAR
1 1
F 1

OBJBCOORD
10.0

OBJBCOORD
20.0
",
        "duplicate OBJBCOORD",
    );
}

// ---------------------------------------------------------------------
// Duplicate top-level sections are a spec violation -> ParseError.
// ---------------------------------------------------------------------

#[test]
fn duplicate_ver_section_is_error() {
    assert_parse_error_contains(
        "\
VER
3

VER
3

OBJSENSE
MIN

VAR
1 1
F 1
",
        "duplicate VER section",
    );
}

#[test]
fn duplicate_objsense_section_is_error() {
    assert_parse_error_contains(
        "\
VER
3

OBJSENSE
MIN

OBJSENSE
MIN

VAR
1 1
F 1
",
        "duplicate OBJSENSE section",
    );
}

#[test]
fn duplicate_var_section_is_error() {
    assert_parse_error_contains(
        "\
VER
3

OBJSENSE
MIN

VAR
1 1
F 1

VAR
1 1
F 1
",
        "duplicate VAR section",
    );
}

#[test]
fn duplicate_con_section_is_error() {
    assert_parse_error_contains(
        "\
VER
3

OBJSENSE
MIN

VAR
1 1
F 1

CON
1 1
L+ 1

CON
1 1
L+ 1
",
        "duplicate CON section",
    );
}

// ---------------------------------------------------------------------
// Comments / blank lines.
// ---------------------------------------------------------------------

#[test]
fn comment_and_blank_lines_are_ignored() {
    let cbf = "\
# a full CBF file with comments and blank lines
VER
3

# variables
OBJSENSE
MIN

VAR
1 1
F 1
# end of var

OBJACOORD
1
0 1.0
";
    let problem = unwrap_socp(parse_cbf_str(cbf).unwrap());
    assert_eq!(problem.n(), 1);
    assert!((problem.c[0] - 1.0).abs() < 1e-12);
}

#[test]
fn change_keyword_is_treated_as_eof() {
    // The spec permits interpreting CHANGE as end-of-file; anything after it
    // (including tokens that would otherwise be parse errors) is ignored.
    let cbf = "\
VER
3

OBJSENSE
MIN

VAR
1 1
F 1

OBJACOORD
1
0 1.0

CHANGE

OBJACOORD
1
0 999.0
NOT_A_KEYWORD
";
    let problem = unwrap_socp(parse_cbf_str(cbf).unwrap());
    assert_eq!(problem.n(), 1);
    assert!(
        (problem.c[0] - 1.0).abs() < 1e-12,
        "content after CHANGE must be ignored, c[0]={}",
        problem.c[0]
    );
}

// ---------------------------------------------------------------------
// Error branches.
// ---------------------------------------------------------------------

/// Asserts that `cbf` fails with `CbfError::ParseError` whose message
/// contains `needle`, pinning down *why* the parse failed (not merely
/// that it failed) so a regression producing an unrelated parse error
/// still fails the test.
fn assert_parse_error_contains(cbf: &str, needle: &str) {
    match parse_cbf_str(cbf) {
        Err(CbfError::ParseError(msg)) => {
            assert!(
                msg.contains(needle),
                "ParseError message should mention {needle:?}, got {msg:?}"
            );
        }
        // `other` here never binds `Ok(CbfProblem)`: a declared-size sentinel
        // that accidentally regresses past its cap would build a `CbfProblem`
        // whose `Vec` fields are sized to the (huge) declared total, and
        // `{other:?}` on that would try to Debug-format hundreds of MB of
        // data instead of failing cleanly. `Err(other)` only ever wraps a
        // `String`/`io::Error`, so it stays cheap to print.
        Err(other) => panic!("expected ParseError, got a different Err variant: {other:?}"),
        Ok(_) => panic!(
            "expected ParseError (message should mention {needle:?}), but the input parsed \
             successfully -- the guard did not reject it"
        ),
    }
}

/// Asserts that `cbf` fails with `CbfError::Unsupported` whose message
/// contains `needle`, pinning down *why* the section/token is rejected.
fn assert_unsupported_contains(cbf: &str, needle: &str) {
    match parse_cbf_str(cbf) {
        Err(CbfError::Unsupported(msg)) => {
            assert!(
                msg.contains(needle),
                "Unsupported message should mention {needle:?}, got {msg:?}"
            );
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn cone_block_size_sum_overflow_is_error() {
    let result = parse_cbf_str(
        "\
VER
3

OBJSENSE
MIN

VAR
6 2
L+ 9223372036854775808
L+ 9223372036854775814
",
    );
    assert!(result.is_err(), "oversized cone block must return Err");
}

#[test]
fn huge_cone_size_allocation_is_error() {
    let result = parse_cbf_str(
        "\
VER
3

OBJSENSE
MIN

VAR
9223372036854775807 1
L+ 9223372036854775807
",
    );
    assert!(result.is_err(), "huge cone size must return Err");
}

#[test]
fn missing_ver_is_error() {
    assert_parse_error_contains(
        "\
OBJSENSE
MIN

VAR
1 1
F 1
",
        "missing VER section",
    );
}

#[test]
fn missing_objsense_is_error() {
    assert_parse_error_contains(
        "\
VER
3

VAR
1 1
F 1
",
        "missing OBJSENSE section",
    );
}

#[test]
fn missing_var_is_error() {
    assert_parse_error_contains(
        "\
VER
3

OBJSENSE
MIN
",
        "missing VAR section",
    );
}

#[test]
fn bad_objsense_token_is_error() {
    assert_parse_error_contains(
        "\
VER
3

OBJSENSE
FOO

VAR
1 1
F 1
",
        "OBJSENSE: expected MIN or MAX, got 'FOO'",
    );
}

#[test]
fn unsupported_ver_is_error() {
    assert_unsupported_contains(
        "\
VER
99

OBJSENSE
MIN

VAR
1 1
F 1
",
        "CBF VER 99 is not supported",
    );
}

#[test]
fn invalid_dense_block_layouts_are_rejected() {
    for spec in [
        "VAR 2 1 EXP 2",
        "VAR 1 1 F 1 PSDCON 1 0",
        "PSDVAR 1 2 OBJFCOORD 1 0 0 1 2",
        "VAR 1 1 F 1 HCOORD 0",
        "PSDCON 1 18446744073709551615",
        "PSDVAR 1 2 OBJFCOORD 2 0 1 0 1 0 1 0 1",
    ] {
        assert!(matches!(
            parse_cbf_str(&format!("VER 3 OBJSENSE MIN {spec}")),
            Err(CbfError::ParseError(_))
        ));
    }
}

#[test]
fn q_cone_size_zero_is_error() {
    assert_parse_error_contains(
        "\
VER
3

OBJSENSE
MIN

VAR
0 1
Q 0
",
        "Q cone size 0 < 1",
    );
}

#[test]
fn qr_cone_size_one_is_error() {
    assert_parse_error_contains(
        "\
VER
3

OBJSENSE
MIN

VAR
1 1
QR 1
",
        "QR cone size 1 < 2",
    );
}

#[test]
fn cone_block_size_sum_mismatch_is_error() {
    assert_parse_error_contains(
        "\
VER
3

OBJSENSE
MIN

VAR
5 1
F 3
",
        "cone block sizes sum to 3, expected 5",
    );
}

#[test]
fn acoord_row_out_of_range_is_error() {
    assert_parse_error_contains(
        "\
VER
3

OBJSENSE
MIN

VAR
1 1
F 1

CON
1 1
L+ 1

ACOORD
1
5 0 1.0
",
        "ACOORD row: index 5 out of range (expected 0..1)",
    );
}

#[test]
fn objacoord_var_out_of_range_is_error() {
    assert_parse_error_contains(
        "\
VER
3

OBJSENSE
MIN

VAR
1 1
F 1

OBJACOORD
1
5 1.0
",
        "OBJACOORD: index 5 out of range (expected 0..1)",
    );
}

#[test]
fn non_finite_float_is_error() {
    assert_parse_error_contains(
        "\
VER
3

OBJSENSE
MIN

VAR
1 1
F 1

CON
1 1
L+ 1

BCOORD
1
0 NaN
",
        "expected finite float, got 'NaN'",
    );
}

#[test]
fn unknown_section_keyword_is_error() {
    assert_parse_error_contains(
        "\
VER
3

OBJSENSE
MIN

VAR
1 1
F 1

FOO
",
        "unknown CBF section keyword 'FOO'",
    );
}

/// PR #25 review ("Reject non-finite CBF objective constants"): named
/// `OBJBCOORD` specifically. `non_finite_float_is_error` above already
/// covers `BCOORD`; this pins down the exact field the review named (a
/// non-finite objective constant flowing into `CbfProblem::true_objective`
/// unrejected).
///
/// Live/stale finding: already stale — `TokenStream::read_f64` (the single
/// float-parsing call site shared by every numeric CBF field: `OBJACOORD`,
/// `OBJBCOORD`, `ACOORD`, `BCOORD`, confirmed by grep) has rejected
/// non-finite values since the CBF reader's introducing commit (`c99a4af8`,
/// `git log -S "expected finite float"` shows exactly one hit, no
/// regression/refix cycle). This test exists because that stale finding had
/// no sentinel naming `OBJBCOORD` directly before now.
#[test]
fn non_finite_objbcoord_is_error() {
    for bad in ["NaN", "inf", "-inf", "Infinity"] {
        let cbf = format!(
            "\
VER
3

OBJSENSE
MIN

VAR
1 1
F 1

OBJBCOORD
{bad}
"
        );
        assert_parse_error_contains(&cbf, "expected finite float");
    }
}

/// Same horizontal check for `OBJACOORD` (objective linear coefficients) —
/// shares `read_f64` with `OBJBCOORD`/`ACOORD`/`BCOORD`, so this closes the
/// same gap for the remaining numeric field not yet named by a dedicated
/// test.
#[test]
fn non_finite_objacoord_is_error() {
    for bad in ["NaN", "inf", "-inf"] {
        let cbf = format!(
            "\
VER
3

OBJSENSE
MIN

VAR
1 1
F 1

OBJACOORD
1
0 {bad}
"
        );
        assert_parse_error_contains(&cbf, "expected finite float");
    }
}

/// Same horizontal check for `ACOORD` (constraint matrix entries).
#[test]
fn non_finite_acoord_is_error() {
    for bad in ["NaN", "inf", "-inf"] {
        let cbf = format!(
            "\
VER
3

OBJSENSE
MIN

VAR
1 1
F 1

CON
1 1
L+ 1

ACOORD
1
0 0 {bad}
"
        );
        assert_parse_error_contains(&cbf, "expected finite float");
    }
}

// ---------------------------------------------------------------------
// Declared-size guard (`crate::size_limits`): a `VAR`/`CON` total is capped
// before it can gate any allocation, closing two gaps found in review of
// 053f9543 -- (P0) the QPLIB parser had no such guard at all and aborted the
// process (SIGABRT) on a few-byte file declaring an astronomical dimension;
// (P1) `try_reserve_exact` alone let a "plausible" mid-range dimension
// (hundreds of millions of elements) reserve successfully under Linux
// overcommit and then get OOM-killed once `.resize()` paged the buffer in.
// ---------------------------------------------------------------------

/// P0-style regression: a tiny file declaring an astronomical `VAR` total
/// must return `Err`, not abort the process. Mirrors the QPLIB repro from
/// review (n = 100_000_000_000) so the same class of input is covered on
/// both parsers.
#[test]
fn sentinel_huge_var_total_is_error_not_abort() {
    assert_parse_error_contains(
        "\
VER
3

OBJSENSE
MIN

VAR
100000000000 1
L+ 100000000000
",
        "exceeds the maximum accepted value",
    );
}

/// P1 regression: 500,000,000 declared variables is exactly the size review
/// found `try_reserve_exact` cannot catch (the reservation succeeds under
/// Linux overcommit; the OOM kill only happens once `.resize()` in
/// `try_vec_with` actually pages the buffer in). With the declared-size cap
/// in place, this must be rejected *before* `bridge::build` ever calls
/// `try_reserve_exact`, so the test completes instantly with no risk of the
/// OOM this sentinel is named for.
///
/// **No-op failure guarantee**: reverting the `check_declared_size` call in
/// `cone::read_cone_blocks` reintroduces the reviewed OOM-kill (verified
/// under `systemd-run --scope -p MemoryMax=8G` during this fix; not
/// reproduced here as it would defeat the point of the fix).
#[test]
fn sentinel_mid_range_var_total_rejected_before_reserve() {
    assert_parse_error_contains(
        "\
VER
3

OBJSENSE
MIN

VAR
500000000 1
L+ 500000000
",
        "exceeds the maximum accepted value",
    );
}

/// One past the cap must still be rejected (upper boundary).
#[test]
fn sentinel_var_total_one_over_cap_is_error() {
    let total = crate::size_limits::MAX_DECLARED_DIMENSION + 1;
    let cbf = format!(
        "\
VER
3

OBJSENSE
MIN

VAR
{total} 1
L+ {total}
"
    );
    assert_parse_error_contains(&cbf, "exceeds the maximum accepted value");
}

/// A declared dimension comfortably above the largest verified real CBLIB
/// problem (`db-joint-soerensen.cbf`, 1,478,669 variables) but far below the
/// cap must not be rejected -- the guard must not create a new ceiling on
/// legitimate large problems.
#[test]
fn realistic_large_var_total_near_known_cblib_max_is_not_rejected() {
    const NEAR_MAX_REAL_CBLIB_VARS: usize = 1_500_000;
    let cbf = format!(
        "\
VER
3

OBJSENSE
MIN

VAR
{NEAR_MAX_REAL_CBLIB_VARS} 1
F {NEAR_MAX_REAL_CBLIB_VARS}
"
    );
    let problem = unwrap_socp(parse_cbf_str(&cbf).expect("near-real-max VAR total must parse"));
    assert_eq!(problem.c.len(), NEAR_MAX_REAL_CBLIB_VARS);
}

fn assert_conic_optimum(text: &str, expected: f64) {
    let p = unwrap_socp(parse_cbf_str(text).unwrap());
    let r = solve_socp(&p, &ConicOptions::default());
    assert_eq!(r.status, SolveStatus::Optimal, "{r:?}");
    assert!((r.objective - expected).abs() < TOL, "{r:?}");
}

#[test]
fn exponential_epigraph_of_one() {
    // (t, 1, 1) in CBF EXP means t >= exp(1).
    assert_conic_optimum("VER 2 OBJSENSE MIN VAR 1 1 F 1 CON 3 1 EXP 3 OBJACOORD 1 0 1 ACOORD 1 0 0 1 BCOORD 2 1 1 2 1", std::f64::consts::E);
}

#[test]
fn exponential_variable_domain_log_two() {
    assert_conic_optimum("VER 2 OBJSENSE MAX VAR 3 1 EXP 3 CON 2 1 L= 2 OBJACOORD 1 2 1 ACOORD 2 0 0 1 1 1 1 BCOORD 2 0 -2 1 -1", -std::f64::consts::LN_2);
}

#[test]
fn psd_constraint_schur_bound() {
    // [[t, 2], [2, 1]] PSD iff t >= 4.
    assert_conic_optimum("VER 1 OBJSENSE MIN VAR 1 1 F 1 PSDCON 1 2 OBJACOORD 1 0 1 HCOORD 1 0 0 0 0 1 DCOORD 2 0 1 0 2 0 1 1 1",4.);
}

#[test]
fn psd_variable_trace_pairing() {
    // Maximise 2 X_01 at trace 1. The optimum is X=11'/2.
    assert_conic_optimum("VER 1 OBJSENSE MAX PSDVAR 1 2 CON 1 1 L= 1 OBJFCOORD 1 0 1 0 1 FCOORD 2 0 0 0 0 1 0 0 1 1 1 BCOORD 1 0 -1",-1.);
}

#[test]
fn integer_product_cone_keeps_both_blocks_in_children() {
    // Minimize integer t with t >= e and [[t,1],[1,1]] PSD.
    let p=unwrap_misocp(parse_cbf_str("VER 2 OBJSENSE MIN VAR 1 1 L+ 1 INT 1 0 CON 4 2 EXP 3 L+ 1 PSDCON 1 2 OBJACOORD 1 0 1 ACOORD 2 0 0 1 3 0 -1 BCOORD 3 1 1 2 1 3 4 HCOORD 1 0 0 0 0 1 DCOORD 2 0 1 0 1 0 1 1 1").unwrap());
    let result = solve_misocp(&p, &ConicOptions::default(), &BbOptions::default());
    assert_eq!(result.status, SolveStatus::Optimal, "{result:?}");
    assert_eq!(result.x, vec![3.]);
    assert!(result.nodes > 1);
}
