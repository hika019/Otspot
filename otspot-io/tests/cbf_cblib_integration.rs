//! Integration: parse real CBLIB (`.cbf`) files and validate the resulting
//! `ConicProblem`/`MisocpProblem`.
//!
//! CI and local downloads include the six required EXP/PSD instances.
//! The directory scan also reports unsupported cone types in optional files.

use otspot_io::cbf::{parse_cbf, CbfError, CbfProblem};
use std::path::Path;

/// Resolve the `data/` directory relative to this crate (nextest and `cargo
/// test` both run with CWD = crate root, so a bare `data/...` silently misses
/// the workspace-root symlink/directory).
fn cblib_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/cblib_socp")
}

#[test]
fn cblib_socp_files_parse_and_validate() {
    let dir = cblib_dir();
    if !dir.exists() {
        eprintln!("[cbf-cblib] skip: data missing: {}", dir.display());
        return;
    }
    let mut count_total = 0usize;
    let mut count_socp = 0usize;
    let mut count_misocp = 0usize;
    let mut count_unsupported = 0usize;
    for entry in std::fs::read_dir(&dir).expect("read_dir") {
        let entry = entry.expect("entry");
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("cbf") {
            continue;
        }
        count_total += 1;
        match parse_cbf(&path) {
            Ok(CbfProblem::Socp { problem, .. }) => {
                problem
                    .validate()
                    .unwrap_or_else(|e| panic!("validate failed for {}: {e}", path.display()));
                count_socp += 1;
            }
            Ok(CbfProblem::Misocp { problem, .. }) => {
                problem
                    .base
                    .validate()
                    .unwrap_or_else(|e| panic!("validate failed for {}: {e}", path.display()));
                count_misocp += 1;
            }
            Err(CbfError::Unsupported(msg)) => {
                eprintln!(
                    "[cbf-cblib] {} uses an unsupported feature: {msg}",
                    path.display()
                );
                count_unsupported += 1;
            }
            Err(e) => panic!("parse failed for {}: {e}", path.display()),
        }
    }
    assert!(count_total > 0, "no .cbf files found in {}", dir.display());
    assert!(
        count_socp + count_misocp > 0,
        "no .cbf file in {} parsed as a supported SOCP/MISOCP (all {count_total} were Unsupported)",
        dir.display()
    );
    eprintln!(
        "[cbf-cblib] {count_total} files: {count_socp} SOCP, {count_misocp} MISOCP, \
         {count_unsupported} unsupported (e.g. power cone)"
    );
}

#[test]
fn cblib_extended_cones_match_clarabel() {
    use otspot_core::{
        conic::{solve_socp, ConicOptions},
        problem::SolveStatus,
    };
    // Independent CVXPY formulation with Clarabel at 1e-10 on the root relaxations.
    let options = ConicOptions {
        tol: 1e-6,
        ..Default::default()
    };
    let mut failed = vec![];
    for (name, oracle) in [
        ("2x3_3bars", 0.16447104811987864),
        ("2x4_3bars", 0.5582272642723257),
        ("2x5_3bars", 1.3954952868371204),
        ("syn10m", -2003.455817598636),
        ("syn15m", -1682.9380028205958),
        ("syn20m", -2970.6753558337086),
    ] {
        let CbfProblem::Misocp { problem, .. } =
            parse_cbf(&cblib_dir().join(format!("{name}.cbf"))).unwrap()
        else {
            panic!("{name}: missing integer variables")
        };
        let r = solve_socp(&problem.base, &options);
        eprintln!(
            "{name} {:?} {} {} {:?}",
            r.status, r.objective, r.iterations, r.residuals
        );
        if !(r.status == SolveStatus::Optimal
            && (r.objective - oracle).abs() <= options.tol * r.objective.abs().max(1.))
        {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

#[test]
fn cblib_integer_exp_matches_minlplib_and_fixed_trusses_match_clarabel() {
    use otspot_core::{
        conic::{solve_misocp, BbOptions, ConicOptions},
        problem::SolveStatus,
    };
    let options = ConicOptions {
        tol: 1e-6,
        ..Default::default()
    };
    for (name, oracle) in [
        // CBF minimises the negative of https://www.minlplib.org/syn{10,15,20}m.html.
        ("syn10m", -1267.35355),
        ("syn15m", -853.28472920),
        ("syn20m", -924.2633105),
        // CVXPY + Clarabel, first bar size selected in every group of three.
        ("2x3_3bars", 8.064495102),
        ("2x4_3bars", 16.377054302),
        ("2x5_3bars", 28.812719128),
    ] {
        let CbfProblem::Misocp { mut problem, .. } =
            parse_cbf(&cblib_dir().join(format!("{name}.cbf"))).unwrap()
        else {
            panic!("{name}: missing integer variables")
        };
        if name.ends_with("_3bars") {
            for (i, &j) in problem.integers.iter().enumerate() {
                let selected = f64::from(j % 3 == 0);
                assert!(problem.int_lb[i] <= selected && selected <= problem.int_ub[i]);
                problem.int_lb[i] = selected;
                problem.int_ub[i] = selected;
            }
        }
        let r = solve_misocp(&problem, &options, &BbOptions::default());
        assert_eq!(r.status, SolveStatus::Optimal, "{name}");
        assert!(
            (r.objective - oracle).abs() <= options.tol * r.objective.abs(),
            "{name}: {}",
            r.objective
        );
        assert!(
            problem.integers.iter().all(|&j| r.x[j].fract() == 0.),
            "{name}"
        );
    }
}
