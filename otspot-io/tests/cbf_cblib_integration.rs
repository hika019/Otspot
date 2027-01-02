//! Integration: parse real CBLIB (`.cbf`) files and validate the resulting
//! `ConicProblem`/`MisocpProblem`.
//!
//! Data is gitignored and downloaded out-of-band; the test skips gracefully
//! when the directory is absent or empty. Files using cone types outside this
//! bridge's scope (e.g. power cones) are expected to fail with
//! `CbfError::Unsupported` — that is not a parser bug, so it is counted rather
//! than treated as a failure. Any other error (`ParseError`/`IoError`) is a
//! real regression and fails the test loudly.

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
