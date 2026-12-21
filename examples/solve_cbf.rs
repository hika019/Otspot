//! CBLIB SOCP/MISOCP bench runner: solves `.cbf` files and prints one CSV
//! row per problem (`problem,status,objective,iterations,time_sec`).
//!
//! Run: `cargo run --release --example solve_cbf -- [--eps <value>] <file-or-dir.cbf> [...]`
//!
//! `--eps <value>` overrides, for the whole run, both the SOCP interior-point
//! convergence tolerance ([`ConicOptions::tol`]) and the MISOCP
//! branch-and-bound optimality-gap tolerance ([`BbOptions::gap_tol`]); default
//! [`DEFAULT_BENCH_TOL`], `1e-6`; e.g. `--eps 1e-8` for a tighter pass over the
//! same CBLIB set. It deliberately does *not* touch the integrality tolerance
//! ([`BbOptions::int_tol`], fixed at its `1e-6` default): that governs when a
//! fractional value counts as integer, which is unrelated to solve accuracy —
//! slaving it to eps would accept fractional incumbents at loose eps and
//! over-branch legitimate nodes at tight eps.
//!
//! `otspot_core::conic::{ConicOptions,BbOptions}` both carry a `deadline:
//! Option<Instant>` (checked once per IPM iteration / B&B node), but this
//! runner leaves it `None` and does not set one per file: a single
//! `Instant::now() + per_file_budget` deadline shared across an entire
//! directory's worth of files would apply to only the first file, and a
//! fresh deadline per file needs a per-file loop restructure this bench
//! runner doesn't do. Until that lands, bound wall-clock time per problem by
//! wrapping each *file* invocation in an external timeout instead, e.g.:
//!
//! ```sh
//! for f in data/cblib_socp/*.cbf; do
//!     timeout 180 cargo run --release --example solve_cbf -- "$f"
//! done
//! ```
//!
//! Objective values are reported in the CBF file's original sense (handles
//! `OBJSENSE MAX` sign flip and the `OBJBCOORD` constant via
//! [`CbfProblem::true_objective`]). With `--dump`, SOCP objectives use the
//! dump's round-trip precision for independent certificate checks.
//!
//! The `iterations` column is interior-point iterations for a continuous
//! SOCP, or branch-and-bound node count for a MISOCP (the two solvers count
//! different things; there is no shared "iteration" unit across them).

use std::env;
use std::path::{Path, PathBuf};
use std::time::Instant;

use otspot_core::conic::{solve_misocp, solve_socp, BbOptions, ConicOptions};
use otspot_io::cbf::{parse_cbf, CbfError, CbfProblem};

/// Default convergence tolerance for this bench run (task requirement: eps
/// ~= 1e-6), used when `--eps` is not given. Overridable at runtime via
/// `--eps <value>` (see [`parse_eps_flag`]).
const DEFAULT_BENCH_TOL: f64 = 1e-6;

/// Collects `.cbf` files from a mix of file and directory arguments,
/// expanding directories (non-recursively) and sorting their contents for a
/// deterministic run order.
fn collect_cbf_files(args: &[String]) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for arg in args {
        let path = Path::new(arg);
        if path.is_dir() {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(path)
                .unwrap_or_else(|e| panic!("read_dir {}: {e}", path.display()))
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("cbf"))
                .collect();
            entries.sort();
            files.extend(entries);
        } else {
            files.push(path.to_path_buf());
        }
    }
    files
}

/// CSV-escapes a status/message field: commas and newlines cannot appear
/// verbatim in a CSV cell (some `SolveStatus` variants carry a free-text
/// payload, e.g. `NotSupported(msg)`).
fn csv_field(s: &str) -> String {
    s.replace(',', ";").replace('\n', " ")
}

/// Pulls a `--eps <value>` flag out of the raw CLI args, returning the
/// resolved tolerance (default [`DEFAULT_BENCH_TOL`] if absent) and the
/// remaining args unchanged and in order (the `.cbf` file/directory
/// positionals `collect_cbf_files` expects). The resolved value feeds both
/// [`ConicOptions::tol`] and [`BbOptions::gap_tol`]; it does not affect the
/// integrality tolerance. Exits the process with a stderr message and status
/// 2 if `--eps` is given without a value, with a value that does not parse as
/// `f64`, or with a value outside the sane tolerance range `(0, 1)` (which
/// also rejects `nan`, `inf`, and the finite fat-finger `1e8`).
fn parse_eps_flag(args: Vec<String>) -> (f64, Vec<String>) {
    let mut eps = DEFAULT_BENCH_TOL;
    let mut rest = Vec::with_capacity(args.len());
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        if arg == "--eps" {
            let value = iter.next().unwrap_or_else(|| {
                eprintln!("--eps requires a value, e.g. --eps 1e-8");
                std::process::exit(2);
            });
            eps = value.parse::<f64>().unwrap_or_else(|e| {
                eprintln!("invalid --eps value {value:?}: {e}");
                std::process::exit(2);
            });
            if !eps.is_finite() || eps <= 0.0 || eps >= 1.0 {
                eprintln!("--eps must be a finite tolerance in (0, 1), got: {value}");
                std::process::exit(2);
            }
        } else {
            rest.push(arg);
        }
    }
    (eps, rest)
}

/// Pulls a `--dump <dir>` flag out of the CLI args (mirrors
/// [`parse_eps_flag`]). For each SOCP iterate, `<dir>/<stem>/` receives
/// `dump.txt.unscaled` and `dump-map.json` in the full CBF-file
/// coordinates (`s`/`z` including `F` and `L=` slots), as consumed by the
/// independent verifier (#153 review (C)). Exits with status 2 if the
/// value is missing or empty.
fn parse_dump_flag(args: Vec<String>) -> (Option<String>, Vec<String>) {
    let mut dir = None;
    let mut rest = Vec::with_capacity(args.len());
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        if arg == "--dump" {
            let value = iter.next().unwrap_or_else(|| {
                eprintln!("--dump requires a directory");
                std::process::exit(2);
            });
            if value.is_empty() {
                eprintln!("--dump directory must not be empty");
                std::process::exit(2);
            }
            dir = Some(value);
        } else {
            rest.push(arg);
        }
    }
    (dir, rest)
}

fn unique_dump_dir_names(files: &[PathBuf]) -> Vec<String> {
    use std::collections::{HashMap, HashSet};

    let stems: Vec<String> = files
        .iter()
        .map(|p| {
            p.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("?")
                .to_string()
        })
        .collect();
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for stem in &stems {
        *counts.entry(stem.as_str()).or_insert(0) += 1;
    }
    let mut used: HashSet<String> = HashSet::with_capacity(files.len());
    let mut out = Vec::with_capacity(files.len());
    for (idx, stem) in stems.iter().enumerate() {
        let dir_name = if counts[stem.as_str()] == 1 && !used.contains(stem) {
            stem.clone()
        } else {
            let mut suffix = idx;
            loop {
                let candidate = format!("{stem}__{suffix}");
                if !used.contains(&candidate) && !counts.contains_key(candidate.as_str()) {
                    break candidate;
                }
                suffix += 1;
            }
        };
        used.insert(dir_name.clone());
        out.push(dir_name);
    }
    out
}

fn main() {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let (eps, args) = parse_eps_flag(raw_args);
    let (dump_dir, args) = parse_dump_flag(args);
    if args.is_empty() {
        eprintln!(
            "usage: solve_cbf [--eps <value>] [--dump <dir>] <file-or-dir.cbf> [file-or-dir.cbf ...]"
        );
        std::process::exit(2);
    }
    let files = collect_cbf_files(&args);
    if files.is_empty() {
        eprintln!("no .cbf files found in: {}", args.join(", "));
        std::process::exit(2);
    }

    let conic_opts = ConicOptions {
        tol: eps,
        ..ConicOptions::default()
    };
    let bb_opts = BbOptions {
        gap_tol: eps,
        ..BbOptions::default()
    };
    let dump_names = unique_dump_dir_names(&files);

    println!("problem,status,objective,iterations,time_sec");
    for (path, dump_name) in files.iter().zip(dump_names.iter()) {
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("?")
            .to_string();
        let start = Instant::now();
        match parse_cbf(path) {
            Err(CbfError::Unsupported(msg)) => {
                let elapsed = start.elapsed().as_secs_f64();
                println!("{name},Unsupported,,,{elapsed:.3}");
                eprintln!("[solve_cbf] {name}: unsupported: {msg}");
            }
            Err(e) => {
                let elapsed = start.elapsed().as_secs_f64();
                println!("{name},ParseError,,,{elapsed:.3}");
                eprintln!("[solve_cbf] {name}: parse error: {e}");
            }
            Ok(cbf @ CbfProblem::Socp { .. }) => {
                let CbfProblem::Socp { ref problem, .. } = cbf else {
                    unreachable!()
                };
                let res = solve_socp(problem, &conic_opts);
                let elapsed = start.elapsed().as_secs_f64();
                let objective = cbf.true_objective(res.objective);
                // Match dump.txt.unscaled while preserving the ordinary CSV format.
                let precision = if dump_dir.is_some() { 17 } else { 10 };
                println!(
                    "{name},{},{objective:.precision$e},{},{elapsed:.3}",
                    csv_field(&res.status.to_string()),
                    res.iterations
                );
                if res.status == otspot_core::problem::SolveStatus::ResourceExhausted {
                    // There is no iterate. A valid zero-dimensional solution can also have empty vectors.
                    continue;
                }
                if let Some(base) = &dump_dir {
                    if let Some(map) = cbf.dump_map() {
                        let dir = Path::new(base).join(dump_name);
                        let status = format!("{:?}", res.status);
                        let req = otspot_io::cbf::dump::DumpRequest {
                            c: &problem.c,
                            x: &res.x,
                            y: &res.y,
                            z: &res.z,
                            s: &res.s,
                            objective: res.objective,
                            status: &status,
                            iterations: res.iterations as u64,
                            map,
                        };
                        match otspot_io::cbf::dump::write_dump(&dir, &req) {
                            Ok(r) => eprintln!(
                                "[solve_cbf] {name} dump {} rp={:.3e} rd={:.3e} comp={:.3e}",
                                dir.display(),
                                r.primal,
                                r.dual,
                                r.comp
                            ),
                            Err(e) => eprintln!("[solve_cbf] {name} dump failed: {e}"),
                        }
                    }
                }
            }
            Ok(cbf @ CbfProblem::Misocp { .. }) => {
                let CbfProblem::Misocp { ref problem, .. } = cbf else {
                    unreachable!()
                };
                let res = solve_misocp(problem, &conic_opts, &bb_opts);
                let elapsed = start.elapsed().as_secs_f64();
                let objective = cbf.true_objective(res.objective);
                println!(
                    "{name},{},{objective:.10e},{},{elapsed:.3}",
                    csv_field(&res.status.to_string()),
                    res.nodes
                );
            }
        }
    }
}
