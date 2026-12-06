//! Issue #153 stall diagnostics: env-gated tracing and diagnostic-only solve
//! modes for the conic IPM (`ipm.rs`, `kkt.rs`, `cone.rs`).
//!
//! Everything here is inert unless `OTSPOT_Q153_*` environment variables are
//! set; the production numerics never read these flags except through
//! `Diag` accessors that default to "off". This module exists to keep the
//! instrumentation reusable on the `diag/qcqp-153-bench` branch (issue #153
//! stall investigation) without scattering env reads across the solver.
//!
//! Env contract (all read once at first use, process-wide):
//! * `OTSPOT_Q153_TRACE=1` — per-iteration CSV trace lines on stderr
//!   (`[q153m]` iteration record, `[q153m-rung]` factorization-ladder record,
//!   `[q153m-kdiff]` inter-iteration KKT matrix movement).
//! * `OTSPOT_Q153_DUMP=<path>` — dump the final iterate `x,y,z,s`.
//! * `OTSPOT_Q153_MODE=centering|affine` — direction-structure experiments.
//! * `OTSPOT_Q153_THETA=<f>` — override `step_frac`.
//! * `OTSPOT_Q153_LADDER=f64only|equilonly|minresonly` — restrict the
//!   [`super::kkt::factorize_with_retry`] escalation ladder to single rungs.
//! * `OTSPOT_Q153_W2REG=<f>` — diagnostic static floor added to the SOC
//!   diagonal of `W^2` (experiment A-3 (v); unset = exact production path).
//! * `OTSPOT_Q153_ORTHREG=<f>` — same floor on the *orthant* diagonals
//!   (hypothesis H-B probe; unset = exact production path).
//! * `OTSPOT_Q153_F1=1` — stable jdet/dot/boundary-root kernels
//!   (L5 candidate F1; see [`super::stable`]).

use std::sync::OnceLock;

/// Which directions the IPM loop computes (diagnostic experiment (a)/(b)).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DirMode {
    /// Production predictor-corrector.
    Pc,
    /// (a) Pure centering: skip the affine solve, sigma fixed to 1.
    Centering,
    /// (b) Affine only: skip the corrector solve (sigma = 0).
    Affine,
}

/// Rung restriction for the factorization ladder (diagnostic experiment (d)).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LadderSel {
    /// Production ladder: f64 delta-ladder -> equilibration -> DD-LDL -> MINRES.
    All,
    /// f64 delta-ladder only (no escalation rungs).
    F64Only,
    /// Jacobi-equilibration rung only.
    EquilOnly,
    /// MINRES-on-raw-matrix rung only.
    MinresOnly,
}

/// Immutable view of the `OTSPOT_Q153_*` environment, read once per process.
pub struct Diag {
    pub trace: bool,
    pub dump_path: Option<String>,
    pub mode: DirMode,
    pub theta: Option<f64>,
    pub ladder: LadderSel,
    /// Diagnostic experiment (A-3 (v)): static floor added to the SOC
    /// diagonal of `W^2` (and the border `Diag` entries), Clarabel-style.
    /// 0 (default, env unset) preserves production numerics bit-for-bit.
    pub w2_reg: f64,
    /// Hypothesis H-B probe: the same static floor applied to the *orthant*
    /// diagonals of `W^2` instead (`OTSPOT_Q153_ORTHREG`). Diagnostic only —
    /// separates whether b50000's pivot death originates on the SOC side or
    /// the orthant side of the `W^2` block. 0 = inert.
    pub orth_reg: f64,
}

impl Diag {
    fn from_env() -> Diag {
        let flag = |k: &str| std::env::var(k).is_ok_and(|v| v == "1");
        let mode = match std::env::var("OTSPOT_Q153_MODE").ok().as_deref() {
            Some("centering") => DirMode::Centering,
            Some("affine") => DirMode::Affine,
            _ => DirMode::Pc,
        };
        let theta = std::env::var("OTSPOT_Q153_THETA")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|t| *t > 0.0 && *t < 1.0);
        let ladder = match std::env::var("OTSPOT_Q153_LADDER").ok().as_deref() {
            Some("f64only") => LadderSel::F64Only,
            Some("equilonly") => LadderSel::EquilOnly,
            Some("minresonly") => LadderSel::MinresOnly,
            _ => LadderSel::All,
        };
        Diag {
            trace: flag("OTSPOT_Q153_TRACE"),
            dump_path: std::env::var("OTSPOT_Q153_DUMP")
                .ok()
                .filter(|p| !p.is_empty()),
            mode,
            theta,
            ladder,
            w2_reg: std::env::var("OTSPOT_Q153_W2REG")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| *v > 0.0 && v.is_finite())
                .unwrap_or(0.0),
            orth_reg: std::env::var("OTSPOT_Q153_ORTHREG")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| *v > 0.0 && v.is_finite())
                .unwrap_or(0.0),
        }
    }
}

/// Process-wide diagnostics view.
pub fn diag() -> &'static Diag {
    static D: OnceLock<Diag> = OnceLock::new();
    D.get_or_init(Diag::from_env)
}

/// FNV-1a over the bit patterns of the CSC values and row indices — a
/// bit-exact identity test for materialized KKT matrices (ladder rung /
/// adjacent-iteration input comparison).
pub fn hash_csc(values: &[f64], row_ind: &[usize]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |x: u64| {
        for b in x.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for v in values {
        mix(v.to_bits());
    }
    for r in row_ind {
        mix(*r as u64);
    }
    h
}

/// `||a - b||_2 / ||a||_2` over two value vectors of equal length; `None` when
/// lengths differ (different sparsity, incomparable).
pub fn rel_diff_norm(a: &[f64], b: &[f64]) -> Option<f64> {
    if a.len() != b.len() {
        return None;
    }
    let na: f64 = a.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !(na > 0.0) || !na.is_finite() {
        return None;
    }
    let nd: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt();
    if !nd.is_finite() {
        return None;
    }
    Some(nd / na)
}

/// Dump the full primal-dual iterate for the independent dual-feasibility
/// evaluation (issue #153 evidence (F)). Format: one header line, then one
/// vector per section, whitespace-separated floats.
pub fn dump_iterate(path: &str, x: &[f64], y: &[f64], z: &[f64], s: &[f64], status: &str) {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# q153m-dump status={status} nx={} ny={} nz={} ns={}",
        x.len(),
        y.len(),
        z.len(),
        s.len()
    );
    for (tag, v) in [("x", x), ("y", y), ("z", z), ("s", s)] {
        let _ = writeln!(out, "@@ {tag}");
        let _ = writeln!(
            out,
            "{}",
            v.iter()
                .map(|f| format!("{f:.17e}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    if let Err(e) = std::fs::write(path, out) {
        eprintln!("[q153m] dump failed path={path} err={e}");
    }
}
