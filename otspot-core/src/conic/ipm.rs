//! Primal--dual interior-point method (Nesterov--Todd scaling, Mehrotra
//! predictor--corrector) for the standard SOCP.
//!
//! The Newton system is solved via the sparse augmented quasidefinite KKT
//! system in [`super::kkt`] (no dense `A`/`G`/KKT densification anywhere in
//! this module -- see `super::kkt`'s module doc for the system derivation).

use std::time::Instant;

use super::cone::{self, Blocks};
use super::kkt;
use super::q153diag::{self, DirMode};
use super::q153l4;
use super::{ConicOptions, ConicProblem, ConicResult};
use crate::problem::SolveStatus;
use otspot_num::linalg::kkt_solver::{KktConfig, KktError};

#[cfg(test)]
thread_local! {
    /// Test-only override of `solve`'s per-iteration deadline check (mirrors
    /// `misocp::DEADLINE_AFTER_NODE`'s fault-injection pattern). `Some(n)`
    /// deterministically forces the `Timeout` branch to fire once `it >= n`,
    /// regardless of `ConicOptions::deadline`/`cancel_flag` or wall-clock
    /// jitter; `None` (the default) leaves the real stop check as the sole
    /// trigger. This reproduces "the IPM loop was genuinely entered, ran a
    /// real Newton step (or several), and *then* hit Timeout" -- distinct
    /// from `solve_socp`'s pre-equilibration `stop_requested()` short-circuit
    /// -- without racing a wall clock against CPU/OS jitter. `thread_local`
    /// so parallel tests cannot corrupt each other's setting.
    pub(super) static FORCE_TIMEOUT_AFTER_ITER: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    /// Injects an expired deadline only at the Newton direction solve. Factorization
    /// and the public pre-check still see the caller's real deadline.
    static FORCE_EXPIRED_KKT_SOLVE_DEADLINE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Makes only the optional initializer unavailable. The main IPM loop must
    /// recover from its canonical central point and still pass normal KKT gates.
    static FORCE_STARTING_POINT_UNAVAILABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test-only cancel injection for the Infeasible/Unbounded certificate
    /// commit points: counts calls to
    /// `test_record_certificate_commit` (invoked right after cone membership
    /// is verified, right before the certificate is accepted); once the
    /// count reaches `CANCEL_AFTER_CERTIFICATE_COMMIT`, flips `CANCEL_SIGNAL`
    /// -- the same shared `AtomicBool` a test threads through
    /// `ConicOptions::cancel_flag` -- so `opts.stop_requested()` observes a
    /// freshly-fired cancellation exactly at the commit point, without
    /// racing wall-clock time. Mirrors `misocp::DEADLINE_AFTER_NODE`'s
    /// fault-injection pattern.
    static CERTIFICATE_COMMIT_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static CANCEL_AFTER_CERTIFICATE_COMMIT: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    static CANCEL_SIGNAL: std::sync::Arc<std::sync::atomic::AtomicBool> =
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
}

#[cfg(test)]
fn test_record_certificate_commit() {
    let count = CERTIFICATE_COMMIT_COUNT.with(|c| {
        c.set(c.get() + 1);
        c.get()
    });
    if CANCEL_AFTER_CERTIFICATE_COMMIT.with(std::cell::Cell::get) == Some(count) {
        CANCEL_SIGNAL.with(|flag| flag.store(true, std::sync::atomic::Ordering::Relaxed));
    }
}

/// Certificate-acceptance stop check, factored out of `solve`'s
/// two call sites (Farkas / improving-ray) so each is a single condition
/// instead of a `#[cfg(test)]` hook line plus the real check.
fn should_stop_before_certificate_commit(opts: &ConicOptions) -> bool {
    #[cfg(test)]
    test_record_certificate_commit();
    opts.stop_requested()
}

fn kkt_solve_deadline(opts: &ConicOptions) -> Option<Instant> {
    #[cfg(test)]
    if FORCE_EXPIRED_KKT_SOLVE_DEADLINE.get() {
        return Some(Instant::now() - std::time::Duration::from_secs(1));
    }
    opts.deadline
}

/// RAII guard resetting `FORCE_TIMEOUT_AFTER_ITER` back to `None` on drop,
/// including on unwind. A bare `.with(|c| c.set(None))` placed after the call
/// under test never runs if `solve` (or an assertion on its result) panics
/// first, leaking the override into whichever test nextest's thread pool
/// schedules next on the same worker thread.
#[cfg(test)]
pub(super) struct ForceTimeoutGuard(Option<usize>);

#[cfg(test)]
impl ForceTimeoutGuard {
    pub(super) fn new(after_iter: usize) -> Self {
        Self(FORCE_TIMEOUT_AFTER_ITER.with(|c| c.replace(Some(after_iter))))
    }
}

#[cfg(test)]
impl Drop for ForceTimeoutGuard {
    fn drop(&mut self) {
        FORCE_TIMEOUT_AFTER_ITER.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
struct ForceExpiredKktSolveDeadlineGuard {
    previous: bool,
}

#[cfg(test)]
impl ForceExpiredKktSolveDeadlineGuard {
    fn new() -> Self {
        let previous = FORCE_EXPIRED_KKT_SOLVE_DEADLINE.get();
        FORCE_EXPIRED_KKT_SOLVE_DEADLINE.set(true);
        Self { previous }
    }
}

#[cfg(test)]
impl Drop for ForceExpiredKktSolveDeadlineGuard {
    fn drop(&mut self) {
        FORCE_EXPIRED_KKT_SOLVE_DEADLINE.set(self.previous);
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm2(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Mehrotra's centering coefficient for the starting-point balancing shift
/// (Nocedal & Wright, *Numerical Optimization*, 2nd ed., eq. 14.39b).
const MEHROTRA_CENTERING: f64 = 0.5;

/// A cone block that is on or outside its boundary is pushed this far past it,
/// one unit inside along the cone identity (CVXOPT `conelp`: `a = 1 + ts`;
/// ECOS `bring2cone`: `alpha += 1`).
const CONE_INTERIOR_OFFSET: f64 = 1.0;

/// Mehrotra centering correction of the primal--dual starting iterate (Nocedal
/// & Wright, *Numerical Optimization*, eq. 14.39a/b). `s` and `z` come from two
/// independent KKT solves, so their complementarity is uneven across cones;
/// shifting each along the cone identity `e` by
/// `MEHROTRA_CENTERING * (s.z) / trace` equalises it and centers the start.
/// `e.s`, `e.z` are the cone traces of `s`, `z`.
fn balance_start(e: &[f64], s: &mut [f64], z: &mut [f64]) {
    let sz = dot(s, z);
    let tr_s = dot(e, s);
    let tr_z = dot(e, z);
    if sz > 0.0 && tr_s > 0.0 && tr_z > 0.0 {
        let ds = MEHROTRA_CENTERING * sz / tr_z;
        let dz = MEHROTRA_CENTERING * sz / tr_s;
        for (si, &ei) in s.iter_mut().zip(e) {
            *si += ds * ei;
        }
        for (zi, &ei) in z.iter_mut().zip(e) {
            *zi += dz * ei;
        }
    }
}

/// Solves the conic problem. `balance` enables the Mehrotra starting-point
/// complementarity balancing (see [`starting_point`]); root solves pass `true`,
/// branch-and-bound relaxation nodes pass `false`.
///
/// Certificate-acceptance contract: if an external stop
/// (cancel/deadline) is observed at the instant an Infeasible/Unbounded
/// certificate would be accepted, `Timeout` wins over the certificate --
/// discarding an already-verified proof is the conservative choice once the
/// caller's stop request has been observed.
pub(super) fn solve(problem: &ConicProblem, opts: &ConicOptions, balance: bool) -> ConicResult {
    if let Err(e) = problem.validate() {
        return failed(problem, SolveStatus::NotSupported(e));
    }
    if let Err(e) = opts.validate() {
        return failed(problem, SolveStatus::NotSupported(e));
    }
    let blk = Blocks::new(&problem.cone);
    let n = problem.n();
    let p = problem.p();
    let m = problem.m();
    let nu = problem.cone.degree().max(1) as f64;

    let c = &problem.c;
    let bvec = &problem.b;
    let hvec = &problem.h;

    let nb = 1.0 + norm2(bvec);
    let nc = 1.0 + norm2(c);
    let nh = 1.0 + norm2(hvec);

    let e = cone::identity(&blk);
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; p];
    let mut z = e.clone();
    let mut s = e.clone();

    let mut status = SolveStatus::MaxIterations;
    let mut iterations = 0;
    let mut last = (0.0, 0.0, 0.0);
    // Machine-verified certificates; set only by the certificate branches
    // below, so downstream consumers (B&B pruning) can distinguish a proven
    // Infeasible / Unbounded from an unverified status.
    let mut verified_infeas_cert: Option<(Vec<f64>, Vec<f64>)> = None;
    let mut verified_primal_ray: Option<Vec<f64>> = None;

    let mut kkt_caches = kkt::build_kkt_caches(&problem.a, &problem.g, &blk, n, p, opts.deadline);
    let kkt_cfg = KktConfig::default();
    let dg = q153diag::diag();
    let step_frac = dg.theta.unwrap_or(opts.step_frac);

    // `starting_point` is an optional acceleration, not a proof-bearing solve.
    // If its health-checked factor cannot solve both initializer RHS vectors,
    // retain the canonical central point above. Every main-loop direction is
    // independently factorized/solved with error propagation, and termination
    // still passes the ordinary residual/certificate gates.
    let starting_ok = if let Some((sx, sy, sz, ss)) = starting_point(
        problem,
        &blk,
        n,
        p,
        m,
        &e,
        &mut kkt_caches,
        &kkt_cfg,
        opts.deadline,
        balance,
    ) {
        x = sx;
        y = sy;
        z = sz;
        s = ss;
        true
    } else {
        false
    };
    for (name, vec) in [
        ("init_x", &x),
        ("init_y", &y),
        ("init_z", &z),
        ("init_s", &s),
    ] {
        super::h4_vector(name, vec);
    }
    if dg.trace {
        eprintln!(
            "[q153m-start] n={n} p={p} m={m} l={} nsoc={} nu={} deg={} mode={:?} theta={step_frac} ladder={:?} dd={} start_ds={}",
            blk.l,
            blk.soc.len(),
            nu as usize,
            problem.cone.degree(),
            dg.mode,
            dg.ladder,
            kkt_cfg.dd_ldl,
            starting_ok,
        );
    }

    let resume = std::env::var_os("Q153_RESUME_DIR");
    let from = std::env::var("Q153_RESUME_IT")
        .ok()
        .map(|v| v.parse::<usize>().unwrap())
        .unwrap_or(0);
    let until = std::env::var("Q153_STOP_AFTER")
        .ok()
        .map(|v| v.parse::<usize>().unwrap())
        .unwrap_or(opts.max_iter);
    if let Some(dir) = resume {
        let dir = std::path::PathBuf::from(dir);
        for (name, destination) in [("x", &mut x), ("y", &mut y), ("z", &mut z), ("s", &mut s)] {
            let path = dir.join(format!("it{from}_{name}"));
            let bytes = std::fs::read(path).unwrap();
            assert_eq!(destination.len() * 8, bytes.len());
            for (dst, src) in destination.iter_mut().zip(bytes.chunks_exact(8)) {
                *dst = f64::from_le_bytes(src.try_into().unwrap());
            }
        }
    }
    for it in from..until {
        let stop_hit = opts.stop_requested();
        // Test-only: force this iteration's deadline check regardless of the
        // real deadline/cancel flag (see `FORCE_TIMEOUT_AFTER_ITER`).
        #[cfg(test)]
        let stop_hit =
            stop_hit || FORCE_TIMEOUT_AFTER_ITER.with(|c| c.get().is_some_and(|n| it >= n));
        if stop_hit {
            status = SolveStatus::Timeout;
            iterations = it;
            break;
        }
        iterations = it + 1;
        // residuals
        let aty = kkt::spmtv(&problem.a, &y);
        let gtz = kkt::spmtv(&problem.g, &z);
        let rx: Vec<f64> = (0..n).map(|i| c[i] + aty[i] + gtz[i]).collect();
        let ax = kkt::spmv(&problem.a, &x);
        let ry: Vec<f64> = (0..p).map(|i| ax[i] - bvec[i]).collect();
        let gx = kkt::spmv(&problem.g, &x);
        let rz: Vec<f64> = (0..m).map(|i| gx[i] + s[i] - hvec[i]).collect();

        let sz = dot(&s, &z);
        let mu = sz / nu;
        let cx = dot(c, &x);
        let by = dot(bvec, &y);
        let hz = dot(hvec, &z);

        // Primal feasibility spans both the equality residual (`ry = Ax - b`)
        // and the conic residual (`rz = Gx + s - h`, `s in K`). The conic term
        // is load-bearing for soundness: with `ds` recovered from scaled
        // complementarity (see `kkt::solve_dir`) `s` no longer tracks `h - Gx`
        // implicitly, so an infeasible point can reach small gap/dres while
        // `rz` stays `O(1)` -- omitting `rz` here would report such a point as
        // Optimal (false optimal on an infeasible relaxation, breaking B&B
        // pruning; cf. `socp_degenerate_fixed_var_infeasible_gets_certificate`).
        let pres = (norm2(&ry) / nb).max(norm2(&rz) / nh);
        let dres = norm2(&rx) / nc;
        let gap = sz / (1.0 + cx.abs());
        last = (pres, dres, gap);
        if std::env::var_os("Q153_STAGE_DIR").is_some() {
            for (name, vec) in [
                ("x", &x),
                ("y", &y),
                ("z", &z),
                ("s", &s),
                ("rx", &rx),
                ("ry", &ry),
                ("rz", &rz),
            ] {
                super::h4_vector(&format!("it{it}_{name}"), vec);
            }
            super::h4_vector(&format!("it{it}_gate"), &[pres, dres, gap, mu]);
        }

        if pres < opts.tol && dres < opts.tol && gap < opts.tol {
            if q153l4::active() {
                q153l4::death(it, "converged", "");
            }
            status = SolveStatus::Optimal;
            break;
        }
        // Certificate-based early termination, checked every iteration
        // (degenerate relaxations — e.g. B&B children with a branched-fixed
        // variable — diverge to non-finite iterates before any magnitude
        // threshold fires). Both tests are scale-invariant: each residual /
        // value is measured against the magnitude sum of its own terms, so
        // neither data nor iterate scale can fake a certificate. The shared
        // `opts.tol` makes them complementary — a near-ray on a feasible
        // degenerate bound pair (`x <= V`, `-x <= -V`) has ray residual equal
        // to its certificate value, so it never passes both gates at once.
        //
        // Primal infeasibility (Farkas): z ∈ K*, A^T y + G^T z ≈ 0 and
        // b·y + h·z < 0.
        let farkas_val = -(by + hz);
        if farkas_val > 0.0 {
            let val_mag: f64 = bvec.iter().zip(&y).map(|(a, b)| (a * b).abs()).sum::<f64>()
                + hvec.iter().zip(&z).map(|(a, b)| (a * b).abs()).sum::<f64>();
            let ray_res = (0..n)
                .map(|i| (aty[i] + gtz[i]).powi(2))
                .sum::<f64>()
                .sqrt();
            let ray_mag = {
                let y_abs: Vec<f64> = y.iter().map(|v| v.abs()).collect();
                let z_abs: Vec<f64> = z.iter().map(|v| v.abs()).collect();
                let mut acc = vec![0.0; n];
                kkt::spmtv_abs_accum(&problem.a, &y_abs, &mut acc);
                kkt::spmtv_abs_accum(&problem.g, &z_abs, &mut acc);
                norm2(&acc)
            };
            let zn = norm2(&z);
            if farkas_val >= opts.tol * val_mag && ray_res <= opts.tol * ray_mag && zn > 0.0 {
                let zs: Vec<f64> = z.iter().map(|v| v / zn).collect();
                if cone::in_cone(&blk, &zs, opts.tol) {
                    // 証明受理直前の stop check (contract: 関数 doc 参照)。
                    if should_stop_before_certificate_commit(opts) {
                        status = SolveStatus::Timeout;
                        break;
                    }
                    let scale = (norm2(&y) + zn).max(1.0);
                    verified_infeas_cert = Some((
                        y.iter().map(|v| v / scale).collect(),
                        z.iter().map(|v| v / scale).collect(),
                    ));
                    status = SolveStatus::Infeasible;
                    break;
                }
            }
        }
        // Dual infeasibility / primal unboundedness (improving ray): d = x
        // with A d ≈ 0, -G d ∈ K and c·d < 0 proves the objective is
        // unbounded below along d.
        let descent = -cx;
        if descent > 0.0 {
            let c_mag: f64 = c.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
            let ax_res = norm2(&ax);
            let x_abs: Vec<f64> = x.iter().map(|v| v.abs()).collect();
            let ax_mag = norm2(&kkt::spmv_abs(&problem.a, &x_abs));
            let g_mag = norm2(&kkt::spmv_abs(&problem.g, &x_abs));
            let xn = norm2(&x);
            if descent >= opts.tol * c_mag && ax_res <= opts.tol * ax_mag && xn > 0.0 {
                let recession: Vec<f64> = if g_mag > 0.0 {
                    gx.iter().map(|v| -v / g_mag).collect()
                } else {
                    gx.iter().map(|v| -v).collect()
                };
                if cone::in_cone(&blk, &recession, opts.tol) {
                    // 証明受理直前の stop check (contract: 関数 doc 参照)。
                    if should_stop_before_certificate_commit(opts) {
                        status = SolveStatus::Timeout;
                        break;
                    }
                    verified_primal_ray = Some(x.iter().map(|v| v / xn).collect());
                    status = SolveStatus::Unbounded;
                    break;
                }
            }
        }

        // NT scaling.
        let sc = cone::nt_scaling(&blk, &s, &z);
        let lambda = sc.apply_winv(&blk, &s);

        // #153 diag: per-block NT conditioning summary (trace item (C)/(E)).
        let bs = if dg.trace {
            cone::nt_block_stats(&blk, &s, &z)
        } else {
            Vec::new()
        };
        let (ow_lo, ow_hi) = if dg.trace {
            cone::orth_w2_range(&blk, &s, &z)
        } else {
            (0.0, 0.0)
        };
        let mut gam_min = f64::INFINITY;
        let mut gam_max = 0.0_f64;
        let mut kap_max = 0.0_f64;
        let mut kap_arg = usize::MAX;
        let mut kap_runner = usize::MAX;
        let mut eta_min = f64::INFINITY;
        let mut eta_max = 0.0_f64;
        for b in &bs {
            gam_min = gam_min.min(b.gamma);
            gam_max = gam_max.max(b.gamma);
            eta_min = eta_min.min(b.eta);
            eta_max = eta_max.max(b.eta);
            if b.kappa > kap_max {
                kap_max = b.kappa;
                kap_runner = kap_arg;
                kap_arg = b.bi;
            }
        }
        // #153 L4-A-1: full-population per-block NT-chain record (env-gated,
        // inert unless OTSPOT_Q153_L4_DIR is set).
        if q153l4::active() {
            q153l4::scan_blocks(&blk, &s, &z, it);
        }

        // ll = lambda o lambda is needed both by the corrector and by the
        // centering-mode forcing term.
        let ll = cone::jprod(&blk, &lambda, &lambda);

        // ---- affine direction (r_c = -lambda); centering mode instead uses
        // the pure-centering forcing term lambda^{-1}(mu*e - ll) and skips the
        // affine solve entirely (diagnostic experiment (a)). ----
        let rc_aff: Vec<f64> = if dg.mode == DirMode::Centering {
            let target: Vec<f64> = (0..m).map(|i| mu * e[i] - ll[i]).collect();
            cone::jdiv(&blk, &lambda, &target)
        } else {
            lambda.iter().map(|v| -v).collect()
        };
        let probe_rhs = kkt::build_rhs(&sc, &blk, n, p, m, &rx, &ry, &rz, &rc_aff);
        let t_factor = Instant::now();
        let factor = match kkt::factorize_with_retry(
            &mut kkt_caches,
            &sc,
            &blk,
            &probe_rhs,
            opts.deadline,
            &kkt_cfg,
        ) {
            Some(f) => {
                q153diag::note_factor(t_factor.elapsed().as_nanos() as u64, f.nnz_l());
                f
            }
            None => {
                status = if opts.stop_requested() {
                    SolveStatus::Timeout
                } else {
                    SolveStatus::NumericalError
                };
                if q153l4::active() {
                    q153l4::death(
                        it,
                        "factorize-none",
                        &format!(
                            "nonfinite(s,z)=({},{})",
                            s.iter().filter(|v| !v.is_finite()).count(),
                            z.iter().filter(|v| !v.is_finite()).count(),
                        ),
                    );
                }
                if dg.trace {
                    eprintln!(
                        "[q153m] BREAK factorize_with_retry->None it={it} nonfinite(x,s,z)=({},{},{}) smin={:.3e} zmin={:.3e}",
                        x.iter().filter(|v| !v.is_finite()).count(),
                        s.iter().filter(|v| !v.is_finite()).count(),
                        z.iter().filter(|v| !v.is_finite()).count(),
                        s.iter().fold(f64::INFINITY, |a, &v| a.min(v)),
                        z.iter().fold(f64::INFINITY, |a, &v| a.min(v)),
                    );
                }
                break;
            }
        };
        let ladder_path = kkt_caches.diag_path;
        let ladder_delta = kkt_caches.diag_delta;
        let solve_res = if dg.trace {
            kkt::solve_dir_traced(
                &factor,
                &kkt_caches,
                &problem.g,
                &sc,
                &blk,
                n,
                p,
                m,
                &rx,
                &ry,
                &rz,
                &rc_aff,
                kkt_solve_deadline(opts),
            )
        } else {
            kkt::solve_dir(
                &factor,
                &problem.g,
                &sc,
                &blk,
                n,
                p,
                m,
                &rx,
                &ry,
                &rz,
                &rc_aff,
                kkt_solve_deadline(opts),
            )
            .map(|d| (d, f64::NAN, f64::NAN))
        };
        let ((dx_a, dy_a, dz_a, ds_a), rel_aff, nrm_aff) = match solve_res {
            Ok(direction) => direction,
            Err(err) => {
                if q153l4::active() {
                    q153l4::death(it, "aff-solve-err", &format!("{err:?}"));
                }
                status = kkt_error_status(err, opts);
                break;
            }
        };

        // affine step length
        let a_s_aff = cone::max_step(&blk, &s, &ds_a, 1e16);
        let a_z_aff = cone::max_step(&blk, &z, &dz_a, 1e16);
        let alpha_aff = if dg.mode == DirMode::Centering {
            0.0
        } else {
            a_s_aff.min(a_z_aff).min(1.0)
        };
        let mut s_aff = vec![0.0; m];
        let mut z_aff = vec![0.0; m];
        for i in 0..m {
            s_aff[i] = s[i] + alpha_aff * ds_a[i];
            z_aff[i] = z[i] + alpha_aff * dz_a[i];
        }
        let mu_aff = dot(&s_aff, &z_aff) / nu;
        let sigma = if dg.mode == DirMode::Centering {
            1.0
        } else if mu > 0.0 {
            (mu_aff / mu).powi(3)
        } else {
            0.0
        };
        let sigma = if dg.mode == DirMode::Affine {
            0.0
        } else {
            sigma
        };

        // ---- corrector ----
        let dsw = sc.apply_winv(&blk, &ds_a); // W^{-1} ds
        let dzw = sc.apply_w(&blk, &dz_a); // W dz
        let corr = if dg.mode == DirMode::Centering {
            vec![0.0; m]
        } else {
            cone::jprod(&blk, &dsw, &dzw)
        };
        let target: Vec<f64> = (0..m)
            .map(|i| sigma * mu * e[i] - ll[i] - corr[i])
            .collect();
        let rc = cone::jdiv(&blk, &lambda, &target);
        let (dx, dy, dz, ds, rel_cor, nrm_cor) = if dg.mode == DirMode::Affine {
            (
                dx_a.clone(),
                dy_a.clone(),
                dz_a,
                ds_a.clone(),
                rel_aff,
                nrm_aff,
            )
        } else {
            let solve_res = if dg.trace {
                kkt::solve_dir_traced(
                    &factor,
                    &kkt_caches,
                    &problem.g,
                    &sc,
                    &blk,
                    n,
                    p,
                    m,
                    &rx,
                    &ry,
                    &rz,
                    &rc,
                    kkt_solve_deadline(opts),
                )
            } else {
                kkt::solve_dir(
                    &factor,
                    &problem.g,
                    &sc,
                    &blk,
                    n,
                    p,
                    m,
                    &rx,
                    &ry,
                    &rz,
                    &rc,
                    kkt_solve_deadline(opts),
                )
                .map(|d| (d, f64::NAN, f64::NAN))
            };
            let ((dx, dy, dz, ds), rel, nrm) = match solve_res {
                Ok(direction) => direction,
                Err(err) => {
                    if q153l4::active() {
                        q153l4::death(
                            it,
                            "corr-solve-err",
                            &format!("{err:?} ladder={ladder_path}"),
                        );
                    }
                    status = kkt_error_status(err, opts);
                    break;
                }
            };
            (dx, dy, dz, ds, rel, nrm)
        };

        if std::env::var_os("Q153_STAGE_DIR").is_some() {
            for (name, vec) in [
                ("dx_a", &dx_a),
                ("dy_a", &dy_a),
                ("dx", &dx),
                ("dy", &dy),
                ("dz", &dz),
                ("ds", &ds),
                ("lambda", &lambda),
            ] {
                super::h4_vector(&format!("it{it}_{name}"), vec);
            }
        }
        // combined step length
        let a_s = cone::max_step(&blk, &s, &ds, 1e16);
        let a_z = cone::max_step(&blk, &z, &dz, 1e16);
        let alpha = (step_frac * a_s.min(a_z)).min(1.0);
        if std::env::var_os("Q153_STAGE_DIR").is_some() {
            super::h4_vector(&format!("it{it}_alpha"), &[alpha_aff, alpha]);
        }
        // #153 diag: blame the block that attains each min (trace item (A)).
        let (bl_s, bs_s) = if dg.trace {
            cone::max_step_blame(&blk, &s, &ds, 1e16)
        } else {
            (a_s, cone::StepBlame::IDLE)
        };
        let (bl_z, bs_z) = if dg.trace {
            cone::max_step_blame(&blk, &z, &dz, 1e16)
        } else {
            (a_z, cone::StepBlame::IDLE)
        };
        debug_assert!((bl_s - a_s).abs() <= 1e-12 * a_s.max(1.0));
        debug_assert!((bl_z - a_z).abs() <= 1e-12 * a_z.max(1.0));
        if dg.trace {
            eprintln!(
                "[q153m] it={it} pres={pres:.3e} dres={dres:.3e} gap={gap:.3e} mu={mu:.6e} sz={sz:.6e} cx={cx:.6e} alpha_aff={alpha_aff:.4e} mu_aff={mu_aff:.6e} sigma={sigma:.4e} a_s_aff={a_s_aff:.4e} a_z_aff={a_z_aff:.4e} a_s={a_s:.4e} a_z={a_z:.4e} alpha={alpha:.4e} theta={step_frac} rel_aff={rel_aff:.3e} rel_cor={rel_cor:.3e} nrm_aff={nrm_aff:.3e} nrm_cor={nrm_cor:.3e} gam=[{gam_min:.3e},{gam_max:.3e}] kap_max={kap_max:.3e} kap_arg={kap_arg} kap_runner={kap_runner} eta=[{eta_min:.3e},{eta_max:.3e}] orthw2=[{ow_lo:.3e},{ow_hi:.3e}] ladder={ladder_path} delta={ladder_delta:.1e} nu={nu:.0}",
            );
            eprintln!(
                "[q153m-blame] it={it} side=s winner=kind{ks}:idx{ix} alpha={bls:.17e} w={ws:.17e} dw={dws:.17e} abc=({aas:.17e},{bbs:.17e},{ccs:.17e}) disc={dscs:.17e} runner={ras:.6e}@{rix} n_near={nns} || side=z winner=kind{kz}:idx{iz} alpha={blz:.17e} w={wz:.17e} dw={dwz:.17e} abc=({aaz:.17e},{bbz:.17e},{ccz:.17e}) disc={dscz:.17e} runner={raz:.6e}@{riz} n_near={nnz}",
                ks = bs_s.kind,
                ix = bs_s.idx,
                bls = bl_s,
                ws = bs_s.w,
                dws = bs_s.dw,
                aas = bs_s.aa,
                bbs = bs_s.bb,
                ccs = bs_s.cc,
                dscs = bs_s.disc,
                ras = bs_s.runner_alpha,
                rix = bs_s.runner_idx,
                nns = bs_s.n_near,
                kz = bs_z.kind,
                iz = bs_z.idx,
                blz = bl_z,
                wz = bs_z.w,
                dwz = bs_z.dw,
                aaz = bs_z.aa,
                bbz = bs_z.bb,
                ccz = bs_z.cc,
                dscz = bs_z.disc,
                raz = bs_z.runner_alpha,
                riz = bs_z.runner_idx,
                nnz = bs_z.n_near,
            );
            // Trace item (C-geo): per-iteration jdet / boundary distance of
            // the tightest SOC blocks (s side) plus the s-side winner, with
            // the cancellation amplification estimate eps*head^2/jdet(s).
            let mut cand: Vec<(f64, usize)> = blk
                .soc_offsets()
                .iter()
                .enumerate()
                .map(|(bi, &o)| {
                    let d = blk.soc[bi];
                    let t2: f64 = s[o + 1..o + d].iter().fold(0.0, |a, &v| a + v * v);
                    (s[o] - t2.sqrt(), bi)
                })
                .collect();
            let k = 4.min(cand.len());
            let dmin = cand.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
            cand.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
            let mut seen = vec![false; cand.len()];
            let mut parts = String::new();
            let emit = |bi: usize, parts: &mut String, seen: &mut [bool]| {
                if seen[bi] {
                    return;
                }
                seen[bi] = true;
                let o = blk.soc_offsets()[bi];
                let d = blk.soc[bi];
                let s2: f64 = s[o + 1..o + d].iter().fold(0.0, |a, &v| a + v * v);
                let z2: f64 = z[o + 1..o + d].iter().fold(0.0, |a, &v| a + v * v);
                let jd_s = s[o] * s[o] - s2;
                let jd_z = z[o] * z[o] - z2;
                let amp = if jd_s > 0.0 {
                    f64::EPSILON * s[o] * s[o] / jd_s
                } else {
                    f64::INFINITY
                };
                parts.push_str(&format!(
                    " {bi}:{:.3e}/{:.3e}/{:.3e}/{:.3e}/{:.1e}",
                    s[o] - s2.sqrt(),
                    jd_s,
                    z[o] - z2.sqrt(),
                    jd_z,
                    amp
                ));
            };
            for &(dist, bi) in cand.iter().take(k) {
                let _ = dist;
                emit(bi, &mut parts, &mut seen);
            }
            if bs_s.kind == 1 && bs_s.idx < blk.soc.len() {
                emit(bs_s.idx, &mut parts, &mut seen);
            }
            eprintln!(
                "[q153m-geo] it={it} dist_s_min={:.3e} n_tight={} blocks={}",
                dmin,
                cand.iter().filter(|c| c.0 < 1e-9).count(),
                parts
            );
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            if q153l4::active() {
                q153l4::death(
                    it,
                    "alpha-nonprogress",
                    &format!("alpha={alpha:e} a_s={a_s:e} a_z={a_z:e}"),
                );
            }
            status = SolveStatus::NumericalError;
            break;
        }
        if q153l4::active() {
            q153l4::iter_line(
                it,
                pres,
                dres,
                gap,
                mu,
                alpha_aff,
                alpha,
                a_s,
                a_z,
                kap_max,
                ladder_path,
            );
        }
        for i in 0..n {
            x[i] += alpha * dx[i];
        }
        for i in 0..p {
            y[i] += alpha * dy[i];
        }
        for i in 0..m {
            z[i] += alpha * dz[i];
            s[i] += alpha * ds[i];
        }
        // A near-singular KKT solve (e.g. from a degenerate or infeasible
        // relaxation) can silently return a non-finite direction even though
        // `alpha` itself computes to a finite, positive value: `cone::max_step`
        // only inspects the cone-membership boundary of `s`/`z`, not whether
        // `dx`/`dz`/`ds` themselves are NaN/Inf. Without this guard, a single
        // corrupted iterate propagates through every subsequent residual/
        // divergence check — all of which are false on NaN — so the loop
        // silently burns through `max_iter` and reports `MaxIterations`
        // instead of the true `NumericalError`, hiding the failure from
        // callers (e.g. MISOCP branch-and-bound) that rely on the status to
        // distinguish a proven conclusion from an untrustworthy point.
        if !x.iter().all(|v| v.is_finite())
            || !z.iter().all(|v| v.is_finite())
            || !s.iter().all(|v| v.is_finite())
            || !y.iter().all(|v| v.is_finite())
        {
            status = SolveStatus::NumericalError;
            break;
        }
    }

    let objective = dot(c, &x);
    if let Some(path) = &dg.dump_path {
        q153diag::dump_iterate(path, &x, &y, &z, &s, &format!("{status:?}"));
    }
    if super::stable::active() {
        super::stable::log_counters();
    }
    q153diag::log_perf(&format!("{status:?}"));
    ConicResult {
        status,
        objective,
        x,
        y,
        z,
        s,
        iterations,
        residuals: last,
        primal_ray: verified_primal_ray,
        infeas_cert: verified_infeas_cert,
    }
}

/// Pushes `v` into the interior of `K` along the cone identity `e`
/// (CVXOPT/Mehrotra heuristic): a block on or outside its boundary is shifted
/// one unit past it, an interior block is left untouched. Each **SOC block**
/// uses its own boundary distance rather than one global maximum, so bringing a
/// single violated block into the cone does not inject an `O(sqrt(#blocks))`
/// primal residual across the other blocks. The orthant is shifted as a single
/// block by its own `max(-v_i)`, matching ECOS/CVXOPT.
fn shift_into_cone(blk: &Blocks, v: &mut [f64]) {
    // Orthant block: one distance `max(-v_i)`; shift all rows if any is on or
    // outside the boundary.
    let mut d_orth = f64::NEG_INFINITY;
    for &vi in &v[..blk.l] {
        if -vi > d_orth {
            d_orth = -vi;
        }
    }
    if d_orth >= 0.0 {
        let shift = CONE_INTERIOR_OFFSET + d_orth;
        for vi in &mut v[..blk.l] {
            *vi += shift;
        }
    }
    // Each SOC block by its own boundary distance `||v_1|| - v_0`.
    for (bi, &off) in blk.soc_offsets().iter().enumerate() {
        let dim = blk.soc[bi];
        let nrm = v[off + 1..off + dim]
            .iter()
            .map(|a| a * a)
            .sum::<f64>()
            .sqrt();
        let dist = nrm - v[off];
        if dist >= 0.0 {
            v[off] += CONE_INTERIOR_OFFSET + dist;
        }
    }
}

/// Data-driven primal--dual starting point (Mehrotra/CVXOPT). Solves the two
/// unit-scaled (`W = I`) KKT systems
/// `K [x;y;z] = [0;b;h]` (primal, giving `s = h - G x`) and
/// `K [x;y;z] = [-c;0;0]` (dual, giving the dual slack `z`),
/// then shifts `s` and `z` into the cone interior with [`shift_into_cone`]. The
/// resulting iterate carries the problem's natural scale, so the
/// fraction-to-boundary rule no longer clamps the first steps to `~1e-3` (the
/// naive `s = z = e` start does exactly that when the equilibrated RHS is
/// `O(100)`, since equilibration deliberately does not normalise `b`/`h`; see
/// `equil`). Returns `None` (fall back to `s = z = e`) if the unit-scaled
/// factorization fails or produces a non-finite iterate.
/// Primal--dual starting iterate `(x, y, z, s)` from [`starting_point`].
type StartingPoint = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

#[allow(clippy::too_many_arguments)]
fn starting_point(
    problem: &ConicProblem,
    blk: &Blocks,
    n: usize,
    p: usize,
    m: usize,
    e: &[f64],
    caches: &mut kkt::KktCaches,
    kkt_cfg: &KktConfig,
    deadline: Option<Instant>,
    balance: bool,
) -> Option<StartingPoint> {
    #[cfg(test)]
    if FORCE_STARTING_POINT_UNAVAILABLE.get() {
        return None;
    }
    let sc = cone::nt_scaling(blk, e, e); // s = z = e => W = I
    let n_e = n + blk.n_border();
    let total = n_e + p + m + blk.n_border();

    // Primal RHS (0, b, h); reused as the health-probe RHS for the factor.
    let mut rhs_primal = vec![0.0; total];
    rhs_primal[n_e..n_e + p].copy_from_slice(&problem.b);
    rhs_primal[n_e + p..n_e + p + m].copy_from_slice(&problem.h);

    let factor = kkt::factorize_with_retry(caches, &sc, blk, &rhs_primal, deadline, kkt_cfg)?;

    let mut sol = vec![0.0; total];
    factor.solve(&rhs_primal, &mut sol, deadline).ok()?;
    super::h4_vector("init_rhs_primal", &rhs_primal);
    super::h4_vector("init_sol_primal", &sol);
    let x0 = sol[0..n].to_vec();
    // Row `G x - z = h` (W = I) gives `z = G x - h`, so the primal slack that
    // zeroes `rz = G x + s - h` is `s = h - G x = -z`.
    let mut s0: Vec<f64> = sol[n_e + p..n_e + p + m].iter().map(|v| -v).collect();

    let mut rhs_dual = vec![0.0; total];
    for (dst, &ci) in rhs_dual[..n].iter_mut().zip(&problem.c) {
        *dst = -ci;
    }
    factor.solve(&rhs_dual, &mut sol, deadline).ok()?;
    super::h4_vector("init_rhs_dual", &rhs_dual);
    super::h4_vector("init_sol_dual", &sol);
    let y0 = sol[n_e..n_e + p].to_vec();
    // Row `c + A^T y + G^T z = 0` makes the `dz` component the dual slack `z`.
    let mut z0 = sol[n_e + p..n_e + p + m].to_vec();

    let finite = x0
        .iter()
        .chain(&s0)
        .chain(&z0)
        .chain(&y0)
        .all(|v| v.is_finite());
    if !finite {
        return None;
    }

    shift_into_cone(blk, &mut s0);
    shift_into_cone(blk, &mut z0);
    // Mehrotra complementarity balancing lifts the starting `mu` (`s.z`) by
    // roughly a factor of two while equalising complementarity across cones. On
    // a high-degree continuous root SOCP whose relative gap `mu*nu/(1+|c'x|)`
    // must reach `~1e-12` for `nu` in the thousands (e.g. cblib `qssp30`), that
    // extra headroom is what lets the last iterations cross `tol`. On a
    // tightly-bounded, low-degree branch-and-bound relaxation node the same
    // lift instead overshoots, so the iterate stalls one part in `~1e-9` short
    // of `tol` at the precision floor and breaks down. `balance` is therefore
    // requested only by the root solves (`solve_socp`/`solve_qcqp`), not by the
    // MISOCP/MIQCP node relaxations, which already converge from the plain
    // data-driven start.
    if balance {
        balance_start(e, &mut s0, &mut z0);
    }
    // Re-check: the shift and balancing scale by `s.z / trace`, which could in
    // principle overflow on pathological data; fall back to `s = z = e` rather
    // than seed the solve with a non-finite iterate.
    if !s0.iter().chain(&z0).all(|v| v.is_finite()) {
        return None;
    }
    Some((x0, y0, z0, s0))
}

fn kkt_error_status(err: KktError, opts: &ConicOptions) -> SolveStatus {
    if matches!(err, KktError::DeadlineExceeded) || opts.stop_requested() {
        SolveStatus::Timeout
    } else {
        SolveStatus::NumericalError
    }
}

fn failed(problem: &ConicProblem, status: SolveStatus) -> ConicResult {
    ConicResult {
        status,
        objective: f64::NAN,
        x: vec![0.0; problem.n()],
        y: vec![0.0; problem.p()],
        z: vec![0.0; problem.m()],
        s: vec![0.0; problem.m()],
        iterations: 0,
        residuals: (0.0, 0.0, 0.0),
        primal_ray: None,
        infeas_cert: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ForceStartingPointUnavailableGuard(bool);

    impl ForceStartingPointUnavailableGuard {
        fn new() -> Self {
            let previous = FORCE_STARTING_POINT_UNAVAILABLE.get();
            FORCE_STARTING_POINT_UNAVAILABLE.set(true);
            Self(previous)
        }
    }

    impl Drop for ForceStartingPointUnavailableGuard {
        fn drop(&mut self) {
            FORCE_STARTING_POINT_UNAVAILABLE.set(self.0);
        }
    }

    #[test]
    fn canonical_fallback_reaches_main_loop_optimality_gates() {
        use otspot_num::sparse::CscMatrix;

        // min x, x >= 0. The canonical central point is sufficient; the main
        // loop must establish Optimal rather than treating initializer absence
        // as either a solution or an unclassified numerical failure.
        let problem = ConicProblem {
            c: vec![1.0],
            a: CscMatrix::new(0, 1),
            b: vec![],
            g: CscMatrix::from_triplets(&[0], &[0], &[-1.0], 1, 1).unwrap(),
            h: vec![0.0],
            cone: ConeSpec { l: 1, soc: vec![] },
        };
        let _guard = ForceStartingPointUnavailableGuard::new();
        let result = solve(&problem, &ConicOptions::default(), true);

        assert_eq!(result.status, SolveStatus::Optimal);
        assert!(result.x[0] >= -1e-7);
        assert!(result.x[0].abs() <= 1e-5);
    }

    #[test]
    fn kkt_deadline_failure_is_timeout() {
        let opts = ConicOptions::default();
        assert_eq!(
            kkt_error_status(KktError::DeadlineExceeded, &opts),
            SolveStatus::Timeout
        );
    }

    #[test]
    fn cancellation_during_kkt_failure_is_timeout() {
        let opts = ConicOptions {
            cancel_flag: Some(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
                true,
            ))),
            ..ConicOptions::default()
        };
        assert_eq!(
            kkt_error_status(KktError::DidNotConverge, &opts),
            SolveStatus::Timeout
        );
    }

    #[test]
    fn expired_deadline_at_direction_solve_returns_timeout() {
        use otspot_num::sparse::CscMatrix;

        let problem = ConicProblem {
            c: vec![1.0, 0.0],
            a: CscMatrix::from_triplets(&[0], &[1], &[1.0], 1, 2).unwrap(),
            b: vec![1.0],
            g: CscMatrix::from_triplets(&[0, 1], &[0, 1], &[-1.0, -1.0], 2, 2).unwrap(),
            h: vec![0.0, 0.0],
            cone: ConeSpec { l: 0, soc: vec![2] },
        };
        let _guard = ForceExpiredKktSolveDeadlineGuard::new();
        let result = solve(&problem, &ConicOptions::default(), true);
        assert_eq!(result.status, SolveStatus::Timeout);
    }

    #[test]
    fn expired_kkt_deadline_guard_restores_nested_state() {
        assert!(!FORCE_EXPIRED_KKT_SOLVE_DEADLINE.get());
        let outer = ForceExpiredKktSolveDeadlineGuard::new();
        {
            let _inner = ForceExpiredKktSolveDeadlineGuard::new();
            assert!(FORCE_EXPIRED_KKT_SOLVE_DEADLINE.get());
        }
        assert!(FORCE_EXPIRED_KKT_SOLVE_DEADLINE.get());
        drop(outer);
        assert!(!FORCE_EXPIRED_KKT_SOLVE_DEADLINE.get());
    }
    use crate::conic::ConeSpec;

    /// (キャンセル後の false Infeasible/Unbounded): `x0 <= -1` and
    /// `x0 >= 0` is proven infeasible (mirrors `conic::tests::infeasible_lp_detected`,
    /// called through `solve` directly instead of `solve_socp`). If cancel
    /// races in right after cone membership is verified but before the
    /// certificate is accepted, `Timeout` must win over `Infeasible`.
    ///
    /// Sentinel: reverting the `opts.stop_requested()` check right before the
    /// Infeasible commit (this file, Farkas branch) makes this FAIL with
    /// `Infeasible` instead of `Timeout`.
    #[test]
    fn cancel_race_before_infeasible_certificate_prefers_timeout() {
        use otspot_num::sparse::CscMatrix;

        CERTIFICATE_COMMIT_COUNT.with(|c| c.set(0));
        CANCEL_AFTER_CERTIFICATE_COMMIT.with(|c| c.set(Some(1)));
        CANCEL_SIGNAL.with(|f| f.store(false, std::sync::atomic::Ordering::Relaxed));

        let g = CscMatrix::from_triplets(&[0, 1], &[0, 0], &[1.0, -1.0], 2, 1).unwrap();
        let problem = ConicProblem {
            c: vec![0.0],
            a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
            b: vec![],
            g,
            h: vec![-1.0, 0.0],
            cone: ConeSpec { l: 2, soc: vec![] },
        };
        let opts = CANCEL_SIGNAL.with(|flag| ConicOptions {
            cancel_flag: Some(std::sync::Arc::clone(flag)),
            ..ConicOptions::default()
        });
        let result = solve(&problem, &opts, true);
        CANCEL_AFTER_CERTIFICATE_COMMIT.with(|c| c.set(None));

        assert_eq!(
            result.status,
            SolveStatus::Timeout,
            "cancel racing in right before the Infeasible certificate commit must yield Timeout, got {:?}",
            result.status
        );
    }

    /// Baseline/control: same fixture, no cancel injection, direct `solve`
    /// call (no equilibration) -- confirms the fixture reaches the Farkas
    /// certificate branch at this exact call layer.
    #[test]
    fn no_cancel_still_reports_infeasible_certificate() {
        use otspot_num::sparse::CscMatrix;

        CERTIFICATE_COMMIT_COUNT.with(|c| c.set(0));
        CANCEL_AFTER_CERTIFICATE_COMMIT.with(|c| c.set(None));
        CANCEL_SIGNAL.with(|f| f.store(false, std::sync::atomic::Ordering::Relaxed));

        let g = CscMatrix::from_triplets(&[0, 1], &[0, 0], &[1.0, -1.0], 2, 1).unwrap();
        let problem = ConicProblem {
            c: vec![0.0],
            a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
            b: vec![],
            g,
            h: vec![-1.0, 0.0],
            cone: ConeSpec { l: 2, soc: vec![] },
        };
        let result = solve(&problem, &ConicOptions::default(), true);
        assert_eq!(
            result.status,
            SolveStatus::Infeasible,
            "baseline (no cancel): got {:?}",
            result.status
        );
    }

    /// Companion sentinel for the Unbounded (improving-ray) branch: `min -x0
    /// s.t. x0 >= 0` is unbounded below (mirrors
    /// `conic::tests::unbounded_lp_detected`). Cancel racing in right after
    /// cone membership is verified must yield `Timeout`, not `Unbounded`.
    ///
    /// Sentinel: reverting the `opts.stop_requested()` check right before
    /// the Unbounded commit (this file, improving-ray branch) makes this
    /// FAIL with `Unbounded` instead of `Timeout`.
    #[test]
    fn cancel_race_before_unbounded_certificate_prefers_timeout() {
        use otspot_num::sparse::CscMatrix;

        CERTIFICATE_COMMIT_COUNT.with(|c| c.set(0));
        CANCEL_AFTER_CERTIFICATE_COMMIT.with(|c| c.set(Some(1)));
        CANCEL_SIGNAL.with(|f| f.store(false, std::sync::atomic::Ordering::Relaxed));

        let g = CscMatrix::from_triplets(&[0], &[0], &[-1.0], 1, 1).unwrap();
        let problem = ConicProblem {
            c: vec![-1.0],
            a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
            b: vec![],
            g,
            h: vec![0.0],
            cone: ConeSpec { l: 1, soc: vec![] },
        };
        let opts = CANCEL_SIGNAL.with(|flag| ConicOptions {
            cancel_flag: Some(std::sync::Arc::clone(flag)),
            ..ConicOptions::default()
        });
        let result = solve(&problem, &opts, true);
        CANCEL_AFTER_CERTIFICATE_COMMIT.with(|c| c.set(None));

        assert_eq!(
            result.status,
            SolveStatus::Timeout,
            "cancel racing in right before the Unbounded certificate commit must yield Timeout, got {:?}",
            result.status
        );
    }

    /// Baseline/control for the Unbounded sentinel above.
    #[test]
    fn no_cancel_still_reports_unbounded_certificate() {
        use otspot_num::sparse::CscMatrix;

        CERTIFICATE_COMMIT_COUNT.with(|c| c.set(0));
        CANCEL_AFTER_CERTIFICATE_COMMIT.with(|c| c.set(None));
        CANCEL_SIGNAL.with(|f| f.store(false, std::sync::atomic::Ordering::Relaxed));

        let g = CscMatrix::from_triplets(&[0], &[0], &[-1.0], 1, 1).unwrap();
        let problem = ConicProblem {
            c: vec![-1.0],
            a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
            b: vec![],
            g,
            h: vec![0.0],
            cone: ConeSpec { l: 1, soc: vec![] },
        };
        let result = solve(&problem, &ConicOptions::default(), true);
        assert_eq!(
            result.status,
            SolveStatus::Unbounded,
            "baseline (no cancel): got {:?}",
            result.status
        );
    }

    /// Per-block shift: a violated orthant row must not perturb strictly
    /// interior SOC blocks. Under a global `max`-distance shift each interior
    /// SOC head would be inflated by `1 + 0.5 = 1.5` (to `3.5`), so the head
    /// assertions below fail.
    #[test]
    fn shift_into_cone_is_per_block_not_global() {
        let cone = ConeSpec {
            l: 1,
            soc: vec![3, 3],
        };
        let blk = Blocks::new(&cone);
        // layout: [orthant | soc0(head, tail, tail) | soc1(head, tail, tail)].
        // Orthant row violated by 0.5 (v0 = -0.5); both SOC blocks strictly
        // interior (head 2 > ||tail|| = 0).
        let mut v = vec![-0.5, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        shift_into_cone(&blk, &mut v);

        // Orthant shifted by 1 + 0.5 into +1.0 (one unit inside).
        assert!(
            (v[0] - 1.0).abs() < 1e-12,
            "orthant row must land 1.0 inside, got {}",
            v[0]
        );
        // Interior SOC heads must be untouched by the orthant's distance.
        assert!(
            (v[1] - 2.0).abs() < 1e-12,
            "interior SOC block 0 head must be untouched (global shift?), got {}",
            v[1]
        );
        assert!(
            (v[4] - 2.0).abs() < 1e-12,
            "interior SOC block 1 head must be untouched (global shift?), got {}",
            v[4]
        );
        // Tails never move.
        assert_eq!(&v[2..4], &[0.0, 0.0]);
        assert_eq!(&v[5..7], &[0.0, 0.0]);
    }

    /// A genuinely-outside SOC block is still pushed one unit inside, by its own
    /// distance, independent of the other blocks.
    #[test]
    fn shift_into_cone_pushes_each_outside_soc_by_its_own_distance() {
        let cone = ConeSpec {
            l: 0,
            soc: vec![3, 3],
        };
        let blk = Blocks::new(&cone);
        // Block 0 outside by ||(3,4)|| - 0 = 5; block 1 interior (head 10).
        let mut v = vec![0.0, 3.0, 4.0, 10.0, 1.0, 0.0];
        shift_into_cone(&blk, &mut v);
        // Block 0 head: 0 + (1 + 5) = 6, so head - ||tail|| = 6 - 5 = 1 inside.
        assert!((v[0] - 6.0).abs() < 1e-12, "block 0 head {}", v[0]);
        // Block 1 already interior (10 - 1 = 9 > 0): untouched.
        assert!((v[3] - 10.0).abs() < 1e-12, "block 1 head {}", v[3]);
    }

    /// Sentinel for the Mehrotra complementarity balancing ([`balance_start`]).
    /// An imbalanced start (per-row products `s_i z_i = [1, 100]`) must be
    /// equalised so the complementarity spread shrinks. Expected post-balance
    /// values are hand-derived (independent oracle) from the 1992 formula.
    ///
    /// Reverting `balance_start` to a no-op leaves `s = [1, 1]`, `z = [1, 100]`,
    /// so both the exact-value and the spread assertions below fail.
    #[test]
    fn balance_start_evens_out_complementarity() {
        let e = [1.0, 1.0]; // pure orthant identity
        let mut s = [1.0, 1.0];
        let mut z = [1.0, 100.0];
        // Before: products [1, 100], min/max spread = 0.01.
        balance_start(&e, &mut s, &mut z);
        // Independent hand calculation: sz = 101, e.s = 2, e.z = 101,
        //   ds = 0.5*101/101 = 0.5   => s = [1.5, 1.5]
        //   dz = 0.5*101/2  = 25.25  => z = [26.25, 125.25].
        assert!(
            (s[0] - 1.5).abs() < 1e-12 && (s[1] - 1.5).abs() < 1e-12,
            "s={s:?}"
        );
        assert!(
            (z[0] - 26.25).abs() < 1e-12 && (z[1] - 125.25).abs() < 1e-12,
            "z={z:?}"
        );
        // Products [39.375, 187.875]: spread lifted from 0.01 to ~0.21.
        let (p0, p1) = (s[0] * z[0], s[1] * z[1]);
        let spread = p0.min(p1) / p0.max(p1);
        assert!(
            spread > 0.2,
            "balanced complementarity spread {spread} not > 0.2 (unbalanced start was 0.01)"
        );
    }

    /// SOC-block balancing: the cone identity `e = (1, 0, ..., 0)` per SOC, so
    /// balancing moves only the block *heads*, leaving the tails untouched --
    /// the behaviour that is load-bearing on `qssp30`. Two dim-3 blocks with
    /// non-zero tails and imbalanced block complementarity `[10, 100]`.
    #[test]
    fn balance_start_shifts_soc_head_only_and_evens_complementarity() {
        let blk = Blocks::new(&ConeSpec {
            l: 0,
            soc: vec![3, 3],
        });
        let e = cone::identity(&blk); // (1,0,0, 1,0,0)
        let mut s = vec![5.0, 1.0, 0.0, 5.0, 1.0, 0.0];
        let mut z = vec![2.0, 0.0, 0.0, 20.0, 0.0, 0.0];
        // Per-block complementarity `s_blk . z_blk` = [10, 100], spread 0.1.
        let bdot = |s: &[f64], z: &[f64], o: usize| {
            s[o] * z[o] + s[o + 1] * z[o + 1] + s[o + 2] * z[o + 2]
        };
        let spread_before = {
            let (a, b) = (bdot(&s, &z, 0), bdot(&s, &z, 3));
            a.min(b) / a.max(b)
        };
        balance_start(&e, &mut s, &mut z);
        // First-principles: only the heads (the support of `e`) move.
        assert_eq!(&s[1..3], &[1.0, 0.0], "s block0 tail moved: {s:?}");
        assert_eq!(&s[4..6], &[1.0, 0.0], "s block1 tail moved: {s:?}");
        assert_eq!(&z[1..3], &[0.0, 0.0], "z block0 tail moved: {z:?}");
        assert_eq!(&z[4..6], &[0.0, 0.0], "z block1 tail moved: {z:?}");
        // Independent hand calculation: s.z = 110, e.s = 10, e.z = 22,
        //   ds = 0.5*110/22 = 2.5  => s heads 5 -> 7.5
        //   dz = 0.5*110/10 = 5.5  => z heads 2 -> 7.5, 20 -> 25.5.
        assert!(
            (s[0] - 7.5).abs() < 1e-12 && (s[3] - 7.5).abs() < 1e-12,
            "s heads {s:?}"
        );
        assert!(
            (z[0] - 7.5).abs() < 1e-12 && (z[3] - 25.5).abs() < 1e-12,
            "z heads {z:?}"
        );
        // First-principles: centering lifts the block complementarity spread.
        let spread_after = {
            let (a, b) = (bdot(&s, &z, 0), bdot(&s, &z, 3));
            a.min(b) / a.max(b)
        };
        assert!(
            spread_after > spread_before && spread_after > 0.25,
            "spread {spread_after} did not rise from {spread_before}"
        );
    }
}
