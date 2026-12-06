//! Jordan-algebra operations and Nesterov--Todd scaling for the cone
//! `K = R_+^l x Q_{m_1} x ... x Q_{m_k}`.

use super::ConeSpec;

/// Minimum second-order-cone dimension for the `O(d)` rank-1-border KKT
/// representation in place of the `O(d^2)` dense block
/// ([`visit_w2_pattern`]); both are exact, so this is a
/// performance/memory choice. Measured
/// (`soc_border_threshold_crossover`): a single cone is faster on the
/// border path at every `d` (`0.4ms` vs `14.7ms` at `d~256`); many tiny
/// cones favor dense slightly. `256` sits at the top of the defensible
/// `[16, 256]` range: CBLIB suites (dims ~3-100) favor dense, while the
/// QCQP->SOCP bridge's single `d = n+2` block exceeds it by orders of
/// magnitude.
pub(super) const SOC_BORDER_MIN_DIM: usize = 256;

/// Ranges of each block in a length-`m` conic vector, plus the auxiliary
/// (border) variable layout for second-order cones at or above
/// [`SOC_BORDER_MIN_DIM`].
///
/// Each border-enabled SOC contributes one `aux_u`/`aux_v` pair (see
/// [`visit_border_pattern`]), split across KKT halves by quasidefinite
/// diagonal sign: `aux_u` (corner `+1`) joins `dx` in the
/// positive-definite half, `aux_v` (corner `-1`) joins `dz` in the
/// negative-definite half -- `kkt::build_skeleton`'s column layout is
/// `[dx, aux_u | dy, dz, aux_v]`.
pub(super) struct Blocks {
    pub l: usize,
    pub soc: Vec<usize>,
    offs: Vec<usize>,
    /// Per-SOC auxiliary index (0-based, shared by `aux_u`/`aux_v`; each
    /// lives in its own numbered region, see [`n_border`](Blocks::n_border)),
    /// `None` below [`SOC_BORDER_MIN_DIM`] (dense path, no aux variables).
    border_idx: Vec<Option<usize>>,
    n_border: usize,
}

impl Blocks {
    pub fn new(cone: &ConeSpec) -> Self {
        let mut offs = Vec::with_capacity(cone.soc.len());
        let mut o = cone.l;
        for &d in &cone.soc {
            offs.push(o);
            o += d;
        }
        let mut border_idx = Vec::with_capacity(cone.soc.len());
        let mut n_border = 0usize;
        let border = std::env::var_os("Q153_BORDER").is_some();
        for &d in &cone.soc {
            if border || d >= SOC_BORDER_MIN_DIM {
                border_idx.push(Some(n_border));
                n_border += 1;
            } else {
                border_idx.push(None);
            }
        }
        Blocks {
            l: cone.l,
            soc: cone.soc.clone(),
            offs,
            border_idx,
            n_border,
        }
    }

    /// Start offsets of each second-order cone within `[l..m)`.
    pub fn soc_offsets(&self) -> &[usize] {
        &self.offs
    }

    pub fn dim(&self) -> usize {
        self.l + self.soc.iter().sum::<usize>()
    }

    /// Number of second-order cones at or above [`SOC_BORDER_MIN_DIM`]
    /// (one `aux_u` + one `aux_v` each).
    pub(super) fn n_border(&self) -> usize {
        self.n_border
    }

    /// `Some(idx)` (0-based) if SOC block `bi` uses the border
    /// representation, `None` for the dense `O(d^2)` block. `idx` indexes
    /// independently into the `aux_u`/`aux_v` regions (numbered
    /// separately since they live in different KKT halves, see [`Blocks`]).
    pub(super) fn border_idx(&self, bi: usize) -> Option<usize> {
        self.border_idx[bi]
    }
}

/// Approximate membership `v ∈ K` (self-dual, so also `v ∈ K*`): orthant
/// components `>= -tol` and each SOC block `v0 >= ||v_rest|| - tol`.
///
/// NaN-safe by construction: every comparison is written as witness of
/// membership (`!(v >= t)`), so NaN/overflowed slack rejects instead of
/// passing (`misocp.rs::conic_feasible` / `equil` / `ipm` certificates all
/// route through here).
pub(super) fn in_cone(blk: &Blocks, v: &[f64], tol: f64) -> bool {
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if v[..blk.l].iter().any(|&vi| !(vi >= -tol)) {
        return false;
    }
    let mut off = blk.l;
    for &d in &blk.soc {
        let rest = &v[off + 1..off + d];
        let nr = rest.iter().map(|x| x * x).sum::<f64>().sqrt();
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(v[off] >= nr - tol) {
            return false;
        }
        off += d;
    }
    true
}

/// Cone identity `e` (ones on the orthant, `(1,0,...,0)` per SOC).
pub(super) fn identity(blk: &Blocks) -> Vec<f64> {
    let mut e = vec![0.0; blk.dim()];
    for v in e.iter_mut().take(blk.l) {
        *v = 1.0;
    }
    for &off in blk.soc_offsets() {
        e[off] = 1.0;
    }
    e
}

/// Jordan product `x ∘ y`.
pub(super) fn jprod(blk: &Blocks, x: &[f64], y: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; blk.dim()];
    for i in 0..blk.l {
        out[i] = x[i] * y[i];
    }
    let offs = blk.soc_offsets();
    for (bi, &off) in offs.iter().enumerate() {
        let d = blk.soc[bi];
        // first entry: full dot product
        let mut dot = 0.0;
        for k in 0..d {
            dot += x[off + k] * y[off + k];
        }
        out[off] = dot;
        // tail: x0 * y1 + y0 * x1
        for k in 1..d {
            out[off + k] = x[off] * y[off + k] + y[off] * x[off + k];
        }
    }
    out
}

/// Solve `lambda ∘ u = v` for `u` (arrow-matrix inverse per block).
pub(super) fn jdiv(blk: &Blocks, lambda: &[f64], v: &[f64]) -> Vec<f64> {
    let mut u = vec![0.0; blk.dim()];
    for i in 0..blk.l {
        u[i] = v[i] / lambda[i];
    }
    let offs = blk.soc_offsets();
    for (bi, &off) in offs.iter().enumerate() {
        let d = blk.soc[bi];
        let l0 = lambda[off];
        let l1 = &lambda[off + 1..off + d];
        let v0 = v[off];
        let v1 = &v[off + 1..off + d];
        // Arrow(lambda) = [[l0, l1^T],[l1, l0 I]].
        // rho = l0^2 - ||l1||^2 (Jordan determinant).
        let nl1: f64 = l1.iter().map(|a| a * a).sum();
        let rho = l0 * l0 - nl1;
        let l1v1: f64 = l1.iter().zip(v1).map(|(a, b)| a * b).sum();
        // u0 = (l0 v0 - l1^T v1) / rho
        u[off] = (l0 * v0 - l1v1) / rho;
        // u1 = (v1 - (l1/l0)*(v0 - u0*?...)) closed form:
        // From l0*u1 + u0*l1 = v1  =>  u1 = (v1 - u0*l1)/l0
        let u0 = u[off];
        for k in 1..d {
            u[off + k] = (v[off + k] - u0 * lambda[off + k]) / l0;
        }
    }
    u
}

/// Largest `alpha in [0, cap]` such that `w + alpha*dw` stays in the cone.
/// Returns `cap` if unconstrained.
pub(super) fn max_step(blk: &Blocks, w: &[f64], dw: &[f64], cap: f64) -> f64 {
    let mut alpha = cap;
    // Orthant: w_i + alpha dw_i >= 0.
    for i in 0..blk.l {
        if dw[i] < 0.0 {
            let a = -w[i] / dw[i];
            if a < alpha {
                alpha = a;
            }
        }
    }
    let offs = blk.soc_offsets();
    for (bi, &off) in offs.iter().enumerate() {
        let d = blk.soc[bi];
        // f(a) = (w0+a dw0)^2 - ||w1+a dw1||^2 >= 0 and (w0 + a dw0) >= 0.
        let w0 = w[off];
        let dw0 = dw[off];
        let (aa, bb, cc) = quad_coeffs(&w[off..off + d], &dw[off..off + d]);
        // Smallest positive root of aa*a^2 + bb*a + cc = 0 bounds alpha.
        let root = smallest_positive_root(aa, bb, cc);
        if let Some(r) = root {
            if r < alpha {
                alpha = r;
            }
        }
        // Keep w0 + a dw0 >= 0.
        if dw0 < 0.0 {
            let a = -w0 / dw0;
            if a < alpha {
                alpha = a;
            }
        }
    }
    alpha.max(0.0)
}

/// Smallest positive root of `a x^2 + b x + c` with `c >= 0` (current point
/// strictly feasible). Returns `None` when the quadratic never reaches zero for
/// positive `x`. Under `OTSPOT_Q153_F1=1` the stable `q`-form path (dd
/// discriminant, relative degeneracy threshold) replaces the naive formula
/// and its absolute `1e-14` threshold (issue #153 candidate F1).
fn smallest_positive_root(a: f64, b: f64, c: f64) -> Option<f64> {
    if super::stable::active() {
        return super::stable::root_stable(a, b, c);
    }
    let eps = 1e-14;
    if a.abs() < eps {
        // Linear: b x + c = 0.
        if b.abs() < eps {
            return None;
        }
        let x = -c / b;
        return if x > 0.0 { Some(x) } else { None };
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return None;
    }
    let sq = disc.sqrt();
    let r1 = (-b - sq) / (2.0 * a);
    let r2 = (-b + sq) / (2.0 * a);
    let mut best: Option<f64> = None;
    for r in [r1, r2] {
        if r > 0.0 {
            best = Some(match best {
                Some(b0) => b0.min(r),
                None => r,
            });
        }
    }
    best
}

/// Boundary quadratic coefficients `(aa, bb, cc)` of
/// `f(alpha) = jdet(w + alpha·dw)` for [`max_step`]. Production path:
/// the original sequential f64 accumulation, bit-for-bit. Under
/// `OTSPOT_Q153_F1=1` the same sums are evaluated with error-free
/// product forms (`jdet_stable` for `aa`/`cc`, `dot_signed_eft` for
/// `bb`) — same math, certified rounding behaviour (issue #153 F1).
fn quad_coeffs(w: &[f64], dw: &[f64]) -> (f64, f64, f64) {
    if super::stable::active() {
        (
            super::stable::jdet_stable(dw),
            2.0 * super::stable::dot_signed_eft(w, dw),
            super::stable::jdet_stable(w),
        )
    } else {
        let mut aa = dw[0] * dw[0];
        let mut bb = 2.0 * w[0] * dw[0];
        let mut cc = w[0] * w[0];
        for k in 1..w.len() {
            aa -= dw[k] * dw[k];
            bb -= 2.0 * w[k] * dw[k];
            cc -= w[k] * w[k];
        }
        (aa, bb, cc)
    }
}

/// Diagnostics for [`max_step_blame`]: which cone block (and which boundary
/// expression) attained the minimum step, with the intermediate values of its
/// boundary-distance formula. Diagnostic-only (issue #153); never used by the
/// solver itself.
#[derive(Clone, Copy)]
pub(super) struct StepBlame {
    /// 0 = orthant row, 1 = SOC quadratic root, 2 = SOC head `w0 + a*dw0 >= 0`.
    pub kind: u8,
    /// Orthant row index or SOC block index of the winner.
    pub idx: usize,
    pub alpha: f64,
    /// Orthant row / SOC head: `w_i` and `dw_i` of the limiting expression.
    pub w: f64,
    pub dw: f64,
    /// SOC root path: coefficients `aa`, `bb`, `cc` and discriminant of the
    /// boundary quadratic, plus the attained root.
    pub aa: f64,
    pub bb: f64,
    pub cc: f64,
    pub disc: f64,
    /// `alpha` of the runner-up block (different block than the winner), for
    /// "one block limits" vs "many blocks limit jointly".
    pub runner_alpha: f64,
    pub runner_idx: usize,
    /// Number of distinct blocks whose bound is within 1% of the minimum.
    pub n_near: usize,
}

impl StepBlame {
    /// Neutral placeholder used when tracing is off (never printed).
    pub const IDLE: StepBlame = StepBlame {
        kind: 9,
        idx: usize::MAX,
        alpha: 0.0,
        w: 0.0,
        dw: 0.0,
        aa: 0.0,
        bb: 0.0,
        cc: 0.0,
        disc: 0.0,
        runner_alpha: f64::NAN,
        runner_idx: usize::MAX,
        n_near: 0,
    };
}

/// Diagnostic twin of [`max_step`]: same math (kept a literal copy of its
/// loop bodies), additionally reporting which block attained the minimum.
/// Only reached when `q153diag` tracing is enabled.
pub(super) fn max_step_blame(blk: &Blocks, w: &[f64], dw: &[f64], cap: f64) -> (f64, StepBlame) {
    let mut best: Option<(f64, StepBlame)> = None;
    let mut note = |a: f64, b: StepBlame| {
        if let Some((ba, _)) = &best {
            if *ba <= a {
                return;
            }
        }
        best = Some((a, b));
    };
    for i in 0..blk.l {
        if dw[i] < 0.0 {
            let a = -w[i] / dw[i];
            note(
                a,
                StepBlame {
                    kind: 0,
                    idx: i,
                    alpha: a,
                    w: w[i],
                    dw: dw[i],
                    aa: 0.0,
                    bb: 0.0,
                    cc: 0.0,
                    disc: 0.0,
                    runner_alpha: f64::NAN,
                    runner_idx: usize::MAX,
                    n_near: 0,
                },
            );
        }
    }
    let offs = blk.soc_offsets();
    for (bi, &off) in offs.iter().enumerate() {
        let d = blk.soc[bi];
        let w0 = w[off];
        let dw0 = dw[off];
        let (aa, bb, cc) = quad_coeffs(&w[off..off + d], &dw[off..off + d]);
        let root = smallest_positive_root(aa, bb, cc);
        if let Some(r) = root {
            note(
                r,
                StepBlame {
                    kind: 1,
                    idx: bi,
                    alpha: r,
                    w: w0,
                    dw: dw0,
                    aa,
                    bb,
                    cc,
                    disc: bb * bb - 4.0 * aa * cc,
                    runner_alpha: f64::NAN,
                    runner_idx: usize::MAX,
                    n_near: 0,
                },
            );
        }
        if dw0 < 0.0 {
            let a = -w0 / dw0;
            note(
                a,
                StepBlame {
                    kind: 2,
                    idx: bi,
                    alpha: a,
                    w: w0,
                    dw: dw0,
                    aa: 0.0,
                    bb: 0.0,
                    cc: 0.0,
                    disc: 0.0,
                    runner_alpha: f64::NAN,
                    runner_idx: usize::MAX,
                    n_near: 0,
                },
            );
        }
    }
    let alpha = best.map(|(a, _)| a.max(0.0)).unwrap_or(cap);
    let alpha = alpha.min(cap);
    let mut blame = match best {
        Some((_, b)) => b,
        None => StepBlame {
            kind: 9,
            idx: usize::MAX,
            alpha,
            w: 0.0,
            dw: 0.0,
            aa: 0.0,
            bb: 0.0,
            cc: 0.0,
            disc: 0.0,
            runner_alpha: f64::NAN,
            runner_idx: usize::MAX,
            n_near: 0,
        },
    };
    blame.alpha = alpha;
    // Runner-up: best bound attained by a *different* block identity.
    let key = (blame.kind, blame.idx);
    let mut runner = (f64::INFINITY, usize::MAX);
    for cand in second_pass(blk, w, dw, cap) {
        if (cand.1, cand.2) == key {
            continue;
        }
        if cand.0 < runner.0 {
            runner = (cand.0, cand.2);
        }
    }
    blame.runner_alpha = runner.0;
    blame.runner_idx = runner.1;
    blame.n_near = second_pass(blk, w, dw, cap)
        .iter()
        .filter(|(a, _, _)| *a <= alpha * 1.01 + 1e-300)
        .count();
    (alpha, blame)
}

/// All per-block bounds of [`max_step_blame`] as `(alpha, kind, idx)` triples.
fn second_pass(blk: &Blocks, w: &[f64], dw: &[f64], cap: f64) -> Vec<(f64, u8, usize)> {
    let mut out = Vec::new();
    for i in 0..blk.l {
        if dw[i] < 0.0 {
            out.push((-w[i] / dw[i], 0u8, i));
        }
    }
    for (bi, &off) in blk.soc_offsets().iter().enumerate() {
        let d = blk.soc[bi];
        let (w0, dw0) = (w[off], dw[off]);
        let mut aa = dw0 * dw0;
        let mut bb = 2.0 * w0 * dw0;
        let mut cc = w0 * w0;
        for k in 1..d {
            aa -= dw[off + k] * dw[off + k];
            bb -= 2.0 * w[off + k] * dw[off + k];
            cc -= w[off + k] * w[off + k];
        }
        if let Some(r) = smallest_positive_root(aa, bb, cc) {
            out.push((r, 1u8, bi));
        }
        if dw0 < 0.0 {
            out.push((-w0 / dw0, 2u8, bi));
        }
    }
    out.iter_mut().for_each(|t| t.0 = t.0.min(cap));
    out
}

/// Per-cone-block NT-scaling diagnostics for issue #153 tracing.
#[allow(dead_code)] // fields feed trace lines and offline analysis
pub(super) struct BlockStat {
    pub bi: usize,
    pub jdet_s: f64,
    pub jdet_z: f64,
    pub eta: f64,
    pub gamma: f64,
    pub dot_sbar_zbar: f64,
    /// `kappa_2(W^2) = ((wbar0+||wbar1||)/(wbar0-||wbar1||))^2`. Justification:
    /// `W^2 = P(w)` has eigenvalues `eta^2 * lambda_i(wbar)^2` where
    /// `lambda(L(wbar)) = {wbar0 +- ||wbar1||, wbar0 (x d-2)}`; with
    /// `jdet(wbar) = 1` the `+-` pair are reciprocals and dominate, so the
    /// ratio reduces to the fourth power of the larger one.
    pub kappa: f64,
    pub wbar0: f64,
    pub wbar1nrm: f64,
}

/// Recomputes the per-SOC quantities from [`nt_scaling`] independently of the
/// `Scaling` struct (same formulas, re-derived from `s`/`z`) for tracing.
pub(super) fn nt_block_stats(blk: &Blocks, s: &[f64], z: &[f64]) -> Vec<BlockStat> {
    let mut out = Vec::with_capacity(blk.soc.len());
    for (bi, &off) in blk.soc_offsets().iter().enumerate() {
        let d = blk.soc[bi];
        let sb = &s[off..off + d];
        let zb = &z[off..off + d];
        let (ss, zz) = (jdet(sb), jdet(zb));
        let (ssr, zzr) = (ss.sqrt(), zz.sqrt());
        let dot: f64 = sb.iter().zip(zb).map(|(a, b)| (a / ssr) * (b / zzr)).sum();
        let gamma = ((1.0 + dot) / 2.0).sqrt();
        let wbar0 = (sb[0] / ssr + zb[0] / zzr) / (2.0 * gamma);
        let w1: Vec<f64> = (1..d)
            .map(|k| (sb[k] / ssr - zb[k] / zzr) / (2.0 * gamma))
            .collect();
        let w1n = w1.iter().map(|v| v * v).sum::<f64>().sqrt();
        let kappa = {
            let lo = (wbar0 - w1n).abs();
            if lo > 0.0 {
                ((wbar0 + w1n) / lo).powi(2)
            } else {
                f64::INFINITY
            }
        };
        out.push(BlockStat {
            bi,
            jdet_s: ss,
            jdet_z: zz,
            eta: (ss / zz).powf(0.25),
            gamma,
            dot_sbar_zbar: dot,
            kappa,
            wbar0,
            wbar1nrm: w1n,
        });
    }
    out
}

/// `min`/`max` of the orthant `W^2_ii = s_i/z_i` (diagonal block conditioning).
pub(super) fn orth_w2_range(blk: &Blocks, s: &[f64], z: &[f64]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = 0.0_f64;
    for i in 0..blk.l {
        let v = s[i] / z[i];
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    (lo, hi)
}

/// Nesterov--Todd scaling `w`/`winv` with `w z = winv s = lambda`: an
/// orthant diagonal (`O(l)`) plus, per SOC, a normalised NT point `wbar`
/// and scale `eta` (`O(d_i)`), never a materialised `d_i x d_i` matrix.
///
/// `What` (`eta=1`) has closed form `[[w0, w1^T],[w1, I + w1
/// w1^T/(1+w0)]]` = `Arrow'(wbar) + w1 w1^T/(1+w0)` (corner `w0`, first
/// row/col `w1`, plain `I` elsewhere; cf. [`jdiv`]'s Jordan-product arrow,
/// tail diagonal `l0 I`), turning any mat-vec into one dot product plus
/// one rank-one update -- `O(d_i)` not `O(d_i^2)`. `What^{-1} = J What J`
/// reuses the same `wbar`/`eta` (`J` negates the off-diagonal, leaves
/// `w1 w1^T` untouched), so a single huge SOC block (QCQP->SOCP bridge:
/// `n+2` per quadratic term) stays `O(d)`, independent of the KKT
/// system's own sparsity (see `kkt`).
pub(super) struct Scaling {
    l_w: Vec<f64>,
    l_winv: Vec<f64>,
    soc: Vec<SocScale>,
}

/// One second-order-cone NT factor: `eta` and the normalised point `wbar`
/// (`wbar[0]` is `w0`, `wbar[1..]` is `w1`). See [`Scaling`] for the
/// `O(d)` mat-vec this supports.
struct SocScale {
    eta: f64,
    wbar: Vec<f64>,
}

impl Scaling {
    pub(super) fn apply_w(&self, blk: &Blocks, v: &[f64]) -> Vec<f64> {
        self.apply(blk, v, false)
    }

    pub(super) fn apply_winv(&self, blk: &Blocks, v: &[f64]) -> Vec<f64> {
        self.apply(blk, v, true)
    }

    /// `O(l + sum d_i)`: diagonal orthant scaling plus one arrow + rank-one
    /// SOC mat-vec per block.
    fn apply(&self, blk: &Blocks, v: &[f64], inverse: bool) -> Vec<f64> {
        let mut out = vec![0.0; blk.dim()];
        let l_diag = if inverse { &self.l_winv } else { &self.l_w };
        for i in 0..blk.l {
            out[i] = l_diag[i] * v[i];
        }
        let offs = blk.soc_offsets();
        for (bi, &off) in offs.iter().enumerate() {
            let d = blk.soc[bi];
            let v0 = v[off];
            let v1 = &v[off + 1..off + d];
            let out1 = &mut out[off + 1..off + d];
            let out0 = apply_soc(&self.soc[bi], v0, v1, inverse, out1);
            out[off] = out0;
        }
        out
    }
}

/// Applies `What` (`inverse=false`) or `What^{-1}` (`inverse=true`), scaled by
/// `eta`/`1/eta`, to `(v0, v1)` and writes the tail into `out1`. Returns the
/// leading component. `O(d)`. See [`Scaling`] for the derivation.
fn apply_soc(soc: &SocScale, v0: f64, v1: &[f64], inverse: bool, out1: &mut [f64]) -> f64 {
    let w0 = soc.wbar[0];
    let w1 = &soc.wbar[1..];
    let denom = 1.0 + w0;
    let dot: f64 = w1.iter().zip(v1.iter()).map(|(a, b)| a * b).sum();
    let sign = if inverse { -1.0 } else { 1.0 };
    let scale = if inverse { 1.0 / soc.eta } else { soc.eta };
    let corr = dot / denom;
    for k in 0..v1.len() {
        out1[k] = (sign * w1[k] * v0 + v1[k] + w1[k] * corr) * scale;
    }
    (w0 * v0 + sign * dot) * scale
}

pub(super) fn nt_scaling(blk: &Blocks, s: &[f64], z: &[f64]) -> Scaling {
    let mut l_w = vec![0.0; blk.l];
    let mut l_winv = vec![0.0; blk.l];
    // Orthant: diagonal.
    for i in 0..blk.l {
        let wi = (s[i] / z[i]).sqrt();
        l_w[i] = wi;
        l_winv[i] = 1.0 / wi;
    }
    let offs = blk.soc_offsets();
    let mut soc = Vec::with_capacity(blk.soc.len());
    for (bi, &off) in offs.iter().enumerate() {
        let d = blk.soc[bi];
        let sb = &s[off..off + d];
        let zb = &z[off..off + d];
        static ACCURATE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let accurate = *ACCURATE.get_or_init(|| std::env::var_os("Q153_ACCURATE_JDET").is_some());
        // Issue #153 F1 (OTSPOT_Q153_F1=1) supersedes the A-3 acc flag when
        // both are set: EFT + adaptive exact-integer is the strict
        // generalisation of the compensated sum (a2b Part B).
        let det: fn(&[f64]) -> f64 = if super::stable::active() {
            super::stable::jdet_stable
        } else if accurate {
            jdet_compensated
        } else {
            jdet
        };
        let ss = det(sb);
        let zz = det(zb);
        let ssr = ss.sqrt();
        let zzr = zz.sqrt();
        // Normalised points.
        let sbar: Vec<f64> = sb.iter().map(|v| v / ssr).collect();
        let zbar: Vec<f64> = zb.iter().map(|v| v / zzr).collect();
        let dot: f64 = if super::stable::active() {
            super::stable::dot_eft(&sbar, &zbar)
        } else {
            sbar.iter().zip(&zbar).map(|(a, b)| a * b).sum()
        };
        let gamma = ((1.0 + dot) / 2.0).sqrt();
        // wbar = (sbar + J zbar) / (2 gamma), J flips tail sign.
        let mut wbar = vec![0.0; d];
        wbar[0] = (sbar[0] + zbar[0]) / (2.0 * gamma);
        for k in 1..d {
            wbar[k] = (sbar[k] - zbar[k]) / (2.0 * gamma);
        }
        let eta = (ss / zz).powf(0.25);
        soc.push(SocScale { eta, wbar });
    }
    Scaling { l_w, l_winv, soc }
}

/// Jordan determinant `w0^2 - ||w1||^2`.
fn jdet(v: &[f64]) -> f64 {
    let tail: f64 = v[1..].iter().map(|a| a * a).sum();
    v[0] * v[0] - tail
}

/// Visits the upper-triangular (`row <= col`) sparsity pattern of the
/// block-diagonal `W^2` operator, in column-major order (matching CSC
/// layout): the orthant contributes one diagonal entry per row; each
/// SOC block contributes its dense `d x d` upper triangle, column by
/// column. `f(row, col, is_diagonal)` is called once per entry. Depends
/// only on block *dimensions*, not NT-scaling values -- builds the KKT
/// sparsity skeleton once, up front, independent of the per-iteration
/// values from [`Scaling::w2_values_col_major`] (kept in lockstep by
/// `conic_kkt_equivalence`). SOCs at or above [`SOC_BORDER_MIN_DIM`] are
/// skipped (see [`visit_border_pattern`]).
pub(super) fn visit_w2_pattern(blk: &Blocks, mut f: impl FnMut(usize, usize, bool)) {
    for i in 0..blk.l {
        f(i, i, true);
    }
    for (bi, &off) in blk.soc_offsets().iter().enumerate() {
        if blk.border_idx(bi).is_some() {
            continue;
        }
        let d = blk.soc[bi];
        for c in 0..d {
            for r in 0..=c {
                f(off + r, off + c, r == c);
            }
        }
    }
}

/// Dynamic-entry kind visited by [`visit_border_pattern`] (matches
/// [`Scaling::border_values`]'s order). The `usize` payload is the SOC's
/// `Blocks::border_idx`, `0`-based within that entry's own region
/// (`aux_u`/`aux_v` are numbered independently -- see [`Blocks`] for why
/// they live in different KKT halves).
pub(super) enum BorderEntryKind {
    /// Diagonal `dz` entry: value `-eta^2`.
    Diag,
    /// Dense coupling to the `aux_u` column `idx`: value `eta*sqrt(2)*wbar[k]`.
    CouplingU(usize),
    /// Sparse (single-row) coupling to the `aux_v` column `idx`: value `eta*sqrt(2)`.
    CouplingV(usize),
}

/// Visits the *dynamic* (per-iteration-varying) entries of the
/// rank-1-border representation for SOCs at or above
/// [`SOC_BORDER_MIN_DIM`]: per cone (dimension `d`, row offset `off`,
/// border index `idx`), in order, `d` `Diag` entries at rows `off+k`,
/// `d` `CouplingU(idx)` entries at rows `off+k`, and `1` `CouplingV(idx)`
/// entry at row `off` (column implied by `kind`; placement is
/// `kkt::build_skeleton`'s job). Skips the static `+1`/`-1` corners
/// (materialized once by the caller).
///
/// Depends only on block dimensions, not NT-scaling values -- mirrors
/// [`visit_w2_pattern`]'s role for the dense path; must stay in lockstep
/// with [`Scaling::border_values`] (checked by
/// `conic_kkt_direction_matches_dense_schur_oracle` case
/// `single_large_soc_border` and `soc_border_expansion_matches_dense_w2`).
pub(super) fn visit_border_pattern(blk: &Blocks, mut f: impl FnMut(usize, BorderEntryKind)) {
    for (bi, &off) in blk.soc_offsets().iter().enumerate() {
        let Some(idx) = blk.border_idx(bi) else {
            continue;
        };
        let d = blk.soc[bi];
        for k in 0..d {
            f(off + k, BorderEntryKind::Diag);
        }
        for k in 0..d {
            f(off + k, BorderEntryKind::CouplingU(idx));
        }
        f(off, BorderEntryKind::CouplingV(idx));
    }
}

impl Scaling {
    /// Values of the block-diagonal `W^2` operator's upper triangle, in
    /// the same column-major order as [`visit_w2_pattern`].
    ///
    /// Orthant entries are `w_i^2`. Each SOC block uses the
    /// quadratic-representation closed form `W^2 = P(w) = 2 w w^T -
    /// jdet(w) J` (`w = eta * wbar`, `J = diag(1,-1,...,-1)`; Faraut &
    /// Koranyi 1994, Alizadeh & Goldfarb 2003 Sec. 2), cross-checked
    /// against `apply_soc`'s arrow+rank-one form by
    /// `nt_scaling_soc_w_squared_matches_quadratic_representation`. This
    /// gives each `(row, col)` entry directly, `O(d^2)` total per block
    /// (dense by design -- a single huge SOC is out of scope here, see
    /// [`border_values`]). SOCs at or above [`SOC_BORDER_MIN_DIM`] are
    /// skipped (matches [`visit_w2_pattern`]'s skip).
    pub(super) fn w2_values_col_major(&self, blk: &Blocks) -> Vec<f64> {
        // Capacity over *dense-path* cones only -- a border cone's `d(d+1)/2`
        // would put the huge-SOC case right back at the O(d^2) allocation
        // this representation exists to avoid.
        let dense_cap: usize = blk
            .soc
            .iter()
            .enumerate()
            .filter(|&(bi, _)| blk.border_idx(bi).is_none())
            .map(|(_, &d)| d * (d + 1) / 2)
            .sum();
        let mut out = Vec::with_capacity(blk.l + dense_cap);
        for i in 0..blk.l {
            out.push(self.l_w[i] * self.l_w[i]);
        }
        for (bi, _) in blk.soc_offsets().iter().enumerate() {
            if blk.border_idx(bi).is_some() {
                continue;
            }
            let d = blk.soc[bi];
            let sc = &self.soc[bi];
            let w: Vec<f64> = sc.wbar.iter().map(|v| v * sc.eta).collect();
            static WDET: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
            // F1 (OTSPOT_Q153_F1): the recomputed det_w goes through the
            // same certified kernel as jdet(s)/jdet(z) (a2b B5 lesson 3:
            // the det_w re-evaluation is the third F1 application site).
            let det_w = match WDET
                .get_or_init(|| std::env::var("Q153_WDET").ok())
                .as_deref()
            {
                Some("eta") | Some("fused") => sc.eta * sc.eta,
                Some("compensated") => jdet_compensated(&w),
                _ if super::stable::active() => super::stable::jdet_stable(&w),
                _ => w[0] * w[0] - w[1..].iter().map(|v| v * v).sum::<f64>(),
            };
            for c in 0..d {
                for r in 0..=c {
                    let j_rc = if r != c {
                        0.0
                    } else if r == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    if matches!(WDET.get().unwrap().as_deref(), Some("fused")) {
                        out.push((2.0 * w[r]).mul_add(w[c], -det_w * j_rc));
                    } else {
                        out.push(2.0 * w[r] * w[c] - det_w * j_rc);
                    }
                }
            }
        }
        out
    }

    /// Values of the rank-1-border representation's *dynamic* entries, in
    /// [`visit_border_pattern`]'s order: exact expansion `W^2 = eta^2 (I +
    /// u u^T - v v^T)`, `u = sqrt(2) wbar`, `v = sqrt(2) e0`, from `W^2 =
    /// 2 w w^T - jdet(w) J` (`w = eta*wbar`, `jdet(w) = eta^2`) and `J =
    /// 2 e0 e0^T - I` (matches [`w2_values_col_major`]'s `J`; verified vs
    /// dense in `soc_border_expansion_matches_dense_w2`).
    ///
    /// The `-W^2` KKT block stores `-eta^2 I` directly; the rank-1 terms
    /// re-inject via Schur elimination of `aux_u` (corner `+1`, column
    /// `eta*sqrt(2)*wbar`, contributes `-eta^2 u u^T`) and `aux_v` (corner
    /// `-1`, entry `eta*sqrt(2)`, contributes `+eta^2 v v^T`) -- the only
    /// sign pair whose Schur complement reproduces `-W^2` (others off by
    /// `O(1)`), forced by `-W^2`'s negative-definiteness relative to
    /// `eta^2 I`.
    pub(super) fn border_values(&self, blk: &Blocks) -> Vec<f64> {
        const SQRT_2: f64 = std::f64::consts::SQRT_2;
        let mut out = Vec::new();
        for (bi, _) in blk.soc_offsets().iter().enumerate() {
            if blk.border_idx(bi).is_none() {
                continue;
            }
            let d = blk.soc[bi];
            let sc = &self.soc[bi];
            let eta = sc.eta;
            for _ in 0..d {
                out.push(-eta * eta);
            }
            for k in 0..d {
                out.push(eta * SQRT_2 * sc.wbar[k]);
            }
            out.push(eta * SQRT_2);
        }
        out
    }
}

fn jdet_compensated(v: &[f64]) -> f64 {
    let mut sum = v[0] * v[0];
    let mut corr = v[0].mul_add(v[0], -sum);
    for &x in &v[1..] {
        let term = -x * x;
        let next = sum + term;
        let recovered = next - sum;
        corr += (sum - (next - recovered)) + (term - recovered);
        corr += (-x).mul_add(x, -term);
        sum = next;
    }
    sum + corr
}
