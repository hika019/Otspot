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
        for &d in &cone.soc {
            if d >= SOC_BORDER_MIN_DIM {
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
        let lam = &lambda[off..off + d];
        let vb = &v[off..off + d];
        // Scale-safe evaluation (#153 §4-4): `rho` scales as 2^(2*el) and
        // the numerator as 2^(el + ev) under exact power-of-two prescaling
        // `lambda -> 2^-el lambda_n`, `v -> 2^-ev v_n`, so the ratio — and
        // likewise `u1 = (v1 - u0 l1)/l0` — carries exactly `2^(ev - el)`.
        // Un-scaled, a block at `2^400` scale gives `rho = inf` and the
        // quotient silently collapses to `0`/NaN although `u` is
        // representable. Non-finite inputs keep the raw slices and
        // propagate their non-finiteness unchanged (mirrors [`nt_scaling`]).
        let (el, ln) = scale_to_unit(lam).unwrap_or((0, lam.to_vec()));
        let (ev, vn) = scale_to_unit(vb).unwrap_or((0, vb.to_vec()));
        let l0 = ln[0];
        // Arrow(lambda) = [[l0, l1^T],[l1, l0 I]].
        // rho = l0^2 - ||l1||^2 (Jordan determinant, compensated — see
        // [`jdet`]; lambda near the cone boundary makes rho cancelling).
        let rho = jdet(&ln);
        // u0 = (l0 v0 - l1^T v1) / rho — the numerator is the Lorentz inner
        // product of the two blocks, compensated for the same reason (it
        // enters every corrector's Newton rhs).
        let l1v1 = lorentz_dot(&ln, &vn);
        let u0 = l1v1 / rho;
        let restore = ev - el;
        u[off] = mul_pow2(u0, restore);
        // u1 = (v1 - (l1/l0)*(v0 - u0*?...)) closed form:
        // From l0*u1 + u0*l1 = v1  =>  u1 = (v1 - u0*l1)/l0 (in the scaled
        // band; the exact `2^(ev - el)` factor is restored per component).
        for k in 1..d {
            let u1 = (vn[k] - u0 * ln[k]) / l0;
            u[off + k] = mul_pow2(u1, restore);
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
        // f(a) = (w0+a dw0)^2 - ||w1+a dw1||^2 >= 0 and (w0 + a dw0) >= 0.
        let d = blk.soc[bi];
        let w0 = w[off];
        let dw0 = dw[off];
        if let Some(r) = soc_exit_step(&w[off..off + d], &dw[off..off + d]) {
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

/// First-exit step of one SOC block: the smallest `t >= 0` with
/// `jdet(w + t dw) < 0` (0 when the point is on/outside and decreasing),
/// or `None` when the ray never leaves the cone.
///
/// The coefficients `aa = jdet(dw)`, `bb = 2 w•dw`, `cc = jdet(w)` scale as
/// the *square* of the block magnitudes, so forming them directly overflows
/// (-> NaN roots, silently unconstrained) or underflows past any absolute
/// degeneracy test for representable inputs (`w`, `dw` of magnitude `2^300`
/// give coefficients of `2^600`). Rescaling `w`/`dw` by exact powers of two
/// (`2^e w`, `2^e dw` never round) leaves the *ray* untouched, so the root is
/// recovered exactly by `t' * 2^(ew - edw)`: the answer is invariant under
/// scaling `w` and `dw` by any representable factors, for every dimension.
/// Lorentz inner products are compensated ([`lorentz_dot`]) so a point
/// strictly interior down to its last ulps keeps `cc > 0` instead of
/// rounding onto the boundary. A non-finite component (corrupted direction)
/// yields `Some(0)`: fail closed, never an unconstrained `cap`.
fn soc_exit_step(w: &[f64], dw: &[f64]) -> Option<f64> {
    let (ew, wn) = match scale_to_unit(w) {
        Some(v) => v,
        None => return Some(0.0),
    };
    let (edw, dwn) = match scale_to_unit(dw) {
        Some(v) => v,
        None => return Some(0.0),
    };
    let aa = lorentz_dot(&dwn, &dwn);
    let bb = 2.0 * lorentz_dot(&wn, &dwn);
    let cc = lorentz_dot(&wn, &wn);
    first_exit_step(aa, bb, cc).map(|t| mul_pow2(t, ew - edw))
}

/// Exponent `e` of the power-of-two unit scale of a positive finite `x`:
/// `x = m * 2^e` with `m in [0.5, 1)` (the frexp exponent, via the biased
/// exponent field; subnormals are normalized first by two exact `2^540`
/// steps, which neither overflows nor loses bits).
fn unit_scale_exponent(x: f64) -> i32 {
    const EXP_BIAS: i32 = 1023;
    const STEP: i32 = 540;
    let biased = ((x.to_bits() >> 52) & 0x7ff) as i32;
    if biased > 0 {
        biased - EXP_BIAS + 1
    } else {
        let y = x * 2f64.powi(STEP) * 2f64.powi(STEP);
        (((y.to_bits() >> 52) & 0x7ff) as i32 - EXP_BIAS + 1) - 2 * STEP
    }
}

/// `v * 2^shift` with the exact-rounding semantics of `ldexp`: a single
/// exact multiplication whenever the true product is representable (every
/// `|shift| <= 1074` power of two is), and a saturating staged product
/// (through `inf`/`0`) beyond it — only used where the saturated answer is
/// the contractually correct one.
fn mul_pow2(v: f64, shift: i32) -> f64 {
    const STEP: i32 = 540;
    let mut out = v;
    let mut s = shift;
    while s.abs() > STEP {
        let d = s.clamp(-STEP, STEP);
        out *= 2f64.powi(d);
        s -= d;
    }
    if s != 0 {
        out *= 2f64.powi(s);
    }
    out
}

/// `x` rescaled so its max-abs component is in `[0.5, 1)` by an exact power
/// of two; returns that exponent (`x == x' * 2^e` exactly — scaling by a
/// power of two never rounds; components underflowing to 0 contribute less
/// than one ulp of the squares) and the scaled copy. `None` on non-finite
/// input (see [`soc_exit_step`]); the all-zero vector keeps exponent 0.
fn scale_to_unit(x: &[f64]) -> Option<(i32, Vec<f64>)> {
    let mut max = 0.0_f64;
    for &v in x {
        if !v.is_finite() {
            return None;
        }
        max = max.max(v.abs());
    }
    let e = if max == 0.0 {
        0
    } else {
        unit_scale_exponent(max)
    };
    let scaled = if e == 0 {
        x.to_vec()
    } else {
        x.iter().map(|&v| mul_pow2(v, -e)).collect()
    };
    Some((e, scaled))
}

/// Largest `x` such that `a t^2 + b t + c >= 0` on all of `[0, x]` (the
/// first sign change of the cone-membership quadratic along the step), or
/// `None` when that holds for every `t >= 0`. Inputs come from
/// [`soc_exit_step`] normalized, so the case splits are exact and need no
/// eps floor. `c <= 0` (on/outside the cone, e.g. an iterate one rounding
/// off the boundary after `0.99 * max_step` steps): the answer is the exact
/// one for that `c` — `0` if outside, or on the boundary with `f` decreasing
/// (`b < 0`, or `b = 0` with `a < 0`); else the escape root `-b/a` (`a < 0`)
/// or `None`. For `c > 0`, `a == 0` is the only linear case — a near-zero
/// `a` must not be replaced by its linear limit, which overshoots the true
/// root and steps out of the cone. The two quadratic roots come from the
/// cancellation-free pair `q = -(b + sign(b) sqrt(disc)) / 2`, `x = q / a`,
/// `x = c / q` (the naive `(-b ± sqrt(disc)) / 2a` loses every digit of the
/// small root when `b^2 >> |4 a c|`).
fn first_exit_step(a: f64, b: f64, c: f64) -> Option<f64> {
    if c < 0.0 || (c == 0.0 && (b < 0.0 || (b == 0.0 && a < 0.0))) {
        return Some(0.0);
    }
    if c == 0.0 {
        return (a < 0.0).then(|| -b / a);
    }
    if a == 0.0 {
        if b == 0.0 {
            return None;
        }
        let x = -c / b;
        return (x > 0.0).then_some(x);
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return None;
    }
    let q = -0.5 * (b + disc.sqrt().copysign(b));
    let mut best: Option<f64> = None;
    let mut consider = |r: f64| {
        if r > 0.0 {
            best = Some(best.map_or(r, |b0| b0.min(r)));
        }
    };
    consider(q / a);
    if q != 0.0 {
        consider(c / q);
    }
    best
}

/// Lorentz inner product `x0 y0 - sum_k x_k y_k` with compensated
/// (Ogita--Rump--Oishi `Dot2`) accumulation: every product is split exactly
/// by an FMA and every partial sum by `TwoSum`, so the result behaves as if
/// computed in twice the working precision and rounded once. Its error is
/// bounded by `eps |x'y| + gamma_n^2 |x|'|y|` (`x'y` the exact value,
/// `gamma_n ~ n eps`): relative to the value itself as long as the
/// cancellation `|x|'|y| / |x'y|` stays below `~1/(n^2 eps)`, instead of the
/// `eps |x|'|y|` of plain accumulation.
///
/// Contract: `x` and `y` non-empty of equal length (checked by a
/// `debug_assert`; `release` truncates to the shorter slice) with every
/// component product representable in `f64`. Out of contract — non-finite
/// components, or products overflowing `f64` — the value is non-finite too:
/// each product is IEEE-exact, so inf/NaN propagates through the
/// compensation and the kernel can never silently reassemble a plausible
/// finite number (callers must pre-scale, cf. the unit-band normalization in
/// [`soc_exit_step`], or reject such inputs). This is the shared
/// out-of-contract behaviour asserted for every [`jdet`]-based quantity.
fn lorentz_dot(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let (mut sum, mut err) = two_prod(x[0], y[0]);
    for (&xk, &yk) in x[1..].iter().zip(&y[1..]) {
        let (p, p_err) = two_prod(-xk, yk);
        let (s, s_err) = two_sum(sum, p);
        sum = s;
        err += s_err + p_err;
    }
    sum + err
}

/// Error-free product: `a * b = hi + lo` exactly.
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let hi = a * b;
    (hi, a.mul_add(b, -hi))
}

/// Plain Euclidean inner product with the same [`lorentz_dot`] Dot2
/// compensation (no sign flip): used where the cancelling sum is the
/// Euclidean one (the NT `gamma` dot), not the Lorentz one. Same error
/// bound and same out-of-contract (non-finite) propagation.
fn euclid_dot(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let (mut sum, mut err) = two_prod(x[0], y[0]);
    for (&xk, &yk) in x[1..].iter().zip(&y[1..]) {
        let (p, p_err) = two_prod(xk, yk);
        let (s, s_err) = two_sum(sum, p);
        sum = s;
        err += s_err + p_err;
    }
    sum + err
}

/// Error-free sum (Knuth): `a + b = hi + lo` exactly.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let hi = a + b;
    let bb = hi - a;
    (hi, (a - (hi - bb)) + (b - bb))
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
///
/// Numerical contract (#153 §4-2/§4-4; audit trail:
/// `docs/investigations/issue153/l6/nt_range_audit.md`): inputs are the
/// block components of cone-interior iterates. Exact-range safe — no
/// intermediate over/underflows before the *true* output leaves the f64
/// range; beyond that it saturates to `inf`/`0`, and non-finite inputs
/// propagate untouched. Per intermediate: orthant `sqrt(s)/sqrt(z)` (split
/// to skip the `s/z` ratio); SOC `jdet`/`gamma`-dot evaluated after an exact
/// power-of-two unit-band rescaling with the exponent restored (ratio-free
/// fourth root in [`nt_scaling`], `2^(ev-el)` factor in [`jdiv`], Dot2
/// compensation in [`euclid_dot`]); `apply_soc` and `border_values` compose
/// only *output-scale* products, ordered so every intermediate is bounded by
/// the entry itself (`(eta * wbar) * sqrt(2)`). Residual, documented rather
/// than floored: `apply_soc`'s unit-band bracket can overflow when the *rhs*
/// `v` alone exceeds `~2^(1023-26)` against a small `eta`, and `jdet`/dot
/// garbage below the Dot2 resolution of near-boundary inputs surfaces as
/// non-finite values — the KKT health probe rejects those (`NumericalError`),
/// never a silently relaxed/capped iterate. Convention note: `wbar`/`dot`
/// use the plus-sign Arrow product (as in [`jprod`]/[`jdiv`],
/// `x0 y0 + x1ᵀ y1`), while the determinant-side quantities use the
/// Minkowski `jdet` — the two conventions coexist by design and must not be
/// conflated.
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
    // Orthant: diagonal. `sqrt(s/z)` evaluated as `sqrt(s)/sqrt(z)`: the
    // ratio `s/z` overflows/underflows long before the true scaling does
    // (s = 2^600, z = 2^-600 gives ratio 2^1200 = inf while w = 2^600 is
    // perfectly representable); the split form saturates only when w itself
    // leaves the f64 range.
    for i in 0..blk.l {
        let wi = s[i].sqrt() / z[i].sqrt();
        l_w[i] = wi;
        l_winv[i] = 1.0 / wi;
    }
    let offs = blk.soc_offsets();
    let mut soc = Vec::with_capacity(blk.soc.len());
    for (bi, &off) in offs.iter().enumerate() {
        let d = blk.soc[bi];
        let sb = &s[off..off + d];
        let zb = &z[off..off + d];
        // Scale-safe evaluation (#153 §4-2). `sbar = s / sqrt(jdet(s))` is
        // invariant under the exact power-of-two rescaling `s -> s * 2^-e`
        // (the factors cancel identically), and
        // `eta = (jdet(s)/jdet(z))^{1/4} = (ssn/zsn)^{1/4} * 2^((se-ze)/2)`.
        // Computing the un-scaled forms instead hits `jdet(s) = inf` at
        // 2^600-scale blocks and `(ss/zz)` overflow at ratio 2^1600 while
        // the true `eta` is representable — silently poisoning every NT
        // iterate whose pair spans a wide scaling range. Non-finite inputs
        // bypass the rescaling and propagate their non-finiteness unchanged.
        let (se, sn) = scale_to_unit(sb).unwrap_or((0, sb.to_vec()));
        let (ze, zn) = scale_to_unit(zb).unwrap_or((0, zb.to_vec()));
        let ss = jdet(&sn);
        let zz = jdet(&zn);
        let ssr = ss.sqrt();
        let zzr = zz.sqrt();
        // Normalised points (invariant to the rescalings above).
        let sbar: Vec<f64> = sn.iter().map(|v| v / ssr).collect();
        let zbar: Vec<f64> = zn.iter().map(|v| v / zzr).collect();
        // Compensated dot *before* normalisation (#153 §4-4): forming
        // `dot` from the rounded `sbar`/`zbar` measures the rounded points,
        // whose rounding errors (~`2 d eps |sbar|^2` in the induced
        // `jdet(sbar)`) exceed the `dot ~ 1` they should reproduce for
        // boundary-layer pairs — plain or compensated summation both return
        // garbage (measured `dot = -1.93` for a strictly interior mirror
        // pair with `jdet ~ 2^-55`, sentinel
        // `nt_scaling_near_boundary_dot_is_compensated`). The unit-band
        // inputs `sn`/`zn` are the exact operands: `euclid_dot` there has
        // Dot2 error `~gamma_d^2 eps * |sn||zn|` (absolute `~1e-32` in the
        // band), so one correctly-rounded division by `ssr * zzr` (never
        // subnormal: `ssr, zzr >= sqrt(2^-104)`) returns `dot >= 1 - 2^-51`
        // for every representable interior pair — `gamma` can no longer
        // reach NaN from interior inputs, no floor needed.
        let dot = euclid_dot(&sn, &zn) / (ssr * zzr);
        let gamma = ((1.0 + dot) / 2.0).sqrt();
        // wbar = (sbar + J zbar) / (2 gamma), J flips tail sign.
        let mut wbar = vec![0.0; d];
        wbar[0] = (sbar[0] + zbar[0]) / (2.0 * gamma);
        for k in 1..d {
            wbar[k] = (sbar[k] - zbar[k]) / (2.0 * gamma);
        }
        // Fourth root per factor (two exact-range sqrt steps, no ratio
        // intermediate), then the 2^((se-ze)/2) restoration: exact split
        // into an integer power of two times 1 or sqrt(2).
        let k = se - ze;
        let half = (k - (k & 1)) / 2;
        let odd = (k & 1) != 0;
        let mut eta = mul_pow2(ssr.sqrt() / zzr.sqrt(), half);
        if odd {
            eta *= std::f64::consts::SQRT_2;
        }
        soc.push(SocScale { eta, wbar });
    }
    Scaling { l_w, l_winv, soc }
}

/// Jordan determinant `w0^2 - ||w1||^2`, evaluated with the compensated
/// [`lorentz_dot`] (contract below).
///
/// Compensation is not cosmetic here: every downstream feasibility test
/// (`is_in_interior`, the cone-residual diagnostics, [`nt_scaling`]) branches
/// on the SIGN of this value, and near the boundary the cancellation
/// `w0^2 - ||w1||^2` leaves a result of the same magnitude as the rounding
/// error of naive accumulation — exactly the band where a false sign turns a
/// healthy iterate into a spurious `NumericalError` (issue #153).
pub(super) fn jdet(v: &[f64]) -> f64 {
    lorentz_dot(v, v)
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
            let det_w = w[0] * w[0] - w[1..].iter().map(|v| v * v).sum::<f64>();
            for c in 0..d {
                for r in 0..=c {
                    let j_rc = if r != c {
                        0.0
                    } else if r == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    out.push(2.0 * w[r] * w[c] - det_w * j_rc);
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
                // `(eta * wbar) * sqrt(2)`, not `(eta * sqrt(2)) * wbar`:
                // the leading product `eta * sqrt(2)` overflows for
                // `eta > 2^1023.5` even when the true entry
                // `eta * sqrt(2) * wbar[k]` (or `0` when `wbar[k] = 0`) is
                // representable; the reordered form saturates only when the
                // entry itself leaves the range (sentinel:
                // `border_values_sqrt2_factor_applied_last`).
                out.push((eta * sc.wbar[k]) * SQRT_2);
            }
            out.push(eta * SQRT_2);
        }
        out
    }
}
