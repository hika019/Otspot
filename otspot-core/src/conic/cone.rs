//! Jordan-algebra operations and Nesterov--Todd scaling for the cone
//! `K = R_+^l x Q_{m_1} x ... x Q_{m_k}`.

use super::ConeSpec;

/// Ranges of each block in a length-`m` conic vector, plus the auxiliary
/// (border) variable layout: every second-order cone contributes one
/// `aux_u`/`aux_v` pair (see [`visit_border_pattern`]), indexed by the cone's
/// position, split across KKT halves by quasidefinite diagonal sign: `aux_u`
/// (corner `+1`) joins `dx` in the positive-definite half, `aux_v` (corner
/// `-1`) joins `dz` in the negative-definite half --
/// `kkt::build_skeleton`'s column layout is `[dx, aux_u | dy, dz, aux_v]`.
pub(super) struct Blocks {
    pub l: usize,
    pub soc: Vec<usize>,
    offs: Vec<usize>,
}

impl Blocks {
    pub fn new(cone: &ConeSpec) -> Self {
        let mut offs = Vec::with_capacity(cone.soc.len());
        let mut o = cone.l;
        for &d in &cone.soc {
            offs.push(o);
            o += d;
        }
        Blocks {
            l: cone.l,
            soc: cone.soc.clone(),
            offs,
        }
    }

    /// Start offsets of each second-order cone within `[l..m)`.
    pub fn soc_offsets(&self) -> &[usize] {
        &self.offs
    }

    pub fn dim(&self) -> usize {
        self.l + self.soc.iter().sum::<usize>()
    }

    /// Number of border auxiliary pairs (one `aux_u` + one `aux_v` per
    /// second-order cone).
    pub(super) fn n_border(&self) -> usize {
        self.soc.len()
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
        // Arrow(lambda) = [[l0, l1^T],[l1, l0 I]].
        // rho = l0^2 - ||l1||^2 (Jordan determinant).
        let rho = jdet(&lambda[off..off + d]);
        // u0 = (l0 v0 - l1^T v1) / rho
        u[off] = lorentz_dot(&lambda[off..off + d], &v[off..off + d]) / rho;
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
        let wb = &w[off..off + d];
        let dwb = &dw[off..off + d];
        let aa = lorentz_dot(dwb, dwb);
        let bb = 2.0 * lorentz_dot(wb, dwb);
        let cc = jdet(wb);
        // Smallest positive root of aa*a^2 + bb*a + cc = 0 bounds alpha.
        let root = first_exit_step(aa, bb, cc);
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

/// Largest `x` such that `a t^2 + b t + c >= 0` on all of `[0, x]` (the
/// first sign change of the cone-membership quadratic along the step), or
/// `None` when that holds for every `t >= 0`.
///
/// `c` is the Lorentz determinant of the current point, evaluated with
/// [`lorentz_dot`]; a strictly interior point has `c > 0` mathematically, but
/// `s += alpha ds` with `alpha = 0.99 * max_step` can land within a few ulps
/// of the boundary and round to `c <= 0` (measured: `c = -6.6e-7` after a
/// step to relative `1e-16` of the boundary). The point is then no further
/// than rounding from the boundary, so the answer is the exact one for that
/// `c`: `0` if `c < 0` (outside) or if `c = 0` and `f` decreases
/// (`b < 0`, or `b = 0` with `a < 0`), else the exit root `-b/a` (`a < 0`) or
/// `None`. For `c > 0` the cases are exact (`a == 0` is the only linear case)
/// and the roots come from the cancellation-free pair `q = -(b +
/// sign(b) sqrt(disc)) / 2`, `x = q / a`, `x = c / q`: a near-zero `a` (step
/// nearly along the cone boundary) must not be replaced by its linear limit,
/// which overshoots the true root and steps out of the cone.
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
        let ss = jdet(sb);
        let zz = jdet(zb);
        let ssr = ss.sqrt();
        let zzr = zz.sqrt();
        // Normalised points.
        let sbar: Vec<f64> = sb.iter().map(|v| v / ssr).collect();
        let zbar: Vec<f64> = zb.iter().map(|v| v / zzr).collect();
        let dot: f64 = sbar.iter().zip(&zbar).map(|(a, b)| a * b).sum();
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

/// Jordan determinant `v0^2 - ||v1||^2`, evaluated without cancellation
/// error (see [`lorentz_dot`]): strictly interior points can sit within
/// `1e-16` of the boundary relative to `v0^2`, where the naive difference
/// rounds to zero or below and turns the NT normalisation `v / sqrt(jdet)`
/// into inf/NaN.
pub(super) fn jdet(v: &[f64]) -> f64 {
    lorentz_dot(v, v)
}

/// Lorentz inner product `x0 y0 - sum_k x_k y_k` with compensated
/// (Ogita--Rump--Oishi `Dot2`) accumulation: every product is split exactly
/// by an FMA and every partial sum by `TwoSum`, so the result behaves as if
/// computed in twice the working precision and rounded once. Its error is
/// bounded by `eps |x'y| + gamma_n^2 |x|'|y|` (`x'y` the exact value,
/// `gamma_n ~ n eps`): relative to the value itself as long as the
/// cancellation `|x|'|y| / |x'y|` stays below `~1/(n^2 eps)`, instead of the
/// `eps |x|'|y|` of plain accumulation.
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

/// Error-free sum (Knuth): `a + b = hi + lo` exactly.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let hi = a + b;
    let bb = hi - a;
    (hi, (a - (hi - bb)) + (b - bb))
}

/// Dynamic-entry kind visited by [`visit_border_pattern`] (matches
/// [`Scaling::border_values`]'s order). The `usize` payload is the SOC's
/// block index, which doubles as its `aux_u`/`aux_v` index (`0`-based within
/// each region -- see [`Blocks`] for why they live in different KKT halves).
pub(super) enum BorderEntryKind {
    /// Diagonal `dz` entry: value `-eta^2`.
    Diag,
    /// Dense coupling to the `aux_u` column `idx`: value `eta*sqrt(2)*wbar[k]`.
    CouplingU(usize),
    /// Sparse (single-row) coupling to the `aux_v` column `idx`: value `eta*sqrt(2)`.
    CouplingV(usize),
}

/// Visits the *dynamic* (per-iteration-varying) entries of the rank-1-border
/// representation of every second-order cone's `W^2`: per cone (dimension
/// `d`, row offset `off`, index `idx`), in order, `d` `Diag` entries at rows
/// `off+k`, `d` `CouplingU(idx)` entries at rows `off+k`, and `1`
/// `CouplingV(idx)` entry at row `off` (column implied by `kind`; placement
/// is `kkt::build_skeleton`'s job). Skips the static `+1`/`-1` corners
/// (materialized once by the caller).
///
/// Depends only on block dimensions, not NT-scaling values; must stay in
/// lockstep with [`Scaling::border_values`] (checked by
/// `conic_kkt_direction_matches_dense_schur_oracle`).
pub(super) fn visit_border_pattern(blk: &Blocks, mut f: impl FnMut(usize, BorderEntryKind)) {
    for (idx, &off) in blk.soc_offsets().iter().enumerate() {
        let d = blk.soc[idx];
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
    /// Orthant diagonal of `W^2` (`w_i^2`), one entry per orthant row.
    pub(super) fn orthant_w2_values(&self) -> Vec<f64> {
        self.l_w.iter().map(|w| w * w).collect()
    }

    /// Values of the rank-1-border representation's *dynamic* entries, in
    /// [`visit_border_pattern`]'s order: the expansion `W^2 = eta^2 (I + u
    /// u^T - v v^T)`, `u = sqrt(2) wbar`, `v = sqrt(2) e0`, from `W^2 = 2 w
    /// w^T - jdet(w) J` (`w = eta*wbar`, `jdet(w) = eta^2`) and `J = 2 e0
    /// e0^T - I`.
    ///
    /// The `-W^2` KKT block stores `-eta^2 I` directly; the rank-1 terms
    /// re-inject via Schur elimination of `aux_u` (corner `+1`, column
    /// `eta*sqrt(2)*wbar`, contributes `-eta^2 u u^T`) and `aux_v` (corner
    /// `-1`, entry `eta*sqrt(2)`, contributes `+eta^2 v v^T`) -- the only
    /// sign pair whose Schur complement reproduces `-W^2` (others off by
    /// `O(1)`), forced by `-W^2`'s negative-definiteness relative to
    /// `eta^2 I`.
    ///
    /// The two expressions are equal in exact arithmetic but not in `f64`:
    /// `W^2` has eigenvalues `eta^2 (wbar0 +- |wbar1|)^2` and `eta^2`, so
    /// near the boundary (`wbar0 >> 1`) its smallest eigenvalue
    /// `~eta^2 / (4 wbar0^2)` falls below the rounding error `eps * 2 wbar0^2
    /// eta^2` of the entries of the materialised dense matrix, which then
    /// factors as an indefinite matrix. The border entries carry only
    /// `O(eps * sqrt(kappa))` error, *provided each `aux` is eliminated after
    /// its cone's `dz` rows* (eliminating it first reconstitutes the dense
    /// Schur complement); `kkt::aux_behind_last_dz` enforces that order.
    pub(super) fn border_values(&self, blk: &Blocks) -> Vec<f64> {
        const SQRT_2: f64 = std::f64::consts::SQRT_2;
        let mut out = Vec::new();
        for (bi, &d) in blk.soc.iter().enumerate() {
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
