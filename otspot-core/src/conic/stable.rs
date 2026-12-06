//! Issue #153 L5 candidate F1: numerically stable `jdet` / dot / boundary-root
//! kernels, gated by `OTSPOT_Q153_F1=1` (diagnostic branch only).
//!
//! Design source: `evidence/issue153/l45/a2b/math_report.md` Part B (d′):
//! every product is split error-free with `TwoProd` (fma), the high parts are
//! summed with a Neumaier compensation, the low parts are summed likewise,
//! and the three final merges produce a verified backward-error bound `err`
//! with `|jdet_true − j| <= err`. When the bound covers the value
//! (`|j| <= err`, the ulp band where the f64 evaluation cannot certify the
//! sign), evaluation switches to an *exact integer* computation over the
//! stored f64 bit patterns: a deterministic limb-integer sum of the exact
//! products, converted to f64 with round-to-nearest. The switch condition is
//! the backward-error bound itself — no absolute clamp, no fixed epsilon.
//!
//! The boundary quadratic root (`cone::smallest_positive_root`) is replaced
//! by the `q`-formula with a double-double discriminant and a *relative*
//! degeneracy threshold `8·u·(|aa|+|bb|+|cc|)`, removing the absolute
//! `1e-14` threshold whose scale-dependence was measured in `B6` (96.7% of
//! verdicts flipped under a `2⁻³⁰` rescaling of the same geometric problem).
//!
//! All counters are process-wide atomics; `counters_line()` is printed once
//! per solve when the flag is active (`ipm.rs`).

use std::cmp::Ordering as Cmp;
use std::sync::atomic::{AtomicU64, Ordering};

/// Machine epsilon 2⁻⁵² (matches the a2b reference convention `u = 2⁻⁵²`).
const U: f64 = f64::EPSILON;
/// Half ulp at 1.0 (2⁻⁵³), the true unit round-off.
const U2: f64 = 0.5 * f64::EPSILON;

/// `OTSPOT_Q153_F1=1` (read once, process-wide).
pub(super) fn active() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OTSPOT_Q153_F1").is_ok_and(|v| v == "1"))
}

/// F1 telemetry. `JDET_EXACT` counts the adaptive exact-integer fallback.
static JDET_CALLS: AtomicU64 = AtomicU64::new(0);
static JDET_EXACT: AtomicU64 = AtomicU64::new(0);
static JDET_NONFINITE_IN: AtomicU64 = AtomicU64::new(0);
static ROOT_CALLS: AtomicU64 = AtomicU64::new(0);
static ROOT_LINEAR: AtomicU64 = AtomicU64::new(0);

/// One-line summary for stderr (issue #153 evidence).
pub(super) fn counters_line() -> String {
    let jc = JDET_CALLS.load(Ordering::Relaxed);
    let jx = JDET_EXACT.load(Ordering::Relaxed);
    format!(
        "jdet_calls={jc} jdet_exact_fallback={jx} ({:.4}%) nonfinite_in={} root_calls={} root_linear={}",
        if jc > 0 {
            100.0 * jx as f64 / jc as f64
        } else {
            0.0
        },
        JDET_NONFINITE_IN.load(Ordering::Relaxed),
        ROOT_CALLS.load(Ordering::Relaxed),
        ROOT_LINEAR.load(Ordering::Relaxed),
    )
}

/// Print the F1 telemetry line to stderr (called once per solve when the
/// flag is on; kept as a function so the crate's `print_stderr` deny is
/// excused only for this env-gated diagnostic).
#[allow(clippy::print_stderr)] // env-gated diagnostic trace
pub(super) fn log_counters() {
    eprintln!("[q153f1] {}", counters_line());
}

/// Exact split `a*b = hi + lo` (valid for finite operands with a normal
/// product; overflow sets `lo = 0`, which makes the error bound blow up so
/// the exact fallback fires).
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let hi = a * b;
    if hi.is_finite() {
        (hi, a.mul_add(b, -hi))
    } else {
        (hi, 0.0)
    }
}

/// Knuth two-sum: exact `s + err = a + b` for finite operands.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// Neumaier compensated sum over an iterator; returns `(sum, compensation)`.
fn neumaier(xs: impl Iterator<Item = f64>) -> (f64, f64) {
    let mut s = 0.0f64;
    let mut c = 0.0f64;
    for t in xs {
        let t2 = s + t;
        c += if s.abs() >= t.abs() {
            (s - t2) + t
        } else {
            (t - t2) + s
        };
        s = t2;
    }
    (s, c)
}

/// EFT evaluation of `v0² − Σ v_k²` returning `(value, backward_err)` with
/// `|true − value| <= backward_err` on finite inputs. `NaN`/`inf` propagate
/// so `|j| > err` cannot hold and the exact path is chosen by the caller.
fn jdet_eft(v: &[f64]) -> (f64, f64) {
    let (hh, hl) = two_prod(v[0], v[0]);
    let mut his = Vec::with_capacity(v.len());
    let mut los = Vec::with_capacity(v.len());
    his.push(hh);
    los.push(hl);
    for &a in &v[1..] {
        let (h, l) = two_prod(a, a);
        his.push(-h);
        los.push(-l);
    }
    let (hi_sum, c1) = neumaier(his.into_iter());
    let (lo_sum, c2) = neumaier(los.into_iter());
    let (j1, e1) = two_sum(hi_sum, lo_sum);
    let (corr, e2) = two_sum(c1, c2);
    let (j2, e3) = two_sum(j1, corr);
    let val = j2 + e3;
    // `scale` = sum of |terms| (the head is positive by construction).
    let scale: Vec<f64> = v.iter().map(|a| a * a).collect();
    let (scale_sum, _) = neumaier(scale.into_iter());
    let err = 2.0 * U * val.abs()
        + 2.0 * U2 * (U * scale_sum)
        + e1.abs()
        + e2.abs()
        + e3.abs()
        + 4.0 * U * corr.abs();
    (val, err)
}

/// EFT evaluation of the signed dot `a0·b0 − Σ a_k·b_k` (boundary
/// coefficient `bb`). The ulp band of a non-integer form is resolved
/// downstream by the relative-threshold `q` path, so no exact fallback
/// applies to this kernel.
pub(super) fn dot_signed_eft(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let mut his = Vec::with_capacity(n);
    let mut los = Vec::with_capacity(n);
    let (h, l) = two_prod(a[0], b[0]);
    his.push(h);
    los.push(l);
    for i in 1..n {
        let (h, l) = two_prod(a[i], b[i]);
        his.push(-h);
        los.push(-l);
    }
    let (hi_sum, c1) = neumaier(his.into_iter());
    let (lo_sum, c2) = neumaier(los.into_iter());
    let (s1, _) = two_sum(hi_sum, lo_sum);
    let (corr, _) = two_sum(c1, c2);
    let (s2, e3) = two_sum(s1, corr);
    s2 + e3
}

/// EFT evaluation of the plain dot `Σ a_k·b_k` (NT `sbar·zbar` and other
/// plus-sign dots): TwoProd splits + Neumaier on hi/lo, value only.
pub(super) fn dot_eft(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let mut his = Vec::with_capacity(n);
    let mut los = Vec::with_capacity(n);
    for i in 0..n {
        let (h, l) = two_prod(a[i], b[i]);
        his.push(h);
        los.push(l);
    }
    let (hi_sum, c1) = neumaier(his.into_iter());
    let (lo_sum, c2) = neumaier(los.into_iter());
    let (s1, _) = two_sum(hi_sum, lo_sum);
    let (corr, _) = two_sum(c1, c2);
    let (s2, e3) = two_sum(s1, corr);
    s2 + e3
}

/// Decompose a finite `x` into `(m, e)` with `x = m · 2^e`, `|m| < 2^53`.
fn decompose(x: f64) -> Option<(i128, i32)> {
    if !x.is_finite() {
        return None;
    }
    if x == 0.0 {
        return Some((0, 0));
    }
    let bits = x.to_bits();
    let neg = bits >> 63 == 1;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = (bits & ((1u64 << 52) - 1)) as i128;
    let (m, e) = if exp == 0 {
        (frac, -1074)
    } else {
        ((1i128 << 52) | frac, exp - 1075)
    };
    Some((if neg { -m } else { m }, e))
}

/// Little-endian magnitude accumulator over `u64` limbs.
struct Limbs {
    v: Vec<u64>,
}

impl Limbs {
    fn new() -> Self {
        Limbs { v: Vec::new() }
    }

    /// `self += x << bits` for a `u128` term shifted by `bits`.
    fn add_shifted(&mut self, x: u128, bits: u32) {
        if x == 0 {
            return;
        }
        let word = (bits >> 6) as usize;
        let sh = bits & 63;
        let (l0, l1, l2) = if sh == 0 {
            (x as u64, (x >> 64) as u64, 0u64)
        } else {
            let xl = x as u64;
            let xh = (x >> 64) as u64;
            (xl << sh, (xl >> (64 - sh)) | xh << sh, xh >> (64 - sh))
        };
        let need = word + 3;
        self.v.resize(self.v.len().max(need), 0);
        let mut carry: u128;
        carry = add_word(&mut self.v, word, l0 as u128);
        carry = add_word(&mut self.v, word + 1, l1 as u128 + carry);
        carry = add_word(&mut self.v, word + 2, l2 as u128 + carry);
        let mut idx = word + 3;
        while carry != 0 {
            if idx == self.v.len() {
                self.v.push(0);
            }
            let sum = self.v[idx] as u128 + carry;
            self.v[idx] = sum as u64;
            carry = sum >> 64;
            idx += 1;
        }
    }

    fn trim(&mut self) {
        while self.v.last() == Some(&0) {
            self.v.pop();
        }
    }

    fn cmp_mag(&self, o: &Limbs) -> Cmp {
        self.v.len().cmp(&o.v.len()).then_with(|| {
            for i in (0..self.v.len()).rev() {
                let c = self.v[i].cmp(&o.v[i]);
                if c != Cmp::Equal {
                    return c;
                }
            }
            Cmp::Equal
        })
    }

    /// `self -= o` (requires `self >= o`).
    fn sub(&mut self, o: &Limbs) {
        let mut borrow: u64 = 0;
        for i in 0..self.v.len() {
            let b = *o.v.get(i).unwrap_or(&0);
            let (d, br1) = self.v[i].overflowing_sub(b);
            let (d2, br2) = d.overflowing_sub(borrow);
            self.v[i] = d2;
            borrow = (br1 as u64) + (br2 as u64);
        }
        self.trim();
    }

    fn bitlen(&self) -> u32 {
        match self.v.last() {
            None => 0,
            Some(&t) => 64 * (self.v.len() as u32 - 1) + (64 - t.leading_zeros()),
        }
    }

    /// Bits `[off, off + 128)` as a `u128` (bits beyond the value read 0).
    fn window128(&self, off: u32) -> u128 {
        let w = (off >> 6) as usize;
        let sh = off & 63;
        let get = |i: usize| -> u128 { *self.v.get(i).unwrap_or(&0) as u128 };
        let (a, b, c) = (get(w), get(w + 1), get(w + 2));
        if sh == 0 {
            a | (b << 64)
        } else {
            (a | (b << 64)) >> sh | (c << (128 - sh))
        }
    }

    /// Any nonzero bit in `[0, off)`?
    fn sticky_below(&self, off: u32) -> bool {
        let w = (off >> 6) as usize;
        let sh = off & 63;
        if sh != 0 {
            let mask = (1u64 << sh) - 1;
            if self.v.get(w).copied().unwrap_or(0) & mask != 0 {
                return true;
            }
        }
        self.v[..w.min(self.v.len())].iter().any(&|&x| x != 0)
    }
}

/// `v[i] += add` with limb carry upward; returns the carry out of `v[i]`.
fn add_word(v: &mut Vec<u64>, i: usize, add: u128) -> u128 {
    let sum = v[i] as u128 + add;
    v[i] = sum as u64;
    sum >> 64
}

/// Multiply `x` by `2^e` with chunked exact multiplications (each factor is
/// a normal power of two, so only the final rounding, an overflow to `inf`,
/// or a subnormal flush may be inexact).
fn ldexp(x: f64, e: i64) -> f64 {
    if x == 0.0 || !x.is_finite() || e == 0 {
        return x;
    }
    const STEP: i64 = 400;
    let mut x = x;
    let mut e = e;
    while e > STEP {
        x *= 2f64.powi(STEP as i32);
        e -= STEP;
    }
    while e < -STEP {
        x *= 2f64.powi(-STEP as i32);
        e += STEP;
    }
    if e != 0 {
        x *= 2f64.powi(e as i32);
    }
    x
}

/// Exact `v0² − Σ v_k²` over the stored bit patterns, returned as the
/// correctly-rounded f64 (`None` if any input is not finite). Deterministic;
/// used only from the adaptive fallback (ulp band / non-finite EFT bound).
fn jdet_exact(v: &[f64]) -> Option<f64> {
    let mut terms = Vec::with_capacity(v.len());
    let mut e_min = i32::MAX;
    for (i, &x) in v.iter().enumerate() {
        let (m, e) = decompose(x)?;
        if m == 0 {
            continue;
        }
        e_min = e_min.min(e);
        terms.push((m, e, i == 0));
    }
    if terms.is_empty() {
        return Some(0.0);
    }
    let mut pos = Limbs::new();
    let mut neg = Limbs::new();
    for (m, e, plus) in &terms {
        let sq = (*m as i128 * *m as i128) as u128; // |m| < 2^53 -> square < 2^106
        let shift = 2 * (e - e_min) as u32;
        if *plus {
            pos.add_shifted(sq, shift);
        } else {
            neg.add_shifted(sq, shift);
        }
    }
    pos.trim();
    neg.trim();
    match pos.cmp_mag(&neg) {
        Cmp::Equal => Some(0.0),
        Cmp::Less => {
            neg.sub(&pos);
            Some(-mag_to_f64(&neg, 2 * e_min as i64))
        }
        Cmp::Greater => {
            pos.sub(&neg);
            Some(mag_to_f64(&pos, 2 * e_min as i64))
        }
    }
}

/// Correctly-rounded `mag · 2^e2` as f64 (RNE via a 127-bit window plus a
/// sticky bit, which fixes the round/sticky inputs of the `u128 -> f64`
/// cast's own RNE). `e2` is the FULL power-of-two scale (callers pass the
/// already-doubled `2 · e_min`).
fn mag_to_f64(mag: &Limbs, e2: i64) -> f64 {
    let l = mag.bitlen();
    debug_assert!(l > 0);
    if l >= 128 {
        let off = l - 127;
        let mut win = mag.window128(off);
        if mag.sticky_below(off) {
            win |= 1;
        }
        ldexp(win as f64, e2 + off as i64)
    } else {
        let mut win: u128 = 0;
        for (i, &limb) in mag.v.iter().enumerate() {
            win |= (limb as u128) << (64 * i);
        }
        ldexp(win as f64, e2)
    }
}

/// Stable Jordan determinant: EFT value when the backward-error bound
/// certifies the evaluation (`|j| > err`), exact-integer evaluation of the
/// stored bits otherwise (adaptive precision, no clamp, no fixed epsilon).
pub(super) fn jdet_stable(v: &[f64]) -> f64 {
    JDET_CALLS.fetch_add(1, Ordering::Relaxed);
    if v.iter().any(|x| !x.is_finite()) {
        JDET_NONFINITE_IN.fetch_add(1, Ordering::Relaxed);
        return jdet_eft(v).0;
    }
    let (j, err) = jdet_eft(v);
    if j.abs() > err {
        j
    } else {
        JDET_EXACT.fetch_add(1, Ordering::Relaxed);
        // Inputs are all finite (checked above), so the exact evaluation is
        // defined; a true value beyond f64 range rounds to +/-inf, which is
        // also the correctly rounded f64 result.
        jdet_exact(v).expect("finite inputs")
    }
}

/// Double-double pair (ffdd-style, fma based), mirroring the a2b reference.
#[derive(Clone, Copy)]
struct Dd {
    hi: f64,
    lo: f64,
}

fn dd_renorm(hi: f64, lo: f64) -> Dd {
    let (h, l) = two_sum(hi, lo);
    Dd { hi: h, lo: l }
}

fn dd_add(a: Dd, b: Dd) -> Dd {
    let s = a.hi + b.hi;
    let mut err = if a.hi.abs() >= b.hi.abs() {
        ((a.hi - s) + b.hi) + a.lo
    } else {
        ((b.hi - s) + a.hi) + a.lo
    };
    err += b.lo;
    dd_renorm(s, err)
}

fn dd_mul(a: Dd, b: Dd) -> Dd {
    let hi = a.hi * b.hi;
    if !hi.is_finite() || hi == 0.0 {
        return Dd { hi, lo: 0.0 };
    }
    let mut lo = a.hi.mul_add(b.hi, -hi);
    lo = a.hi.mul_add(b.lo, lo);
    lo = a.lo.mul_add(b.hi, lo);
    lo = a.lo.mul_add(b.lo, lo);
    dd_renorm(hi, lo)
}

fn dd_to_f64(a: Dd) -> f64 {
    a.hi + a.lo
}

/// `q`-form smallest positive root of `aa·x² + bb·x + cc` with a
/// double-double discriminant and a *relative* degeneracy threshold
/// `8·u·(|aa|+|bb|+|cc|)` (replaces the absolute `1e-14` threshold — a2b
/// `B6`). Port of the a2b reference `stable_root`.
pub(super) fn root_stable(aa: f64, bb: f64, cc: f64) -> Option<f64> {
    ROOT_CALLS.fetch_add(1, Ordering::Relaxed);
    let eps = 8.0 * U * (aa.abs() + bb.abs() + cc.abs());
    if aa.abs() < eps {
        ROOT_LINEAR.fetch_add(1, Ordering::Relaxed);
        if bb.abs() < eps {
            return None;
        }
        let x = -cc / bb;
        return if x > 0.0 { Some(x) } else { None };
    }
    let four_ac = -(4.0 * aa * cc);
    let disc = dd_add(
        dd_mul(Dd { hi: bb, lo: 0.0 }, Dd { hi: bb, lo: 0.0 }),
        Dd {
            hi: four_ac,
            lo: 0.0,
        },
    );
    let discf = dd_to_f64(disc);
    if discf < 0.0 {
        return None;
    }
    let sq = discf.sqrt();
    let mut best: Option<f64> = None;
    let mut note = |r: f64| {
        if r.is_finite() && r > 0.0 {
            best = Some(best.map_or(r, |b0| b0.min(r)));
        }
    };
    if bb == 0.0 {
        note(-sq / (2.0 * aa));
        note(sq / (2.0 * aa));
    } else {
        let q = -(bb + sq.copysign(bb)) / 2.0;
        note(q / aa);
        if q != 0.0 {
            note(cc / q);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact reference over `Fraction`-like arithmetic on *test-sized*
    /// inputs: every component is a dyadic rational with small exponent
    /// spread, so `i128` scaling by `2^(e_i - e_min)` is exact and the sign
    /// comparison is a plain integer compare. Independent of the limb code.
    fn oracle_jdet(v: &[f64]) -> i128 {
        let mut e_min = i32::MAX;
        let mut ms = Vec::new();
        for (i, &x) in v.iter().enumerate() {
            let (m, e) = decompose(x).unwrap();
            if m == 0 {
                continue;
            }
            e_min = e_min.min(e);
            ms.push((m, e, i == 0));
        }
        let mut acc: i128 = 0;
        for (m, e, plus) in ms.iter() {
            let shift = 2 * (e - e_min) as u32;
            assert!(
                shift < 20,
                "test inputs must keep exponent spread (e={e} e_min={e_min})"
            );
            let term = m * m << shift;
            if *plus {
                acc += term;
            } else {
                acc -= term;
            }
        }
        acc
    }

    fn ulp_back(x: f64, n: i32) -> f64 {
        let mut b = x.to_bits();
        for _ in 0..n {
            b = b.wrapping_sub(1); // toward -inf for positive normals
        }
        f64::from_bits(b)
    }

    #[test]
    fn f1_jdet_stable_sign_matches_exact_oracle_in_ulp_band() {
        // Near-tie blocks: s0 within a few ulps of ||t||. The naive f64
        // evaluation flips/clamps here (the #153 class-N death signature);
        // jdet_stable must report the exact-oracle sign and value.
        let mut bad = 0usize;
        for seed in 0..256u64 {
            let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut rnd = || {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                (st as f64) / (u64::MAX as f64 / 2.0) - 1.0
            };
            let d = 3 + (seed % 6) as usize;
            let t: Vec<f64> = (0..d - 1).map(|_| 0.5 + rnd()).collect();
            if t.iter().any(|x| x.abs() < 0.05) {
                continue; // keep the i128 oracle exponent spread under 2 bits
            }
            let tnorm = t.iter().map(|x| x * x).sum::<f64>().sqrt();
            let jitter = [0i32, 1, 2, 3, 5, 9, 17][seed as usize % 7];
            // Approach/retreat the boundary within the ulp band so the naive
            // evaluation is unreliable exactly where #153 says it dies.
            let s0 = if seed % 2 == 0 {
                ulp_back(tnorm, jitter)
            } else {
                f64::from_bits(tnorm.to_bits() + jitter as u64)
            };
            let mut v = vec![s0];
            v.extend(t);
            let oracle = oracle_jdet(&v);
            let got = jdet_stable(&v);
            let os = oracle.cmp(&0) as i8;
            let gs = if got > 0.0 {
                1
            } else if got < 0.0 {
                -1
            } else {
                0
            };
            if os != gs || (oracle != 0 && got == 0.0) {
                bad += 1;
            }
        }
        assert_eq!(bad, 0, "jdet_stable sign/value disagreed with oracle");
    }

    #[test]
    fn f1_exact_jdet_handles_large_exponent_spread() {
        // Components spanning ~2^-997 .. 2^996: limb path; the exact
        // magnitude ~1e600 overflows f64, whose correctly rounded value is
        // -inf.
        let v = vec![3e-300f64, 1e-300, 1e300, 1e-300];
        let got = jdet_exact(&v).unwrap();
        assert!(got == f64::NEG_INFINITY, "got {got}");
        // Exact dyadic case (all values representable).
        let w = jdet_exact(&[3.0, 2.0, 0.5, 0.25]).unwrap();
        assert_eq!(w, 4.6875);
        let z = jdet_exact(&[2.0, 2.0]).unwrap();
        assert_eq!(z, 0.0);
        // Tiny head vs tail: the exact value 0.99e-400 is far below the
        // smallest subnormal (8.3e-324); the correctly rounded f64 is 0.
        let s = jdet_exact(&[1e-200, 1e-201]).unwrap();
        assert_eq!(s, 0.0);
    }

    #[test]
    fn f1_root_stable_is_bit_exact_scale_invariant_under_2_pow_neg60() {
        // The absolute 1e-14 threshold flipped verdicts for 96.7% of
        // boundary roots under a 2^-30 rescaling (a2b B6). With the
        // relative threshold every operation commutes with a power-of-two
        // scaling, so scaling (w, dw) by 2^-30 — which scales aa, bb and cc
        // each by exactly 2^-60 — must leave the returned root
        // bit-identical, not merely close.
        let mut st = 0x243F_6A88_85A3_08D3u64;
        let mut rnd = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st as f64) / (u64::MAX as f64 / 2.0) - 1.0
        };
        let mut checked = 0usize;
        for _ in 0..20000 {
            // Near-boundary quadratic: cc spans 1e-8..1e8 relative to bb²/4.
            let aa: f64 = 0.2 + rnd().abs();
            let bb: f64 = -rnd().abs() * 2.0 - 1e-3;
            let cc = bb.abs() * bb.abs() * 0.25 * 1e-1_f64.powf(rnd().abs() * 16.0 - 8.0);
            let s = 2f64.powi(-60);
            let r0 = root_stable(aa, bb, cc);
            let r1 = root_stable(aa * s, bb * s, cc * s);
            match (r0, r1) {
                (Some(a), Some(b)) => {
                    assert_eq!(a, b, "root not bit-invariant under 2^-60");
                    checked += 1;
                }
                (None, None) => {}
                (a, b) => panic!("verdict flipped under scaling: {a:?} vs {b:?}"),
            }
        }
        assert!(checked > 1000, "too few positive roots exercised");
    }

    #[test]
    fn f1_root_stable_residual_small_on_random_quadratics() {
        // Independent oracle: substitution residual. A root r of
        // aa x^2 + bb x + cc must satisfy |aa r^2 + bb r + cc| = 0 to
        // rounding; the naive formula violates this in the cancellation
        // tail (that is the #153 R2 finding), so comparing against the
        // naive value would be circular — the residual is not.
        let mut st = 0xDEAD_BEEF_CAFE_1234u64;
        let mut rnd = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st as f64) / (u64::MAX as f64 / 2.0) - 1.0
        };
        let mut checked = 0usize;
        for _ in 0..20_000 {
            let aa: f64 = 0.1 + rnd().abs();
            let bb: f64 = rnd() * 4.0;
            let cc: f64 = rnd().abs() * 1e-3;
            if let Some(r) = root_stable(aa, bb, cc) {
                let res = aa * r * r + bb * r + cc;
                let scale = (aa * r * r).abs() + (bb * r).abs() + cc.abs();
                assert!(
                    res.abs() <= 128.0 * f64::EPSILON * scale,
                    "residual too large: aa={aa} bb={bb} cc={cc} r={r} res={res}"
                );
                checked += 1;
            }
        }
        assert!(checked > 5000, "too few roots produced ({checked})");
    }

    #[test]
    fn f1_dot_signed_eft_matches_exact_small_cases() {
        let a = [3.0, 1.0, 1e-9];
        let b = [3.0, 1.0, 1e-9];
        assert_eq!(dot_signed_eft(&a, &b), 9.0 - 1.0 - 1e-18);
    }
}
