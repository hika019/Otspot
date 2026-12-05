//! Issue #153 L4-A-1 instrumentation: full-population per-iteration record
//! of the Nesterov--Todd scaling chain for every SOC block, with bit-exact
//! `s`/`z` snapshots for selected blocks.
//!
//! Everything is inert unless `OTSPOT_Q153_L4_DIR` names a directory; then
//! three JSONL files are appended (`blocks.jsonl`, `iters.jsonl`,
//! `events.jsonl`). The per-block math is a diagnostic twin of
//! [`super::cone::nt_scaling`] and [`super::Scaling::w2_values_col_major`]:
//! the same operations in the same order re-derived from `s`/`z`, which makes
//! the first non-finite-producing operation observable without perturbing
//! the production path. Bit-exactness of the twin against the production
//! chain is argued in `docs/investigations/issue153/l45/a1/README.md`
//! (identical operation sequences, IEEE-754 determinism) and cross-checked
//! offline by re-evaluating the dumped bits.
//!
//! Record selection (design decision, reported in the README): every block
//! gets a scalar line each iteration; bit dumps (`s`/`z` as 16-hex-digit
//! f64 patterns, exactly invertible) go to (i) all blocks whose NT chain
//! produced a non-finite value, (ii) all blocks with
//! `jdet(s) <= JDET_ULP_FACTOR * f64::EPSILON * s0^2` (the ulp-clamp
//! population -- capped at the smallest-distance `JDET_DUMP_CAP`), (iii) the
//! `DIST_TOP_K` smallest `head - ||tail||` blocks, and (iv) `RANDOM_K`
//! pseudo-random blocks chosen independently of values, as a control sample.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::BufWriter;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::OnceLock;

use super::cone::Blocks;

/// Blocks counted by dump rule (iii) each iteration.
const DIST_TOP_K: usize = 8;
/// Value-independent pseudo-random control blocks per iteration (dump rule
/// (iv)).
const RANDOM_K: usize = 8;
/// `jdet(s) <= ULP_FACTOR * EPS * s0^2` defines the "ulp-level jdet" dump
/// population; 64 covers the ulp-clamp landing measured by q153m (amp ~ 1)
/// with two binary digits of margin.
const ULP_FACTOR: f64 = 64.0;
/// Cap on dump rule (ii) when the ulp population is huge (keeps the log
/// bounded; the kept blocks are the closest to the boundary).
const JDET_DUMP_CAP: usize = 64;

fn dir() -> Option<&'static PathBuf> {
    static D: OnceLock<Option<PathBuf>> = OnceLock::new();
    D.get_or_init(|| {
        std::env::var_os("OTSPOT_Q153_L4_DIR")
            .filter(|p| !p.is_empty())
            .map(PathBuf::from)
    })
    .as_ref()
}

/// True when the L4 record files are active for this process.
pub fn active() -> bool {
    dir().is_some()
}

fn append(file: &str, line: &str) {
    use std::io::Write as _;
    static FILES: OnceLock<Mutex<HashMap<String, BufWriter<std::fs::File>>>> = OnceLock::new();
    let Some(root) = dir() else { return };
    let map = FILES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    let entry = guard.entry(file.to_string()).or_insert_with(|| {
        let path = root.join(file);
        let f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap();
        BufWriter::new(f)
    });
    let _ = writeln!(entry, "{line}");
    // Flush per line: the writer lives in a process-wide `OnceLock` and is
    // never dropped, so unbuffered completion is required for exit paths
    // that bypass destructors.
    let _ = entry.flush();
}

/// f64 bit patterns as fixed-width hex (exactly invertible offline).
fn hex_bits(v: &[f64]) -> String {
    v.iter()
        .map(|f| format!("{:016x}", f.to_bits()))
        .collect::<Vec<_>>()
        .join(" ")
}

/// One decimal that always round-trips through f64.
fn g(v: f64) -> String {
    if v == 0.0 && v.is_sign_negative() {
        return "-0".to_string();
    }
    format!("{:.17e}", v)
}

/// Stage codes of the NT chain, mirroring `nt_scaling`'s operation order:
/// 0 none, 1 `sqrt(jdet)` domain (negative jdet), 2 division by
/// `sqrt(jdet) == 0`, 3 non-finite `dot`, 4 `sqrt((1+dot)/2)` domain or
/// non-finite `gamma`, 5 non-finite `wbar`, 6 non-finite or zero `eta`,
/// 7 non-finite `det_w`, 8 non-finite `W^2` entry.
struct BlkScan {
    bi: usize,
    d: usize,
    off: usize,
    s0: f64,
    z0: f64,
    tn_s: f64,
    tn_z: f64,
    js: f64,
    jz: f64,
    dot: f64,
    gamma: f64,
    eta: f64,
    w0bar: f64,
    wn1: f64,
    det_w: f64,
    w2_min_eig: f64,
    n_nonfin_w2: usize,
    n_w2: usize,
    stage: u8,
}

/// Re-derives the NT chain of one SOC block in `nt_scaling`'s exact
/// operation order and returns its scan record.
fn scan_block(blk: &Blocks, s: &[f64], z: &[f64], bi: usize, off: usize) -> BlkScan {
    let d = blk.soc[bi];
    let sb = &s[off..off + d];
    let zb = &z[off..off + d];
    // jdet twins `cone::jdet`: left-to-right tail sum, then head^2 - tail.
    let mut tail_s = 0.0_f64;
    for k in 1..d {
        tail_s += sb[k] * sb[k];
    }
    let mut tail_z = 0.0_f64;
    for k in 1..d {
        tail_z += zb[k] * zb[k];
    }
    let js = sb[0] * sb[0] - tail_s;
    let jz = zb[0] * zb[0] - tail_z;
    let mut stage = 0u8;
    let ssr = js.sqrt();
    let zzr = jz.sqrt();
    if !ssr.is_finite() || !zzr.is_finite() || js < 0.0 || jz < 0.0 {
        stage = 1;
    } else if stage == 0 && (ssr == 0.0 || zzr == 0.0) {
        stage = 2;
    }
    // Normalised points (same order as nt_scaling's map/closures).
    let mut dot = 0.0_f64;
    let mut sbar_inf = false;
    let mut zbar_inf = false;
    let mut sbark: Vec<f64> = vec![0.0; d];
    let mut zbark: Vec<f64> = vec![0.0; d];
    for k in 0..d {
        sbark[k] = sb[k] / ssr;
        zbark[k] = zb[k] / zzr;
    }
    for k in 0..d {
        let a = sbark[k];
        let b = zbark[k];
        sbar_inf |= !a.is_finite();
        zbar_inf |= !b.is_finite();
        dot += a * b;
    }
    if stage == 0 && !(dot.is_finite() && !sbar_inf && !zbar_inf) {
        stage = 3;
    }
    let gamma = ((1.0 + dot) / 2.0).sqrt();
    if stage == 0 && !(gamma.is_finite() && gamma > 0.0) {
        stage = 4;
    }
    let mut wbar = vec![0.0_f64; d];
    wbar[0] = (sbark[0] + zbark[0]) / (2.0 * gamma);
    for k in 1..d {
        wbar[k] = (sbark[k] - zbark[k]) / (2.0 * gamma);
    }
    let w0bar = wbar[0];
    if stage == 0 && !wbar.iter().all(|v| v.is_finite()) {
        stage = 5;
    }
    let eta = (js / jz).powf(0.25);
    if stage == 0 && !(eta.is_finite() && eta > 0.0) {
        stage = 6;
    }
    let mut wn1 = 0.0_f64;
    for k in 1..d {
        wn1 += wbar[k] * wbar[k];
    }
    let wn1 = wn1.sqrt();
    // W^2 = P(w), w = eta * wbar, det_w = jdet(w) (production det order).
    let w: Vec<f64> = wbar.iter().map(|v| v * eta).collect();
    let mut tw = 0.0_f64;
    for k in 1..d {
        tw += w[k] * w[k];
    }
    let det_w = w[0] * w[0] - tw;
    if stage == 0 && !det_w.is_finite() {
        stage = 7;
    }
    // Entries 2 w_r w_c - det_w J_rc (symmetric by construction); count
    // non-finite over the d(d+1)/2 upper triangle and reduce PSDness to the
    // 2x2 span{e0, w1/||w1||}: eig = (w0^2+|w1|^2) +- sqrt(b^2 - det_w^2).
    let mut n_nonfin_w2 = 0usize;
    for c in 0..d {
        for r in 0..=c {
            let j_rc = if r != c {
                0.0
            } else if r == 0 {
                1.0
            } else {
                -1.0
            };
            let v = 2.0 * w[r] * w[c] - det_w * j_rc;
            if !v.is_finite() {
                n_nonfin_w2 += 1;
            }
        }
    }
    if stage == 0 && n_nonfin_w2 > 0 {
        stage = 8;
    }
    let a = w[0] * w[0] + tw;
    let disc = a * a - det_w * det_w;
    let w2_min_eig = if a.is_finite() && det_w.is_finite() && disc >= 0.0 {
        a - disc.sqrt()
    } else {
        f64::NAN
    };
    BlkScan {
        bi,
        d,
        off,
        s0: sb[0],
        z0: zb[0],
        tn_s: tail_s.sqrt(),
        tn_z: tail_z.sqrt(),
        js,
        jz,
        dot,
        gamma,
        eta,
        w0bar,
        wn1,
        det_w,
        w2_min_eig,
        n_nonfin_w2,
        n_w2: d * (d + 1) / 2,
        stage,
    }
}

/// Records every SOC block's NT-chain state for one iteration, with
/// bit-exact `s`/`z` dumps for the selected blocks (module doc lists rules).
pub fn scan_blocks(blk: &Blocks, s: &[f64], z: &[f64], it: usize) {
    let offs = blk.soc_offsets();
    let mut selected = vec![false; offs.len()];
    let mut ulp_pop: Vec<(f64, usize)> = Vec::new();
    let mut dist_pop: Vec<(f64, usize)> = Vec::new();
    let mut scans = Vec::with_capacity(offs.len());
    for (bi, &off) in offs.iter().enumerate() {
        let sc = scan_block(blk, s, z, bi, off);
        if sc.stage > 0 {
            selected[bi] = true;
        }
        if sc.js <= ULP_FACTOR * f64::EPSILON * sc.s0 * sc.s0 {
            ulp_pop.push((sc.s0 - sc.tn_s, bi));
        }
        dist_pop.push((sc.s0 - sc.tn_s, bi));
        scans.push(sc);
    }
    ulp_pop.sort_by(|a, b| a.0.total_cmp(&b.0));
    for &(_, bi) in ulp_pop.iter().take(JDET_DUMP_CAP) {
        selected[bi] = true;
    }
    let k = DIST_TOP_K.min(dist_pop.len());
    if k > 0 {
        dist_pop.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
        for &(_, bi) in dist_pop.iter().take(k) {
            selected[bi] = true;
        }
    }
    for rnd in 0..RANDOM_K {
        if !offs.is_empty() {
            let bi = (rnd * 3571 + it * 977 + 13) % offs.len();
            selected[bi] = true;
        }
    }
    for sc in &scans {
        let mut line = String::with_capacity(256);
        let _ = write!(
            line,
            "{{\"ev\":\"blk\",\"it\":{it},\"bi\":{},\"d\":{},\"off\":{},\
             \"s0\":{},\"tn_s\":{},\"z0\":{},\"tn_z\":{},\"js\":{},\"jz\":{},\
             \"dot\":{},\"gamma\":{},\"eta\":{},\"w0bar\":{},\"wn1\":{},\
             \"det_w\":{},\"w2_min_eig\":{},\"n_nonfin_w2\":{},\"n_w2\":{},\"stage\":{}",
            sc.bi,
            sc.d,
            sc.off,
            g(sc.s0),
            g(sc.tn_s),
            g(sc.z0),
            g(sc.tn_z),
            g(sc.js),
            g(sc.jz),
            g(sc.dot),
            g(sc.gamma),
            g(sc.eta),
            g(sc.w0bar),
            g(sc.wn1),
            g(sc.det_w),
            g(sc.w2_min_eig),
            sc.n_nonfin_w2,
            sc.n_w2,
            sc.stage
        );
        if selected[sc.bi] {
            let off = sc.off;
            let d = sc.d;
            let _ = write!(
                line,
                ",\"sel\":true,\"s_bits\":\"{}\",\"z_bits\":\"{}\"",
                hex_bits(&s[off..off + d]),
                hex_bits(&z[off..off + d])
            );
        }
        line.push('}');
        append("blocks.jsonl", &line);
    }
}

/// One iteration-level summary line (scalar progress + step + ladder).
#[allow(clippy::too_many_arguments)]
pub fn iter_line(
    it: usize,
    pres: f64,
    dres: f64,
    gap: f64,
    mu: f64,
    alpha_aff: f64,
    alpha: f64,
    a_s: f64,
    a_z: f64,
    kap_max: f64,
    ladder: &str,
) {
    let mut line = String::with_capacity(256);
    let _ = write!(
        line,
        "{{\"ev\":\"iter\",\"it\":{it},\"pres\":{},\"dres\":{},\"gap\":{},\"mu\":{},\
         \"alpha_aff\":{},\"alpha\":{},\"a_s\":{},\"a_z\":{},\"kap_max\":{},\
         \"ladder\":\"{ladder}\"}}",
        g(pres),
        g(dres),
        g(gap),
        g(mu),
        g(alpha_aff),
        g(alpha),
        g(a_s),
        g(a_z),
        g(kap_max),
    );
    append("iters.jsonl", &line);
}

/// Death-cause event (which break arm terminated the solve).
pub fn death(it: usize, kind: &str, extra: &str) {
    append(
        "events.jsonl",
        &format!("{{\"ev\":\"death\",\"it\":{it},\"kind\":\"{kind}\",\"extra\":\"{extra}\"}}"),
    );
}
