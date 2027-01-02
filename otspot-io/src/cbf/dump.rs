//! Full-layout iterate dumps in the CBF file's *original* coordinates
//! (#153 review item (C)).
//!
//! The independent verifier (`verify_generic.py`, evidence tree of issue
//! #153) evaluates the complete KKT system in file coordinates: `s`/`z`
//! indexed by the `VAR` blocks followed by the `CON` blocks, `Gx + s = h`
//! with `G` the recorded cone-row coefficients, and stationarity
//! `c + G^T z = 0`. The bridge reorders and re-expresses those rows
//! (equality rows move to `A`/`y`, `L=`/`F` slots vanish from the
//! solver's `s`/`z`, `QR` rows are rotated into standard-SOC coordinates,
//! blocks are regrouped by kind) — which is exactly what the E-period
//! "missing F entries / s-z misaligned in original coordinates"
//! instrumentation defect was. [`CbfDump`] records, for every file-layout
//! slot, where its `s` and `z` values come from, so the dump is
//! reconstructed *exactly* and the verifier can check duality,
//! complementarity and cone membership without guessing layouts.
//!
//! [`write_dump`] recomputes the residuals it advertises: the primal
//! `max |G x + s - h|` holds by construction on the solver's own rows and
//! catches any slot mis-mapping; the dual `max |c + G^T z|` is a
//! genuinely independent check of the slot *signs* (the `L=` `z = -y`
//! flip lives here, and the dual recomputation negates that slot's row so
//! it re-derives the solver's `+A^T y`); complementarity is reported for
//! the header. All
//! three are written into the dump header, so a broken mapping can never
//! masquerade as a verified solve.

use std::fmt::Write as _;
use std::io::{Error, ErrorKind};
use std::path::Path;

/// Where one value (an `s` or `z` entry) of the file layout comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotValue {
    /// The entry of the solution vector `x` at column `j`.
    X(usize),
    /// The equality multiplier `y[e]`, negated: the verifier's `L=` slot
    /// needs `z = -y` because the solver keeps the `+a` side in `A y`.
    NegY(usize),
    /// The `k`-th orthant (`l_`) slot of the conic `s`/`z` vectors.
    Orth(usize),
    /// The `r`-th cone row of the conic `s`/`z` vectors (SOC rows in
    /// concatenated block order; `QR` blocks are stored in standard
    /// rotated coordinates, matching the verifier's own rotation).
    Soc(usize),
    /// The constant `0.0`.
    Zero,
}

/// File-layout block kind of a slot. The verifier's reject set for
/// `L-`/`PSD`/`EXP` is enforced by the verifier; the dump still describes
/// them faithfully so its layout can be auto-detected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotKind {
    /// `L+` row: cone member `>= 0` (VAR-block variable or CON affine row).
    Lpos,
    /// `L-` row (verifier rejects; emitted for completeness).
    Lneg,
    /// `L=` / `Lzero` row: equality, `s = 0`, `z` free.
    Lzero,
    /// `F` (free) VAR variable: `s = x_j`, `z = 0`.
    Free,
    /// `Q` cone row (standard SOC coordinates, file order).
    Q,
    /// `QR` cone row (standard SOC coordinates after the bridge's
    /// rotation; the verifier's inverse rotation `(u,v) =
    /// ((h0+h1)/sqrt2, (h0-h1)/sqrt2)` matches it bit-for-bit).
    Qr,
    /// Exponential block in CBF order.
    Exp,
    /// Matrix block in svec coordinates.
    Psd,
}

/// One slot of the file-layout `s`/`z` vectors.
#[derive(Debug, Clone)]
pub struct DumpSlot {
    /// File block kind.
    pub kind: SlotKind,
    /// Source of the `s` entry.
    pub s: SlotValue,
    /// Source of the `z` entry.
    pub z: SlotValue,
    /// The solver-space `G` row coefficients this slot's cone member was
    /// solved against (already negated / rotated by the bridge). `Free`
    /// slots carry the empty row.
    pub g_row: Vec<(usize, f64)>,
    /// The solver-space `h` entry of that row.
    pub h: f64,
    /// `true` if the primal self-check tests this slot (`Free` slots have
    /// no solver row to test).
    pub check_primal: bool,
}

/// The full file-coordinate layout of an SOCP's iterate, recorded by the
/// bridge while assembling the solver-space problem.
#[derive(Debug, Clone)]
pub struct CbfDump {
    /// Slots in file order: expanded `VAR` blocks, then expanded `CON`
    /// blocks.
    pub slots: Vec<DumpSlot>,
}

impl CbfDump {
    /// Slot count (file-layout length of `s` and `z`).
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether the file declared no cones at all.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Rewrites the intermediate `Soc(r)` sources into absolute flat
    /// positions `Orth(soc_offset + r)` in the conic `s`/`z` vectors
    /// (whose layout is `[orthant rows][cone rows]`). Must be called once
    /// with `soc_offset = cone.l` after assembling the problem; afterwards
    /// no `Soc` sources remain (`write_dump` rejects them).
    pub fn finalize(&mut self, soc_offset: usize) {
        for slot in &mut self.slots {
            if let SlotValue::Soc(r) = slot.s {
                slot.s = SlotValue::Orth(soc_offset + r);
            }
            if let SlotValue::Soc(r) = slot.z {
                slot.z = SlotValue::Orth(soc_offset + r);
            }
        }
    }
}

/// A solved iterate paired with the problem's [`CbfDump`], ready to write.
pub struct DumpRequest<'a> {
    /// Objective coefficients (original problem space).
    pub c: &'a [f64],
    /// Primal `x` (problem columns).
    pub x: &'a [f64],
    /// Equality multipliers `y`.
    pub y: &'a [f64],
    /// Conic dual `z` (solver layout).
    pub z: &'a [f64],
    /// Conic slack `s` (solver layout).
    pub s: &'a [f64],
    /// Objective as solved (`c^T x`).
    pub objective: f64,
    /// `Debug`-formatted solve status, verbatim into the header.
    pub status: &'a str,
    /// Solver-reported iteration count (header metadata only).
    pub iterations: u64,
    /// The layout map from the bridge.
    pub map: &'a CbfDump,
}

/// Residuals measured by the dump's own self-check (absolute; the
/// verifier applies its own relative gates on top).
#[derive(Debug, Clone, Copy)]
pub struct DumpResiduals {
    /// `max |G x + s - h|` over checkable slots.
    pub primal: f64,
    /// `max_i |c_i + (G^T z)_i|`, with the `L=` slots' equality rows entering
    /// as `-(z_slot * g_row)` (see [`write_dump`]) so the residual re-derives
    /// the solver stationarity `c + A^T y + G^T z`.
    pub dual: f64,
    /// `|s_file . z_file|` (file layout).
    pub comp: f64,
}

impl DumpRequest<'_> {
    fn validate_lengths(&self) -> std::io::Result<()> {
        // Each equality and cone row contributes one dual slot, including
        // VAR L+ where the primal slot reads x instead of s.
        let (mut equalities, mut cones) = (0, 0);
        for slot in &self.map.slots {
            match slot.kind {
                SlotKind::Free => {}
                SlotKind::Lzero => equalities += 1,
                _ => cones += 1,
            }
            if slot.g_row.iter().any(|&(j, _)| j >= self.c.len()) {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "dump column out of range",
                ));
            }
        }
        for (name, actual, expected) in [
            ("x", self.x.len(), self.c.len()),
            ("y", self.y.len(), equalities),
            ("s", self.s.len(), cones),
            ("z", self.z.len(), cones),
        ] {
            if actual != expected {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    format!("dump {name} length {actual}, expected {expected}"),
                ));
            }
        }
        Ok(())
    }

    fn pick(&self, src: SlotValue, cone: &[f64]) -> std::io::Result<f64> {
        match src {
            SlotValue::X(j) => self.x.get(j).copied(),
            SlotValue::NegY(e) => self.y.get(e).map(|v| -v),
            SlotValue::Orth(k) => cone.get(k).copied(),
            SlotValue::Soc(_) => None,
            SlotValue::Zero => Some(0.),
        }
        .ok_or_else(|| {
            Error::new(
                ErrorKind::InvalidInput,
                format!("invalid dump source {src:?}"),
            )
        })
    }
}

/// Formats `v` for the JSON map (`null` for non-finite: the verifier must
/// reject a non-finite iterate rather than parse it as a number).
fn json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.17e}")
    } else {
        "null".to_string()
    }
}

/// Writes `<dir>/dump.txt.unscaled` (verifier stream format: `@@ tag` +
/// one whitespace-separated line of `.17e` values; `x`, `y`, then `s` and
/// `z` in the *full file layout* including `F` and `L=` slots) and
/// `<dir>/dump-map.json` (slot kinds, sources and cone rows), with the
/// self-check residuals in the header.
/// Returns [`ErrorKind::InvalidInput`] before writing if a vector length or
/// slot index disagrees with the finalized layout.
pub fn write_dump(dir: &Path, req: &DumpRequest<'_>) -> std::io::Result<DumpResiduals> {
    req.validate_lengths()?;
    let map = req.map;
    let mut s_file = Vec::with_capacity(map.len());
    let mut z_file = Vec::with_capacity(map.len());
    for slot in &map.slots {
        s_file.push(req.pick(slot.s, req.s)?);
        z_file.push(req.pick(slot.z, req.z)?);
    }
    let mut primal = 0.0f64;
    let mut comp = 0.0f64;
    let mut rd = req.c.to_vec();
    for (slot, (&sv, &zv)) in map.slots.iter().zip(s_file.iter().zip(&z_file)) {
        if slot.check_primal {
            let mut gx = 0.0f64;
            for &(col, val) in &slot.g_row {
                gx += val * req.x[col];
            }
            primal = primal.max((gx + sv - slot.h).abs());
        }
        comp += sv * zv;
        if zv != 0.0 {
            // Stationarity sign: cone slots store the solver's `G` row, whose
            // contribution to `c + A^T y + G^T z` is exactly `z_slot * g_row`.
            // An `L=` slot is the exception: its `g_row` is the *un-negated*
            // solver `A` row (`push_row(Lzero)` stores `a` as-is) while the
            // slot value is `z = -y`, so its solver contribution `+a*y` is
            // `-z_slot * g_row`. Without this flip an exact solve with an
            // active equality multiplier would self-report `|2 a^T y|`.
            let eq_flip = if slot.kind == SlotKind::Lzero {
                -1.0
            } else {
                1.0
            };
            for &(col, val) in &slot.g_row {
                rd[col] += eq_flip * zv * val;
            }
        }
    }
    let dual = rd.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let res = DumpResiduals {
        primal,
        dual,
        comp: comp.abs(),
    };

    std::fs::create_dir_all(dir)?;
    let fmt_vec = |v: &[f64]| -> String {
        v.iter()
            .map(|f| format!("{f:.17e}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let mut txt = String::new();
    let _ = writeln!(
        txt,
        "# otspot-dump status={} iters={} obj={:.17e} nx={} ny={} nslots={} rp={:.3e} rd={:.3e} comp={:.3e}",
        req.status,
        req.iterations,
        req.objective,
        req.x.len(),
        req.y.len(),
        s_file.len(),
        res.primal,
        res.dual,
        res.comp
    );
    for (tag, v) in [("x", req.x), ("y", req.y), ("s", &s_file), ("z", &z_file)] {
        let _ = writeln!(txt, "@@ {tag}");
        let _ = writeln!(txt, "{}", fmt_vec(v));
    }
    std::fs::write(dir.join("dump.txt.unscaled"), txt)?;

    let mut js = String::from("{\"slots\":[");
    for (i, slot) in map.slots.iter().enumerate() {
        if i > 0 {
            js.push(',');
        }
        let kind = match slot.kind {
            SlotKind::Lpos => "L+",
            SlotKind::Lneg => "L-",
            SlotKind::Lzero => "L=",
            SlotKind::Free => "F",
            SlotKind::Q => "Q",
            SlotKind::Qr => "QR",
            SlotKind::Exp => "EXP",
            SlotKind::Psd => "PSD",
        };
        let src = |v: SlotValue| match v {
            SlotValue::X(j) => format!("[\"x\",{j}]"),
            SlotValue::NegY(e) => format!("[\"negy\",{e}]"),
            SlotValue::Orth(k) => format!("[\"orth\",{k}]"),
            SlotValue::Soc(r) => format!("[\"soc\",{r}]"),
            SlotValue::Zero => "[\"zero\",0]".to_string(),
        };
        let row: Vec<String> = slot
            .g_row
            .iter()
            .map(|(c, v)| format!("[{c},{}]", json_f64(*v)))
            .collect();
        let _ = write!(
            js,
            "{{\"i\":{i},\"kind\":\"{kind}\",\"s\":{},\"z\":{},\"g\":[{}],\"h\":{}}}",
            src(slot.s),
            src(slot.z),
            row.join(","),
            json_f64(slot.h)
        );
    }
    js.push_str("]}");
    std::fs::write(dir.join("dump-map.json"), js)?;
    Ok(res)
}
