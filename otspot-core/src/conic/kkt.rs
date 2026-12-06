//! Sparse augmented KKT system for the conic interior-point method: the
//! Newton system per predictor/corrector step, unknowns `(dx, dy, dz)`:
//!
//! ```text
//! [ delta_p I    A^T        G^T   ] [dx]   [ -rx          ]
//! [   A        -delta_d I    0    ] [dy] = [ -ry          ]
//! [   G           0        -W^2   ] [dz]   [ -rz - W*rc   ]
//! ```
//!
//! Regularization signs (`+delta_p`/`-delta_d`) follow
//! `qp::ipm_core::kkt::build_augmented_system`. Quasidefinite system with
//! `Q = 0` (QCQP quadratics bridge into SOC blocks upstream) and `Sigma`
//! generalised to the block-diagonal NT operator `W^2`, left fully
//! unregularized (see `KktSkeleton::materialize` for why). SOCs at or above
//! `cone::SOC_BORDER_MIN_DIM` replace `W^2` with an `O(d)` rank-1
//! border (`cone::visit_border_pattern`); see [`build_rhs`] for the RHS
//! derivation.

use super::cone::{self, Blocks, Scaling};
use otspot_num::linalg::amd::amd_with_deadline;
use otspot_num::linalg::kkt_solver::{
    factorize_kkt_pre_permuted_cached_par, factorize_kkt_with_cached_perm_par, KktConfig, KktError,
    KktFactor, KktSolver, PreconditionedMinres,
};
use otspot_num::sparse::CscMatrix;
use std::sync::Arc;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Sparse mat-vec helpers (no A/G densification).
// ---------------------------------------------------------------------------

/// `A x` (length `a.nrows()`).
pub(super) fn spmv(a: &CscMatrix, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.nrows()];
    for j in 0..a.ncols() {
        let xj = x[j];
        if xj != 0.0 {
            for k in a.col_ptr()[j]..a.col_ptr()[j + 1] {
                out[a.row_ind()[k]] += a.values()[k] * xj;
            }
        }
    }
    out
}

/// `A^T y` (length `a.ncols()`).
pub(super) fn spmtv(a: &CscMatrix, y: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.ncols()];
    for (j, out_j) in out.iter_mut().enumerate() {
        let mut s = 0.0;
        for k in a.col_ptr()[j]..a.col_ptr()[j + 1] {
            s += a.values()[k] * y[a.row_ind()[k]];
        }
        *out_j = s;
    }
    out
}

/// `|A| |x|` (elementwise-abs mat-vec), length `a.nrows()`. Used by the
/// dual-infeasibility (improving ray) certificate's scale-invariant residual.
pub(super) fn spmv_abs(a: &CscMatrix, x_abs: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.nrows()];
    for j in 0..a.ncols() {
        let xj = x_abs[j];
        if xj != 0.0 {
            for k in a.col_ptr()[j]..a.col_ptr()[j + 1] {
                out[a.row_ind()[k]] += a.values()[k].abs() * xj;
            }
        }
    }
    out
}

/// Accumulates `|A|^T |y|` into `acc` (length `a.ncols()`). Used by the
/// primal-infeasibility (Farkas) certificate's scale-invariant residual,
/// which sums the contribution from both `A` and `G`.
pub(super) fn spmtv_abs_accum(a: &CscMatrix, y_abs: &[f64], acc: &mut [f64]) {
    for (j, acc_j) in acc.iter_mut().enumerate() {
        let mut s = 0.0;
        for k in a.col_ptr()[j]..a.col_ptr()[j + 1] {
            s += a.values()[k].abs() * y_abs[a.row_ind()[k]];
        }
        *acc_j += s;
    }
}

// ---------------------------------------------------------------------------
// Static regularization ladder (mirrors `qp::ipm_core::ippmm::state` /
// `qp::ipm_core::ippmm::factorize::probe_ldl_health`).
// ---------------------------------------------------------------------------

/// Initial static regularization. Matches the magnitude of the (now-removed)
/// dense-KKT path's `reg` constant.
const REG_DELTA_INIT: f64 = 1e-10;
/// Growth factor on a failed factorization or unhealthy sanity probe.
/// Matches `qp::ipm_core::ippmm::state::LDL_REG_GROWTH`.
const REG_GROWTH: f64 = 10.0;
/// Regularization ceiling for the retry ladder. Matches
/// `qp::ipm_core::ippmm::state::LDL_REG_CEILING`.
const REG_CEILING: f64 = 1.0;
/// Retries before falling back to an identity permutation. Matches
/// `qp::ipm_core::ippmm::state::LDL_REG_RETRY_MAX`.
const REG_RETRY_MAX: u32 = 10;
/// Sanity-probe relative-residual tolerance. Matches
/// `qp::ipm_core::ippmm::factorize`'s `LDL_HEALTH_REL_TOL`.
const LDL_HEALTH_REL_TOL: f64 = 1e-3;

// ---------------------------------------------------------------------------
// Static structure + per-iteration value cache.
// ---------------------------------------------------------------------------

enum SlotTag {
    DxDiag(usize),
    DyDiag(usize),
    W2(usize),
    /// Dynamic entry of the rank-1-border representation (Phase 3b):
    /// indexes into `Scaling::border_values`'s output, which visits the
    /// same entries in the same order as `cone::visit_border_pattern`.
    Border(usize),
}

/// Static sparsity + slot bookkeeping for the augmented KKT matrix, built
/// once from the problem's `A`, `G`, and cone block dimensions (all
/// iteration-invariant). `materialize` rewrites only the dynamic slots
/// (`W^2`/border block entries + the `dx`/`dy` regularization diagonals)
/// each iteration; the `A^T`/`G^T` values and the border corners (`+1`/`-1`,
/// always exactly those constants regardless of NT scaling) are copied once
/// and never touched again.
struct KktSkeleton {
    col_ptr: Vec<usize>,
    row_ind: Vec<usize>,
    static_values: Vec<f64>,
    w2_slots: Vec<usize>,
    border_slots: Vec<usize>,
    /// `w2_slots` mask: entry is an SOC *diagonal* (diagnostic
    /// `OTSPOT_Q153_W2REG` floor target; orthant diagonals are excluded by
    /// design — the A-3 hypothesis concerns the SOC blocks).
    w2_soc_diag: Vec<bool>,
    /// `border_slots` mask: entry is a border `Diag` (same floor target,
    /// rank-1 representation of the same mathematical diagonal).
    border_diag: Vec<bool>,
    dx_diag_slot: Vec<usize>,
    dy_diag_slot: Vec<usize>,
    n: usize,
    p: usize,
    m: usize,
    /// Number of border-enabled second-order cones (`cone::Blocks::n_border`);
    /// contributes one `aux_u` column (next to `dx`) and one `aux_v` column
    /// (next to `dz`) each. Column layout: `[0,n)=dx`, `[n,n_e)=aux_u`
    /// (`n_e = n + n_border`), `[n_e,n_e+p)=dy`, `[n_e+p,n_e+p+m)=dz`,
    /// `[n_e+p+m,total)=aux_v`.
    n_border: usize,
}

impl KktSkeleton {
    /// Size of the positive-definite half (`dx` plus every `aux_u`).
    fn n_e(&self) -> usize {
        self.n + self.n_border
    }

    fn total(&self) -> usize {
        self.n_e() + self.p + self.m + self.n_border
    }

    fn materialize(&self, sc: &Scaling, blk: &Blocks, delta_p: f64, delta_d: f64) -> CscMatrix {
        let mut values = self.static_values.clone();
        let w2vals = sc.w2_values_col_major(blk);
        debug_assert_eq!(w2vals.len(), self.w2_slots.len());
        // `W^2` is left fully unregularized: unlike the QP `Sigma` block
        // (genuinely zero for an inactive inequality, hence its `-delta_d`
        // floor), `W^2` is always strictly positive by construction (`s`, `z`
        // stay in the strict cone interior via fraction-to-boundary), so no
        // floor is needed for quasidefiniteness — and adding one (even below
        // `faer`'s clamp `otspot_num::linalg::ldl`'s `LDLT_REG_EPSILON`/`_DELTA`)
        // only hurts: a conflicting orthant/SOC pair's `W^2_ii = s_i/z_i` must
        // keep shrinking unfloored for the Newton direction to amplify `z_i`
        // toward a Farkas ray (measured: a fixed floor reproduces the pre-fix
        // plateau in `socp_degenerate_fixed_var_infeasible_gets_certificate`).
        // When the true value underflows that clamp, the MINRES escalation in
        // `factorize_with_retry` (raw-matrix factor) picks up the slack.
        for (k, &slot) in self.w2_slots.iter().enumerate() {
            values[slot] = -w2vals[k];
        }
        // Diagnostic experiment A-3 (v) (`OTSPOT_Q153_W2REG`): floor the SOC
        // diagonals of `W^2` (Clarabel-style static epsilon on the H block).
        // Inert (zero) unless the env var is set; never a production path.
        let reg = super::q153diag::diag().w2_reg;
        if reg > 0.0 {
            for (k, &slot) in self.w2_slots.iter().enumerate() {
                if self.w2_soc_diag[k] {
                    values[slot] -= reg;
                }
            }
        }
        // Hypothesis H-B probe (`OTSPOT_Q153_ORTHREG`): the identical static
        // floor on the ORTHANT diagonals of `W^2` instead of the SOC ones.
        // `visit_w2_pattern` emits the orthant diagonals first (one per row),
        // so slots `0..blk.l` are exactly the orthant entries.
        let oreg = super::q153diag::diag().orth_reg;
        if oreg > 0.0 {
            for slot in self.w2_slots.iter().take(blk.l) {
                values[*slot] -= oreg;
            }
        }
        let border_vals = sc.border_values(blk);
        debug_assert_eq!(border_vals.len(), self.border_slots.len());
        // Same unregularized-by-design rationale as `W^2` above: these are
        // the identical `-eta^2` diagonal / `eta*sqrt(2)*wbar` couplings
        // underlying the dense block, just re-expressed sparsely.
        for (k, &slot) in self.border_slots.iter().enumerate() {
            values[slot] = border_vals[k];
        }
        if reg > 0.0 {
            for (k, &slot) in self.border_slots.iter().enumerate() {
                if self.border_diag[k] {
                    values[slot] -= reg;
                }
            }
        }
        for &slot in &self.dx_diag_slot {
            values[slot] = delta_p;
        }
        for &slot in &self.dy_diag_slot {
            values[slot] = -delta_d;
        }
        let total = self.total();
        CscMatrix::from_raw_parts(
            total,
            total,
            self.col_ptr.clone(),
            self.row_ind.clone(),
            values,
        )
    }

    /// Applies a symmetric permutation to the static skeleton (mirrors
    /// `qp::ipm_core::kkt::AugmentedKktCache::permute`), remapping every
    /// dynamic slot into the permuted index space so `materialize` on the
    /// result needs no further permutation work per iteration.
    fn permute(&self, perm: &[usize]) -> KktSkeleton {
        let total = self.total();
        debug_assert_eq!(perm.len(), total);

        let mut inv_perm = vec![0usize; total];
        for (k, &i) in perm.iter().enumerate() {
            inv_perm[i] = k;
        }

        let nnz = self.row_ind.len();
        // (new_row, new_col, orig_slot)
        let mut entries: Vec<(usize, usize, usize)> = Vec::with_capacity(nnz);
        for col in 0..total {
            let new_col = inv_perm[col];
            for s in self.col_ptr[col]..self.col_ptr[col + 1] {
                let row = self.row_ind[s];
                let new_row = inv_perm[row];
                let (r, c) = if new_row <= new_col {
                    (new_row, new_col)
                } else {
                    (new_col, new_row)
                };
                entries.push((r, c, s));
            }
        }
        entries.sort_unstable_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));

        let mut new_of_orig = vec![usize::MAX; nnz];
        let mut new_col_ptr = Vec::with_capacity(total + 1);
        let mut new_row_ind = Vec::with_capacity(nnz);
        let mut new_static_values = Vec::with_capacity(nnz);
        new_col_ptr.push(0);
        let mut cur_col = 0usize;
        for &(r, c, orig_slot) in &entries {
            while cur_col < c {
                new_col_ptr.push(new_row_ind.len());
                cur_col += 1;
            }
            let new_slot = new_row_ind.len();
            new_row_ind.push(r);
            new_static_values.push(self.static_values[orig_slot]);
            new_of_orig[orig_slot] = new_slot;
        }
        while cur_col < total {
            new_col_ptr.push(new_row_ind.len());
            cur_col += 1;
        }

        let remap =
            |slots: &[usize]| -> Vec<usize> { slots.iter().map(|&s| new_of_orig[s]).collect() };
        KktSkeleton {
            col_ptr: new_col_ptr,
            row_ind: new_row_ind,
            static_values: new_static_values,
            w2_slots: remap(&self.w2_slots),
            border_slots: remap(&self.border_slots),
            // Masks index the dynamic-entry ordinal, which `remap` keeps
            // positionally stable, so they carry over unchanged.
            w2_soc_diag: self.w2_soc_diag.clone(),
            border_diag: self.border_diag.clone(),
            dx_diag_slot: remap(&self.dx_diag_slot),
            dy_diag_slot: remap(&self.dy_diag_slot),
            n: self.n,
            p: self.p,
            m: self.m,
            n_border: self.n_border,
        }
    }
}

/// Builds the static (unpermuted) KKT skeleton from the problem's `A`
/// (`p x n`), `G` (`m x n`), and cone block dimensions. Column layout:
/// `[0,n)` = `dx`, `[n,n_e)` = `aux_u` (`n_e = n + n_border`), `[n_e,n_e+p)`
/// = `dy`, `[n_e+p,n_e+p+m)` = `dz`, `[n_e+p+m,total)` = `aux_v` (Phase 3b;
/// one `aux_u`/`aux_v` pair per second-order cone at or above
/// `cone::SOC_BORDER_MIN_DIM`, discarded from the solve after use -- see
/// `solve_dir`; placement rationale in the module doc comment).
fn build_skeleton(a: &CscMatrix, g: &CscMatrix, blk: &Blocks, n: usize, p: usize) -> KktSkeleton {
    let m = blk.dim();
    let n_border = blk.n_border();
    let n_e = n + n_border;
    let total = n_e + p + m + n_border;
    debug_assert_eq!(a.ncols(), n);
    debug_assert_eq!(g.ncols(), n);
    debug_assert_eq!(a.nrows(), p);
    debug_assert_eq!(g.nrows(), m);

    let mut col_entries: Vec<Vec<(usize, f64, Option<SlotTag>)>> =
        (0..total).map(|_| Vec::new()).collect();

    for j in 0..n {
        col_entries[j].push((j, 0.0, Some(SlotTag::DxDiag(j))));
    }
    // `aux_u` corners: static `+1`, purely diagonal within `[dx, aux_u]`
    // (no coupling to `dx` or to other `aux_u`s -- only to `dz` rows, added
    // below from the `dz`-column side since `aux_u`'s column index is
    // always smaller).
    for bi in 0..blk.soc.len() {
        if let Some(idx) = blk.border_idx(bi) {
            let col = n + idx;
            col_entries[col].push((col, 1.0, None));
        }
    }
    for j in 0..n {
        for k in a.col_ptr()[j]..a.col_ptr()[j + 1] {
            let row_k = a.row_ind()[k];
            col_entries[n_e + row_k].push((j, a.values()[k], None));
        }
    }
    for k in 0..p {
        col_entries[n_e + k].push((n_e + k, 0.0, Some(SlotTag::DyDiag(k))));
    }
    for j in 0..n {
        for k in g.col_ptr()[j]..g.col_ptr()[j + 1] {
            let row_i = g.row_ind()[k];
            col_entries[n_e + p + row_i].push((j, g.values()[k], None));
        }
    }
    let mut w2_count = 0usize;
    let mut w2_soc_diag =
        vec![false; blk.l + blk.soc.iter().map(|&d| d * (d + 1) / 2).sum::<usize>()];
    cone::visit_w2_pattern(blk, |r, c, is_diag| {
        col_entries[n_e + p + c].push((n_e + p + r, 0.0, Some(SlotTag::W2(w2_count))));
        // Orthant diagonals occupy rows `< blk.l`; everything else on the
        // diagonal is an SOC diagonal (W2REG floor target).
        w2_soc_diag[w2_count] = is_diag && r >= blk.l;
        w2_count += 1;
    });
    w2_soc_diag.truncate(w2_count);

    // Rank-1-border representation (Phase 3b): dynamic diagonal/coupling
    // entries via the shared visitor (kept in lockstep with
    // `Scaling::border_values` by construction, both driven by the same
    // per-SOC iteration order). `aux_u` sits *before* `dz` (column `n+idx`
    // < any `dz` row), so its coupling is stored from the `dz` column's
    // side (row = `aux_u`'s smaller index); `aux_v` sits *after* `dz`
    // (column `n_e+p+m+idx` > any `dz` row), so its coupling is stored from
    // its own column's side (row = `dz`'s smaller index) -- both are valid
    // upper-triangular (`row <= col`) placements of the same symmetric
    // entry. The two static corners (`+1`/`-1`, exact constants regardless
    // of NT scaling) never change, so get no `SlotTag`, mirroring how
    // `A`/`G`'s own structural entries above get `None`.
    let mut border_count = 0usize;
    let mut border_diag: Vec<bool> = Vec::new();
    cone::visit_border_pattern(blk, |r, kind| {
        let dz_row = n_e + p + r;
        match kind {
            cone::BorderEntryKind::Diag => {
                col_entries[dz_row].push((dz_row, 0.0, Some(SlotTag::Border(border_count))));
                border_diag.push(true);
            }
            cone::BorderEntryKind::CouplingU(idx) => {
                let u_col = n + idx;
                col_entries[dz_row].push((u_col, 0.0, Some(SlotTag::Border(border_count))));
                border_diag.push(false);
            }
            cone::BorderEntryKind::CouplingV(idx) => {
                let v_col = n_e + p + m + idx;
                col_entries[v_col].push((dz_row, 0.0, Some(SlotTag::Border(border_count))));
                border_diag.push(false);
            }
        }
        border_count += 1;
    });
    // `aux_v` corners: static `-1`.
    for bi in 0..blk.soc.len() {
        if let Some(idx) = blk.border_idx(bi) {
            let col = n_e + p + m + idx;
            col_entries[col].push((col, -1.0, None));
        }
    }

    for entries in col_entries.iter_mut() {
        entries.sort_by_key(|&(r, _, _)| r);
    }

    let nnz: usize = col_entries.iter().map(|v| v.len()).sum();
    let mut col_ptr = Vec::with_capacity(total + 1);
    let mut row_ind = Vec::with_capacity(nnz);
    let mut static_values = Vec::with_capacity(nnz);
    let mut dx_diag_slot = vec![0usize; n];
    let mut dy_diag_slot = vec![0usize; p];
    let mut w2_slots = vec![0usize; w2_count];
    let mut border_slots = vec![0usize; border_count];
    col_ptr.push(0);
    for entries in col_entries.into_iter() {
        for (row, val, tag) in entries {
            let slot = row_ind.len();
            row_ind.push(row);
            static_values.push(val);
            match tag {
                Some(SlotTag::DxDiag(j)) => dx_diag_slot[j] = slot,
                Some(SlotTag::DyDiag(k)) => dy_diag_slot[k] = slot,
                Some(SlotTag::W2(idx)) => w2_slots[idx] = slot,
                Some(SlotTag::Border(idx)) => border_slots[idx] = slot,
                None => {}
            }
        }
        col_ptr.push(row_ind.len());
    }

    KktSkeleton {
        col_ptr,
        row_ind,
        static_values,
        w2_slots,
        border_slots,
        w2_soc_diag,
        border_diag,
        dx_diag_slot,
        dy_diag_slot,
        n,
        p,
        m,
        n_border,
    }
}

/// Which rung of [`factorize_with_retry`]'s escalation ladder succeeded on
/// the previous outer IPM iteration. Ill-conditioning evolves continuously
/// along the central path (the NT scaling changes a bounded amount per
/// step), so the level that worked last iteration is the best starting guess
/// for this one -- without it, a trajectory pinned at the equilibration
/// rung (e.g. a diverging Farkas-ray run) would re-walk all
/// [`REG_RETRY_MAX`] failing ladder rungs every iteration.
enum EscalationHint {
    /// The f64 ladder succeeded at this `delta`. The next call starts one
    /// rung *below* (floored at [`REG_DELTA_INIT`]) so the ladder can decay
    /// back to minimal regularization as conditioning recovers.
    Ladder(f64),
    /// The Jacobi-equilibration rung succeeded; try it first next call.
    Equilibrated,
}

/// Reusable state across all outer IPM iterations: the static skeleton
/// (unpermuted, used for the sanity probe's `K*sol` check and the identity
/// fallback), its AMD-permuted counterpart (used for the fast factorization
/// path), the cached symbolic Cholesky (sparsity-pattern-invariant across
/// regularization retries and outer iterations), and the previous
/// iteration's successful escalation rung.
pub(super) struct KktCaches {
    base: KktSkeleton,
    perm: Vec<usize>,
    permuted: KktSkeleton,
    symbolic: Option<Arc<faer::sparse::linalg::cholesky::SymbolicCholesky<usize>>>,
    /// Size of the positive-definite half (`dx` plus every `aux_u`; see
    /// `KktSkeleton::n_e`), used as the MINRES block-diagonal
    /// preconditioner's `n_top`.
    n_top: usize,
    hint: EscalationHint,
    /// #153 diag: `delta` and rung label of the factor the last
    /// `factorize_with_retry` returned, for the Newton-residual recheck.
    pub diag_delta: f64,
    pub diag_path: &'static str,
    /// #153 diag: materialized values of `K(delta=REG_DELTA_INIT)` from the
    /// previous `factorize_with_retry` call (adjacent-iteration movement).
    pub prev_base_vals: Option<Vec<f64>>,
    pub prev_base_hash: u64,
    pub call_no: usize,
}

pub(super) fn build_kkt_caches(
    a: &CscMatrix,
    g: &CscMatrix,
    blk: &Blocks,
    n: usize,
    p: usize,
    deadline: Option<Instant>,
) -> KktCaches {
    let base = build_skeleton(a, g, blk, n, p);
    let mut perm = amd_pinned_aux(&base, deadline);
    if let Some(path) = std::env::var_os("Q153_FORCE_ORDER") {
        let vec = std::fs::read(path).unwrap();
        perm = vec
            .chunks_exact(8)
            .map(|v| f64::from_le_bytes(v.try_into().unwrap()) as usize)
            .collect();
        assert_eq!(perm.len(), base.total());
    }
    if std::env::var_os("Q153_STAGE_DIR").is_some() {
        let order = perm.iter().map(|&i| i as f64).collect::<Vec<_>>();
        super::h4_vector("kkt_order", &order);
    }
    let permuted = base.permute(&perm);
    let n_top = base.n_e();
    KktCaches {
        base,
        perm,
        permuted,
        symbolic: None,
        n_top,
        hint: EscalationHint::Ladder(REG_DELTA_INIT),
        diag_delta: REG_DELTA_INIT,
        diag_path: "none",
        prev_base_vals: None,
        prev_base_hash: 0,
        call_no: 0,
    }
}

/// AMD ordering with every auxiliary (border) column excluded from AMD's
/// input and pinned, in original order, to the *end* of the permutation
/// (`aux_u` block then `aux_v` block).
///
/// A correctness requirement, not an optimization: faer's AMD declares any
/// node of degree `> 10*sqrt(total)` a "dense node" and defers all such
/// nodes past every sparse node. `aux_u`'s column is dense in its cone's
/// `d` rows, so past that threshold AMD reshuffles the `dx`/`dz`
/// elimination order it couples -- measured (`n=m=d`, `p=1`): the healthy
/// `dx`-before-`dz` order flips from 202/202 to 0/202 at `d=202`, degrading
/// Newton directions to `O(1)` garbage failing the health probe. Pinning
/// the aux columns last processes `[dx, dy, dz]` first and applies the
/// rank-1 corrections as final Schur updates -- textbook bordered-system
/// elimination, `O(d)` fill per aux column (`conic_border_l_fill_stays_
/// linear` measures `4.0*d` at `d=100,000`). Sentinel (verified by revert):
/// `conic_kkt_direction_matches_dense_schur_oracle` case
/// `single_large_soc_border` (d=300, past the cutoff) fails without pinning.
fn amd_pinned_aux(base: &KktSkeleton, deadline: Option<Instant>) -> Vec<usize> {
    let total = base.total();
    if base.n_border == 0 {
        return amd_with_deadline(total, &base.col_ptr, &base.row_ind, deadline);
    }
    let n_e = base.n_e();
    let core_end = n_e + base.p + base.m;
    // Core (non-aux) node list: `dx` `[0,n)`, `dy`/`dz` `[n_e, core_end)`.
    // `aux_u` `[n, n_e)` and `aux_v` `[core_end, total)` are excluded.
    let mut core_of_full = vec![usize::MAX; total];
    let mut full_of_core = Vec::with_capacity(total - 2 * base.n_border);
    for i in (0..base.n).chain(n_e..core_end) {
        core_of_full[i] = full_of_core.len();
        full_of_core.push(i);
    }
    let n_core = full_of_core.len();

    // Sub-pattern over core nodes only (upper triangle is preserved:
    // core index order is monotone in the full index order).
    let mut sub_col_ptr = Vec::with_capacity(n_core + 1);
    let mut sub_row_ind = Vec::new();
    sub_col_ptr.push(0);
    for &col in &full_of_core {
        for k in base.col_ptr[col]..base.col_ptr[col + 1] {
            let row = base.row_ind[k];
            if core_of_full[row] != usize::MAX {
                sub_row_ind.push(core_of_full[row]);
            }
        }
        sub_col_ptr.push(sub_row_ind.len());
    }

    let sub_perm = amd_with_deadline(n_core, &sub_col_ptr, &sub_row_ind, deadline);
    let mut perm = Vec::with_capacity(total);
    perm.extend(sub_perm.iter().map(|&k| full_of_core[k]));
    perm.extend(base.n..n_e); // aux_u block
    perm.extend(core_end..total); // aux_v block
    debug_assert_eq!(perm.len(), total);
    perm
}

/// Factorizes the augmented KKT matrix for the current NT scaling `sc`,
/// growing the static `dx`/`dy` regularization on factorization failure or
/// an unhealthy sanity probe (`probe_rhs`, the real affine-step RHS) up to
/// [`REG_RETRY_MAX`] times (mirrors
/// `qp::ipm_core::ippmm::factorize::factorize_kkt_with_retry`'s retry
/// ladder), then escalating through Jacobi equilibration, DD-LDL, and
/// MINRES-on-the-raw-matrix. Returns `None` on deadline expiry or when every
/// health-checked rung fails.
pub(super) fn factorize_with_retry(
    caches: &mut KktCaches,
    sc: &Scaling,
    blk: &Blocks,
    probe_rhs: &[f64],
    deadline: Option<Instant>,
    kkt_cfg: &KktConfig,
) -> Option<ConicFactor> {
    let dg = super::q153diag::diag();
    caches.call_no += 1;
    if std::env::var_os("Q153_STAGE_DIR").is_some() {
        if caches.call_no == 1 {
            let mat = caches
                .base
                .materialize(sc, blk, REG_DELTA_INIT, REG_DELTA_INIT);
            super::h4_csc("initial_kkt", &mat);
        }
        if let Ok(calls) = std::env::var("Q153_DUMP_KKT_CALL") {
            if calls
                .split(',')
                .any(|v| v.parse::<usize>().unwrap() == caches.call_no)
            {
                let mat = caches
                    .base
                    .materialize(sc, blk, REG_DELTA_INIT, REG_DELTA_INIT);
                super::h4_csc(&format!("call{}_kkt", caches.call_no), &mat);
                super::h4_vector(&format!("call{}_rhs", caches.call_no), probe_rhs);
            }
        }
    }
    if dg.trace {
        // Adjacent-call movement of the unregularized system input: if the
        // ladder keeps rejecting "the same matrix", ||K_it - K_it-1||/||K||
        // quantifies how real the change was.
        let cur = caches
            .base
            .materialize(sc, blk, REG_DELTA_INIT, REG_DELTA_INIT);
        let h = super::q153diag::hash_csc(cur.values(), cur.row_ind());
        let reld = super::q153diag::rel_diff_norm(
            caches.prev_base_vals.as_deref().unwrap_or(&[]),
            cur.values(),
        );
        eprintln!(
            "[q153m-kdiff] call={} hash={:016x} hash_eq_prev={} rel_dF={:.3e}",
            caches.call_no,
            h,
            caches.prev_base_hash == h,
            reld.unwrap_or(f64::NAN)
        );
        // #153 L4-A-1: finiteness / dynamic range of the materialized KKT
        // (delta=1e-10 base) — separates "assembly produced garbage" from
        // "finite matrix that the factorization cannot absorb".
        let n_nonfinite = cur.values().iter().filter(|v| !v.is_finite()).count();
        let mut max_abs = 0.0_f64;
        let mut min_abs_nz = f64::INFINITY;
        for v in cur.values() {
            if v.is_finite() {
                let a = v.abs();
                max_abs = max_abs.max(a);
                if a > 0.0 {
                    min_abs_nz = min_abs_nz.min(a);
                }
            }
        }
        eprintln!(
            "[q153m-kmat] call={} nonfinite={n_nonfinite} maxabs={max_abs:.3e} minabs_nz={min_abs_nz:.3e}",
            caches.call_no
        );
        caches.prev_base_hash = h;
        caches.prev_base_vals = Some(cur.values().to_vec());
    }
    let mut rung_log = |path: &str,
                        delta: f64,
                        mat: &CscMatrix,
                        outcome: &str,
                        rel: f64,
                        amp: f64| {
        super::q153diag::note_rung(path, outcome == "ok");
        if dg.trace {
            eprintln!(
                "[q153m-rung] path={} delta={:.3e} hash={:016x} outcome={} rel_resid={:.3e} rel_tol={:.1e} amplif={:.3e} amp_max={:.3e}",
                path, delta,
                super::q153diag::hash_csc(mat.values(), mat.row_ind()),
                outcome, rel, LDL_HEALTH_REL_TOL, amp, 1.0 / f64::EPSILON
            );
        }
    };
    // Diagnostic experiment (d): single-rung restrictions. Defaults (All)
    // preserve the production control flow exactly.
    let sel = dg.ladder;
    if sel == super::q153diag::LadderSel::MinresOnly {
        return factorize_minres_only(caches, sc, blk, probe_rhs, deadline, &mut rung_log);
    }

    // A trajectory pinned at the equilibration rung skips the (known-failing)
    // ladder. On equilibration failure the hint is reset and the full ladder
    // below still runs, so this is purely a fast path, never a narrowing.
    if matches!(caches.hint, EscalationHint::Equilibrated)
        && sel != super::q153diag::LadderSel::F64Only
    {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return None;
        }
        if let Some((f, mat, rel, amp)) =
            try_equilibrated(caches, sc, blk, probe_rhs, deadline, kkt_cfg)
        {
            rung_log("equil-fast", REG_DELTA_INIT, &mat, "ok", rel, amp);
            caches.diag_delta = REG_DELTA_INIT;
            caches.diag_path = "equil";
            return Some(f);
        }
        rung_log(
            "equil-fast",
            REG_DELTA_INIT,
            &caches
                .base
                .materialize(sc, blk, REG_DELTA_INIT, REG_DELTA_INIT),
            "unhealthy-or-err",
            f64::NAN,
            f64::NAN,
        );
        caches.hint = EscalationHint::Ladder(REG_DELTA_INIT);
    }

    let mut delta = match caches.hint {
        EscalationHint::Ladder(d) => (d / REG_GROWTH).max(REG_DELTA_INIT),
        EscalationHint::Equilibrated => REG_DELTA_INIT,
    };
    if sel == super::q153diag::LadderSel::EquilOnly {
        if let Some((f, mat, rel, amp)) =
            try_equilibrated(caches, sc, blk, probe_rhs, deadline, kkt_cfg)
        {
            rung_log("equil-only", REG_DELTA_INIT, &mat, "ok", rel, amp);
            caches.diag_delta = REG_DELTA_INIT;
            caches.diag_path = "equil";
            return Some(f);
        }
        return None;
    }
    for _ in 0..REG_RETRY_MAX {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return None;
        }
        let pre_permuted = caches.permuted.materialize(sc, blk, delta, delta);
        let unpermuted = caches.base.materialize(sc, blk, delta, delta);
        match factorize_kkt_pre_permuted_cached_par(
            &pre_permuted,
            &unpermuted,
            &caches.perm,
            deadline,
            kkt_cfg,
            Some(caches.n_top),
            caches.symbolic.clone(),
            faer::Par::Seq,
        ) {
            Ok(f) => {
                if caches.symbolic.is_none() {
                    caches.symbolic = f.symbolic_arc();
                }
                let (healthy, rel, amp) = probe_kkt_health_diag(&f, &unpermuted, probe_rhs);
                if healthy {
                    rung_log("f64ladder", delta, &unpermuted, "ok", rel, amp);
                    caches.hint = EscalationHint::Ladder(delta);
                    caches.diag_delta = delta;
                    caches.diag_path = "f64ladder";
                    return Some(ConicFactor::direct(f));
                }
                rung_log("f64ladder", delta, &unpermuted, "probe-reject", rel, amp);
            }
            Err(otspot_num::linalg::kkt_solver::KktError::DeadlineExceeded) => return None,
            Err(err) => {
                rung_log(
                    "f64ladder",
                    delta,
                    &unpermuted,
                    &format!("factor-err-{err:?}"),
                    f64::NAN,
                    f64::NAN,
                );
            }
        }
        let next = (delta * REG_GROWTH).min(REG_CEILING);
        if next == delta {
            break;
        }
        delta = next;
    }
    if sel == super::q153diag::LadderSel::F64Only {
        return None;
    }

    // Jacobi-equilibration escalation (see [`try_equilibrated`]).
    if deadline.is_some_and(|d| Instant::now() >= d) {
        return None;
    }
    if let Some((f, mat, rel, amp)) =
        try_equilibrated(caches, sc, blk, probe_rhs, deadline, kkt_cfg)
    {
        rung_log("equil", REG_DELTA_INIT, &mat, "ok", rel, amp);
        caches.hint = EscalationHint::Equilibrated;
        caches.diag_delta = REG_DELTA_INIT;
        caches.diag_path = "equil";
        return Some(f);
    }
    rung_log(
        "equil",
        REG_DELTA_INIT,
        &caches
            .base
            .materialize(sc, blk, REG_DELTA_INIT, REG_DELTA_INIT),
        "unhealthy-or-err",
        f64::NAN,
        f64::NAN,
    );
    // Ladder and equilibration both failed: remember the ceiling so the next
    // iteration reaches the deeper rungs after ~2 ladder tries instead of
    // re-walking every rung. (No hints exist for DD/MINRES: the
    // cheap-and-exact equilibration attempt should always precede them.)
    caches.hint = EscalationHint::Ladder(REG_CEILING);

    // DD-LDL (TwoFloat, ~106-bit) escalation. The f64 ladder above only grows
    // `delta` on the `dx`/`dy` diagonals — irrelevant when the true ill-
    // conditioning lives in `W^2` (deliberately unregularized, see module doc),
    // e.g. a conflicting orthant/SOC pair where `s_i` has shrunk enough that
    // f64's ~16 digits can no longer resolve `W^2_ii`. Still health-probed
    // against the same clamp thresholds as the f64 path (`otspot_num::linalg::
    // ldl_dd`'s `EPSILON`/`DELTA`), so once `W^2_ii` underflows that shared
    // threshold extra mantissa bits alone cannot recover it (confirmed:
    // `socp_degenerate_fixed_var_infeasible_gets_certificate` plateaus the same
    // under DD as f64). Materialized at REG_DELTA_INIT, not the ladder's final
    // `delta`: a larger `dx`/`dy` regularization buys nothing and would only
    // perturb the system MINRES needs exact.
    let unpermuted = caches
        .base
        .materialize(sc, blk, REG_DELTA_INIT, REG_DELTA_INIT);
    if !kkt_cfg.dd_ldl {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return None;
        }
        let dd_cfg = KktConfig {
            dd_ldl: true,
            ..*kkt_cfg
        };
        match factorize_kkt_with_cached_perm_par(
            &unpermuted,
            &caches.perm,
            deadline,
            &dd_cfg,
            Some(caches.n_top),
            faer::Par::Seq,
        ) {
            Ok(f) => {
                let (healthy, rel, amp) = probe_kkt_health_diag(&f, &unpermuted, probe_rhs);
                rung_log(
                    "dd-ldl",
                    REG_DELTA_INIT,
                    &unpermuted,
                    if healthy { "ok" } else { "probe-reject" },
                    rel,
                    amp,
                );
                if healthy {
                    caches.diag_delta = REG_DELTA_INIT;
                    caches.diag_path = "dd-ldl";
                    return Some(ConicFactor::direct(f));
                }
            }
            Err(err) => rung_log(
                "dd-ldl",
                REG_DELTA_INIT,
                &unpermuted,
                &format!("factor-err-{err:?}"),
                f64::NAN,
                f64::NAN,
            ),
        }
    }

    factorize_minres_only(caches, sc, blk, probe_rhs, deadline, &mut rung_log)
}

/// MINRES-on-the-raw-matrix escalation rung, split out so the diagnostic
/// ladder selector can run it in isolation.
fn factorize_minres_only(
    caches: &mut KktCaches,
    sc: &Scaling,
    blk: &Blocks,
    probe_rhs: &[f64],
    deadline: Option<Instant>,
    rung_log: &mut dyn FnMut(&str, f64, &CscMatrix, &str, f64, f64),
) -> Option<ConicFactor> {
    // MINRES instead works directly with the exact stored matrix entries via
    // mat-vec products, so it is not subject to that clamp; the
    // block-diagonal preconditioner (`n_top = caches.n_top`, the `[dx, aux_u]`
    // PD group) keeps it effective on this saddle-point structure. Tight
    // tolerance + iterative refinement since this is a last-resort accurate
    // solve, not the loose inexact-Newton search direction used elsewhere.
    const MINRES_LAST_RESORT_TOL: f64 = 1e-10;
    const MINRES_LAST_RESORT_IR: usize = 2;
    let unpermuted = caches
        .base
        .materialize(sc, blk, REG_DELTA_INIT, REG_DELTA_INIT);
    let minres_matrix = unpermuted.clone();
    let minres = PreconditionedMinres::with_block_diag_inexact(
        unpermuted,
        caches.n_top,
        MINRES_LAST_RESORT_TOL,
        MINRES_LAST_RESORT_IR,
    );
    let mut probe_sol = vec![0.0; caches.base.total()];
    let minres_result = minres.solve(probe_rhs, &mut probe_sol, deadline);
    if minres_result.is_ok() {
        let factor = KktFactor::Iterative(minres);
        let (healthy, rel, amp) = probe_kkt_health_diag(&factor, &minres_matrix, probe_rhs);
        rung_log(
            "minres",
            REG_DELTA_INIT,
            &minres_matrix,
            if healthy { "ok" } else { "probe-reject" },
            rel,
            amp,
        );
        if healthy {
            let _ = &probe_sol;
            caches.diag_delta = REG_DELTA_INIT;
            caches.diag_path = "minres";
            // Hand back the very factor that was probed (`solve` is `&self`
            // for the iterative backend, so the probe consumed nothing).
            return Some(ConicFactor::direct(factor));
        }
    } else {
        let mat = caches
            .base
            .materialize(sc, blk, REG_DELTA_INIT, REG_DELTA_INIT);
        rung_log(
            "minres",
            REG_DELTA_INIT,
            &mat,
            "solve-err",
            f64::NAN,
            f64::NAN,
        );
    }
    None
}

/// Jacobi (symmetric diagonal) equilibration escalation rung. `faer`'s LDL
/// clamps any pivot below a *fixed* magnitude regardless of the rest of
/// the matrix (see the module doc); a conflicting orthant/SOC pair's
/// `W^2_ii` can underflow that threshold while other rows stay `O(1)`.
/// Rescaling `K -> D K D` with `D_i = 1/sqrt(|K_ii|)` (applied to every
/// row) normalises every diagonal to exactly `+-1`, so no diagonal is
/// ever "small" relative to the fixed clamp regardless of the original
/// dynamic range -- the tiny value survives instead as a large but
/// finite off-diagonal, which the clamp does not touch. Solving `(D K
/// D) x' = D rhs` then recovering `x = D x'`
/// ([`ConicFactor::equilibrated`]) is exact, not approximate -- unlike
/// DD/MINRES, which hit the identical premature plateau (measured:
/// `socp_degenerate_fixed_var_infeasible_gets_certificate`). Reuses
/// `caches.perm`/`caches.symbolic`: equilibration only rescales values,
/// the sparsity pattern is unchanged.
fn try_equilibrated(
    caches: &KktCaches,
    sc: &Scaling,
    blk: &Blocks,
    probe_rhs: &[f64],
    deadline: Option<Instant>,
    kkt_cfg: &KktConfig,
) -> Option<(ConicFactor, CscMatrix, f64, f64)> {
    let unpermuted = caches
        .base
        .materialize(sc, blk, REG_DELTA_INIT, REG_DELTA_INIT);
    let (scaled, d) = equilibrate(&unpermuted);
    let (perm_col_ptr, perm_row_ind, perm_values) = otspot_num::linalg::amd::permute_sym_upper(
        scaled.nrows(),
        scaled.col_ptr(),
        scaled.row_ind(),
        scaled.values(),
        &caches.perm,
    );
    let pre_permuted_scaled = CscMatrix::from_raw_parts(
        scaled.nrows(),
        scaled.ncols(),
        perm_col_ptr,
        perm_row_ind,
        perm_values,
    );
    if let Ok(f) = factorize_kkt_pre_permuted_cached_par(
        &pre_permuted_scaled,
        &scaled,
        &caches.perm,
        deadline,
        kkt_cfg,
        Some(caches.n_top),
        caches.symbolic.clone(),
        faer::Par::Seq,
    ) {
        let scaled_rhs: Vec<f64> = probe_rhs.iter().zip(&d).map(|(&r, &di)| r * di).collect();
        let (healthy, rel, amp) = probe_kkt_health_diag(&f, &scaled, &scaled_rhs);
        if healthy {
            return Some((ConicFactor::equilibrated(f, d), scaled, rel, amp));
        }
    }
    None
}

/// Symmetric diagonal equilibration `K -> D K D`, `D_i = 1/sqrt(|K_ii|)`.
/// `mat` must be upper-triangular with every diagonal entry present. Every
/// conic KKT diagonal is nonzero by construction (`dx`'s `delta_p > 0`,
/// `dy`'s `-delta_d < 0`, `dz`'s `-W^2_ii < 0`), but `W^2_ii = s_i/z_i` can
/// underflow to an exact `0.0` (or a subnormal whose reciprocal overflows)
/// in `f64` on extreme trajectories -- those rows fall back to `D_i = 1`
/// (no scaling) rather than poisoning the whole matrix with `inf`/`NaN`.
/// Returns the scaled matrix and `D`.
fn equilibrate(mat: &CscMatrix) -> (CscMatrix, Vec<f64>) {
    let n = mat.nrows();
    let mut diag = vec![0.0_f64; n];
    for col in 0..n {
        for k in mat.col_ptr()[col]..mat.col_ptr()[col + 1] {
            if mat.row_ind()[k] == col {
                diag[col] = mat.values()[k];
                break;
            }
        }
    }
    let d: Vec<f64> = diag
        .iter()
        .map(|&v| {
            let s = v.abs();
            // `1.0/s` guards subnormal `s` whose reciprocal overflows even
            // though `1/sqrt(s)` alone would still be finite: the scaled
            // diagonal is computed as `v * d_i * d_i = v / s`, so `1/s` is
            // the quantity that must stay finite.
            if s > 0.0 && (1.0 / s).is_finite() {
                1.0 / s.sqrt()
            } else {
                1.0
            }
        })
        .collect();
    let mut values = mat.values().to_vec();
    for col in 0..n {
        for k in mat.col_ptr()[col]..mat.col_ptr()[col + 1] {
            let row = mat.row_ind()[k];
            values[k] *= d[row] * d[col];
        }
    }
    let scaled =
        CscMatrix::from_raw_parts(n, n, mat.col_ptr().to_vec(), mat.row_ind().to_vec(), values);
    (scaled, d)
}

/// A [`KktFactor`] together with an optional symmetric diagonal
/// equilibration (see [`equilibrate`]). `solve` transparently rescales the
/// RHS/solution around the wrapped factor's own (possibly-equilibrated)
/// solve; callers never need to know whether equilibration was used.
pub(super) struct ConicFactor {
    factor: KktFactor,
    scale: Option<Vec<f64>>,
}

impl ConicFactor {
    /// `nnz(L)` of the direct LDL factor (`None` for the DD / MINRES
    /// backends). Used by the `O(d)`-fill fence for the border
    /// representation (`conic_border_l_fill_stays_linear`) and by the
    /// `OTSPOT_Q153_PERF` measurement contract.
    pub(super) fn nnz_l(&self) -> Option<usize> {
        match &self.factor {
            KktFactor::Direct(f) => Some(f.nnz_l()),
            _ => None,
        }
    }

    fn direct(factor: KktFactor) -> Self {
        Self {
            factor,
            scale: None,
        }
    }

    fn equilibrated(factor: KktFactor, d: Vec<f64>) -> Self {
        Self {
            factor,
            scale: Some(d),
        }
    }

    pub(super) fn solve(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        deadline: Option<Instant>,
    ) -> Result<(), KktError> {
        match &self.scale {
            None => self.factor.solve_with_deadline(rhs, sol, deadline),
            Some(d) => {
                let scaled_rhs: Vec<f64> = rhs.iter().zip(d).map(|(&r, &di)| r * di).collect();
                let mut scaled_sol = vec![0.0; rhs.len()];
                self.factor
                    .solve_with_deadline(&scaled_rhs, &mut scaled_sol, deadline)?;
                for (o, (&s, &di)) in sol.iter_mut().zip(scaled_sol.iter().zip(d)) {
                    *o = s * di;
                }
                Ok(())
            }
        }
    }
}

/// (A) `||K*sol-rhs|| / ||rhs|| <= LDL_HEALTH_REL_TOL` (LDL breakdown sanity,
/// eps-independent) (B) `||sol||_inf / ||rhs||_inf <= 1/eps_machine` (cond(K)
/// stays within f64 range). Mirrors
/// `qp::ipm_core::ippmm::factorize::probe_ldl_health`.
#[allow(dead_code)] // kept as the bool-facing twin of probe_kkt_health_diag (used by tests)
fn probe_kkt_health(f: &KktFactor, mat: &CscMatrix, rhs: &[f64]) -> bool {
    let (ok, _, _) = probe_kkt_health_diag(f, mat, rhs);
    ok
}

/// Numeric twin of [`probe_kkt_health`]: returns `(ok, rel_resid, amplification)`
/// so the #153 trace can show *how far* a rung was from the thresholds, not
/// just that it was rejected. The bool semantics are identical.
fn probe_kkt_health_diag(f: &KktFactor, mat: &CscMatrix, rhs: &[f64]) -> (bool, f64, f64) {
    let dim = mat.nrows();
    if rhs.iter().any(|v| !v.is_finite()) || mat.values().iter().any(|v| !v.is_finite()) {
        return (false, f64::NAN, f64::NAN);
    }
    let rhs_inf = rhs.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
    if rhs_inf <= 0.0 || !rhs_inf.is_finite() {
        return (true, 0.0, 0.0);
    }
    let mut sol = vec![0.0_f64; dim];
    if f.solve(rhs, &mut sol).is_err() {
        return (false, f64::NAN, f64::NAN);
    }
    if sol.iter().any(|v| !v.is_finite()) {
        return (false, f64::NAN, f64::NAN);
    }

    let mut kx = vec![0.0_f64; dim];
    for col in 0..mat.ncols() {
        for k in mat.col_ptr()[col]..mat.col_ptr()[col + 1] {
            let row = mat.row_ind()[k];
            let val = mat.values()[k];
            kx[row] += val * sol[col];
            if row != col {
                kx[col] += val * sol[row];
            }
        }
    }
    let resid_inf = (0..dim)
        .map(|i| (rhs[i] - kx[i]).abs())
        .try_fold(0.0_f64, |acc, residual| {
            residual.is_finite().then(|| acc.max(residual))
        });
    let Some(resid_inf) = resid_inf else {
        return (false, f64::NAN, f64::NAN);
    };
    let rel_resid = resid_inf / rhs_inf;
    let sol_inf = sol.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let amplification = sol_inf / rhs_inf;
    let f64_precision_ceiling = 1.0 / f64::EPSILON;
    (
        rel_resid.is_finite()
            && rel_resid <= LDL_HEALTH_REL_TOL
            && amplification.is_finite()
            && amplification <= f64_precision_ceiling,
        rel_resid,
        amplification,
    )
}

/// #153 diag: solve one Newton system and independently recompute
/// `||rhs - K*sol||_inf / ||rhs||_inf` against the materialized regularized
/// system `K(caches.diag_delta)`, where `sol` is the *full* solution vector
/// (including border auxiliaries). Separates factorization health from
/// direction accuracy (trace item (B)).
pub(super) fn solve_dir_traced(
    factor: &ConicFactor,
    caches: &KktCaches,
    g: &CscMatrix,
    sc: &Scaling,
    blk: &Blocks,
    n: usize,
    p: usize,
    m: usize,
    rx: &[f64],
    ry: &[f64],
    rz: &[f64],
    rc: &[f64],
    deadline: Option<Instant>,
) -> Result<(SearchDirection, f64, f64), KktError> {
    let rhs = build_rhs(sc, blk, n, p, m, rx, ry, rz, rc);
    let n_e = n + blk.n_border();
    let total = n_e + p + m + blk.n_border();
    let mut sol = vec![0.0; total];
    factor.solve(&rhs, &mut sol, deadline)?;
    let delta = caches.diag_delta;
    let kmat = caches.base.materialize(sc, blk, delta, delta);
    let mut kx = vec![0.0; total];
    for col in 0..total {
        for k in kmat.col_ptr()[col]..kmat.col_ptr()[col + 1] {
            let row = kmat.row_ind()[k];
            let val = kmat.values()[k];
            kx[row] += val * sol[col];
            if row != col {
                kx[col] += val * sol[row];
            }
        }
    }
    let rhs_inf = rhs.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
    let resid_inf = (0..total)
        .map(|i| (rhs[i] - kx[i]).abs())
        .fold(0.0_f64, f64::max);
    let rel = if rhs_inf > 0.0 {
        resid_inf / rhs_inf
    } else {
        0.0
    };
    let sol_norm = sol.iter().map(|v| v * v).sum::<f64>().sqrt();
    let dir = recover_direction(&sol, g, sc, blk, n, p, m, rz, rc)?;
    Ok((dir, rel, sol_norm))
}

/// `solve_dir`'s direction-recovery half, split out for [`solve_dir_traced`].
fn recover_direction(
    sol: &[f64],
    g: &CscMatrix,
    sc: &Scaling,
    blk: &Blocks,
    n: usize,
    p: usize,
    m: usize,
    rz: &[f64],
    rc: &[f64],
) -> Result<SearchDirection, KktError> {
    let n_e = n + blk.n_border();
    let dx = sol[0..n].to_vec();
    let dy = sol[n_e..n_e + p].to_vec();
    let dz = sol[n_e + p..n_e + p + m].to_vec();
    let w_dz = sc.apply_w(blk, &dz);
    let scaled_residual: Vec<f64> = rc
        .iter()
        .zip(&w_dz)
        .map(|(rc_i, wdz_i)| rc_i - wdz_i)
        .collect();
    let mut ds = sc.apply_w(blk, &scaled_residual);
    if blk.l < m {
        let gdx = spmv(g, &dx);
        for i in blk.l..m {
            ds[i] = -rz[i] - gdx[i];
        }
    }
    Ok((dx, dy, dz, ds))
}

/// Builds the augmented-system RHS `(-rx, 0, -ry, -rz - W*rc, 0)` (column
/// layout `[dx, aux_u, dy, dz, aux_v]`) for a given complementarity target
/// `rc` (`-lambda` for the affine direction, `jdiv(lambda, target)` for the
/// corrector). Derivation of the `dz` row: scaled complementarity is
/// `W^{-1} ds + W dz = rc` (arrow-form, matching `jdiv`/`jprod`), and the
/// conic residual is `ds = -rz - G dx`; substituting gives `-W^2 dz + G dx
/// = -rz - W rc`, i.e. the RHS above (`ds` is recovered from the scaled
/// complementarity as `W (rc - W dz)`, see [`solve_dir`]). Shared by
/// [`solve_dir`] (the real solve) and
/// [`factorize_with_retry`]'s sanity probe, so the probe exercises the
/// exact system the outer solver depends on. Both auxiliary (border) row
/// ranges are always zero: they are not physical unknowns, just a device
/// for keeping `-W^2` sparse (see `cone::visit_border_pattern`), so they
/// carry no forcing term.
pub(super) fn build_rhs(
    sc: &Scaling,
    blk: &Blocks,
    n: usize,
    p: usize,
    m: usize,
    rx: &[f64],
    ry: &[f64],
    rz: &[f64],
    rc: &[f64],
) -> Vec<f64> {
    let w_rc = sc.apply_w(blk, rc);
    let n_e = n + blk.n_border();
    let total = n_e + p + m + blk.n_border();
    let mut rhs = vec![0.0; total];
    for i in 0..n {
        rhs[i] = -rx[i];
    }
    for i in 0..p {
        rhs[n_e + i] = -ry[i];
    }
    for i in 0..m {
        rhs[n_e + p + i] = -rz[i] - w_rc[i];
    }
    rhs
}

/// Solves the augmented system for one predictor/corrector direction. The
/// border auxiliary unknowns (`aux_u` at `sol[n..n_e]`, `aux_v` at
/// `sol[n_e+p+m..]`, see `cone::visit_border_pattern`) are solved alongside
/// `dx`/`dy`/`dz` but discarded -- meaningless outside the linear solve.
///
/// `ds` is recovered per cone type: the primal-residual form `ds = -rz - G dx`
/// and the scaled-complementarity form `ds = W (rc - W dz)` (from
/// `W^{-1} ds + W dz = rc`) agree at the exact solution but differ by the solve
/// residual, and each is unstable in a different regime (detailed at the two
/// branches below).
type SearchDirection = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_dir(
    factor: &ConicFactor,
    g: &CscMatrix,
    sc: &Scaling,
    blk: &Blocks,
    n: usize,
    p: usize,
    m: usize,
    rx: &[f64],
    ry: &[f64],
    rz: &[f64],
    rc: &[f64],
    deadline: Option<Instant>,
) -> Result<SearchDirection, KktError> {
    let rhs = build_rhs(sc, blk, n, p, m, rx, ry, rz, rc);
    let n_e = n + blk.n_border();
    let total = n_e + p + m + blk.n_border();
    let mut sol = vec![0.0; total];
    factor.solve(&rhs, &mut sol, deadline)?;
    let dx = sol[0..n].to_vec();
    let dy = sol[n_e..n_e + p].to_vec();
    let dz = sol[n_e + p..n_e + p + m].to_vec();

    // Orthant rows: scaled-complementarity form. The primal form sign-flips
    // when a bound's slack collapses (`W^2 = s/z -> 0`, as at the CBLIB `*_w`
    // permanently-active bounds): `rz` and `G dx` are then same-order but their
    // true difference sits below the solve's error floor (primal-form `*_w`
    // still hit `MaxIterations` even from the data-scaled start).
    let w_dz = sc.apply_w(blk, &dz);
    let scaled_residual: Vec<f64> = rc
        .iter()
        .zip(&w_dz)
        .map(|(rc_i, wdz_i)| rc_i - wdz_i)
        .collect();
    let mut ds = sc.apply_w(blk, &scaled_residual);
    // SOC rows: primal-residual form, contracting `rz` exactly
    // (`rz_new = (1 - alpha) rz`). The complementarity form applies the dense
    // `W` twice per block, amplifying the solve residual with dimension --
    // measured to diverge on the border-represented `d ~ 1e5` cone whose `dz`
    // is itself exact (`conic_kkt_direction_matches_dense_schur_oracle`).
    if blk.l < m {
        let gdx = spmv(g, &dx);
        for i in blk.l..m {
            ds[i] = -rz[i] - gdx[i];
        }
    }
    Ok((dx, dy, dz, ds))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conic::cone::{self, Blocks};
    use crate::conic::ConeSpec;

    #[test]
    fn conic_factor_forwards_deadline_to_minres() {
        let k = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1.0, 1.0], 2, 2).unwrap();
        let factor = ConicFactor::direct(KktFactor::Iterative(PreconditionedMinres::new(k)));
        let past = Instant::now() - std::time::Duration::from_secs(1);
        let mut sol = vec![0.0; 2];
        assert!(matches!(
            factor.solve(&[1.0, 0.0], &mut sol, Some(past)),
            Err(KktError::DeadlineExceeded)
        ));
    }

    /// Sentinel for the terminal factorization contract: every factor returned
    /// by [`factorize_with_retry`] must have solved the real probe RHS within
    /// the health bounds.  Here `W^2 = s/z` underflows to zero, so the KKT
    /// matrix is singular for the non-zero RHS.  Direct LDL can still return a
    /// pivot-clamped factor, but every health-checked rung and raw MINRES must
    /// reject it.  The former last-resort path returned that unhealthy factor.
    #[test]
    fn factorize_with_retry_rejects_terminal_unhealthy_factor() {
        let blk = Blocks::new(&ConeSpec { l: 1, soc: vec![] });
        let sc = cone::nt_scaling(&blk, &[f64::MIN_POSITIVE], &[f64::MAX]);
        let a = CscMatrix::new(0, 0);
        let g = CscMatrix::new(1, 0);
        let mut caches = build_kkt_caches(&a, &g, &blk, 0, 0, None);

        assert!(
            factorize_with_retry(&mut caches, &sc, &blk, &[1.0], None, &KktConfig::default(),)
                .is_none(),
            "a factor that failed the real-RHS health probe must not escape the ladder"
        );
    }

    #[test]
    fn probe_kkt_health_rejects_non_finite_rhs_before_norm_reduction() {
        let mat = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let factor = KktFactor::Iterative(PreconditionedMinres::new(mat.clone()));

        for rhs in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(!probe_kkt_health(&factor, &mat, &[rhs]));
        }
    }

    #[test]
    fn probe_kkt_health_rejects_non_finite_matrix_and_residual() {
        let solve_mat = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let factor = KktFactor::Iterative(PreconditionedMinres::new(solve_mat));
        let mut probe_mat = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();

        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            probe_mat.values_mut()[0] = value;
            assert!(!probe_kkt_health(&factor, &probe_mat, &[1.0]));
        }

        probe_mat.values_mut()[0] = f64::MAX;
        assert!(
            !probe_kkt_health(&factor, &probe_mat, &[2.0]),
            "finite inputs whose matrix product overflows must yield an unhealthy residual"
        );
    }

    /// Sentinel for [`equilibrate`]'s zero/subnormal-diagonal guard:
    /// reverting the guard (plain `1/sqrt(|K_ii|)`) makes `d[1]` infinite
    /// (zero diagonal) and the scaled `[2][2]` entry non-finite (subnormal
    /// diagonal whose reciprocal overflows), failing the assertions below.
    #[test]
    fn equilibrate_guards_zero_and_subnormal_diagonals() {
        // Upper-tri 4x4 CSC: diagonals [1e-10, 0.0, 5e-324 (subnormal), 4.0]
        // plus one off-diagonal (row 0, col 3).
        let mat = CscMatrix::from_raw_parts(
            4,
            4,
            vec![0, 1, 2, 3, 5],
            vec![0, 1, 2, 0, 3],
            vec![1e-10, 0.0, 5e-324, -1.0, 4.0],
        );
        let (scaled, d) = equilibrate(&mat);
        for (i, &di) in d.iter().enumerate() {
            assert!(di.is_finite() && di > 0.0, "d[{i}]={di}");
        }
        assert_eq!(d[1], 1.0, "zero diagonal must fall back to no scaling");
        assert_eq!(d[2], 1.0, "subnormal diagonal must fall back to no scaling");
        for (k, &v) in scaled.values().iter().enumerate() {
            assert!(v.is_finite(), "scaled values[{k}]={v}");
        }
        // Healthy diagonals normalize to +-1 (up to sqrt rounding); the
        // guarded rows keep their original (unscaled) diagonal values.
        assert!(
            (scaled.values()[0] - 1.0).abs() < 1e-12,
            "{}",
            scaled.values()[0]
        );
        assert!(
            (scaled.values()[4] - 1.0).abs() < 1e-12,
            "{}",
            scaled.values()[4]
        );
        assert_eq!(scaled.values()[1], 0.0);
        assert_eq!(scaled.values()[2], 5e-324);
    }
}
