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
//! unregularized (see `KktSkeleton::materialize` for why). Orthant rows carry
//! the diagonal `w_i^2`; every second-order cone replaces its dense `W^2`
//! with an `O(d)` rank-1 border (`cone::visit_border_pattern`) -- the dense
//! block is not representable in `f64` near the cone boundary, see
//! `cone::Scaling::visit_border_values`. See [`build_rhs`] for the RHS derivation.

use super::cone::{self, Blocks, Scaling};
use otspot_num::linalg::amd::amd_with_deadline;
use otspot_num::linalg::kkt_solver::{
    factorize_kkt_with_cached_perm_par_with_context, factorize_kkt_with_reserved_solve, KktConfig,
    KktError, KktFactor,
};
use otspot_num::linalg::verification::{probe, Verification};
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

// ---------------------------------------------------------------------------
// Static structure + per-iteration value cache.
// ---------------------------------------------------------------------------

enum SlotTag {
    DxDiag(usize),
    DyDiag(usize),
    /// Orthant diagonal entry `-w_i^2`, indexed by orthant row.
    OrthantW2(usize),
    /// Dynamic entry of the rank-1-border representation: indexes into
    /// `Scaling::visit_border_values`'s output, which visits the same entries in
    /// the same order as `cone::visit_border_pattern`.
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
    matrix: CscMatrix,
    orthant_w2_slots: Vec<usize>,
    border_slots: Vec<usize>,
    dx_diag_slot: Vec<usize>,
    dy_diag_slot: Vec<usize>,
    n: usize,
    p: usize,
    m: usize,
    /// Number of second-order cones (`cone::Blocks::n_border`);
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

    fn materialize(
        &mut self,
        sc: &Scaling,
        blk: &Blocks,
        delta_p: f64,
        delta_d: f64,
    ) -> &CscMatrix {
        let values = self.matrix.values_mut();
        let w2vals = sc.orthant_w2_values();
        assert_eq!(w2vals.len(), self.orthant_w2_slots.len());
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
        for (&slot, w2) in self.orthant_w2_slots.iter().zip(w2vals) {
            values[slot] = -w2;
        }
        let mut slots = self.border_slots.iter();
        sc.visit_border_values(blk, |value| {
            values[*slots.next().expect("fixed SOC border pattern")] = value;
        });
        assert_eq!(slots.len(), 0);
        self.regularize(delta_p, delta_d)
    }

    fn regularize(&mut self, delta_p: f64, delta_d: f64) -> &CscMatrix {
        let values = self.matrix.values_mut();
        for &slot in &self.dx_diag_slot {
            values[slot] = delta_p;
        }
        for &slot in &self.dy_diag_slot {
            values[slot] = -delta_d;
        }
        &self.matrix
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

        let nnz = self.matrix.row_ind().len();
        // (new_row, new_col, orig_slot)
        let mut entries: Vec<(usize, usize, usize)> = Vec::with_capacity(nnz);
        for col in 0..total {
            let new_col = inv_perm[col];
            for s in self.matrix.col_ptr()[col]..self.matrix.col_ptr()[col + 1] {
                let row = self.matrix.row_ind()[s];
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
            new_static_values.push(self.matrix.values()[orig_slot]);
            new_of_orig[orig_slot] = new_slot;
        }
        while cur_col < total {
            new_col_ptr.push(new_row_ind.len());
            cur_col += 1;
        }

        let remap =
            |slots: &[usize]| -> Vec<usize> { slots.iter().map(|&s| new_of_orig[s]).collect() };
        KktSkeleton {
            matrix: CscMatrix::from_raw_parts(
                total,
                total,
                new_col_ptr,
                new_row_ind,
                new_static_values,
            ),
            orthant_w2_slots: remap(&self.orthant_w2_slots),
            border_slots: remap(&self.border_slots),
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
/// = `dy`, `[n_e+p,n_e+p+m)` = `dz`, `[n_e+p+m,total)` = `aux_v` (one
/// `aux_u`/`aux_v` pair per second-order cone, discarded from the solve after
/// use -- see `solve_dir`; placement rationale in the module doc comment).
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
    for idx in 0..blk.soc.len() {
        let col = n + idx;
        col_entries[col].push((col, 1.0, None));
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
    for i in 0..blk.l {
        col_entries[n_e + p + i].push((n_e + p + i, 0.0, Some(SlotTag::OrthantW2(i))));
    }

    // Rank-1-border representation: dynamic diagonal/coupling
    // entries via the shared visitor (kept in lockstep with
    // `Scaling::visit_border_values` by construction, both driven by the same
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
    cone::visit_border_pattern(blk, |r, kind| {
        let dz_row = n_e + p + r;
        match kind {
            cone::BorderEntryKind::Diag => {
                col_entries[dz_row].push((dz_row, 0.0, Some(SlotTag::Border(border_count))));
            }
            cone::BorderEntryKind::CouplingU(idx) => {
                let u_col = n + idx;
                col_entries[dz_row].push((u_col, 0.0, Some(SlotTag::Border(border_count))));
            }
            cone::BorderEntryKind::CouplingV(idx) => {
                let v_col = n_e + p + m + idx;
                col_entries[v_col].push((dz_row, 0.0, Some(SlotTag::Border(border_count))));
            }
        }
        border_count += 1;
    });
    for (range, _) in &blk.extra {
        let start = n_e + p + range.start;
        for col in start..n_e + p + range.end {
            for row in start..=col {
                col_entries[col].push((row, 0., Some(SlotTag::Border(border_count))));
                border_count += 1;
            }
        }
    }
    // `aux_v` corners: static `-1`.
    for idx in 0..blk.soc.len() {
        let col = n_e + p + m + idx;
        col_entries[col].push((col, -1.0, None));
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
    let mut orthant_w2_slots = vec![0usize; blk.l];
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
                Some(SlotTag::OrthantW2(idx)) => orthant_w2_slots[idx] = slot,
                Some(SlotTag::Border(idx)) => border_slots[idx] = slot,
                None => {}
            }
        }
        col_ptr.push(row_ind.len());
    }

    KktSkeleton {
        matrix: CscMatrix::from_raw_parts(total, total, col_ptr, row_ind, static_values),
        orthant_w2_slots,
        border_slots,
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
    memory: otspot_num::SolveContext,
    base: KktSkeleton,
    perm: Vec<usize>,
    permuted: KktSkeleton,
    scaled: Option<(CscMatrix, CscMatrix)>,
    symbolic: Option<Arc<faer::sparse::linalg::cholesky::SymbolicCholesky<usize>>>,
    hint: EscalationHint,
}

/// Builds the iteration-invariant KKT caches: skeleton, elimination order
/// (both candidates raced by exact `nnz(L)`, see [`choose_ordering`]),
/// permuted skeleton. Contract (#153 §4-5, with
/// `otspot_num::linalg::amd::amd_with_deadline`):
///
/// * Ordering runs **once per solve attempt** here (the sparsity pattern is
///   iteration-invariant; `KktSkeleton::materialize` only rewrites
///   values). No ordering work happens on the IPM hot path.
/// * `deadline` is the solve's wall-clock/cancel budget
///   (`ConicOptions::deadline`/`cancel_flag`, checked per IPM iteration).
///   It reaches every ordering step: each AMD call checks it before its
///   non-interruptible Θ(n+nnz) core, and the `nnz(L)` race checks it per
///   work slice; an expired deadline downgrades to the pinned candidate
///   built so far (`choose_ordering_with_expired_deadline_returns_pinned`)
///   — quality-only loss, numerics stay health-probed. Deadline expiry
///   inside the solve loop surfaces as `Timeout`
///   (`kkt_deadline_failure_is_timeout`). The identity fallback itself is
///   sentinel'd by `test_amd_expired_deadline_identity_fallback`
///   (otspot-num) and its numerics by
///   `expired_deadline_orders_identity_and_stays_healthy`.
/// * No separate memory/work budget: ordering memory is the two candidate
///   skeletons plus one faer scratch allocation each (Θ(n+nnz)), strictly
///   below the symbolic factorization the same solve performs anyway; the
///   race cost is bounded by ~2x the winner (lockstep abandonment).
pub(super) fn build_kkt_caches_in_context(
    a: &CscMatrix,
    g: &CscMatrix,
    blk: &Blocks,
    n: usize,
    p: usize,
    deadline: Option<Instant>,
    memory: otspot_num::SolveContext,
) -> KktCaches {
    let base = build_skeleton(a, g, blk, n, p);
    let deadline = deadline.into_iter().chain(memory.system_deadline()).min();
    let ordering = choose_ordering(&base, blk, deadline);
    caches_from_ordering_in_context(base, ordering, memory)
}

#[cfg(test)]
pub(super) fn build_kkt_caches(
    a: &CscMatrix,
    g: &CscMatrix,
    blk: &Blocks,
    n: usize,
    p: usize,
    deadline: Option<Instant>,
) -> KktCaches {
    build_kkt_caches_in_context(
        a,
        g,
        blk,
        n,
        p,
        deadline,
        otspot_num::SolveContext::default(),
    )
}

/// [`build_kkt_caches`] with one candidate order forced (calibration and
/// tests; production always goes through [`choose_ordering`]).
#[cfg(test)]
pub(super) fn build_kkt_caches_forced(
    a: &CscMatrix,
    g: &CscMatrix,
    blk: &Blocks,
    n: usize,
    p: usize,
    candidate: Candidate,
) -> KktCaches {
    let base = build_skeleton(a, g, blk, n, p);
    let perm = candidate_perm(&base, blk, candidate, None);
    let permuted = base.permute(&perm);
    caches_from_ordering(base, KktOrdering { perm, permuted })
}

#[cfg(test)]
fn caches_from_ordering(base: KktSkeleton, ordering: KktOrdering) -> KktCaches {
    caches_from_ordering_in_context(base, ordering, otspot_num::SolveContext::default())
}

fn caches_from_ordering_in_context(
    base: KktSkeleton,
    ordering: KktOrdering,
    memory: otspot_num::SolveContext,
) -> KktCaches {
    KktCaches {
        memory,
        base,
        perm: ordering.perm,
        permuted: ordering.permuted,
        scaled: None,
        symbolic: None,
        hint: EscalationHint::Ladder(REG_DELTA_INIT),
    }
}

/// An elimination order and the skeleton permuted by it.
struct KktOrdering {
    perm: Vec<usize>,
    permuted: KktSkeleton,
}

/// Elimination-order candidates (see [`choose_ordering`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Candidate {
    /// AMD on the full border graph (auxiliaries included), then every cone's
    /// auxiliaries moved behind that cone's last `dz` row if AMD put them
    /// earlier ([`amd_border_fixup`]).
    Border,
    /// AMD on the core nodes only, all auxiliaries last ([`amd_pinned`]).
    Pinned,
}

fn candidate_perm(
    base: &KktSkeleton,
    blk: &Blocks,
    candidate: Candidate,
    deadline: Option<Instant>,
) -> Vec<usize> {
    match candidate {
        Candidate::Border => amd_border_fixup(base, blk, deadline),
        Candidate::Pinned => amd_pinned(base, deadline),
    }
}

/// Picks the elimination order: builds the [`Candidate::Border`] and
/// [`Candidate::Pinned`] orders and keeps the one with the smaller `nnz(L)`
/// (pinned on a tie), the counts running in lockstep ([`prefer_border`]).
///
/// No closed-form rule in `(d, k)` predicted the better candidate: the
/// fill depends on how the cones couple through `G`, and the former
/// `d^2 <= 4k` rule disagreed with measurement by up to 6.5x. Candidate
/// evaluation is exact and costs no numeric work.
///
/// Measured (release, `ordering_calibration_grid`'s 88 band/rand shapes): the
/// border candidate has strictly fewer entries than pinned on 58, the same on
/// 5 and more on 25 (at most 8.3% more); on CBLIB
/// `chainsing-1000-1`, `nql30`, `nql60`, `qssp30` it matches the 0.1M-0.6M
/// entries of the best order where pinned has 1.5M-22M. The alternative of
/// joining each cone's `dz` rows into a clique in the AMD input (so AMD plans
/// the later auxiliary elimination) reaches the same `nnz(L)` on those
/// problems, but its AMD input is `sum d(d-1)/2` edges: on 1000 cones of 256
/// it took 4.1s and +1.2 GB against 0.8s and +50 MB, its `nnz(L)` was 95M
/// against 10.5M (30M against 3.9M at 2000 x 100, 3.3e9 against 3.4e8 at
/// 500 x 200 with global coupling), and it was more than 1.5x worse than the
/// border candidate on 55 of the 88 shapes, so it was removed.
///
/// With no cone the candidates coincide and one is built. Once `deadline` has
/// passed (AMD then returns the identity) nothing further is evaluated and
/// the pinned order computed so far is returned.
fn choose_ordering(base: &KktSkeleton, blk: &Blocks, deadline: Option<Instant>) -> KktOrdering {
    let expired = || deadline.is_some_and(|d| Instant::now() >= d);
    let pinned_perm = candidate_perm(base, blk, Candidate::Pinned, deadline);
    let pinned = KktOrdering {
        permuted: base.permute(&pinned_perm),
        perm: pinned_perm,
    };
    if base.n_border == 0 || expired() {
        return pinned;
    }
    let border_perm = candidate_perm(base, blk, Candidate::Border, deadline);
    if expired() {
        return pinned;
    }
    let border = KktOrdering {
        permuted: base.permute(&border_perm),
        perm: border_perm,
    };
    if prefer_border(&border.permuted, &pinned.permuted, deadline) == Some(true) {
        border
    } else {
        pinned
    }
}

/// Matrix entries plus elimination-tree steps a [`FillCounter`] processes
/// between two deadline checks and two lockstep comparisons.
const FILL_COUNT_SLICE_WORK: usize = 1 << 16;

/// Incremental exact `nnz(L)` (diagonal included) of a skeleton's pattern in
/// its stored order.
///
/// Liu's elimination tree (path-compressed ancestors) plus row-subtree walks:
/// row `j` of `L` has an entry in every column reached walking up the tree
/// from each `i < j` of `A`'s column `j` until a node already marked for
/// `j`, so the walk lengths sum to `nnz(L)`. [`Self::total`] only grows and is
/// a lower bound until [`Self::done`].
struct FillCounter<'a> {
    sk: &'a KktSkeleton,
    parent: Vec<usize>,
    mark: Vec<usize>,
    next_col: usize,
    total: usize,
}

impl<'a> FillCounter<'a> {
    const NONE: usize = usize::MAX;

    fn new(sk: &'a KktSkeleton) -> Self {
        let n = sk.total();
        let mut parent = vec![Self::NONE; n];
        let mut ancestor = vec![Self::NONE; n];
        for j in 0..n {
            for &i in &sk.matrix.row_ind()[sk.matrix.col_ptr()[j]..sk.matrix.col_ptr()[j + 1]] {
                let mut r = i;
                while r < j {
                    let next = ancestor[r];
                    ancestor[r] = j;
                    if next == Self::NONE {
                        parent[r] = j;
                        break;
                    }
                    r = next;
                }
            }
        }
        FillCounter {
            sk,
            parent,
            mark: vec![Self::NONE; n],
            next_col: 0,
            total: n,
        }
    }

    fn done(&self) -> bool {
        self.next_col == self.sk.total()
    }

    /// Processes whole columns until at least `work` units are spent.
    fn advance(&mut self, work: usize) {
        let n = self.sk.total();
        let mut spent = 0usize;
        while self.next_col < n && spent < work {
            let j = self.next_col;
            self.mark[j] = j;
            for &i in &self.sk.matrix.row_ind()
                [self.sk.matrix.col_ptr()[j]..self.sk.matrix.col_ptr()[j + 1]]
            {
                spent += 1;
                let mut r = i;
                while r < j && self.mark[r] != j {
                    self.mark[r] = j;
                    self.total += 1;
                    spent += 1;
                    r = self.parent[r];
                }
            }
            self.next_col += 1;
        }
    }
}

/// `Some(true)` iff `border` has strictly fewer `nnz(L)` than `pinned`;
/// `None` once `deadline` passes.
///
/// Both counts advance in lockstep and the first to finish bounds the other:
/// a finished count `v` ends the race as soon as the other's lower bound
/// exceeds `v` (border wins) or, with `v` from the pinned side, reaches it
/// (pinned wins, ties included). The dominated candidate is therefore counted
/// no further than the winner's total plus one slice, so the cost is at most
/// about twice the winner's.
fn prefer_border(
    border: &KktSkeleton,
    pinned: &KktSkeleton,
    deadline: Option<Instant>,
) -> Option<bool> {
    race(
        &mut FillCounter::new(border),
        &mut FillCounter::new(pinned),
        deadline,
    )
}

fn race(cb: &mut FillCounter, cp: &mut FillCounter, deadline: Option<Instant>) -> Option<bool> {
    loop {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return None;
        }
        cb.advance(FILL_COUNT_SLICE_WORK);
        cp.advance(FILL_COUNT_SLICE_WORK);
        match (cb.done(), cp.done()) {
            (true, true) => return Some(cb.total < cp.total),
            (true, false) if cp.total > cb.total => return Some(true),
            (false, true) if cb.total >= cp.total => return Some(false),
            _ => {}
        }
    }
}

/// Positions of the auxiliaries in `perm` relative to their cone's `dz` rows
/// are a correctness requirement, not a fill heuristic: an auxiliary
/// eliminated before its cone's `dz` rows makes the Schur complement
/// reassemble the dense `W^2`, whose `f64` rounding near the cone boundary is
/// the defect the border representation removes (`cone::Scaling::visit_border_values`;
/// measured: `qcqp_ball_s2_b1000` at `eps = 1e-10` ends in `NumericalError`
/// with `aux` first, `Optimal` with `aux` after `dz`). Both candidates
/// therefore keep every cone's `aux_u`/`aux_v` behind all of that cone's `dz`
/// rows.
///
/// [`Candidate::Pinned`]: AMD sees only the core nodes `[dx, dy, dz]`
/// (faer defers any node of degree `> 10*sqrt(total)` past every sparse node,
/// which silently reorders `dx` versus `dz` once a cone's auxiliaries enter
/// the graph at `d ~ 200`: measured at `n = m = d`, `p = 1`, the healthy
/// `dx`-before-`dz` order flips from 202/202 to 0/202 at `d = 202`), and all
/// `aux_u`, then all `aux_v`, are appended (`O(d)` fill each).
fn amd_pinned(base: &KktSkeleton, deadline: Option<Instant>) -> Vec<usize> {
    let total = base.total();
    if base.n_border == 0 {
        return amd_with_deadline(
            total,
            base.matrix.col_ptr(),
            base.matrix.row_ind(),
            deadline,
        );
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

    // Sub-pattern over core nodes only (upper triangle is preserved: core
    // index order is monotone in the full index order).
    let mut sub_col_ptr = Vec::with_capacity(n_core + 1);
    let mut sub_row_ind = Vec::new();
    sub_col_ptr.push(0);
    for &col in &full_of_core {
        for k in base.matrix.col_ptr()[col]..base.matrix.col_ptr()[col + 1] {
            let row = base.matrix.row_ind()[k];
            if core_of_full[row] != usize::MAX {
                sub_row_ind.push(core_of_full[row]);
            }
        }
        sub_col_ptr.push(sub_row_ind.len());
    }

    let sub_perm = amd_with_deadline(n_core, &sub_col_ptr, &sub_row_ind, deadline);
    let mut perm: Vec<usize> = sub_perm.iter().map(|&k| full_of_core[k]).collect();
    perm.extend(base.n..n_e);
    perm.extend(core_end..total);
    debug_assert_eq!(perm.len(), total);
    perm
}

/// [`Candidate::Border`]: AMD on the true border graph, whose
/// auxiliaries carry the fill that eliminating them creates (a node
/// of degree `> 10*sqrt(total)` is deferred to the end by faer, which is the
/// pinned placement for large cones). Every auxiliary AMD placed before its
/// cone's last `dz` row is moved to directly behind that row (`aux_u` then
/// `aux_v`); the rest keep their positions. Memory is `O(nnz)`.
fn amd_border_fixup(base: &KktSkeleton, blk: &Blocks, deadline: Option<Instant>) -> Vec<usize> {
    let perm = amd_with_deadline(
        base.total(),
        base.matrix.col_ptr(),
        base.matrix.row_ind(),
        deadline,
    );
    aux_behind_last_dz(base, blk, &perm)
}

/// `perm` with the auxiliaries of every cone put in a sign-safe place:
/// `aux_u` and `aux_v` behind all of the cone's `dz` rows (see
/// [`amd_pinned`]) and `aux_v` behind `aux_u`. A misplaced one is moved to
/// directly behind the node it has to follow (`aux_u` behind the cone's last
/// `dz`, `aux_v` behind `aux_u`); all other nodes keep their relative order.
///
/// `aux_v`'s own order against `aux_u` matters numerically: its pivot is `-1 +
/// 2 eta^2 m` with `m` the head row's inverse pivot over what is eliminated
/// before it. With `aux_u` already eliminated `m = 1/(eta^2 (1 + 2 wbar_0^2))`
/// and the pivot is negative (`wbar_0 >= 1`), as the negative group requires;
/// with `aux_v` first (and no `dx` neighbour of the head row eliminated yet)
/// `m = 1/eta^2`, the pivot is `+1`, and the factorization breaks down
/// (measured: `SingularOrIndefinite` on every regularization rung for AMD's
/// own order on 40 cones of dimension 64).
fn aux_behind_last_dz(base: &KktSkeleton, blk: &Blocks, perm: &[usize]) -> Vec<usize> {
    let total = base.total();
    if base.n_border == 0 {
        return perm.to_vec();
    }
    let n_e = base.n_e();
    let dz0 = n_e + base.p;
    let core_end = dz0 + base.m;
    let mut pos = vec![0usize; total];
    for (k, &i) in perm.iter().enumerate() {
        pos[i] = k;
    }
    // Sort key (anchor position, rank): a moved node sits behind its anchor
    // node, `aux_u` (rank 1) before `aux_v` (rank 2); others are (pos, 0).
    let mut key: Vec<(usize, u8)> = pos.iter().map(|&p| (p, 0u8)).collect();
    for (ci, (&off, &d)) in blk.soc_offsets().iter().zip(&blk.soc).enumerate() {
        let last_dz = (0..d)
            .map(|k| pos[dz0 + off + k])
            .max()
            .expect("SOC dimension is at least 1");
        let (au, av) = (base.n + ci, core_end + ci);
        let ku = if pos[au] > last_dz {
            (pos[au], 0)
        } else {
            (last_dz, 1)
        };
        let kv = if (pos[av], 0) > ku {
            (pos[av], 0)
        } else {
            (ku.0, ku.1 + 1)
        };
        key[au] = ku;
        key[av] = kv;
    }
    let mut out = perm.to_vec();
    out.sort_by_key(|&i| key[i]);
    debug_assert_eq!(out.len(), total);
    out
}

impl KktCaches {
    pub(super) fn start_iteration(&self) -> Result<(), otspot_num::StopReason> {
        self.memory.charge_work(1).map(|_| ())
    }

    pub(super) fn exhausted(&self) -> bool {
        self.memory.stop_reason() == Some(otspot_num::StopReason::MemoryBudgetExceeded)
    }

    pub(super) fn failure(&self, deadline: Option<Instant>) -> KktError {
        if self.stopped(deadline) {
            KktError::DeadlineExceeded
        } else if self.exhausted() {
            KktError::WouldExceedMemory
        } else {
            KktError::DidNotConverge
        }
    }

    pub(super) fn stopped(&self, deadline: Option<Instant>) -> bool {
        deadline.is_some_and(|d| Instant::now() >= d) || super::timed_out(&self.memory)
    }
}

/// Factorizes the augmented KKT matrix for the current NT scaling `sc`,
/// growing the static `dx`/`dy` regularization on factorization failure or
/// an unhealthy sanity probe (`probe_rhs`, the real affine-step RHS) up to
/// [`REG_RETRY_MAX`] times (mirrors
/// `qp::ipm_core::ippmm::factorize::factorize_kkt_with_retry`'s retry
/// ladder), then trying Jacobi equilibration and double-double LDL.
/// Returns `None` on a stop request, budget refusal or numerical failure.
pub(super) fn factorize_with_retry(
    caches: &mut KktCaches,
    sc: &Scaling,
    blk: &Blocks,
    probe_rhs: &[f64],
    deadline: Option<Instant>,
    kkt_cfg: &KktConfig,
) -> Option<ConicFactor> {
    with_factor_retry(caches, sc, blk, probe_rhs, deadline, kkt_cfg, Ok).ok()
}

/// Only commit a rung after all requested RHS have passed verification.
/// Recompute the predictor too: the corrector depends on its direction.
pub(super) fn with_factor_retry<T>(
    caches: &mut KktCaches,
    sc: &Scaling,
    blk: &Blocks,
    probe_rhs: &[f64],
    deadline: Option<Instant>,
    kkt_cfg: &KktConfig,
    mut solve: impl FnMut(ConicFactor) -> Result<T, KktError>,
) -> Result<T, KktError> {
    let mut accept = |caches: &KktCaches, factor| {
        if caches.stopped(deadline) {
            return Err(KktError::DeadlineExceeded);
        }
        let result = solve(factor);
        if caches.stopped(deadline) {
            return Err(KktError::DeadlineExceeded);
        }
        match result {
            Ok(value) => Ok(Some(value)),
            Err(KktError::DidNotConverge) => Ok(None),
            Err(error) => Err(error),
        }
    };
    if caches.stopped(deadline) {
        return Err(caches.failure(deadline));
    }
    let mut delta = match caches.hint {
        EscalationHint::Ladder(d) => (d / REG_GROWTH).max(REG_DELTA_INIT),
        EscalationHint::Equilibrated => REG_DELTA_INIT,
    };
    caches.permuted.materialize(sc, blk, delta, delta);
    caches.base.materialize(sc, blk, delta, delta);

    // A previously successful equilibration goes first and is tried only once.
    let equil_first = matches!(caches.hint, EscalationHint::Equilibrated);
    let mut refused = false;
    if equil_first {
        if caches.stopped(deadline) {
            return Err(caches.failure(deadline));
        }
        match try_equilibrated(caches, probe_rhs, deadline, kkt_cfg) {
            Ok(f) => {
                if let Some(value) = accept(caches, f)? {
                    return Ok(value);
                }
            }
            Err(KktError::DeadlineExceeded) => return Err(KktError::DeadlineExceeded),
            Err(err) => refused = matches!(err, KktError::WouldExceedMemory),
        }
    }

    for attempt in 0..REG_RETRY_MAX {
        if caches.stopped(deadline) {
            return Err(caches.failure(deadline));
        }
        if attempt > 0 {
            caches.permuted.regularize(delta, delta);
            caches.base.regularize(delta, delta);
        }
        let pre_permuted = &caches.permuted.matrix;
        let unpermuted = &caches.base.matrix;
        match factorize_kkt_with_reserved_solve(
            pre_permuted,
            unpermuted,
            &caches.perm,
            deadline,
            kkt_cfg,
            caches.symbolic.clone(),
            faer::Par::Seq,
            &caches.memory,
        ) {
            Ok(f) => {
                if caches.symbolic.is_none() {
                    caches.symbolic = f.symbolic_arc();
                }
                let healthy = probe(&f, unpermuted, probe_rhs, deadline);
                if healthy {
                    if let Some(value) = accept(caches, ConicFactor::direct(f))? {
                        caches.hint = EscalationHint::Ladder(delta);
                        return Ok(value);
                    }
                }
            }
            Err(KktError::DeadlineExceeded) => return Err(KktError::DeadlineExceeded),
            Err(KktError::WouldExceedMemory) => {
                caches
                    .memory
                    .record_stop(otspot_num::StopReason::MemoryBudgetExceeded);
                return Err(caches.failure(deadline));
            }
            Err(_) => {}
        }
        let next = (delta * REG_GROWTH).min(REG_CEILING);
        if next == delta {
            break;
        }
        delta = next;
    }

    // Jacobi-equilibration escalation (see [`try_equilibrated`]).
    if caches.stopped(deadline) {
        return Err(caches.failure(deadline));
    }
    if !equil_first {
        match try_equilibrated(caches, probe_rhs, deadline, kkt_cfg) {
            Ok(f) => {
                if let Some(value) = accept(caches, f)? {
                    caches.hint = EscalationHint::Equilibrated;
                    return Ok(value);
                }
            }
            Err(KktError::DeadlineExceeded) => return Err(KktError::DeadlineExceeded),
            Err(err) => refused = matches!(err, KktError::WouldExceedMemory),
        }
    }
    if !kkt_cfg.dd_ldl && !caches.stopped(deadline) {
        // Equilibration may have preceded the ladder. Reset the DD operator.
        caches.base.regularize(REG_DELTA_INIT, REG_DELTA_INIT);
        let k = &caches.base.matrix;
        let cfg = KktConfig {
            dd_ldl: true,
            ..*kkt_cfg
        };
        match factorize_kkt_with_cached_perm_par_with_context(
            k,
            &caches.perm,
            deadline,
            &cfg,
            faer::Par::Seq,
            &caches.memory,
        ) {
            Ok(f) if !caches.stopped(deadline) && probe(&f, k, probe_rhs, deadline) => {
                if let Some(value) = accept(caches, ConicFactor::direct(f))? {
                    caches.hint = EscalationHint::Ladder(REG_CEILING);
                    return Ok(value);
                }
            }
            Err(KktError::WouldExceedMemory) => refused = true,
            _ => {}
        }
    }
    if refused {
        caches
            .memory
            .record_stop(otspot_num::StopReason::MemoryBudgetExceeded);
    }
    Err(caches.failure(deadline))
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
/// DD, which hits the identical premature plateau (measured:
/// `socp_degenerate_fixed_var_infeasible_gets_certificate`). Reuses
/// `caches.perm`/`caches.symbolic`: equilibration only rescales values,
/// the sparsity pattern is unchanged.
fn try_equilibrated(
    caches: &mut KktCaches,
    probe_rhs: &[f64],
    deadline: Option<Instant>,
    kkt_cfg: &KktConfig,
) -> Result<ConicFactor, KktError> {
    let base = caches.base.regularize(REG_DELTA_INIT, REG_DELTA_INIT);
    let permuted = caches.permuted.regularize(REG_DELTA_INIT, REG_DELTA_INIT);
    // Keep original values intact for DD and the next iteration.
    let (scaled, pre_permuted_scaled) = caches
        .scaled
        .get_or_insert_with(|| (base.clone(), permuted.clone()));
    let d = diagonal_scaling(base);
    scale_into(base, scaled, &d, |i| i);
    scale_into(permuted, pre_permuted_scaled, &d, |i| caches.perm[i]);
    let f = factorize_kkt_with_reserved_solve(
        pre_permuted_scaled,
        scaled,
        &caches.perm,
        deadline,
        kkt_cfg,
        caches.symbolic.clone(),
        faer::Par::Seq,
        &caches.memory,
    )?;
    let scaled_rhs: Vec<f64> = probe_rhs.iter().zip(&d).map(|(&r, &di)| r * di).collect();
    let healthy = probe(&f, scaled, &scaled_rhs, deadline);
    if healthy && !caches.stopped(deadline) {
        let original = Verification::original(&caches.base.matrix, &caches.memory)?;
        return Ok(ConicFactor::equilibrated(f, d, original));
    }
    Err(KktError::DidNotConverge)
}

/// Symmetric diagonal equilibration `K -> D K D`, `D_i = 1/sqrt(|K_ii|)`.
/// `mat` must be upper-triangular with every diagonal entry present. Every
/// conic KKT diagonal is nonzero by construction (`dx`'s `delta_p > 0`,
/// `dy`'s `-delta_d < 0`, `dz`'s `-W^2_ii < 0`), but `W^2_ii = s_i/z_i` can
/// underflow to an exact `0.0` (or a subnormal whose reciprocal overflows)
/// in `f64` on extreme trajectories -- those rows fall back to `D_i = 1`
/// (no scaling) rather than poisoning the whole matrix with `inf`/`NaN`.
fn diagonal_scaling(mat: &CscMatrix) -> Vec<f64> {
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
    diag.iter()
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
        .collect()
}

fn scale_into(mat: &CscMatrix, dst: &mut CscMatrix, d: &[f64], original: impl Fn(usize) -> usize) {
    let values = dst.values_mut();
    for col in 0..mat.ncols() {
        let dc = d[original(col)];
        for k in mat.col_ptr()[col]..mat.col_ptr()[col + 1] {
            values[k] = mat.values()[k] * (d[original(mat.row_ind()[k])] * dc);
        }
    }
}

#[cfg(test)]
fn equilibrate(mat: &CscMatrix) -> (CscMatrix, Vec<f64>) {
    let mut scaled = mat.clone();
    let d = diagonal_scaling(mat);
    scale_into(mat, &mut scaled, &d, |i| i);
    (scaled, d)
}

/// A [`KktFactor`] together with an optional symmetric diagonal
/// equilibration (see [`diagonal_scaling`]). `solve` transparently rescales the
/// RHS/solution around the wrapped factor's own (possibly-equilibrated)
/// solve; callers never need to know whether equilibration was used.
pub(super) struct ConicFactor {
    factor: KktFactor,
    scale: Option<(Vec<f64>, Box<Verification>)>,
}

impl ConicFactor {
    /// `nnz(L)` of the direct LDL factor (`None` for DD). Test-only: used by the `O(d)`-fill fence for the
    /// border representation (`conic_border_l_fill_stays_linear`).
    #[cfg(test)]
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

    fn equilibrated(factor: KktFactor, d: Vec<f64>, original: Box<Verification>) -> Self {
        Self {
            factor,
            scale: Some((d, original)),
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
            Some((d, original)) => {
                original.solve_with_scratch(rhs, sol, deadline, |sol, scaled_rhs| {
                    for ((out, &r), &di) in scaled_rhs.iter_mut().zip(rhs).zip(d) {
                        *out = r * di;
                    }
                    self.factor.solve_with_deadline(scaled_rhs, sol, deadline)?;
                    for (out, &di) in sol.iter_mut().zip(d) {
                        *out *= di;
                    }
                    Ok(())
                })
            }
        }
    }
}

#[cfg(test)]
fn probe_kkt_health(f: &KktFactor, k: &CscMatrix, rhs: &[f64]) -> bool {
    probe(f, k, rhs, None)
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

    fn unit_factor(n: usize, dd_ldl: bool) -> KktFactor {
        let perm: Vec<_> = (0..n).collect();
        let k = CscMatrix::from_triplets(&perm, &perm, &vec![1.; n], n, n).unwrap();
        otspot_num::linalg::kkt_solver::factorize_kkt_with_cached_perm_par(
            &k,
            &perm,
            None,
            &KktConfig {
                dd_ldl,
                ..Default::default()
            },
            faer::Par::Seq,
        )
        .unwrap()
    }

    #[test]
    fn failed_directions_exhaust_each_rung_once_and_respect_stops() {
        let blk = Blocks::new(&ConeSpec {
            l: 1,
            soc: vec![],
            extra: vec![],
        });
        let sc = cone::nt_scaling(&blk, &[1.], &[1.]);
        let mut caches = build_kkt_caches(
            &CscMatrix::new(0, 1),
            &CscMatrix::identity(1),
            &blk,
            1,
            0,
            None,
        );
        let parent = caches.memory.clone();
        let mut attempts = Vec::new();
        caches.hint = EscalationHint::Equilibrated;
        let rejected = with_factor_retry(
            &mut caches,
            &sc,
            &blk,
            &[0., 1.],
            None,
            &KktConfig::default(),
            |f| {
                attempts.push((
                    f.scale.is_some(),
                    matches!(f.factor, KktFactor::DirectDd(_)),
                ));
                Err::<(), _>(KktError::DidNotConverge)
            },
        );
        assert!(matches!(rejected, Err(KktError::DidNotConverge)));
        let mut expected = vec![(true, false)];
        expected.extend(vec![(false, false); REG_RETRY_MAX as usize]);
        expected.push((false, true));
        assert_eq!(attempts, expected);
        assert_eq!(parent.memory_used_bytes(), 0);

        let mut calls = 0;
        let refused = with_factor_retry(
            &mut caches,
            &sc,
            &blk,
            &[0., 1.],
            None,
            &KktConfig::default(),
            |_| {
                calls += 1;
                Err::<(), _>(KktError::WouldExceedMemory)
            },
        );
        assert!(matches!(refused, Err(KktError::WouldExceedMemory)));
        assert_eq!(calls, 1);
        assert_eq!(parent.memory_used_bytes(), 0);

        let mut calls = 0;
        let stopped = with_factor_retry(
            &mut caches,
            &sc,
            &blk,
            &[0., 1.],
            None,
            &KktConfig::default(),
            |_| {
                calls += 1;
                parent.cancel();
                Err::<(), _>(KktError::DidNotConverge)
            },
        );
        assert!(matches!(stopped, Err(KktError::DeadlineExceeded)));
        assert_eq!(calls, 1);
        assert_eq!(parent.memory_used_bytes(), 0);
    }

    #[test]
    fn conic_ldl_honors_deadlines_before_writing() {
        for dd in [false, true] {
            let factor = ConicFactor::direct(unit_factor(2, dd));
            let mut sol = [7.; 2];
            assert!(matches!(
                factor.solve(&[1., 0.], &mut sol, Some(Instant::now())),
                Err(KktError::DeadlineExceeded)
            ));
            assert_eq!(sol, [7.; 2]);
            factor.solve(&[1., 0.], &mut sol, None).unwrap();
            assert_eq!(sol, [1., 0.]);
        }
    }

    /// Sentinel (#153 §4-6): BOTH elimination-order candidates must satisfy
    /// the border sanity conditions structurally for every cone —
    /// (1) `aux_u`/`aux_v` behind all `dz` rows of their cone,
    /// (2) `aux_u` before `aux_v` (pivot sign `≤ -1/3 < 0` for `aux_v`
    /// follows from this + `wbar_0 >= 1`, see [`aux_behind_last_dz`]).
    /// The Pinned candidate must additionally keep the exact tail layout
    /// `[AMD core][all aux_u][all aux_v]`; the Border candidate keeps
    /// per-cone precedence through `aux_behind_last_dz` (its own fixup
    /// property test lives here too, and the dense-Schur oracle cases cover
    /// numeric soundness).
    #[test]
    fn aux_elimination_precedence_holds_for_every_candidate() {
        // 3 cones (d = 256 each — dense-node territory where faer's own
        // ordering misplaces auxiliaries) plus a 3-column core, one row.
        let dims = vec![256usize, 256, 256];
        let blk = Blocks::new(&ConeSpec {
            l: 0,
            soc: dims,
            extra: vec![],
        });
        let m = blk.dim(); // 768
        let n = 3usize;
        let p = 1usize;
        let g =
            CscMatrix::from_triplets(&[0, 1, 2], &[0, 1, 2], &[-1.0, -1.0, -1.0], m, n).unwrap();
        let a = CscMatrix::from_triplets(&[0, 0, 0], &[0, 1, 2], &[1.0, 1.0, 1.0], p, n).unwrap();
        let base = build_skeleton(&a, &g, &blk, n, p);

        let n_border = blk.n_border();
        assert_eq!(n_border, 3);
        let n_e = n + n_border;
        let dz0 = n_e + p;
        let core_end = dz0 + m; // aux_v block starts here
        let total = base.total();
        assert_eq!(total, core_end + n_border);

        for candidate in [Candidate::Pinned, Candidate::Border] {
            let perm = candidate_perm(&base, &blk, candidate, None);
            assert_eq!(perm.len(), total);
            let mut pos = vec![0usize; total];
            for (k, &i) in perm.iter().enumerate() {
                pos[i] = k;
            }
            for ci in 0..n_border {
                // cone `ci` occupies rows `off..off+d` in `dz`.
                let off = 256 * ci;
                let last_dz = (0..256).map(|k| pos[dz0 + off + k]).max().unwrap();
                let (au, av) = (n + ci, core_end + ci);
                assert!(
                    pos[au] > last_dz,
                    "{candidate:?} cone {ci}: aux_u must follow the cone's last dz row"
                );
                assert!(
                    pos[av] > pos[au],
                    "{candidate:?} cone {ci}: aux_v must follow aux_u (pivot sign)"
                );
            }
            if candidate == Candidate::Pinned {
                // Exact tail: [aux_u block in order][aux_v block in order].
                assert_eq!(
                    &perm[total - 2 * n_border..total - n_border],
                    &[n, n + 1, n + 2]
                );
                assert_eq!(
                    &perm[total - n_border..],
                    &[core_end, core_end + 1, core_end + 2]
                );
                let aux_first = total - 2 * n_border;
                for c in (0..n).chain(n_e..core_end) {
                    assert!(pos[c] < aux_first, "core column {c} leaked into tail");
                }
            }
        }
    }

    /// Sentinel for the terminal factorization contract: every factor returned
    /// by [`factorize_with_retry`] must have solved the real probe RHS within
    /// the health bounds.  Here `W^2 = s/z` underflows to zero, so the KKT
    /// matrix is singular for the non-zero RHS.  Direct LDL can still return a
    /// pivot-clamped factor, but both direct precisions must
    /// reject it.  The former last-resort path returned that unhealthy factor.
    #[test]
    fn factorize_with_retry_rejects_terminal_unhealthy_factor() {
        let blk = Blocks::new(&ConeSpec {
            l: 1,
            soc: vec![],
            extra: vec![],
        });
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
    fn conic_ldl_rejects_full_parent_and_zero_child() {
        // K = [-1] has the exact solution x = -1 for rhs = 1.
        let blk = Blocks::new(&ConeSpec {
            l: 1,
            soc: vec![],
            extra: vec![],
        });
        let sc = cone::nt_scaling(&blk, &[1.], &[1.]);
        for busy in [false, true] {
            let cap = otspot_num::linalg::kkt_solver::DEFAULT_MEMORY_BUDGET_BYTES;
            let parent = otspot_num::SolveContext::root(
                otspot_num::ScopeBudget::new().with_memory_limit_bytes(cap),
            );
            let held = parent
                .try_reserve_memory(if busy { cap } else { 0 })
                .unwrap();
            let mut options = crate::options::SolverOptions::default()
                .with_context(&parent)
                .unwrap();
            if !busy {
                options.ipm.kkt_memory_budget_bytes = Some(0);
            }
            let mut caches = build_kkt_caches_in_context(
                &CscMatrix::new(0, 0),
                &CscMatrix::new(1, 0),
                &blk,
                0,
                0,
                None,
                options.kkt_context(),
            );
            assert!(factorize_with_retry(
                &mut caches,
                &sc,
                &blk,
                &[1.],
                None,
                &KktConfig::default()
            )
            .is_none());
            assert_eq!(
                caches.memory.stop_reason(),
                Some(otspot_num::StopReason::MemoryBudgetExceeded)
            );
            assert_eq!(parent.memory_used_bytes(), held.bytes());
            assert_eq!(parent.stop_reason(), None);
        }
    }

    #[test]
    fn conic_ldl_keeps_one_verified_solve_available_under_parent_pressure() {
        use otspot_num::{ScopeBudget, SolveContext};
        let blk = Blocks::new(&ConeSpec {
            l: 1,
            soc: vec![],
            extra: vec![],
        });
        let sc = cone::nt_scaling(&blk, &[1.], &[1.]);
        for equilibrate in [false, true] {
            let parent = SolveContext::root(ScopeBudget::new().with_memory_limit_bytes(
                otspot_num::linalg::kkt_solver::DEFAULT_MEMORY_BUDGET_BYTES,
            ));
            let mut caches = build_kkt_caches_in_context(
                &CscMatrix::new(0, 0),
                &CscMatrix::new(1, 0),
                &blk,
                0,
                0,
                None,
                parent.child(ScopeBudget::new()),
            );
            if equilibrate {
                caches.hint = EscalationHint::Equilibrated;
            }
            let factor =
                factorize_with_retry(&mut caches, &sc, &blk, &[1.], None, &KktConfig::default())
                    .unwrap();
            let plan = factor.factor.symbolic_arc().unwrap();
            let solve = plan.solve_in_place_scratch::<f64>(1, faer::Par::Seq);
            let expected =
                size_of::<usize>() + (plan.len_val() + 1) * size_of::<f64>() + solve.size_bytes();
            // K = [-1] needs two column pointers, one index, one value and one residual.
            let check = size_of::<[usize; 3]>() + size_of::<[f64; 2]>();
            let copies = if equilibrate { 2 } else { 1 };
            assert_eq!(parent.memory_used_bytes(), expected + copies * check);
            let busy = parent
                .try_reserve_memory(parent.remaining_memory_bytes().unwrap())
                .unwrap();
            let mut out = [0.];
            factor.solve(&[1.], &mut out, None).unwrap();
            // Only the cone diagonal -s/z = -1 is present.
            assert_eq!(out, [-1.]);
            drop((busy, factor));
            assert_eq!(parent.memory_used_bytes(), 0);
        }
    }

    #[test]
    fn equilibrated_verification_refusal_preserves_memory_failure() {
        // Make the retained verification copy larger than temporary factorization scratch.
        const N: usize = 128;
        let blk = Blocks::new(&ConeSpec {
            l: N,
            soc: vec![],
            extra: vec![],
        });
        // The tiny orthant pivot requires equilibration even with DD.
        let sc = cone::nt_scaling(&blk, &[1e-30; N], &[1.; N]);
        let cfg = KktConfig {
            dd_ldl: true,
            ..Default::default()
        };
        let make = |budget| {
            build_kkt_caches_in_context(
                &CscMatrix::new(0, 0),
                &CscMatrix::new(N, 0),
                &blk,
                0,
                0,
                None,
                otspot_num::SolveContext::root(budget),
            )
        };
        let mut caches = make(otspot_num::ScopeBudget::new());
        let f = factorize_with_retry(&mut caches, &sc, &blk, &[1.; N], None, &cfg).unwrap();
        assert!(f.scale.is_some());
        let limit = caches.memory.memory_used_bytes() - 1;
        drop(f);
        let mut limited = make(otspot_num::ScopeBudget::new().with_memory_limit_bytes(limit));
        assert!(factorize_with_retry(&mut limited, &sc, &blk, &[1.; N], None, &cfg).is_none());
        assert!(limited.scaled.is_some());
        assert!(matches!(limited.failure(None), KktError::WouldExceedMemory));
        assert_eq!(limited.memory.memory_used_bytes(), 0);
    }

    #[test]
    fn equilibrated_ldl_charges_retained_factor_until_drop() {
        let blk = Blocks::new(&ConeSpec {
            l: 1,
            soc: vec![],
            extra: vec![],
        });
        let sc = cone::nt_scaling(&blk, &[1.], &[1.]);
        let parent = otspot_num::SolveContext::default();
        let mut caches = build_kkt_caches_in_context(
            &CscMatrix::new(0, 0),
            &CscMatrix::new(1, 0),
            &blk,
            0,
            0,
            None,
            parent.child(otspot_num::ScopeBudget::new()),
        );
        caches.hint = EscalationHint::Equilibrated;
        let factor =
            factorize_with_retry(&mut caches, &sc, &blk, &[1.], None, &KktConfig::default())
                .unwrap();
        assert!(factor.scale.is_some());
        assert!(parent.memory_used_bytes() > 0);
        drop(factor);
        assert_eq!(parent.memory_used_bytes(), 0);
    }

    #[test]
    fn ldl_probes_reject_nonfinite_inputs_and_mismatched_operators() {
        for dd in [false, true] {
            let factor = unit_factor(1, dd);
            let mut mat = CscMatrix::from_triplets(&[0], &[0], &[1.], 1, 1).unwrap();
            assert!(probe_kkt_health(&factor, &mat, &[2.]));
            for rhs in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(!probe_kkt_health(&factor, &mat, &[rhs]));
            }
            for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
                mat.values_mut()[0] = value;
                assert!(!probe_kkt_health(&factor, &mat, &[2.]));
            }
        }
    }

    #[test]
    fn conic_factor_limit_reports_memory_without_numerical_retries() {
        let blk = Blocks::new(&ConeSpec {
            l: 1,
            soc: vec![],
            extra: vec![],
        });
        let sc = cone::nt_scaling(&blk, &[1.], &[1.]);
        for dd_ldl in [false, true] {
            let mut caches = build_kkt_caches(
                &CscMatrix::new(0, 0),
                &CscMatrix::new(1, 0),
                &blk,
                0,
                0,
                None,
            );
            let cfg = KktConfig {
                dd_ldl,
                max_l_nnz: 0,
            };
            assert!(factorize_with_retry(&mut caches, &sc, &blk, &[1.], None, &cfg).is_none());
            assert!(matches!(caches.failure(None), KktError::WouldExceedMemory));
            assert_eq!(caches.memory.memory_used_bytes(), 0);
        }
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

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    fn rand_csc(rng: &mut Rng, nr: usize, nc: usize, dens: f64) -> CscMatrix {
        let (mut r, mut c, mut v) = (vec![], vec![], vec![]);
        for i in 0..nr {
            for j in 0..nc {
                if rng.next() < dens {
                    r.push(i);
                    c.push(j);
                    v.push(rng.next() * 2.0 - 1.0 + 0.1);
                }
            }
        }
        CscMatrix::from_triplets(&r, &c, &v, nr, nc).unwrap()
    }

    fn interior(rng: &mut Rng, blk: &Blocks, boundary_a: f64) -> Vec<f64> {
        let mut v = vec![0.0; blk.dim()];
        for i in 0..blk.l {
            v[i] = 0.5 + rng.next();
        }
        for (bi, &off) in blk.soc_offsets().iter().enumerate() {
            let d = blk.soc[bi];
            let mut e: Vec<f64> = (1..d).map(|_| rng.next() * 2.0 - 1.0).collect();
            let nrm = e.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
            e.iter_mut().for_each(|x| *x /= nrm);
            let a = boundary_a * rng.next();
            v[off] = a.cosh();
            for k in 1..d {
                v[off + k] = a.sinh() * e[k - 1];
            }
        }
        v
    }

    fn dense_of_upper(m: &CscMatrix) -> Vec<Vec<f64>> {
        let n = m.nrows();
        let mut d = vec![vec![0.0; n]; n];
        for c in 0..n {
            for k in m.col_ptr()[c]..m.col_ptr()[c + 1] {
                let r = m.row_ind()[k];
                d[r][c] += m.values()[k];
                if r != c {
                    d[c][r] += m.values()[k];
                }
            }
        }
        d
    }

    /// Every cone's `aux_u`/`aux_v` come after all of its `dz` rows (also on the
    /// identity-fallback path of an expired deadline), the permuted skeleton
    /// materializes to `P K P^T`, and the Schur complement over the auxiliary
    /// rows equals `-W^2` computed as two `apply_w` applications -- across cone
    /// mixes (dimension 1 to 400), `l`-only, `p = 0`, `n = 0`.
    #[test]
    fn aux_order_precedence_lockstep_and_schur_reproduce_w2() {
        let configs: Vec<(usize, Vec<usize>, usize, usize)> = vec![
            (0, vec![1], 0, 0),
            (0, vec![1], 1, 0),
            (0, vec![2], 1, 1),
            (0, vec![1, 2, 3], 2, 0),
            (3, vec![2, 3, 1, 257, 256, 300, 1], 5, 2),
            (0, vec![257], 3, 1),
            (0, vec![257, 258], 0, 0),
            (5, vec![], 3, 1),
            (0, vec![3; 60], 10, 0),
            (2, vec![256, 1, 2, 400, 3, 3], 40, 3),
            (0, vec![5, 4], 0, 0),
        ];
        let mut rng = Rng(12345);
        for (ci, (l, soc, n, p)) in configs.into_iter().enumerate() {
            let m = l + soc.iter().sum::<usize>();
            let blk = Blocks::new(&ConeSpec {
                l,
                soc: soc.clone(),
                extra: vec![],
            });
            let a = rand_csc(&mut rng, p, n, 0.5);
            let g = rand_csc(&mut rng, m, n, 0.2);
            let mut base = build_skeleton(&a, &g, &blk, n, p);
            let total = base.total();
            let past = Some(Instant::now() - std::time::Duration::from_secs(1));
            for perm in [
                candidate_perm(&base, &blk, Candidate::Border, None),
                candidate_perm(&base, &blk, Candidate::Pinned, None),
                choose_ordering(&base, &blk, None).perm,
                candidate_perm(&base, &blk, Candidate::Border, past),
                choose_ordering(&base, &blk, past).perm,
            ] {
                assert_eq!(perm.len(), total, "cfg{ci}");
                let mut seen = vec![false; total];
                let mut pos = vec![0usize; total];
                for (k, &i) in perm.iter().enumerate() {
                    assert!(!seen[i], "cfg{ci} dup {i}");
                    seen[i] = true;
                    pos[i] = k;
                }
                let n_e = base.n_e();
                let dz0 = n_e + p;
                let core_end = dz0 + m;
                for (bi, &off) in blk.soc_offsets().iter().enumerate() {
                    let d = blk.soc[bi];
                    let last = (0..d).map(|k| pos[dz0 + off + k]).max().unwrap();
                    assert!(pos[n + bi] > last, "cfg{ci} cone{bi} aux_u precedence");
                    assert!(
                        pos[core_end + bi] > last,
                        "cfg{ci} cone{bi} aux_v precedence"
                    );
                    assert!(
                        pos[core_end + bi] > pos[n + bi],
                        "cfg{ci} cone{bi} aux_v before aux_u"
                    );
                }
            }
            if total > 1200 {
                continue;
            }
            // lockstep: permuted.materialize == P base.materialize P^T
            let perm = candidate_perm(&base, &blk, Candidate::Border, None);
            let mut permuted = base.permute(&perm);
            let s = interior(&mut rng, &blk, 6.0);
            let z = interior(&mut rng, &blk, 6.0);
            let sc = cone::nt_scaling(&blk, &s, &z);
            let kb = dense_of_upper(base.materialize(&sc, &blk, 1e-3, 2e-3));
            let kp = dense_of_upper(permuted.materialize(&sc, &blk, 1e-3, 2e-3));
            for i in 0..total {
                for j in 0..total {
                    assert_eq!(kp[i][j], kb[perm[i]][perm[j]], "cfg{ci} lockstep ({i},{j})");
                }
            }
            // Schur complement over aux rows reproduces -W^2 (W from apply_w).
            let n_e = base.n_e();
            let dz0 = n_e + p;
            let core_end = dz0 + m;
            for (bi, &off) in blk.soc_offsets().iter().enumerate() {
                let d = blk.soc[bi];
                let au = n + bi;
                let av = core_end + bi;
                // corners/couplings
                let c_uu = kb[au][au];
                let c_vv = kb[av][av];
                assert_eq!(kb[au][av], 0.0);
                let mut wsq = vec![vec![0.0; d]; d];
                for c in 0..d {
                    let mut e = vec![0.0; m];
                    e[off + c] = 1.0;
                    let w1 = sc.apply_w(&blk, &e);
                    let w2 = sc.apply_w(&blk, &w1);
                    for r in 0..d {
                        wsq[r][c] = w2[off + r];
                    }
                }
                for r in 0..d {
                    for c in 0..d {
                        let schur = kb[dz0 + off + r][dz0 + off + c]
                            - kb[dz0 + off + r][au] * kb[au][dz0 + off + c] / c_uu
                            - kb[dz0 + off + r][av] * kb[av][dz0 + off + c] / c_vv;
                        let want = -wsq[r][c];
                        let scale = wsq[r][r].abs().max(wsq[c][c].abs()).max(1.0);
                        assert!(
                            (schur - want).abs() <= 1e-9 * scale,
                            "cfg{ci} cone{bi} d={d} ({r},{c}) schur={schur} want={want}"
                        );
                    }
                }
            }
        }
    }

    /// `g` with 3 entries per row: inside a window of the cone's width
    /// (`banded`: local coupling) or anywhere in `0..n` (global coupling).
    fn structured_g(rng: &mut Rng, soc: &[usize], n: usize, banded: bool) -> CscMatrix {
        let m: usize = soc.iter().sum();
        let (mut r, mut c, mut v) = (vec![], vec![], vec![]);
        let mut row = 0;
        for &d in soc {
            let start = if banded {
                (rng.next() * n as f64) as usize
            } else {
                0
            };
            let width = if banded { d.min(n) } else { n };
            for _ in 0..d {
                for _ in 0..3 {
                    r.push(row);
                    c.push((start + (rng.next() * width as f64) as usize) % n);
                    v.push(rng.next() * 2.0 - 1.0 + 0.1);
                }
                row += 1;
            }
        }
        CscMatrix::from_triplets(&r, &c, &v, m, n).unwrap()
    }

    /// `(a, g, n, blk)` with `p = 0` and `n = m / 2`.
    fn structured_problem(
        rng: &mut Rng,
        soc: Vec<usize>,
        banded: bool,
    ) -> (CscMatrix, CscMatrix, usize, Blocks) {
        let m: usize = soc.iter().sum();
        let n = (m / 2).max(2);
        let blk = Blocks::new(&ConeSpec {
            l: 0,
            soc,
            extra: vec![],
        });
        let a = CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap();
        let g = structured_g(rng, &blk.soc, n, banded);
        (a, g, n, blk)
    }

    fn structured_skeleton(rng: &mut Rng, soc: Vec<usize>, banded: bool) -> (KktSkeleton, Blocks) {
        let (a, g, n, blk) = structured_problem(rng, soc, banded);
        (build_skeleton(&a, &g, &blk, n, 0), blk)
    }

    /// Exact `nnz(L)` of `sk` in its stored order.
    fn nnz_l(sk: &KktSkeleton) -> usize {
        let mut c = FillCounter::new(sk);
        c.advance(usize::MAX);
        assert!(c.done());
        c.total
    }

    /// `aux_behind_last_dz` on adversarial orders (auxiliaries first, last,
    /// shuffled): a permutation, every auxiliary behind its cone's last `dz`,
    /// non-moved nodes keep their relative order, and an order that already
    /// satisfies the precedence is returned unchanged.
    #[test]
    fn aux_behind_last_dz_enforces_precedence_and_is_stable() {
        let mut rng = Rng(21);
        for (l, soc, n, p) in [
            (0usize, vec![3usize, 4], 6usize, 1usize),
            (2, vec![5, 1, 2], 8, 0),
            (0, vec![2, 2, 2, 6], 10, 2),
        ] {
            let m = l + soc.iter().sum::<usize>();
            let blk = Blocks::new(&ConeSpec {
                l,
                soc,
                extra: vec![],
            });
            let a = rand_csc(&mut rng, p, n, 0.5);
            let g = rand_csc(&mut rng, m, n, 0.4);
            let base = build_skeleton(&a, &g, &blk, n, p);
            let total = base.total();
            let (n_e, dz0) = (base.n_e(), base.n_e() + p);
            let core_end = dz0 + m;
            let is_aux = |i: usize| (n..n_e).contains(&i) || i >= core_end;
            for trial in 0..40 {
                let mut perm: Vec<usize> = (0..total).collect();
                for i in (1..total).rev() {
                    perm.swap(i, (rng.next() * (i + 1) as f64) as usize);
                }
                if trial % 3 == 0 {
                    perm.sort_by_key(|&i| !is_aux(i)); // auxiliaries first
                }
                let out = aux_behind_last_dz(&base, &blk, &perm);
                let mut pos = vec![usize::MAX; total];
                for (k, &i) in out.iter().enumerate() {
                    assert_eq!(pos[i], usize::MAX, "dup {i}");
                    pos[i] = k;
                }
                for (bi, &off) in blk.soc_offsets().iter().enumerate() {
                    let last = (0..blk.soc[bi]).map(|k| pos[dz0 + off + k]).max().unwrap();
                    assert!(
                        pos[n + bi] > last && pos[core_end + bi] > pos[n + bi],
                        "trial {trial}: aux_u after last dz, aux_v after aux_u"
                    );
                }
                let core: Vec<usize> = perm.iter().copied().filter(|&i| !is_aux(i)).collect();
                let core_out: Vec<usize> = out.iter().copied().filter(|&i| !is_aux(i)).collect();
                assert_eq!(core, core_out, "core order must be kept");
                assert_eq!(aux_behind_last_dz(&base, &blk, &out), out, "idempotent");
            }
        }
    }

    /// `prefer_border`: a tie goes to pinned, a strictly smaller border count
    /// wins, a strictly larger one loses, in both finishing orders of the
    /// lockstep race; an expired deadline yields `None`.
    #[test]
    fn prefer_border_tie_goes_to_pinned() {
        let mut rng = Rng(3);
        let (base, blk) = structured_skeleton(&mut rng, vec![8; 40], true);
        let border = base.permute(&candidate_perm(&base, &blk, Candidate::Border, None));
        let pinned = base.permute(&candidate_perm(&base, &blk, Candidate::Pinned, None));
        let (nb, np) = (nnz_l(&border), nnz_l(&pinned));
        assert!(
            nb < np,
            "setup needs a strict winner: border {nb} pinned {np}"
        );
        assert_eq!(prefer_border(&border, &border, None), Some(false), "tie");
        assert_eq!(prefer_border(&pinned, &pinned, None), Some(false), "tie");
        assert_eq!(prefer_border(&border, &pinned, None), Some(true));
        assert_eq!(prefer_border(&pinned, &border, None), Some(false));
        let past = Instant::now() - std::time::Duration::from_secs(1);
        assert_eq!(prefer_border(&border, &pinned, Some(past)), None);
    }

    /// Chain coupling (CBLIB `chainsing`/`nql` style): row `r` of cone `c`
    /// touches `dx` column `c + r`, so neighbouring cones share variables.
    fn chain_skeleton(k: usize, d: usize) -> (KktSkeleton, Blocks) {
        let n = k + d;
        let blk = Blocks::new(&ConeSpec {
            l: 0,
            soc: vec![d; k],
            extra: vec![],
        });
        let a = CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap();
        let (mut r, mut c, mut v) = (vec![], vec![], vec![]);
        for ci in 0..k {
            for ri in 0..d {
                r.push(ci * d + ri);
                c.push(ci + ri);
                v.push(1.0);
            }
        }
        let g = CscMatrix::from_triplets(&r, &c, &v, k * d, n).unwrap();
        (build_skeleton(&a, &g, &blk, n, 0), blk)
    }

    /// Lockstep cost: once one count finishes, the other is abandoned as soon
    /// as its lower bound passes it, so the dominated candidate is counted
    /// only a small fraction of its full `nnz(L)`.
    #[test]
    fn race_abandons_the_dominated_count_early() {
        let (base, blk) = chain_skeleton(400, 6);
        let border = base.permute(&candidate_perm(&base, &blk, Candidate::Border, None));
        let pinned = base.permute(&candidate_perm(&base, &blk, Candidate::Pinned, None));
        let (nb, np) = (nnz_l(&border), nnz_l(&pinned));
        assert!(np > 8 * nb, "setup: border {nb} pinned {np}");
        let (mut cb, mut cp) = (FillCounter::new(&border), FillCounter::new(&pinned));
        assert_eq!(race(&mut cb, &mut cp, None), Some(true));
        assert!(cb.done() && !cp.done());
        assert!(
            cp.total <= 2 * nb + FILL_COUNT_SLICE_WORK,
            "pinned counted to {} against winner {nb}",
            cp.total
        );
        // reversed roles: the cheap side is the second argument
        let (mut cp2, mut cb2) = (FillCounter::new(&pinned), FillCounter::new(&border));
        assert_eq!(race(&mut cp2, &mut cb2, None), Some(false));
        assert!(cb2.done() && !cp2.done());
    }

    /// `choose_ordering` returns exactly the candidate with the smaller
    /// independently counted `nnz(L)` (pinned on a tie) and its own permuted
    /// skeleton, on local and global coupling and mixed dimensions
    /// (`3 x 1500` plus `200 x 10`); both outcomes occur in the set.
    #[test]
    fn choose_ordering_picks_the_smaller_nnz_l() {
        let mut rng = Rng(5);
        let mixed: Vec<usize> = [vec![3; 1500], vec![200; 10]].concat();
        let cases: [(&str, Vec<usize>, bool); 7] = [
            ("band 3x2000", vec![3; 2000], true),
            ("rand 16x64", vec![16; 64], false),
            ("band mixed", mixed.clone(), true),
            ("rand mixed", mixed, false),
            ("rand 256x4", vec![256; 4], false),
            ("rand 3x1", vec![3], false),
            ("band 32x256", vec![32; 256], true),
        ];
        let (mut border_wins, mut pinned_wins) = (0, 0);
        for (name, soc, banded) in cases {
            let (base, blk) = structured_skeleton(&mut rng, soc, banded);
            let border_perm = candidate_perm(&base, &blk, Candidate::Border, None);
            let pinned_perm = candidate_perm(&base, &blk, Candidate::Pinned, None);
            let nb = nnz_l(&base.permute(&border_perm));
            let np = nnz_l(&base.permute(&pinned_perm));
            let got = choose_ordering(&base, &blk, None);
            let want = if nb < np { &border_perm } else { &pinned_perm };
            assert_eq!(&got.perm, want, "{name}: border {nb} pinned {np}");
            assert_eq!(nnz_l(&got.permuted), nb.min(np), "{name}");
            assert_eq!(
                got.permuted.matrix.col_ptr(),
                base.permute(want).matrix.col_ptr(),
                "{name}"
            );
            if nb < np {
                border_wins += 1;
            } else {
                pinned_wins += 1;
            }
        }
        assert!(
            border_wins > 0 && pinned_wins > 0,
            "{border_wins}/{pinned_wins}"
        );
    }

    /// An expired deadline short-circuits to the pinned order without
    /// evaluating the border candidate.
    #[test]
    fn choose_ordering_with_expired_deadline_returns_pinned() {
        let mut rng = Rng(9);
        let (base, blk) = structured_skeleton(&mut rng, vec![3; 50], true);
        let past = Some(Instant::now() - std::time::Duration::from_secs(1));
        let got = choose_ordering(&base, &blk, past);
        assert_eq!(
            got.perm,
            candidate_perm(&base, &blk, Candidate::Pinned, past)
        );
        assert_eq!(got.perm.len(), base.total());
    }

    /// `FillCounter` against naive symbolic elimination (higher-neighbour
    /// sets, fill by pairwise connection) on random skeletons under random
    /// orders, and sliced `advance` against one full pass (`total` monotone).
    #[test]
    fn fill_counter_matches_naive_symbolic_elimination() {
        use std::collections::BTreeSet;
        let mut rng = Rng(31);
        for (l, soc, n, p) in [
            (0usize, vec![3usize, 4], 6usize, 1usize),
            (2, vec![5], 8, 0),
            (0, vec![2, 2, 2, 6], 10, 2),
            (3, vec![], 5, 1),
        ] {
            let m = l + soc.iter().sum::<usize>();
            let blk = Blocks::new(&ConeSpec {
                l,
                soc,
                extra: vec![],
            });
            let a = rand_csc(&mut rng, p, n, 0.5);
            let g = rand_csc(&mut rng, m, n, 0.4);
            let base = build_skeleton(&a, &g, &blk, n, p);
            let total = base.total();
            for _ in 0..20 {
                let mut perm: Vec<usize> = (0..total).collect();
                for i in (1..total).rev() {
                    perm.swap(i, (rng.next() * (i + 1) as f64) as usize);
                }
                let mut pos = vec![0usize; total];
                for (k, &i) in perm.iter().enumerate() {
                    pos[i] = k;
                }
                let mut adj = vec![BTreeSet::new(); total];
                for c in 0..total {
                    for &r in &base.matrix.row_ind()
                        [base.matrix.col_ptr()[c]..base.matrix.col_ptr()[c + 1]]
                    {
                        if r != c {
                            adj[pos[r]].insert(pos[c]);
                            adj[pos[c]].insert(pos[r]);
                        }
                    }
                }
                let mut want = 0usize;
                for v in 0..total {
                    let higher: Vec<usize> = adj[v].range(v + 1..).copied().collect();
                    want += 1 + higher.len();
                    for &x in &higher {
                        for &y in &higher {
                            if x != y {
                                adj[x].insert(y);
                            }
                        }
                    }
                }
                let permuted = base.permute(&perm);
                assert_eq!(nnz_l(&permuted), want);
                let mut sliced = FillCounter::new(&permuted);
                let mut last = sliced.total;
                while !sliced.done() {
                    sliced.advance(1);
                    assert!(sliced.total >= last);
                    last = sliced.total;
                }
                assert_eq!(sliced.total, want);
            }
        }
    }

    /// Calibration grid for [`choose_ordering`] (full run, manual:
    /// `cargo nextest run --release -p otspot-core --lib --run-ignored all
    /// --no-capture -E 'test(ordering_calibration_grid)'`).
    ///
    /// For `k` cones of dimension `d` prints, for the border and pinned
    /// candidates and the adopted order, the ordering time, the scalar
    /// `nnz(L)` and the first-factorization time. `band`: each row couples to
    /// 3 random `dx` inside a window of `d` columns (the local structure of
    /// CBLIB `nql`/`qssp`/`chainsing`); `rand`: columns uniform over all
    /// `n = m/2` (global coupling). Asserts, per shape, that the adopted
    /// order's `nnz(L)` is exactly `min(border, pinned)` as counted by
    /// [`FillCounter`].
    #[test]
    #[ignore = "calibration: run with --ignored --no-capture to re-measure the ordering candidates"]
    #[allow(clippy::print_stderr)]
    fn ordering_calibration_grid() {
        const MAX_ROWS_BAND: usize = 16_384;
        const MAX_ROWS_RAND: usize = 4_096;
        eprintln!(
            "{:>5} {:>5} {:>5} | {:>8} {:>10} {:>8} | {:>8} {:>10} {:>8} | {:>8} {:>10} {:>8} | pick",
            "str", "k", "d", "brd ord", "brd nnzL", "brd fact", "pin ord", "pin nnzL",
            "pin fact", "aut ord", "aut nnzL", "aut fact"
        );
        for banded in [true, false] {
            let max_rows = if banded { MAX_ROWS_BAND } else { MAX_ROWS_RAND };
            for &d in &[3usize, 8, 16, 32, 64, 128, 192, 256, 384, 512, 1024] {
                for &k in &[1usize, 4, 16, 64, 256, 1024] {
                    if k * d > max_rows {
                        continue;
                    }
                    let mut rng = Rng(7 + (d * 1000 + k) as u64);
                    let (a, g, n, blk) = structured_problem(&mut rng, vec![d; k], banded);
                    let base = build_skeleton(&a, &g, &blk, n, 0);
                    let sc = {
                        let s = interior(&mut rng, &blk, 6.0);
                        let z = interior(&mut rng, &blk, 6.0);
                        cone::nt_scaling(&blk, &s, &z)
                    };
                    let mut row = format!(
                        "{:>5} {k:>5} {d:>5} |",
                        if banded { "band" } else { "rand" }
                    );
                    let mut nnz = [0usize; 3];
                    let mut orders = Vec::new();
                    for (slot, which) in [Some(Candidate::Border), Some(Candidate::Pinned), None]
                        .into_iter()
                        .enumerate()
                    {
                        let t0 = Instant::now();
                        let ordering = match which {
                            Some(c) => {
                                let perm = candidate_perm(&base, &blk, c, None);
                                KktOrdering {
                                    permuted: base.permute(&perm),
                                    perm,
                                }
                            }
                            None => choose_ordering(&base, &blk, None),
                        };
                        let t_ord = t0.elapsed().as_secs_f64();
                        nnz[slot] = nnz_l(&ordering.permuted);
                        let orders_perm = ordering.perm.clone();
                        let mut caches =
                            caches_from_ordering(build_skeleton(&a, &g, &blk, n, 0), ordering);
                        let t1 = Instant::now();
                        let rhs = vec![1.0; caches.base.total()];
                        let f = factorize_with_retry(
                            &mut caches,
                            &sc,
                            &blk,
                            &rhs,
                            None,
                            &KktConfig::default(),
                        );
                        let t_fact = t1.elapsed().as_secs_f64();
                        assert!(f.is_some(), "{row}");
                        row += &format!(" {t_ord:>8.4} {:>10} {t_fact:>8.4} |", nnz[slot]);
                        orders.push(orders_perm);
                    }
                    let [brd, pin, auto] = nnz;
                    row += if orders[2] == orders[0] && brd < pin {
                        " brd"
                    } else {
                        " pin"
                    };
                    eprintln!("{row}");
                    assert_eq!(auto, brd.min(pin), "{row}");
                }
            }
        }
    }

    /// Both candidates factorize on the first rung of the regularization
    /// ladder, no escalation: the sign structure of the pivots, not only the
    /// position of the auxiliaries behind the `dz` rows, depends on `aux_u`
    /// being eliminated before `aux_v` (see [`aux_behind_last_dz`]). AMD's own
    /// order on these shapes puts `aux_v` first and the factorization fails on
    /// every rung (`SingularOrIndefinite`).
    #[test]
    fn candidates_factorize_without_escalation() {
        let mut rng = Rng(17);
        for (soc_k, d, banded) in [(20usize, 32usize, true), (10, 16, false), (40, 8, true)] {
            let (a, g, n, blk) = structured_problem(&mut rng, vec![d; soc_k], banded);
            let s = interior(&mut rng, &blk, 6.0);
            let z = interior(&mut rng, &blk, 6.0);
            let sc = cone::nt_scaling(&blk, &s, &z);
            for candidate in [Candidate::Border, Candidate::Pinned] {
                let mut caches = caches_from_ordering(build_skeleton(&a, &g, &blk, n, 0), {
                    let base = build_skeleton(&a, &g, &blk, n, 0);
                    let perm = candidate_perm(&base, &blk, candidate, None);
                    KktOrdering {
                        permuted: base.permute(&perm),
                        perm,
                    }
                });
                let rhs = vec![1.0; caches.base.total()];
                let f =
                    factorize_with_retry(&mut caches, &sc, &blk, &rhs, None, &KktConfig::default())
                        .unwrap_or_else(|| panic!("{candidate:?} k={soc_k} d={d}: no factor"));
                assert!(
                    matches!(caches.hint, EscalationHint::Ladder(d0) if d0 == REG_DELTA_INIT),
                    "{candidate:?} k={soc_k} d={d}: escalated"
                );
                drop(f);
            }
        }
    }
    ////! (#153 review, (A)): the border representation + pinned/fixup
    ////! elimination order must be consistent with the *actual numerical*
    ////! factorization at extreme NT scaling, not just symbolically. The
    ////! unpermuted system assembled from the same scaling is solved by a
    ////! dense partial-pivoting reference; the factorized border system must
    ////! agree. A broken precedence (e.g. `aux_v` before `aux_u`) does not
    ////! merely degrade here — the LDLt path returns
    ////! `SingularOrIndefinite` (`aux_order_precedence_*` pins that), so a
    ////! successful healthy factor agreeing with dense to 1e-6 is the joint
    ////! structural+numerical contract.

    /// Dense Gauss solve with partial pivoting of `m * x = b` (`m` full).
    fn dense_solve(mut m: Vec<Vec<f64>>, b: &[f64]) -> Vec<f64> {
        let n = b.len();
        let mut b = b.to_vec();
        for col in 0..n {
            let piv = (col..n)
                .max_by(|i, j| m[*i][col].abs().total_cmp(&m[*j][col]))
                .unwrap();
            assert_ne!(m[piv][col], 0.0, "dense reference singular");
            if piv != col {
                m.swap(piv, col);
                b.swap(piv, col);
            }
            for i in col + 1..n {
                let f = m[i][col] / m[col][col];
                if f != 0.0 {
                    for j in col..n {
                        m[i][j] -= f * m[col][j];
                    }
                    b[i] -= f * b[col];
                }
            }
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut s = b[i];
            for j in i + 1..n {
                s -= m[i][j] * x[j];
            }
            x[i] = s / m[i][i];
        }
        x
    }

    #[test]
    fn border_factor_solve_matches_dense_ldl_at_boundary_scaling() {
        let mut rng = Rng(0x153A_4F01);
        for boundary_a in [8.0, 12.0, 18.0] {
            let (a, g, n, blk) = structured_problem(&mut rng, vec![24, 16], false);
            let s = interior(&mut rng, &blk, boundary_a);
            let z = interior(&mut rng, &blk, boundary_a);
            let sc = cone::nt_scaling(&blk, &s, &z);
            let mut rr = Rng(boundary_a as u64 * 1000 + 7);
            for candidate in [Candidate::Border, Candidate::Pinned] {
                let base = build_skeleton(&a, &g, &blk, n, 0);
                let perm = candidate_perm(&base, &blk, candidate, None);
                let permuted = base.permute(&perm);
                let total = base.total();
                let mut caches = caches_from_ordering(base, KktOrdering { permuted, perm });
                let rhs: Vec<f64> = (0..total).map(|_| rr.next() * 2.0 - 1.0).collect();
                let f =
                    factorize_with_retry(&mut caches, &sc, &blk, &rhs, None, &KktConfig::default())
                        .unwrap_or_else(|| {
                            panic!("{candidate:?} a={boundary_a}: no healthy factor")
                        });
                assert!(
                    matches!(caches.hint, EscalationHint::Ladder(d) if d == REG_DELTA_INIT),
                    "{candidate:?} a={boundary_a}: escalated off the base rung"
                );
                let mut sol = vec![0.0; total];
                f.solve(&rhs, &mut sol, None).expect("factor solve");
                let kmat = caches
                    .base
                    .materialize(&sc, &blk, REG_DELTA_INIT, REG_DELTA_INIT);
                let want = dense_solve(dense_of_upper(kmat), &rhs);
                let scale = want.iter().fold(0.0f64, |a0, v| a0.max(v.abs()));
                let err = sol
                    .iter()
                    .zip(&want)
                    .fold(0.0f64, |e, (x, w)| e.max((x - w).abs()));
                assert!(
                    err <= 1e-6 * scale.max(1.0),
                    "{candidate:?} a={boundary_a}: LDLt solve off dense reference \
                     (max abs diff {err:e}, |x|inf {scale:e})"
                );
                drop(f);
            }
        }
    }

    #[test]
    fn mixed_soc_reuses_both_csc_inputs_across_128_updates() {
        use std::mem::size_of_val;
        const UPDATES: usize = 128;
        let mut rng = Rng(115);
        let blk = Blocks::new(&ConeSpec {
            l: 3,
            soc: vec![3, 5, 2],
            extra: vec![],
        });
        let (n, p) = (7, 2);
        let a = rand_csc(&mut rng, p, n, 0.8);
        let g = rand_csc(&mut rng, blk.dim(), n, 0.6);
        let mut caches = build_kkt_caches(&a, &g, &blk, n, p, None);
        let mut structural = (0, 0);
        let mut numeric = (0, 0);
        for step in 0..UPDATES {
            let mut s = interior(&mut rng, &blk, 1.0);
            let mut z = interior(&mut rng, &blk, 1.0);
            if step % 2 == 0 {
                // Zero SOC tail entries must be overwritten in both directions.
                s[blk.l + 1..blk.l + blk.soc[0]].fill(0.0);
                z[blk.l + 1..blk.l + blk.soc[0]].fill(0.0);
            }
            let sc = cone::nt_scaling(&blk, &s, &z);
            let dp = REG_DELTA_INIT * (step + 1) as f64;
            let dd = dp * REG_GROWTH;
            let mut reference = build_skeleton(&a, &g, &blk, n, p);
            let fresh = reference.materialize(&sc, &blk, dp, dd);
            let dense = dense_of_upper(fresh);
            for (index, sk) in [&mut caches.base, &mut caches.permuted]
                .into_iter()
                .enumerate()
            {
                let structure = (sk.matrix.col_ptr().as_ptr(), sk.matrix.row_ind().as_ptr());
                let values = sk.matrix.values().as_ptr();
                let current = sk.materialize(&sc, &blk, dp, dd);
                for (src, dst) in [
                    (structure.0, current.col_ptr()),
                    (structure.1, current.row_ind()),
                ] {
                    if src != dst.as_ptr() {
                        structural.0 += 1;
                        structural.1 += size_of_val(dst);
                    }
                }
                if values != current.values().as_ptr() {
                    numeric.0 += 1;
                    numeric.1 += size_of_val(current.values());
                }
                let order = |i| if index == 0 { i } else { caches.perm[i] };
                for col in 0..current.ncols() {
                    for k in current.col_ptr()[col]..current.col_ptr()[col + 1] {
                        let row = current.row_ind()[k];
                        assert_eq!(current.values()[k], dense[order(row)][order(col)]);
                    }
                }
            }
        }
        assert_eq!(
            (structural, numeric),
            ((0, 0), (0, 0)),
            "CSC (count, bytes) for structural and value buffers over {UPDATES} updates"
        );
    }

    #[test]
    fn mixed_soc_ldl_precisions_retain_original_operators_across_retries() {
        // Explicit Kx for A=[1], G=[1,0,0,0]^T, W=wI. Layout:
        // dx, aux_u, dy, orthant, SOC (head, two tails), aux_v.
        fn apply(x: &[f64], w: f64, delta: f64) -> [f64; 8] {
            let c = w * std::f64::consts::SQRT_2;
            let q = w * w;
            [
                delta * x[0] + x[2] + x[3],
                x[1] + c * x[4],
                x[0] - delta * x[2],
                x[0] - q * x[3],
                c * x[1] - q * x[4] + c * x[7],
                -q * x[5],
                -q * x[6],
                c * x[4] - x[7],
            ]
        }
        let blk = Blocks::new(&ConeSpec {
            l: 1,
            soc: vec![3],
            extra: vec![],
        });
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.], 1, 1).unwrap();
        let g = CscMatrix::from_triplets(&[0], &[0], &[1.], 4, 1).unwrap();
        let mut caches = build_kkt_caches(&a, &g, &blk, 1, 1, None);
        let mut factors = Vec::new();
        let mut scaled_ptrs = None;
        for (w, eq, dd) in [
            (1., false, false),
            (2., true, false),
            (0.5, true, false),
            (4., false, true),
        ] {
            let sc = cone::nt_scaling(&blk, &[w * w, w * w, 0., 0.], &[1., 1., 0., 0.]);
            let cfg = KktConfig {
                dd_ldl: dd,
                ..Default::default()
            };
            let delta = if eq { REG_DELTA_INIT } else { 0.01 };
            caches.hint = if eq {
                EscalationHint::Equilibrated
            } else {
                EscalationHint::Ladder(delta * REG_GROWTH)
            };
            let rhs = apply(&[1.; 8], w, delta);
            let factor = factorize_with_retry(&mut caches, &sc, &blk, &rhs, None, &cfg).unwrap();
            assert_eq!(factor.scale.is_some(), eq);
            assert_eq!(matches!(factor.factor, KktFactor::DirectDd(_)), dd);
            if eq {
                let (base, permuted) = caches.scaled.as_ref().unwrap();
                let ptrs = [base.values().as_ptr(), permuted.values().as_ptr()];
                assert_eq!(*scaled_ptrs.get_or_insert(ptrs), ptrs);
                let (cp, ri, v) = otspot_num::linalg::amd::permute_sym_upper(
                    8,
                    base.col_ptr(),
                    base.row_ind(),
                    base.values(),
                    &caches.perm,
                );
                assert_eq!(permuted.col_ptr(), cp);
                assert_eq!(permuted.row_ind(), ri);
                assert_eq!(permuted.values(), v);
            }
            factors.push((factor, w, delta));
            assert!(
                factorize_with_retry(&mut caches, &sc, &blk, &rhs, Some(Instant::now()), &cfg)
                    .is_none()
            );
        }
        for (factor, w, delta) in factors {
            for x in [[1.; 8], [2., -1., 3., 0., -2., 4., 1., -1.]] {
                let rhs = apply(&x, w, delta);
                let mut sol = [0.; 8];
                factor.solve(&rhs, &mut sol, None).unwrap();
                let reg = apply(&sol, w, delta);
                let raw = apply(&sol, w, 0.);
                let mut r_reg = 0.0_f64;
                let mut r_raw = 0.0_f64;
                for i in 0..8 {
                    r_reg = r_reg.max((reg[i] - rhs[i]).abs());
                    r_raw = r_raw.max((raw[i] - rhs[i]).abs());
                }
                // Base-rung equilibration may subtract O(1/delta) intermediates.
                assert!(sol.iter().all(|x| x.is_finite()));
                let norm = |v: &[f64]| v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                let op_norm = |d: f64| {
                    (2.0 + d)
                        .max(1.0 + w * w)
                        .max(w * w + 2.0 * w * std::f64::consts::SQRT_2)
                };
                let scale = |d| op_norm(d) * norm(&sol) + norm(&rhs);
                let reg_error = r_reg / scale(delta);
                let raw_error = r_raw / scale(0.);
                assert!(reg_error < 1e-6, "w={w}, backward error={reg_error}");
                assert!(raw_error <= (r_reg + delta * norm(&sol)) / scale(0.) + 8. * f64::EPSILON);
                assert!(r_reg < 1e-5, "w={w}, r={r_reg}");
                assert!(
                    (r_raw - delta * x[0].abs().max(x[2].abs())).abs() < 1e-5,
                    "w={w}, r={r_raw}"
                );
            }
        }
    }
}
