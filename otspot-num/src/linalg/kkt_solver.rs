//! Common KKT-solver trait abstracting `K · u = rhs` for IPM/IPPMM Newton steps.
//! Implementations expose `factorize` + `solve` (with deadline awareness) and report
//! failures in distinct categories so the dispatcher can fall back from direct to
//! iterative methods on memory pressure or singularity.

use crate::sparse::CscMatrix;
use std::time::Instant;

/// Default per-factorisation memory budget (4 GiB).
/// Controlled via [`KktConfig::max_l_nnz`] by the caller's solver options.
pub const DEFAULT_MEMORY_BUDGET_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// LDL の L 値 1 entry あたりのバイト数。f64 = 8B + row index usize = 8B (上限見積り)。
pub const BYTES_PER_L_ENTRY: usize = 16;

/// Static default memory budget in bytes; used by callers that do not have
/// solver options in scope (e.g. postsolve LSQ refinement).
pub fn memory_budget_bytes() -> usize {
    DEFAULT_MEMORY_BUDGET_BYTES
}

/// Static default max L-factor entries; used by callers without IpmOptions in scope.
pub fn max_l_nnz_from_budget() -> usize {
    DEFAULT_MEMORY_BUDGET_BYTES / BYTES_PER_L_ENTRY
}

/// KKT factorization/MINRES configuration derived from caller-owned options.
///
/// Callers in the IPM path build this from options and pass it down, avoiding
/// env-var reads in production code.
#[derive(Debug, Clone, Copy)]
pub struct KktConfig {
    /// Use TwoFloat DD-LDL (default: `false`).
    pub dd_ldl: bool,
    /// MINRES iterative-refinement rounds (default: 0).
    pub minres_ir: usize,
    /// Max L-factor entries derived from memory budget (default: 4 GiB / 16 B).
    pub max_l_nnz: usize,
}

impl Default for KktConfig {
    fn default() -> Self {
        Self {
            dd_ldl: false,
            minres_ir: MINRES_INEXACT_NEWTON_IR_STEPS,
            max_l_nnz: DEFAULT_MEMORY_BUDGET_BYTES / BYTES_PER_L_ENTRY,
        }
    }
}

/// Failure modes from `KktSolver::solve` / `refactor`.
#[non_exhaustive]
#[derive(Debug)]
pub enum KktError {
    DeadlineExceeded,
    /// Singular or indefinite K; the caller may retry after regularisation.
    SingularOrIndefinite,
    /// Symbolic estimation predicts the factor would exceed the memory budget.
    WouldExceedMemory,
    DidNotConverge,
}

impl std::fmt::Display for KktError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KktError::DeadlineExceeded => write!(f, "KKT solver: deadline exceeded"),
            KktError::SingularOrIndefinite => write!(f, "KKT solver: singular or indefinite"),
            KktError::WouldExceedMemory => write!(f, "KKT solver: would exceed memory budget"),
            KktError::DidNotConverge => write!(f, "KKT solver: did not converge"),
        }
    }
}

impl std::error::Error for KktError {}

/// Solver abstraction for the symmetric saddle-point KKT system `K · u = rhs`.
/// `solve` is `&self` so predictor/corrector can share one factorisation; `refactor`
/// is `&mut self` because it replaces the cached factorisation.
pub trait KktSolver: Send {
    /// 1 つの右辺に対して `K · u = rhs` を解いて `sol` に書き込む。
    ///
    /// `deadline` は反復法のときだけ意味を持つ (直接法は事前因子化済みなので
    /// solve は速い)。実装は反復中に `Instant::now() >= deadline` を確認して
    /// 早期終了することを推奨。
    fn solve(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        deadline: Option<Instant>,
    ) -> Result<(), KktError>;

    /// 行列 K を更新して再因子化する (Newton step ごとに K の値が変わる前提)。
    ///
    /// 直接法: AMD + symbolic + numeric を実行。
    /// 反復法: K の参照を更新し、必要なら前処理を再構築。
    fn refactor(&mut self, k: &CscMatrix, deadline: Option<Instant>) -> Result<(), KktError>;

    /// 行列の次元 (= n + m for KKT 鞍点系)。
    fn dim(&self) -> usize;
}

/// `KktSolver` adapter around `factorize_quasidefinite_with_amd_budget_par`.
/// Constructing with `max_l_nnz = Some(_)` causes `refactor` to return
/// `WouldExceedMemory` when symbolic factorisation exceeds the budget.
pub struct DirectLdl {
    factor: Option<crate::linalg::ldl::LdlFactorizationAmd>,
    n: usize,
    max_l_nnz: Option<usize>,
    par: faer::Par,
}

impl DirectLdl {
    pub fn new(n: usize) -> Self {
        Self {
            factor: None,
            n,
            max_l_nnz: None,
            par: faer::Par::Seq,
        }
    }

    pub fn with_budget(n: usize, max_l_nnz: usize) -> Self {
        Self {
            factor: None,
            n,
            max_l_nnz: Some(max_l_nnz),
            par: faer::Par::Seq,
        }
    }

    /// per-call parallelism を指定する。
    pub fn with_par(mut self, par: faer::Par) -> Self {
        self.par = par;
        self
    }

    pub fn from_matrix(k: &CscMatrix, deadline: Option<Instant>) -> Result<Self, KktError> {
        let mut s = Self::new(k.nrows);
        s.refactor(k, deadline)?;
        Ok(s)
    }

    pub fn l_nnz(&self) -> usize {
        self.factor.as_ref().map_or(0, |f| f.nnz_l())
    }
}

impl KktSolver for DirectLdl {
    fn solve(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        _deadline: Option<Instant>,
    ) -> Result<(), KktError> {
        let factor = self.factor.as_ref().ok_or(KktError::SingularOrIndefinite)?;
        factor.solve(rhs, sol);
        Ok(())
    }

    fn refactor(&mut self, k: &CscMatrix, deadline: Option<Instant>) -> Result<(), KktError> {
        if k.nrows != self.n || k.ncols != self.n {
            return Err(KktError::SingularOrIndefinite);
        }
        match crate::linalg::ldl::factorize_quasidefinite_with_amd_budget_par(
            k,
            deadline,
            self.max_l_nnz,
            self.par,
        ) {
            Ok(f) => {
                self.factor = Some(f);
                Ok(())
            }
            Err(crate::linalg::ldl::LdlError::DeadlineExceeded) => {
                self.factor = None;
                Err(KktError::DeadlineExceeded)
            }
            Err(crate::linalg::ldl::LdlError::SingularOrIndefinite) => {
                self.factor = None;
                Err(KktError::SingularOrIndefinite)
            }
            Err(crate::linalg::ldl::LdlError::WouldExceedBudget { .. }) => {
                self.factor = None;
                Err(KktError::WouldExceedMemory)
            }
        }
    }

    fn dim(&self) -> usize {
        self.n
    }
}

/// [`PreconditionedMinres::solve_with_workspace`] 用の再利用可能な O(n) ワークスペース。
///
/// 内部に [`crate::linalg::minres::MinresWorkspace`]（Lanczos / Givens 用 6 バッファ）と
/// iterative refinement 用の `residual` / `delta` バッファを保持し、同次元以下の連続求解
/// （predictor / corrector / IR ラウンド）でヒープ割当をゼロにする。
/// 各スレッド / worker が独立に所有すれば lock-free で再利用できる。
#[derive(Debug, Default, Clone)]
pub struct PreconditionedMinresWorkspace {
    minres: crate::linalg::minres::MinresWorkspace,
    residual: Vec<f64>,
    delta: Vec<f64>,
}

impl PreconditionedMinresWorkspace {
    /// 空のワークスペースを作成する。
    pub fn new() -> Self {
        Self::default()
    }

    /// 次元 `n` の MINRES 反復および IR ラウンドを再割当なしで扱える容量を確保して作成する。
    pub fn with_capacity(n: usize) -> Self {
        Self {
            minres: crate::linalg::minres::MinresWorkspace::with_capacity(n),
            residual: Vec::with_capacity(n),
            delta: Vec::with_capacity(n),
        }
    }

    /// MINRES 反復バッファのみ容量 `n` を確保する (IR 無効時の不要な確保を避ける内部用)。
    fn with_minres_capacity(n: usize) -> Self {
        Self {
            minres: crate::linalg::minres::MinresWorkspace::with_capacity(n),
            residual: Vec::new(),
            delta: Vec::new(),
        }
    }

    /// MINRES および IR バッファ共通の確保済み最小容量。
    pub fn capacity(&self) -> usize {
        self.minres
            .capacity()
            .min(self.residual.capacity())
            .min(self.delta.capacity())
    }

    /// 内部の MINRES バッファの確保済み最小容量。
    pub fn minres_capacity(&self) -> usize {
        self.minres.capacity()
    }

    /// 全バッファ（MINRES + IR）の長さを `n` に揃える (`n <= capacity()` なら再割当しない)。
    pub fn ensure_size(&mut self, n: usize) {
        self.minres.ensure_size(n);
        self.ensure_ir_size(n);
    }

    fn ensure_ir_size(&mut self, n: usize) {
        self.residual.resize(n, 0.0);
        self.delta.resize(n, 0.0);
    }
}

/// Diagonally-preconditioned MINRES, used as an iterative alternative when an LDL
/// factorisation would exceed the memory budget. `BlockDiag` exploits the saddle-point
/// block structure and is typically much more effective than plain `Jacobi`.
pub struct PreconditionedMinres {
    k: CscMatrix,
    m_inv_diag: Vec<f64>,
    kind: PreconditionerKind,
    max_iter: usize,
    tol: f64,
    /// Iterative-refinement rounds: each round reapplies MINRES to the residual,
    /// driving the effective relative tolerance toward `tol^(ir_steps + 1)`. Default 0.
    ir_steps: usize,
    /// Internal reusable workspace for `&self` `KktSolver::solve` calls.
    /// Uses `try_lock` so sequential predictor/corrector solves reuse buffers with
    /// zero allocation while concurrent `&self` callers never block or deadlock.
    workspace: Box<std::sync::Mutex<PreconditionedMinresWorkspace>>,
}

/// Clamp preconditioner diagonal entries below this to avoid blowing up M^{-1}.
const MIN_DIAG: f64 = 1e-12;

#[derive(Debug, Clone, Copy)]
pub enum PreconditionerKind {
    Jacobi,
    /// Block-diagonal preconditioner for a saddle-point K = [top × top; bottom × bottom].
    BlockDiag {
        n_top: usize,
    },
}

/// Tie the inexact-Newton forcing term η to the user-specified eps so the
/// inner-solve precision tracks the outer tolerance.
pub(crate) const IPM_OUTER_VS_INNER_RATIO: f64 = 0.1;
/// Floor on η — below f64 working precision the MINRES tolerance is meaningless.
pub(crate) const IPM_INEXACT_ETA_FLOOR: f64 = 1e-13;

pub fn inexact_eta_for_eps(eps: f64) -> f64 {
    (eps * IPM_OUTER_VS_INNER_RATIO).max(IPM_INEXACT_ETA_FLOOR)
}

/// Backward-compatible default η (equivalent to `inexact_eta_for_eps(1e-6)`),
/// used by callers (mostly tests) that don't have an eps in hand.
pub(crate) const MINRES_INEXACT_NEWTON_ETA: f64 = 1e-7;

/// Default IR rounds for inexact MINRES. 0 because the auto-Schur path
/// makes the saddle-point conditioning manageable in practice.
pub(crate) const MINRES_INEXACT_NEWTON_IR_STEPS: usize = 0;

/// Default convergence tolerance for non-inexact MINRES constructors.
/// Tighter than `MINRES_INEXACT_NEWTON_ETA` because there is no outer IPM
/// relaxation — the system must be solved accurately each call.
const MINRES_DEFAULT_TOL: f64 = 1e-9;

/// Max iterations = `MINRES_MAX_ITER_MULTIPLIER × n`, giving O(n) budget that
/// scales with problem size.
const MINRES_MAX_ITER_MULTIPLIER: usize = 2;

impl PreconditionedMinres {
    /// Tighten η between outer IPM iterations (Eisenstat-Walker forcing).
    pub fn set_inexact_tol(&mut self, tol: f64) {
        self.tol = tol;
    }

    pub fn new(k: CscMatrix) -> Self {
        let kind = PreconditionerKind::Jacobi;
        let m_inv_diag = compute_inv_diag(&k, kind);
        let n = k.nrows;
        Self {
            k,
            m_inv_diag,
            kind,
            max_iter: MINRES_MAX_ITER_MULTIPLIER * n,
            tol: MINRES_DEFAULT_TOL,
            ir_steps: 0,
            workspace: Box::new(std::sync::Mutex::new(
                PreconditionedMinresWorkspace::with_minres_capacity(n),
            )),
        }
    }

    /// Inexact-Newton variant of the block-diagonal saddle-point preconditioner.
    /// `eta` is the MINRES forcing term η ∈ (0, 1]; `ir` is iterative-refinement rounds.
    pub fn with_block_diag_inexact(k: CscMatrix, n_top: usize, eta: f64, ir: usize) -> Self {
        let kind = PreconditionerKind::BlockDiag { n_top };
        let m_inv_diag = compute_inv_diag(&k, kind);
        let n = k.nrows;
        let ws = if ir > 0 {
            PreconditionedMinresWorkspace::with_capacity(n)
        } else {
            PreconditionedMinresWorkspace::with_minres_capacity(n)
        };
        Self {
            k,
            m_inv_diag,
            kind,
            max_iter: 2 * n,
            tol: eta,
            ir_steps: ir,
            workspace: Box::new(std::sync::Mutex::new(ws)),
        }
    }

    /// Inexact-Newton variant of `new` (Jacobi preconditioner).
    /// `eta` is the MINRES forcing term η ∈ (0, 1]; `ir` is iterative-refinement rounds.
    pub fn new_inexact(k: CscMatrix, eta: f64, ir: usize) -> Self {
        let kind = PreconditionerKind::Jacobi;
        let m_inv_diag = compute_inv_diag(&k, kind);
        let n = k.nrows;
        let ws = if ir > 0 {
            PreconditionedMinresWorkspace::with_capacity(n)
        } else {
            PreconditionedMinresWorkspace::with_minres_capacity(n)
        };
        Self {
            k,
            m_inv_diag,
            kind,
            max_iter: 2 * n,
            tol: eta,
            ir_steps: ir,
            workspace: Box::new(std::sync::Mutex::new(ws)),
        }
    }

    /// 呼び出し元所有の [`PreconditionedMinresWorkspace`] を再利用して `K · sol = rhs` を解く。
    ///
    /// `ws` が十分な容量を持つ場合（IR 有効時は `ws.capacity() >= self.dim()`、
    /// IR 無効時は `ws.minres_capacity() >= self.dim()`）、MINRES 反復および IR ラウンドを
    /// 含め求解全体でヒープ割当を行わない。
    pub fn solve_with_workspace(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        deadline: Option<Instant>,
        ws: &mut PreconditionedMinresWorkspace,
    ) -> Result<(), KktError> {
        sol.fill(0.0);
        let k = &self.k;
        let m_inv = &self.m_inv_diag;
        let n = k.nrows;
        let run_minres =
            |sol: &mut [f64],
             rhs: &[f64],
             minres_ws: &mut crate::linalg::minres::MinresWorkspace| {
                crate::linalg::minres::pminres_with_workspace(
                    |v, y| crate::linalg::minres::matvec_sym_upper(k, v, y),
                    |r, z| {
                        for i in 0..r.len() {
                            z[i] = r[i] * m_inv[i];
                        }
                    },
                    rhs,
                    sol,
                    self.tol,
                    self.max_iter,
                    || deadline.is_some_and(|d| Instant::now() >= d),
                    minres_ws,
                )
            };
        let stats = run_minres(sol, rhs, &mut ws.minres);

        // Iterative refinement: each round reapplies MINRES to `r = rhs − K·sol` so the
        // effective relative residual is driven toward `tol^(ir_steps + 1)`. Bailing on
        // the deadline is safe — IR only adds to `sol`, never replaces the initial solve.
        if self.ir_steps > 0 {
            ws.ensure_ir_size(n);
            let rhs_norm = rhs.iter().fold(0.0_f64, |a, &v| a + v * v).sqrt();
            for _ in 0..self.ir_steps {
                if deadline.is_some_and(|d| Instant::now() >= d) {
                    break;
                }
                // residual = rhs - K·sol
                crate::linalg::minres::matvec_sym_upper(k, sol, &mut ws.residual);
                let mut r_norm_sq = 0.0_f64;
                for i in 0..n {
                    ws.residual[i] = rhs[i] - ws.residual[i];
                    r_norm_sq += ws.residual[i] * ws.residual[i];
                }
                let r_norm = r_norm_sq.sqrt();
                // Saddle-point conditioning amplifies the relative residual, so only
                // bail at the f64 norm floor (1e-14), not at `tol²`.
                if rhs_norm > 0.0 && r_norm <= 1e-14 * rhs_norm {
                    break;
                }
                ws.delta.fill(0.0);
                run_minres(&mut ws.delta, &ws.residual, &mut ws.minres);
                for i in 0..n {
                    sol[i] += ws.delta[i];
                }
            }
        }

        if stats.converged {
            Ok(())
        } else if deadline.is_some_and(|d| Instant::now() >= d) {
            Err(KktError::DeadlineExceeded)
        } else {
            Err(KktError::DidNotConverge)
        }
    }
}

fn compute_inv_diag(k: &CscMatrix, kind: PreconditionerKind) -> Vec<f64> {
    let mut out = Vec::with_capacity(k.nrows);
    compute_inv_diag_into(k, kind, &mut out);
    out
}

fn compute_inv_diag_into(k: &CscMatrix, kind: PreconditionerKind, out: &mut Vec<f64>) {
    match kind {
        PreconditionerKind::Jacobi => compute_jacobi_inv_diag_into(k, out),
        PreconditionerKind::BlockDiag { n_top } => compute_block_diag_inv_into(k, n_top, out),
    }
}

fn compute_jacobi_inv_diag_into(k: &CscMatrix, out: &mut Vec<f64>) {
    let n = k.nrows;
    out.resize(n, 0.0);
    out.fill(MIN_DIAG);
    for j in 0..n {
        for k_idx in k.col_ptr[j]..k.col_ptr[j + 1] {
            if k.row_ind[k_idx] == j {
                let v = k.values[k_idx].abs();
                out[j] = v.max(MIN_DIAG);
                break;
            }
        }
    }
    for d in out.iter_mut() {
        *d = 1.0 / *d;
    }
}

/// Block-diagonal preconditioner for a saddle-point K stored as symmetric upper CSC:
///   M_top[j]    = max(|K[j,j]|, MIN_DIAG)                       for j < n_top
///   M_bottom[i] = Σ_r A[i,r]² / M_top[r] + |K[n_top+i, n_top+i]| for i < n - n_top
/// where A^T entries appear at (row r, col n_top+i) with r < n_top.
fn compute_block_diag_inv_into(k: &CscMatrix, n_top: usize, out: &mut Vec<f64>) {
    let n_total = k.nrows;
    debug_assert!(n_top <= n_total);
    let m_bot = n_total - n_top;

    out.resize(n_total, 0.0);
    out[..n_top].fill(MIN_DIAG);
    for j in 0..n_top {
        for k_idx in k.col_ptr[j]..k.col_ptr[j + 1] {
            if k.row_ind[k_idx] == j {
                out[j] = k.values[k_idx].abs().max(MIN_DIAG);
                break;
            }
        }
    }

    for i in 0..m_bot {
        let col = n_top + i;
        let mut accum = 0.0_f64;
        for k_idx in k.col_ptr[col]..k.col_ptr[col + 1] {
            let r = k.row_ind[k_idx];
            let val = k.values[k_idx];
            if r < n_top {
                accum += (val * val) / out[r];
            } else if r == col {
                accum += val.abs();
            }
        }
        out[col] = 1.0 / accum.max(MIN_DIAG);
    }

    for d in &mut out[..n_top] {
        *d = 1.0 / *d;
    }
}

impl KktSolver for PreconditionedMinres {
    fn solve(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        deadline: Option<Instant>,
    ) -> Result<(), KktError> {
        if let Ok(mut ws) = self.workspace.try_lock() {
            self.solve_with_workspace(rhs, sol, deadline, &mut ws)
        } else {
            let mut ws = if self.ir_steps > 0 {
                PreconditionedMinresWorkspace::with_capacity(self.k.nrows)
            } else {
                PreconditionedMinresWorkspace::with_minres_capacity(self.k.nrows)
            };
            self.solve_with_workspace(rhs, sol, deadline, &mut ws)
        }
    }

    fn refactor(&mut self, k: &CscMatrix, _deadline: Option<Instant>) -> Result<(), KktError> {
        if k.nrows != self.dim() || k.ncols != self.dim() {
            return Err(KktError::SingularOrIndefinite);
        }
        compute_inv_diag_into(k, self.kind, &mut self.m_inv_diag);
        self.k.col_ptr.clear();
        self.k.col_ptr.extend_from_slice(&k.col_ptr);
        self.k.row_ind.clear();
        self.k.row_ind.extend_from_slice(&k.row_ind);
        self.k.values.clear();
        self.k.values.extend_from_slice(&k.values);
        Ok(())
    }

    fn dim(&self) -> usize {
        self.k.nrows
    }
}

/// LDL-compatible factor type with enum-dispatched backends. `Direct` and `DirectDd`
/// hold factorisations (f64 / TwoFloat); `Iterative` keeps K for MINRES.
pub enum KktFactor {
    Direct(crate::linalg::ldl::LdlFactorizationAmd),
    /// TwoFloat (~106-bit) LDL used when f64's `cond × ε` exceeds the requested eps.
    DirectDd(crate::linalg::ldl_dd::LdlFactorizationDdAmd),
    Iterative(PreconditionedMinres),
}

impl KktFactor {
    /// Override the MINRES tolerance (no-op for the direct backends).
    pub fn set_iterative_tol(&mut self, tol: f64) {
        if let KktFactor::Iterative(minres) = self {
            minres.set_inexact_tol(tol);
        }
    }

    /// `K · sol = rhs` solve. Iterative failures are returned instead of
    /// exposing a best-effort MINRES iterate as a valid solution.
    pub fn solve(&self, rhs: &[f64], sol: &mut [f64]) -> Result<(), KktError> {
        self.solve_with_deadline(rhs, sol, None)
    }

    /// `solve` with a deadline that the iterative backend honours.
    ///
    /// Returns [`KktError::DeadlineExceeded`] before dispatch when `deadline`
    /// has already expired, including for Direct/DirectDd backends. Once
    /// dispatched, Direct/DirectDd complete synchronously; MINRES additionally
    /// observes the deadline while iterating and returns an error on timeout or
    /// non-convergence. On a MINRES error, `sol` may contain a partial iterate.
    pub fn solve_with_deadline(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        deadline: Option<Instant>,
    ) -> Result<(), KktError> {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return Err(KktError::DeadlineExceeded);
        }
        match self {
            KktFactor::Direct(ldl) => {
                ldl.solve(rhs, sol);
                Ok(())
            }
            KktFactor::DirectDd(ldl_dd) => {
                ldl_dd.solve(rhs, sol);
                Ok(())
            }
            KktFactor::Iterative(minres) => minres.solve(rhs, sol, deadline),
        }
    }

    /// `solve_with_deadline` using a caller-owned [`PreconditionedMinresWorkspace`]
    /// for the iterative backend (ignored by direct backends).
    pub fn solve_with_deadline_and_workspace(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        deadline: Option<Instant>,
        ws: &mut PreconditionedMinresWorkspace,
    ) -> Result<(), KktError> {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return Err(KktError::DeadlineExceeded);
        }
        match self {
            KktFactor::Direct(ldl) => {
                ldl.solve(rhs, sol);
                Ok(())
            }
            KktFactor::DirectDd(ldl_dd) => {
                ldl_dd.solve(rhs, sol);
                Ok(())
            }
            KktFactor::Iterative(minres) => minres.solve_with_workspace(rhs, sol, deadline, ws),
        }
    }

    pub fn is_iterative(&self) -> bool {
        matches!(self, KktFactor::Iterative(_))
    }
}

/// LDL-compatible factorisation that falls back to MINRES when the LDL factor would
/// exceed the memory budget. Pass `n_top = Some(n)` to enable the saddle-point
/// block-diagonal MINRES preconditioner; `None` selects plain Jacobi.
/// Per-call parallelism is controlled via `par`.
pub fn factorize_kkt_with_cached_perm_par(
    k: &CscMatrix,
    perm: &[usize],
    deadline: Option<Instant>,
    cfg: &KktConfig,
    n_top: Option<usize>,
    par: faer::Par,
) -> Result<KktFactor, KktError> {
    let eta = MINRES_INEXACT_NEWTON_ETA;
    let ir = cfg.minres_ir;
    if cfg.dd_ldl {
        // TwoFloat (~106-bit) LDL for ill-conditioned systems.
        // Run f64 symbolic factorisation first to honour the same memory budget.
        match crate::linalg::ldl::factorize_quasidefinite_with_cached_perm_budget_par(
            k,
            perm,
            deadline,
            Some(cfg.max_l_nnz),
            par,
        ) {
            Ok(_) => {
                match crate::linalg::ldl_dd::factorize_quasidefinite_with_cached_perm_dd(
                    k, perm, deadline,
                ) {
                    Ok(f) => {
                        return Ok(KktFactor::DirectDd(f));
                    }
                    Err(crate::linalg::ldl::LdlError::DeadlineExceeded) => {
                        return Err(KktError::DeadlineExceeded);
                    }
                    Err(crate::linalg::ldl::LdlError::SingularOrIndefinite) => {
                        return Err(KktError::SingularOrIndefinite);
                    }
                    Err(crate::linalg::ldl::LdlError::WouldExceedBudget { .. }) => {
                        // Unreachable for the DD path (no budget check); fall through to MINRES.
                    }
                }
            }
            Err(crate::linalg::ldl::LdlError::WouldExceedBudget { .. }) => {
                // f64-budget exceeded → DD would exceed it too; fall back to MINRES (f64).
            }
            Err(crate::linalg::ldl::LdlError::DeadlineExceeded) => {
                return Err(KktError::DeadlineExceeded);
            }
            Err(crate::linalg::ldl::LdlError::SingularOrIndefinite) => {
                return Err(KktError::SingularOrIndefinite);
            }
        }
        let minres = match n_top {
            Some(n) if n <= k.nrows => {
                PreconditionedMinres::with_block_diag_inexact(k.clone(), n, eta, ir)
            }
            _ => PreconditionedMinres::new_inexact(k.clone(), eta, ir),
        };
        return Ok(KktFactor::Iterative(minres));
    }

    match crate::linalg::ldl::factorize_quasidefinite_with_cached_perm_budget_par(
        k,
        perm,
        deadline,
        Some(cfg.max_l_nnz),
        par,
    ) {
        Ok(f) => Ok(KktFactor::Direct(f)),
        Err(crate::linalg::ldl::LdlError::WouldExceedBudget { .. }) => {
            let minres = match n_top {
                Some(n) if n <= k.nrows => {
                    PreconditionedMinres::with_block_diag_inexact(k.clone(), n, eta, ir)
                }
                _ => PreconditionedMinres::new_inexact(k.clone(), eta, ir),
            };
            Ok(KktFactor::Iterative(minres))
        }
        Err(crate::linalg::ldl::LdlError::DeadlineExceeded) => Err(KktError::DeadlineExceeded),
        Err(crate::linalg::ldl::LdlError::SingularOrIndefinite) => {
            Err(KktError::SingularOrIndefinite)
        }
    }
}

/// Pre-permuted fast path with full control (par + cached symbolic).
/// MINRES fallback uses `unpermuted_k` since MINRES operates on the original ordering.
pub fn factorize_kkt_pre_permuted_cached_par(
    pre_permuted_k: &CscMatrix,
    unpermuted_k: &CscMatrix,
    perm: &[usize],
    deadline: Option<Instant>,
    cfg: &KktConfig,
    n_top: Option<usize>,
    cached_symbolic: Option<
        std::sync::Arc<faer::sparse::linalg::cholesky::SymbolicCholesky<usize>>,
    >,
    par: faer::Par,
) -> Result<KktFactor, KktError> {
    pre_permuted_factor(
        pre_permuted_k,
        unpermuted_k,
        perm,
        deadline,
        cfg,
        n_top,
        cached_symbolic,
        par,
        None,
    )
}

/// Reserve f64 numeric LDL values, signs, factor scratch and the retained permutation
/// against the shared context. A denied attempt falls back to MINRES.
/// Symbolic analysis, solve workspace, DD and MINRES allocations are outside this ledger.
/// Cancellation and deadline expiry both return [`KktError::DeadlineExceeded`].
pub fn factorize_kkt_pre_permuted_cached_par_with_context(
    pre_permuted_k: &CscMatrix,
    unpermuted_k: &CscMatrix,
    perm: &[usize],
    deadline: Option<Instant>,
    cfg: &KktConfig,
    n_top: Option<usize>,
    cached_symbolic: Option<
        std::sync::Arc<faer::sparse::linalg::cholesky::SymbolicCholesky<usize>>,
    >,
    par: faer::Par,
    ctx: &crate::SolveContext,
) -> Result<KktFactor, KktError> {
    pre_permuted_factor(
        pre_permuted_k,
        unpermuted_k,
        perm,
        deadline,
        cfg,
        n_top,
        cached_symbolic,
        par,
        Some(ctx),
    )
}

fn pre_permuted_factor(
    pre_permuted_k: &CscMatrix,
    unpermuted_k: &CscMatrix,
    perm: &[usize],
    deadline: Option<Instant>,
    cfg: &KktConfig,
    n_top: Option<usize>,
    cached_symbolic: Option<
        std::sync::Arc<faer::sparse::linalg::cholesky::SymbolicCholesky<usize>>,
    >,
    par: faer::Par,
    ctx: Option<&crate::SolveContext>,
) -> Result<KktFactor, KktError> {
    let check = || {
        crate::linalg::ldl::check_ldl_stop(deadline, ctx).map_err(|_| KktError::DeadlineExceeded)
    };
    check()?;
    // The DD LDL path doesn't accept a pre-permuted matrix; fall back to the standard route.
    if cfg.dd_ldl {
        let result =
            factorize_kkt_with_cached_perm_par(unpermuted_k, perm, deadline, cfg, n_top, par);
        check()?;
        return result;
    }
    let eta = MINRES_INEXACT_NEWTON_ETA;
    let ir = cfg.minres_ir;
    let result = crate::linalg::ldl::pre_permuted_attempt(
        pre_permuted_k,
        perm,
        deadline,
        Some(cfg.max_l_nnz),
        cached_symbolic,
        par,
        ctx,
    );
    check()?;
    match result {
        Ok(Some(f)) => Ok(KktFactor::Direct(f)),
        Ok(None) | Err(crate::linalg::ldl::LdlError::WouldExceedBudget { .. }) => {
            let minres = match n_top {
                Some(n) if n <= unpermuted_k.nrows => {
                    PreconditionedMinres::with_block_diag_inexact(unpermuted_k.clone(), n, eta, ir)
                }
                _ => PreconditionedMinres::new_inexact(unpermuted_k.clone(), eta, ir),
            };
            check()?;
            Ok(KktFactor::Iterative(minres))
        }
        Err(crate::linalg::ldl::LdlError::DeadlineExceeded) => Err(KktError::DeadlineExceeded),
        Err(crate::linalg::ldl::LdlError::SingularOrIndefinite) => {
            Err(KktError::SingularOrIndefinite)
        }
    }
}

impl KktFactor {
    /// Shared SymbolicCholesky for the Direct backend (None for Iterative / DirectDd).
    pub fn symbolic_arc(
        &self,
    ) -> Option<std::sync::Arc<faer::sparse::linalg::cholesky::SymbolicCholesky<usize>>> {
        match self {
            KktFactor::Direct(f) => Some(f.symbolic_arc()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KktBackend {
    Direct,
    Iterative,
}

/// Try the direct LDL backend first; once it reports `WouldExceedMemory`, switch
/// permanently to MINRES. Numerical / deadline failures still propagate up. The decision
/// is driven by measured `L_nnz` vs the configured memory budget rather than any
/// problem-size heuristic.
pub struct AutoKktSolver {
    n: usize,
    /// Cleared once `WouldExceedMemory` is observed so subsequent calls skip direct.
    direct: Option<DirectLdl>,
    /// Lazily constructed; only built once we need MINRES.
    iterative: Option<PreconditionedMinres>,
    last_used: Option<KktBackend>,
}

impl AutoKktSolver {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            direct: Some(DirectLdl::with_budget(
                n,
                DEFAULT_MEMORY_BUDGET_BYTES / BYTES_PER_L_ENTRY,
            )),
            iterative: None,
            last_used: None,
        }
    }

    pub fn with_budget(n: usize, max_l_nnz: usize) -> Self {
        Self {
            n,
            direct: Some(DirectLdl::with_budget(n, max_l_nnz)),
            iterative: None,
            last_used: None,
        }
    }

    pub fn last_backend(&self) -> Option<KktBackend> {
        self.last_used
    }
}

impl KktSolver for AutoKktSolver {
    fn solve(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        deadline: Option<Instant>,
    ) -> Result<(), KktError> {
        match self.last_used {
            Some(KktBackend::Direct) => self
                .direct
                .as_ref()
                .ok_or(KktError::SingularOrIndefinite)?
                .solve(rhs, sol, deadline),
            Some(KktBackend::Iterative) => self
                .iterative
                .as_ref()
                .ok_or(KktError::SingularOrIndefinite)?
                .solve(rhs, sol, deadline),
            None => Err(KktError::SingularOrIndefinite),
        }
    }

    fn refactor(&mut self, k: &CscMatrix, deadline: Option<Instant>) -> Result<(), KktError> {
        if k.nrows != self.n || k.ncols != self.n {
            return Err(KktError::SingularOrIndefinite);
        }

        if let Some(direct) = self.direct.as_mut() {
            match direct.refactor(k, deadline) {
                Ok(()) => {
                    self.last_used = Some(KktBackend::Direct);
                    return Ok(());
                }
                Err(KktError::WouldExceedMemory) => {
                    // Disable the direct backend permanently once budget is exceeded.
                    self.direct = None;
                }
                Err(e) => return Err(e),
            }
        }

        if let Some(it) = self.iterative.as_mut() {
            it.refactor(k, deadline)?;
        } else {
            self.iterative = Some(PreconditionedMinres::new(k.clone()));
        }
        self.last_used = Some(KktBackend::Iterative);
        Ok(())
    }

    fn dim(&self) -> usize {
        self.n
    }
}

#[cfg(test)]
#[allow(clippy::print_stdout, clippy::print_stderr)]
mod tests {
    use super::*;
    use crate::sparse::CscMatrix;

    /// DirectLdl: 単純な 2x2 quasidefinite で因子化 + solve が動くこと
    #[test]
    fn directldl_2x2_solve_matches_hand_calc() {
        // K = [ 2  1 ]
        //     [ 1 -1 ]   (quasidefinite: top SPD, bottom -SPD)
        // 上三角 CSC: (0,0)=2, (0,1)=1, (1,1)=-1
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[2.0, 1.0, -1.0], 2, 2).unwrap();
        let solver = DirectLdl::from_matrix(&k, None).expect("factorize");
        // K · u = [3, 0]^T → 解析解 u = K^{-1} [3, 0]^T
        // det(K) = 2*(-1) - 1*1 = -3
        // K^{-1} = (1/-3) * [-1 -1; -1 2] = [1/3 1/3; 1/3 -2/3]
        // u = [1, 1]^T (行 1: 1/3*3 + 1/3*0 = 1; 行 2: 1/3*3 + (-2/3)*0 = 1)
        let mut sol = vec![0.0; 2];
        solver.solve(&[3.0, 0.0], &mut sol, None).expect("solve");
        assert!((sol[0] - 1.0).abs() < 1e-10, "u[0]≈1, got {}", sol[0]);
        assert!((sol[1] - 1.0).abs() < 1e-10, "u[1]≈1, got {}", sol[1]);
        assert_eq!(solver.dim(), 2);
        assert!(solver.l_nnz() > 0, "L should have nonzeros after factorize");
    }

    /// DirectLdl: refactor で別の K に切替えて再 solve できること
    #[test]
    fn directldl_refactor_changes_k() {
        let k1 = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, -1.0], 2, 2).unwrap();
        let k2 = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[4.0, -2.0], 2, 2).unwrap();
        let mut solver = DirectLdl::from_matrix(&k1, None).expect("factorize 1");
        let mut sol = vec![0.0; 2];

        // K1 · u = [2, -1]^T → u = [1, 1]^T
        solver.solve(&[2.0, -1.0], &mut sol, None).expect("solve 1");
        assert!((sol[0] - 1.0).abs() < 1e-10);
        assert!((sol[1] - 1.0).abs() < 1e-10);

        solver.refactor(&k2, None).expect("refactor");
        // K2 · u = [4, -2]^T → u = [1, 1]^T (K2 = 2 * K1)
        solver.solve(&[4.0, -2.0], &mut sol, None).expect("solve 2");
        assert!((sol[0] - 1.0).abs() < 1e-10);
        assert!((sol[1] - 1.0).abs() < 1e-10);
    }

    /// DirectLdl: 過去に経過した deadline を渡すと DeadlineExceeded を返すこと
    #[test]
    fn directldl_past_deadline_returns_deadline_exceeded() {
        let k = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, -1.0], 2, 2).unwrap();
        let past = Instant::now() - std::time::Duration::from_secs(1);
        let result = DirectLdl::from_matrix(&k, Some(past));
        assert!(
            matches!(result, Err(KktError::DeadlineExceeded)),
            "past deadline should yield DeadlineExceeded, got {:?}",
            result.err()
        );
    }

    /// DirectLdl: 次元不整合の K を渡すと Err
    #[test]
    fn directldl_dim_mismatch_returns_err() {
        let k = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, -1.0], 2, 2).unwrap();
        let mut solver = DirectLdl::new(3); // 3x3 を期待しているが渡される K は 2x2
        let result = solver.refactor(&k, None);
        assert!(result.is_err(), "dim mismatch should yield Err");
    }

    /// memory budget を持つ DirectLdl: 巨大 L_nnz を要求する K で WouldExceedMemory を返す
    #[test]
    fn directldl_with_tight_budget_returns_would_exceed_memory() {
        // 5x5 quasidefinite (上3 SPD, 下2 -SPD)
        // K = diag(1,1,1,-1,-1) + 少しの off-diag で fill-in
        let k = CscMatrix::from_triplets(
            &[0, 0, 1, 0, 1, 2, 3, 3, 4],
            &[0, 1, 1, 2, 2, 2, 3, 4, 4],
            &[1.0, 0.1, 1.0, 0.1, 0.1, 1.0, -1.0, 0.1, -1.0],
            5,
            5,
        )
        .unwrap();
        // budget = 1 entry のみ → 必ず超過
        let mut solver = DirectLdl::with_budget(5, 1);
        let result = solver.refactor(&k, None);
        assert!(
            matches!(result, Err(KktError::WouldExceedMemory)),
            "tight budget (1 entry) should trigger WouldExceedMemory, got {:?}",
            result.err()
        );
    }

    /// memory budget が None (= 既定の現行互換モード) では budget 超過を起こさない
    #[test]
    fn directldl_without_budget_is_unconstrained() {
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[2.0, 1.0, -1.0], 2, 2).unwrap();
        let mut solver = DirectLdl::new(2); // budget なし
        solver
            .refactor(&k, None)
            .expect("no-budget refactor should always succeed for valid K");
    }

    /// memory_budget_bytes() は常に DEFAULT_MEMORY_BUDGET_BYTES を返す
    #[test]
    fn memory_budget_returns_static_default() {
        let budget = memory_budget_bytes();
        assert_eq!(
            budget, DEFAULT_MEMORY_BUDGET_BYTES,
            "must equal 4 GiB default"
        );
    }

    /// max_l_nnz_from_budget は budget をバイト→entry 数に変換する
    #[test]
    fn max_l_nnz_from_budget_conversion() {
        let l = max_l_nnz_from_budget();
        assert_eq!(l, DEFAULT_MEMORY_BUDGET_BYTES / BYTES_PER_L_ENTRY);
    }

    /// trait object として `Box<dyn KktSolver>` 経由で動くこと
    /// (将来 dispatcher が DirectLdl と MINRES を同じ Box に詰めるため)
    #[test]
    fn kkt_solver_works_as_trait_object() {
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[2.0, 1.0, -1.0], 2, 2).unwrap();
        let solver: Box<dyn KktSolver> =
            Box::new(DirectLdl::from_matrix(&k, None).expect("factorize"));
        let mut sol = vec![0.0; 2];
        solver
            .solve(&[3.0, 0.0], &mut sol, None)
            .expect("solve via trait");
        assert!((sol[0] - 1.0).abs() < 1e-10);
        assert!((sol[1] - 1.0).abs() < 1e-10);
    }

    /// PreconditionedMinres: 対称不定値 2x2 で正解を返す
    #[test]
    fn minres_kkt_2x2_indefinite() {
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[2.0, 1.0, -1.0], 2, 2).unwrap();
        let solver = PreconditionedMinres::new(k);
        let mut sol = vec![0.0; 2];
        solver
            .solve(&[3.0, 0.0], &mut sol, None)
            .expect("MINRES solve");
        assert!((sol[0] - 1.0).abs() < 1e-7);
        assert!((sol[1] - 1.0).abs() < 1e-7);
        assert_eq!(solver.dim(), 2);
    }

    /// PreconditionedMinres: 5x5 quasidef、DirectLdl と数値一致
    #[test]
    fn minres_kkt_5x5_matches_direct_ldl() {
        let entries = [
            (0, 0, 4.0),
            (0, 1, 0.5),
            (1, 1, 4.0),
            (1, 2, 0.5),
            (2, 2, 4.0),
            (0, 3, 0.3),
            (3, 3, -2.0),
            (3, 4, 0.4),
            (4, 4, -2.0),
        ];
        let rows: Vec<usize> = entries.iter().map(|(r, _, _)| *r).collect();
        let cols: Vec<usize> = entries.iter().map(|(_, c, _)| *c).collect();
        let vals: Vec<f64> = entries.iter().map(|(_, _, v)| *v).collect();
        let k = CscMatrix::from_triplets(&rows, &cols, &vals, 5, 5).unwrap();
        let b = vec![1.0, 2.0, -1.0, 0.5, -0.5];

        let mut x_ldl = vec![0.0; 5];
        let ldl_solver = DirectLdl::from_matrix(&k, None).unwrap();
        ldl_solver.solve(&b, &mut x_ldl, None).unwrap();

        let mut x_minres = vec![0.0; 5];
        let minres_solver = PreconditionedMinres::new(k);
        minres_solver
            .solve(&b, &mut x_minres, None)
            .expect("MINRES solve");

        for i in 0..5 {
            assert!(
                (x_ldl[i] - x_minres[i]).abs() < 1e-6,
                "x[{}]: LDL={}, MINRES={}",
                i,
                x_ldl[i],
                x_minres[i]
            );
        }
    }

    /// PreconditionedMinres: refactor で K を更新できる
    #[test]
    fn minres_kkt_refactor() {
        let k1 = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, -1.0], 2, 2).unwrap();
        let k2 = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[4.0, -2.0], 2, 2).unwrap();
        let mut solver = PreconditionedMinres::new(k1);
        let mut sol = vec![0.0; 2];

        solver.solve(&[2.0, -1.0], &mut sol, None).unwrap();
        assert!((sol[0] - 1.0).abs() < 1e-7);
        assert!((sol[1] - 1.0).abs() < 1e-7);

        solver.refactor(&k2, None).expect("refactor");
        solver.solve(&[4.0, -2.0], &mut sol, None).unwrap();
        assert!((sol[0] - 1.0).abs() < 1e-7);
        assert!((sol[1] - 1.0).abs() < 1e-7);
    }

    /// PreconditionedMinres: 過去 deadline で DeadlineExceeded
    #[test]
    fn minres_kkt_past_deadline() {
        let k = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, -1.0], 2, 2).unwrap();
        let solver = PreconditionedMinres::new(k);
        let mut sol = vec![0.0; 2];
        let past = Instant::now() - std::time::Duration::from_secs(1);
        let result = solver.solve(&[1.0, 1.0], &mut sol, Some(past));
        assert!(
            matches!(result, Err(KktError::DeadlineExceeded)),
            "past deadline should yield DeadlineExceeded, got {:?}",
            result.err()
        );
    }

    /// PreconditionedMinres: trait object として動く (DirectLdl と同じ box に詰められる)
    #[test]
    fn minres_kkt_works_as_trait_object() {
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[2.0, 1.0, -1.0], 2, 2).unwrap();
        let solver: Box<dyn KktSolver> = Box::new(PreconditionedMinres::new(k));
        let mut sol = vec![0.0; 2];
        solver
            .solve(&[3.0, 0.0], &mut sol, None)
            .expect("solve via trait");
        assert!((sol[0] - 1.0).abs() < 1e-7);
        assert!((sol[1] - 1.0).abs() < 1e-7);
    }

    /// AutoKktSolver: budget 十分なら direct を選ぶ
    #[test]
    fn auto_uses_direct_when_budget_sufficient() {
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[2.0, 1.0, -1.0], 2, 2).unwrap();
        // budget 10000 entries (2x2 では絶対に超過しない)
        let mut solver = AutoKktSolver::with_budget(2, 10000);
        solver.refactor(&k, None).expect("refactor");
        assert_eq!(solver.last_backend(), Some(KktBackend::Direct));

        let mut sol = vec![0.0; 2];
        solver.solve(&[3.0, 0.0], &mut sol, None).expect("solve");
        assert!((sol[0] - 1.0).abs() < 1e-9);
        assert!((sol[1] - 1.0).abs() < 1e-9);
    }

    /// AutoKktSolver: budget 不足なら iterative にフォールバック
    #[test]
    fn auto_falls_back_to_iterative_when_budget_exceeded() {
        let k = CscMatrix::from_triplets(
            &[0, 0, 1, 1, 2, 2, 3, 3, 4],
            &[0, 1, 1, 2, 2, 3, 3, 4, 4],
            &[4.0, 0.5, 4.0, 0.5, 4.0, 0.3, -2.0, 0.4, -2.0],
            5,
            5,
        )
        .unwrap();
        // budget 1 entry → 必ず超過 → iterative にフォールバック
        let mut solver = AutoKktSolver::with_budget(5, 1);
        solver.refactor(&k, None).expect("refactor (iterative)");
        assert_eq!(solver.last_backend(), Some(KktBackend::Iterative));

        let b = vec![1.0, 2.0, -1.0, 0.5, -0.5];
        let mut sol = vec![0.0; 5];
        solver.solve(&b, &mut sol, None).expect("solve");
        // LDL 解と比較
        let factor = crate::linalg::ldl::factorize_quasidefinite_with_amd(&k, None).unwrap();
        let mut sol_ldl = vec![0.0; 5];
        factor.solve(&b, &mut sol_ldl);
        for i in 0..5 {
            assert!(
                (sol[i] - sol_ldl[i]).abs() < 1e-6,
                "auto[{}]={} vs ldl[{}]={}",
                i,
                sol[i],
                i,
                sol_ldl[i]
            );
        }
    }

    /// AutoKktSolver: 一度 budget 超過したら以降の refactor も iterative を維持
    #[test]
    fn auto_remembers_iterative_after_first_overflow() {
        let k1 = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, -1.0], 2, 2).unwrap();
        let k2 = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[4.0, -2.0], 2, 2).unwrap();
        let mut solver = AutoKktSolver::with_budget(2, 1); // 必ず超過
        solver.refactor(&k1, None).unwrap();
        assert_eq!(solver.last_backend(), Some(KktBackend::Iterative));
        solver.refactor(&k2, None).unwrap();
        assert_eq!(
            solver.last_backend(),
            Some(KktBackend::Iterative),
            "should stay iterative after first overflow"
        );
    }

    /// factorize_kkt_with_cached_perm_par: budget 十分なら Direct を返す
    #[test]
    fn factorize_kkt_chooses_direct_when_budget_sufficient() {
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[2.0, 1.0, -1.0], 2, 2).unwrap();
        let perm = crate::linalg::amd::amd_with_deadline(2, &k.col_ptr, &k.row_ind, None);
        let cfg = KktConfig {
            max_l_nnz: 1000,
            ..Default::default()
        };
        let factor =
            factorize_kkt_with_cached_perm_par(&k, &perm, None, &cfg, None, faer::Par::Seq)
                .expect("factor should succeed");
        assert!(matches!(factor, KktFactor::Direct(_)));
        assert!(!factor.is_iterative());

        let mut sol = vec![0.0; 2];
        factor.solve(&[3.0, 0.0], &mut sol).unwrap();
        assert!((sol[0] - 1.0).abs() < 1e-9);
        assert!((sol[1] - 1.0).abs() < 1e-9);
    }

    /// factorize_kkt_with_cached_perm_par: budget 不足なら Iterative を返す
    #[test]
    fn factorize_kkt_chooses_iterative_when_budget_exceeded() {
        let k = CscMatrix::from_triplets(
            &[0, 0, 1, 1, 2],
            &[0, 1, 1, 2, 2],
            &[4.0, 0.5, 4.0, 0.5, -2.0],
            3,
            3,
        )
        .unwrap();
        let perm = crate::linalg::amd::amd_with_deadline(3, &k.col_ptr, &k.row_ind, None);
        let cfg = KktConfig {
            max_l_nnz: 1,
            ..Default::default()
        };
        let factor =
            factorize_kkt_with_cached_perm_par(&k, &perm, None, &cfg, None, faer::Par::Seq)
                .expect("factor should succeed (fallback)");
        assert!(matches!(factor, KktFactor::Iterative(_)));
        assert!(factor.is_iterative());

        let b = vec![1.0, 2.0, -1.0];
        let mut sol = vec![0.0; 3];
        factor.solve(&b, &mut sol).unwrap();
        // LDL 直接で解いた解と比較。dispatcher は inexact Newton tol η=0.1 を使うため
        // 厳密一致はしない。η * ||b|| の許容で確認。
        let factor_ldl = crate::linalg::ldl::factorize_quasidefinite_with_amd(&k, None).unwrap();
        let mut sol_ldl = vec![0.0; 3];
        factor_ldl.solve(&b, &mut sol_ldl);
        let b_inf = b.iter().map(|v: &f64| v.abs()).fold(0.0_f64, f64::max);
        let tol = MINRES_INEXACT_NEWTON_ETA * b_inf;
        for i in 0..3 {
            assert!(
                (sol[i] - sol_ldl[i]).abs() < tol.max(1e-6),
                "MINRES[{}]={} vs LDL[{}]={} (tol={})",
                i,
                sol[i],
                i,
                sol_ldl[i],
                tol
            );
        }
    }

    /// MINRES IR が機能しているか単体で検証する。
    ///
    /// η = 0.1 (relative tol) で 1 回 solve した時の relative residual が
    /// 1 IR ラウンドあたり η 倍 (= 10x reduction) するか測定する。
    /// 理論: ||r_k+1|| ≤ η × ||r_k|| (Wilkinson 1965)。
    /// もし IR で reduction が出ていなければバグ。
    #[test]
    fn minres_ir_actually_reduces_residual() {
        // 中サイズ ill-conditioned saddle (n=20 + m=10)。Q diagonal、A 密。
        let n = 20usize;
        let m = 10usize;
        let dim = n + m;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        // Upper triangle of K = [diag(Q+ρ),  A^T;  A, -diag(σ+δ)]
        // Q diag values vary (ill-cond):
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            vals.push(1.0 + 1e-3 * (i as f64).sqrt());
        }
        // A^T entries (col = n..n+m, row < n)
        for k in 0..m {
            for j in 0..n {
                let v = ((k * 7 + j * 13) % 17) as f64 / 17.0 - 0.5;
                if v.abs() > 0.1 {
                    rows.push(j);
                    cols.push(n + k);
                    vals.push(v);
                }
            }
        }
        // -S diag
        for i in 0..m {
            rows.push(n + i);
            cols.push(n + i);
            vals.push(-1e-6 * (1.0 + i as f64));
        }
        let k = CscMatrix::from_triplets(&rows, &cols, &vals, dim, dim).unwrap();

        let rhs: Vec<f64> = (0..dim).map(|i| ((i * 11) % 7) as f64 - 3.0).collect();
        let rhs_norm = rhs.iter().fold(0.0_f64, |a, &v| a + v * v).sqrt();

        // η = 0.1 で IR=0 (基準)
        let solver_no_ir = PreconditionedMinres::with_block_diag_inexact(k.clone(), n, 0.1, 0);
        let mut sol_no_ir = vec![0.0_f64; dim];
        let _ = solver_no_ir.solve(&rhs, &mut sol_no_ir, None);
        let mut residual_no_ir = vec![0.0_f64; dim];
        crate::linalg::minres::matvec_sym_upper(&k, &sol_no_ir, &mut residual_no_ir);
        let r_no_ir: f64 = (0..dim)
            .map(|i| (rhs[i] - residual_no_ir[i]).powi(2))
            .sum::<f64>()
            .sqrt();
        let rel_no_ir = r_no_ir / rhs_norm;

        // η = 0.1 で IR=2 (理論上 η^3 = 1e-3 まで)
        let solver_ir2 = PreconditionedMinres::with_block_diag_inexact(k.clone(), n, 0.1, 2);
        let mut sol_ir2 = vec![0.0_f64; dim];
        let _ = solver_ir2.solve(&rhs, &mut sol_ir2, None);
        let mut residual_ir2 = vec![0.0_f64; dim];
        crate::linalg::minres::matvec_sym_upper(&k, &sol_ir2, &mut residual_ir2);
        let r_ir2: f64 = (0..dim)
            .map(|i| (rhs[i] - residual_ir2[i]).powi(2))
            .sum::<f64>()
            .sqrt();
        let rel_ir2 = r_ir2 / rhs_norm;

        eprintln!(
            "MINRES IR check: n={} dim={} ||rhs||={:.3e} no_ir_rel={:.3e} ir2_rel={:.3e} ratio={:.3e}",
            n, dim, rhs_norm, rel_no_ir, rel_ir2, rel_ir2 / rel_no_ir.max(1e-300)
        );

        // IR=2 は IR=0 より少なくとも 5x reduce すべき (理論 η^2 = 100x、控えめ)
        assert!(
            rel_ir2 < rel_no_ir / 5.0,
            "MINRES IR is not reducing residual: no_ir={:.3e} ir2={:.3e} (ratio {:.2e}, expected < 0.2)",
            rel_no_ir, rel_ir2, rel_ir2 / rel_no_ir.max(1e-300)
        );
    }

    /// AutoKktSolver: trait object として動く (IPM 配線で使う形)
    #[test]
    fn auto_works_as_trait_object() {
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[2.0, 1.0, -1.0], 2, 2).unwrap();
        let mut solver: Box<dyn KktSolver> = Box::new(AutoKktSolver::new(2));
        solver.refactor(&k, None).unwrap();
        let mut sol = vec![0.0; 2];
        solver.solve(&[3.0, 0.0], &mut sol, None).unwrap();
        assert!((sol[0] - 1.0).abs() < 1e-9);
        assert!((sol[1] - 1.0).abs() < 1e-9);
    }

    /// dd_ldl=true returns DirectDd on a well-conditioned system.
    #[test]
    fn factorize_kkt_dd_ldl_true_returns_direct_dd() {
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[2.0, 1.0, -1.0], 2, 2).unwrap();
        let perm = crate::linalg::amd::amd_with_deadline(2, &k.col_ptr, &k.row_ind, None);
        let cfg = KktConfig {
            dd_ldl: true,
            max_l_nnz: 1_000_000,
            ..Default::default()
        };
        let factor =
            factorize_kkt_with_cached_perm_par(&k, &perm, None, &cfg, None, faer::Par::Seq)
                .expect("DD-LDL factor should succeed");
        assert!(
            matches!(factor, KktFactor::DirectDd(_)),
            "expected DirectDd with dd_ldl=true"
        );
        let mut sol = vec![0.0; 2];
        factor.solve(&[3.0, 0.0], &mut sol).unwrap();
        assert!((sol[0] - 1.0).abs() < 1e-9, "sol[0]={}", sol[0]);
        assert!((sol[1] - 1.0).abs() < 1e-9, "sol[1]={}", sol[1]);
    }

    /// dd_ldl=false (default) returns Direct on a well-conditioned system.
    #[test]
    fn factorize_kkt_dd_ldl_false_returns_direct() {
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[2.0, 1.0, -1.0], 2, 2).unwrap();
        let perm = crate::linalg::amd::amd_with_deadline(2, &k.col_ptr, &k.row_ind, None);
        let cfg = KktConfig::default();
        assert!(!cfg.dd_ldl);
        let factor =
            factorize_kkt_with_cached_perm_par(&k, &perm, None, &cfg, None, faer::Par::Seq)
                .expect("f64 LDL factor should succeed");
        assert!(
            matches!(factor, KktFactor::Direct(_)),
            "expected Direct with dd_ldl=false"
        );
    }

    /// Sentinel (P2-A): KktFactor::Iterative::solve_with_deadline propagates Err on MINRES failure.
    ///
    /// A past deadline forces MINRES to check stop immediately → DidNotConverge/DeadlineExceeded.
    ///
    /// No-op proof: reverting `solve_with_deadline` to return `()` (the old `let _ = ...` form)
    /// makes this assert fail because the function always returns Ok(()) regardless of MINRES outcome.
    #[test]
    fn minres_kkt_factor_solve_with_deadline_err_propagates() {
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[2.0, 1.0, -1.0], 2, 2).unwrap();
        let factor = KktFactor::Iterative(PreconditionedMinres::new(k));
        let rhs = vec![1.0, 0.0];
        let mut sol = vec![0.0; 2];
        let past = std::time::Instant::now() - std::time::Duration::from_secs(1);
        let result = factor.solve_with_deadline(&rhs, &mut sol, Some(past));
        assert!(
            result.is_err(),
            "MINRES failure must surface as Err; no-op `let _ =` would hide it and return Ok(())"
        );
    }

    /// Sentinel: the convenience solve API must not hide an iterative failure.
    #[test]
    fn minres_kkt_factor_solve_err_propagates() {
        let k = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1.0, 1.0], 2, 2).unwrap();
        let mut minres = PreconditionedMinres::new(k);
        minres.max_iter = 0;
        let factor = KktFactor::Iterative(minres);
        let rhs = vec![1.0, 0.0];
        let mut sol = vec![0.0; 2];
        assert!(
            factor.solve(&rhs, &mut sol).is_err(),
            "non-converged MINRES solve must not expose a partial iterate as success"
        );
    }

    /// PreconditionedMinresWorkspace 再利用: solve_with_workspace が solve と bit-for-bit 一致し、
    /// BlockDiag + IR や複数 RHS で容量を維持したまま再利用できる。
    #[test]
    fn minres_kkt_solve_with_workspace_matches_solve() {
        let entries = [
            (0, 0, 4.0),
            (0, 1, 0.5),
            (1, 1, 4.0),
            (1, 2, 0.5),
            (2, 2, 4.0),
            (0, 3, 0.3),
            (3, 3, -2.0),
            (3, 4, 0.4),
            (4, 4, -2.0),
        ];
        let rows: Vec<usize> = entries.iter().map(|(r, _, _)| *r).collect();
        let cols: Vec<usize> = entries.iter().map(|(_, c, _)| *c).collect();
        let vals: Vec<f64> = entries.iter().map(|(_, _, v)| *v).collect();
        let k = CscMatrix::from_triplets(&rows, &cols, &vals, 5, 5).unwrap();

        let solver = PreconditionedMinres::with_block_diag_inexact(k, 3, 1e-4, 2);
        let mut ws = PreconditionedMinresWorkspace::with_capacity(5);
        let cap_before = ws.capacity();
        assert!(cap_before >= 5);

        for rhs in [
            [1.0, 2.0, -1.0, 0.5, -0.5],
            [-0.7, 0.3, 1.5, -2.0, 0.25],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ] {
            let mut sol_default = vec![0.0; 5];
            let mut sol_ws = vec![0.0; 5];
            solver.solve(&rhs, &mut sol_default, None).unwrap();
            solver
                .solve_with_workspace(&rhs, &mut sol_ws, None, &mut ws)
                .unwrap();
            for i in 0..5 {
                assert_eq!(
                    sol_default[i].to_bits(),
                    sol_ws[i].to_bits(),
                    "bit mismatch at i={i}: default={} ws={}",
                    sol_default[i],
                    sol_ws[i]
                );
            }
        }
        assert_eq!(ws.capacity(), cap_before);
    }

    /// PreconditionedMinres::refactor が Jacobi / BlockDiag 両方で m_inv_diag と K の
    /// バッファを再利用し、新規構築した solver と bit-for-bit 一致する。
    #[test]
    fn minres_kkt_refactor_reuses_buffers() {
        let k1 = CscMatrix::from_triplets(
            &[0, 0, 1, 1, 2],
            &[0, 1, 1, 2, 2],
            &[4.0, 0.5, 3.0, 0.4, -2.0],
            3,
            3,
        )
        .unwrap();
        let k2 = CscMatrix::from_triplets(
            &[0, 0, 1, 1, 2],
            &[0, 1, 1, 2, 2],
            &[6.0, 0.25, 5.0, 0.8, -3.5],
            3,
            3,
        )
        .unwrap();

        let mut solver = PreconditionedMinres::with_block_diag_inexact(k1, 2, 1e-10, 1);
        let diag_ptr = solver.m_inv_diag.as_ptr();
        let val_ptr = solver.k.values.as_ptr();
        solver.refactor(&k2, None).expect("refactor should succeed");
        assert_eq!(
            solver.m_inv_diag.as_ptr(),
            diag_ptr,
            "m_inv_diag buffer should be reused in-place"
        );
        assert_eq!(
            solver.k.values.as_ptr(),
            val_ptr,
            "k.values buffer should be reused in-place"
        );

        let fresh = PreconditionedMinres::with_block_diag_inexact(k2, 2, 1e-10, 1);
        let rhs = [1.0, -0.5, 2.0];
        let mut sol_refactored = vec![0.0; 3];
        let mut sol_fresh = vec![0.0; 3];
        solver.solve(&rhs, &mut sol_refactored, None).unwrap();
        fresh.solve(&rhs, &mut sol_fresh, None).unwrap();
        for i in 0..3 {
            assert_eq!(sol_refactored[i].to_bits(), sol_fresh[i].to_bits());
        }
    }
}

#[cfg(test)]
mod numeric_ledger;
