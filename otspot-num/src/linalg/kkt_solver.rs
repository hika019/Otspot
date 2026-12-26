//! Verified f64 and double-double LDL solves for IPM/IPPMM Newton steps.
//! If a direct factor or its workspace cannot fit, return `KktError::WouldExceedMemory`.

mod reserved_solve;
pub mod residual;

use reserved_solve::select;
pub use reserved_solve::{factorize_kkt_with_reserved_solve, PivotPolicy};

use crate::linalg::verification::check;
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

/// KKT factorization configuration derived from caller-owned options.
///
/// Callers in the IPM path build this from options and pass it down, avoiding
/// env-var reads in production code.
#[derive(Debug, Clone, Copy)]
pub struct KktConfig {
    /// Use TwoFloat DD-LDL (default: `false`).
    pub dd_ldl: bool,
    /// Max L-factor entries derived from memory budget (default: 4 GiB / 16 B).
    pub max_l_nnz: usize,
}

impl Default for KktConfig {
    fn default() -> Self {
        Self {
            dd_ldl: false,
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
    /// Factor or solve workspace exceeds the available memory budget.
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
    /// 期限切れの場合は `DeadlineExceeded` を返す。
    fn solve(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        deadline: Option<Instant>,
    ) -> Result<(), KktError>;

    /// 行列 K を更新して再因子化する (Newton step ごとに K の値が変わる前提)。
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
        deadline: Option<Instant>,
    ) -> Result<(), KktError> {
        let factor = self.factor.as_ref().ok_or(KktError::SingularOrIndefinite)?;
        factor.try_solve(rhs, sol, deadline)
    }

    fn refactor(&mut self, k: &CscMatrix, deadline: Option<Instant>) -> Result<(), KktError> {
        self.factor = None;
        if k.nrows != self.n || k.ncols != self.n {
            return Err(KktError::SingularOrIndefinite);
        }
        check(deadline, None)?;
        let f = crate::linalg::ldl::factorize_quasidefinite_with_amd_budget_par(
            k,
            deadline,
            self.max_l_nnz,
            self.par,
        )
        .map_err(reserved_solve::ldl_error)?;
        check(deadline, None)?;
        self.factor = Some(f);
        Ok(())
    }

    fn dim(&self) -> usize {
        self.n
    }
}

/// LDL factors retaining the original operator for residual verification.
pub enum KktFactor {
    Direct(crate::linalg::ldl::LdlFactorizationAmd),
    /// TwoFloat (~106-bit) LDL used when f64's `cond × ε` exceeds the requested eps.
    DirectDd(crate::linalg::ldl_dd::LdlFactorizationDdAmd),
}

/// Temporary vectors charged to the factor's solve context until dropped.
pub struct KktWorkspace {
    values: Vec<f64>,
    _lease: Option<crate::MemoryLease>,
}

impl KktWorkspace {
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.values
    }
}

impl KktFactor {
    fn context(&self) -> Option<&crate::SolveContext> {
        let verification = match self {
            Self::Direct(f) => &f.verification,
            Self::DirectDd(f) => &f.verification,
        };
        verification.as_ref()?.ctx.as_ref()
    }

    /// Reserve before allocating. A failed attempt leaves the parent usable.
    pub fn workspace(
        &self,
        len: usize,
        deadline: Option<Instant>,
    ) -> Result<KktWorkspace, KktError> {
        let ctx = self.context();
        check(deadline, ctx)?;
        let layout =
            std::alloc::Layout::array::<f64>(len).map_err(|_| KktError::WouldExceedMemory)?;
        let lease = crate::linalg::verification::reserve(ctx, layout.size())?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(len)
            .map_err(|_| KktError::WouldExceedMemory)?;
        values.resize(len, 0.);
        check(deadline, ctx)?;
        Ok(KktWorkspace {
            values,
            _lease: lease,
        })
    }

    /// Validate a refined or Schur-recovered direction in the augmented system,
    /// respecting the factor's live cancellation and both deadlines.
    pub fn verify_direction(
        &self,
        k: &CscMatrix,
        rhs: &[f64],
        sol: &[f64],
        work: &mut [f64],
        deadline: Option<Instant>,
    ) -> Result<(), KktError> {
        let check_stop = || check(deadline, self.context());
        check_stop()?;
        let result = residual::verify(
            k,
            rhs,
            sol,
            crate::linalg::verification::DIRECT_REL_TOL,
            work,
        );
        check_stop()?;
        result
    }

    /// Reserve one concurrent solve until this context-backed f64 LDL factor drops.
    /// Repeated calls are idempotent. Other backends require no reservation here.
    pub fn reserve_solve_workspace(&mut self) -> Result<(), KktError> {
        if let Self::Direct(ldl) = self {
            ldl.reserve_solve_workspace()?;
        }
        Ok(())
    }

    /// Solve `K · sol = rhs` and verify the result against the original K.
    pub fn solve(&self, rhs: &[f64], sol: &mut [f64]) -> Result<(), KktError> {
        self.solve_with_deadline(rhs, sol, None)
    }

    /// Solve with deadline checks before and after the synchronous LDL solve.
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
            KktFactor::Direct(ldl) => ldl.try_solve(rhs, sol, deadline),
            KktFactor::DirectDd(ldl_dd) => ldl_dd.try_solve(rhs, sol, deadline),
        }
    }
}

/// Factor using a cached permutation. Exceeding the L-entry limit returns
/// [`KktError::WouldExceedMemory`] for either precision.
pub fn factorize_kkt_with_cached_perm_par(
    k: &CscMatrix,
    perm: &[usize],
    deadline: Option<Instant>,
    cfg: &KktConfig,
    par: faer::Par,
) -> Result<KktFactor, KktError> {
    select(k, None, perm, deadline, cfg, None, par, None, None)
}

/// The shared-budget counterpart, reserving one direct solve for IPM.
pub fn factorize_kkt_with_cached_perm_par_with_context(
    k: &CscMatrix,
    perm: &[usize],
    deadline: Option<Instant>,
    cfg: &KktConfig,
    par: faer::Par,
    ctx: &crate::SolveContext,
) -> Result<KktFactor, KktError> {
    select(
        k,
        None,
        perm,
        deadline,
        cfg,
        None,
        par,
        Some(ctx),
        Some(PivotPolicy::RequireDiagonalSigns),
    )
}

/// Pre-permuted fast path with full control (par + cached symbolic).
/// `unpermuted_k` is the operator used for residual verification.
pub fn factorize_kkt_pre_permuted_cached_par(
    pre_permuted_k: &CscMatrix,
    unpermuted_k: &CscMatrix,
    perm: &[usize],
    deadline: Option<Instant>,
    cfg: &KktConfig,
    cached_symbolic: Option<
        std::sync::Arc<faer::sparse::linalg::cholesky::SymbolicCholesky<usize>>,
    >,
    par: faer::Par,
) -> Result<KktFactor, KktError> {
    select(
        unpermuted_k,
        Some(pre_permuted_k),
        perm,
        deadline,
        cfg,
        cached_symbolic,
        par,
        None,
        None,
    )
}

/// Reserve f64 numeric LDL values, signs, factor scratch and the retained permutation
/// against the shared context. Denial returns [`KktError::WouldExceedMemory`].
/// Each f64 direct KKT solve reserves its own temporary workspace on demand.
/// Use [`factorize_kkt_with_reserved_solve`] to guarantee space for one solve.
/// The faer symbolic plan and scratch are excluded.
/// Cancellation and deadline expiry both return [`KktError::DeadlineExceeded`].
pub fn factorize_kkt_pre_permuted_cached_par_with_context(
    pre_permuted_k: &CscMatrix,
    unpermuted_k: &CscMatrix,
    perm: &[usize],
    deadline: Option<Instant>,
    cfg: &KktConfig,
    cached_symbolic: Option<
        std::sync::Arc<faer::sparse::linalg::cholesky::SymbolicCholesky<usize>>,
    >,
    par: faer::Par,
    ctx: &crate::SolveContext,
) -> Result<KktFactor, KktError> {
    select(
        unpermuted_k,
        Some(pre_permuted_k),
        perm,
        deadline,
        cfg,
        cached_symbolic,
        par,
        Some(ctx),
        None,
    )
}

impl KktFactor {
    /// Shared SymbolicCholesky for the Direct backend (None for DirectDd).
    pub fn symbolic_arc(
        &self,
    ) -> Option<std::sync::Arc<faer::sparse::linalg::cholesky::SymbolicCholesky<usize>>> {
        match self {
            KktFactor::Direct(f) => Some(f.symbolic_arc()),
            _ => None,
        }
    }
}

#[cfg(test)]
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

    #[test]
    fn failed_refactor_invalidates_previous_operator_until_recovery() {
        let k1 = CscMatrix::from_triplets(&[0], &[0], &[2.], 1, 1).unwrap();
        let k2 = CscMatrix::from_triplets(&[0], &[0], &[4.], 1, 1).unwrap();
        let mut solver = DirectLdl::from_matrix(&k1, None).unwrap();
        let mut sol = [0.];
        assert!(matches!(
            solver.refactor(&k2, Some(Instant::now())),
            Err(KktError::DeadlineExceeded)
        ));
        assert!(solver.solve(&[4.], &mut sol, None).is_err());
        assert_eq!(sol, [0.]);
        solver.refactor(&k2, None).unwrap();
        solver.solve(&[4.], &mut sol, None).unwrap();
        assert!((sol[0] - 1.).abs() < 1e-12);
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

    #[test]
    fn both_ldl_precisions_respect_entry_cap_and_solve_hand_computed_system() {
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[2., 1., -1.], 2, 2).unwrap();
        let perm = crate::linalg::amd::amd_with_deadline(2, k.col_ptr(), k.row_ind(), None);
        assert!(!KktConfig::default().dd_ldl);
        for dd_ldl in [false, true] {
            let factor = |max_l_nnz| {
                factorize_kkt_with_cached_perm_par(
                    &k,
                    &perm,
                    None,
                    &KktConfig { dd_ldl, max_l_nnz },
                    faer::Par::Seq,
                )
            };
            assert!(matches!(factor(2), Err(KktError::WouldExceedMemory)));
            let f = factor(3).unwrap();
            assert_eq!(matches!(f, KktFactor::DirectDd(_)), dd_ldl);
            let mut sol = [0.; 2];
            f.solve(&[3., 0.], &mut sol).unwrap();
            assert!(sol.iter().all(|v| (v - 1.).abs() < 1e-10));
        }
    }
}

#[cfg(test)]
mod numeric_ledger;
