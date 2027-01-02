//! 改訂単体法（Revised Simplex）の基底管理モジュール
//!
//! 基底行列 B の LU 分解を管理し、FTRAN・BTRAN ソルブと
//! ピボット更新（eta ファイル）および定期的な再因子分解をサポートする。

pub(crate) mod eta;
pub(crate) mod lu;
mod memory;
mod refactor;

#[cfg(test)]
pub(crate) mod test_utils;

use faer::dyn_stack::MemBuffer;
use otspot_num::sparse::{CscMatrix, SparseVec};
use otspot_num::{MemoryLease, SolveContext, SolverError};
use std::time::Instant;

/// 改訂単体法の基底管理トレイト
///
/// 基底行列 B の LU 分解を管理し、FTRAN・BTRAN ソルブ、
/// ピボット更新、再因子分解インターフェースを提供する。
pub(crate) trait BasisManager: Send {
    /// FTRAN: B * x = rhs を解く。結果は `rhs` に上書きされる
    fn ftran(&mut self, rhs: &mut SparseVec);

    /// BTRAN: B^T * x = rhs を解く。結果は `rhs` に上書きされる
    fn btran(&mut self, rhs: &mut SparseVec);

    /// FTRAN（dense版）: B * x = rhs を解く。`rhs` は dense スライスのままで完結する。
    /// sparse 変換を介さないため、常に dense な入力（c_B 等）に対して高速。
    fn ftran_dense(&mut self, rhs: &mut [f64]);

    /// BTRAN（dense版）: B^T * x = rhs を解く。`rhs` は dense スライスのままで完結する。
    /// sparse 変換を介さないため、常に dense な入力（c_B 等）に対して高速。
    fn btran_dense(&mut self, rhs: &mut [f64]);

    /// ピボット後の基底更新: `entering_col` が `leaving_row` を置き換える
    fn update(
        &mut self,
        entering_col: usize,
        leaving_row: usize,
        pivot_col: &SparseVec,
    ) -> Result<(), SolverError>;
}

/// `LuBasis` の再因子分解（refactor）が失敗した理由の型付き分類 (issue 150)。
///
/// 「現在の因子化の有効性 / 直近の失敗理由」を「過去の診断履歴 (sticky)」および
/// 呼び出し側の停止理由（`SimplexOutcome` / `BoundedOutcome`）から分離する。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RefactorFailureReason {
    /// 基底行列が構造的または数値的に特異（`SolverError::SingularBasis`）。
    SingularBasis { step: usize },
    /// 時間予算超過（`SolverError::DeadlineExceeded`）。
    DeadlineExceeded,
    /// 入力不整合・範囲外・その他の数値エラー（外部タイムアウトではない）。
    NumericalError,
}

impl RefactorFailureReason {
    fn from_solver_error(err: &SolverError) -> Self {
        match err {
            SolverError::SingularBasis { step } => Self::SingularBasis { step: *step },
            SolverError::DeadlineExceeded => Self::DeadlineExceeded,
            _ => Self::NumericalError,
        }
    }

    /// 外部タイムアウトではなく、特異基底または数値/入力エラーによる失敗か。
    pub(crate) fn is_singular_or_numerical(self) -> bool {
        matches!(self, Self::SingularBasis { .. } | Self::NumericalError)
    }
}

/// eta ファイル更新付きの LU 分解ベース基底管理構造体
///
/// 初期因子分解後は eta ファイルにより逐次更新し、
/// 蓄積誤差が閾値を超えると全再因子分解（refactoring）を行う。
///
/// # 状態契約 (issue 150)
/// - `basis_generation`: `update` 成功または別基底での再因子分解成功ごとに増加。
/// - `factor_generation`: 現在の `lu` が対応する基底世代。再因子分解成功時に
///   `factor_generation = basis_generation` かつ `eta_count() == 0` となる。
/// - `current_refactor_error`: 直近の再因子分解試行が失敗して未回復なら `Some(reason)`。
///   再因子分解が成功した場合のみ `None` に回復する（`update` 単独では回復しない）。
/// - `ever_refactor_failed` / `ever_singular_basis`: ライフタイム中の過去診断（sticky）。
///   再因子分解成功後もリセットされず、現在の因子化有効性の判定には用いない。
pub(crate) struct LuBasis {
    lu: lu::LuFactorization,
    eta_file: eta::EtaFile,
    basis_indices: Vec<usize>,
    basis_generation: u64,
    factor_generation: u64,
    current_refactor_error: Option<RefactorFailureReason>,
    ever_refactor_failed: bool,
    ever_singular_basis: bool,
    solve_scratch: MemBuffer,
    scope: SolveContext,
    cancel_flags: Vec<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    deadline: Option<Instant>,
    factor: MemoryLease,
    workspace: MemoryLease,
    fixed_bytes: usize,
}

#[cfg(test)]
thread_local! {
    pub(crate) static INITIAL_FACTORS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl LuBasis {
    #[cfg(test)]
    pub fn new(a: &CscMatrix, basis: &[usize], max_etas: usize) -> Result<Self, SolverError> {
        Self::new_timed(a, basis, max_etas, None)
    }

    pub fn new_timed(
        a: &CscMatrix,
        basis: &[usize],
        max_etas: usize,
        deadline: Option<std::time::Instant>,
    ) -> Result<Self, SolverError> {
        let opts = crate::SolverOptions {
            max_etas,
            deadline,
            ..Default::default()
        };
        Self::new_with_options(a, basis, &opts)
    }

    pub(crate) fn new_with_options(
        a: &CscMatrix,
        basis: &[usize],
        options: &crate::SolverOptions,
    ) -> Result<Self, SolverError> {
        #[cfg(test)]
        INITIAL_FACTORS.set(INITIAL_FACTORS.get() + 1);
        let scope = options
            .solve_context
            .clone()
            .unwrap_or_else(|| options.to_solve_context());
        let cancel_flags: Vec<_> = options
            .cancel_flag
            .iter()
            .chain(&options.extra_cancel_flags)
            .cloned()
            .collect();
        let deadline = options.deadline;
        let max_etas = options.max_etas;
        let (lu, factor) = refactor::refactor_timed(a, basis, deadline, &scope, &cancel_flags)?;
        // max_etas == 0 を auto と解釈し m から動的計算 (CLAUDE.md 固定値排除)。
        let effective_max_etas = if max_etas == 0 {
            crate::options::default_max_etas(basis.len())
        } else {
            max_etas
        };
        let req = lu::solve_requirement(&lu);
        // Basis indices and one dense RHS for sparse FTRAN/BTRAN.
        let bytes = basis
            .len()
            .checked_mul(size_of::<usize>() + size_of::<f64>())
            .and_then(|b| b.checked_add(req.size_bytes()));
        let workspace = memory::reserve(&scope, bytes)?;
        let fixed_bytes = workspace.bytes();
        let solve_scratch = MemBuffer::try_new(req).map_err(|_| memory::denied(&scope))?;
        Ok(Self {
            lu,
            eta_file: eta::EtaFile::new(effective_max_etas),
            basis_indices: basis.to_vec(),
            basis_generation: 0,
            factor_generation: 0,
            current_refactor_error: None,
            ever_refactor_failed: false,
            ever_singular_basis: false,
            solve_scratch,
            scope,
            deadline,
            cancel_flags,
            factor,
            workspace,
            fixed_bytes,
        })
    }

    /// 再因子分解が必要かどうかを返す（eta蓄積数ベース）
    pub(crate) fn needs_refactor(&self) -> bool {
        self.eta_file.needs_refactor()
    }

    /// 蓄積された eta 行列の数を返す
    pub(crate) fn eta_count(&self) -> usize {
        self.eta_file.etas.len()
    }

    /// 現在の基底世代番号を返す。
    #[cfg(test)]
    pub(crate) fn basis_generation(&self) -> u64 {
        self.basis_generation
    }

    /// 現在の `lu` が対応する因子化世代番号を返す。
    #[cfg(test)]
    pub(crate) fn factor_generation(&self) -> u64 {
        self.factor_generation
    }

    /// 直近の再因子分解試行が失敗して未回復の場合、その理由を返す。
    #[cfg(test)]
    pub(crate) fn current_refactor_failure(&self) -> Option<RefactorFailureReason> {
        self.current_refactor_error
    }

    /// 現在の因子化が有効（未回復の再因子分解失敗がない）か。
    #[cfg(test)]
    pub(crate) fn is_current_factor_valid(&self) -> bool {
        self.current_refactor_error.is_none()
    }

    /// 過去の診断フラグ（sticky）: この `LuBasis` で一度でも再因子分解が失敗したか。
    #[cfg(test)]
    pub(crate) fn ever_refactor_failed(&self) -> bool {
        self.ever_refactor_failed
    }

    /// 過去の診断フラグ（sticky）: この `LuBasis` で一度でも特異基底に遭遇したか。
    #[cfg(test)]
    pub(crate) fn ever_singular_basis(&self) -> bool {
        self.ever_singular_basis
    }

    /// 現在の `lu` が指定された `basis` の厳密な fresh 因子分解であり、
    /// 未回復の失敗も eta 蓄積もないことを検証する。
    ///
    /// mint 経路の重複因子化スキップはこの契約を満たす場合のみ許可される。
    pub(crate) fn is_fresh_factor_for(&self, basis: &[usize]) -> bool {
        self.current_refactor_error.is_none()
            && self.eta_file.etas.is_empty()
            && self.factor_generation == self.basis_generation
            && self.basis_indices.as_slice() == basis
    }

    /// Crossover may temporarily narrow the parent deadline for a cleanup pass.
    pub(crate) fn reusable_for_phase(&self, basis: &[usize], deadline: Option<Instant>) -> bool {
        self.deadline == deadline && self.is_fresh_factor_for(basis)
    }

    /// eta ファイルをクリアして強制的に基底行列を再因子分解する。
    ///
    /// 成功時は `lu`・`basis_indices`・`factor_generation` を更新して eta をクリアし、
    /// `current_refactor_error` を `None` に回復させる（過去の sticky 診断フラグは保持）。
    /// 失敗時は既存の `lu`・eta・`basis_indices` を保持し、`current_refactor_error` を
    /// 今回の失敗理由で上書きするとともに sticky 診断フラグを記録する。
    pub(crate) fn force_refactor_timed(
        &mut self,
        a: &CscMatrix,
        basis: &[usize],
        deadline: Option<Instant>,
    ) -> Result<(), RefactorFailureReason> {
        let deadline = deadline.into_iter().chain(self.deadline).min();
        if basis.len() != self.basis_indices.len() {
            self.current_refactor_error = Some(RefactorFailureReason::NumericalError);
            self.ever_refactor_failed = true;
            return Err(RefactorFailureReason::NumericalError);
        }
        match refactor::refactor_timed(a, basis, deadline, &self.scope, &self.cancel_flags) {
            Ok((new_lu, factor)) => {
                self.lu = new_lu;
                self.factor = factor;
                self.eta_file.etas = Vec::new();
                self.workspace.shrink(self.fixed_bytes);
                if self.basis_indices.as_slice() != basis {
                    self.basis_generation = self.basis_generation.wrapping_add(1);
                    self.basis_indices.copy_from_slice(basis);
                }
                self.factor_generation = self.basis_generation;
                self.current_refactor_error = None;
                Ok(())
            }
            Err(err) => {
                let reason = RefactorFailureReason::from_solver_error(&err);
                self.current_refactor_error = Some(reason);
                self.ever_refactor_failed = true;
                if matches!(reason, RefactorFailureReason::SingularBasis { .. }) {
                    self.ever_singular_basis = true;
                }
                Err(reason)
            }
        }
    }

    /// 数値安定性を検査し、必要であれば deadline 付きで基底行列を再因子分解する。
    ///
    /// # timeout audit fix
    /// refactor_if_needed の deadline 対応版。O(m²〜m³) の LU 再因子分解に
    /// deadline を渡すことで大規模 Simplex でのハングを防止する。
    /// `needs_refactor()` が false でも未回復の失敗状態が残っている場合は
    /// `Err(reason)` を返して呼び出し元へ通知する。
    pub(crate) fn refactor_if_needed_timed(
        &mut self,
        a: &CscMatrix,
        basis: &[usize],
        deadline: Option<Instant>,
    ) -> Result<(), RefactorFailureReason> {
        if self.eta_file.needs_refactor() {
            self.force_refactor_timed(a, basis, deadline)
        } else {
            match self.current_refactor_error {
                Some(reason) => Err(reason),
                None => Ok(()),
            }
        }
    }
}

impl BasisManager for LuBasis {
    fn ftran(&mut self, rhs: &mut SparseVec) {
        let mut dense = rhs.to_dense();
        lu::solve_ftran_cached(&self.lu, &mut dense, &mut self.solve_scratch);
        eta::apply_ftran(&self.eta_file.etas, &mut dense);
        *rhs = SparseVec::from_dense(&dense);
    }

    fn btran(&mut self, rhs: &mut SparseVec) {
        let mut dense = rhs.to_dense();
        eta::apply_btran(&self.eta_file.etas, &mut dense);
        lu::solve_btran_cached(&self.lu, &mut dense, &mut self.solve_scratch);
        *rhs = SparseVec::from_dense(&dense);
    }

    fn ftran_dense(&mut self, rhs: &mut [f64]) {
        lu::solve_ftran_cached(&self.lu, rhs, &mut self.solve_scratch);
        eta::apply_ftran(&self.eta_file.etas, rhs);
    }

    fn btran_dense(&mut self, rhs: &mut [f64]) {
        eta::apply_btran(&self.eta_file.etas, rhs);
        lu::solve_btran_cached(&self.lu, rhs, &mut self.solve_scratch);
    }

    fn update(
        &mut self,
        entering_col: usize,
        leaving_row: usize,
        pivot_col: &SparseVec,
    ) -> Result<(), SolverError> {
        if leaving_row >= self.basis_indices.len() {
            return Err(SolverError::IndexOutOfBounds {
                context: "leaving_row",
                index: leaving_row,
                bound: self.basis_indices.len(),
            });
        }
        if pivot_col.dim() != self.basis_indices.len() {
            return Err(SolverError::DimensionMismatch {
                field: "pivot_col",
                expected: self.basis_indices.len(),
                got: pivot_col.dim(),
            });
        }
        if pivot_col.indices().len() != pivot_col.values().len() {
            return Err(SolverError::DimensionMismatch {
                field: "pivot_col_values",
                expected: pivot_col.indices().len(),
                got: pivot_col.values().len(),
            });
        }
        if let Some(&index) = pivot_col
            .indices()
            .last()
            .filter(|&&i| i >= pivot_col.dim())
        {
            return Err(SolverError::IndexOutOfBounds {
                context: "pivot_col_row",
                index,
                bound: pivot_col.dim(),
            });
        }
        let pivot = pivot_col
            .indices()
            .binary_search(&leaving_row)
            .ok()
            .map(|pos| pivot_col.values()[pos])
            .filter(|p| p.is_finite() && p.abs() > crate::tolerances::PIVOT_TOL)
            .ok_or(SolverError::SingularBasis { step: leaving_row })?;
        debug_assert!(pivot.is_finite());
        if self.deadline.is_some_and(|d| Instant::now() >= d)
            || self
                .cancel_flags
                .iter()
                .any(|f| f.load(std::sync::atomic::Ordering::Acquire))
        {
            return Err(SolverError::DeadlineExceeded);
        }
        let etas = &self.eta_file.etas;
        let growth = if etas.len() == etas.capacity() {
            // Rust Vec grows to four small structs on its first insertion, then doubles.
            etas.capacity().max(4)
        } else {
            0
        };
        let bytes = pivot_col
            .indices()
            .len()
            .checked_mul(size_of::<(usize, f64)>())
            .and_then(|v| v.checked_add(growth.checked_mul(size_of::<eta::EtaMatrix>())?))
            .ok_or_else(|| memory::denied(&self.scope))?;
        self.workspace
            .try_grow(bytes)
            .map_err(|_| SolverError::DeadlineExceeded)?;
        let eta = eta::add_eta_sparse(pivot_col, leaving_row, pivot);
        self.eta_file.etas.push(eta);
        self.basis_indices[leaving_row] = entering_col;
        self.basis_generation = self.basis_generation.wrapping_add(1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::test_utils::*;
    use super::*;

    #[test]
    fn test_lu_basis_ftran_btran() {
        // B = [[2,1,0],[1,3,1],[0,1,2]]
        let dense = vec![
            vec![2.0, 1.0, 0.0],
            vec![1.0, 3.0, 1.0],
            vec![0.0, 1.0, 2.0],
        ];
        let a = dense_to_csc(&dense, 3, 3);
        let basis = vec![0, 1, 2];
        let mut lb = LuBasis::new(&a, &basis, 50).unwrap();

        // FTRAN test
        let rhs_orig = vec![3.0, 5.0, 3.0];
        let mut rhs_sv = SparseVec::from_dense(&rhs_orig);
        lb.ftran(&mut rhs_sv);
        let x = rhs_sv.to_dense();

        // Verify B * x = rhs_orig
        let check = a.mat_vec_mul(&x).unwrap();
        assert_vec_near(&check, &rhs_orig, 1e-10);

        // BTRAN test
        let mut rhs_sv2 = SparseVec::from_dense(&rhs_orig);
        lb.btran(&mut rhs_sv2);
        let y = rhs_sv2.to_dense();

        // Verify B^T * y = rhs_orig
        let bt = a.transpose();
        let check2 = bt.mat_vec_mul(&y).unwrap();
        assert_vec_near(&check2, &rhs_orig, 1e-10);
    }

    #[test]
    fn test_lu_basis_update() {
        // A = [[2,1,0,3],[1,3,1,1],[0,1,2,2]]
        // Initial basis = {0,1,2} → B = [[2,1,0],[1,3,1],[0,1,2]]
        let dense = vec![
            vec![2.0, 1.0, 0.0, 3.0],
            vec![1.0, 3.0, 1.0, 1.0],
            vec![0.0, 1.0, 2.0, 2.0],
        ];
        let a = dense_to_csc(&dense, 3, 4);
        let basis = vec![0, 1, 2];
        let mut lb = LuBasis::new(&a, &basis, 50).unwrap();

        // Simulate: entering col 3, leaving row 1
        // Step 1: FTRAN the entering column to get pivot column in basis space
        let entering_col_dense = vec![3.0, 1.0, 2.0]; // column 3 of A
        let mut pivot_sv = SparseVec::from_dense(&entering_col_dense);
        lb.ftran(&mut pivot_sv);

        // Step 2: Update basis
        lb.update(3, 1, &pivot_sv).unwrap();

        // New basis = {0, 3, 2} → B_new = [[2,3,0],[1,1,1],[0,2,2]]
        // Verify FTRAN on new basis
        let rhs_orig = vec![5.0, 2.0, 4.0];
        let mut rhs_sv = SparseVec::from_dense(&rhs_orig);
        lb.ftran(&mut rhs_sv);
        let x = rhs_sv.to_dense();

        // Verify B_new * x = rhs_orig
        let b_new_dense = vec![
            vec![2.0, 3.0, 0.0],
            vec![1.0, 1.0, 1.0],
            vec![0.0, 2.0, 2.0],
        ];
        let b_new = dense_to_csc(&b_new_dense, 3, 3);
        let check = b_new.mat_vec_mul(&x).unwrap();
        assert_vec_near(&check, &rhs_orig, 1e-10);
    }

    #[test]
    fn invalid_eta_update_is_rejected_atomically() {
        let a = dense_to_csc(&[vec![1.0, 0.0], vec![0.0, 1.0]], 2, 2);
        let basis = vec![0, 1];
        let mut lb = LuBasis::new(&a, &basis, 50).unwrap();

        for pivot in [
            SparseVec::from_dense(&[0.0, 1.0]),
            SparseVec::from_dense(&[f64::NAN, 1.0]),
            SparseVec::from_dense(&[crate::tolerances::PIVOT_TOL, 1.0]),
        ] {
            let before_basis = lb.basis_indices.clone();
            let before_etas = lb.eta_count();
            assert!(lb.update(1, 0, &pivot).is_err());
            assert_eq!(lb.basis_indices, before_basis);
            assert_eq!(lb.eta_count(), before_etas);
        }

        let short = SparseVec::from_dense(&[1.0]);
        let before_basis = lb.basis_indices.clone();
        let before_etas = lb.eta_count();
        assert!(matches!(
            lb.update(1, 0, &short),
            Err(SolverError::DimensionMismatch { .. })
        ));
        assert_eq!(lb.basis_indices, before_basis);
        assert_eq!(lb.eta_count(), before_etas);
    }

    #[test]
    fn test_lu_basis_refactor_after_50_etas_returns_ok() {
        // max_etas=50 で 50個のeta蓄積後にrefactorが発動すること
        let dense = vec![
            vec![2.0, 1.0, 0.0],
            vec![1.0, 3.0, 1.0],
            vec![0.0, 1.0, 2.0],
        ];
        let a = dense_to_csc(&dense, 3, 3);
        let basis = vec![0, 1, 2];
        let mut lb = LuBasis::new(&a, &basis, 50).unwrap();

        // 初期状態ではrefactor不要
        assert!(
            !lb.eta_file.needs_refactor(),
            "Initially should not need refactor"
        );

        // 50個のetaを追加（max_etas=50 → needs_refactor() が true になる）
        for i in 0..50 {
            let r = i % 3;
            let mut pivot = vec![0.0f64, 0.0, 0.0];
            pivot[r] = 1.0;
            lb.eta_file.etas.push(eta::add_eta(&pivot, r));
        }
        assert!(
            lb.eta_file.needs_refactor(),
            "50 etas with max_etas=50 should trigger refactor"
        );

        // refactor後: etaクリア、ftran/btran正常動作
        lb.refactor_if_needed_timed(&a, &basis, None).unwrap();
        assert!(
            !lb.eta_file.needs_refactor(),
            "After refactor, should not need refactor"
        );
        assert_eq!(
            lb.eta_file.etas.len(),
            0,
            "Etas should be cleared after refactor"
        );

        let rhs_orig = vec![3.0, 5.0, 3.0];
        let mut rhs_sv = SparseVec::from_dense(&rhs_orig);
        lb.ftran(&mut rhs_sv);
        let x = rhs_sv.to_dense();
        let check = a.mat_vec_mul(&x).unwrap();
        assert_vec_near(&check, &rhs_orig, 1e-10);

        // btranも確認
        let bt = a.transpose();
        let mut rhs_sv2 = SparseVec::from_dense(&rhs_orig);
        lb.btran(&mut rhs_sv2);
        let y = rhs_sv2.to_dense();
        let check2 = bt.mat_vec_mul(&y).unwrap();
        assert_vec_near(&check2, &rhs_orig, 1e-10);
    }

    #[test]
    fn test_lu_basis_refactor_returns_ok() {
        // Test that refactor_if_needed works correctly
        let dense = vec![
            vec![2.0, 1.0, 0.0],
            vec![1.0, 3.0, 1.0],
            vec![0.0, 1.0, 2.0],
        ];
        let a = dense_to_csc(&dense, 3, 3);
        let basis = vec![0, 1, 2];
        let mut lb = LuBasis::new(&a, &basis, 50).unwrap();

        // Set max_etas to 2 for easy testing
        lb.eta_file.max_etas = 2;

        // Add dummy etas to trigger refactor
        lb.eta_file.etas.push(eta::add_eta(&[1.0, 0.0, 0.0], 0));
        lb.eta_file.etas.push(eta::add_eta(&[0.0, 1.0, 0.0], 1));
        assert!(lb.eta_file.needs_refactor());

        // Refactor should reset etas
        lb.refactor_if_needed_timed(&a, &basis, None).unwrap();
        assert!(!lb.eta_file.needs_refactor());
        assert_eq!(lb.eta_file.etas.len(), 0);

        // FTRAN should still work correctly after refactor
        let rhs_orig = vec![3.0, 5.0, 3.0];
        let mut rhs_sv = SparseVec::from_dense(&rhs_orig);
        lb.ftran(&mut rhs_sv);
        let x = rhs_sv.to_dense();

        let check = a.mat_vec_mul(&x).unwrap();
        assert_vec_near(&check, &rhs_orig, 1e-10);
    }

    #[test]
    fn issue150_fail_recover_update_separates_validity_from_sticky_diagnostics() {
        // A = [[2, 1, 0, 3], [1, 3, 1, 1], [0, 1, 2, 2]]
        let dense = vec![
            vec![2.0, 1.0, 0.0, 3.0],
            vec![1.0, 3.0, 1.0, 1.0],
            vec![0.0, 1.0, 2.0, 2.0],
        ];
        let a = dense_to_csc(&dense, 3, 4);
        let basis = vec![0, 1, 2];
        let mut lb = LuBasis::new(&a, &basis, 50).unwrap();

        assert_eq!(lb.basis_generation(), 0);
        assert_eq!(lb.factor_generation(), 0);
        assert!(lb.is_current_factor_valid());
        assert!(lb.is_fresh_factor_for(&basis));
        assert!(!lb.ever_refactor_failed());
        assert!(!lb.ever_singular_basis());

        // 1) Expired deadline fault injection: fails with DeadlineExceeded.
        let past = Instant::now() - std::time::Duration::from_secs(1);
        let err = lb.force_refactor_timed(&a, &basis, Some(past)).unwrap_err();
        assert_eq!(err, RefactorFailureReason::DeadlineExceeded);
        assert_eq!(
            lb.current_refactor_failure(),
            Some(RefactorFailureReason::DeadlineExceeded)
        );
        assert!(!lb.is_current_factor_valid());
        assert!(!lb.is_fresh_factor_for(&basis));
        assert!(lb.ever_refactor_failed());
        assert!(!lb.ever_singular_basis());

        // 2) Recovery refactor succeeds: current validity recovers, sticky diagnostic remains true.
        lb.force_refactor_timed(&a, &basis, None)
            .expect("recovery refactor must succeed");
        assert_eq!(lb.current_refactor_failure(), None);
        assert!(lb.is_current_factor_valid());
        assert!(lb.is_fresh_factor_for(&basis));
        assert_eq!(lb.eta_count(), 0);
        assert_eq!(lb.basis_generation(), lb.factor_generation());
        assert!(
            lb.ever_refactor_failed(),
            "historical diagnostic flag must stay sticky after recovery"
        );
        assert!(!lb.ever_singular_basis());

        // 3) Eta update after recovery advances basis_generation without re-triggering error.
        let mut pivot_sv = SparseVec::from_dense(&[3.0, 1.0, 2.0]);
        lb.ftran(&mut pivot_sv);
        lb.update(3, 1, &pivot_sv).unwrap();
        let new_basis = vec![0, 3, 2];
        assert_eq!(lb.eta_count(), 1);
        assert_eq!(lb.basis_generation(), lb.factor_generation() + 1);
        assert!(lb.is_current_factor_valid());
        assert!(!lb.is_fresh_factor_for(&new_basis));

        // 4) Subsequent refactor on new_basis succeeds and restores fresh-factor invariant.
        lb.force_refactor_timed(&a, &new_basis, None).unwrap();
        assert_eq!(lb.eta_count(), 0);
        assert_eq!(lb.basis_generation(), lb.factor_generation());
        assert!(lb.is_fresh_factor_for(&new_basis));
        assert!(lb.ever_refactor_failed());
    }

    #[test]
    fn issue150_fail_then_fail_preserves_latest_reason_without_cross_contamination() {
        // Col 0 and Col 2 are identical -> basis [0, 2] is singular; [0, 1] is identity.
        let a = dense_to_csc(&[vec![1.0, 0.0, 1.0], vec![0.0, 1.0, 0.0]], 2, 3);
        let good_basis = vec![0, 1];
        let singular_basis = vec![0, 2];
        let mut lb = LuBasis::new(&a, &good_basis, 50).unwrap();

        // Fail 1: SingularBasis
        let err1 = lb
            .force_refactor_timed(&a, &singular_basis, None)
            .unwrap_err();
        assert!(matches!(err1, RefactorFailureReason::SingularBasis { .. }));
        assert!(lb.ever_refactor_failed());
        assert!(lb.ever_singular_basis());

        // Fail 2: DeadlineExceeded must NOT be misclassified as SingularBasis.
        let past = Instant::now() - std::time::Duration::from_secs(1);
        let err2 = lb
            .force_refactor_timed(&a, &good_basis, Some(past))
            .unwrap_err();
        assert_eq!(err2, RefactorFailureReason::DeadlineExceeded);
        assert_eq!(
            lb.current_refactor_failure(),
            Some(RefactorFailureReason::DeadlineExceeded)
        );
        assert!(
            lb.ever_singular_basis(),
            "historical singular diagnostic stays sticky"
        );

        // Fail 3: Out-of-bounds basis column maps to NumericalError (not DeadlineExceeded).
        let oob_basis = vec![0, 99];
        let err3 = lb.force_refactor_timed(&a, &oob_basis, None).unwrap_err();
        assert_eq!(err3, RefactorFailureReason::NumericalError);
        assert!(err3.is_singular_or_numerical());
    }

    #[test]
    fn issue150_singular_then_basis_change_recovers_only_after_successful_refactor() {
        // A = [[1, 0, 1, 2], [0, 1, 0, 1]]
        let a = dense_to_csc(&[vec![1.0, 0.0, 1.0, 2.0], vec![0.0, 1.0, 0.0, 1.0]], 2, 4);
        let basis_init = vec![0, 1];
        let singular_basis = vec![0, 2];
        let recovered_basis = vec![3, 1];
        let mut lb = LuBasis::new(&a, &basis_init, 50).unwrap();

        // Singular refactor fails; existing LU/basis_indices remain intact.
        let err = lb
            .force_refactor_timed(&a, &singular_basis, None)
            .unwrap_err();
        assert!(matches!(err, RefactorFailureReason::SingularBasis { .. }));
        assert_eq!(lb.basis_indices, basis_init);
        assert!(!lb.is_fresh_factor_for(&basis_init));

        // An eta update alone must NOT clear current_refactor_failure.
        let mut col3 = SparseVec::from_dense(&[2.0, 1.0]);
        lb.ftran(&mut col3);
        lb.update(3, 0, &col3).unwrap();
        assert!(
            matches!(
                lb.current_refactor_failure(),
                Some(RefactorFailureReason::SingularBasis { .. })
            ),
            "update alone must not clear an unrecovered refactor failure"
        );
        // refactor_if_needed_timed with needs_refactor() == false still surfaces the unrecovered error.
        assert!(matches!(
            lb.refactor_if_needed_timed(&a, &recovered_basis, None),
            Err(RefactorFailureReason::SingularBasis { .. })
        ));

        // Full refactor on the new non-singular basis recovers validity and FTRAN accuracy.
        lb.force_refactor_timed(&a, &recovered_basis, None).unwrap();
        assert!(lb.is_current_factor_valid());
        assert!(lb.is_fresh_factor_for(&recovered_basis));
        assert!(lb.ever_singular_basis());

        let rhs = vec![5.0, 4.0];
        let mut sv = SparseVec::from_dense(&rhs);
        lb.ftran(&mut sv);
        let x = sv.to_dense();
        // B_new = [[2, 0], [1, 1]] -> x = [2.5, 1.5]
        assert_vec_near(&x, &[2.5, 1.5], 1e-10);
    }

    #[test]
    fn issue150_parallel_independent_lu_basis_instances_do_not_interfere() {
        let a = std::sync::Arc::new(dense_to_csc(
            &[vec![1.0, 0.0, 1.0], vec![0.0, 1.0, 0.0]],
            2,
            3,
        ));
        let a_fail = std::sync::Arc::clone(&a);
        let a_ok = std::sync::Arc::clone(&a);

        let t_fail = std::thread::spawn(move || {
            let mut lb = LuBasis::new(&a_fail, &[0, 1], 10).unwrap();
            let past = Instant::now() - std::time::Duration::from_secs(1);
            for _ in 0..20 {
                assert!(lb.force_refactor_timed(&a_fail, &[0, 2], None).is_err());
                assert!(lb
                    .force_refactor_timed(&a_fail, &[0, 1], Some(past))
                    .is_err());
            }
            assert!(lb.ever_singular_basis());
            assert!(lb.ever_refactor_failed());
        });

        let t_ok = std::thread::spawn(move || {
            let mut lb = LuBasis::new(&a_ok, &[0, 1], 10).unwrap();
            for _ in 0..20 {
                lb.force_refactor_timed(&a_ok, &[0, 1], None).unwrap();
                assert!(lb.is_fresh_factor_for(&[0, 1]));
                assert!(!lb.ever_refactor_failed());
                assert!(!lb.ever_singular_basis());
                let mut rhs = SparseVec::from_dense(&[3.0, 7.0]);
                lb.ftran(&mut rhs);
                assert_vec_near(&rhs.to_dense(), &[3.0, 7.0], 1e-10);
            }
        });

        t_fail.join().unwrap();
        t_ok.join().unwrap();
    }
}

#[cfg(test)]
mod context_tests;
