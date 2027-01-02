use crate::qp::ipm_core::kkt::{build_augmented_cache, AugmentedKktCache};
use crate::qp::postsolve::factor_kkt;
use crate::qp::problem::QpProblem;
use crate::SolverOptions;
use otspot_num::linalg::kkt_solver::{KktError, KktFactor};
use otspot_num::sparse::CscMatrix;

/// Keep the saddle system quasi-definite without drowning out IR corrections.
const INITIAL_DELTA: f64 = 1e-10;
/// Increase the regularizer one decade at a time, up to 1e-4.
const REGULARIZATION_GROWTH: f64 = 10.;
/// Number of decades between the initial and final regularization.
const RETRIES: usize = 6;
/// Proximity used when penalizing motion away from active bounds.
const ACTIVE_TOL: f64 = 1e-8;
/// Penalize active-variable corrections relative to the largest diagonal.
const ACTIVE_PENALTY_RATIO: f64 = 1e8;

/// One refinement sequence on a single original problem.
pub(crate) struct SaddleSystem<'a> {
    problem: &'a QpProblem,
    cached: Option<(Vec<bool>, KktFactor)>,
}

impl<'a> SaddleSystem<'a> {
    pub(crate) fn new(problem: &'a QpProblem) -> Self {
        Self {
            problem,
            cached: None,
        }
    }

    pub(super) fn factor(&mut self, x: &[f64], opts: &SolverOptions) -> Option<&KktFactor> {
        if opts.external_stop_requested() {
            return None;
        }
        let p = self.problem;
        let active: Vec<_> = p
            .bounds
            .iter()
            .zip(x)
            .map(|(&(l, u), &v)| (v - l).abs() < ACTIVE_TOL || (v - u).abs() < ACTIVE_TOL)
            .collect();
        if self.cached.as_ref().is_none_or(|(mask, _)| *mask != active) {
            self.cached = None;
            let factor = factor_saddle(&p.q, &p.a, &active, opts)?;
            self.cached = Some((active, factor));
        }
        self.cached.as_ref().map(|(_, f)| f)
    }
}

fn factor_saddle(
    q: &CscMatrix,
    a: &CscMatrix,
    active: &[bool],
    opts: &SolverOptions,
) -> Option<KktFactor> {
    let sigma = vec![0.; a.nrows()];
    let mut delta = INITIAL_DELTA;
    let mut perm = None;
    for _ in 0..=RETRIES {
        if opts.external_stop_requested() {
            return None;
        }
        let mut k = crate::qp::ipm_core::kkt::build_augmented_system(q, a, &sigma, delta, delta);
        if !active.is_empty() {
            let mut scale = 1.0_f64;
            let mut indices = Vec::new();
            for j in 0..k.ncols() {
                let (rows, values) = k.column(j);
                let diag = rows.binary_search(&j).ok()?;
                scale = scale.max(values[diag].abs());
                if j < active.len() && active[j] {
                    indices.push(k.col_ptr()[j] + diag);
                }
            }
            for i in indices {
                k.values_mut()[i] += scale * ACTIVE_PENALTY_RATIO;
            }
        }
        let order = perm.get_or_insert_with(|| ordering(&k, opts));
        match factor_kkt(&k, order, opts, false) {
            Ok(f) => return Some(f),
            Err(KktError::SingularOrIndefinite) => delta *= REGULARIZATION_GROWTH,
            Err(_) => return None,
        }
    }
    None
}

fn ordering(k: &CscMatrix, opts: &SolverOptions) -> Vec<usize> {
    otspot_num::linalg::amd::amd_with_deadline(k.nrows(), k.col_ptr(), k.row_ind(), opts.deadline)
}

#[derive(Clone, Copy, Default)]
pub(crate) enum FaceMode {
    #[default]
    Standard,
    Extended,
    PrimalFirst(usize),
}

/// Reuse the ordering and numeric factor until a constraint enters or leaves.
pub(crate) struct FaceSystem {
    matrix: AugmentedKktCache,
    order: Vec<usize>,
    sigma: Vec<f64>,
    factor: Option<KktFactor>,
    mode: FaceMode,
}

impl FaceSystem {
    pub(crate) fn new(q: &CscMatrix, a: &CscMatrix, mode: FaceMode, opts: &SolverOptions) -> Self {
        let matrix = build_augmented_cache(q, a);
        let mut order = ordering(matrix.matrix(), opts);
        if matches!(mode, FaceMode::PrimalFirst(_)) {
            order.sort_by_key(|&i| i >= q.nrows());
        }
        Self {
            matrix,
            order,
            sigma: vec![0.; a.nrows()],
            factor: None,
            mode,
        }
    }

    pub(crate) fn mode(&self) -> FaceMode {
        self.mode
    }

    fn retry(&mut self) -> Option<()> {
        self.factor = None;
        self.mode = match self.mode {
            FaceMode::Standard => FaceMode::Extended,
            FaceMode::Extended => {
                // On dependent rows, eliminating a -δ pivot first can create
                // huge entries of AᵀA/δ. Keep AMD order within each block.
                let n = self.order.len() - self.sigma.len();
                self.order.sort_by_key(|&i| i >= n);
                FaceMode::PrimalFirst(0)
            }
            FaceMode::PrimalFirst(i) if i < RETRIES => FaceMode::PrimalFirst(i + 1),
            _ => return None,
        };
        Some(())
    }

    pub(crate) fn solve(&mut self, rhs: &[f64], opts: &SolverOptions) -> Option<Vec<f64>> {
        let mut step = vec![0.; rhs.len()];
        loop {
            if opts.external_stop_requested() {
                return None;
            }
            let delta = match self.mode {
                FaceMode::PrimalFirst(i) => INITIAL_DELTA * REGULARIZATION_GROWTH.powi(i as i32),
                _ => INITIAL_DELTA,
            };
            let dd = !matches!(self.mode, FaceMode::Standard);
            if self.factor.is_none() {
                let k = self.matrix.materialize(&self.sigma, delta, delta);
                match factor_kkt(k, &self.order, opts, dd) {
                    Ok(f) => self.factor = Some(f),
                    Err(KktError::SingularOrIndefinite) => {
                        self.retry()?;
                        continue;
                    }
                    Err(_) => return None,
                }
            }
            let f = self.factor.as_ref()?;
            match f.solve_with_deadline(rhs, &mut step, opts.deadline) {
                Ok(()) => return Some(step),
                Err(KktError::DidNotConverge) => {}
                Err(_) => return None,
            }
            self.retry()?;
        }
    }
}
