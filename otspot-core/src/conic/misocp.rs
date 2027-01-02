//! Mixed-integer SOCP / QCQP via branch-and-bound over the conic relaxation.
//!
//! Branching adds integer variable bounds as nonnegative-orthant rows to the
//! relaxation `G x + s = h`, then re-solves with the SOCP interior-point method.

use super::equil::Equilibrator;
use super::qcqp::{to_conic, QcqpProblem};
use super::{cone, ipm, ConeSpec, ConicOptions, ConicProblem};
use crate::problem::SolveStatus;
use otspot_num::sparse::CscMatrix;

/// A mixed-integer SOCP: a base [`ConicProblem`] plus integrality on selected
/// variables with explicit (finite) bounds used to bound the search.
#[derive(Debug, Clone)]
pub struct MisocpProblem {
    /// Continuous relaxation.
    pub base: ConicProblem,
    /// Indices of integer-constrained variables.
    pub integers: Vec<usize>,
    /// Lower bounds aligned with `integers`.
    pub int_lb: Vec<f64>,
    /// Upper bounds aligned with `integers`.
    pub int_ub: Vec<f64>,
}

impl MisocpProblem {
    /// Validate `base` plus the integer branching data's consistency against
    /// it: `build_relaxation` indexes `int_lb`/`int_ub` by position and `base`
    /// by `integers[k]` with no bounds checks of its own, so a length
    /// mismatch or an out-of-range index previously indexed out of bounds and
    /// panicked (PR #25 review 38, 39) instead of failing as an ordinary
    /// invalid-input `NotSupported`.
    pub fn validate(&self) -> Result<(), String> {
        self.base.validate()?;
        validate_integer_data(self.base.n(), &self.integers, &self.int_lb, &self.int_ub)
    }
}

fn validate_integer_data(
    n: usize,
    integers: &[usize],
    int_lb: &[f64],
    int_ub: &[f64],
) -> Result<(), String> {
    if int_lb.len() != integers.len() {
        return Err(format!(
            "int_lb length {} != integers length {}",
            int_lb.len(),
            integers.len()
        ));
    }
    if int_ub.len() != integers.len() {
        return Err(format!(
            "int_ub length {} != integers length {}",
            int_ub.len(),
            integers.len()
        ));
    }
    for (k, &j) in integers.iter().enumerate() {
        if j >= n {
            return Err(format!("integers[{k}] = {j} out of range (n = {n})"));
        }
    }
    for (k, &v) in int_lb.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("int_lb[{k}] is not finite: {v}"));
        }
    }
    for (k, &v) in int_ub.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("int_ub[{k}] is not finite: {v}"));
        }
    }
    Ok(())
}

/// Result of a mixed-integer conic solve.
///
/// `status` distinguishes a proven conclusion from an inconclusive search —
/// see [`solve_misocp`] for the full state table (no incumbent × {proven,
/// node-limited, timed out, numerically failed} and incumbent × {proven,
/// node-limited/failed, timed out}).
#[derive(Debug, Clone)]
pub struct MisocpResult {
    /// Solve status; see the type-level doc for the full state table.
    pub status: SolveStatus,
    /// Best objective found.
    pub objective: f64,
    /// Best solution.
    pub x: Vec<f64>,
    /// Branch-and-bound nodes processed.
    pub nodes: usize,
}

/// Branch-and-bound configuration.
#[derive(Debug, Clone)]
pub struct BbOptions {
    /// Integrality tolerance.
    pub int_tol: f64,
    /// Node limit.
    pub max_nodes: usize,
    /// Optimality gap tolerance for pruning.
    pub gap_tol: f64,
    /// Applies throughout the search, including within node relaxations.
    /// The earlier of this and [`ConicOptions::deadline`] wins.
    pub deadline: Option<std::time::Instant>,
}

impl Default for BbOptions {
    fn default() -> Self {
        Self {
            int_tol: 1e-6,
            max_nodes: 20_000,
            gap_tol: 1e-6,
            deadline: None,
        }
    }
}

impl BbOptions {
    /// Validate option ranges the branch-and-bound loop assumes but never
    /// checks itself (PR #25 review, "Reject NaN integrality tolerances
    /// before branching"). A non-finite `int_tol` (in particular `NaN`)
    /// makes every `dist > worst` fractional-vs-integer comparison in
    /// `solve_misocp` silently `false` (`NaN` comparisons are never `true`),
    /// so the search never finds a branching variable and accepts *any*
    /// relaxation point -- however fractional -- as a proven integer-feasible
    /// incumbent.
    pub fn validate(&self) -> Result<(), String> {
        if !self.int_tol.is_finite() || self.int_tol < 0.0 {
            return Err(format!(
                "int_tol must be finite and >= 0, got {}",
                self.int_tol
            ));
        }
        if !self.gap_tol.is_finite() || self.gap_tol < 0.0 {
            return Err(format!(
                "gap_tol must be finite and >= 0, got {}",
                self.gap_tol
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
thread_local! {
    /// Test-only override of `solve_misocp`'s mid-loop deadline check
    /// (test-only, mirrors `nonconvex::RELAX_STATUS_PLAN`'s fault-injection
    /// pattern). `Some(n)` deterministically forces the deadline branch to
    /// fire once `nodes >= n`, regardless of `BbOptions::deadline` or
    /// wall-clock jitter; `None` (the default) leaves the real deadline check
    /// as the sole trigger. With no real deadline, two runs visit the same
    /// node sequence -- this lets a test reproduce "deadline hit mid-search,
    /// incumbent kept" deterministically instead of racing a wall clock
    /// against CPU/OS jitter (see `misocp_mid_search_deadline_keeps_incumbent`).
    /// `thread_local` so parallel tests cannot corrupt each other's setting.
    pub(super) static DEADLINE_AFTER_NODE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// RAII guard resetting `DEADLINE_AFTER_NODE` back to `None` on drop,
/// including on unwind (mirrors `ipm::ForceTimeoutGuard`; same manual-reset-
/// leaks-on-panic risk, since both are a `set(Some(..))` .. `set(None)` pair
/// bracketing a `solve_misocp` call in a test).
#[cfg(test)]
pub(super) struct DeadlineAfterNodeGuard;

#[cfg(test)]
impl DeadlineAfterNodeGuard {
    pub(super) fn new(after_node: usize) -> Self {
        DEADLINE_AFTER_NODE.with(|c| c.set(Some(after_node)));
        Self
    }
}

#[cfg(test)]
impl Drop for DeadlineAfterNodeGuard {
    fn drop(&mut self) {
        DEADLINE_AFTER_NODE.with(|c| c.set(None));
    }
}

#[cfg(test)]
thread_local! {
    /// Per-node relaxation-status fault injection (test-only, mirrors
    /// `nonconvex::RELAX_STATUS_PLAN`). Each visited node pops the front entry:
    /// `Some(status)` overrides the node relaxation's status and drops any
    /// certificate, so a plan entry of `Some(NumericalError)` deterministically
    /// makes that one node fail *without* a certificate (the `_ =>` arm counts
    /// it as a `numerical_failure`) regardless of the IPM's iteration numerics;
    /// `None` (or an exhausted queue) leaves the real solve untouched. This
    /// reproduces "an incumbent exists but one node failed inconclusively, so
    /// the search is not exhaustive" without calibrating a fragile per-node
    /// iteration budget. `thread_local` so parallel tests cannot corrupt each
    /// other's plan.
    pub(super) static NODE_STATUS_PLAN:
        std::cell::RefCell<std::collections::VecDeque<Option<SolveStatus>>> =
        const { std::cell::RefCell::new(std::collections::VecDeque::new()) };
}

#[cfg(test)]
thread_local! {
    /// Test-only cancel injection for the `RayVerdict::Unbounded` early-return
    /// stop check: counts calls to
    /// `test_maybe_cancel_before_unbounded_return`; once the count reaches
    /// `CANCEL_AFTER_UNBOUNDED_RETURN_COMMIT`, flips the real `cancel_flag`
    /// `AtomicBool` a test threads through `ConicOptions::cancel_flag`.
    pub(super) static UNBOUNDED_RETURN_COMMIT_COUNT: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    pub(super) static CANCEL_AFTER_UNBOUNDED_RETURN_COMMIT: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    /// Same pattern for the final-classification stop check.
    pub(super) static FINAL_CLASSIFICATION_COMMIT_COUNT: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    pub(super) static CANCEL_AFTER_FINAL_CLASSIFICATION_COMMIT: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn test_maybe_cancel_before_unbounded_return(opts: &ConicOptions) {
    let count = UNBOUNDED_RETURN_COMMIT_COUNT.with(|c| {
        c.set(c.get() + 1);
        c.get()
    });
    if CANCEL_AFTER_UNBOUNDED_RETURN_COMMIT.with(std::cell::Cell::get) == Some(count) {
        if let Some(flag) = &opts.cancel_flag {
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
fn test_maybe_cancel_before_final_classification(opts: &ConicOptions) {
    let count = FINAL_CLASSIFICATION_COMMIT_COUNT.with(|c| {
        c.set(c.get() + 1);
        c.get()
    });
    if CANCEL_AFTER_FINAL_CLASSIFICATION_COMMIT.with(std::cell::Cell::get) == Some(count) {
        if let Some(flag) = &opts.cancel_flag {
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Stop check for the `RayVerdict::Unbounded` direct-return site,
/// factored out so the call site is a single condition instead of a
/// `#[cfg(test)]` hook line plus the real check.
fn should_stop_before_unbounded_return(opts: &ConicOptions) -> bool {
    #[cfg(test)]
    test_maybe_cancel_before_unbounded_return(opts);
    opts.stop_requested()
}

/// Insert ±1 rows directly into the original CSC. A triplet round trip
/// would drop small, nonzero coefficients before verification.
fn insert_rows(base: &CscMatrix, at: usize, cols: Vec<usize>, vals: Vec<f64>) -> CscMatrix {
    let count = cols.len();
    if count == 0 {
        return base.clone();
    }
    // Each inserted row contains one nonzero, in the supplied column.
    let border = CscMatrix::from_raw_parts(base.ncols(), count, (0..=count).collect(), cols, vals)
        .transpose();
    let mut ptr = Vec::with_capacity(base.ncols() + 1);
    let mut rows = Vec::with_capacity(base.nnz() + count);
    let mut values = Vec::with_capacity(base.nnz() + count);
    ptr.push(0);
    for j in 0..base.ncols() {
        let (ri, v) = base.column(j);
        let (extra, coeff) = border.column(j);
        let split = ri.partition_point(|&r| r < at);
        rows.extend_from_slice(&ri[..split]);
        rows.extend(extra.iter().map(|r| r + at));
        rows.extend(ri[split..].iter().map(|r| r + count));
        values.extend_from_slice(&v[..split]);
        values.extend_from_slice(coeff);
        values.extend_from_slice(&v[split..]);
        ptr.push(rows.len());
    }
    CscMatrix::from_raw_parts(base.nrows() + count, base.ncols(), ptr, rows, values)
}

/// Build a relaxation with per-node integer bounds `[lb_j, ub_j]`. Strict
/// bounds are appended as orthant rows (kept contiguous before the SOC
/// blocks); a fixed variable (`lb_j == ub_j`) becomes an equality row
/// `x_j = lb_j` instead — the row pair `x_j <= v`, `-x_j <= -v` has no
/// strictly feasible slack, which stalls the interior-point method.
///
/// Constructs the new `G`/`A` directly from `base`'s CSC nonzeros
/// (`O(nnz(base.g) + nnz(base.a) + border rows)`) instead of densifying
/// `base` to `Vec<Vec<f64>>` and re-extracting the nonzeros — every
/// branch-and-bound node calls this, so an `O(n*m)` dense pass here repeats
/// at every node and dominates B&B memory on any large MISOCP regardless of
/// how few integer variables are actually being branched on (see
/// `otspot-core/tests/memory_budget.rs`'s MISOCP route fence).
fn build_relaxation(
    base: &ConicProblem,
    lb: &[f64],
    ub: &[f64],
    integers: &[usize],
) -> ConicProblem {
    let l = base.cone.l;
    let mut b = base.b.clone();
    let mut h = base.h[..l].to_vec();
    let mut fixed = Vec::new();
    let mut bounds = Vec::new();
    for (k, &j) in integers.iter().enumerate() {
        if lb[k] == ub[k] {
            fixed.push(j);
            b.push(lb[k]);
        } else {
            bounds.extend([j, j]);
            h.extend([ub[k], -lb[k]]);
        }
    }
    let new_l = h.len();
    h.extend_from_slice(&base.h[l..]);
    let ones = vec![1.; fixed.len()];
    let signs = [1., -1.].repeat(bounds.len() / 2);
    let a = insert_rows(&base.a, base.p(), fixed, ones);
    let g = insert_rows(&base.g, l, bounds, signs);

    ConicProblem {
        c: base.c.clone(),
        a,
        b,
        g,
        h,
        cone: ConeSpec {
            l: new_l,
            soc: base.cone.soc.clone(),
            extra: base.cone.extra.clone(),
        },
    }
}

/// Reuse the root Ruiz sweeps. A new row ±x_j has scale 1/d_j so its
/// coefficient stays at unit magnitude in the scaled node.
fn solve_node(
    prob: &MisocpProblem,
    lb: &[f64],
    ub: &[f64],
    root: &Equilibrator,
    opts: &ConicOptions,
    memory: otspot_num::SolveContext,
) -> super::ConicResult {
    let raw = build_relaxation(&prob.base, lb, ub, &prob.integers);
    let l = prob.base.cone.l;
    let mut eq = Equilibrator {
        d: root.d.clone(),
        e_a: root.e_a.clone(),
        e_g: root.e_g[..l].to_vec(),
        sigma_c: root.sigma_c,
    };
    for (k, &j) in prob.integers.iter().enumerate() {
        let scale = root.d[j].recip();
        if lb[k] == ub[k] {
            eq.e_a.push(scale);
        } else {
            eq.e_g.extend([scale; 2]);
        }
    }
    eq.e_g.extend_from_slice(&root.e_g[l..]);
    let scaled = eq.scale_problem(&raw);
    // Node relaxations need the plain data-driven start (no Mehrotra balancing).
    let result = ipm::solve_in_context(&scaled, opts, false, memory, (&raw, &eq));
    eq.unscale_result(&raw, opts.tol, result)
}

/// How a node's integer bounds relate to a verified improving ray on its
/// relaxation, decided purely from `(lb, ub)` — no solver call needed, which
/// keeps this independently unit-testable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum RayVerdict {
    /// Every integer is fixed (`lb[k] == ub[k]`) *to an integer value*
    /// (within `int_tol` of a whole number): the ray certifies the
    /// mixed-integer problem unbounded. The fixing rows `build_relaxation`
    /// emits force the ray's component on every integer to ~0, so following
    /// it from a feasible node point drives `c^T x` to -infinity while each
    /// integer keeps its (integral) fixed value — the ray stays inside the
    /// mixed-integer feasible set, not just the relaxation's.
    Unbounded,
    /// Integer `k` is fixed (`lb[k] == ub[k]`) at a non-integer value: the
    /// equality this pins in `build_relaxation` admits no integer point at
    /// all, regardless of the ray, so the node is infeasible.
    FixedNonInteger,
    /// Integer `k` is still free (`lb[k] != ub[k]`): the ray says nothing
    /// about its integrality, so it must be bisected before any conclusion.
    /// `k` is the first free integer by index — unlike the fractional-point
    /// `Optimal` case there is no "widest gap" to prioritize, since any ray
    /// already certifies the relaxation's objective unbounded.
    Bisect(usize),
}

/// Classify a node against a verified improving ray on its relaxation.
///
/// `lb[k] == ub[k]` alone is not proof that node point `k` carries an
/// integer value: `MisocpProblem` is public with no constructor, so a caller
/// can hand `solve_misocp` a root `int_lb[k] == int_ub[k] == 0.5` directly
/// (branching itself never produces a fractional fixed bound — every
/// bisection bound in `solve_misocp` is a `floor`/`ceil`, always
/// integer-valued), and the "fixed" value must still be checked for
/// integrality itself (Codex review R3, "fractional fixed integer from a
/// fake Unbounded proof").
pub(super) fn classify_ray_node(lb: &[f64], ub: &[f64], int_tol: f64) -> RayVerdict {
    let fixed_at_non_integer = (0..lb.len()).any(|k| {
        if lb[k] != ub[k] {
            return false;
        }
        let frac = lb[k] - lb[k].floor();
        frac.min(1.0 - frac) > int_tol
    });
    if fixed_at_non_integer {
        return RayVerdict::FixedNonInteger;
    }
    match (0..lb.len()).find(|&k| lb[k] != ub[k]) {
        Some(k) => RayVerdict::Bisect(k),
        None => RayVerdict::Unbounded,
    }
}

/// Both children must strictly shrink the parent and retain every integer.
/// A rounded endpoint or an unrepresentable successor cannot certify a split.
fn split_node(
    stack: &mut Vec<(Vec<f64>, Vec<f64>)>,
    lb: &[f64],
    ub: &[f64],
    k: usize,
    value: f64,
) -> bool {
    let (lo, hi) = (lb[k], ub[k]);
    let cut = if value > lo && value < hi && value.fract() != 0. {
        value.floor()
    } else {
        lo.midpoint(hi).floor()
    };
    let next = cut + 1.;
    if !(lo <= cut && next <= hi && next - cut == 1.) {
        return false;
    }
    let mut down = ub.to_vec();
    down[k] = cut;
    let mut up = lb.to_vec();
    up[k] = next;
    stack.push((lb.to_vec(), down));
    stack.push((up, ub.to_vec()));
    true
}

fn rounded_candidate(
    prob: &MisocpProblem,
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    int_tol: f64,
    tol: f64,
) -> Option<(Vec<f64>, f64)> {
    let mut rounded = x.to_vec();
    for (k, &j) in prob.integers.iter().enumerate() {
        let value = x[j].round();
        if (value - x[j]).abs() > int_tol || value < lb[k] || value > ub[k] {
            return None;
        }
        rounded[j] = value;
    }
    if !conic_feasible(&prob.base, &rounded, tol) {
        return None;
    }
    let objective = super::optimality::dot(&prob.base.c, &rounded);
    objective.is_finite().then_some((rounded, objective))
}

/// Solve a mixed-integer SOCP by branch-and-bound (depth-first, best-bound
/// pruning). Minimises `c^T x`.
///
/// Convexity caveat: [`MisocpProblem`] carries no `convexity_unproven` flag, so
/// this entry point cannot detect a base problem whose SOC blocks came from a
/// clamped (only-approximate) QCQP Cholesky. Both callers gate that upstream
/// ([`solve_miqcp`] and the Model layer refuse a clamped result before building
/// the `MisocpProblem`); a future direct caller must perform the same check.
///
/// Infeasibility requires a Farkas certificate or an empty integer domain.
/// A verified improving ray proves unboundedness only after all integer
/// variables are fixed at integer values. Otherwise the search branches.
/// Unresolved nodes prevent an optimality or infeasibility claim.
/// A budget stop retains the verified integer incumbent when available.
pub fn solve_misocp(prob: &MisocpProblem, opts: &ConicOptions, bb: &BbOptions) -> MisocpResult {
    solve_misocp_with_context(prob, opts, bb, &opts.search_context())
}

/// Share the parent's limits across all relaxations.
pub fn solve_misocp_with_context(
    prob: &MisocpProblem,
    opts: &ConicOptions,
    bb: &BbOptions,
    parent: &otspot_num::SolveContext,
) -> MisocpResult {
    match admit_search(prob.validate(), opts, bb, parent) {
        Ok((opts, control)) => solve_misocp_admitted(prob, &opts, bb, &control),
        Err(result) => result,
    }
}

fn empty_search(status: SolveStatus) -> MisocpResult {
    let objective = if matches!(status, SolveStatus::NotSupported(_)) {
        f64::NAN
    } else {
        f64::INFINITY
    };
    MisocpResult {
        status,
        objective,
        x: vec![],
        nodes: 0,
    }
}

fn admit_search(
    valid: Result<(), String>,
    opts: &ConicOptions,
    bb: &BbOptions,
    parent: &otspot_num::SolveContext,
) -> Result<(ConicOptions, crate::SolverOptions), MisocpResult> {
    valid
        .and_then(|()| bb.validate())
        .map_err(|e| empty_search(SolveStatus::NotSupported(e)))?;
    let mut search = opts.clone();
    search.deadline = opts.deadline.into_iter().chain(bb.deadline).min();
    let control = search.admit(parent).map_err(empty_search)?;
    Ok((search, control))
}

fn solve_misocp_admitted(
    prob: &MisocpProblem,
    opts: &ConicOptions,
    bb: &BbOptions,
    control: &crate::SolverOptions,
) -> MisocpResult {
    if let Some(status) = control.stop_status() {
        return empty_search(status);
    }
    let mut incumbent_obj = f64::INFINITY;
    let mut incumbent_x: Vec<f64> = Vec::new();
    let mut nodes = 0usize;
    let mut node_limited = false;
    let mut timed_out = false;
    let mut numerical_failures = 0usize;

    let equil = Equilibrator::compute(&prob.base);

    // Stack of (lb, ub) per integer, kept in *original* units (integrality
    // and fractional branching are properties of `x_j`, not the scaled
    // `x_j / d[j]`).
    let lb: Vec<_> = prob.int_lb.iter().map(|v| v.ceil()).collect();
    let ub: Vec<_> = prob.int_ub.iter().map(|v| v.floor()).collect();
    let mut stack = Vec::new();
    if lb.iter().zip(&ub).all(|(l, u)| l <= u) {
        stack.push((lb, ub));
    }

    while let Some((lb, ub)) = stack.pop() {
        let deadline_hit = control.external_stop_requested();
        // Test-only: force the same branch deterministically at a chosen
        // node count instead of a wall-clock instant (see `DEADLINE_AFTER_NODE`).
        #[cfg(test)]
        let deadline_hit =
            deadline_hit || DEADLINE_AFTER_NODE.with(|c| c.get().is_some_and(|n| nodes >= n));
        if deadline_hit {
            timed_out = true;
            break;
        }
        if nodes >= bb.max_nodes || control.remaining_work() == Some(0) {
            node_limited = true;
            break;
        }
        nodes += 1;
        let node = control
            .kkt_context()
            .child(otspot_num::ScopeBudget::new().with_work_limit(opts.max_iter as u64));
        #[cfg_attr(not(test), allow(unused_mut))]
        let mut res = solve_node(prob, &lb, &ub, &equil, opts, node);
        // Test-only: force this node's status (dropping certificates) to inject
        // a deterministic, non-certificate node failure (see `NODE_STATUS_PLAN`).
        #[cfg(test)]
        if let Some(forced) = NODE_STATUS_PLAN
            .with(|p| p.borrow_mut().pop_front())
            .flatten()
        {
            res.status = forced;
            res.infeas_cert = None;
            res.primal_ray = None;
        }
        match res.status {
            SolveStatus::ResourceExhausted => {
                return MisocpResult {
                    status: if control.external_stop_requested() {
                        SolveStatus::Timeout
                    } else {
                        SolveStatus::ResourceExhausted
                    },
                    objective: incumbent_obj,
                    x: incumbent_x,
                    nodes,
                }
            }
            SolveStatus::MaxIterations if control.remaining_work() == Some(0) => {
                node_limited = true;
                break;
            }
            SolveStatus::Optimal => {}
            SolveStatus::Unbounded if res.primal_ray.is_some() => {
                // A verified ray certifies the *relaxation* unbounded, not the
                // mixed-integer problem: an equality elsewhere can pin an
                // "integer" variable to a fractional value while the
                // integrality-blind relaxation stays unbounded. `RayVerdict`
                // resolves which of the three cases this node is.
                match classify_ray_node(&lb, &ub, bb.int_tol) {
                    RayVerdict::Unbounded => {
                        // 証明受理直前の stop check: 関数 doc の contract 参照
                        // (この分岐は直接 return するため通常の node-top
                        // チェックの機会がない, )。
                        if should_stop_before_unbounded_return(opts)
                            || control.external_stop_requested()
                        {
                            timed_out = true;
                            break;
                        }
                        return MisocpResult {
                            status: SolveStatus::Unbounded,
                            objective: f64::NEG_INFINITY,
                            x: vec![],
                            nodes,
                        };
                    }
                    RayVerdict::FixedNonInteger => continue, // proven: no integer point here
                    RayVerdict::Bisect(k) => {
                        if !split_node(&mut stack, &lb, &ub, k, lb[k].midpoint(ub[k])) {
                            numerical_failures += 1;
                        }
                        continue;
                    }
                }
            }
            SolveStatus::Infeasible if res.infeas_cert.is_some() => continue, // proven: prune
            SolveStatus::Timeout => {
                timed_out = true;
                break;
            }
            _ => {
                // Unproven Infeasible, NumericalError, MaxIterations, NotSupported, …:
                // no certified conclusion. Prune (can't branch on an untrustworthy
                // point) but flag the search as inconclusive.
                numerical_failures += 1;
                continue;
            }
        }
        // Bound pruning.
        if res.objective >= incumbent_obj - bb.gap_tol {
            continue;
        }
        // Only an unfixed coordinate can make progress, even if the
        // largest rounding error belongs to a fixed coordinate.
        let mut branch = None;
        let mut worst = 0.;
        for (k, &j) in prob.integers.iter().enumerate() {
            let v = res.x[j];
            let dist = (v - v.round()).abs();
            if lb[k] < ub[k] && (branch.is_none() || dist > worst) {
                worst = dist;
                branch = Some((k, v));
            }
        }
        if worst <= bb.int_tol {
            if let Some((rounded, objective)) =
                rounded_candidate(prob, &res.x, &lb, &ub, bb.int_tol, opts.tol)
            {
                if objective < incumbent_obj {
                    incumbent_obj = objective;
                    incumbent_x = rounded;
                }
                // Feasible rounding gives an incumbent but can lose more than
                // gap_tol in objective, leaving the relaxation bound open.
                if res.objective >= incumbent_obj - bb.gap_tol {
                    continue;
                }
            }
        }
        if !branch.is_some_and(|(k, v)| split_node(&mut stack, &lb, &ub, k, v)) {
            numerical_failures += 1;
        }
    }

    #[cfg(test)]
    test_maybe_cancel_before_final_classification(opts);
    let timed_out = timed_out || control.external_stop_requested();

    let proven = !timed_out && !node_limited && numerical_failures == 0;

    if !incumbent_obj.is_finite() {
        let status = if timed_out {
            SolveStatus::Timeout
        } else if node_limited {
            SolveStatus::MaxIterations
        } else if numerical_failures > 0 {
            SolveStatus::NumericalError
        } else {
            debug_assert!(proven);
            SolveStatus::Infeasible
        };
        return MisocpResult {
            status,
            objective: f64::INFINITY,
            x: vec![],
            nodes,
        };
    }
    MisocpResult {
        status: if timed_out {
            SolveStatus::Timeout
        } else if proven {
            SolveStatus::Optimal
        } else {
            SolveStatus::SuboptimalSolution
        },
        objective: incumbent_obj,
        x: incumbent_x,
        nodes,
    }
}

fn conic_feasible(problem: &ConicProblem, x: &[f64], tol: f64) -> bool {
    super::optimality::primal_feasible(problem, &cone::Blocks::new(&problem.cone), x, None, tol)
}

/// Solve a mixed-integer QCQP: reformulate to a conic problem and run the
/// mixed-integer SOCP branch-and-bound. `integers` index the original QCQP
/// variables (`0..qp.n`); `lb`/`ub` are aligned finite bounds.
pub fn solve_miqcp(
    qp: &QcqpProblem,
    integers: &[usize],
    lb: &[f64],
    ub: &[f64],
    opts: &ConicOptions,
    bb: &BbOptions,
) -> MisocpResult {
    solve_miqcp_with_context(qp, integers, lb, ub, opts, bb, &opts.search_context())
}

/// Convert the QCQP and solve under one shared search budget.
pub fn solve_miqcp_with_context(
    qp: &QcqpProblem,
    integers: &[usize],
    lb: &[f64],
    ub: &[f64],
    opts: &ConicOptions,
    bb: &BbOptions,
    parent: &otspot_num::SolveContext,
) -> MisocpResult {
    let valid =
        super::qcqp::validate_dims(qp).and_then(|()| validate_integer_data(qp.n, integers, lb, ub));
    let (opts, control) = match admit_search(valid, opts, bb, parent) {
        Ok(admitted) => admitted,
        Err(result) => return result,
    };
    let (base, _nvar, convexity_unproven) = match to_conic(qp) {
        Ok(v) => v,
        Err(e) => return empty_search(SolveStatus::NotSupported(e)),
    };
    // Branch-and-bound soundness requires every node's conic relaxation to be
    // a *valid* relaxation of the QCQP: bounds and pruning all rest on it. When
    // `to_conic` clamped a negative jitter-band pivot (`convexity_unproven`),
    // the reformulation is only approximate, so every node's dual bound is
    // untrustworthy and no prune/incumbent-bound is sound. There is no
    // mixed-integer spatial fallback wired here, so refuse rather than certify
    // an unproven bound — matching the continuous route's
    // `is_clean_convex_outcome` gate and the SOC-constrained Model path, both
    // of which reject `convexity_unproven` for the same reason.
    if convexity_unproven {
        return MisocpResult {
            status: SolveStatus::NotSupported(
                "MIQCP has an indefinite (Cholesky jitter-band) quadratic; the \
                 conic relaxation is only approximate, so branch-and-bound bounds \
                 are not sound"
                    .to_string(),
            ),
            objective: f64::NAN,
            x: vec![],
            nodes: 0,
        };
    }
    if let Err(e) = base.validate() {
        return empty_search(SolveStatus::NotSupported(e));
    }
    let mp = MisocpProblem {
        base,
        integers: integers.to_vec(),
        int_lb: lb.to_vec(),
        int_ub: ub.to_vec(),
    };
    let mut res = solve_misocp_admitted(&mp, &opts, bb, &control);
    // Truncate epigraph variable if present.
    if res.x.len() > qp.n {
        res.x.truncate(qp.n);
    }
    // Recompute the true QCQP objective from `x` rather than trusting the
    // conic relaxation's `objective` (PR #25 review 29): when the objective
    // is quadratic, `to_conic` minimizes an epigraph variable `t` bounding
    // `(1/2) x^T P0 x + q0^T x`, and the reported conic objective is that `t`,
    // not the caller's literal `P0`/`q0` evaluated at `x`. On a node-limited
    // or timed-out incumbent the two can differ, so recomputing from `x` — as
    // the continuous `solve_qcqp` entry point already does — keeps the MISOCP
    // and continuous/MIQCP-objective conventions aligned. (Clamped/`unproven`
    // reformulations are refused above, so `t` here is always an exact-PSD
    // epigraph bound rather than a clamped-curvature one.)
    if !res.x.is_empty() {
        res.objective = qcqp_true_objective(qp, &res.x);
    }
    res
}

/// Independent recomputation of `(1/2) x^T P0 x + q0^T x` from the caller's
/// literal `QcqpProblem` data (not the conic epigraph variable -- see
/// `solve_miqcp`).
fn qcqp_true_objective(qp: &QcqpProblem, x: &[f64]) -> f64 {
    let mut obj: f64 = qp.q0.iter().zip(x).map(|(q, xi)| q * xi).sum();
    if let Some(p0) = &qp.p0 {
        let px = p0.mat_vec_mul(x).expect(
            "p0.ncols() == x.len() == qp.n: guaranteed by to_conic's validate_dims, \
             which solve_miqcp() always runs, giving p0.ncols() == qp.n. \
             solve_misocp's x is always either empty or >= qp.n long (the SOCP \
             relaxation retains at least the qp.n original columns); the \
             is_empty() guard at the call site (solve_miqcp) skips the empty \
             case, and its conditional truncate (only fires when len > qp.n) \
             brings any longer x down to exactly qp.n",
        );
        obj += 0.5 * x.iter().zip(&px).map(|(xi, pxi)| xi * pxi).sum::<f64>();
    }
    obj
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounded_incumbent_does_not_close_an_open_relaxation_gap() {
        // min y - 10x, y >= max(0, 11(x-1/8)). The relaxation at x=1/8
        // rounds feasibly to x=0 (cost 0), but x=1 gives cost -3/8.
        let problem = MisocpProblem {
            base: ConicProblem {
                c: vec![-10., 1.],
                a: CscMatrix::new(0, 2),
                b: vec![],
                g: csc(&[vec![0., -1.], vec![11., -1.]], 2, 2),
                h: vec![0., 11. / 8.],
                cone: ConeSpec {
                    l: 2,
                    soc: vec![],
                    extra: vec![],
                },
            },
            integers: vec![0],
            int_lb: vec![0.],
            int_ub: vec![1.],
        };
        let bb = BbOptions {
            int_tol: 0.2,
            ..BbOptions::default()
        };
        let res = solve_misocp(&problem, &ConicOptions::default(), &bb);
        assert_eq!(res.status, SolveStatus::Optimal, "{res:?}");
        assert_eq!(res.nodes, 3);
        assert_eq!(res.x[0], 1.);
        assert!((res.objective + 3. / 8.).abs() < bb.gap_tol, "{res:?}");
    }

    #[test]
    fn fixed_rounding_with_an_open_gap_keeps_only_an_incumbent() {
        // min -x, x fixed at 0 and x <= 1. The regularized initial solve
        // gives x = delta / (1 + delta + delta²) > 0, within IPM tolerance.
        // Rounding back to zero raises the objective above the node bound.
        let problem = MisocpProblem {
            base: ConicProblem {
                c: vec![-1.],
                a: CscMatrix::new(0, 1),
                b: vec![],
                g: CscMatrix::identity(1),
                h: vec![1.],
                cone: ConeSpec {
                    l: 1,
                    soc: vec![],
                    extra: vec![],
                },
            },
            integers: vec![0],
            int_lb: vec![0.],
            int_ub: vec![0.],
        };
        let bb = BbOptions {
            gap_tol: 0.,
            ..BbOptions::default()
        };
        let res = solve_misocp(&problem, &ConicOptions::default(), &bb);
        assert_eq!(res.status, SolveStatus::SuboptimalSolution, "{res:?}");
        assert_eq!(res.nodes, 1);
        assert_eq!(res.x, [0.]);
        assert_eq!(res.objective, 0.);
    }

    #[test]
    fn integer_rounding_cannot_cross_a_fractional_domain_endpoint() {
        let mut problem = MisocpProblem {
            base: ConicProblem {
                c: vec![1.],
                a: CscMatrix::new(0, 1),
                b: vec![],
                g: CscMatrix::identity(1),
                h: vec![2.],
                cone: ConeSpec {
                    l: 1,
                    soc: vec![],
                    extra: vec![],
                },
            },
            integers: vec![0],
            int_lb: vec![5e-7],
            int_ub: vec![1.],
        };
        let opts = ConicOptions::default();
        let bb = BbOptions::default();
        let res = solve_misocp(&problem, &opts, &bb);
        assert_eq!(res.status, SolveStatus::Optimal, "{res:?}");
        assert_eq!(res.x, [1.]);
        problem.int_ub[0] = 1. - 5e-7;
        let empty = solve_misocp(&problem, &opts, &bb);
        assert_eq!(empty.status, SolveStatus::Infeasible);
        assert!(empty.x.is_empty());
        assert_eq!(empty.nodes, 0);
    }

    #[test]
    fn node_split_requires_distinct_adjacent_integer_endpoints() {
        let mut stack = Vec::new();
        let large = 2_f64.powi(54);
        assert!(!split_node(&mut stack, &[large], &[large + 4.], 0, large));
        assert!(!split_node(&mut stack, &[1.], &[1.], 0, 1.));
        assert!(stack.is_empty());
        assert!(split_node(&mut stack, &[0.], &[1.], 0, 0.));
        assert_eq!(stack, [(vec![0.], vec![0.]), (vec![1.], vec![1.])]);
    }

    #[test]
    fn rounded_candidate_uses_the_same_relative_soc_check_as_the_ipm() {
        let base = ConicProblem {
            c: vec![0.],
            a: CscMatrix::new(0, 1),
            b: vec![],
            g: CscMatrix::new(2, 1),
            h: vec![1e6, 1e6 + 0.5],
            cone: ConeSpec {
                l: 0,
                soc: vec![2],
                extra: vec![],
            },
        };
        assert!(conic_feasible(&base, &[0.], 1e-6));
        assert!(!conic_feasible(&base, &[0.], 1e-7));
    }

    #[test]
    fn node_rows_preserve_tiny_coefficients_across_fixed_and_bound_insertions() {
        let tiny = f64::EPSILON;
        let base = ConicProblem {
            c: vec![0.; 2],
            a: CscMatrix::from_raw_parts(1, 2, vec![0, 1, 1], vec![0], vec![tiny]),
            b: vec![3.],
            g: CscMatrix::from_raw_parts(3, 2, vec![0, 2, 3], vec![0, 2, 1], vec![tiny, -tiny, 1.]),
            h: vec![4., 5., 6.],
            cone: ConeSpec {
                l: 1,
                soc: vec![2],
                extra: vec![],
            },
        };
        // Fix x1 = 2 and insert -1 <= x0 <= 4 between the orthant and SOC.
        let node = build_relaxation(&base, &[2., -1.], &[2., 4.], &[1, 0]);
        assert_eq!(node.b, [3., 2.]);
        assert_eq!(node.a.to_dense_rows(), [vec![tiny, 0.], vec![0., 1.]]);
        assert_eq!(node.h, [4., 4., 1., 5., 6.]);
        assert_eq!(node.cone.l, 3);
        assert_eq!(node.cone.soc, [2]);
        assert_eq!(
            node.g.to_dense_rows(),
            [
                vec![tiny, 0.],
                vec![1., 0.],
                vec![-1., 0.],
                vec![0., 1.],
                vec![-tiny, 0.]
            ]
        );
    }

    /// 等式行の `A·x` が overflow (`1e308·2 + (-1e308)·2 = inf + -inf = NaN`)
    /// した点を「実行可能」と誤認する欠陥を検証。
    /// 手計算オラクル: `(NaN - 0).abs() <= tol` は常偽 → bad → infeasible が正。
    /// sentinel: 等式比較を `(lhs - rhs).abs() > tol` に戻すと NaN が素通りし
    /// conic 行 (空) も真で true を返し FAIL。
    #[test]
    fn conic_feasible_rejects_nan_equality_activity() {
        let prob = ConicProblem {
            c: vec![1.0, 1.0],
            a: CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1e308, -1e308], 1, 2).unwrap(),
            b: vec![0.0],
            g: CscMatrix::from_triplets(&[], &[], &[], 0, 2).unwrap(),
            h: vec![],
            cone: ConeSpec {
                l: 0,
                soc: vec![],
                extra: vec![],
            },
        };
        assert!(
            !conic_feasible(&prob, &[2.0, 2.0], 1e-9),
            "A·x overflows to NaN (inf + -inf): must fail closed"
        );
    }

    /// Independent oracle for `classify_ray_node`: every case hand-verified
    /// against the doc's own definition (fixed = `lb[k] == ub[k]`; fixed to an
    /// integer = additionally within `int_tol` of a whole number).
    ///
    /// Getting a clean `Unbounded`-with-certified-ray relaxation out of the
    /// real IPM for a node fixed at a *non-integer* value via an equality row
    /// turns out to be numerically unreliable in isolation (confirmed by
    /// direct experiment: the same tiny unbounded-LP-plus-equality-fix shape
    /// that reaches a clean ray at `lb == ub == 0.0` in 2 iterations instead
    /// hits `NumericalError` at `lb == ub == {0.3, 0.5, 1.0, -0.5}` after 156
    /// -- an orthogonal solver-numerics limitation, not this classification
    /// logic), so the fix is verified here directly against its true units
    /// (`lb`/`ub`/`int_tol`) rather than by fishing for solver conditions
    /// that reach it. `unbounded_ray_with_all_integers_already_fixed_keeps_x_empty`
    /// (conic/tests.rs) is the wiring/integration check for the `Unbounded`
    /// verdict on the one case the IPM does reach cleanly (fixed at `0.0`).
    #[test]
    fn classify_ray_node_cases() {
        // No integers at all: trivially all fixed (vacuous), unbounded.
        assert_eq!(classify_ray_node(&[], &[], 1e-6), RayVerdict::Unbounded);
        // Single integer, free: must bisect it.
        assert_eq!(
            classify_ray_node(&[0.0], &[1.0], 1e-6),
            RayVerdict::Bisect(0)
        );
        // Single integer, fixed at an integer value: certified unbounded.
        assert_eq!(
            classify_ray_node(&[3.0], &[3.0], 1e-6),
            RayVerdict::Unbounded
        );
        assert_eq!(
            classify_ray_node(&[0.0], &[0.0], 1e-6),
            RayVerdict::Unbounded
        );
        assert_eq!(
            classify_ray_node(&[-2.0], &[-2.0], 1e-6),
            RayVerdict::Unbounded
        );
        // Single integer, fixed at a non-integer value: no integer point
        // exists in this node regardless of the ray -- this is the exact bug
        // (Codex review R3, misocp.rs:451): the pre-fix `lb[k] != ub[k]`-only
        // check would find nothing here and fall through to `Unbounded`.
        assert_eq!(
            classify_ray_node(&[0.5], &[0.5], 1e-6),
            RayVerdict::FixedNonInteger
        );
        assert_eq!(
            classify_ray_node(&[-1.25], &[-1.25], 1e-6),
            RayVerdict::FixedNonInteger
        );
        // Within `int_tol` of an integer counts as fixed-to-integer, not
        // fixed-non-integer (matches the tolerance semantics used by the
        // "most fractional" branch-selection loop elsewhere in this file).
        assert_eq!(
            classify_ray_node(&[2.0 + 1e-9], &[2.0 + 1e-9], 1e-6),
            RayVerdict::Unbounded
        );
        // Multiple integers: an earlier properly-fixed-integer index does not
        // mask a later free index.
        assert_eq!(
            classify_ray_node(&[1.0, 0.0], &[1.0, 5.0], 1e-6),
            RayVerdict::Bisect(1)
        );
        // Multiple integers: a fixed-non-integer anywhere takes priority over
        // bisecting a different free integer -- the node has no integer point
        // at all once any coordinate is pinned off-lattice, so there is
        // nothing bisecting the free one could recover.
        assert_eq!(
            classify_ray_node(&[1.0, 0.5], &[1.0, 0.5], 1e-6),
            RayVerdict::FixedNonInteger
        );
        assert_eq!(
            classify_ray_node(&[0.5, 0.0], &[0.5, 3.0], 1e-6),
            RayVerdict::FixedNonInteger
        );
    }

    /// `p0` is 3x3 but `qp.n`/`x.len()` is 2, bypassing `to_conic`'s
    /// `validate_dims`. Must panic, not silently zero-fill; reverting to the
    /// old zero-fill-on-Err fallback makes this FAIL.
    #[test]
    #[should_panic(expected = "p0.ncols() == x.len() == qp.n")]
    fn qcqp_true_objective_panics_on_dimension_mismatch() {
        let qp = QcqpProblem {
            n: 2,
            p0: Some(
                CscMatrix::from_triplets(&[0, 1, 2], &[0, 1, 2], &[1.0, 1.0, 1.0], 3, 3).unwrap(),
            ),
            q0: vec![0.0, 0.0],
            quad: vec![],
            g_lin: CscMatrix::new(0, 2),
            h_lin: vec![],
            a_eq: CscMatrix::new(0, 2),
            b_eq: vec![],
        };
        let x = vec![1.0, 2.0];
        let _ = qcqp_true_objective(&qp, &x);
    }

    /// Pre-fix reference: densify `base.g`/`base.a` to `Vec<Vec<f64>>`, build
    /// the bound/fixing rows as dense row vectors, then re-extract nonzeros
    /// into a fresh `CscMatrix`. This is the exact algorithm `build_relaxation`
    /// used before the sparse rewrite (O(n*m) per B&B node); it is kept here,
    /// self-contained, purely as an independent oracle for
    /// `build_relaxation_matches_dense_reference` below -- production code
    /// must never call this again.
    fn reference_dense_build_relaxation(
        base: &ConicProblem,
        lb: &[f64],
        ub: &[f64],
        integers: &[usize],
    ) -> ConicProblem {
        fn dense(a: &CscMatrix) -> Vec<Vec<f64>> {
            let mut d = vec![vec![0.0; a.ncols()]; a.nrows()];
            let cp = a.col_ptr();
            let ri = a.row_ind();
            let va = a.values();
            for j in 0..a.ncols() {
                for k in cp[j]..cp[j + 1] {
                    d[ri[k]][j] = va[k];
                }
            }
            d
        }

        let n = base.n();
        let gd = dense(&base.g);
        let l = base.cone.l;
        let mut rows: Vec<Vec<f64>> = Vec::new();
        let mut h: Vec<f64> = Vec::new();
        for i in 0..l {
            rows.push(gd[i].clone());
            h.push(base.h[i]);
        }
        let ad = dense(&base.a);
        let mut eq_rows: Vec<Vec<f64>> = ad.to_vec();
        let mut b = base.b.clone();
        for (k, &j) in integers.iter().enumerate() {
            if lb[k] == ub[k] {
                let mut r = vec![0.0; n];
                r[j] = 1.0;
                eq_rows.push(r);
                b.push(lb[k]);
                continue;
            }
            let mut r = vec![0.0; n];
            r[j] = 1.0;
            rows.push(r);
            h.push(ub[k]);
            let mut r2 = vec![0.0; n];
            r2[j] = -1.0;
            rows.push(r2);
            h.push(-lb[k]);
        }
        let new_l = rows.len();
        for i in l..base.m() {
            rows.push(gd[i].clone());
            h.push(base.h[i]);
        }
        let to_csc = |rows: &[Vec<f64>]| {
            let mut ri = Vec::new();
            let mut ci = Vec::new();
            let mut vi = Vec::new();
            for (i, row) in rows.iter().enumerate() {
                for (j, &v) in row.iter().enumerate() {
                    if v != 0.0 {
                        ri.push(i);
                        ci.push(j);
                        vi.push(v);
                    }
                }
            }
            CscMatrix::from_triplets(&ri, &ci, &vi, rows.len(), n).unwrap()
        };
        ConicProblem {
            c: base.c.clone(),
            a: to_csc(&eq_rows),
            b,
            g: to_csc(&rows),
            h,
            cone: ConeSpec {
                l: new_l,
                soc: base.cone.soc.clone(),
                extra: base.cone.extra.clone(),
            },
        }
    }

    fn assert_csc_eq(a: &CscMatrix, b: &CscMatrix, label: &str) {
        assert_eq!(a.nrows(), b.nrows(), "{label}: nrows");
        assert_eq!(a.ncols(), b.ncols(), "{label}: ncols");
        assert_eq!(a.col_ptr(), b.col_ptr(), "{label}: col_ptr");
        assert_eq!(a.row_ind(), b.row_ind(), "{label}: row_ind");
        assert_eq!(a.values(), b.values(), "{label}: values");
    }

    fn assert_relaxation_eq(sparse: &ConicProblem, reference: &ConicProblem, label: &str) {
        assert_eq!(sparse.c, reference.c, "{label}: c");
        assert_eq!(sparse.b, reference.b, "{label}: b");
        assert_eq!(sparse.h, reference.h, "{label}: h");
        assert_eq!(sparse.cone.l, reference.cone.l, "{label}: cone.l");
        assert_eq!(sparse.cone.soc, reference.cone.soc, "{label}: cone.soc");
        assert_csc_eq(&sparse.a, &reference.a, &format!("{label}: a"));
        assert_csc_eq(&sparse.g, &reference.g, &format!("{label}: g"));
    }

    fn csc(rows: &[Vec<f64>], nrows: usize, ncols: usize) -> CscMatrix {
        let mut ri = Vec::new();
        let mut ci = Vec::new();
        let mut vi = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                if v != 0.0 {
                    ri.push(i);
                    ci.push(j);
                    vi.push(v);
                }
            }
        }
        CscMatrix::from_triplets(&ri, &ci, &vi, nrows, ncols).unwrap()
    }

    /// Sentinel (independent-oracle equivalence): the sparse `build_relaxation`
    /// must construct byte-for-byte the same `ConicProblem` as the pre-fix
    /// dense reference, across a spread of `(l, soc, p)` shapes and
    /// free/fixed/mixed branching patterns. Reintroducing any row-index or
    /// column-index mistake in the sparse rewrite (e.g. forgetting to shift
    /// the SOC block by the number of inserted border rows) changes `g`/`a`'s
    /// nonzero pattern here and fails this test without needing a full SOCP
    /// solve.
    #[test]
    fn build_relaxation_matches_dense_reference() {
        struct Case {
            name: &'static str,
            base: ConicProblem,
            lb: Vec<f64>,
            ub: Vec<f64>,
            integers: Vec<usize>,
        }
        let cases = vec![
            Case {
                name: "no_integers",
                base: ConicProblem {
                    c: vec![1.0, -1.0],
                    a: csc(&[vec![1.0, 1.0]], 1, 2),
                    b: vec![2.0],
                    g: csc(&[vec![0.0, 0.0], vec![-1.0, 0.0], vec![0.0, -1.0]], 3, 2),
                    h: vec![1.0, 0.0, 0.0],
                    cone: ConeSpec {
                        l: 0,
                        soc: vec![3],
                        extra: vec![],
                    },
                },
                lb: vec![],
                ub: vec![],
                integers: vec![],
            },
            Case {
                name: "free_borders_only_l_zero",
                base: ConicProblem {
                    c: vec![-1.0, -1.0],
                    a: CscMatrix::from_triplets(&[], &[], &[], 0, 2).unwrap(),
                    b: vec![],
                    g: csc(&[vec![0.0, 0.0], vec![-1.0, 0.0], vec![0.0, -1.0]], 3, 2),
                    h: vec![2.0, 0.0, 0.0],
                    cone: ConeSpec {
                        l: 0,
                        soc: vec![3],
                        extra: vec![],
                    },
                },
                lb: vec![0.0, 0.0],
                ub: vec![2.0, 2.0],
                integers: vec![0, 1],
            },
            Case {
                name: "free_borders_with_existing_l",
                base: ConicProblem {
                    c: vec![1.0, 0.5, -2.0],
                    a: csc(&[vec![1.0, 1.0, 1.0]], 1, 3),
                    b: vec![3.0],
                    g: csc(
                        &[
                            vec![1.0, 0.0, 0.0],
                            vec![0.0, 0.0, 0.0],
                            vec![-1.0, 0.0, 0.0],
                            vec![0.0, -1.0, 0.0],
                        ],
                        4,
                        3,
                    ),
                    h: vec![5.0, 1.0, 0.0, 0.0],
                    cone: ConeSpec {
                        l: 1,
                        soc: vec![3],
                        extra: vec![],
                    },
                },
                lb: vec![0.0, -1.0],
                ub: vec![4.0, 4.0],
                integers: vec![0, 2],
            },
            Case {
                name: "fixed_only",
                base: ConicProblem {
                    c: vec![1.0],
                    a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
                    b: vec![],
                    g: csc(&[vec![1.0]], 1, 1),
                    h: vec![2.0e10],
                    cone: ConeSpec {
                        l: 1,
                        soc: vec![],
                        extra: vec![],
                    },
                },
                lb: vec![1.0e10],
                ub: vec![1.0e10],
                integers: vec![0],
            },
            Case {
                name: "mixed_fixed_and_free_with_prior_equalities",
                base: ConicProblem {
                    c: vec![1.0, 2.0, 3.0, 4.0],
                    a: csc(&[vec![1.0, 0.0, 1.0, 0.0], vec![0.0, 1.0, 0.0, 1.0]], 2, 4),
                    b: vec![1.0, 2.0],
                    g: csc(
                        &[
                            vec![1.0, 0.0, 0.0, 0.0],
                            vec![0.0, 0.0, 0.0, 0.0],
                            vec![-1.0, 0.0, 0.0, 0.0],
                            vec![0.0, -1.0, 0.0, 0.0],
                            vec![0.0, 0.0, -1.0, 0.0],
                        ],
                        5,
                        4,
                    ),
                    h: vec![10.0, 0.0, 0.0, 0.0, 0.0],
                    cone: ConeSpec {
                        l: 1,
                        soc: vec![4],
                        extra: vec![],
                    },
                },
                lb: vec![0.0, 3.0, -5.0],
                ub: vec![7.0, 3.0, 5.0],
                integers: vec![0, 1, 3],
            },
        ];

        for case in &cases {
            let sparse = build_relaxation(&case.base, &case.lb, &case.ub, &case.integers);
            let reference =
                reference_dense_build_relaxation(&case.base, &case.lb, &case.ub, &case.integers);
            assert_relaxation_eq(&sparse, &reference, case.name);
        }
    }
}
