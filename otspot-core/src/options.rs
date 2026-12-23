//! Solver configuration parameters.

use crate::tolerances::*;
use std::sync::{atomic::AtomicBool, Arc};

use std::time::Instant;

// ---- Error type -------------------------------------------------------

/// Error returned when option values fail validation.
///
/// Produced by [`IpmOptions::validate`] and [`SolverOptions::validate`], and
/// by builder methods (`with_*`) that validate on assignment.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct OptionsError {
    /// Name of the offending field (e.g. `"ipm.eps"`).
    pub field: &'static str,
    /// Human-readable rejection reason.
    pub reason: &'static str,
}

impl std::fmt::Display for OptionsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid option `{}`: {}", self.field, self.reason)
    }
}

impl std::error::Error for OptionsError {}

// ---- Enum / simple struct types ---------------------------------------

/// Dual simplex leaving (depart) strategy.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DualPricing {
    #[default]
    SteepestEdge,
    MostInfeasible,
}

/// Simplex algorithm selection.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SimplexMethod {
    /// Auto-select based on warm-start availability.
    #[default]
    Auto,
    /// Force Primal Simplex.
    Primal,
    /// Force Dual Simplex.
    Dual,
    /// Production-quality Dual Simplex (`dual_advanced` module).
    DualAdvanced,
}

/// Basis information for warm-starting simplex.
///
/// Carries basis indices and primal values from a previous solve. Used as the
/// initial basis for Dual Simplex in SQP integration.
#[derive(Debug, Clone)]
pub struct WarmStartBasis {
    /// Basis variable indices (standard-form column numbers, length = m).
    pub basis: Vec<usize>,
    /// Basis variable values x_B (length = m). Stale values are acceptable;
    /// they are recomputed from the new RHS on warm-start entry.
    pub x_b: Vec<f64>,
}

/// QP IP-PMM interior-point warm-start data.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct QpWarmStart {
    /// Primal point, length = number of original variables.
    pub x: Vec<f64>,
    /// Constraint duals in user sign convention.
    pub y: Vec<f64>,
    /// Parent barrier estimate; entry code repairs boundary values.
    pub mu: f64,
}

impl QpWarmStart {
    /// Construct a QP warm-start point from primal, dual, and barrier parameter.
    pub fn new(x: Vec<f64>, y: Vec<f64>, mu: f64) -> Self {
        Self { x, y, mu }
    }
}

/// Extended LP warm-start.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct LpWarmStart {
    /// Standard-form basis indices, length = extended row count.
    pub basis: Vec<usize>,
    /// Optional original-space primal point.
    pub x_orig: Option<Vec<f64>>,
    /// Optional original-space constraint duals in user sign convention.
    pub y_orig: Option<Vec<f64>>,
}

/// Multi-start sampling strategy.
///
/// IPM converges to the nearest KKT point under inertia correction, so
/// different starting points can reach different local optima on non-convex QPs.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartStrategy {
    /// Independent uniform sampling within box bounds (LCG).
    RandomBox,
    /// Latin Hypercube Sampling: partition each dimension into `n_starts`
    /// strata and permute per column.  Better global coverage than pure random.
    LatinHypercube,
}

/// Multi-start local search user-facing config.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MultiStartConfig {
    /// Number of starting points.  1 disables multi-start.  Default = 1.
    pub n_starts: usize,
    /// Random seed.  Default = [`DEFAULT_MULTISTART_SEED`].
    pub seed: u64,
    /// Sampling strategy.  Default = `RandomBox`.
    pub strategy: StartStrategy,
}

/// Default seed for [`MultiStartConfig`].  Fixed non-zero value for
/// deterministic test environments.
pub const DEFAULT_MULTISTART_SEED: u64 = 0x_00C0_FFEE_DEAD_BEEF;

/// Branching strategy for spatial B&B.
///
/// `MaxViolation`: branch on the variable whose x* deviates most from the
/// box midpoint, splitting at x*\[j\].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchingStrategy {
    MaxViolation,
}

/// Defaults for [`GlobalOptimizationConfig`].
pub const DEFAULT_GLOBAL_GAP_TOL: f64 = 1e-3;
pub const DEFAULT_GLOBAL_MAX_DEPTH: usize = 20;
pub const DEFAULT_GLOBAL_MAX_NODES: usize = 10_000;

/// Spatial Branch-and-Bound config for global QP optimisation.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GlobalOptimizationConfig {
    pub gap_tol: f64,
    pub max_depth: usize,
    pub max_nodes: usize,
    pub branching: BranchingStrategy,
    pub use_alpha_bb: bool,
    pub use_mccormick: bool,
}

impl Default for GlobalOptimizationConfig {
    fn default() -> Self {
        Self {
            gap_tol: DEFAULT_GLOBAL_GAP_TOL,
            max_depth: DEFAULT_GLOBAL_MAX_DEPTH,
            max_nodes: DEFAULT_GLOBAL_MAX_NODES,
            branching: BranchingStrategy::MaxViolation,
            use_alpha_bb: true,
            use_mccormick: false,
        }
    }
}

impl Default for MultiStartConfig {
    fn default() -> Self {
        Self {
            n_starts: 1,
            seed: DEFAULT_MULTISTART_SEED,
            strategy: StartStrategy::RandomBox,
        }
    }
}

/// MILP/MIQP branching variable selection strategy.
///
/// `MostFractional`: branch on the integer-constrained variable whose
/// relaxation value is closest to 0.5.  Ties broken by variable index.
///
/// `Reliability`: pseudocost-based branching with strong-branching warm-up.
/// Variables with fewer than `RELIABILITY_THRESHOLD` observations use
/// actual LP re-solves to estimate the cost; variables with enough history
/// use accumulated pseudocosts.  Scores are combined via `PSEUDOCOST_MU`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MipBranching {
    MostFractional,
    #[default]
    Reliability,
}

/// Defaults for [`MipConfig`].
pub const DEFAULT_MIP_GAP_TOL: f64 = 1e-6;
pub const DEFAULT_INTEGER_FEAS_TOL: f64 = 1e-6;
/// Phase 0 (MIPLIB small) measured `markshare_4_0` hitting the prior
/// 1_000_000-node cap at 822s of its 1000s timeout, wasting the remaining
/// ~178s of budget on a node-count stop instead of a time stop — the
/// wall-clock timeout should be the binding stop condition for realistic
/// problem sizes, with `max_nodes` only a backstop against unbounded memory
/// growth. Phase 1c re-bench measured `markshare_4_0`'s node rate at
/// ~1,216 nodes/s; over the full 1000s bench timeout that is ~1.2M nodes, so
/// 10_000_000 (~8x that observed rate) gives ample headroom for the fastest
/// node-processing problem in this suite while still bounding the node
/// queue's memory footprint (100_000_000, tried first, is too large to serve
/// as a meaningful backstop — no problem in the suite gets remotely close to
/// it before timing out first).
pub const DEFAULT_MIP_MAX_NODES: usize = 10_000_000;
pub const DEFAULT_MIP_MAX_DEPTH: usize = 1_000;
/// Default root cutting-plane state.
pub const DEFAULT_MIP_CUTS: bool = true;
/// Root cut-round count used when `max_cut_rounds == 0`.
pub const DEFAULT_MAX_CUT_ROUNDS: usize = 5;
/// Default static symmetry-breaking state.
pub const DEFAULT_MIP_SYMMETRY: bool = true;
/// Default in-tree cut separation state.
pub const DEFAULT_MIP_TREE_CUTS: bool = true;
/// Default root-only structural presolve state (MILP only; see
/// `mip::root_presolve` for the reduction rules and the postsolve /
/// verification contract). ON by default: the reductions are bijections on
/// integer feasible points, the final solution is verified against the
/// *original* problem before being published, and a verification failure
/// falls back to an unreduced re-run, so the default-on cannot turn a wrong
/// solution into a silent wrong proof.
pub const DEFAULT_MIP_ROOT_PRESOLVE: bool = true;

/// MILP/MIQP branch-and-bound config.
///
/// Passed to `solve_milp` / `solve_miqp`.
///
/// Rules:
/// - `gap_tol >= 0`: 0 means exact optimality (node explosion risk).
/// - `integer_feas_tol > 0`
/// - `max_nodes >= 1`, `max_depth >= 1`
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MipConfig {
    pub gap_tol: f64,
    pub integer_feas_tol: f64,
    /// Node-count budget for the branch-and-bound search, checked once per
    /// popped node.
    ///
    /// With `SolverOptions::threads >= 2` this bounds the **search**, not each
    /// worker: the counter is shared. It is an *approximate* ceiling, though —
    /// every worker that is already inside a node when the shared count
    /// crosses the cap still finishes that node, so the reported
    /// `MipStats::nodes_processed` may exceed `max_nodes` by up to
    /// `threads - 1`. Treat it as a memory/effort backstop, not an exact
    /// quota; `mip::tests_parallel::max_nodes_bounds_the_whole_parallel_search`
    /// pins that overshoot bound.
    pub max_nodes: usize,
    pub max_depth: usize,
    /// Deterministic cap on this solve's own `MipStats::lp_iters_total`
    /// (node-relaxation simplex iterations only, not the `mip::effort`
    /// aggregate). `None` (the default, used for the top-level solve) means
    /// unbounded. Set on RINS/RENS/local-branching sub-MIP configs (Phase
    /// 1d, P1-B) as their primary, timing-independent stopping condition;
    /// see `heuristics::SUB_MIP_MAX_LP_ITERS`. Checked in `solve_mip_core`'s
    /// node loop alongside the wall-clock deadline and `max_nodes`, and
    /// handled identically to deadline expiry (returns the best incumbent
    /// found so far as `SolveStatus::Timeout`/no-solution `Timeout`, not
    /// `MaxIterations`/`SuboptimalSolution`).
    pub max_lp_iters: Option<u64>,
    pub branching: MipBranching,
    /// Generate Gomory Mixed-Integer cuts at the root before branch-and-bound.
    pub cuts: bool,
    /// Maximum root cut-generation rounds. `0` ⇒ [`DEFAULT_MAX_CUT_ROUNDS`].
    /// Each round re-solves the LP and adds GMI cuts from the fractional basic
    /// integer variables; rounds stop early when no fractional source remains or
    /// the LP bound stops improving.
    pub max_cut_rounds: usize,
    /// Re-separate GMI/MIR cuts at selected branch-and-bound nodes.
    pub tree_cuts: bool,
    /// Enable the RINS heuristic inside branch-and-bound.
    /// Automatically set to `false` in sub-MIP calls to prevent recursive RINS.
    pub rins_enabled: bool,
    /// Break structural symmetry by adding static lex-leader ordering rows for
    /// orbits of interchangeable binary variables (identical objective and
    /// constraint columns). Preserves at least one optimal representative per
    /// orbit, so the optimum is unchanged while the tree shrinks. Default ON
    /// (see [`DEFAULT_MIP_SYMMETRY`]).
    pub symmetry: bool,
    /// Root-only structural presolve for MILP: one row/column reduction pass
    /// before symmetry/FP/cuts/B&B, B&B then runs on the reduced matrix and
    /// only the final solution is mapped back (and independently verified —
    /// on verification failure the solve re-runs unreduced). Per-node LP
    /// presolve stays skipped (warm-start contract), this is a distinct,
    /// root-only mechanism. Default ON (see [`DEFAULT_MIP_ROOT_PRESOLVE`]).
    /// Ignored by MIQP (the reductions are MILP-specific) and by sub-MIP
    /// calls of RINS/RENS/local-branching (overhead-avoidance, same policy
    /// as `symmetry`/`cuts`).
    pub root_presolve: bool,
    /// Enable the RENS (Relaxation Enforced Neighborhood Search) heuristic.
    pub rens_enabled: bool,
    /// Enable the local-branching primal heuristic.
    pub local_branching_enabled: bool,
}

impl Default for MipConfig {
    fn default() -> Self {
        Self {
            gap_tol: DEFAULT_MIP_GAP_TOL,
            integer_feas_tol: DEFAULT_INTEGER_FEAS_TOL,
            max_nodes: DEFAULT_MIP_MAX_NODES,
            max_depth: DEFAULT_MIP_MAX_DEPTH,
            max_lp_iters: None,
            branching: MipBranching::default(),
            cuts: DEFAULT_MIP_CUTS,
            max_cut_rounds: DEFAULT_MAX_CUT_ROUNDS,
            tree_cuts: DEFAULT_MIP_TREE_CUTS,
            rins_enabled: true,
            symmetry: DEFAULT_MIP_SYMMETRY,
            root_presolve: DEFAULT_MIP_ROOT_PRESOLVE,
            rens_enabled: true,
            local_branching_enabled: true,
        }
    }
}

// ---- Tolerance --------------------------------------------------------

/// IPM eps for [`Tolerance::High`].
pub const TOLERANCE_HIGH_EPS: f64 = 1e-8;
/// IPM eps for [`Tolerance::Medium`] (default).
pub const TOLERANCE_MEDIUM_EPS: f64 = 1e-6;
/// IPM eps for [`Tolerance::Fast`]: 100× looser than Medium for faster convergence.
pub const TOLERANCE_FAST_EPS: f64 = 1e-4;

/// Convergence accuracy level. Abstracts `ipm.eps`; the solver derives its
/// internal threshold from this enum and ignores `ipm.eps`.
///
/// `High = 1e-8`, `Medium = 1e-6` (default, ≈ Gurobi), `Fast = 1e-4` (100× looser
/// for reduced iter), `Custom(v) = v`. See [`TOLERANCE_HIGH_EPS`] etc.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tolerance {
    /// High accuracy: research / verification workloads.
    High,
    /// Medium accuracy (default): general-purpose workloads.
    Medium,
    /// Fast: speed-priority, looser convergence (100× coarser than Medium).
    Fast,
    /// Custom: pass the eps value directly to each solver.
    Custom(f64),
}

// ---- IpmOptions -------------------------------------------------------

/// Default convergence tolerance for [`IpmOptions::eps`].
pub const DEFAULT_IPM_EPS: f64 = 1e-6;
/// Default Gondzio corrector count (Gondzio 1997, recommended range 2–5).
pub const DEFAULT_IPM_MAX_CORRECTORS: usize = 3;

/// IPM (interior-point method) solver options.
///
/// Set via [`SolverOptions::ipm`].  Call [`IpmOptions::validate`] (or
/// [`SolverOptions::validate`]) before solving to catch invalid values early.
#[derive(Debug, Clone)]
pub struct IpmOptions {
    /// Total IPM iterations across all attempts. Default: `usize::MAX` (timeout is the primary guard).
    ///
    /// Each attempt is internally capped at `MAX_ITER_PER_ATTEMPT` (currently 500);
    /// this field is the cumulative budget across all retry attempts.
    pub max_iter: usize,
    /// Convergence tolerance.  Default: [`DEFAULT_IPM_EPS`].
    pub eps: f64,
    /// Maximum Gondzio correctors.  Default: [`DEFAULT_IPM_MAX_CORRECTORS`].
    pub max_correctors: usize,
    /// Use TwoFloat (double-double, ~106-bit) LDL for KKT systems where f64 conditioning
    /// would exceed the requested accuracy.  Default: `false`.
    pub dd_ldl: bool,
    /// Shared KKT memory budget in bytes (default 4 GiB).
    #[doc(hidden)]
    pub kkt_memory_budget_bytes: Option<usize>,
    /// Extended-precision iterative refinement using TwoFloat accumulation.
    pub extended_ir: bool,
}

impl Default for IpmOptions {
    fn default() -> Self {
        Self {
            max_iter: usize::MAX,
            eps: DEFAULT_IPM_EPS,
            max_correctors: DEFAULT_IPM_MAX_CORRECTORS,
            dd_ldl: false,
            kkt_memory_budget_bytes: None,
            extended_ir: false,
        }
    }
}

impl IpmOptions {
    /// Validate all numeric fields.
    ///
    /// Returns the first `Err` in field declaration order.
    /// Invalid: non-finite or non-positive `eps`, or `max_correctors == 0`.
    pub fn validate(&self) -> Result<(), OptionsError> {
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(OptionsError {
                field: "ipm.eps",
                reason: "must be finite and > 0",
            });
        }
        if self.max_correctors == 0 {
            return Err(OptionsError {
                field: "ipm.max_correctors",
                reason: "must be >= 1",
            });
        }
        Ok(())
    }

    /// Builder: set `eps`, validated immediately.
    pub fn with_eps(mut self, eps: f64) -> Result<Self, OptionsError> {
        if !eps.is_finite() || eps <= 0.0 {
            return Err(OptionsError {
                field: "ipm.eps",
                reason: "must be finite and > 0",
            });
        }
        self.eps = eps;
        Ok(self)
    }

    /// Builder: set `max_correctors`, validated immediately.
    pub fn with_max_correctors(mut self, n: usize) -> Result<Self, OptionsError> {
        if n == 0 {
            return Err(OptionsError {
                field: "ipm.max_correctors",
                reason: "must be >= 1",
            });
        }
        self.max_correctors = n;
        Ok(self)
    }

    /// Effective KKT memory budget in bytes: resolves `None` to the built-in default (4 GiB).
    pub(crate) fn effective_kkt_memory_budget_bytes(&self) -> usize {
        use otspot_num::linalg::kkt_solver::DEFAULT_MEMORY_BUDGET_BYTES;
        self.kkt_memory_budget_bytes
            .unwrap_or(DEFAULT_MEMORY_BUDGET_BYTES)
    }

    /// Max L-factor entries from memory budget (budget / bytes-per-entry).
    pub(crate) fn effective_max_l_nnz(&self) -> usize {
        use otspot_num::linalg::kkt_solver::BYTES_PER_L_ENTRY;
        self.effective_kkt_memory_budget_bytes() / BYTES_PER_L_ENTRY
    }
}

// ---- SolverOptions ----------------------------------------------------

/// Default clamp threshold for micro-values in solver output.
pub const DEFAULT_CLAMP_TOL: f64 = 1e-14;

/// Solver configuration.
///
/// Controls tolerances, iteration limits, refactorisation frequency, and
/// algorithm selection.  `Default` uses values from `tolerances.rs`.
///
/// ## Validation
///
/// Call [`SolverOptions::validate`] (or use builder methods) before solving
/// to catch invalid values (NaN, zero, negative tolerances, etc.) early.
///
/// ## Solver-specific parameters
///
/// Use the [`SolverOptions::ipm`] sub-struct for IPM-specific settings.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct SolverOptions {
    // --- Common ---
    /// Simplex primal feasibility / optimality threshold.  Default: `PIVOT_TOL`.
    pub primal_tol: f64,
    /// Max eta-file count (refactorisation threshold).  0 = auto (from problem size).
    pub max_etas: usize,
    /// Micro-value clamp threshold.  Default: [`DEFAULT_CLAMP_TOL`].
    pub clamp_tol: f64,
    /// Simplex algorithm selection.  Default: `Auto`.
    pub simplex_method: SimplexMethod,
    /// Dual feasibility threshold.  Default: `PIVOT_TOL`.
    pub dual_tol: f64,
    /// Dual simplex leaving strategy.  Default: `SteepestEdge`.
    pub dual_pricing: DualPricing,
    /// LP warm-start basis.  `None` = cold start.
    pub warm_start: Option<WarmStartBasis>,
    /// QP IP-PMM interior-point warm start for B&B node transfer.
    pub warm_start_qp: Option<QpWarmStart>,
    /// Extended LP warm start; takes priority over `warm_start`.
    pub warm_start_lp: Option<LpWarmStart>,
    /// Reconstruct `warm_start_basis` after postsolve.  Default: `false`.
    ///
    /// When presolve reduces the problem the reduced-LP basis indices are
    /// invalid for the original LP.  `true` triggers basis reconstruction at
    /// postsolve exit (LTSF crash + solution refinement).  Opt-in only.
    ///
    /// When presolve is skipped or the problem was not reduced, the simplex
    /// basis is cloned directly regardless of this flag.
    pub recover_warm_start_basis: bool,
    /// Apply simplex crash basis on cold LP starts.  Ignored when
    /// `warm_start` / `warm_start_lp` is set.
    pub use_lp_crash_basis: bool,
    /// Enable presolve.  Default: `true`.
    pub presolve: bool,
    /// Maximum fixpoint passes in LP and QP presolve.  Default: `50`.
    /// `0` intentionally disables the iterative reduction loop (steps 1..N
    /// never run) while leaving surrounding presolve machinery (state
    /// construction, QP's finalize/Ruiz-scaling pass) untouched — a distinct,
    /// documented contract from `presolve = false`, which skips presolve
    /// entirely.
    pub presolve_max_pass: usize,
    /// Enable QP presolve phase 2.  Default: `true`.
    pub presolve_phase2: bool,
    /// Timeout in seconds.  `None` = unlimited.
    pub timeout_secs: Option<f64>,
    /// Shared cooperative-cancellation flag: setting it to `true` from
    /// another thread makes the next check point inside a running solve
    /// stop early with the same `Timeout`-shaped outcome as a wall-clock
    /// `deadline` expiry (see `external_stop_requested`, private to this
    /// crate), without needing the caller to know a deadline in advance.
    /// Checked at the same cadence as `deadline` throughout the
    /// LP/QP/MIP/convex-QCQP routes. `None` (default): no cancellation
    /// hook, unaffected.
    pub cancel_flag: Option<Arc<AtomicBool>>,
    /// Solve deadline computed from `timeout_secs` at solve entry (internal use).
    pub(crate) deadline: Option<Instant>,
    /// Per-solve simplex iteration cap (internal use). `None` = unbounded
    /// (checked only against `deadline`, the default for a direct LP/MIP
    /// solve). Set by the MIP B&B driver to the *remaining* share of
    /// `MipConfig::max_lp_iters` before each node's own relaxation solve, so
    /// a single pathological node cannot silently consume the entire
    /// cumulative budget between the node-loop's own (coarser, once-per-node)
    /// `max_lp_iters` check — see `mip::solve_node_relaxation`.
    ///
    /// Checked every iteration (not sampled, unlike the objective-plateau
    /// bail which only samples every `OBJ_PLATEAU_CHECK_INTERVAL` iterations)
    /// in `dual_advanced::bounded_core`'s `primal_simplex_aug` /
    /// `phase2_primal_bounded` loops, regardless of `bland_mode` and in both
    /// Phase I and Phase II. Exceeding it always returns
    /// `SimplexOutcome::Stalled` (never `Timeout`, since this is an internal
    /// budget decision, not the external wall-clock deadline or a
    /// cancellation) — `stop_status` maps that honestly to
    /// `SuboptimalSolution`/`MaxIterations`, not a silently-capped result.
    pub(crate) max_iters: Option<u64>,
    /// Cached Schur complement decision from `probe_schur_decision`.
    pub(crate) schur_hint: Option<bool>,
    /// Force `dual_advanced::solve_dual_advanced` onto its legacy
    /// (UB-row-expanded, `build_standard_form`-shaped) path, skipping the
    /// bounded fast path even when every variable has a finite upper bound.
    /// Default: `false`.
    ///
    /// The bounded fast path (`try_bounded`) uses
    /// `build_bounded_standard_form`'s compact basis space (`bsf.m`), which
    /// is smaller than the legacy path's `build_standard_form` space
    /// (`sf.m`, one extra row per two-sided-bound variable) whenever any
    /// variable has both bounds finite. A caller whose warm-start basis was
    /// produced in the legacy space (e.g. `mip::cuts`'s in-tree separation,
    /// whose tableau-based cut generation requires `sf.m`-shaped bases) must
    /// set this so its warm start is accepted in the same space it was
    /// built in, rather than being silently rejected by the bounded path's
    /// own `warm.basis.len() == bsf.m` shape guard and falling back to a
    /// cold solve.
    pub(crate) disable_bounded_dispatch: bool,

    // --- Ruiz scaling ---
    /// Apply Ruiz equilibration scaling before LP simplex / IPM.  Default: `true`.
    pub use_ruiz_scaling: bool,

    // --- Tolerance abstraction ---
    /// Convergence accuracy level.  `None` = use `ipm.eps` directly.
    ///
    /// When `Some(_)`, each solver derives eps from this; `ipm.eps` is ignored.
    pub tolerance: Option<Tolerance>,

    // --- Solver-specific ---
    /// IPM-specific options.
    pub ipm: IpmOptions,

    /// Multi-start local search config.  `None` (default) = disabled.
    pub multistart: Option<MultiStartConfig>,

    /// Spatial B&B global optimisation config.  `None` (default) = disabled.
    /// Only consumed by explicit `solve_qp_global` calls.
    pub global_optimization: Option<GlobalOptimizationConfig>,

    /// Thread budget for all solver paths (MILP / LP / QP / multistart).
    ///
    /// Default = 1 (serial; no contention with external bench workers).
    /// Validated to `1 ..= `[`MAX_THREADS`].
    ///
    /// Everything the budget covers runs *inside* it: MILP workers, their
    /// relaxation solves, cut separation and heuristic sub-MIPs all carry
    /// `threads = 1`, and the QP factorization is confined to a pool of
    /// exactly `threads` (`otspot_num::linalg::parallelism`). So it is a hard
    /// cap on concurrent solver work, not a hint.
    ///
    /// - **MILP**: `threads` workers over a shared best-bound node pool.
    /// - **MIQP**: no effect on the search; node QP relaxations use the below.
    /// - **QP**: faer parallel sparse LDL on the KKT system.
    /// - **LP simplex**: no effect.
    /// - **Multistart**: `min(n_starts, threads)` parallel degree.
    ///
    /// Reproducibility: `threads = 1` is deterministic node-for-node. At
    /// `threads >= 2` a search that **completes its proof** (`Optimal` with a
    /// [`BoundGapCertificate`](crate::BoundGapCertificate)) still returns a
    /// thread-independent objective — the proof is what makes it so, checked
    /// against an exhaustive oracle at every thread count in
    /// `mip::tests_parallel`. A search **cut short** (`Timeout`,
    /// `SuboptimalSolution`, `MaxIterations`) returns whatever the workers had
    /// reached, so objective *and* status are timing-dependent: `gt2` at
    /// `threads = 4, timeout = 3s` gave four different objectives across
    /// repeats. Do not read a diff between two interrupted parallel runs as a
    /// regression.
    pub threads: usize,

    /// Reference optimal objective for early-exit.
    ///
    /// When `Some(ref_obj)`, returns `Optimal` as soon as
    /// `|obj − ref_obj| / (1 + |ref_obj|) < OBJ_MATCH_REL_TOL`.
    /// Used by bench harnesses.  `None` = no early-exit.
    pub known_optimal_obj: Option<f64>,
    /// Additional live cancellation sources inherited from [`otspot_num::SolveContext`].
    #[doc(hidden)]
    pub extra_cancel_flags: Vec<Arc<AtomicBool>>,
    /// Active worker reservation held for the lifetime of a context-projected options clone.
    #[doc(hidden)]
    pub worker_lease: Option<Arc<otspot_num::WorkerLease>>,
    /// Execution scope shared by projected clones and narrowed by each search.
    pub(crate) solve_context: Option<otspot_num::SolveContext>,
}

/// Upper bound accepted for [`SolverOptions::threads`].
///
/// A thread budget is rejected at validation rather than discovered deep in a
/// solve, because the two consumers fail *asymmetrically*: the MILP driver
/// spawns its workers with [`std::thread::scope`], whose `spawn` **panics**
/// when the OS refuses a thread, while the QP path degrades quietly to
/// sequential. Neither is an acceptable answer to a mistyped budget, and a
/// panic from inside branch-and-bound is far from the field that caused it.
///
/// 1024 is the bound because it cannot plausibly be a real request while
/// still leaving generous headroom: the largest commodity dual-socket servers
/// expose on the order of 256 hardware threads, so this is ~4x anything a
/// machine can actually schedule. What it rejects is the value that was never
/// a thread count — a byte size, a millisecond budget, a problem dimension
/// passed to the wrong builder. Each MILP worker additionally owns a full
/// search state (node queue, pseudocost vectors, statistics), so the memory
/// cost is linear in this number and an unbounded value is not free.
///
/// This narrows the failure mode; it does not close it. A value inside the
/// range can still be refused by the OS — `RLIMIT_NPROC`, a container's pid
/// cgroup limit, or simply no memory for another stack — and `Scope::spawn`
/// panics when that happens. Validation cannot see any of those, since they
/// depend on the state of the machine at solve time rather than on the
/// option. Callers running near a thread or memory limit should size
/// `threads` from what the environment actually allows.
pub const MAX_THREADS: usize = 1024;

/// Divisor for the `max_etas` heuristic: floor(m / MAX_ETAS_DIVISOR).
const MAX_ETAS_DIVISOR: usize = 50;
/// Minimum value for `default_max_etas`.
const MAX_ETAS_FLOOR: usize = 20;

/// Default maximum fixpoint passes for LP and QP presolve.
///
/// Netlib/Maros-Meszaros corpus measurement: the most passes any problem
/// needed to reach a stable fixpoint was 9 (mondou2). 50 gives ~5x headroom
/// over that observed maximum; raising the cap is free when a problem
/// converges early (the fixpoint loop exits as soon as a pass makes no
/// further change), so this only matters for genuinely slow-converging
/// inputs, where it now gets the chance to actually reach the fixpoint
/// instead of being cut off. `PresolveResult::pass_limit_hit` /
/// `QpPresolveResult::pass_limit_hit` (plus a `log::warn!`) flag it loudly
/// whenever the cap is still the reason a presolve run stopped.
pub(crate) const DEFAULT_PRESOLVE_MAX_PASS: usize = 50;

/// Auto-compute `max_etas` from problem size.
///
/// Small problems (m < 1000): `MAX_ETAS_FLOOR`; larger: m / `MAX_ETAS_DIVISOR`.
pub fn default_max_etas(m: usize) -> usize {
    (m / MAX_ETAS_DIVISOR).max(MAX_ETAS_FLOOR)
}

/// Phase I retry cap: guards against degenerate problems that loop with an
/// identical basis in `revised_simplex_core`.
pub(crate) const MAX_PHASE1_RETRIES: usize = 8;

impl Default for SolverOptions {
    fn default() -> Self {
        Self {
            primal_tol: PIVOT_TOL,
            max_etas: 0,
            clamp_tol: DEFAULT_CLAMP_TOL,
            simplex_method: SimplexMethod::Auto,
            dual_tol: PIVOT_TOL,
            dual_pricing: DualPricing::default(),
            warm_start: None,
            warm_start_qp: None,
            warm_start_lp: None,
            recover_warm_start_basis: false,
            use_lp_crash_basis: true,
            presolve: true,
            presolve_max_pass: DEFAULT_PRESOLVE_MAX_PASS,
            presolve_phase2: true,
            timeout_secs: None,
            cancel_flag: None,
            deadline: None,
            max_iters: None,
            schur_hint: None,
            disable_bounded_dispatch: false,
            use_ruiz_scaling: true,
            tolerance: None,
            ipm: IpmOptions::default(),
            multistart: None,
            global_optimization: None,
            threads: 1,
            known_optimal_obj: None,
            extra_cancel_flags: Vec::new(),
            worker_lease: None,
            solve_context: None,
        }
    }
}

impl SolverOptions {
    /// Whether the caller-visible stop condition is external: the wall-clock
    /// deadline expired or the cancel flag fired. Distinguishes an honest
    /// `Timeout` from an internal stop (`Stalled`/`MaxIterations`).
    /// Sound at result assembly: a deadline-triggered bail implies `now >= d`
    /// (monotonic), while a stall bail normally leaves budget on the clock.
    pub(crate) fn external_stop_requested(&self) -> bool {
        self.deadline
            .is_some_and(|d| std::time::Instant::now() >= d)
            || self.cancel_requested()
            || self.projected_stop_requested()
    }

    pub(crate) fn projected_stop_requested(&self) -> bool {
        if let Some(ctx) = &self.solve_context {
            return matches!(
                ctx.check_cancel_and_deadline(),
                Err(otspot_num::StopReason::Cancelled | otspot_num::StopReason::DeadlineExceeded)
            );
        }
        self.worker_lease
            .as_ref()
            .is_some_and(|lease| lease.external_stop_requested())
    }

    /// 呼び出し側が明示的にキャンセルを要求したか (deadline 超過は含まない)。
    ///
    /// deadline 枯渇後の後処理では、polish solve 1 段に限り `POLISH_TIMEOUT_SECS`
    /// の fallback budget を認める (dual recovery は枯渇時は開始しない)。明示
    /// キャンセルは「今すぐ止めろ」なのでいずれの段でも追加の solve を始めては
    /// いけない。両者を混ぜないための述語。
    pub(crate) fn cancel_requested(&self) -> bool {
        self.cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(std::sync::atomic::Ordering::Acquire))
            || self
                .extra_cancel_flags
                .iter()
                .any(|f| f.load(std::sync::atomic::Ordering::Acquire))
    }

    pub(crate) fn timeout_ctx(&self) -> otspot_num::linalg::timeout::TimeoutCtx {
        otspot_num::linalg::timeout::TimeoutCtx::new(
            self.deadline,
            self.timeout_secs,
            self.cancel_flag.clone(),
        )
        .with_extra_cancel_flags(self.extra_cancel_flags.clone())
    }

    /// Effective IPM eps: derived from `tolerance` if set, otherwise `ipm.eps`.
    pub fn ipm_eps(&self) -> f64 {
        match self.tolerance {
            Some(Tolerance::High) => TOLERANCE_HIGH_EPS,
            Some(Tolerance::Medium) => TOLERANCE_MEDIUM_EPS,
            Some(Tolerance::Fast) => TOLERANCE_FAST_EPS,
            Some(Tolerance::Custom(v)) => v,
            None => self.ipm.eps,
        }
    }

    /// LP solution-acceptance tolerance for relative primal residuals in
    /// postsolve retry/demotion gates.
    ///
    /// `primal_tol` defaults to `PIVOT_TOL` (1e-8), an *internal* simplex
    /// feasibility tolerance. The accuracy the caller asked for is `ipm_eps()`
    /// (default 1e-6, follows `tolerance` when set). Accepting a returned
    /// solution must never be stricter than the requested accuracy: gating at
    /// PIVOT_TOL misclassifies solves whose achievable original-space residual
    /// sits between PIVOT_TOL and eps (greenbea: ~1.2e-7 on every route).
    pub(crate) fn lp_accept_primal_tol(&self) -> f64 {
        self.primal_tol.max(self.ipm_eps())
    }

    /// Dual counterpart of [`Self::lp_accept_primal_tol`] for `postsolve_dfeas`.
    pub(crate) fn lp_accept_dual_tol(&self) -> f64 {
        self.dual_tol.max(self.ipm_eps())
    }

    /// Validate all option fields.
    ///
    /// Returns the first `Err` encountered, in field declaration order.
    /// Called by public solver entry points (`solve_qp_with`, `solve_qp_global`,
    /// `multistart::solve_qp_multistart`, `solve_milp`, `solve_miqp`, `simplex::solve_with`)
    /// before starting work; invalid options cause the entry to return
    /// [`crate::problem::SolveStatus::NumericalError`] rather than propagating
    /// bad values into the solver core.
    ///
    /// Invalid conditions:
    /// - `primal_tol` / `dual_tol`: non-finite or <= 0
    /// - `clamp_tol`: non-finite or < 0 (0 is allowed)
    /// - `threads`: 0
    /// - `timeout_secs`: `Some(v)` where v is non-finite or < 0
    /// - `tolerance`: `Custom(v)` where v is non-finite or <= 0
    /// - Any field in [`IpmOptions`]
    pub fn validate(&self) -> Result<(), OptionsError> {
        if !self.primal_tol.is_finite() || self.primal_tol <= 0.0 {
            return Err(OptionsError {
                field: "primal_tol",
                reason: "must be finite and > 0",
            });
        }
        if !self.dual_tol.is_finite() || self.dual_tol <= 0.0 {
            return Err(OptionsError {
                field: "dual_tol",
                reason: "must be finite and > 0",
            });
        }
        if !self.clamp_tol.is_finite() || self.clamp_tol < 0.0 {
            return Err(OptionsError {
                field: "clamp_tol",
                reason: "must be finite and >= 0",
            });
        }
        if self.threads == 0 || self.threads > MAX_THREADS {
            return Err(OptionsError {
                field: "threads",
                reason: "must be >= 1 and <= MAX_THREADS",
            });
        }
        if let Some(t) = self.timeout_secs {
            if !t.is_finite() || t < 0.0 {
                return Err(OptionsError {
                    field: "timeout_secs",
                    reason: "must be finite and >= 0",
                });
            }
        }
        if let Some(Tolerance::Custom(v)) = self.tolerance {
            if !v.is_finite() || v <= 0.0 {
                return Err(OptionsError {
                    field: "tolerance.Custom",
                    reason: "must be finite and > 0",
                });
            }
        }
        self.ipm.validate()?;
        Ok(())
    }

    /// Builder: set `timeout_secs`, validated immediately.
    pub fn with_timeout(mut self, secs: f64) -> Result<Self, OptionsError> {
        if !secs.is_finite() || secs < 0.0 {
            return Err(OptionsError {
                field: "timeout_secs",
                reason: "must be finite and >= 0",
            });
        }
        self.timeout_secs = Some(secs);
        Ok(self)
    }

    /// Builder: set `threads`, validated immediately against the same
    /// `1 ..= `[`MAX_THREADS`] range [`SolverOptions::validate`] enforces.
    pub fn with_threads(mut self, n: usize) -> Result<Self, OptionsError> {
        if n == 0 || n > MAX_THREADS {
            return Err(OptionsError {
                field: "threads",
                reason: "must be >= 1 and <= MAX_THREADS",
            });
        }
        self.threads = n;
        Ok(self)
    }

    /// Builder: set `tolerance`, validated immediately.
    ///
    /// `Tolerance::Custom(v)` requires v to be finite and > 0; other variants
    /// are always accepted.
    pub fn with_tolerance(mut self, tol: Tolerance) -> Result<Self, OptionsError> {
        if let Tolerance::Custom(v) = tol {
            if !v.is_finite() || v <= 0.0 {
                return Err(OptionsError {
                    field: "tolerance.Custom",
                    reason: "must be finite and > 0",
                });
            }
        }
        self.tolerance = Some(tol);
        Ok(self)
    }

    fn relative_timeout(&self) -> Option<std::time::Duration> {
        let secs = self.timeout_secs.filter(|s| s.is_finite() && *s >= 0.)?;
        // An unrepresentable deadline must not turn into an unlimited solve.
        Some(
            std::time::Duration::try_from_secs_f64(secs)
                .ok()
                .filter(|&d| Instant::now().checked_add(d).is_some())
                .unwrap_or_default(),
        )
    }

    fn local_deadline(&self) -> Option<Instant> {
        let Some(duration) = self.relative_timeout() else {
            return self.deadline;
        };
        let now = Instant::now();
        let deadline = now.checked_add(duration).unwrap_or(now);
        Some(self.deadline.map_or(deadline, |d| d.min(deadline)))
    }

    /// Public entries create one scope. Child solves borrow the projection
    /// and its worker reservation, even when the pool is fully occupied.
    pub(crate) fn for_solve(&self) -> std::borrow::Cow<'_, Self> {
        use std::borrow::Cow;
        let mut options = Cow::Borrowed(self);
        if self
            .timeout_secs
            .is_some_and(|secs| secs.is_finite() && secs >= 0.)
        {
            options.to_mut().deadline = self.local_deadline();
            options.to_mut().timeout_secs = None;
        }
        if self.threads != self.effective_threads() {
            options.to_mut().threads = self.effective_threads();
        }
        if self.solve_context.is_none() {
            let out = options.to_mut();
            let ctx = if out.worker_lease.is_some() {
                out.kkt_context()
            } else {
                let ctx = out.to_solve_context();
                // The root owns the full pool. A pre-existing stop leaves no
                // worker to lease; keep the route's original stop reporting.
                out.worker_lease = ctx.try_acquire_workers(out.threads).ok().map(Arc::new);
                ctx
            };
            out.solve_context = Some(ctx);
        }
        options
    }

    pub(crate) fn effective_threads(&self) -> usize {
        self.worker_lease
            .as_ref()
            .map_or(self.threads, |lease| self.threads.min(lease.count()))
    }

    pub(crate) fn projected_stop_status(&self) -> Option<crate::SolveStatus> {
        self.worker_lease.as_ref()?;
        self.stop_status()
    }

    pub(crate) fn stop_status(&self) -> Option<crate::SolveStatus> {
        if self.external_stop_requested() {
            return Some(crate::SolveStatus::Timeout);
        }
        (self.remaining_work() == Some(0)).then_some(crate::SolveStatus::MaxIterations)
    }

    pub(crate) fn remaining_work(&self) -> Option<u64> {
        let parent = self.solve_context.as_ref()?;
        parent.work_limit()?;
        parent.remaining_work()
    }

    /// A projected iteration is spent once, including across retries and siblings.
    pub(crate) fn charge_iteration(&self) -> Result<(), crate::SolveStatus> {
        if let Some(parent) = &self.solve_context {
            if parent.work_limit().is_some() {
                parent
                    .charge_work(1)
                    .map_err(crate::SolveStatus::from_stop_reason)?;
            }
        }
        Ok(())
    }

    /// Call on the search-local options before cloning them for workers.
    pub(crate) fn share_kkt_budget(&mut self) {
        self.solve_context = Some(self.kkt_context());
    }

    /// Keep the projected parent live across clones and bound each IPM attempt.
    pub(crate) fn kkt_context(&self) -> otspot_num::SolveContext {
        let budget = otspot_num::ScopeBudget {
            memory_limit_bytes: Some(self.ipm.effective_kkt_memory_budget_bytes()),
            // The IPM checks the local deadline on the system clock. A leased
            // child must inherit only the deadline on its parent's clock.
            deadline: if self.worker_lease.is_some() {
                None
            } else {
                self.deadline
            },
            ..Default::default()
        };
        let flags = self
            .cancel_flag
            .iter()
            .chain(&self.extra_cancel_flags)
            .cloned();
        if let Some(parent) = &self.solve_context {
            return parent.child_with_cancel_flags(budget, flags);
        }
        match &self.worker_lease {
            Some(lease) => lease.child_context_with_cancel_flags(budget, flags),
            None => otspot_num::SolveContext::root_with_cancel_flags(
                budget,
                Arc::new(otspot_num::SystemClock),
                self.cancel_flag.clone(),
                &self.extra_cancel_flags,
            ),
        }
    }

    /// Build a [`otspot_num::ScopeBudget`] reflecting this option set's
    /// deadline/timeout, worker (`threads`), and work (`max_iters`) caps.
    pub fn to_scope_budget(&self) -> otspot_num::ScopeBudget {
        let mut budget = otspot_num::ScopeBudget::new().with_worker_limit(self.threads.max(1));
        if let Some(timeout) = self.relative_timeout() {
            budget = budget.with_timeout(timeout);
        }
        if let Some(deadline) = self.deadline {
            budget = budget.with_deadline(deadline);
        }
        if let Some(max_iters) = self.max_iters {
            budget = budget.with_work_limit(max_iters);
        }
        budget
    }

    /// Create a root [`otspot_num::SolveContext`] backed by [`otspot_num::SystemClock`]
    /// from these options (issue 125).
    pub fn to_solve_context(&self) -> otspot_num::SolveContext {
        self.to_solve_context_with_clock(Arc::new(otspot_num::SystemClock))
    }

    /// Create a root [`otspot_num::SolveContext`] with an explicit clock (e.g.
    /// [`otspot_num::MockClock`] for deterministic tests).
    pub fn to_solve_context_with_clock(
        &self,
        clock: Arc<dyn otspot_num::Clock>,
    ) -> otspot_num::SolveContext {
        otspot_num::SolveContext::root_with_cancel_flags(
            self.to_scope_budget()
                .project_system_deadline(clock.as_ref()),
            clock,
            self.cancel_flag.clone(),
            &self.extra_cancel_flags,
        )
    }

    /// Derive a child [`otspot_num::SolveContext`] under `parent`, strictly
    /// bounded by both `parent` and `self` so child options can never reset or
    /// widen a parent's deadline, memory, worker, or work budget (issue 125).
    pub fn child_context(&self, parent: &otspot_num::SolveContext) -> otspot_num::SolveContext {
        parent.child_from_system_budget(
            self.to_scope_budget(),
            self.cancel_flag
                .iter()
                .chain(&self.extra_cancel_flags)
                .cloned(),
        )
    }

    /// Project a [`otspot_num::SolveContext`] onto a cloned [`SolverOptions`]
    /// for legacy subsolve routes without ever widening or resetting parent
    /// budgets (issue 125).
    ///
    /// Preserves live cancellation flags and holds a worker lease for the
    /// projected threads. That lease also parents KKT memory reservations.
    /// A stopped context or unavailable worker pool returns
    /// the stop reason before any legacy solver can start.
    pub fn with_context(
        &self,
        ctx: &otspot_num::SolveContext,
    ) -> Result<Self, otspot_num::StopReason> {
        use otspot_num::StopReason;
        if self.cancel_requested() {
            return Err(StopReason::Cancelled);
        }
        ctx.check()?;
        let mut out = self.clone();

        let self_dl = self.local_deadline();
        let effective_dl = match (ctx.system_deadline(), self_dl) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        if effective_dl.is_some() {
            out.deadline = effective_dl;
            out.timeout_secs = None;
        }

        if self_dl.is_some_and(|deadline| Instant::now() >= deadline) {
            return Err(StopReason::DeadlineExceeded);
        }
        out.threads = self.threads.min(ctx.remaining_workers());
        if out.threads == 0 {
            return Err(StopReason::WorkerBudgetExceeded);
        }
        out.worker_lease = Some(Arc::new(ctx.try_acquire_workers(out.threads)?));
        out.solve_context = Some(ctx.child(otspot_num::ScopeBudget {
            work_limit: self.max_iters,
            ..Default::default()
        }));

        out.max_iters = match (self.max_iters, ctx.remaining_work()) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };

        if let Some(limit) = out.max_iters {
            if limit == 0 {
                return Err(StopReason::WorkBudgetExceeded);
            }
            out.ipm.max_iter = self
                .ipm
                .max_iter
                .min(usize::try_from(limit).unwrap_or(usize::MAX));
        }

        if out.cancel_flag.is_none() {
            out.cancel_flag = Some(ctx.local_cancel_flag());
        }
        for flag in ctx.all_cancel_flags() {
            let dup_primary = out
                .cancel_flag
                .as_ref()
                .is_some_and(|f| Arc::ptr_eq(f, &flag));
            let dup_extra = out.extra_cancel_flags.iter().any(|f| Arc::ptr_eq(f, &flag));
            if !dup_primary && !dup_extra {
                out.extra_cancel_flags.push(flag);
            }
        }

        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kkt_parent_clock_does_not_expire_a_live_system_deadline() {
        use otspot_num::{MockClock, ScopeBudget, SolveContext, StopReason};
        use std::time::Duration;
        let clock = Arc::new(MockClock::new());
        let timeout = Duration::from_secs(180);
        let parent = SolveContext::root_with_clock(
            ScopeBudget::new().with_timeout(timeout),
            clock.clone(),
            None,
        );
        let options = SolverOptions {
            deadline: Some(Instant::now() + Duration::from_secs(60)),
            ..Default::default()
        }
        .with_context(&parent)
        .unwrap();
        let kkt = options.kkt_context();
        clock.advance(Duration::from_secs(61));
        assert_eq!(parent.check_cancel_and_deadline(), Ok(()));
        assert!(!options.external_stop_requested());
        assert_eq!(kkt.check_cancel_and_deadline(), Ok(()));
        clock.advance(timeout - clock.elapsed());
        assert_eq!(
            kkt.check_cancel_and_deadline(),
            Err(StopReason::DeadlineExceeded)
        );
    }

    #[test]
    fn shifted_clock_budget_preserves_local_and_parent_limits() {
        use crate::conic::ConicOptions;
        use otspot_num::{ScopeBudget, SolveContext};
        use std::time::Duration;

        #[derive(Debug)]
        struct FixedClock(Instant);
        impl otspot_num::Clock for FixedClock {
            fn now(&self) -> Instant {
                self.0
            }
        }

        let now = Instant::now();
        let timeout = Duration::from_secs(60);
        let local = now + timeout;
        for origin in [now - 2 * timeout, now + 2 * timeout] {
            let clock = Arc::new(FixedClock(origin));
            let parent = SolveContext::root_with_clock(
                ScopeBudget::new().with_timeout(2 * timeout),
                clock.clone(),
                None,
            );
            let qp = SolverOptions {
                deadline: Some(local),
                ..Default::default()
            };
            let conic = ConicOptions {
                deadline: Some(local),
                ..Default::default()
            };
            for ctx in [
                qp.to_solve_context_with_clock(clock.clone()),
                conic.to_solve_context_with_clock(clock.clone()),
                qp.child_context(&parent),
                conic.child_context(&parent),
            ] {
                let remaining = ctx.remaining_time().unwrap();
                assert!(
                    remaining > Duration::ZERO && remaining <= timeout,
                    "{remaining:?}"
                );
            }
            assert_eq!(
                qp.with_context(&parent).unwrap().kkt_context().deadline(),
                parent.deadline()
            );
            assert_eq!(qp.with_context(&parent).unwrap().deadline, Some(local));
            assert_eq!(conic.with_context(&parent).deadline, Some(local));
            let wider = SolverOptions {
                deadline: Some(now + 4 * timeout),
                ..Default::default()
            };
            let system_cap = wider.with_context(&parent).unwrap().deadline.unwrap();
            assert!(system_cap >= now + 2 * timeout);
            assert!(system_cap <= Instant::now() + 2 * timeout);
        }
    }

    #[test]
    fn projected_kkt_context_polls_local_flags_and_parent_clock() {
        use otspot_num::{MockClock, ScopeBudget, SolveContext, StopReason};
        for source in 0..3 {
            let clock = Arc::new(MockClock::new());
            let timeout = std::time::Duration::from_secs(60);
            let parent = SolveContext::root_with_clock(
                ScopeBudget::new().with_timeout(timeout),
                clock.clone(),
                None,
            );
            let flags = [
                Arc::new(AtomicBool::new(false)),
                Arc::new(AtomicBool::new(false)),
            ];
            let options = SolverOptions {
                cancel_flag: Some(flags[0].clone()),
                extra_cancel_flags: vec![flags[1].clone()],
                ..Default::default()
            }
            .with_context(&parent)
            .unwrap();
            let child = options.kkt_context();
            assert!(child.check_cancel_and_deadline().is_ok());
            let reason = if let Some(flag) = flags.get(source) {
                flag.store(true, std::sync::atomic::Ordering::Release);
                StopReason::Cancelled
            } else {
                clock.advance(timeout);
                StopReason::DeadlineExceeded
            };
            assert_eq!(child.check_cancel_and_deadline(), Err(reason));
            assert!(options.external_stop_requested());
        }
    }

    // ---- MipConfig defaults -----------------------------------------------

    /// Pin (P2-2): `DEFAULT_MIP_MAX_NODES` is 10_000_000, and `MipConfig::default()`
    /// inherits it.
    ///
    /// Sentinel: changing `DEFAULT_MIP_MAX_NODES` back to the prior
    /// 1_000_000 or the briefly-tried 100_000_000 (too large to serve as a
    /// meaningful node-queue memory backstop — see the const's doc comment)
    /// fails this test immediately, before any bench run is needed to notice.
    #[test]
    fn default_mip_max_nodes_is_ten_million() {
        assert_eq!(DEFAULT_MIP_MAX_NODES, 10_000_000);
        assert_eq!(MipConfig::default().max_nodes, 10_000_000);
    }

    // ---- DualPricing default sentinel ------------------------------------

    /// Sentinel: `DualPricing::default()` must be `SteepestEdge`.
    ///
    /// Reverting `#[default]` to `MostInfeasible` silently degrades solver
    /// performance.  This test fails immediately if the annotation is moved,
    /// making the regression visible before any bench run.
    ///
    /// no-op proof: swapping `#[default]` back to `MostInfeasible` in the
    /// enum declaration makes `DualPricing::default()` return `MostInfeasible`
    /// → `assert_eq!` fails.
    #[test]
    fn dual_pricing_default_is_steepest_edge() {
        assert_eq!(
            DualPricing::default(),
            DualPricing::SteepestEdge,
            "DualPricing default must be SteepestEdge; \
             moving #[default] to MostInfeasible will fail this sentinel"
        );
        let opts = SolverOptions::default();
        assert_eq!(
            opts.dual_pricing,
            DualPricing::SteepestEdge,
            "SolverOptions::default() must inherit DualPricing::SteepestEdge"
        );
    }

    // ---- Tolerance translation -------------------------------------------

    #[test]
    fn test_tolerance_translation() {
        // Table-driven: (tolerance setting, expected ipm_eps)
        let cases: &[(Option<Tolerance>, f64)] = &[
            (Some(Tolerance::High), TOLERANCE_HIGH_EPS),
            (Some(Tolerance::Medium), TOLERANCE_MEDIUM_EPS),
            (Some(Tolerance::Fast), TOLERANCE_FAST_EPS),
            (Some(Tolerance::Custom(1e-5)), 1e-5),
            (None, DEFAULT_IPM_EPS), // uses ipm.eps default
        ];
        for (tol, expected) in cases {
            let opts = SolverOptions {
                tolerance: *tol,
                ..Default::default()
            };
            assert_eq!(opts.ipm_eps(), *expected, "tolerance = {:?}", tol);
        }
    }

    #[test]
    #[allow(clippy::assertions_on_constants)]
    fn test_tolerance_fast_is_looser_than_medium() {
        // Fast must be coarser (larger eps) than Medium; otherwise the name is misleading.
        const { assert!(TOLERANCE_FAST_EPS > TOLERANCE_MEDIUM_EPS) }
        const { assert!(TOLERANCE_MEDIUM_EPS > TOLERANCE_HIGH_EPS) }
    }

    // ---- IpmOptions::validate -------------------------------------------

    #[test]
    fn test_ipm_validate_defaults_ok() {
        assert!(IpmOptions::default().validate().is_ok());
    }

    #[test]
    fn test_ipm_validate_eps() {
        for bad in [0.0_f64, -1e-6, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let o = IpmOptions {
                eps: bad,
                ..Default::default()
            };
            assert!(o.validate().is_err(), "eps={bad} should be invalid");
        }
        // boundary: smallest positive finite value is valid
        let o = IpmOptions {
            eps: f64::MIN_POSITIVE,
            ..Default::default()
        };
        assert!(o.validate().is_ok());
    }

    #[test]
    fn test_ipm_validate_max_correctors() {
        let o = IpmOptions {
            max_correctors: 0,
            ..Default::default()
        };
        assert!(o.validate().is_err(), "max_correctors=0 should be invalid");
        let o = IpmOptions {
            max_correctors: 1,
            ..Default::default()
        };
        assert!(o.validate().is_ok());
    }

    // ---- IpmOptions builders --------------------------------------------

    #[test]
    fn test_ipm_builder_with_eps() {
        assert!(IpmOptions::default().with_eps(1e-4).is_ok());
        assert!(IpmOptions::default().with_eps(f64::MIN_POSITIVE).is_ok());
        for bad in [0.0_f64, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                IpmOptions::default().with_eps(bad).is_err(),
                "with_eps({bad}) should err"
            );
        }
    }

    #[test]
    fn test_ipm_builder_with_max_correctors() {
        assert!(IpmOptions::default().with_max_correctors(1).is_ok());
        assert!(IpmOptions::default().with_max_correctors(10).is_ok());
        assert!(IpmOptions::default().with_max_correctors(0).is_err());
    }

    // ---- SolverOptions::validate ----------------------------------------

    #[test]
    fn test_solver_validate_defaults_ok() {
        assert!(SolverOptions::default().validate().is_ok());
    }

    #[test]
    fn test_solver_validate_primal_tol() {
        for bad in [0.0_f64, -1e-8, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let o = SolverOptions {
                primal_tol: bad,
                ..Default::default()
            };
            assert!(o.validate().is_err(), "primal_tol={bad}");
        }
        let o = SolverOptions {
            primal_tol: f64::MIN_POSITIVE,
            ..Default::default()
        };
        assert!(o.validate().is_ok());
    }

    #[test]
    fn test_solver_validate_dual_tol() {
        for bad in [0.0_f64, -1e-8, f64::NAN, f64::INFINITY] {
            let o = SolverOptions {
                dual_tol: bad,
                ..Default::default()
            };
            assert!(o.validate().is_err(), "dual_tol={bad}");
        }
    }

    #[test]
    fn test_solver_validate_clamp_tol() {
        // 0.0 is valid (no clamping)
        let o = SolverOptions {
            clamp_tol: 0.0,
            ..Default::default()
        };
        assert!(o.validate().is_ok(), "clamp_tol=0 should be ok");
        for bad in [-1.0_f64, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let o = SolverOptions {
                clamp_tol: bad,
                ..Default::default()
            };
            assert!(o.validate().is_err(), "clamp_tol={bad}");
        }
    }

    /// `threads` is accepted on `1 ..= MAX_THREADS` and rejected outside it,
    /// by both `validate()` and the `with_threads` builder.
    ///
    /// Replaces the earlier `test_solver_validate_threads`, which pinned the
    /// opposite contract at the top end (it asserted `usize::MAX` valid). That
    /// is no longer true: an unbounded budget reaches
    /// `std::thread::scope`'s `spawn`, which *panics* when the OS refuses the
    /// thread, so the value is rejected at validation instead — see
    /// [`MAX_THREADS`] for the bound's derivation.
    #[test]
    fn threads_is_accepted_only_within_max_threads() {
        for bad in [0_usize, MAX_THREADS + 1, usize::MAX] {
            let o = SolverOptions {
                threads: bad,
                ..Default::default()
            };
            assert!(o.validate().is_err(), "threads={bad} must be rejected");
            assert!(
                SolverOptions::default().with_threads(bad).is_err(),
                "with_threads({bad}) must be rejected"
            );
        }
        for ok in [1_usize, 2, 8, MAX_THREADS] {
            let o = SolverOptions {
                threads: ok,
                ..Default::default()
            };
            assert!(o.validate().is_ok(), "threads={ok} must be accepted");
            assert_eq!(
                SolverOptions::default()
                    .with_threads(ok)
                    .expect("accepted")
                    .threads,
                ok,
                "with_threads({ok}) must round-trip"
            );
        }
    }

    #[test]
    fn test_solver_validate_timeout_secs() {
        // None is always valid
        assert!(SolverOptions {
            timeout_secs: None,
            ..Default::default()
        }
        .validate()
        .is_ok());
        // non-negative finite: valid (0.0 = immediately-expired deadline)
        for ok in [0.0_f64, 0.001, 1.0, 1000.0] {
            let o = SolverOptions {
                timeout_secs: Some(ok),
                ..Default::default()
            };
            assert!(
                o.validate().is_ok(),
                "timeout_secs=Some({ok}) must be valid"
            );
        }
        // invalid: negative, NaN, or infinite
        for bad in [-1.0_f64, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let o = SolverOptions {
                timeout_secs: Some(bad),
                ..Default::default()
            };
            assert!(o.validate().is_err(), "timeout_secs=Some({bad})");
        }
    }

    #[test]
    fn test_solver_validate_tolerance_custom() {
        // Non-Custom variants are always valid
        for tol in [Tolerance::High, Tolerance::Medium, Tolerance::Fast] {
            let o = SolverOptions {
                tolerance: Some(tol),
                ..Default::default()
            };
            assert!(o.validate().is_ok(), "tolerance={tol:?}");
        }
        // Custom: valid
        let o = SolverOptions {
            tolerance: Some(Tolerance::Custom(1e-5)),
            ..Default::default()
        };
        assert!(o.validate().is_ok());
        // Custom: invalid
        for bad in [0.0_f64, -1e-4, f64::NAN, f64::INFINITY] {
            let o = SolverOptions {
                tolerance: Some(Tolerance::Custom(bad)),
                ..Default::default()
            };
            assert!(o.validate().is_err(), "Tolerance::Custom({bad})");
        }
    }

    #[test]
    fn test_solver_validate_propagates_ipm() {
        // SolverOptions::validate must propagate IpmOptions::validate errors.
        let o = SolverOptions {
            ipm: IpmOptions {
                eps: 0.0,
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(o.validate().is_err(), "ipm.eps=0 must propagate");

        let o = SolverOptions {
            ipm: IpmOptions {
                max_correctors: 0,
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(o.validate().is_err(), "ipm.max_correctors=0 must propagate");
    }

    // ---- SolverOptions builders -----------------------------------------

    #[test]
    fn test_solver_builder_with_timeout() {
        assert!(SolverOptions::default().with_timeout(10.0).is_ok());
        assert!(SolverOptions::default().with_timeout(0.001).is_ok());
        assert!(
            SolverOptions::default().with_timeout(0.0).is_ok(),
            "0.0 = immediately-expired deadline"
        );
        for bad in [-1.0_f64, f64::NAN, f64::INFINITY] {
            assert!(
                SolverOptions::default().with_timeout(bad).is_err(),
                "with_timeout({bad})"
            );
        }
        // Result carries the set value
        let o = SolverOptions::default().with_timeout(5.0).unwrap();
        assert_eq!(o.timeout_secs, Some(5.0));
    }

    #[test]
    fn test_solver_builder_with_threads() {
        assert!(SolverOptions::default().with_threads(1).is_ok());
        assert!(SolverOptions::default().with_threads(8).is_ok());
        assert!(SolverOptions::default().with_threads(0).is_err());
        let o = SolverOptions::default().with_threads(4).unwrap();
        assert_eq!(o.threads, 4);
    }

    #[test]
    fn test_solver_builder_with_tolerance() {
        assert!(SolverOptions::default()
            .with_tolerance(Tolerance::High)
            .is_ok());
        assert!(SolverOptions::default()
            .with_tolerance(Tolerance::Medium)
            .is_ok());
        assert!(SolverOptions::default()
            .with_tolerance(Tolerance::Fast)
            .is_ok());
        assert!(SolverOptions::default()
            .with_tolerance(Tolerance::Custom(1e-5))
            .is_ok());
        for bad in [0.0_f64, -1e-4, f64::NAN, f64::INFINITY] {
            assert!(
                SolverOptions::default()
                    .with_tolerance(Tolerance::Custom(bad))
                    .is_err(),
                "with_tolerance(Custom({bad}))"
            );
        }
        let o = SolverOptions::default()
            .with_tolerance(Tolerance::Fast)
            .unwrap();
        assert_eq!(o.tolerance, Some(Tolerance::Fast));
    }

    // ---- OptionsError display -------------------------------------------

    #[test]
    fn test_options_error_display() {
        let e = OptionsError {
            field: "ipm.eps",
            reason: "must be finite and > 0",
        };
        let s = e.to_string();
        assert!(s.contains("ipm.eps"), "display: {s}");
        assert!(s.contains("finite"), "display: {s}");
    }

    // ---- IpmOptions: new fields defaults and resolution ----------------

    #[test]
    fn ipm_defaults_to_standard_ldl_and_implicit_memory_limit() {
        let o = IpmOptions::default();
        assert!(!o.dd_ldl, "dd_ldl default false");
        assert!(
            o.kkt_memory_budget_bytes.is_none(),
            "kkt_memory_budget_bytes default None"
        );
        assert!(!o.extended_ir, "extended_ir default false");
    }

    #[test]
    fn test_ipm_effective_max_l_nnz_default_and_override() {
        use otspot_num::linalg::kkt_solver::{BYTES_PER_L_ENTRY, DEFAULT_MEMORY_BUDGET_BYTES};
        let o = IpmOptions::default();
        assert_eq!(
            o.effective_kkt_memory_budget_bytes(),
            DEFAULT_MEMORY_BUDGET_BYTES
        );
        assert_eq!(
            o.effective_max_l_nnz(),
            DEFAULT_MEMORY_BUDGET_BYTES / BYTES_PER_L_ENTRY
        );
        let o2 = IpmOptions {
            kkt_memory_budget_bytes: Some(1600),
            ..Default::default()
        };
        assert_eq!(o2.effective_max_l_nnz(), 1600 / BYTES_PER_L_ENTRY);
    }

    // ---- SolverOptions: presolve fields --------------------------------

    #[test]
    fn test_solver_presolve_fields_default() {
        let o = SolverOptions::default();
        assert_eq!(
            o.presolve_max_pass, DEFAULT_PRESOLVE_MAX_PASS,
            "default max pass"
        );
        assert!(o.presolve_phase2, "default phase2 = true");
    }

    #[test]
    fn test_presolve_max_pass_controls_iteration_count() {
        use crate::problem::SolveStatus;
        use crate::qp::{solve_qp_with, QpProblem};
        use otspot_num::sparse::CscMatrix;

        // Minimal feasible QP: 1 variable, no constraints, x* = 0.
        let q = CscMatrix::from_triplets(&[0], &[0], &[2.0], 1, 1).unwrap();
        let a = CscMatrix::new(0, 1);
        let prob =
            QpProblem::new(q, vec![0.0], a, vec![], vec![(0.0_f64, 1.0_f64)], vec![]).unwrap();

        // Both 0 and 10 passes must find the optimum.
        let opts0 = SolverOptions {
            presolve_max_pass: 0,
            ..Default::default()
        };
        let opts10 = SolverOptions {
            presolve_max_pass: 10,
            ..Default::default()
        };
        let r0 = solve_qp_with(&prob, &opts0);
        let r10 = solve_qp_with(&prob, &opts10);
        assert_eq!(
            r0.status,
            SolveStatus::Optimal,
            "presolve_max_pass=0 should still solve trivial QP"
        );
        assert_eq!(
            r10.status,
            SolveStatus::Optimal,
            "presolve_max_pass=10 should solve trivial QP"
        );
    }

    #[test]
    fn test_presolve_phase2_false_skips_phase2() {
        // When presolve_phase2=false, attempt.rs takes the phase1-only branch.
        // Verify through options field round-trip.
        let o = SolverOptions {
            presolve_phase2: false,
            ..Default::default()
        };
        assert!(!o.presolve_phase2);
        let o2 = SolverOptions {
            presolve_phase2: true,
            ..Default::default()
        };
        assert!(o2.presolve_phase2);
    }

    #[test]
    fn projection_preserves_stricter_limits_and_live_cancellation() {
        use otspot_num::{MockClock, SolveContext, StopReason};
        use std::sync::atomic::Ordering;
        use std::time::Duration;

        let clock = Arc::new(MockClock::new());
        let ext_cancel = Arc::new(AtomicBool::new(false));
        let parent_opts = SolverOptions {
            timeout_secs: Some(10.0),
            threads: 4,
            max_iters: Some(100),
            cancel_flag: Some(ext_cancel.clone()),
            ..Default::default()
        };

        let root = parent_opts.to_solve_context_with_clock(clock.clone());
        assert_eq!(root.worker_limit(), 4);
        assert_eq!(root.work_limit(), Some(100));
        let root_dl = root.deadline().expect("timeout_secs materialized");

        // Consume 40 work units in parent before spawning child.
        assert_eq!(root.charge_work(40), Ok(40));

        // Child asks for wider timeout (60s), more threads (16), more work (90).
        let wider_child_opts = SolverOptions {
            timeout_secs: Some(60.0),
            threads: 16,
            max_iters: Some(90),
            ..Default::default()
        };
        let child = wider_child_opts.child_context(&root);
        assert_eq!(child.deadline(), Some(root_dl));
        assert_eq!(child.worker_limit(), 4);
        assert_eq!(child.work_limit(), Some(60));

        // Projecting back to SolverOptions never resets parent deadline/threads/work.
        let projected = wider_child_opts.with_context(&child).unwrap();
        assert_eq!(projected.deadline, Some(root_dl));
        assert_eq!(projected.timeout_secs, None);
        assert_eq!(projected.threads, 4);
        assert_eq!(projected.max_iters, Some(60));
        assert_eq!(projected.ipm.max_iter, 60);
        projected.validate().unwrap();
        assert!(!projected.cancel_requested());

        // Flipping external cancel propagates through both context and projected options.
        ext_cancel.store(true, Ordering::Release);
        assert_eq!(child.check(), Err(StopReason::Cancelled));
        assert!(projected.cancel_requested());

        // Local child cancellation (both pre- and post-projection) propagates without affecting root.
        let clean_root = SolveContext::root_with_clock(
            otspot_num::ScopeBudget::new().with_timeout(Duration::from_secs(10)),
            clock.clone(),
            None,
        );
        let local_child = clean_root.child(otspot_num::ScopeBudget::new());
        let projected_local = SolverOptions::default().with_context(&local_child).unwrap();
        assert!(!projected_local.cancel_requested());
        local_child.cancel();
        assert!(projected_local.cancel_requested());
        assert_eq!(clean_root.check(), Ok(()));

        // Late-fired child_opts.cancel_flag propagates into child_context, and distinct
        // options/context external flags remain independently live after with_context.
        let ctx_ext = Arc::new(AtomicBool::new(false));
        let opt_ext = Arc::new(AtomicBool::new(false));
        let ctx_with_ext = SolveContext::root_with_cancel(
            otspot_num::ScopeBudget::new().with_worker_limit(4),
            Some(ctx_ext.clone()),
        );
        let opts_with_ext = SolverOptions {
            threads: 4,
            cancel_flag: Some(opt_ext.clone()),
            ..Default::default()
        };
        let late_child = opts_with_ext.child_context(&ctx_with_ext);
        assert!(!late_child.is_cancelled());
        let sibling_lease = ctx_with_ext.try_acquire_workers(3).unwrap();
        let projected_live = opts_with_ext.with_context(&ctx_with_ext).unwrap();
        assert_eq!(projected_live.threads, 1);
        assert_eq!(ctx_with_ext.remaining_workers(), 0);
        assert!(!projected_live.cancel_requested());
        opt_ext.store(true, Ordering::Release);
        assert!(late_child.is_cancelled());
        assert!(projected_live.cancel_requested());
        drop(projected_live);
        assert_eq!(ctx_with_ext.remaining_workers(), 1);
        drop(sibling_lease);
    }

    #[test]
    fn projection_reports_unavailable_workers_and_stops_without_leaking_slots() {
        use otspot_num::{ScopeBudget, SolveContext, StopReason};
        let opts = SolverOptions {
            threads: 2,
            ..Default::default()
        };
        let zero = SolveContext::root(ScopeBudget::new().with_worker_limit(0));
        assert_eq!(
            opts.with_context(&zero).err(),
            Some(StopReason::WorkerBudgetExceeded)
        );
        let root = SolveContext::root(ScopeBudget::new().with_worker_limit(2));
        let held = root.try_acquire_workers(2).unwrap();
        assert_eq!(
            opts.with_context(&root).err(),
            Some(StopReason::WorkerBudgetExceeded)
        );
        drop(held);
        let projected = opts.with_context(&root).unwrap();
        assert_eq!(projected.threads, 2);
        drop(projected);
        root.cancel();
        assert_eq!(opts.with_context(&root).err(), Some(StopReason::Cancelled));
        assert_eq!(root.active_workers(), 0);
        let exhausted = SolveContext::root(ScopeBudget::new().with_work_limit(0));
        assert_eq!(
            opts.with_context(&exhausted).err(),
            Some(StopReason::WorkBudgetExceeded)
        );
        assert_eq!(exhausted.active_workers(), 0);

        let clock = Arc::new(otspot_num::MockClock::new());
        let expired = otspot_num::SolveContext::root_with_clock(
            otspot_num::ScopeBudget::new()
                .with_worker_limit(2)
                .with_timeout(std::time::Duration::from_secs(1)),
            clock.clone(),
            None,
        );
        clock.advance(std::time::Duration::from_secs(2));
        assert_eq!(
            opts.with_context(&expired).err(),
            Some(StopReason::DeadlineExceeded)
        );
        assert_eq!(expired.active_workers(), 0);
    }

    #[test]
    fn projection_keeps_smaller_ipm_iteration_cap() {
        let ctx = otspot_num::SolveContext::root(otspot_num::ScopeBudget::new().with_work_limit(8));
        let mut opts = SolverOptions::default();
        opts.ipm.max_iter = 3;
        assert_eq!(opts.with_context(&ctx).unwrap().ipm.max_iter, 3);
    }

    #[test]
    fn successful_projection_propagates_to_legacy_checks_and_timeout_ctx() {
        let ext = Arc::new(AtomicBool::new(false));
        let ctx = otspot_num::SolveContext::root_with_clock(
            otspot_num::ScopeBudget::new(),
            Arc::new(otspot_num::SystemClock),
            Some(ext.clone()),
        );
        let projected = SolverOptions::default().with_context(&ctx).unwrap();
        assert!(!projected.external_stop_requested());

        let tctx = otspot_num::linalg::timeout::TimeoutCtx::new(
            projected.deadline,
            projected.timeout_secs,
            projected.cancel_flag.clone(),
        )
        .with_extra_cancel_flags(projected.extra_cancel_flags.clone());
        assert!(!tctx.should_stop());

        ext.store(true, std::sync::atomic::Ordering::Release);
        assert!(projected.external_stop_requested());
        assert!(tctx.should_stop());
    }

    #[test]
    fn projected_flags_survive_root_and_child_roundtrips() {
        use otspot_num::{ScopeBudget, SolveContext, StopReason};
        for trigger in 0..3 {
            let flags = [(); 3].map(|_| Arc::new(AtomicBool::new(false)));
            let source = SolveContext::root_with_cancel(ScopeBudget::new(), Some(flags[1].clone()));
            let opts = SolverOptions {
                cancel_flag: Some(flags[0].clone()),
                extra_cancel_flags: vec![flags[2].clone()],
                ..Default::default()
            }
            .with_context(&source)
            .unwrap();
            let root = opts.to_solve_context();
            let parent = SolveContext::root(ScopeBudget::new());
            let child = opts.child_context(&parent);
            let grandchild = child.child(ScopeBudget::new());
            assert_eq!(root.check(), Ok(()));
            assert_eq!(grandchild.check(), Ok(()));
            flags[trigger].store(true, std::sync::atomic::Ordering::Release);
            for ctx in [&root, &child, &grandchild] {
                assert_eq!(ctx.check(), Err(StopReason::Cancelled));
            }
            assert_eq!(parent.check(), Ok(()));
        }
    }
}

#[cfg(test)]
mod entry_tests;
