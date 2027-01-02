//! High-level algebraic modeling API for linear programs.
//!
//! # Example
//! ```
//! use otspot_model::{Model, constraint};
//!
//! let mut model = Model::new("production");
//! let x = model.add_var("x", 0.0, f64::INFINITY);
//! let y = model.add_var("y", 0.0, 10.0);
//! model.add_constraint(constraint!((2.0 * x + 3.0 * y) <= 12.0));
//! model.add_constraint(constraint!((x + y) >= 3.0));
//! model.minimize(x + 2.0 * y);
//! let result = model.solve().unwrap();
//! println!("x = {}", result[x]);
//! ```

use crate::constraint::{Constraint, ConstraintSense};
use crate::expression::Expression;
use crate::quad_expr::{quad_to_csc, QuadExpr};
use crate::variable::{VarKind, Variable};

use crate::variable::VariableDefinition;

use otspot_core::conic::ConeBlock;
use otspot_core::options::Tolerance;
use otspot_core::problem::{ConstraintType, LpProblem, SolveRoute, SolveStats, SolveStatus};
use otspot_core::sparse::CscMatrix;
use std::collections::BTreeMap;
use std::fmt;
use std::ops::Index;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

static NEXT_MODEL_ID: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// Optimization sense
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
enum OptimizationSense {
    Minimize,
    Maximize,
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

/// A linear programming model built using the algebraic modeling API.
pub struct Model {
    model_id: u64,
    name: Option<String>,
    variables: Vec<VariableDefinition>,
    constraints: Vec<Constraint>,
    quadratic_constraints: Vec<(QuadExpr, f64)>,
    /// Second-order cone constraints: (vector affine parts, scalar affine t) meaning ||terms||_2 <= t.
    soc_constraints: Vec<(Vec<Expression>, Expression)>,
    dense_constraints: Vec<(ConeBlock, Vec<Expression>)>,
    objective: Option<Expression>,
    sense: OptimizationSense,
    /// Quadratic objective Q matrix for QP problems (None = LP mode).
    /// Convention: min 1/2 x^T Q x + c^T x  ("1/2あり" standard).
    quadratic_objective: Option<CscMatrix>,
    /// Error message from the most recent DSL quad conversion failure (NaN/OOB
    /// coefficient that `quad_to_csc` rejected).  Cleared at the **start** of
    /// every `apply_objective` call so a subsequent valid `minimize`/`maximize`
    /// always resets it.  Checked by `validate_objective` as the sole indicator
    /// that the current DSL quad is invalid.
    quad_dsl_error: Option<String>,
    /// Constant term extracted from the objective expression (e.g. the `+4.0`
    /// in `minimize(x*x - 4.0*x + 4.0)`).  Added to every `signed_obj` result
    /// after the maximize sign-flip, independent of `obj_offset`.
    /// Reset on every `minimize`/`maximize` call to avoid double-counting.
    obj_expr_constant: f64,
    invalid_inputs: BTreeMap<&'static str, String>,
    /// Timeout for QP solve in seconds (None = unlimited).
    timeout_secs: Option<f64>,
    #[cfg(test)]
    conic_parent: Option<otspot_core::SolveContext>,
    /// 収束精度プリセット（None = デフォルト Medium = 1e-6）
    tolerance: Option<Tolerance>,
    /// Presolve 有効/無効（None = SolverOptions::default() に従う = true）
    presolve: Option<bool>,
    /// 並列 thread 上限。None = SolverOptions::default() = 1 (serial)。
    threads: Option<usize>,
    /// 目的関数定数オフセット (QP: 1/2 x^T Q x + c^T x + offset, LP: c^T x + offset)
    obj_offset: f64,
    /// Shared cooperative-cancellation flag threaded into the underlying
    /// solver's `SolverOptions::cancel_flag` / `ConicOptions::cancel_flag`
    /// (checked at the same cadence as the wall-clock deadline in every
    /// LP/QP/MIP loop, and in the convex-QCQP bridge). `None` (default): no
    /// cancellation hook, `solve()` runs to its normal stop condition.
    cancel_flag: Option<Arc<AtomicBool>>,
}

impl Model {
    /// Create a new, empty model with the given name.
    pub fn new(name: &str) -> Self {
        Model {
            model_id: NEXT_MODEL_ID.fetch_add(1, Ordering::Relaxed),
            name: Some(name.to_string()),
            variables: Vec::new(),
            constraints: Vec::new(),
            quadratic_constraints: Vec::new(),
            soc_constraints: Vec::new(),
            dense_constraints: Vec::new(),
            objective: None,
            sense: OptimizationSense::Minimize,
            quadratic_objective: None,
            quad_dsl_error: None,
            obj_expr_constant: 0.0,
            invalid_inputs: BTreeMap::new(),
            timeout_secs: None,
            #[cfg(test)]
            conic_parent: None,
            tolerance: None,
            presolve: None,
            threads: None,
            obj_offset: 0.0,
            cancel_flag: None,
        }
    }

    /// Set a timeout for QP solve operations.
    pub fn set_timeout(&mut self, secs: f64) {
        if let Err(err) = self.try_set_timeout(secs) {
            self.record_input_error("timeout", err);
        }
    }

    /// Set a timeout for solve operations, returning an error for invalid input.
    pub fn try_set_timeout(&mut self, secs: f64) -> Result<&mut Self, ModelError> {
        validate_timeout(secs)?;
        self.timeout_secs = Some(secs);
        self.invalid_inputs.remove("timeout");
        Ok(self)
    }

    /// 並列 thread 上限を設定する。範囲は `otspot_core` の `SolverOptions` と
    /// 同じ `1 ..= MAX_THREADS`。範囲外 (`0` または `MAX_THREADS` 超) は
    /// `set_timeout` と同じく不正なユーザ入力として記録し、`solve()` 前に
    /// `ModelError::InvalidInput` を返す (solve 内部の汎用エラーに落とさない)。
    /// LP / QP / 非凸 multistart すべてに影響する共通設定。
    pub fn set_threads(&mut self, n: usize) -> &mut Self {
        match validate_threads(n) {
            Ok(()) => {
                self.threads = Some(n);
                self.invalid_inputs.remove("threads");
            }
            Err(err) => self.record_input_error("threads", err),
        }
        self
    }

    /// 精度プリセットを設定する。
    pub fn set_tolerance(&mut self, tol: Tolerance) -> &mut Self {
        self.tolerance = Some(tol);
        self
    }

    /// Presolve の有効/無効を設定する（デフォルト: true）。
    pub fn set_presolve(&mut self, flag: bool) -> &mut Self {
        self.presolve = Some(flag);
        self
    }

    /// Install a shared cooperative-cancellation flag: setting it to `true`
    /// from another thread makes the next check point inside the running
    /// `solve()` stop early, the same way a wall-clock deadline expiry does
    /// (`solve()` returns `Err(ModelError::Timeout)` /
    /// `Err(ModelError::SolveError(SolveError::Timeout))`, whichever the
    /// underlying route already uses for deadline expiry). `solve()` itself
    /// never spawns threads or touches OS signals; this is a plumbing hook
    /// for callers that need to interrupt a solve from outside its own
    /// thread -- e.g. `otspot-py`'s `Model.solve()`, which polls
    /// `Python::check_signals` on a worker-thread boundary to turn a Ctrl-C
    /// during a long solve into `KeyboardInterrupt` instead of leaving it
    /// queued until the solve returns on its own.
    ///
    /// Covers the LP, QP, MIP, and convex-QCQP-bridge solve routes (every
    /// route reachable from this DSL's public API). The nonconvex spatial
    /// B&B (`otspot_core::conic::GlobalOptions`) and MISOCP B&B
    /// (`otspot_core::conic::misocp::BbOptions`) sub-routes inside the QCQP
    /// path have no `cancel_flag` field in `otspot-core` today (wall-clock
    /// `deadline` only) -- a pre-existing gap in those two option types,
    /// unrelated to this hook and not reachable from this DSL either way
    /// (quadratic/SOC constraints have no `add_qc_le`/`add_soc_le` binding
    /// in `otspot-py`; see `api_manifest.json`'s `out_of_scope`).
    pub fn set_cancel_flag(&mut self, flag: Arc<AtomicBool>) -> &mut Self {
        self.cancel_flag = Some(flag);
        self
    }

    /// Add a decision variable to the model.
    ///
    /// Records an error (deferred to `solve()`) if `lb > ub` or either bound is NaN.
    /// Use [`try_add_var`](Self::try_add_var) to get an immediate `Result`.
    pub fn add_var(&mut self, name: &str, lb: f64, ub: f64) -> Variable {
        match validate_bounds(lb, ub) {
            Ok(()) => self.push_var(name, lb, ub, VarKind::Continuous),
            Err(err) => {
                self.record_input_error("variable_bounds", err);
                self.push_var(name, 0.0, 0.0, VarKind::Continuous)
            }
        }
    }

    /// Add a decision variable, returning an error for invalid bounds.
    pub fn try_add_var(&mut self, name: &str, lb: f64, ub: f64) -> Result<Variable, ModelError> {
        validate_bounds(lb, ub)?;
        Ok(self.push_var(name, lb, ub, VarKind::Continuous))
    }

    /// Add an integer decision variable (must take integral values within `[lb, ub]`).
    ///
    /// Records an error (deferred to `solve()`) if `lb > ub` or either bound is NaN.
    /// Use [`try_add_int_var`](Self::try_add_int_var) to get an immediate `Result`.
    ///
    /// Presence of any integer/binary variable routes `solve()` through the
    /// MILP/MIQP branch-and-bound solver instead of the continuous LP/QP path.
    pub fn add_int_var(&mut self, name: &str, lb: f64, ub: f64) -> Variable {
        match validate_bounds(lb, ub) {
            Ok(()) => self.push_var(name, lb, ub, VarKind::Integer),
            Err(err) => {
                self.record_input_error("variable_bounds", err);
                self.push_var(name, 0.0, 0.0, VarKind::Integer)
            }
        }
    }

    /// Add an integer decision variable, returning an error for invalid bounds.
    pub fn try_add_int_var(
        &mut self,
        name: &str,
        lb: f64,
        ub: f64,
    ) -> Result<Variable, ModelError> {
        validate_bounds(lb, ub)?;
        Ok(self.push_var(name, lb, ub, VarKind::Integer))
    }

    /// Add a binary decision variable (integer, fixed to the `{0, 1}` box).
    pub fn add_binary_var(&mut self, name: &str) -> Variable {
        self.push_var(name, 0.0, 1.0, VarKind::Binary)
    }

    /// Return the name of a variable as given to [`add_var`](Self::add_var).
    ///
    /// # Panics
    /// Panics if `var` belongs to a different model or if `var.index` is out of
    /// range. Use [`try_var_name`](Self::try_var_name) for a non-panicking
    /// checked variant.
    pub fn var_name(&self, var: Variable) -> &str {
        assert_eq!(
            var.model_id, self.model_id,
            "variable belongs to a different model"
        );
        self.variables
            .get(var.index)
            .map(|v| v.name.as_str())
            .expect("variable index out of range")
    }

    /// Return the name of a variable, returning an error instead of panicking.
    ///
    /// Returns `Err` if:
    /// - `var` was created by a different model.
    /// - `var.index` is out of range for this model's variable list.
    pub fn try_var_name(&self, var: Variable) -> Result<&str, ModelError> {
        if var.model_id != self.model_id {
            return Err(ModelError::InvalidInput(
                "variable belongs to a different model".to_string(),
            ));
        }
        self.variables
            .get(var.index)
            .map(|v| v.name.as_str())
            .ok_or_else(|| {
                ModelError::InvalidInput(format!(
                    "variable index {} out of range (model has {} variables)",
                    var.index,
                    self.variables.len()
                ))
            })
    }

    /// Return the integrality requirement of a variable as given to
    /// [`add_var`](Self::add_var)/[`add_int_var`](Self::add_int_var)/
    /// [`add_binary_var`](Self::add_binary_var).
    ///
    /// # Panics
    /// Panics if `var` belongs to a different model or if `var.index` is out
    /// of range. Use [`try_var_kind`](Self::try_var_kind) for a non-panicking
    /// checked variant.
    pub fn var_kind(&self, var: Variable) -> VarKind {
        assert_eq!(
            var.model_id, self.model_id,
            "variable belongs to a different model"
        );
        self.variables
            .get(var.index)
            .map(|v| v.kind)
            .expect("variable index out of range")
    }

    /// Return the integrality requirement of a variable, returning an error
    /// instead of panicking. See [`var_kind`](Self::var_kind).
    pub fn try_var_kind(&self, var: Variable) -> Result<VarKind, ModelError> {
        if var.model_id != self.model_id {
            return Err(ModelError::InvalidInput(
                "variable belongs to a different model".to_string(),
            ));
        }
        self.variables
            .get(var.index)
            .map(|v| v.kind)
            .ok_or_else(|| {
                ModelError::InvalidInput(format!(
                    "variable index {} out of range (model has {} variables)",
                    var.index,
                    self.variables.len()
                ))
            })
    }

    fn push_var(&mut self, name: &str, lb: f64, ub: f64, kind: VarKind) -> Variable {
        let index = self.variables.len();
        self.variables.push(VariableDefinition {
            name: name.to_string(),
            lower_bound: lb,
            upper_bound: ub,
            kind,
        });
        Variable {
            index,
            model_id: self.model_id,
        }
    }

    /// Add a constraint to the model.
    pub fn add_constraint(&mut self, c: Constraint) -> &mut Self {
        if let Some(v) = c
            .lhs
            .coefficients
            .keys()
            .find(|v| v.model_id != self.model_id)
        {
            let msg = format!(
                "constraint lhs: var {} belongs to model {}, not this model ({})",
                v.index, v.model_id, self.model_id
            );
            self.record_input_error("constraint_cross_model", ModelError::InvalidInput(msg));
            return self;
        }
        self.constraints.push(c);
        self
    }

    /// Add a convex quadratic constraint `expr <= rhs`.
    ///
    /// This extends the algebraic DSL to QCQP/MIQCP models. For example,
    /// `model.add_qc_le(x * x + y * y, 1.0)` represents the unit disk.
    /// Second-order cone constraints such as `||v||_2 <= t` can be expressed
    /// as `sum(v_i * v_i) <= t * t` when the right-hand side is constant.
    pub fn add_qc_le(&mut self, expr: impl Into<QuadExpr>, rhs: f64) -> &mut Self {
        self.quadratic_constraints.push((expr.into(), rhs));
        self
    }

    /// Add a second-order cone constraint `||terms||_2 <= t`.
    ///
    /// `terms` are affine expressions forming the cone's vector part and `t` is
    /// an affine expression bounding its Euclidean norm. Routed to the conic
    /// solver (or its mixed-integer branch-and-bound when integer variables are
    /// present). Example: `model.add_soc_le(vec![1.0 * x, 1.0 * y], 1.0 * t)`.
    pub fn add_soc_le(&mut self, terms: Vec<Expression>, t: Expression) -> &mut Self {
        self.soc_constraints.push((terms, t));
        self
    }

    /// Add the closed exponential cone constraint `y exp(x/y) <= t`.
    /// The boundary at `y = 0` requires `x <= 0` and `t >= 0`.
    pub fn add_exp_cone(&mut self, x: Expression, y: Expression, t: Expression) -> &mut Self {
        self.dense_constraints
            .push((ConeBlock::Exponential, vec![t, y, x]));
        self
    }

    /// Require a symmetric matrix of affine expressions to be PSD.
    /// Supply unscaled lower-triangular entries in row order, e.g. `[a,b,c]`
    /// for `[[a,b],[b,c]]`. The solver checks the length against `order`.
    pub fn add_psd(&mut self, order: usize, lower: Vec<Expression>) -> &mut Self {
        self.dense_constraints.push((ConeBlock::Psd(order), lower));
        self
    }

    fn has_cone_constraints(&self) -> bool {
        !self.soc_constraints.is_empty() || !self.dense_constraints.is_empty()
    }

    /// Set the objective to minimize the given expression.
    ///
    /// Accepts any linear [`Expression`] or quadratic [`QuadExpr`] (e.g. `x * x`,
    /// `x * y`, `x.pow2()`).  When quadratic terms are present the Q matrix is
    /// built automatically using the 1/2 xᵀQx convention and the model is routed
    /// through the QP solver.
    pub fn minimize(&mut self, obj: impl Into<QuadExpr>) -> &mut Self {
        self.apply_objective(obj.into(), OptimizationSense::Minimize)
    }

    /// Set the objective to maximize the given expression.
    ///
    /// See [`minimize`](Self::minimize) for details on quadratic support.
    /// For maximization the Q matrix is negated internally (Q → -Q).
    pub fn maximize(&mut self, obj: impl Into<QuadExpr>) -> &mut Self {
        self.apply_objective(obj.into(), OptimizationSense::Maximize)
    }

    /// Validate the current objective state.  Called once in `solve()` before
    /// building the LP/QP/MIP problem so that the **actual objective being
    /// solved** is always verified, regardless of setter order.
    ///
    /// Checks (pure function — no side effects):
    /// - `quad_dsl_error` is None (no stale DSL quad conversion failure)
    /// - Linear coefficient values are finite
    /// - Linear variable `model_id`s match this model
    /// - `obj_expr_constant` is finite
    /// - Q matrix values (if present) are finite
    fn validate_objective(&self) -> Result<(), ModelError> {
        if let Some(msg) = &self.quad_dsl_error {
            return Err(ModelError::InvalidInput(msg.clone()));
        }
        let Some(obj) = self.objective.as_ref() else {
            return Ok(()); // NoObjective handled separately by caller
        };
        for (&var, &coef) in &obj.coefficients {
            if var.model_id != self.model_id {
                return Err(ModelError::InvalidInput(format!(
                    "objective: linear term (var {}) belongs to model {}, not this model ({})",
                    var.index, var.model_id, self.model_id
                )));
            }
            if !coef.is_finite() {
                return Err(ModelError::InvalidInput(format!(
                    "objective: non-finite linear coefficient for var {}: {coef}",
                    var.index
                )));
            }
        }
        if !self.obj_expr_constant.is_finite() {
            return Err(ModelError::InvalidInput(format!(
                "objective: non-finite constant term: {}",
                self.obj_expr_constant
            )));
        }
        if !self.obj_offset.is_finite() {
            return Err(ModelError::InvalidInput(format!(
                "objective: non-finite obj_offset: {}",
                self.obj_offset
            )));
        }
        if let Some(q) = &self.quadratic_objective {
            if let Some(&v) = q.values().iter().find(|v| !v.is_finite()) {
                return Err(ModelError::InvalidInput(format!(
                    "objective: non-finite Q coefficient: {v}"
                )));
            }
        }
        Ok(())
    }

    /// Install a Q matrix and clear any stale DSL quad error.
    fn install_quad(&mut self, q: CscMatrix) {
        self.quadratic_objective = Some(q);
        self.quad_dsl_error = None;
    }

    /// Record a DSL quad failure.  Clears Q and records the error for
    /// `validate_objective` to surface at solve time.
    fn fail_dsl_quad(&mut self, msg: String) {
        self.quadratic_objective = None;
        self.quad_dsl_error = Some(msg);
    }

    /// Transition to a pure-linear objective: clear any stored Q matrix.
    fn replace_with_linear_objective(&mut self) {
        self.quadratic_objective = None;
    }

    /// Return an error message if `q` contains any variable from a different
    /// model, checking **both** linear coefficients and quad pairs (P2-d/P2-f).
    /// Returns `None` when all variables belong to this model.
    fn find_foreign_var_error(&self, q: &QuadExpr) -> Option<String> {
        // Linear part: coefficient keys are Variable structs with model_id.
        // The c-vector build reconstructs Variables with self.model_id, so
        // foreign vars would be silently dropped — detect and reject instead.
        if let Some(&v) = q
            .linear
            .coefficients
            .keys()
            .find(|v| v.model_id != self.model_id)
        {
            return Some(format!(
                "linear term (var {}) belongs to model {}, not this model ({})",
                v.index, v.model_id, self.model_id
            ));
        }
        // Quad part
        if let Some(&(va, vb)) = q
            .quad
            .keys()
            .find(|(va, vb)| va.model_id != self.model_id || vb.model_id != self.model_id)
        {
            return Some(format!(
                "quad term ({},{}) belongs to model(s) {}/{}, not this model ({})",
                va.index, vb.index, va.model_id, vb.model_id, self.model_id
            ));
        }
        None
    }

    /// Shared implementation for `minimize`/`maximize`.
    fn apply_objective(&mut self, q: QuadExpr, sense: OptimizationSense) -> &mut Self {
        // Clear any stale DSL quad error from a previous call.  This is the
        // key invariant: every `minimize`/`maximize` call starts with a clean
        // slate so that a subsequent valid quad always replaces an earlier
        // invalid one (P2-i root fix).
        self.quad_dsl_error = None;
        // Validate ALL variables (linear + quad) up front so foreign vars are
        // always rejected, whether the expression is pure-linear, pure-quad, or
        // mixed (P2-d: quad-only; P2-f: linear part was silently dropped).
        if let Some(msg) = self.find_foreign_var_error(&q) {
            self.fail_dsl_quad(msg);
        } else if !q.quad.is_empty() {
            match quad_to_csc(&q.quad, self.variables.len()) {
                Ok(csc) => self.install_quad(csc),
                Err(msg) => self.fail_dsl_quad(msg),
            }
        } else {
            self.replace_with_linear_objective();
        }
        // Fold the objective constant (e.g. `+4.0` in `x*x - 4x + 4.0`) into
        // obj_expr_constant.  Reset on every call so re-minimize never
        // double-counts.
        self.obj_expr_constant = q.linear.constant;
        self.objective = Some(q.linear);
        self.sense = sense;
        self
    }

    /// Sets a constant offset added to the objective value:
    /// `objective_value = (1/2 x^T Q x +) c^T x + offset`.
    pub fn set_obj_offset(&mut self, offset: f64) -> &mut Self {
        self.obj_offset = offset;
        self
    }

    /// Solve the model and return the result.
    ///
    /// # Errors
    /// * `ModelError::NoObjective` if `minimize` or `maximize` was not called.
    /// * `ModelError::SolveError` if the solver returns Infeasible or Unbounded.
    pub fn solve(&mut self) -> Result<ModelResult, ModelError> {
        if let Some(msg) = self.invalid_inputs.values().next() {
            return Err(ModelError::InvalidInput(msg.clone()));
        }

        let obj_expr = self.objective.as_ref().ok_or(ModelError::NoObjective)?;

        // Validate the current objective against the actual stored state.
        // This is the primary defense for all P2-* objective bugs: foreign
        // variables, non-finite coefficients, non-finite constant, non-finite Q.
        // Called here so it covers LP, QP, and MIP build paths with one check.
        self.validate_objective()?;

        let num_vars = self.variables.len();
        let num_constraints = self.constraints.len();

        // --- Build objective vector c ---
        let mid = self.model_id;
        let mut c: Vec<f64> = (0..num_vars)
            .map(|i| {
                obj_expr.coefficient(Variable {
                    index: i,
                    model_id: mid,
                })
            })
            .collect();

        // For maximization, negate c (solver minimizes by default)
        if self.sense == OptimizationSense::Maximize {
            for ci in &mut c {
                *ci = -*ci;
            }
        }

        // --- Build constraint matrix A (triplets) ---
        let mut trip_rows: Vec<usize> = Vec::new();
        let mut trip_cols: Vec<usize> = Vec::new();
        let mut trip_vals: Vec<f64> = Vec::new();
        let mut b: Vec<f64> = Vec::new();
        let mut constraint_types: Vec<ConstraintType> = Vec::new();

        for (i, con) in self.constraints.iter().enumerate() {
            for (&var, &coeff) in &con.lhs.coefficients {
                trip_rows.push(i);
                trip_cols.push(var.index);
                trip_vals.push(coeff);
            }
            // lhs has no constant (normalized), rhs is con.rhs
            b.push(con.rhs);
            constraint_types.push(match con.sense {
                ConstraintSense::Le => ConstraintType::Le,
                ConstraintSense::Ge => ConstraintType::Ge,
                ConstraintSense::Eq => ConstraintType::Eq,
            });
        }

        // Handle zero-constraint case (empty matrix)
        let a = if num_constraints == 0 {
            CscMatrix::new(0, num_vars)
        } else {
            CscMatrix::from_triplets(
                &trip_rows,
                &trip_cols,
                &trip_vals,
                num_constraints,
                num_vars,
            )
            .map_err(map_matrix_build_err)?
        };

        // --- Variable bounds ---
        let bounds: Vec<(f64, f64)> = self
            .variables
            .iter()
            .map(|v| (v.lower_bound, v.upper_bound))
            .collect();

        // --- MIP path: any integer/binary variable routes through branch-and-bound ---
        // (degenerate "no integer var" falls through to the existing LP/QP paths below.)
        let integer_vars: Vec<usize> = self
            .variables
            .iter()
            .enumerate()
            .filter(|(_, v)| v.kind != VarKind::Continuous)
            .map(|(i, _)| i)
            .collect();
        if !self.quadratic_constraints.is_empty() || self.has_cone_constraints() {
            return self.solve_qcqp_internal(
                c,
                a,
                b,
                constraint_types,
                bounds,
                integer_vars,
                self.quadratic_objective.clone(),
            );
        }

        if !integer_vars.is_empty() {
            return self.solve_mip_internal(c, a, b, constraint_types, bounds, integer_vars);
        }

        // --- QP path ---
        if let Some(ref q_orig) = self.quadratic_objective.clone() {
            return self.solve_qp_internal(c, bounds, q_orig.clone(), num_constraints);
        }

        // --- LP path (existing) ---
        let problem = LpProblem::new_general(c, a, b, constraint_types, bounds, self.name.clone())
            .map_err(map_lp_build_err)?;

        let lp_opts = self.solver_options();
        let solver_result = otspot_core::lp::solve_lp_with(&problem, &lp_opts);

        // SolverResult の dual/rc/slack は extract_dual_info によって
        // 元の制約空間 (Eq/Ge/Le) と変数空間 (bounds 込み) で復元済み。
        let orient_dual_like = |mut values: Vec<f64>| {
            if self.sense == OptimizationSense::Maximize {
                for v in &mut values {
                    *v = -*v;
                }
            }
            values
        };
        let lp_extras = |sr: &otspot_core::problem::SolverResult| {
            let dual = if sr.dual_solution.is_empty() {
                None
            } else {
                Some(orient_dual_like(sr.dual_solution.clone()))
            };
            let rc = if sr.reduced_costs.is_empty() {
                None
            } else {
                Some(orient_dual_like(sr.reduced_costs.clone()))
            };
            let slack = if sr.slack.is_empty() {
                None
            } else {
                Some(sr.slack.clone())
            };
            (dual, rc, slack)
        };

        let signed_obj = |raw: f64| -> f64 {
            let oriented = if self.sense == OptimizationSense::Maximize {
                -raw
            } else {
                raw
            };
            oriented + self.obj_offset + self.obj_expr_constant
        };
        let lp_model_id = self.model_id;
        let build_ok = |sr: otspot_core::problem::SolverResult| {
            let (dual, rc, slack) = lp_extras(&sr);
            let status = sr.status.clone();
            ModelResult {
                model_id: lp_model_id,
                status: status.clone(),
                proof: SolutionProof::from_status(&status),
                objective_value: signed_obj(sr.objective),
                solution: sr.solution,
                dual_solution: dual,
                reduced_costs: rc,
                slack,
                bound_duals: orient_dual_like(sr.bound_duals),
                stats: sr.stats,
            }
        };

        match solver_result.status {
            SolveStatus::Optimal => Ok(build_ok(solver_result)),
            // simplex の MaxIterations は解なし (incumbent ありの stall は
            // SuboptimalSolution)。診断 iterate を有効解として返さない。
            SolveStatus::MaxIterations => Err(ModelError::SolveError(SolveError::MaxIterations)),
            SolveStatus::SuboptimalSolution => {
                if solver_result.solution.is_empty() {
                    Err(ModelError::Timeout)
                } else {
                    Ok(build_ok(solver_result))
                }
            }
            SolveStatus::Timeout => Err(ModelError::Timeout),
            SolveStatus::LocallyOptimal
            | SolveStatus::NonconvexLocal
            | SolveStatus::NonconvexGlobal => Err(ModelError::Internal(
                "Unexpected nonconvex status on LP path".to_string(),
            )),
            s => Err(classify_status_error(s)
                .unwrap_or_else(|| ModelError::Internal("unhandled LP status".to_string()))),
        }
    }

    /// Extracts `mat`'s stored `(row, col, value)` triplets directly from its
    /// CSC storage, `O(nnz)`. Never densifies: a per-row dense scan (the
    /// conic bridge's historical approach) costs `O(nrows * ncols)` even when
    /// `mat` is sparse; this walks only the entries `mat` actually stores.
    fn csc_triplets(mat: &CscMatrix) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let nnz = mat.nnz();
        let mut rows = Vec::with_capacity(nnz);
        let mut cols = Vec::with_capacity(nnz);
        let mut vals = Vec::with_capacity(nnz);
        let cp = mat.col_ptr();
        let ri = mat.row_ind();
        let va = mat.values();
        for j in 0..mat.ncols() {
            for k in cp[j]..cp[j + 1] {
                rows.push(ri[k]);
                cols.push(j);
                vals.push(va[k]);
            }
        }
        (rows, cols, vals)
    }

    /// Vertically stacks `top` above `bottom` (same column count) in
    /// `O(nnz(top) + nnz(bottom))`: re-triplets both and shifts `bottom`'s row
    /// indices, without ever materializing a dense stacked-row buffer.
    fn vstack_csc(top: &CscMatrix, bottom: &CscMatrix) -> Result<CscMatrix, ModelError> {
        debug_assert_eq!(top.ncols(), bottom.ncols());
        let (mut rows, mut cols, mut vals) = Self::csc_triplets(top);
        let (brows, bcols, bvals) = Self::csc_triplets(bottom);
        let row_offset = top.nrows();
        rows.extend(brows.into_iter().map(|r| r + row_offset));
        cols.extend(bcols);
        vals.extend(bvals);
        CscMatrix::from_triplets(
            &rows,
            &cols,
            &vals,
            top.nrows() + bottom.nrows(),
            top.ncols(),
        )
        .map_err(map_matrix_build_err)
    }

    /// Splits `a`'s rows by `constraint_types` into a linear-inequality matrix
    /// (`Le` rows unchanged, `Ge` rows sign-flipped to `<=`) and a
    /// linear-equality matrix, without densifying: reads each row of `a`
    /// through one transpose (`a_t`'s column `i` == `a`'s row `i`), so this is
    /// `O(nnz(a))` regardless of `n` (the conic bridge's historical dense
    /// per-row scan was `O(nrows(a) * n)`).
    fn split_linear_rows(
        a: &CscMatrix,
        constraint_types: &[ConstraintType],
        b: &[f64],
        n: usize,
    ) -> Result<(CscMatrix, Vec<f64>, CscMatrix, Vec<f64>), ModelError> {
        let a_t = a.transpose();
        let mut ineq_r = Vec::new();
        let mut ineq_c = Vec::new();
        let mut ineq_v = Vec::new();
        let mut ineq_h = Vec::new();
        let mut eq_r = Vec::new();
        let mut eq_c = Vec::new();
        let mut eq_v = Vec::new();
        let mut b_eq = Vec::new();
        for i in 0..a.nrows() {
            let (idx, val) = a_t.column(i);
            match constraint_types[i] {
                ConstraintType::Le => {
                    let row = ineq_h.len();
                    for (&j, &v) in idx.iter().zip(val) {
                        ineq_r.push(row);
                        ineq_c.push(j);
                        ineq_v.push(v);
                    }
                    ineq_h.push(b[i]);
                }
                ConstraintType::Ge => {
                    let row = ineq_h.len();
                    for (&j, &v) in idx.iter().zip(val) {
                        ineq_r.push(row);
                        ineq_c.push(j);
                        ineq_v.push(-v);
                    }
                    ineq_h.push(-b[i]);
                }
                ConstraintType::Eq => {
                    let row = b_eq.len();
                    for (&j, &v) in idx.iter().zip(val) {
                        eq_r.push(row);
                        eq_c.push(j);
                        eq_v.push(v);
                    }
                    b_eq.push(b[i]);
                }
                _ => {
                    return Err(ModelError::Internal("unknown constraint type".to_string()));
                }
            }
        }
        let ineq = CscMatrix::from_triplets(&ineq_r, &ineq_c, &ineq_v, ineq_h.len(), n)
            .map_err(map_matrix_build_err)?;
        let eq = CscMatrix::from_triplets(&eq_r, &eq_c, &eq_v, b_eq.len(), n)
            .map_err(map_matrix_build_err)?;
        Ok((ineq, ineq_h, eq, b_eq))
    }

    /// Builds one inequality row per finite variable bound (`x_j <= ub` as
    /// `x_j <= ub`, `x_j >= lb` as `-x_j <= -lb`), except a fixed variable
    /// (`lb == ub`) which becomes a single equality row `x_j = lb` instead of
    /// that inequality pair. The equality row is the structurally correct
    /// encoding for a fixed variable and matches the sibling bridge
    /// `conic::qcqp::qp_problem_to_conic`, which already special-cases
    /// `lb == ub` this way (PR #25 review INLINE-B: a consistency fix that
    /// brings this DSL builder in line with the core bridge). The inequality
    /// pair `x_j <= ub`, `-x_j <= -lb` has no strictly feasible slack (both
    /// bind at once), which is the interior-point degeneracy the equality
    /// encoding avoids in principle -- though the conic IPM solves the
    /// two-row encoding fine on the small cases tested, so this is not
    /// motivated by an observed stall. Each row has exactly one nonzero, so
    /// this is `O(number of finite bounds)`, never `O(n^2)`.
    fn bounds_to_rows(
        bounds: &[(f64, f64)],
        n: usize,
    ) -> Result<(CscMatrix, Vec<f64>, CscMatrix, Vec<f64>), ModelError> {
        let mut r = Vec::new();
        let mut c = Vec::new();
        let mut v = Vec::new();
        let mut h = Vec::new();
        let mut eq_r = Vec::new();
        let mut eq_c = Vec::new();
        let mut eq_v = Vec::new();
        let mut eq_h = Vec::new();
        for (j, &(lb, ub)) in bounds.iter().enumerate() {
            if lb.is_finite() && ub.is_finite() && lb == ub {
                eq_r.push(eq_h.len());
                eq_c.push(j);
                eq_v.push(1.0);
                eq_h.push(lb);
                continue;
            }
            if ub.is_finite() {
                r.push(h.len());
                c.push(j);
                v.push(1.0);
                h.push(ub);
            }
            if lb.is_finite() {
                r.push(h.len());
                c.push(j);
                v.push(-1.0);
                h.push(-lb);
            }
        }
        let mat = CscMatrix::from_triplets(&r, &c, &v, h.len(), n).map_err(map_matrix_build_err)?;
        let eq_mat = CscMatrix::from_triplets(&eq_r, &eq_c, &eq_v, eq_h.len(), n)
            .map_err(map_matrix_build_err)?;
        Ok((mat, h, eq_mat, eq_h))
    }
}

#[cfg(test)]
mod conic_bridge_sparse_builder_tests {
    use super::*;

    /// Independent oracle: manually enumerated `(row, col, value)` triplets
    /// for a hand-built 3x4 matrix, compared (as an order-independent set)
    /// against `Model::csc_triplets`'s output.
    #[test]
    fn csc_triplets_matches_hand_built_entries() {
        // row0: [2, 0, -1, 0], row1: [0, 5, 0, 0], row2: [3, 0, 0, 7]
        let rows = [0usize, 0, 1, 2, 2];
        let cols = [0usize, 2, 1, 0, 3];
        let vals = [2.0, -1.0, 5.0, 3.0, 7.0];
        let mat = CscMatrix::from_triplets(&rows, &cols, &vals, 3, 4).unwrap();

        let (r, c, v) = Model::csc_triplets(&mat);
        let mut got: Vec<(usize, usize, i64)> = r
            .into_iter()
            .zip(c)
            .zip(v)
            .map(|((row, col), val)| (row, col, (val * 1000.0).round() as i64))
            .collect();
        got.sort();
        let mut expected: Vec<(usize, usize, i64)> = rows
            .iter()
            .zip(cols.iter())
            .zip(vals.iter())
            .map(|((&row, &col), &val)| (row, col, (val * 1000.0).round() as i64))
            .collect();
        expected.sort();
        assert_eq!(
            got, expected,
            "csc_triplets must recover exactly mat's stored entries"
        );
    }

    /// Independent oracle: vertically stacking a 2x3 and a 3x3 hand-built
    /// matrix must equal a single hand-built matrix with the bottom's rows
    /// shifted by 2 — checked via `to_dense_rows` (fine for this tiny test
    /// matrix per its own doc comment).
    #[test]
    fn vstack_csc_matches_hand_computed_stack() {
        let top = CscMatrix::from_triplets(&[0, 1], &[0, 2], &[1.0, 2.0], 2, 3).unwrap();
        let bottom =
            CscMatrix::from_triplets(&[0, 1, 2], &[1, 0, 2], &[3.0, 4.0, 5.0], 3, 3).unwrap();

        let stacked = Model::vstack_csc(&top, &bottom).unwrap();
        let expected = CscMatrix::from_triplets(
            &[0, 1, 2, 3, 4],
            &[0, 2, 1, 0, 2],
            &[1.0, 2.0, 3.0, 4.0, 5.0],
            5,
            3,
        )
        .unwrap();
        assert_eq!(stacked.to_dense_rows(), expected.to_dense_rows());
    }

    /// Independent oracle: hand-flip `Ge` rows' sign and bucket by
    /// constraint type, compare against `Model::split_linear_rows`'s output.
    #[test]
    fn split_linear_rows_matches_hand_computed_sign_flip_and_bucketing() {
        // r0=[1,0,2] Le, r1=[0,3,0] Ge, r2=[1,1,1] Eq, r3=[0,0,4] Le
        let a = CscMatrix::from_triplets(
            &[0, 0, 1, 2, 2, 2, 3],
            &[0, 2, 1, 0, 1, 2, 2],
            &[1.0, 2.0, 3.0, 1.0, 1.0, 1.0, 4.0],
            4,
            3,
        )
        .unwrap();
        let types = vec![
            ConstraintType::Le,
            ConstraintType::Ge,
            ConstraintType::Eq,
            ConstraintType::Le,
        ];
        let b = vec![5.0, 6.0, 7.0, 8.0];

        let (ineq, ineq_h, eq, b_eq) = Model::split_linear_rows(&a, &types, &b, 3).unwrap();

        assert_eq!(
            ineq.to_dense_rows(),
            vec![
                vec![1.0, 0.0, 2.0],
                vec![0.0, -3.0, 0.0],
                vec![0.0, 0.0, 4.0]
            ],
            "Le rows unchanged, Ge row sign-flipped, Eq row excluded"
        );
        assert_eq!(ineq_h, vec![5.0, -6.0, 8.0]);
        assert_eq!(
            eq.to_dense_rows(),
            vec![vec![1.0, 1.0, 1.0]],
            "only the Eq row lands in the equality matrix"
        );
        assert_eq!(b_eq, vec![7.0]);
    }

    /// Independent oracle: hand-computed unit rows for a mix of two-sided
    /// (unequal), one-sided (each direction), unbounded, and fixed
    /// (`lb == ub`) variables. The fixed variable (index 4) must produce
    /// exactly one equality row `x_4 = 4` and *no* inequality rows -- the
    /// pre-fix behavior emitted `x_4 <= 4` and `-x_4 <= -4` instead. The
    /// equality row is the structurally correct encoding, matching the
    /// sibling bridge `conic::qcqp::qp_problem_to_conic` (PR #25 review
    /// INLINE-B, a consistency fix).
    #[test]
    fn bounds_to_rows_matches_hand_computed_unit_rows() {
        let bounds = vec![
            (1.0, 5.0),                         // both finite, unequal
            (f64::NEG_INFINITY, 3.0),           // ub only
            (2.0, f64::INFINITY),               // lb only
            (f64::NEG_INFINITY, f64::INFINITY), // neither -> no rows
            (4.0, 4.0),                         // fixed -> one equality row
        ];
        let (mat, h, eq_mat, eq_h) = Model::bounds_to_rows(&bounds, 5).unwrap();
        assert_eq!(
            mat.to_dense_rows(),
            vec![
                vec![1.0, 0.0, 0.0, 0.0, 0.0],
                vec![-1.0, 0.0, 0.0, 0.0, 0.0],
                vec![0.0, 1.0, 0.0, 0.0, 0.0],
                vec![0.0, 0.0, -1.0, 0.0, 0.0],
            ],
            "the fixed variable (index 4) must contribute no inequality rows"
        );
        assert_eq!(h, vec![5.0, -1.0, 3.0, -2.0]);
        assert_eq!(
            eq_mat.to_dense_rows(),
            vec![vec![0.0, 0.0, 0.0, 0.0, 1.0]],
            "the fixed variable must contribute exactly one equality row"
        );
        assert_eq!(eq_h, vec![4.0]);
    }
}

/// Slices a conic solve's `x` down to the model's first `n` original columns,
/// dropping any trailing SOC/epigraph columns `to_conic`/`append_soc` added.
///
/// A candidate has exactly `conic.n() = nvar` columns, with `nvar >= n`
/// because the conic reformulation only appends columns. Callers must
/// handle both cases where the solver returns no candidate first:
/// - `solve_socp` exhausted the shared KKT memory budget.
/// - `solve_misocp` finished without an incumbent.
///
/// An unexpectedly short, nonempty candidate is an internal error.
/// Clamping the slice to the supplied length would hide it and return
/// a solution missing some original variables. A later objective
/// calculation could then silently omit their linear terms or fail
/// during the quadratic matrix product. Enforce the length before
/// evaluating either term.
fn truncate_conic_solution(x: &[f64], n: usize) -> &[f64] {
    // `assert!`, not `debug_assert!`: this crate's `[profile.release]` does
    // not turn on `debug-assertions`, and the gated full-suite always runs
    // `--release` (CLAUDE.md), so a `debug_assert!` here would never fire in
    // the builds that matter -- the diagnostic message would be unreachable
    // exactly when it is needed. `&x[..n]`'s own bounds check still panics in
    // every profile regardless, so this only affects whether the panic
    // carries this function's context or just the slice's generic message.
    assert!(
        x.len() >= n,
        "conic solve returned x of length {} < model n={n}; a candidate from \
         solve_socp or solve_misocp must contain all n original \
         columns -- caller must have skipped the required emptiness check",
        x.len()
    );
    &x[..n]
}

/// Recomputes `q0^T x + 0.5 x^T P0 x` from the caller's literal `QcqpProblem`
/// data at a candidate `x` (mirrors `otspot_core`'s own `qcqp_objective` /
/// `qcqp_true_objective`), truncating `x` to `qp.n` first since callers pass
/// the full conic solution vector (which may carry extra SOC/epigraph
/// columns beyond `qp.n`).
fn qcqp_model_raw_objective(qp: &otspot_core::conic::QcqpProblem, x: &[f64]) -> f64 {
    let n = qp.n;
    let xn = truncate_conic_solution(x, n);
    let mut raw = qp.q0.iter().zip(xn).map(|(a, b)| a * b).sum::<f64>();
    if let Some(p0) = &qp.p0 {
        let px = p0.mat_vec_mul(xn).expect(
            "p0.ncols() == xn.len() == n: p0.ncols() == n is guaranteed by \
             to_conic(&qp)'s validate_dims (run before qcqp_model_raw_objective \
             is ever called); xn.len() == n comes from truncate_conic_solution, \
             whose doc comment covers x.len() >= n",
        );
        raw += 0.5 * xn.iter().zip(&px).map(|(a, b)| a * b).sum::<f64>();
    }
    raw
}

#[cfg(test)]
mod qcqp_model_raw_objective_tests {
    use super::qcqp_model_raw_objective;
    use otspot_core::conic::QcqpProblem;
    use otspot_core::sparse::CscMatrix;

    /// `p0` is 3x3 but `qp.n` is 2, bypassing `to_conic`'s `validate_dims`.
    /// Must panic, not silently zero-fill.
    #[test]
    #[should_panic(expected = "p0.ncols() == xn.len() == n")]
    fn panics_on_dimension_mismatch() {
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
        let _ = qcqp_model_raw_objective(&qp, &x);
    }
}

#[cfg(test)]
mod truncate_conic_solution_tests {
    use super::truncate_conic_solution;

    #[test]
    fn truncates_extra_soc_epigraph_columns() {
        let x = vec![1.0, 2.0, 3.0, 4.0];
        assert_eq!(truncate_conic_solution(&x, 2), &[1.0, 2.0]);
    }

    /// `x` shorter than `n` violates the invariant `truncate_conic_solution`'s
    /// callers must uphold once they have checked for an exhausted SOCP
    /// or a MISOCP without an incumbent. Must panic --
    /// via the leading `assert!`, unconditionally in every build profile (the
    /// trailing `&x[..n]` slice bounds check would also panic here, but only
    /// with the less specific "range end index" message) -- rather than
    /// silently handing back a shorter-than-n slice the old `n.min(x.len())`
    /// truncation would have produced. Reverting to that old defensive-
    /// truncate pattern makes this FAIL (no panic).
    #[test]
    #[should_panic(expected = "conic solve returned x of length 2 < model n=3")]
    fn panics_when_shorter_than_n() {
        let x = vec![1.0, 2.0];
        let _ = truncate_conic_solution(&x, 3);
    }
}

impl Model {
    fn solver_options(&self) -> otspot_core::options::SolverOptions {
        let mut opts = otspot_core::options::SolverOptions::default();
        opts.timeout_secs = self.timeout_secs;
        opts.tolerance = self.tolerance;
        opts.cancel_flag = self.cancel_flag.clone();
        if let Some(flag) = self.presolve {
            opts.presolve = flag;
        }
        if let Some(n) = self.threads {
            opts.threads = n;
        }
        opts
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_qcqp_internal(
        &self,
        c: Vec<f64>,
        a: CscMatrix,
        b: Vec<f64>,
        constraint_types: Vec<ConstraintType>,
        bounds: Vec<(f64, f64)>,
        integer_vars: Vec<usize>,
        q_obj: Option<CscMatrix>,
    ) -> Result<ModelResult, ModelError> {
        let n = self.variables.len();
        // The conic bridge bypasses LP/QP constructor validation.
        self.validate_conic_inputs(&a, &b)?;
        let control = self.solver_options();
        let parent = control.to_solve_context();
        #[cfg(test)]
        let parent = self.conic_parent.clone().unwrap_or(parent);
        let deadline = parent.system_deadline();
        let tol = control.ipm_eps();

        // Linear inequality / equality rows from the model constraints only.
        // Variable bounds are handled separately below: as extra `g` rows for
        // the convex conic bridge (which has no lb/ub fields), and as the
        // McCormick box (`lb`/`ub`) for the nonconvex spatial fallback.
        // Both splits stay `O(nnz)`: no dense `n`-wide row is ever built.
        let (lin_g, lin_h, eq, b_eq) = Self::split_linear_rows(&a, &constraint_types, &b, n)?;
        let (bounds_mat, bounds_h, bounds_eq_mat, bounds_eq_h) = Self::bounds_to_rows(&bounds, n)?;
        let g_lin_with_bounds = Self::vstack_csc(&lin_g, &bounds_mat)?;
        let mut h_lin = lin_h.clone();
        h_lin.extend(bounds_h);
        // A fixed variable's equality row goes into the convex-bridge `qp`
        // below (`eq_with_bounds`/`b_eq_with_bounds`), not into `eq`/`b_eq`
        // themselves: the McCormick fallback's `NonconvexQcqp` (built later
        // from `eq`/`b_eq` unchanged) already represents every bound via its
        // own `lb`/`ub` fields, so folding it in there too would duplicate
        // the constraint on that path.
        let eq_with_bounds = Self::vstack_csc(&eq, &bounds_eq_mat)?;
        let mut b_eq_with_bounds = b_eq.clone();
        b_eq_with_bounds.extend(bounds_eq_h);
        // Quadratic constraints (validated finite / same-model above).
        let mut quad = Vec::new();
        for (expr, rhs) in &self.quadratic_constraints {
            let p = quad_to_csc(&expr.quad, n).map_err(ModelError::InvalidInput)?;
            let mut q = vec![0.0; n];
            for (&var, &coef) in &expr.linear.coefficients {
                q[var.index] += coef;
            }
            quad.push(otspot_core::conic::QuadConstraint {
                p,
                q,
                r: expr.linear.constant - rhs,
            });
        }
        let p0 = match q_obj {
            Some(q) if self.sense == OptimizationSense::Maximize => Some(q.scale_values(-1.0)),
            other => other,
        };
        let qp = otspot_core::conic::QcqpProblem {
            n,
            p0: p0.clone(),
            q0: c.clone(),
            quad: quad.clone(),
            g_lin: g_lin_with_bounds,
            h_lin,
            a_eq: eq_with_bounds,
            b_eq: b_eq_with_bounds,
        };
        let opts = otspot_core::conic::ConicOptions {
            tol,
            deadline,
            cancel_flag: self.cancel_flag.clone(),
            ..otspot_core::conic::ConicOptions::default()
        };
        let bb_opts = otspot_core::conic::BbOptions {
            deadline,
            ..otspot_core::conic::BbOptions::default()
        };
        let global_opts = otspot_core::conic::GlobalOptions {
            gap_tol: tol,
            feas_tol: tol,
            ..otspot_core::conic::GlobalOptions::default()
        };
        // Build the nonconvex spatial-B&B problem. The bound gate is the
        // shared §3.1 classifier (`require_finite_bounds`): only variables in
        // the bound-requirement set R must be finite at this entry point.
        // Bounds go into `lb`/`ub`, not `g_lin` — hence the constraint-only rows.
        let build_nonconvex = || -> Result<otspot_core::conic::NonconvexQcqp, String> {
            let g_quad = quad
                .iter()
                .map(|qc| otspot_core::conic::GQuadConstraint {
                    p: qc.p.clone(),
                    q: qc.q.clone(),
                    r: qc.r,
                })
                .collect::<Vec<_>>();
            let (lb, ub) =
                otspot_core::conic::require_finite_bounds(n, p0.as_ref(), &g_quad, &bounds)?;
            Ok(otspot_core::conic::NonconvexQcqp {
                n,
                p0: p0.clone(),
                q0: c.clone(),
                quad: g_quad,
                g_lin: lin_g.clone(),
                h_lin: lin_h.clone(),
                a_eq: eq.clone(),
                b_eq: b_eq.clone(),
                lb,
                ub,
            })
        };
        let (status, raw_obj, solution, route) = if !self.has_cone_constraints() {
            if integer_vars.is_empty() {
                // The convex bridge and spatial retry share one search budget.
                match otspot_core::conic::try_convex_qcqp(&qp, &opts, &parent) {
                    Some(convex) if use_convex_result(&convex)? => (
                        convex.status,
                        convex.objective,
                        convex.x,
                        SolveRoute::ConicQcqpConvex,
                    ),
                    convex => match build_nonconvex() {
                        Ok(nc) => {
                            let g = otspot_core::conic::solve_global_qcqp_with_context(
                                &nc,
                                &opts,
                                &global_opts,
                                None,
                                &parent,
                            );
                            (g.status, g.objective, g.x, SolveRoute::ConicQcqpNonconvex)
                        }
                        // The global fallback needs a finite box on the §3.1
                        // bound-required variables. Without one, surface the
                        // structural rejection (bridge message plus the
                        // classifier's R diagnostic) for a bridge-rejected
                        // problem; otherwise the bridge's numerical failure.
                        Err(msg) => {
                            return match convex.map(|r| r.status) {
                                Some(SolveStatus::NotSupported(m)) => {
                                    Err(ModelError::NotSupported(format!("{m}; {msg}")))
                                }
                                _ => Err(ModelError::SolveError(SolveError::NumericalError)),
                            };
                        }
                    },
                }
            } else {
                self.ensure_finite_integer_bounds(&integer_vars, &bounds)?;
                let lb: Vec<f64> = integer_vars.iter().map(|&j| bounds[j].0).collect();
                let ub: Vec<f64> = integer_vars.iter().map(|&j| bounds[j].1).collect();
                let r = otspot_core::conic::solve_miqcp_with_context(
                    &qp,
                    &integer_vars,
                    &lb,
                    &ub,
                    &opts,
                    &bb_opts,
                    &parent,
                );
                (r.status, r.objective, r.x, SolveRoute::ConicQcqpConvex)
            }
        } else {
            let (mut conic, nvar, convexity_unproven) =
                otspot_core::conic::to_conic(&qp).map_err(ModelError::Internal)?;
            // With SOC constraints present, the spatial global solver (which
            // only models quadratic + linear rows) cannot represent the problem,
            // so a clamped reformulation has no sound fallback. Refuse rather
            // than report the approximate SOCP solve as a proven optimum.
            if convexity_unproven {
                return Err(ModelError::NotSupported(
                    "SOC-constrained QCQP has an indefinite (Cholesky jitter-band) \
                     quadratic; no sound convex or spatial reformulation is available"
                        .to_string(),
                ));
            }
            self.append_cones(&mut conic, nvar)?;
            if integer_vars.is_empty() {
                let r = otspot_core::conic::solve_socp_with_context(&conic, &opts, &parent);
                let (sol, raw) = socp_candidate(&qp, &r)?;
                (r.status, raw, sol, SolveRoute::ConicQcqpConvex)
            } else {
                self.ensure_finite_integer_bounds(&integer_vars, &bounds)?;
                let lb: Vec<f64> = integer_vars.iter().map(|&j| bounds[j].0).collect();
                let ub: Vec<f64> = integer_vars.iter().map(|&j| bounds[j].1).collect();
                let mp = otspot_core::conic::MisocpProblem {
                    base: conic,
                    integers: integer_vars.clone(),
                    int_lb: lb,
                    int_ub: ub,
                };
                let r =
                    otspot_core::conic::solve_misocp_with_context(&mp, &opts, &bb_opts, &parent);
                let sol = if r.x.is_empty() {
                    Vec::new()
                } else {
                    truncate_conic_solution(&r.x, n).to_vec()
                };
                let raw = if r.x.is_empty() {
                    f64::NAN
                } else {
                    qcqp_model_raw_objective(&qp, &r.x)
                };
                (r.status, raw, sol, SolveRoute::ConicQcqpConvex)
            }
        };
        self.conic_result(status, raw_obj, solution, route, !integer_vars.is_empty())
    }

    fn conic_result(
        &self,
        status: SolveStatus,
        raw_obj: f64,
        solution: Vec<f64>,
        route: SolveRoute,
        mixed_integer: bool,
    ) -> Result<ModelResult, ModelError> {
        // A verified incumbent may be returned on a truncated search: the MI
        // conic B&B (`solve_miqcp`/`solve_misocp`) and the spatial global solver
        // both return feasible incumbents. A continuous convex SOCP Timeout /
        // MaxIterations point, by contrast, is an unconverged IPM iterate with
        // unproven feasibility, so it is surfaced as an error.
        let has_incumbent = mixed_integer || route == SolveRoute::ConicQcqpNonconvex;
        let deadline_triggered = status == SolveStatus::Timeout;
        let build_ok = |status: SolveStatus, raw_obj: f64, solution: Vec<f64>| {
            let mut stats = SolveStats::default();
            stats.route = route;
            stats.deadline_triggered = deadline_triggered;
            ModelResult {
                model_id: self.model_id,
                proof: SolutionProof::from_status(&status),
                status,
                objective_value: {
                    let oriented = if self.sense == OptimizationSense::Maximize {
                        -raw_obj
                    } else {
                        raw_obj
                    };
                    oriented + self.obj_offset + self.obj_expr_constant
                },
                solution,
                dual_solution: None,
                reduced_costs: None,
                slack: None,
                bound_duals: Vec::new(),
                stats,
            }
        };
        match status {
            SolveStatus::Optimal | SolveStatus::NonconvexGlobal => {
                Ok(build_ok(status, raw_obj, solution))
            }
            SolveStatus::Timeout if has_incumbent && !solution.is_empty() => {
                Ok(build_ok(SolveStatus::Timeout, raw_obj, solution))
            }
            SolveStatus::Timeout => Err(ModelError::Timeout),
            s @ (SolveStatus::SuboptimalSolution
            | SolveStatus::MaxIterations
            | SolveStatus::NonconvexLocal)
                if has_incumbent && !solution.is_empty() =>
            {
                Ok(build_ok(s, raw_obj, solution))
            }
            // Defensive: on the continuous convex conic path a tolerance/iteration
            // stall surfaces as `NumericalError` (the conic IPM's NaN guard) rather
            // than `MaxIterations`; `MaxIterations` here is only the IPM loop's
            // default status (conic/ipm.rs) and is not producible via the Model
            // API. This arm keeps such a status a clean `SolveError` instead of
            // falling through to the `Internal("unhandled")` classification below.
            SolveStatus::SuboptimalSolution | SolveStatus::MaxIterations => {
                Err(ModelError::SolveError(SolveError::MaxIterations))
            }
            s => Err(classify_status_error(s)
                .unwrap_or_else(|| ModelError::Internal("unhandled QCQP status".to_string()))),
        }
    }

    /// Reject integer variables with non-finite bounds on the conic B&B paths.
    ///
    /// The MISOCP/MIQCP branch-and-bound bounds its search with the integer
    /// variable box; an infinite bound would feed NaN/Inf cone data into the
    /// relaxation. Mirrors the finite-bound requirement the CBF bridge enforces.
    fn ensure_finite_integer_bounds(
        &self,
        integer_vars: &[usize],
        bounds: &[(f64, f64)],
    ) -> Result<(), ModelError> {
        for &j in integer_vars {
            let (lb, ub) = bounds[j];
            if !lb.is_finite() || !ub.is_finite() {
                return Err(ModelError::NotSupported(format!(
                    "integer variable {j} requires finite bounds for conic \
                     branch-and-bound, got ({lb}, {ub})"
                )));
            }
        }
        Ok(())
    }

    /// Re-establish the finite / same-model input validation the LP/QP problem
    /// constructors perform, for the conic (QCQP/SOCP) DSL paths that bypass them.
    ///
    /// Non-finite user data and foreign-model variables are `InvalidInput`
    /// (matching the LP/QP Model paths), surfaced here before any cone data
    /// reaches the interior-point method.
    fn validate_conic_inputs(&self, a: &CscMatrix, b: &[f64]) -> Result<(), ModelError> {
        let n = self.variables.len();
        for (i, &v) in b.iter().enumerate() {
            if !v.is_finite() {
                return Err(ModelError::InvalidInput(format!(
                    "constraint {i}: non-finite right-hand side {v}"
                )));
            }
        }
        for &v in a.values() {
            if !v.is_finite() {
                return Err(ModelError::InvalidInput(format!(
                    "constraint matrix: non-finite coefficient {v}"
                )));
            }
        }
        let check_affine = |e: &Expression, what: &dyn fmt::Display| -> Result<(), ModelError> {
            if !e.constant.is_finite() {
                return Err(ModelError::InvalidInput(format!(
                    "{what}: non-finite constant {}",
                    e.constant
                )));
            }
            for (&var, &coef) in &e.coefficients {
                if var.model_id != self.model_id {
                    return Err(ModelError::InvalidInput(format!(
                        "{what}: variable {} belongs to model {}, not this model ({})",
                        var.index, var.model_id, self.model_id
                    )));
                }
                if var.index >= n {
                    return Err(ModelError::InvalidInput(format!(
                        "{what}: variable index {} out of range ({n} variables)",
                        var.index
                    )));
                }
                if !coef.is_finite() {
                    return Err(ModelError::InvalidInput(format!(
                        "{what}: non-finite coefficient {coef} for variable {}",
                        var.index
                    )));
                }
            }
            Ok(())
        };
        for (idx, (expr, rhs)) in self.quadratic_constraints.iter().enumerate() {
            if !rhs.is_finite() {
                return Err(ModelError::InvalidInput(format!(
                    "quadratic constraint {idx}: non-finite right-hand side {rhs}"
                )));
            }
            check_affine(
                &expr.linear,
                &format!("quadratic constraint {idx} linear part"),
            )?;
            for (&(va, vb), &coef) in &expr.quad {
                if va.model_id != self.model_id || vb.model_id != self.model_id {
                    return Err(ModelError::InvalidInput(format!(
                        "quadratic constraint {idx}: quad term ({}, {}) belongs to another model",
                        va.index, vb.index
                    )));
                }
                if va.index >= n || vb.index >= n {
                    return Err(ModelError::InvalidInput(format!(
                        "quadratic constraint {idx}: quad term ({}, {}) out of range ({n} variables)",
                        va.index, vb.index
                    )));
                }
                if !coef.is_finite() {
                    return Err(ModelError::InvalidInput(format!(
                        "quadratic constraint {idx}: non-finite quad coefficient {coef}"
                    )));
                }
            }
        }
        for (idx, (block, terms)) in self.dense_constraints.iter().enumerate() {
            if block.dim() != Some(terms.len()) {
                return Err(ModelError::InvalidInput(format!(
                    "invalid cone dimensions at {idx}"
                )));
            }
            for e in terms {
                check_affine(e, &format!("cone {idx}"))?;
            }
        }
        for (idx, (terms, t)) in self.soc_constraints.iter().enumerate() {
            check_affine(t, &format!("SOC constraint {idx} bound"))?;
            for (ti, term) in terms.iter().enumerate() {
                check_affine(term, &format!("SOC constraint {idx} term {ti}"))?;
            }
        }
        Ok(())
    }

    fn append_cones(
        &self,
        conic: &mut otspot_core::conic::ConicProblem,
        nvar: usize,
    ) -> Result<(), ModelError> {
        let (mut r, mut c, mut v, mut new_h) = (vec![], vec![], vec![], vec![]);
        let mut push = |term: &Expression, scale: f64| {
            for (&var, &coef) in &term.coefficients {
                r.push(new_h.len());
                c.push(var.index);
                v.push(-scale * coef);
            }
            new_h.push(scale * term.constant);
        };
        for (terms, t) in &self.soc_constraints {
            conic.cone.soc.push(terms.len() + 1);
            push(t, 1.);
            for term in terms {
                push(term, 1.);
            }
        }
        for &(kind, ref terms) in &self.dense_constraints {
            conic.cone.extra.push(kind);
            match kind {
                ConeBlock::Exponential => {
                    for term in terms {
                        push(term, 1.);
                    }
                }
                ConeBlock::Psd(n) => {
                    let mut k = 0;
                    for i in 0..n {
                        for j in 0..=i {
                            push(
                                &terms[k],
                                if i == j { 1. } else { std::f64::consts::SQRT_2 },
                            );
                            k += 1;
                        }
                    }
                }
            }
        }
        if !v.iter().chain(&new_h).all(|x| x.is_finite()) {
            return Err(ModelError::InvalidInput(
                "cone coefficient overflow".to_owned(),
            ));
        }
        let new_rows = CscMatrix::from_triplets(&r, &c, &v, new_h.len(), nvar)
            .map_err(map_matrix_build_err)?;
        conic.g = Self::vstack_csc(&conic.g, &new_rows)?;
        conic.h.extend(new_h);
        Ok(())
    }

    /// Build a `QpProblem` from the model (constraint matrix + maximize Q→-Q
    /// negation + offset removal). Shared by the QP and MIQP paths. `c` is already
    /// negated by `solve()` for maximize.
    fn build_qp_problem(
        &self,
        c: Vec<f64>,
        bounds: Vec<(f64, f64)>,
        q_orig: CscMatrix,
    ) -> Result<otspot_core::qp::QpProblem, ModelError> {
        use otspot_core::qp::QpProblem;

        let num_vars = self.variables.len();

        // maximize QP: negate Q (Q→-Q), c is already negated by solve()
        let qp_q = if self.sense == OptimizationSense::Maximize {
            q_orig.scale_values(-1.0)
        } else {
            q_orig
        };

        // --- 制約型変換: Le/Ge/Eq をそのまま QpProblem に渡す ---
        // QP/IPMソルバーは ConstraintType をネイティブに処理する（to_all_le() 廃止済み）。
        let mut qp_trip_rows: Vec<usize> = Vec::new();
        let mut qp_trip_cols: Vec<usize> = Vec::new();
        let mut qp_trip_vals: Vec<f64> = Vec::new();
        let mut qp_b: Vec<f64> = Vec::new();
        let mut qp_constraint_types: Vec<ConstraintType> = Vec::new();
        let mut qp_row = 0usize;

        for con in &self.constraints {
            for (&var, &coeff) in &con.lhs.coefficients {
                qp_trip_rows.push(qp_row);
                qp_trip_cols.push(var.index);
                qp_trip_vals.push(coeff);
            }
            qp_b.push(con.rhs);
            qp_constraint_types.push(match con.sense {
                ConstraintSense::Le => ConstraintType::Le,
                ConstraintSense::Ge => ConstraintType::Ge,
                ConstraintSense::Eq => ConstraintType::Eq,
            });
            qp_row += 1;
        }

        let m_qp = qp_row;
        let qp_a = if m_qp == 0 {
            CscMatrix::new(0, num_vars)
        } else {
            CscMatrix::from_triplets(&qp_trip_rows, &qp_trip_cols, &qp_trip_vals, m_qp, num_vars)
                .map_err(map_matrix_build_err)?
        };

        let mut qp_problem = QpProblem::new(qp_q, c, qp_a, qp_b, bounds, qp_constraint_types)
            .map_err(map_qp_build_err)?;
        // offset は signed_obj で post-solve 加算するため solver には渡さない。
        qp_problem.obj_offset = 0.0;
        Ok(qp_problem)
    }

    /// QP内部求解ロジック（QpProblem構築・求解・結果変換）
    fn solve_qp_internal(
        &self,
        c: Vec<f64>,
        bounds: Vec<(f64, f64)>,
        q_orig: CscMatrix,
        num_model_constraints: usize,
    ) -> Result<ModelResult, ModelError> {
        let qp_problem = self.build_qp_problem(c, bounds, q_orig)?;

        let opts = self.solver_options();
        let qp_result = otspot_core::qp::solve_qp_with(&qp_problem, &opts);
        let qp_stats = qp_result.stats.clone();

        let signed_obj = |raw: f64| -> f64 {
            let oriented = if self.sense == OptimizationSense::Maximize {
                -raw
            } else {
                raw
            };
            oriented + self.obj_offset + self.obj_expr_constant
        };
        let qp_model_id = self.model_id;
        let build_ok = |status: SolveStatus,
                        raw_obj: f64,
                        sol: Vec<f64>,
                        dual: Option<Vec<f64>>,
                        bd: Vec<f64>| {
            let proof = SolutionProof::from_status(&status);
            ModelResult {
                model_id: qp_model_id,
                status,
                proof,
                objective_value: signed_obj(raw_obj),
                solution: sol,
                dual_solution: dual,
                reduced_costs: None,
                slack: None,
                bound_duals: bd,
                stats: qp_stats.clone(),
            }
        };

        match qp_result.status {
            SolveStatus::Optimal => {
                let dual = validate_qp_dual_len(&qp_result.dual_solution, num_model_constraints)?;
                Ok(build_ok(
                    SolveStatus::Optimal,
                    qp_result.objective,
                    qp_result.solution,
                    dual,
                    qp_result.bound_duals,
                ))
            }
            // 反復予算枯渇: solution は未検証の診断 iterate であり有効解ではない。
            SolveStatus::MaxIterations => Err(ModelError::SolveError(SolveError::MaxIterations)),
            SolveStatus::SuboptimalSolution => {
                // 現行 taxonomy では SuboptimalSolution は常に非空 solution を伴う
                // (QP: finalize_outcome、LP: stall_status の mint 条件)。
                // 空 solution 分岐は防御的フォールバック。
                if qp_result.solution.is_empty() {
                    Err(ModelError::Timeout)
                } else {
                    let dual =
                        validate_qp_dual_len(&qp_result.dual_solution, num_model_constraints)?;
                    Ok(build_ok(
                        SolveStatus::SuboptimalSolution,
                        qp_result.objective,
                        qp_result.solution,
                        dual,
                        qp_result.bound_duals,
                    ))
                }
            }
            SolveStatus::Timeout => Err(ModelError::Timeout),
            // LocallyOptimal / NonconvexLocal / NonconvexGlobal: global proof なしだが解あり。
            // Model API では caller が status で品質を判断する。NonconvexGlobal は global 証明済。
            status @ (SolveStatus::LocallyOptimal
            | SolveStatus::NonconvexLocal
            | SolveStatus::NonconvexGlobal) => {
                let dual = validate_qp_dual_len(&qp_result.dual_solution, num_model_constraints)?;
                Ok(build_ok(
                    status,
                    qp_result.objective,
                    qp_result.solution,
                    dual,
                    qp_result.bound_duals,
                ))
            }
            s => Err(classify_status_error(s)
                .unwrap_or_else(|| ModelError::Internal("unhandled QP status".to_string()))),
        }
    }

    /// MILP/MIQP 内部求解: 整数変数があるとき `solve()` から dispatch される。
    ///
    /// 二次目的なし → MILP (各 B&B node で LP relaxation)。二次目的あり → **凸** MIQP
    /// (各 node で QP relaxation)。非凸 (Q 非PSD) は `solve_miqp` が `NonConvex` を返し、
    /// ここで明示エラーに変換する (silent 誤答禁止)。
    fn solve_mip_internal(
        &self,
        c: Vec<f64>,
        a: CscMatrix,
        b: Vec<f64>,
        constraint_types: Vec<ConstraintType>,
        bounds: Vec<(f64, f64)>,
        integer_vars: Vec<usize>,
    ) -> Result<ModelResult, ModelError> {
        let opts = self.solver_options();
        let cfg = otspot_core::options::MipConfig::default();

        // `opts.presolve` above reaches both branches, but its B&B-search-level
        // effect differs: `MiqpProblem::skip_node_presolve()` is `false`
        // (the default -- MIQP's IPM per-node solve genuinely relies on
        // presolve's Ruiz scaling for conditioning), so `opts.presolve` is
        // honored at every node. `MilpProblem::skip_node_presolve()` is
        // unconditionally `true` (each B&B node re-solves the same LP with
        // only bounds tightened, so re-running presolve per node is
        // redundant and would drop the propagated warm-start basis) --
        // `prepare_mip_search` (otspot-core's `mip::mod`) forces node-level
        // presolve off there regardless of `opts.presolve`. Copying the flag
        // here anyway keeps MILP's construction structurally consistent with
        // LP/QP/MIQP and correct for direct (non-Model) callers who solve a
        // `MilpProblem` with an empty `integer_vars` (falls through to a
        // plain LP solve that does honor `opts.presolve`).
        let result = if let Some(ref q_orig) = self.quadratic_objective.clone() {
            // MIQP: convex QP relaxation per node.
            let qp = self.build_qp_problem(c, bounds, q_orig.clone())?;
            let miqp = otspot_core::mip::MiqpProblem::new(qp, integer_vars.clone())
                .map_err(|e| ModelError::Internal(e.to_string()))?;
            otspot_core::mip::solve_miqp(&miqp, &opts, &cfg)
        } else {
            // MILP: LP relaxation per node.
            let lp = LpProblem::new_general(c, a, b, constraint_types, bounds, self.name.clone())
                .map_err(map_lp_build_err)?;
            let milp = otspot_core::mip::MilpProblem::new(lp, integer_vars.clone())
                .map_err(|e| ModelError::Internal(e.to_string()))?;
            otspot_core::mip::solve_milp(&milp, &opts, &cfg)
        };

        self.finish_mip(result, &integer_vars)
    }

    /// Convert a MIP `SolverResult` to a `ModelResult`: apply objective sign /
    /// offset, round integer components, and map the status. Shared by MILP/MIQP.
    fn finish_mip(
        &self,
        result: otspot_core::problem::SolverResult,
        integer_vars: &[usize],
    ) -> Result<ModelResult, ModelError> {
        let signed_obj = |raw: f64| -> f64 {
            let oriented = if self.sense == OptimizationSense::Maximize {
                -raw
            } else {
                raw
            };
            oriented + self.obj_offset + self.obj_expr_constant
        };

        let mip_model_id = self.model_id;
        let build_ok = |sr: otspot_core::problem::SolverResult| -> Result<ModelResult, ModelError> {
            let status = sr.status.clone();
            let solution = normalize_mip_solution(
                sr.solution,
                integer_vars,
                self.variables.len(),
                otspot_core::options::DEFAULT_INTEGER_FEAS_TOL,
            )?;
            Ok(ModelResult {
                model_id: mip_model_id,
                status: status.clone(),
                proof: SolutionProof::from_status(&status),
                objective_value: signed_obj(sr.objective),
                solution,
                dual_solution: None,
                reduced_costs: None,
                slack: None,
                bound_duals: vec![],
                stats: sr.stats,
            })
        };

        match result.status {
            SolveStatus::Optimal => build_ok(result),
            SolveStatus::Timeout => {
                // 打ち切りでも incumbent (整数実行可能解) があれば解を返す。
                if result.solution.is_empty() {
                    Err(ModelError::Timeout)
                } else {
                    build_ok(result)
                }
            }
            SolveStatus::SuboptimalSolution => {
                if result.solution.is_empty() {
                    Err(ModelError::SolveError(SolveError::MaxIterations))
                } else {
                    build_ok(result)
                }
            }
            // B&B の MaxIterations は incumbent なしの node 予算枯渇 (解なし)。
            SolveStatus::MaxIterations => Err(ModelError::SolveError(SolveError::MaxIterations)),
            SolveStatus::LocallyOptimal
            | SolveStatus::NonconvexLocal
            | SolveStatus::NonconvexGlobal => Err(ModelError::Internal(
                "Unexpected nonconvex status on MIP path".to_string(),
            )),
            s => Err(classify_status_error(s)
                .unwrap_or_else(|| ModelError::Internal("unhandled MIP status".to_string()))),
        }
    }

    fn record_input_error(&mut self, key: &'static str, err: ModelError) {
        let msg = match err {
            ModelError::InvalidInput(msg) => msg,
            other => other.to_string(),
        };
        self.invalid_inputs.insert(key, msg);
    }
}

/// Maps `SolveStatus` variants that always produce an error to the corresponding
/// `ModelError`. Returns `None` for statuses that may produce a successful result
/// depending on context (e.g. `MaxIterations` with a non-empty solution).
///
/// Used by all three dispatch paths (LP / QP / MIP) to eliminate duplicated
/// match arms for `Infeasible`, `Unbounded`, `NumericalError`, `NonConvex`, and
/// `NotSupported`.
fn classify_status_error(status: SolveStatus) -> Option<ModelError> {
    match status {
        SolveStatus::Infeasible => Some(ModelError::SolveError(SolveError::Infeasible)),
        SolveStatus::Unbounded => Some(ModelError::SolveError(SolveError::Unbounded)),
        SolveStatus::NumericalError => Some(ModelError::SolveError(SolveError::NumericalError)),
        // OS リソース確保の失敗。数値的破綻 (`NumericalError`) とは区別する。
        SolveStatus::ResourceExhausted => {
            Some(ModelError::SolveError(SolveError::ResourceExhausted))
        }
        // Stalled は「解品質の主張なし」の内部打ち切り。診断 iterate は core の
        // SolverResult に残るが、Model API では有効解なしとして一律 Err にする。
        SolveStatus::Stalled => Some(ModelError::SolveError(SolveError::Stalled)),
        SolveStatus::NonConvex(msg) => Some(ModelError::NonConvex(msg)),
        SolveStatus::NotSupported(msg) => Some(ModelError::NotSupported(msg)),
        // Ok-capable or context-dependent statuses: returned as `None` so the
        // caller's explicit match arms decide, never as a hard error here.
        SolveStatus::Optimal
        | SolveStatus::LocallyOptimal
        | SolveStatus::MaxIterations
        | SolveStatus::SuboptimalSolution
        | SolveStatus::Timeout
        | SolveStatus::NonconvexLocal
        | SolveStatus::NonconvexGlobal => None,
        // `SolveStatus` is `#[non_exhaustive]` and lives in another crate
        // (otspot-core), so a wildcard is mandatory here — the compile-time
        // exhaustiveness guard the same-crate version had is lost to the crate
        // split. Returning `None` is safe: every caller wraps this in
        // `unwrap_or_else(|| ModelError::Internal(..))`, so an unknown future
        // variant surfaces as `Err`, never a silent success / false Optimal.
        _ => None,
    }
}

fn validate_qp_dual_len(
    sol: &[f64],
    num_model_constraints: usize,
) -> Result<Option<Vec<f64>>, ModelError> {
    if sol.is_empty() {
        return Ok(None);
    }
    if sol.len() == num_model_constraints {
        return Ok(Some(sol.to_vec()));
    }
    Err(ModelError::Internal(format!(
        "QP solver returned dual_solution length {}, expected {}",
        sol.len(),
        num_model_constraints
    )))
}

fn normalize_mip_solution(
    mut sol: Vec<f64>,
    integer_vars: &[usize],
    expected_len: usize,
    integer_feas_tol: f64,
) -> Result<Vec<f64>, ModelError> {
    if sol.len() != expected_len {
        return Err(ModelError::Internal(format!(
            "MIP solver returned solution length {}, expected {}",
            sol.len(),
            expected_len
        )));
    }
    for &j in integer_vars {
        let Some(xj) = sol.get_mut(j) else {
            return Err(ModelError::Internal(format!(
                "MIP integer variable index {} out of range for solution length {}",
                j,
                sol.len()
            )));
        };
        if !xj.is_finite() {
            return Err(ModelError::Internal(format!(
                "MIP solver returned non-finite integer solution at index {}: {}",
                j, *xj
            )));
        }
        let rounded = xj.round();
        if (*xj - rounded).abs() > integer_feas_tol {
            return Err(ModelError::Internal(format!(
                "MIP solver returned non-integer value at index {}: {}",
                j, *xj
            )));
        }
        *xj = rounded;
    }
    Ok(sol)
}

fn validate_timeout(secs: f64) -> Result<(), ModelError> {
    if secs.is_finite() && secs >= 0.0 {
        Ok(())
    } else {
        Err(ModelError::InvalidInput(format!(
            "timeout must be finite and non-negative, got {secs}"
        )))
    }
}

/// Reject a thread budget outside `1 ..= MAX_THREADS` at the `Model` boundary,
/// mirroring `otspot_core::options::SolverOptions::validate`. This keeps an
/// out-of-range value from reaching the solver, where it would surface as a
/// generic `NumericalError` (MILP `std::thread::scope` spawn) or a silent
/// clamp, instead of an identifiable invalid *user input*.
fn validate_threads(n: usize) -> Result<(), ModelError> {
    if (1..=otspot_core::options::MAX_THREADS).contains(&n) {
        Ok(())
    } else {
        Err(ModelError::InvalidInput(format!(
            "threads must be >= 1 and <= MAX_THREADS ({}), got {n}",
            otspot_core::options::MAX_THREADS
        )))
    }
}

/// Map a `CscMatrix::from_triplets` failure on a user-coefficient matrix to a
/// `ModelError`. Non-finite coefficients are user input → `InvalidInput`
/// (consistent with the LP/QP constructors); structural failures stay `Internal`.
fn map_matrix_build_err(e: otspot_core::error::SolverError) -> ModelError {
    use otspot_core::error::SolverError;
    match e {
        SolverError::NonFiniteCoefficient { .. } => ModelError::InvalidInput(e.to_string()),
        _ => ModelError::Internal(e.to_string()),
    }
}

/// Map a low-level `LpProblem`/`SolverError` construction failure to a `ModelError`.
///
/// Non-finite coefficients and invalid bounds are user-input errors → `InvalidInput`;
/// dimension/structural failures (which the Model builder controls) stay `Internal`.
fn map_lp_build_err(e: otspot_core::error::SolverError) -> ModelError {
    use otspot_core::error::SolverError;
    match e {
        SolverError::NonFiniteCoefficient { .. } | SolverError::InvalidBounds { .. } => {
            ModelError::InvalidInput(e.to_string())
        }
        _ => ModelError::Internal(e.to_string()),
    }
}

/// Map a low-level `QpProblem` construction failure to a `ModelError` (see [`map_lp_build_err`]).
fn map_qp_build_err(e: otspot_core::qp::QpProblemError) -> ModelError {
    use otspot_core::qp::QpProblemError;
    match e {
        QpProblemError::NonFiniteCoefficient { .. }
        | QpProblemError::InvalidBounds { .. }
        | QpProblemError::TripletIndexOutOfBounds { .. } => ModelError::InvalidInput(e.to_string()),
        QpProblemError::DimensionMismatch(_) => ModelError::Internal(e.to_string()),
        // #[non_exhaustive]: wildcard required for cross-crate matching.
        _ => ModelError::Internal(e.to_string()),
    }
}

fn validate_bounds(lb: f64, ub: f64) -> Result<(), ModelError> {
    if lb.is_nan() || ub.is_nan() {
        return Err(ModelError::InvalidInput(format!(
            "variable bounds must not be NaN: lb={lb}, ub={ub}"
        )));
    }
    if lb > ub {
        return Err(ModelError::InvalidInput(format!(
            "variable lower bound {lb} exceeds upper bound {ub}"
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// ModelResult
// ---------------------------------------------------------------------------

/// What kind of optimality proof backs a successful [`ModelResult`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolutionProof {
    /// A global optimum was proven.
    GlobalOptimal,
    /// A local KKT point was returned without a global proof.
    LocalOptimal,
    /// A feasible incumbent is available, but optimality was not proven.
    FeasibleUnproven,
}

impl SolutionProof {
    fn from_status(status: &SolveStatus) -> Self {
        match status {
            SolveStatus::Optimal | SolveStatus::NonconvexGlobal => SolutionProof::GlobalOptimal,
            SolveStatus::LocallyOptimal => SolutionProof::LocalOptimal,
            SolveStatus::MaxIterations
            | SolveStatus::SuboptimalSolution
            | SolveStatus::Timeout
            | SolveStatus::NonconvexLocal => SolutionProof::FeasibleUnproven,
            // These error statuses never reach build_ok — all three paths (LP, QP, MIP)
            // return Err(...) for them before calling build_ok. The conservative fallback
            // below guards against future regressions; the debug_assert catches them in tests.
            SolveStatus::Infeasible
            | SolveStatus::Unbounded
            | SolveStatus::NumericalError
            | SolveStatus::ResourceExhausted
            | SolveStatus::Stalled
            | SolveStatus::NonConvex(_)
            | SolveStatus::NotSupported(_) => {
                debug_assert!(
                    false,
                    "from_status called with error status {:?}: this arm is unreachable from build_ok",
                    status
                );
                SolutionProof::FeasibleUnproven
            }
            // #[non_exhaustive]: wildcard required for cross-crate matching.
            _ => SolutionProof::FeasibleUnproven,
        }
    }
}

/// The result of a successful solve.
#[derive(Debug, Clone)]
pub struct ModelResult {
    model_id: u64,
    /// Solver termination status associated with this returned solution.
    ///
    /// Only success-domain variants occur here (`Optimal`, `LocallyOptimal`,
    /// `NonconvexLocal`, `NonconvexGlobal`, `SuboptimalSolution`, `Timeout`, and
    /// `MaxIterations` on the conic incumbent path); statuses without a usable
    /// solution (`Stalled`, iterate-less `MaxIterations`, ...) surface as
    /// [`ModelError`] instead. Match on [`ModelResult::proof`] for the
    /// optimality guarantee.
    pub status: SolveStatus,
    /// Optimality proof quality for this returned solution.
    pub proof: SolutionProof,
    /// Optimal objective value.
    pub objective_value: f64,
    /// Primal solution vector (indexed by variable index).
    solution: Vec<f64>,
    /// Dual solution (shadow prices), if available.
    pub dual_solution: Option<Vec<f64>>,
    /// Reduced costs, if available.
    ///
    /// 通常は `c − A^T y`。例外: presolve の bound-tightened-fixed 列が *元の* 上下限に
    /// 着地した場合、`reduced_costs[j]` には bound dual (μ_lb / μ_ub) が暗黙吸収され、
    /// raw `c − A^T y` ではなく at-lb で `max(·, 0)` / at-ub で `min(·, 0)` の clamp 値
    /// となる (presolve/postsolve.rs::BoundAbsorb)。LP path で `bound_duals` は default
    /// 空のため μ を分離取得することはできない (QP path のみ populate)。
    pub reduced_costs: Option<Vec<f64>>,
    /// Constraint slacks, if available.
    pub slack: Option<Vec<f64>>,
    /// Variable bound dual values (QP path).
    /// Layout: `[lb_dual for each var with finite lb, ub_dual for each var with finite ub]`
    /// Empty when not provided by the solver.
    pub bound_duals: Vec<f64>,
    /// Per-solve routing and warm-start statistics (race-free, per-result).
    pub stats: otspot_core::problem::SolveStats,
}

// ---------------------------------------------------------------------------
// Test-only state inspection (state-machine invariant assertions).
// ---------------------------------------------------------------------------
#[cfg(test)]
impl Model {
    /// True if there is a pending DSL-quad error (stale if a later setter
    /// should have cleared it).
    pub(crate) fn has_quad_dsl_error(&self) -> bool {
        self.quad_dsl_error.is_some()
    }

    /// True if a quadratic objective is currently installed (always DSL-owned).
    pub(crate) fn is_quad_via_dsl(&self) -> bool {
        self.quadratic_objective.is_some()
    }

    /// True if any Q matrix is currently stored.
    pub(crate) fn has_quadratic_objective(&self) -> bool {
        self.quadratic_objective.is_some()
    }
}

impl ModelResult {
    /// Get the primal value of a variable.
    ///
    /// # Panics
    /// Panics if `var` belongs to a different model or if its index is out of
    /// range (mirrors [`Model::var_name`](crate::Model::var_name)'s contract).
    /// Use [`try_value`](Self::try_value) to handle this case gracefully.
    pub fn value(&self, var: Variable) -> f64 {
        assert_eq!(
            var.model_id, self.model_id,
            "variable belongs to a different model"
        );
        self.solution[var.index]
    }

    /// Get the primal value of a variable, returning an error instead of panicking.
    ///
    /// Returns `Err` if:
    /// - `var` was created by a different model than the one that produced this result.
    /// - `var.index` is out of range for the solution vector.
    pub fn try_value(&self, var: Variable) -> Result<f64, ModelError> {
        if var.model_id != self.model_id {
            return Err(ModelError::InvalidInput(
                "variable belongs to a different model".to_string(),
            ));
        }
        self.solution.get(var.index).copied().ok_or_else(|| {
            ModelError::InvalidInput(format!(
                "variable index {} out of range (solution length {})",
                var.index,
                self.solution.len()
            ))
        })
    }

    /// Get the optimal objective value.
    pub fn objective(&self) -> f64 {
        self.objective_value
    }

    /// Returns true when the solver proved global optimality for this result.
    pub fn has_global_optimality_proof(&self) -> bool {
        self.proof == SolutionProof::GlobalOptimal
    }
}

/// Index a `ModelResult` by `Variable` to get the primal solution value.
///
/// # Example
/// ```rust,no_run
/// # use otspot_model::Model;
/// # let mut model = Model::new("demo");
/// # let x = model.add_var("x", 0.0, f64::INFINITY);
/// # model.minimize(x);
/// # let result = model.solve().unwrap();
/// println!("x = {}", result[x]);
/// ```
impl Index<Variable> for ModelResult {
    type Output = f64;
    fn index(&self, var: Variable) -> &f64 {
        assert_eq!(
            var.model_id, self.model_id,
            "variable belongs to a different model"
        );
        &self.solution[var.index]
    }
}

// ---------------------------------------------------------------------------
// Error types
// ---------------------------------------------------------------------------

/// Solver termination status for QP/LP solve operations.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum SolveError {
    /// The problem has no feasible solution.
    Infeasible,
    /// The problem is unbounded.
    Unbounded,
    /// Solver reached the iteration cap before converging (no usable solution).
    MaxIterations,
    /// Solver stalled before reaching the requested accuracy (no usable solution).
    Stalled,
    /// Solver aborted due to numerical breakdown (no usable solution).
    NumericalError,
    /// Solver could not acquire the OS resources (threads, memory) needed to
    /// run. Distinct from `NumericalError`: nothing failed numerically, the
    /// environment simply could not start the solve.
    ResourceExhausted,
}

impl fmt::Display for SolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SolveError::Infeasible => write!(f, "Problem is infeasible"),
            SolveError::Unbounded => write!(f, "Problem is unbounded"),
            SolveError::MaxIterations => {
                write!(f, "Max iterations reached without optimal solution")
            }
            SolveError::Stalled => {
                write!(f, "Solver stalled before reaching the requested accuracy")
            }
            SolveError::NumericalError => write!(f, "Numerical breakdown during solve"),
            SolveError::ResourceExhausted => {
                write!(f, "Insufficient OS resources to run the solve")
            }
        }
    }
}

/// Errors that can occur when building or solving a `Model`.
#[non_exhaustive]
#[derive(Debug)]
pub enum ModelError {
    /// `solve()` was called before `minimize()` or `maximize()`.
    NoObjective,
    /// A modeling API input was invalid.
    InvalidInput(String),
    /// The solver returned a non-optimal status.
    SolveError(SolveError),
    /// Solver timed out before finding an optimal solution.
    Timeout,
    /// Problem has a non-convex (indefinite) objective; global optimality cannot
    /// be guaranteed via IPM. Use `solve_qp_global` for non-convex continuous QP.
    NonConvex(String),
    /// Problem type is not supported by this solver (e.g. QCQP).
    NotSupported(String),
    /// An unexpected internal error (bug or invariant violation).
    Internal(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::NoObjective => write!(
                f,
                "No objective function defined. Call model.minimize() or model.maximize() before solve()."
            ),
            ModelError::InvalidInput(msg) => write!(f, "Invalid model input: {}", msg),
            ModelError::SolveError(e) => write!(f, "Solve failed: {}", e),
            ModelError::Timeout => write!(f, "Solver timed out"),
            ModelError::NonConvex(msg) => write!(f, "Non-convex problem: {}", msg),
            ModelError::NotSupported(msg) => write!(f, "Not supported: {}", msg),
            ModelError::Internal(msg) => write!(f, "Internal error: {}", msg),
        }
    }
}

impl std::error::Error for ModelError {}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::{
        classify_status_error, normalize_mip_solution, validate_qp_dual_len, Model, ModelError,
        SolutionProof, SolveError,
    };
    use crate::variable::{VarKind, Variable};
    use otspot_core::problem::SolveStatus;

    // concurrent solver での許容誤差（IPM/IP-PMM 並列実行）
    const EPS: f64 = 2e-3;

    fn assert_close(a: f64, b: f64, name: &str) {
        assert!(
            (a - b).abs() < EPS,
            "{}: expected {:.8}, got {:.8}",
            name,
            b,
            a
        );
    }

    /// Helper: build the classic 2-variable LP:
    ///   min  x + 2y
    ///   s.t. 2x + 3y <= 12
    ///        x + y  >= 3
    ///        x in [0, inf), y in [0, 10]
    /// Optimal: x=3, y=0 → obj=3
    fn basic_model() -> (Model, Variable, Variable) {
        let mut model = Model::new("basic");
        let x = model.add_var("x", 0.0, f64::INFINITY);
        let y = model.add_var("y", 0.0, 10.0);
        // Use method API for complex expressions
        model.add_constraint((2.0 * x + 3.0 * y).leq(12.0));
        model.add_constraint((x + y).geq(3.0));
        model.minimize(x + 2.0 * y);
        (model, x, y)
    }

    #[test]
    fn test_basic_lp_3var_3con() {
        // min  x + 2y + 3z
        // s.t. x + y + z >= 6
        //      x + 2y    <= 10
        //      y + z     >= 4
        //      x,y,z in [0, inf)
        let mut model = Model::new("3var");
        let x = model.add_var("x", 0.0, f64::INFINITY);
        let y = model.add_var("y", 0.0, f64::INFINITY);
        let z = model.add_var("z", 0.0, f64::INFINITY);

        // Use method API (complex LHS)
        model.add_constraint((x + y + z).geq(6.0));
        model.add_constraint((x + 2.0 * y).leq(10.0));
        model.add_constraint((y + z).geq(4.0));
        model.minimize(x + 2.0 * y + 3.0 * z);

        let result = model.solve().unwrap();
        // Verify feasibility: x+y+z >= 6, y+z >= 4
        assert!(result[x] + result[y] + result[z] >= 6.0 - 1e-6);
        assert!(result[y] + result[z] >= 4.0 - 1e-6);
        assert!(result[x] >= -1e-9);
        assert!(result[y] >= -1e-9);
        assert!(result[z] >= -1e-9);
        assert!(result.objective_value > 0.0, "objective should be positive");
    }

    /// A preset `cancel_flag` must stop the LP route the same way a
    /// wall-clock deadline expiry does (`ModelError::Timeout`), mirroring
    /// `otspot_core::lp`'s own `cancel_flag: Some(AtomicBool::new(true))`
    /// sentinel. No-op proof: removing `set_cancel_flag`'s wiring into
    /// `lp_opts.cancel_flag` (model.rs's LP solve path) makes this LP solve
    /// `Optimal` instead of erroring.
    #[test]
    fn test_cancel_flag_preset_stops_lp_solve() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;
        let (mut model, _x, _y) = basic_model();
        model.set_cancel_flag(Arc::new(AtomicBool::new(true)));
        let err = model.solve().unwrap_err();
        assert!(
            matches!(err, ModelError::Timeout),
            "expected Timeout from a preset cancel_flag, got {err:?}"
        );
    }

    #[test]
    fn test_unbounded() {
        // min -x  s.t. x >= 0  (objective goes to -inf)
        let mut model = Model::new("unbounded");
        let x = model.add_var("x", 0.0, f64::INFINITY);
        model.minimize(-1.0 * x);

        let err = model.solve().unwrap_err();
        assert!(
            matches!(err, ModelError::SolveError(SolveError::Unbounded)),
            "expected Unbounded, got {:?}",
            err
        );
    }

    #[test]
    fn test_infeasible() {
        // x >= 5, x <= 3  (contradictory)
        let mut model = Model::new("infeasible");
        let x = model.add_var("x", 0.0, f64::INFINITY);
        // Single-variable constraint: use constraint! macro
        model.add_constraint(crate::constraint!(x >= 5.0));
        model.add_constraint(crate::constraint!(x <= 3.0));
        model.minimize(x);

        let err = model.solve().unwrap_err();
        assert!(
            matches!(err, ModelError::SolveError(SolveError::Infeasible)),
            "expected Infeasible, got {:?}",
            err
        );
    }

    #[test]
    fn test_equality_constraint() {
        // min x + y  s.t. x + y == 5, x,y >= 0
        // Optimal: x=5, y=0 (or any split), obj=5
        let mut model = Model::new("eq");
        let x = model.add_var("x", 0.0, f64::INFINITY);
        let y = model.add_var("y", 0.0, f64::INFINITY);
        // Equality with complex LHS: use method API
        model.add_constraint((x + y).eq_constraint(5.0));
        model.minimize(x + y);

        let result = model.solve().unwrap();
        assert!(
            (result.objective_value - 5.0).abs() < 1e-6,
            "obj={} expected 5.0",
            result.objective_value
        );
    }

    #[test]
    fn test_variable_bounds() {
        // min x  s.t. x in [0, 3]
        // Optimal: x=0 (minimizing)
        let mut model = Model::new("bounds");
        let x = model.add_var("x", 0.0, 3.0);
        model.minimize(x);

        let result = model.solve().unwrap();
        assert!(result[x].abs() < 1e-6, "x should be 0.0, got {}", result[x]);

        // Maximize x in [0, 3] → should hit ub=3
        // Note: add explicit constraint because simplex edge-case (m=0, ub only)
        // does not check variable upper bounds when returning Unbounded.
        let mut model2 = Model::new("bounds_max");
        let x2 = model2.add_var("x", 0.0, 3.0);
        model2.add_constraint(crate::constraint!(x2 <= 3.0));
        model2.maximize(x2);

        let result2 = model2.solve().unwrap();
        assert!(
            (result2[x2] - 3.0).abs() < 1e-6,
            "x should be 3.0, got {}",
            result2[x2]
        );
    }

    #[test]
    fn test_no_objective_error() {
        let mut model = Model::new("no_obj");
        let _x = model.add_var("x", 0.0, f64::INFINITY);
        let err = model.solve().unwrap_err();
        assert!(matches!(err, ModelError::NoObjective));
    }

    #[test]
    fn solution_proof_mapping_preserves_unproven_statuses() {
        assert_eq!(
            SolutionProof::from_status(&SolveStatus::Optimal),
            SolutionProof::GlobalOptimal
        );
        assert_eq!(
            SolutionProof::from_status(&SolveStatus::NonconvexGlobal),
            SolutionProof::GlobalOptimal
        );
        assert_eq!(
            SolutionProof::from_status(&SolveStatus::LocallyOptimal),
            SolutionProof::LocalOptimal
        );
        assert_eq!(
            SolutionProof::from_status(&SolveStatus::NonconvexLocal),
            SolutionProof::FeasibleUnproven
        );
        assert_eq!(
            SolutionProof::from_status(&SolveStatus::Timeout),
            SolutionProof::FeasibleUnproven
        );
        assert_eq!(
            SolutionProof::from_status(&SolveStatus::SuboptimalSolution),
            SolutionProof::FeasibleUnproven
        );
    }

    #[test]
    fn test_result_index_and_value_agree() {
        let (mut model, x, y) = basic_model();
        let result = model.solve().unwrap();
        assert!((result[x] - result.value(x)).abs() < 1e-12);
        assert!((result[y] - result.value(y)).abs() < 1e-12);
    }

    #[test]
    fn test_maximize() {
        // max x  s.t. x <= 7, x >= 0
        let mut model = Model::new("max_simple");
        let x = model.add_var("x", 0.0, f64::INFINITY);
        // Single-variable constraint: use constraint! macro to exercise it
        model.add_constraint(crate::constraint!(x <= 7.0));
        model.maximize(x);

        let result = model.solve().unwrap();
        assert!(
            (result[x] - 7.0).abs() < 1e-6,
            "expected x=7, got {}",
            result[x]
        );
        assert!(
            (result.objective() - 7.0).abs() < 1e-6,
            "expected obj=7, got {}",
            result.objective()
        );
    }

    #[test]
    fn test_lp_maximize_dual_and_reduced_costs_are_oriented_to_user_problem() {
        // max x + y  s.t. x <= 4, 0 <= y <= 0.
        //
        // The LP path solves the internally negated minimization problem.  The
        // returned dual-like quantities must be mapped back to the user's
        // maximization problem instead of leaking the internal minimization
        // signs.  Before the fix this returned dual=-1 and rc_y=-1.
        let mut model = Model::new("max_dual_orientation");
        let x = model.add_var("x", 0.0, f64::INFINITY);
        let y = model.add_var("y", 0.0, 0.0);
        model.add_constraint((x + 0.0).leq(4.0));
        model.maximize(x + y);

        let result = model.solve().unwrap();
        assert_close(result[x], 4.0, "x");
        assert_close(result[y], 0.0, "y");
        assert_close(result.objective(), 4.0, "obj");

        let dual = result.dual_solution.expect("LP duals should be available");
        assert_eq!(dual.len(), 1);
        assert_close(dual[0], 1.0, "maximize Le-row shadow price");

        let rc = result
            .reduced_costs
            .expect("LP reduced costs should be available");
        assert_eq!(rc.len(), 2);
        assert_close(rc[1], 1.0, "maximize fixed-column reduced cost");
    }

    #[test]
    fn test_model_qp_basic() {
        // min x^2+y^2 - 4x - 4y  (1/2*[[2,0],[0,2]]*[x,y]^T + [-4,-4]*[x,y])
        // Unconstrained min: x=y=2, obj = 4+4-8-8 = -8
        let mut model = Model::new("qp_basic");
        let x = model.add_var("x", 0.0, f64::INFINITY);
        let y = model.add_var("y", 0.0, f64::INFINITY);
        model.minimize(x * x + y * y + (-4.0) * x + (-4.0) * y);

        let result = model.solve().unwrap();
        assert_close(result[x], 2.0, "T9: x");
        assert_close(result[y], 2.0, "T9: y");
        // obj = 1/2*2*(4+4) - 4*2 - 4*2 = 8 - 16 = -8
        assert_close(result.objective_value, -8.0, "T9: obj");
    }

    #[test]
    fn test_model_qp_equality() {
        // min x^2+y^2  s.t. x+y=1, x,y ∈ (-∞,∞)
        // Expected: x=y=0.5, obj=0.5
        let mut model = Model::new("qp_eq");
        let x = model.add_var("x", f64::NEG_INFINITY, f64::INFINITY);
        let y = model.add_var("y", f64::NEG_INFINITY, f64::INFINITY);
        model.add_constraint((x + y).eq_constraint(1.0));
        model.minimize(x * x + y * y);

        let result = model.solve().unwrap();
        assert_close(result[x], 0.5, "T10: x");
        assert_close(result[y], 0.5, "T10: y");
        assert_close(result.objective_value, 0.5, "T10: obj");
    }

    #[test]
    fn test_model_qp_ge_constraint() {
        // min x^2+y^2  s.t. x+y >= 1, x,y ∈ (-∞,∞)
        // Same solution as equality case: x=y=0.5, obj=0.5
        let mut model = Model::new("qp_ge");
        let x = model.add_var("x", f64::NEG_INFINITY, f64::INFINITY);
        let y = model.add_var("y", f64::NEG_INFINITY, f64::INFINITY);
        model.add_constraint((x + y).geq(1.0));
        model.minimize(x * x + y * y);

        let result = model.solve().unwrap();
        let qp_tol = 2e-3;
        assert!(
            (result[x] - 0.5).abs() < qp_tol,
            "T11: x expected 0.5, got {}",
            result[x]
        );
        assert!(
            (result[y] - 0.5).abs() < qp_tol,
            "T11: y expected 0.5, got {}",
            result[y]
        );
        assert!(
            (result.objective_value - 0.5).abs() < qp_tol,
            "T11: obj expected 0.5, got {}",
            result.objective_value
        );
    }

    #[test]
    fn test_model_qp_maximize() {
        // max -(x^2+y^2), constraint: x+y >= 1, x,y >= 0
        // Expected: x=y=0.5, obj = -(0.25+0.25) = -0.5
        let mut model = Model::new("qp_maximize");
        let x = model.add_var("x", 0.0, f64::INFINITY);
        let y = model.add_var("y", 0.0, f64::INFINITY);
        model.add_constraint((x + y).geq(1.0));
        model.maximize((-1.0) * x * x + (-1.0) * y * y);

        let result = model.solve().unwrap();
        assert_close(result[x], 0.5, "T12: x");
        assert_close(result[y], 0.5, "T12: y");
        assert_close(result.objective_value, -0.5, "T12: obj");
    }

    #[test]
    fn test_model_qp_box_bounds() {
        // min x^2+y^2-4x-4y, bounds=[0,1]
        // Unconstrained min: x=y=2 → clipped to ub=1
        // Expected: x=y=1, obj = 1/2*2*(1+1) + (-4-4)*1 = 2-8 = -6
        let mut model = Model::new("qp_box");
        let x = model.add_var("x", 0.0, 1.0);
        let y = model.add_var("y", 0.0, 1.0);
        model.minimize(x * x + y * y + (-4.0) * x + (-4.0) * y);

        let result = model.solve().unwrap();
        assert_close(result[x], 1.0, "T13: x");
        assert_close(result[y], 1.0, "T13: y");
        assert_close(result.objective_value, -6.0, "T13: obj");
    }

    #[test]
    fn test_model_qp_timeout() {
        // Use a well-defined small QP but set an extremely short timeout.
        let mut model = Model::new("qp_timeout");
        let x = model.add_var("x", 0.0, f64::INFINITY);
        let y = model.add_var("y", 0.0, f64::INFINITY);
        model.minimize(x * x + y * y + (-4.0) * x + (-4.0) * y);
        model.set_timeout(0.000_001); // 1 microsecond → always times out

        let err = model.solve().unwrap_err();
        assert!(
            matches!(err, ModelError::Timeout),
            "expected Timeout, got {:?}",
            err
        );
    }

    /// QP counterpart of `test_cancel_flag_preset_stops_lp_solve`: a preset
    /// `cancel_flag` must stop the QP route the same way `set_timeout`
    /// above does. No-op proof: removing the QP path's
    /// `opts.cancel_flag = self.cancel_flag.clone()` wiring makes this QP
    /// solve `Optimal` instead of erroring.
    #[test]
    fn test_cancel_flag_preset_stops_qp_solve() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;
        let mut model = Model::new("qp_cancel");
        let x = model.add_var("x", 0.0, f64::INFINITY);
        let y = model.add_var("y", 0.0, f64::INFINITY);
        model.minimize(x * x + y * y + (-4.0) * x + (-4.0) * y);
        model.set_cancel_flag(Arc::new(AtomicBool::new(true)));

        let err = model.solve().unwrap_err();
        assert!(
            matches!(err, ModelError::Timeout),
            "expected Timeout from a preset cancel_flag, got {:?}",
            err
        );
    }

    /// A QP with `n-2` trivially-fixed variables (`lb == ub`) bulking out an
    /// otherwise tiny 2-variable QP: presolve's fixed-variable elimination
    /// reduces the actual IPM problem to ~2 variables, while `presolve=false`
    /// leaves the IPM to factor/iterate over the full `n`-variable KKT
    /// system every time. Independent oracle: min x^2+y^2-6x-6y s.t. x+y<=4,
    /// x,y in [0,10] -- unconstrained optimum (x,y)=(3,3) violates x+y<=4, so
    /// the constrained optimum sits on that boundary; substituting y=4-x
    /// gives f(x) = 2x^2-8x-8, minimized at x=2 (y=2), f(2) = -16.
    ///
    /// `Model::solve_qp_internal` used to build its `SolverOptions` without
    /// ever copying `self.presolve` into it (Codex PR #31 review, item 1) --
    /// `set_presolve(false)` was silently ignored, and presolve ran regardless.
    ///
    /// Wall-clock *ratio*, not an absolute timeout: an absolute-timeout
    /// version was reviewer-measured flaky on a slower/loaded (1 vCPU, ~3x
    /// slowdown) host, where even the presolved "on" regime missed the fixed
    /// window. Switched to the same machine-speed-independent design
    /// `test_solve_releases_the_gil` (otspot-py) uses: solve both regimes to
    /// completion and compare wall time as a ratio, roughly constant across
    /// machines even as absolute times scale together.
    ///
    /// Measured ratios (`off / on`): 7.8x (dev-writing machine, `--profile
    /// dev`), 4.9-5.6x (reviewer's slower/loaded host). `> 2.5x` sits
    /// comfortably below both.
    ///
    /// Sentinel: temporarily removing `solve_qp_internal`'s
    /// `opts.presolve = flag` wiring makes `presolve=false` run in the same
    /// time as `presolve=on` (ratio ~1x) -- fails the ratio assertion.
    #[test]
    fn test_set_presolve_false_reaches_qp_solve_path() {
        let n = 16000usize;
        let build = |presolve: bool| -> Model {
            let mut m = Model::new("qp_presolve_wiring");
            m.set_presolve(presolve);
            for i in 0..(n - 2) {
                m.add_var(&format!("fixed{i}"), 5.0, 5.0);
            }
            let x = m.add_var("x", 0.0, 10.0);
            let y = m.add_var("y", 0.0, 10.0);
            m.add_constraint((x + y).leq(4.0));
            m.minimize(x.pow2() + y.pow2() - 6.0 * x - 6.0 * y);
            m
        };

        let mut model_on = build(true);
        let t0 = std::time::Instant::now();
        let r_on = model_on.solve().unwrap();
        let on_elapsed = t0.elapsed();
        assert_eq!(r_on.status, SolveStatus::Optimal);
        assert!(
            (r_on.objective_value - (-16.0)).abs() < 1e-3,
            "presolve=on objective: expected -16.0, got {}",
            r_on.objective_value
        );

        let mut model_off = build(false);
        let t1 = std::time::Instant::now();
        let r_off = model_off.solve().unwrap();
        let off_elapsed = t1.elapsed();
        assert_eq!(r_off.status, SolveStatus::Optimal);
        assert!(
            (r_off.objective_value - (-16.0)).abs() < 1e-3,
            "presolve=off objective: expected -16.0, got {}",
            r_off.objective_value
        );

        let ratio = off_elapsed.as_secs_f64() / on_elapsed.as_secs_f64();
        assert!(
            ratio > 2.5,
            "presolve=off/on wall-time ratio was {ratio:.2}x (on={on_elapsed:?}, \
             off={off_elapsed:?}) -- expected off to be markedly slower than on \
             if set_presolve(false) actually reaches the QP solver (measured \
             4.9-7.8x across machines/profiles); got a ratio too close to 1x, \
             consistent with presolve running regardless of the setting"
        );
    }

    // -----------------------------------------------------------------------
    // T8-1: LP with Eq constraint (Q=0 path: solve_as_lp)
    // -----------------------------------------------------------------------
    #[test]
    fn test_model_lp_equality() {
        // min x + 2y  s.t. x + y = 4, x,y >= 0
        // Optimal: x=4, y=0, obj=4
        let mut model = Model::new("lp_eq");
        let x = model.add_var("x", 0.0, f64::INFINITY);
        let y = model.add_var("y", 0.0, f64::INFINITY);
        model.add_constraint((x + y).eq_constraint(4.0));
        model.minimize(x + 2.0 * y);

        let result = model.solve().unwrap();
        assert_close(result.objective_value, 4.0, "T8-1: obj");
        // x+y=4 かつ obj=x+2y=4 → x=4,y=0 が最適
        assert_close(result[x] + result[y], 4.0, "T8-1: x+y=4");
    }

    // -----------------------------------------------------------------------
    // T8-2: Eq制約のdual solution（LeExpansionMap逆変換の検証）
    // -----------------------------------------------------------------------
    #[test]
    fn test_model_eq_dual_solution() {
        // min x^2 + y^2  s.t. x + y = 1, x,y in (-inf, inf)
        // KKT: 2x + λ = 0, 2y + λ = 0 → x=y=-λ/2; x+y=1 → λ=-1, x=y=0.5
        // dual of Eq constraint (shadow price) = λ = -1
        let mut model = Model::new("qp_eq_dual");
        let x = model.add_var("x", f64::NEG_INFINITY, f64::INFINITY);
        let y = model.add_var("y", f64::NEG_INFINITY, f64::INFINITY);
        model.add_constraint((x + y).eq_constraint(1.0));
        model.minimize(x * x + y * y);

        let result = model.solve().unwrap();
        assert_close(result.objective_value, 0.5, "T8-2: obj");
        assert_close(result[x], 0.5, "T8-2: x");
        assert_close(result[y], 0.5, "T8-2: y");

        // dual検証: Eq制約のshadow price = -1
        let dual = result
            .dual_solution
            .as_ref()
            .expect("T8-2: dual_solution is None");
        assert!(
            dual.len() == 1,
            "T8-2: dual length expected 1, got {}",
            dual.len()
        );
        assert!(
            (dual[0] - (-1.0)).abs() < EPS,
            "T8-2: dual[0] expected -1.0, got {}",
            dual[0]
        );
    }

    // -----------------------------------------------------------------------
    // LocalOptimal proof: indefinite-Q QP through Model API (table-driven).
    //
    // Sentinel: replacing from_status with a no-op that always returns
    // GlobalOptimal causes the assert_eq!(proof, LocalOptimal) to FAIL.
    // -----------------------------------------------------------------------
    #[test]
    #[allow(clippy::type_complexity)]
    fn test_model_qp_locally_optimal_proof() {
        // (name, q_diag, bounds, c) — all 2-variable diagonal-Q cases.
        let cases: &[(&str, [f64; 2], (f64, f64), [f64; 2])] = &[
            // Diagonal indefinite Q: eigenvalues -2, +2.
            ("diag(-2,2)", [-2.0, 2.0], (-1.0, 1.0), [0.0, 0.0]),
            // Diagonal indefinite Q: eigenvalues -3, +5 with linear term.
            ("diag(-3,5)", [-3.0, 5.0], (-2.0, 2.0), [-1.0, 0.0]),
        ];

        for &(name, q_diag, (lb, ub), c) in cases {
            let mut model = Model::new(name);
            let x = model.add_var("x0", lb, ub);
            let y = model.add_var("x1", lb, ub);
            // Q = diag(q_diag): DSL term (d/2)*xi*xi per variable
            model.minimize(
                (q_diag[0] / 2.0) * x * x + (q_diag[1] / 2.0) * y * y + c[0] * x + c[1] * y,
            );

            let result = model.solve();
            match result {
                Ok(r) => {
                    assert_eq!(
                        r.status,
                        otspot_core::problem::SolveStatus::LocallyOptimal,
                        "[{name}] expected LocallyOptimal, got {:?}",
                        r.status
                    );
                    assert_eq!(
                        r.proof,
                        SolutionProof::LocalOptimal,
                        "[{name}] expected LocalOptimal proof, got {:?}",
                        r.proof
                    );
                    assert!(
                        !r.has_global_optimality_proof(),
                        "[{name}] has_global_optimality_proof must be false for LocallyOptimal"
                    );
                }
                Err(e) => panic!("[{name}] unexpected Err: {e:?}"),
            }
        }
    }

    // -----------------------------------------------------------------------
    // 到達不能な精度 (Custom(1e-200)) は「検証済み解」を偽装できない: IPM は
    // 有限残差まで収束するが satisfies_eps(1e-200) は常に false → Stalled →
    // Model API は Err(SolveError::Stalled) を返す (table-driven)。
    //
    // Sentinel: finalize_outcome の非収束→SuboptimalSolution 変換 (旧 attempt.rs)
    // を復活させると Ok(FeasibleUnproven) になりこのテストが FAIL する。
    // -----------------------------------------------------------------------
    #[test]
    #[allow(clippy::type_complexity)]
    fn test_model_qp_unreachable_tolerance_errs_stalled() {
        use otspot_core::options::Tolerance;

        // (name, q_diag, (lb,ub), c)
        let cases: &[(&str, [f64; 2], (f64, f64), [f64; 2])] = &[
            // Convex PSD Q=2I, c=[-4,-4]. IPM converges (residuals ~1e-6) but
            // Custom(1e-200) makes satisfies_eps always false → SuboptimalSolution.
            (
                "convex_2x2_tight_tol",
                [2.0, 2.0],
                (0.0, f64::INFINITY),
                [-4.0, -4.0],
            ),
            // Convex PSD Q=4I, c=[0,-2] with box bounds.
            ("convex_box_tight_tol", [4.0, 4.0], (0.0, 3.0), [0.0, -2.0]),
        ];

        for &(name, q_diag, (lb, ub), c) in cases {
            let mut model = Model::new(name);
            let x = model.add_var("x0", lb, ub);
            let y = model.add_var("x1", lb, ub);
            model.minimize(
                (q_diag[0] / 2.0) * x * x + (q_diag[1] / 2.0) * y * y + c[0] * x + c[1] * y,
            );
            // Impossibly tight tolerance: IPM finds a finite-residual solution
            // but satisfies_eps(1e-200) is always false → Stalled → Err.
            model.set_tolerance(Tolerance::Custom(1e-200));

            let result = model.solve();
            match result {
                Ok(r) => panic!(
                    "[{name}] unreachable tolerance must not produce a claimed solution, \
                     got Ok(status={:?}, proof={:?})",
                    r.status, r.proof
                ),
                Err(e) => assert!(
                    matches!(e, ModelError::SolveError(SolveError::Stalled)),
                    "[{name}] expected SolveError::Stalled, got {e:?}"
                ),
            }
        }
    }

    // -----------------------------------------------------------------------
    // Sentinel: classify_status_error maps NonConvex/NotSupported to typed
    // variants (not Internal). Reverting the mapping to Internal causes FAIL.
    // -----------------------------------------------------------------------
    #[test]
    fn classify_status_error_typed_variants() {
        let cases_nonconvex = ["indefinite Q: eigenvalue < 0", "non-PSD matrix in MIQP"];
        for msg in &cases_nonconvex {
            let status = SolveStatus::NonConvex(msg.to_string());
            let err = classify_status_error(status).expect("NonConvex must map to Some");
            assert!(
                matches!(err, ModelError::NonConvex(_)),
                "NonConvex status must yield ModelError::NonConvex, got {:?}",
                err
            );
        }

        let cases_not_supported = ["QCQP not supported", "constraint type unsupported"];
        for msg in &cases_not_supported {
            let status = SolveStatus::NotSupported(msg.to_string());
            let err = classify_status_error(status).expect("NotSupported must map to Some");
            assert!(
                matches!(err, ModelError::NotSupported(_)),
                "NotSupported status must yield ModelError::NotSupported, got {:?}",
                err
            );
        }
    }

    // -----------------------------------------------------------------------
    // Sentinel: OS リソース枯渇 (ResourceExhausted) は数値破綻 (NumericalError)
    // とは別の SolveError へ写り、利用者向け文言も "Numerical breakdown" に
    // ならないこと。classify_status_error を NumericalError へ寄せ戻すと FAIL。
    // -----------------------------------------------------------------------
    #[test]
    fn resource_exhausted_maps_to_distinct_error_and_message() {
        let err = classify_status_error(SolveStatus::ResourceExhausted)
            .expect("ResourceExhausted must map to Some");
        assert!(
            matches!(err, ModelError::SolveError(SolveError::ResourceExhausted)),
            "ResourceExhausted status must yield SolveError::ResourceExhausted, got {err:?}"
        );
        let msg = err.to_string();
        assert!(
            !msg.to_ascii_lowercase().contains("numerical"),
            "resource-exhaustion message must not read as a numerical breakdown: {msg:?}"
        );
        assert!(
            msg.to_ascii_lowercase().contains("resource"),
            "resource-exhaustion message must name the real cause: {msg:?}"
        );
        // 数値破綻とは別物であること (取り違え防止)。
        assert_ne!(
            SolveError::ResourceExhausted,
            SolveError::NumericalError,
            "ResourceExhausted must be a distinct SolveError variant"
        );
    }

    #[test]
    fn qp_dual_length_mismatch_is_internal_error_not_prefix_truncation() {
        assert_eq!(
            validate_qp_dual_len(&[], 2).unwrap(),
            None,
            "empty solver dual means unavailable dual"
        );
        assert_eq!(
            validate_qp_dual_len(&[1.0, 2.0], 2).unwrap(),
            Some(vec![1.0, 2.0])
        );

        let too_long = validate_qp_dual_len(&[1.0, 2.0, 3.0], 2).unwrap_err();
        assert!(
            matches!(too_long, ModelError::Internal(_)),
            "unexpected dual length must surface as Internal, got {too_long:?}"
        );

        let nonempty_for_zero_rows = validate_qp_dual_len(&[1.0], 0).unwrap_err();
        assert!(
            matches!(nonempty_for_zero_rows, ModelError::Internal(_)),
            "non-empty dual for zero model constraints must error, got {nonempty_for_zero_rows:?}"
        );
    }

    #[test]
    fn mip_solution_normalization_rejects_invalid_solver_output() {
        let ok = normalize_mip_solution(vec![0.9999998, 2.5], &[0], 2, 1e-6).unwrap();
        assert_eq!(ok, vec![1.0, 2.5]);

        let short = normalize_mip_solution(vec![1.0], &[0], 2, 1e-6).unwrap_err();
        assert!(
            matches!(short, ModelError::Internal(_)),
            "solution length mismatch must error, got {short:?}"
        );

        let bad_index = normalize_mip_solution(vec![1.0], &[1], 1, 1e-6).unwrap_err();
        assert!(
            matches!(bad_index, ModelError::Internal(_)),
            "integer index outside solution must error, got {bad_index:?}"
        );

        let nonfinite = normalize_mip_solution(vec![f64::NAN], &[0], 1, 1e-6).unwrap_err();
        assert!(
            matches!(nonfinite, ModelError::Internal(_)),
            "non-finite integer value must error, got {nonfinite:?}"
        );

        let fractional = normalize_mip_solution(vec![0.9], &[0], 1, 1e-6).unwrap_err();
        assert!(
            matches!(fractional, ModelError::Internal(_)),
            "large fractional integer value must not be rounded away, got {fractional:?}"
        );
    }

    // -----------------------------------------------------------------------
    // Sentinel: MIQP with indefinite Q returns ModelError::NonConvex.
    // Reverting NonConvex → Internal in finish_mip causes FAIL.
    // Table-driven: multiple indefinite Q shapes.
    // -----------------------------------------------------------------------
    #[test]
    fn miqp_nonconvex_q_returns_nonconvex_error() {
        let cases: &[(&str, [f64; 2])] = &[
            ("diag(-1, 1)", [-1.0, 1.0]),
            ("diag(-2, 3)", [-2.0, 3.0]),
            ("diag(1, -1)", [1.0, -1.0]),
        ];

        for &(name, q_diag) in cases {
            let mut model = Model::new(name);
            let x = model.add_binary_var("x");
            let y = model.add_binary_var("y");
            // Q=diag(q_diag): Q[i][i]=d → (d/2)*xi*xi in DSL
            model.minimize((q_diag[0] / 2.0) * (x * x) + (q_diag[1] / 2.0) * (y * y));

            let err = model
                .solve()
                .expect_err(&format!("[{name}] expected Err(NonConvex), got Ok"));
            assert!(
                matches!(err, ModelError::NonConvex(_)),
                "[{name}] expected ModelError::NonConvex, got {:?}",
                err
            );
        }
    }

    // -----------------------------------------------------------------------
    // Sentinel: validate_bounds rejects lb>ub and NaN.
    // No-op'ing validate_bounds (always Ok) causes these tests to FAIL:
    //   - add_var with lb>ub would not record error → solve() would succeed
    //     (an LP with inverted bounds becomes infeasible but NOT an InvalidInput).
    // -----------------------------------------------------------------------
    #[test]
    fn add_var_lb_gt_ub_defers_error_to_solve() {
        let cases: &[(&str, f64, f64)] = &[
            ("lb=5 > ub=3", 5.0, 3.0),
            ("lb=1.0 > ub=0.999", 1.0, 0.999),
            ("lb=inf > ub=0", f64::INFINITY, 0.0),
        ];
        for &(label, lb, ub) in cases {
            let mut model = Model::new(label);
            let x = model.add_var("x", lb, ub);
            model.minimize(x);
            let err = model
                .solve()
                .expect_err(&format!("[{label}] expected Err, got Ok"));
            assert!(
                matches!(err, ModelError::InvalidInput(_)),
                "[{label}] expected InvalidInput, got {err:?}"
            );
        }
    }

    #[test]
    fn add_var_nan_bounds_defers_error_to_solve() {
        let cases: &[(&str, f64, f64)] = &[
            ("lb=NaN", f64::NAN, 1.0),
            ("ub=NaN", 0.0, f64::NAN),
            ("both=NaN", f64::NAN, f64::NAN),
        ];
        for &(label, lb, ub) in cases {
            let mut model = Model::new(label);
            let x = model.add_var("x", lb, ub);
            model.minimize(x);
            let err = model
                .solve()
                .expect_err(&format!("[{label}] expected Err, got Ok"));
            assert!(
                matches!(err, ModelError::InvalidInput(_)),
                "[{label}] expected InvalidInput, got {err:?}"
            );
        }
    }

    #[test]
    fn add_int_var_lb_gt_ub_defers_error_to_solve() {
        let cases: &[(&str, f64, f64)] =
            &[("int lb=3 > ub=1", 3.0, 1.0), ("int lb=NaN", f64::NAN, 5.0)];
        for &(label, lb, ub) in cases {
            let mut model = Model::new(label);
            let x = model.add_int_var("x", lb, ub);
            model.minimize(x);
            let err = model
                .solve()
                .expect_err(&format!("[{label}] expected Err, got Ok"));
            assert!(
                matches!(err, ModelError::InvalidInput(_)),
                "[{label}] expected InvalidInput, got {err:?}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // try_add_var / try_add_int_var: immediate Result API.
    // Sentinel: no-op of validate_bounds makes all these Ok → assert!(is_err()) FAILs.
    // -----------------------------------------------------------------------
    #[test]
    fn try_add_var_returns_err_for_invalid_bounds() {
        let cases: &[(&str, f64, f64)] = &[
            ("lb>ub", 2.0, 1.0),
            ("lb=NaN", f64::NAN, 1.0),
            ("ub=NaN", 0.0, f64::NAN),
            ("lb=inf > ub=0", f64::INFINITY, 0.0),
        ];
        for &(label, lb, ub) in cases {
            let mut model = Model::new(label);
            let result = model.try_add_var("x", lb, ub);
            assert!(
                result.is_err(),
                "[{label}] try_add_var should return Err for invalid bounds, got Ok"
            );
        }
    }

    #[test]
    fn try_add_var_returns_ok_for_valid_bounds() {
        let cases: &[(&str, f64, f64)] = &[
            ("lb=ub", 3.0, 3.0),
            ("lb=0 ub=inf", 0.0, f64::INFINITY),
            ("lb=-inf ub=inf", f64::NEG_INFINITY, f64::INFINITY),
            ("lb=-inf ub=0", f64::NEG_INFINITY, 0.0),
        ];
        for &(label, lb, ub) in cases {
            let mut model = Model::new(label);
            assert!(
                model.try_add_var("x", lb, ub).is_ok(),
                "[{label}] try_add_var should return Ok for valid bounds"
            );
        }
    }

    #[test]
    fn try_add_int_var_returns_err_for_invalid_bounds() {
        let cases: &[(&str, f64, f64)] = &[("int lb>ub", 5.0, 2.0), ("int lb=NaN", f64::NAN, 3.0)];
        for &(label, lb, ub) in cases {
            let mut model = Model::new(label);
            assert!(
                model.try_add_int_var("n", lb, ub).is_err(),
                "[{label}] try_add_int_var should return Err"
            );
        }
    }

    // -----------------------------------------------------------------------
    // try_value: safe accessor — wrong model_id and out-of-range both return Err.
    // Sentinel: removing the model_id check makes cross-model test pass/Err → Ok
    //   causing the assert!(result.is_err()) to FAIL.
    // -----------------------------------------------------------------------
    #[test]
    fn try_value_cross_model_returns_err() {
        let mut m1 = Model::new("m1");
        let x1 = m1.add_var("x", 0.0, f64::INFINITY);
        m1.minimize(x1);
        let r1 = m1.solve().unwrap();

        // Variable from a different model — same index (0), different model_id.
        let mut m2 = Model::new("m2");
        let y = m2.add_var("y", 0.0, f64::INFINITY);

        assert!(
            r1.try_value(y).is_err(),
            "try_value with variable from different model must return Err"
        );
        // Correct variable works fine.
        assert!(r1.try_value(x1).is_ok());
    }

    #[test]
    fn try_value_valid_returns_ok() {
        let (mut model, x, y) = basic_model();
        let result = model.solve().unwrap();
        assert!(result.try_value(x).is_ok());
        assert!(result.try_value(y).is_ok());
        assert!((result.try_value(x).unwrap() - result.value(x)).abs() < 1e-12);
    }

    // Out-of-range with a *matching* model_id: a variable added to the same
    // model after solving has an index past the result's solution vector.
    // Sentinel for the `.ok_or_else` branch (the model_id check passes here, so
    // no-op'ing the bounds check — e.g. `self.solution[var.index]` — panics).
    #[test]
    fn try_value_out_of_range_same_model_returns_err() {
        let mut model = Model::new("grow");
        let x = model.add_var("x", 0.0, f64::INFINITY);
        model.minimize(x);
        let result = model.solve().unwrap();

        // Extend the same model: same model_id, index beyond solution length.
        let late = model.add_var("late", 0.0, f64::INFINITY);
        assert_eq!(late.model_id, result.model_id, "same model_id expected");
        assert!(
            late.index >= result.solution.len(),
            "test setup: late var must be out of range"
        );
        assert!(
            result.try_value(late).is_err(),
            "try_value must return Err for an out-of-range index even when model_id matches"
        );
    }

    // -----------------------------------------------------------------------
    // ModelResult: Clone derive
    // -----------------------------------------------------------------------
    #[test]
    fn model_result_clone() {
        let (mut model, x, _y) = basic_model();
        let result = model.solve().unwrap();
        let cloned = result.clone();
        assert!((cloned.objective_value - result.objective_value).abs() < 1e-12);
        assert_eq!(cloned.solution.len(), result.solution.len());
        assert!((cloned[x] - result[x]).abs() < 1e-12);
    }

    // -----------------------------------------------------------------------
    // Variable name retention
    // -----------------------------------------------------------------------
    #[test]
    fn var_name_is_retained() {
        let cases = [("alpha", 0.0, 1.0), ("beta_var", 0.0, f64::INFINITY)];
        let mut model = Model::new("named");
        for &(name, lb, ub) in &cases {
            let v = model.add_var(name, lb, ub);
            assert_eq!(model.var_name(v), name, "var_name mismatch for '{name}'");
        }
        let iv = model.add_int_var("gamma_int", 0.0, 10.0);
        assert_eq!(model.var_name(iv), "gamma_int");
    }

    // -----------------------------------------------------------------------
    // try_var_name: checked variant (model_id + index range).
    //
    // Sentinel: replacing try_var_name with a no-op that always returns Ok("")
    // causes the cross-model and out-of-range ERR assertions to FAIL.
    // -----------------------------------------------------------------------
    #[test]
    fn try_var_name_ok_same_model() {
        let cases: &[(&str, f64, f64)] = &[
            ("x", 0.0, f64::INFINITY),
            ("y_var", -1.0, 1.0),
            ("z_int", 0.0, 10.0),
        ];
        let mut model = Model::new("try_var_name_ok");
        let mut vars = Vec::new();
        for &(name, lb, ub) in cases {
            vars.push((model.add_var(name, lb, ub), name));
        }
        for (var, expected_name) in &vars {
            assert_eq!(
                model.try_var_name(*var).unwrap(),
                *expected_name,
                "try_var_name mismatch"
            );
            // P3-4: var_name and try_var_name must agree for same-model vars.
            assert_eq!(
                model.var_name(*var),
                model.try_var_name(*var).unwrap(),
                "var_name and try_var_name must return the same value for '{expected_name}'"
            );
        }
    }

    // P2-2: try_var_name rejects variables from multiple different models.
    // Table-driven: model_b, model_c, model_d all independently reject model_a's var.
    // Sentinel: removing the model_id check makes all these Err → Ok, causing FAIL.
    #[test]
    fn try_var_name_err_cross_model() {
        let mut model_a = Model::new("model_a");
        let x = model_a.add_var("x_in_a", 0.0, 1.0);

        let cases: &[&str] = &["model_b", "model_c", "model_d"];
        for &name in cases {
            let m = Model::new(name);
            let err = m.try_var_name(x).unwrap_err();
            assert!(
                matches!(err, ModelError::InvalidInput(_)),
                "[{name}] expected InvalidInput for cross-model var, got {err:?}"
            );
        }
    }

    // P2-3: try_var_name boundary values — N-1 (last valid), N (exact OOB), usize::MAX.
    // Sentinel: replacing .get(var.index) with direct indexing would panic on N/MAX.
    #[test]
    fn try_var_name_err_index_out_of_range() {
        let mut model = Model::new("range_check");
        let x = model.add_var("x", 0.0, 1.0); // index=0, N=1 variable

        // N-1 = 0: last valid index → Ok.
        assert!(model.try_var_name(x).is_ok(), "index=0 (N-1) must be Ok");

        // N = 1: exact out-of-bound → Err.
        let oob_n = Variable {
            index: 1,
            model_id: x.model_id,
        };
        let err_n = model.try_var_name(oob_n).unwrap_err();
        assert!(
            matches!(err_n, ModelError::InvalidInput(_)),
            "index=N=1: expected InvalidInput, got {err_n:?}"
        );

        // usize::MAX: extreme out-of-bound → Err.
        let oob_max = Variable {
            index: usize::MAX,
            model_id: x.model_id,
        };
        let err_max = model.try_var_name(oob_max).unwrap_err();
        assert!(
            matches!(err_max, ModelError::InvalidInput(_)),
            "index=usize::MAX: expected InvalidInput, got {err_max:?}"
        );
    }

    #[test]
    fn var_name_regression_unchecked_still_works() {
        // Verify existing var_name behaviour is unchanged (regression sentinel).
        let mut model = Model::new("regression");
        let cases: &[(&str, f64, f64)] = &[("a", 0.0, 1.0), ("b", 0.0, 2.0), ("c_int", 0.0, 5.0)];
        let mut pairs = Vec::new();
        for &(name, lb, ub) in cases {
            pairs.push((model.add_var(name, lb, ub), name));
        }
        for (var, expected) in &pairs {
            assert_eq!(model.var_name(*var), *expected);
        }
    }

    // P2-1: var_name must reject cross-model variables instead of reading a
    // same-index slot from the receiver model. Returning unrelated data here
    // hides a caller bug; panic makes the invalid value visible.

    #[test]
    #[should_panic(expected = "variable belongs to a different model")]
    fn var_name_cross_model_in_range_panics() {
        // Both models have exactly one variable (index=0).
        let mut model_a = Model::new("a");
        let x_a = model_a.add_var("x_in_a", 0.0, 1.0); // index=0

        let mut model_b = Model::new("b");
        let _y_b = model_b.add_var("y_in_b", 0.0, 1.0); // index=0

        let _ = model_b.var_name(x_a);
    }

    // Case B: same-model var whose index is out-of-range for the receiver
    // panics with an explicit message rather than relying on a slice panic.
    #[test]
    #[should_panic(expected = "variable index out of range")]
    fn var_name_same_model_out_of_range_panics() {
        let model = Model::new("empty");
        let forged = Variable {
            index: 0,
            model_id: model.model_id,
        };

        let _ = model.var_name(forged);
    }

    // ModelResult::value / Index<Variable> must reject cross-model variables
    // the same way var_name does. Before this fix, a variable from another
    // model with a coincidentally in-range index silently read that other
    // model's *own* solution slot: `model_b.add_var(..)` at index 0 fixed to
    // 2.0, `result_b.value(x_a)` (x_a from model_a, also index 0) returned
    // 2.0 with no error. Reverting the `assert_eq!` in `value`/`index` makes
    // both tests below FAIL (no panic).
    #[test]
    #[should_panic(expected = "variable belongs to a different model")]
    fn model_result_value_cross_model_in_range_panics() {
        let mut model_a = Model::new("a");
        let x_a = model_a.add_var("x_in_a", 0.0, 1.0); // index=0
        model_a.minimize(x_a);
        let result_a = model_a.solve().unwrap();
        assert_close(result_a.value(x_a), 0.0, "sanity: model_a solves to 0");

        let mut model_b = Model::new("b");
        let y_b = model_b.add_var("y_in_b", 2.0, 2.0); // index=0, fixed at 2.0
        model_b.minimize(y_b);
        let result_b = model_b.solve().unwrap();
        assert_close(result_b.value(y_b), 2.0, "sanity: model_b solves to 2.0");

        // x_a (model_a, index 0) passed into model_b's result: must panic,
        // not silently return model_b's own index-0 value (2.0).
        let _ = result_b.value(x_a);
    }

    #[test]
    #[should_panic(expected = "variable belongs to a different model")]
    fn model_result_index_cross_model_in_range_panics() {
        let mut model_a = Model::new("a");
        let x_a = model_a.add_var("x_in_a", 0.0, 1.0);
        model_a.minimize(x_a);
        let _result_a = model_a.solve().unwrap();

        let mut model_b = Model::new("b");
        let y_b = model_b.add_var("y_in_b", 2.0, 2.0);
        model_b.minimize(y_b);
        let result_b = model_b.solve().unwrap();

        let _ = result_b[x_a];
    }

    // var_kind: independent oracle (each kind hand-labeled at add_* call
    // site), plus the same cross-model/out-of-range guards as var_name.
    #[test]
    fn var_kind_matches_add_call_site() {
        let mut model = Model::new("kinds");
        let c = model.add_var("c", 0.0, 1.0);
        let i = model.add_int_var("i", 0.0, 5.0);
        let b = model.add_binary_var("b");

        assert_eq!(model.var_kind(c), VarKind::Continuous);
        assert_eq!(model.var_kind(i), VarKind::Integer);
        assert_eq!(model.var_kind(b), VarKind::Binary);
        assert_eq!(model.try_var_kind(c).unwrap(), VarKind::Continuous);
    }

    #[test]
    #[should_panic(expected = "variable belongs to a different model")]
    fn var_kind_cross_model_panics() {
        let mut model_a = Model::new("a");
        let x_a = model_a.add_binary_var("x_in_a"); // index=0

        let model_b = Model::new("b");
        let _ = model_b.var_kind(x_a);
    }

    #[test]
    fn try_var_kind_cross_model_returns_err() {
        let mut model_a = Model::new("a");
        let x_a = model_a.add_binary_var("x_in_a");

        let model_b = Model::new("b");
        let err = model_b.try_var_kind(x_a).unwrap_err();
        assert!(
            matches!(err, ModelError::InvalidInput(_)),
            "expected InvalidInput for cross-model var, got {err:?}"
        );
    }

    // -----------------------------------------------------------------------
    // set_timeout validation (already implemented; table-driven sentinel)
    // No-op'ing validate_timeout makes negative/NaN tests succeed → FAILs.
    // -----------------------------------------------------------------------
    #[test]
    fn set_timeout_invalid_defers_error() {
        let cases: &[(&str, f64)] = &[
            ("negative", -1.0),
            ("NaN", f64::NAN),
            ("neg_inf", f64::NEG_INFINITY),
        ];
        for &(label, secs) in cases {
            let mut model = Model::new(label);
            let x = model.add_var("x", 0.0, f64::INFINITY);
            model.minimize(x);
            model.set_timeout(secs);
            let err = model
                .solve()
                .expect_err(&format!("[{label}] expected Err for invalid timeout"));
            assert!(
                matches!(err, ModelError::InvalidInput(_)),
                "[{label}] expected InvalidInput, got {err:?}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // set_threads range validation (1 ..= MAX_THREADS).
    // Sentinel: no-op'ing `validate_threads` (accept any n) makes the
    // out-of-range cases below reach solve() as a generic error / clamp
    // instead of InvalidInput → FAILs.
    // -----------------------------------------------------------------------
    #[test]
    fn set_threads_out_of_range_defers_invalid_input() {
        let max = otspot_core::options::MAX_THREADS;
        let cases: &[(&str, usize)] = &[
            ("zero", 0),
            ("over_max", max + 1),
            ("usize_max", usize::MAX),
        ];
        for &(label, n) in cases {
            let mut model = Model::new(label);
            let x = model.add_var("x", 0.0, 1.0);
            model.minimize(x);
            model.set_threads(n);
            let err = model
                .solve()
                .expect_err(&format!("[{label}] expected Err for out-of-range threads"));
            assert!(
                matches!(err, ModelError::InvalidInput(_)),
                "[{label}] expected InvalidInput, got {err:?}"
            );
        }
    }

    #[test]
    fn set_threads_in_range_is_accepted() {
        let max = otspot_core::options::MAX_THREADS;
        for n in [1usize, 2, 8, max] {
            let mut model = Model::new("ok");
            let x = model.add_var("x", 0.0, 1.0);
            model.minimize(x);
            model.set_threads(n);
            // A valid budget must not leave a lingering input error behind.
            model
                .solve()
                .unwrap_or_else(|e| panic!("threads={n} must be accepted, got {e:?}"));
        }
    }

    #[test]
    fn try_set_timeout_returns_err_for_invalid() {
        let cases: &[(&str, f64)] = &[
            ("negative", -0.001),
            ("NaN", f64::NAN),
            ("inf", f64::INFINITY),
        ];
        for &(label, secs) in cases {
            let mut model = Model::new(label);
            assert!(
                model.try_set_timeout(secs).is_err(),
                "[{label}] try_set_timeout should return Err"
            );
        }
    }

    #[test]
    fn try_set_timeout_ok_for_valid() {
        let valid = [0.0, 0.001, 1.0, 3600.0];
        for &secs in &valid {
            let mut model = Model::new("t");
            assert!(
                model.try_set_timeout(secs).is_ok(),
                "should be Ok for secs={secs}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Model API tests for MILP / MIQP paths.
//
// A lib-target module (kept separate so it runs under the CI `lib-only`
// nextest profile, which excludes `tests/` integration targets). Exercises the
// `Model` high-level API over the MILP/MIQP branch-and-bound solver.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod mip_model_tests {
    use super::{Model, ModelError, SolveError};
    use otspot_core::problem::SolveStatus;

    const EPS: f64 = 1e-4;

    #[test]
    fn model_add_int_var_maximize_branches() {
        // max x s.t. 2x <= 3, x integer in [0,5] → x = 1, obj = 1.
        let mut m = Model::new("milp_int");
        let x = m.add_int_var("x", 0.0, 5.0);
        m.add_constraint((2.0 * x).leq(3.0));
        m.maximize(x);
        let r = m.solve().unwrap();
        assert!((r.objective() - 1.0).abs() < EPS, "obj={}", r.objective());
        assert!((r[x] - 1.0).abs() < EPS, "x={}", r[x]);
    }

    /// MIP counterpart of the LP/QP `cancel_flag` sentinels: a preset
    /// `cancel_flag` must stop the MILP route the same way a wall-clock
    /// deadline expiry does. No-op proof: removing the MIP path's
    /// `opts.cancel_flag = self.cancel_flag.clone()` wiring makes this
    /// solve return its normal `Optimal` MILP result instead of erroring.
    #[test]
    fn model_cancel_flag_preset_stops_mip_solve() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;
        let mut m = Model::new("milp_cancel");
        let x = m.add_int_var("x", 0.0, 5.0);
        m.add_constraint((2.0 * x).leq(3.0));
        m.maximize(x);
        m.set_cancel_flag(Arc::new(AtomicBool::new(true)));

        let err = m.solve().unwrap_err();
        assert!(
            matches!(err, ModelError::Timeout),
            "expected Timeout from a preset cancel_flag, got {:?}",
            err
        );
    }

    /// MIQP counterpart of `test_set_presolve_false_reaches_qp_solve_path`
    /// (`mod tests`): same n-2-fixed-variables-plus-tiny-QP construction,
    /// with `x` made an integer variable to route through
    /// `solve_mip_internal`'s MIQP branch (`otspot_core::mip::solve_miqp`)
    /// instead of the pure-QP path. Independent oracle: same problem as the
    /// QP version but with `x` integer -- the unconstrained-QP optimum
    /// (x,y)=(2,2) (see that test's derivation) is already integral in x,
    /// so the MIQP optimum matches the QP relaxation's: -16.0.
    ///
    /// Unlike MILP (`MilpProblem::skip_node_presolve()` is unconditionally
    /// `true` -- node presolve is always forced off during B&B, since
    /// re-running it per node would drop the warm-start basis), `MiqpProblem`
    /// does not override `skip_node_presolve` (MIQP's IPM per-node solve
    /// relies on presolve's Ruiz scaling), so `opts.presolve` is honored at
    /// every B&B node -- `solve_mip_internal`'s MIQP branch silently
    /// ignoring `self.presolve` (Codex PR #31 review, item 1) was real.
    ///
    /// Wall-clock *ratio*, not an absolute timeout -- see the QP version of
    /// this test for why an absolute-timeout design is machine-speed-
    /// dependent and was found flaky on a slower/loaded host. Same fix:
    /// solve both regimes to completion and compare wall time as a ratio.
    ///
    /// Measured ratio (`off / on`): 7.9x (dev-writing machine); `> 2.5x`
    /// (same threshold as the QP version) sits comfortably below that.
    ///
    /// Sentinel: reverting the MIQP branch's `opts.presolve` wiring (folding
    /// it back into the MILP-only `else` branch) makes `presolve=false` run
    /// in the same time as `presolve=on` (ratio ~1x) -- fails the assertion.
    #[test]
    fn test_set_presolve_false_reaches_miqp_solve_path() {
        let n = 16000usize;
        let build = |presolve: bool| -> Model {
            let mut m = Model::new("miqp_presolve_wiring");
            m.set_presolve(presolve);
            for i in 0..(n - 2) {
                m.add_var(&format!("fixed{i}"), 5.0, 5.0);
            }
            let x = m.add_int_var("x", 0.0, 10.0);
            let y = m.add_var("y", 0.0, 10.0);
            m.add_constraint((x + y).leq(4.0));
            m.minimize(x.pow2() + y.pow2() - 6.0 * x - 6.0 * y);
            m
        };

        let mut model_on = build(true);
        let t0 = std::time::Instant::now();
        let r_on = model_on.solve().unwrap();
        let on_elapsed = t0.elapsed();
        assert_eq!(r_on.status, SolveStatus::Optimal);
        assert!(
            (r_on.objective_value - (-16.0)).abs() < 1e-3,
            "presolve=on objective: expected -16.0, got {}",
            r_on.objective_value
        );

        let mut model_off = build(false);
        let t1 = std::time::Instant::now();
        let r_off = model_off.solve().unwrap();
        let off_elapsed = t1.elapsed();
        assert_eq!(r_off.status, SolveStatus::Optimal);
        assert!(
            (r_off.objective_value - (-16.0)).abs() < 1e-3,
            "presolve=off objective: expected -16.0, got {}",
            r_off.objective_value
        );

        let ratio = off_elapsed.as_secs_f64() / on_elapsed.as_secs_f64();
        assert!(
            ratio > 2.5,
            "presolve=off/on wall-time ratio was {ratio:.2}x (on={on_elapsed:?}, \
             off={off_elapsed:?}) -- expected off to be markedly slower than on \
             if set_presolve(false) actually reaches the MIQP B&B (measured \
             ~7.9x on the dev-writing machine); got a ratio too close to 1x, \
             consistent with presolve running regardless of the setting"
        );
    }

    #[test]
    fn model_binary_knapsack() {
        let mut m = Model::new("knapsack");
        let a = m.add_binary_var("a");
        let b = m.add_binary_var("b");
        let c = m.add_binary_var("c");
        let d = m.add_binary_var("d");
        m.add_constraint((5.0 * a + 7.0 * b + 4.0 * c + 3.0 * d).leq(14.0));
        m.maximize(8.0 * a + 11.0 * b + 6.0 * c + 4.0 * d);
        let r = m.solve().unwrap();
        assert!((r.objective() - 21.0).abs() < EPS, "obj={}", r.objective());
        assert_eq!(
            (r[a].round(), r[b].round(), r[c].round(), r[d].round()),
            (0.0, 1.0, 1.0, 1.0)
        );
    }

    #[test]
    fn model_integer_infeasible_errors() {
        let mut m = Model::new("infeasible");
        let x = m.add_int_var("x", 0.0, 10.0);
        m.add_constraint((1.0 * x).geq(1.2));
        m.add_constraint((1.0 * x).leq(1.8));
        m.minimize(x);
        let err = m.solve().unwrap_err();
        assert!(
            matches!(err, ModelError::SolveError(SolveError::Infeasible)),
            "got {err:?}"
        );
    }

    #[test]
    fn model_integer_unbounded_errors() {
        let mut m = Model::new("unbounded");
        let x = m.add_int_var("x", 0.0, f64::INFINITY);
        m.maximize(x);
        let err = m.solve().unwrap_err();
        assert!(
            matches!(err, ModelError::SolveError(SolveError::Unbounded)),
            "got {err:?}"
        );
    }

    #[test]
    fn model_convex_miqp_branches_to_integer_optimum() {
        // min x^2 - 5x, x integer in [0,5].
        // Continuous min at x=2.5 (fractional → branch); integer optima x=2 or x=3, obj = -6.
        let mut m = Model::new("convex_miqp");
        let x = m.add_int_var("x", 0.0, 5.0);
        m.minimize(x * x + (-5.0) * x);
        let r = m.solve().unwrap();
        assert!(
            (r.objective() - (-6.0)).abs() < EPS,
            "obj={}",
            r.objective()
        );
        let xr = r[x].round();
        assert!(xr == 2.0 || xr == 3.0, "x must be 2 or 3, got {}", r[x]);
        assert!((r[x] - xr).abs() < EPS, "x must be integral: {}", r[x]);
    }

    #[test]
    fn model_nonconvex_miqp_errors() {
        // indefinite Q (negative curvature) → must return ModelError::NonConvex, not silent wrong.
        let cases: &[(&str, &[f64], &[f64])] = &[
            ("single neg", &[-2.0], &[1.0]),
            ("neg-pos-2var", &[-3.0, 2.0], &[0.0, 1.0]),
        ];
        for &(name, q_diag, c_vec) in cases {
            let n = q_diag.len();
            let mut m = Model::new(name);
            let vars: Vec<_> = (0..n)
                .map(|i| m.add_int_var(&format!("x{i}"), 0.0, 5.0))
                .collect();
            // Build objective: sum (d_i/2)*x_i^2 + c_i*x_i via DSL
            let obj = vars.iter().zip(q_diag).zip(c_vec).fold(
                crate::quad_expr::QuadExpr::from(0.0_f64),
                |acc, ((&v, &d), &c)| acc + (d / 2.0) * (v * v) + c * v,
            );
            m.minimize(obj);
            let err = m.solve().unwrap_err();
            assert!(
                matches!(err, ModelError::NonConvex(_)),
                "[{name}] expected ModelError::NonConvex, got {err:?}"
            );
        }
    }

    #[test]
    fn model_mixed_integer_continuous() {
        // x integer in [0,5], y continuous in [0,5], x + y <= 3.5.
        // max(x + y) → Optimum: x=3 (integer), y=0.5 → obj 3.5.
        let mut m = Model::new("mixed");
        let x = m.add_int_var("x", 0.0, 5.0);
        let y = m.add_var("y", 0.0, 5.0);
        m.add_constraint((x + y).leq(3.5));
        m.maximize(x + y);
        let r = m.solve().unwrap();
        assert!((r.objective() - 3.5).abs() < EPS, "obj={}", r.objective());
        assert!(
            (r[x].round() - r[x]).abs() < EPS,
            "x must be integral, x={}",
            r[x]
        );
    }

    // --- 目的関数定数 fold テスト ---

    // ① 線形 minimize: 定数 +3 が obj_value に含まれること
    #[test]
    fn test_linear_objective_constant_included() {
        // min 2x + 3.0  s.t. x ≥ 1  →  x* = 1, obj* = 2*1 + 3 = 5
        let mut model = Model::new("lin_const");
        let x = model.add_var("x", 1.0, f64::INFINITY);
        model.minimize(2.0 * x + 3.0);
        let result = model.solve().unwrap();
        assert!(
            (result[x] - 1.0).abs() < EPS,
            "x* should be 1, got {}",
            result[x]
        );
        assert!(
            (result.objective_value - 5.0).abs() < EPS,
            "obj* should be 5 (includes constant +3), got {}",
            result.objective_value
        );
    }

    // ② 二次 minimize: min (x-2)² = x²-4x+4, x≥0  →  x*=2, obj*=0
    #[test]
    fn test_quad_objective_constant_included() {
        // minimize(x*x - 4.0*x + 4.0)  s.t. x ≥ 0
        // x* = 2, obj* = 4 - 8 + 4 = 0
        let mut model = Model::new("quad_const");
        let x = model.add_var("x", 0.0, f64::INFINITY);
        model.minimize(x * x + (-4.0) * x + 4.0);
        let result = model.solve().unwrap();
        assert!(
            (result[x] - 2.0).abs() < 1e-4,
            "quad_const: x* should be 2, got {}",
            result[x]
        );
        assert!(
            result.objective_value.abs() < 1e-4,
            "quad_const: obj* should be 0 (constant +4 included), got {}",
            result.objective_value
        );
    }

    // ③ maximize の定数符号: max(-x + 5.0) s.t. x≥0 → x*=0, obj*=5
    #[test]
    fn test_maximize_objective_constant_sign() {
        // max -x + 5.0  s.t. x ≥ 0  →  x* = 0, obj* = 0 + 5 = 5
        let mut model = Model::new("max_const");
        let x = model.add_var("x", 0.0, 10.0);
        model.maximize((-1.0) * x + 5.0);
        let result = model.solve().unwrap();
        assert!(
            (result[x]).abs() < EPS,
            "max_const: x* should be 0, got {}",
            result[x]
        );
        assert!(
            (result.objective_value - 5.0).abs() < EPS,
            "max_const: obj* should be 5 (constant not negated for max), got {}",
            result.objective_value
        );
    }

    // ④ set_obj_offset と DSL 定数の併用: 二重加算しないこと
    #[test]
    fn test_obj_offset_and_dsl_constant_no_double_count() {
        // min x + 3.0  s.t. x ≥ 1, with set_obj_offset(10.0)
        // obj* = 1 + 3 + 10 = 14
        let mut model = Model::new("offset_plus_const");
        let x = model.add_var("x", 1.0, f64::INFINITY);
        model.minimize(1.0 * x + 3.0);
        model.set_obj_offset(10.0);
        let result = model.solve().unwrap();
        assert!(
            (result.objective_value - 14.0).abs() < EPS,
            "offset+const: obj* should be 14 (1+3+10), got {}",
            result.objective_value
        );
    }

    // ⑤ 再 minimize でリセット: 定数が二重加算されないこと
    #[test]
    fn test_reminimize_constant_not_double_counted() {
        // First minimize(x + 3.0), then minimize(x + 7.0): only the last constant counts.
        let mut model = Model::new("reminimize");
        let x = model.add_var("x", 1.0, f64::INFINITY);
        model.minimize(1.0 * x + 3.0); // constant = 3.0
        model.minimize(1.0 * x + 7.0); // constant = 7.0 (replaces 3.0)
        let result = model.solve().unwrap();
        assert!(
            (result.objective_value - 8.0).abs() < EPS,
            "re-minimize: obj* should be 8 (1+7, not 1+3+7=11), got {}",
            result.objective_value
        );
    }

    // ---------------------------------------------------------------------------
    // State-machine tests for P2-a / P2-b objective-setter transitions.
    // ---------------------------------------------------------------------------

    // P2-a: NaN quad (invalid DSL) → pure-linear must clear the stale error.
    #[test]
    fn test_p2a_nan_dsl_quad_then_linear_is_optimal() {
        // minimize(NaN * x*x) sets quad_dsl_error.
        // A subsequent minimize(x) clears it (at the start of apply_objective) → solve succeeds.
        let mut model = Model::new("p2a_nan_then_linear");
        let x = model.add_var("x", 1.0, f64::INFINITY);
        model.minimize(f64::NAN * (x * x)); // invalid DSL quad → error recorded
        model.minimize(1.0 * x); // pure-linear replaces objective
        let result = model.solve();
        assert!(
            result.is_ok(),
            "P2-a: should be Optimal after linear replaces NaN quad, got {result:?}"
        );
        let r = result.unwrap();
        assert!(
            (r[x] - 1.0).abs() < EPS,
            "P2-a: x* should be 1, got {}",
            r[x]
        );
    }

    // P2-a (reverse): valid quad → then invalid (NaN) quad → solve must error.
    #[test]
    fn test_p2a_valid_quad_then_nan_errors() {
        let mut model = Model::new("p2a_valid_then_nan");
        let x = model.add_var("x", 0.0, f64::INFINITY);
        model.minimize(x * x + (-2.0) * x); // valid DSL quad
        model.minimize(f64::NAN * (x * x)); // invalid DSL quad → should error
        let result = model.solve();
        assert!(
            matches!(result, Err(ModelError::InvalidInput(_))),
            "P2-a: NaN quad must yield InvalidInput, got {result:?}"
        );
    }

    // P2-a: maximize with stale DSL error must also clear on replacement.
    #[test]
    fn test_p2a_nan_dsl_then_maximize_linear_is_optimal() {
        let mut model = Model::new("p2a_nan_then_max");
        let x = model.add_var("x", 0.0, 5.0);
        model.minimize(f64::NAN * (x * x)); // stale error
        model.maximize(1.0 * x); // pure-linear maximize replaces
        let result = model.solve();
        assert!(
            result.is_ok(),
            "P2-a: maximize should succeed after NaN DSL cleared, got {result:?}"
        );
        let r = result.unwrap();
        assert!(
            (r[x] - 5.0).abs() < EPS,
            "P2-a: maximize x → x*=5, got {}",
            r[x]
        );
    }

    // State-machine: DSL transition table (DSL paths only × invariants).
    // Each row: transition sequence → expected (has_error, via_dsl, has_q).
    #[test]
    fn test_quad_state_invariants_transition_table() {
        // Helper: build a 1-var model with x in [0,∞) and return (model, x).
        fn mk() -> (Model, crate::variable::Variable) {
            let mut m = Model::new("t");
            let x = m.add_var("x", 0.0, f64::INFINITY);
            (m, x)
        }

        // After DSL success: no error, via_dsl=true, has_q=true.
        {
            let (mut m, x) = mk();
            m.minimize(x * x);
            assert!(!m.has_quad_dsl_error(), "DSL ok: no error");
            assert!(m.is_quad_via_dsl(), "DSL ok: via_dsl=true");
            assert!(m.has_quadratic_objective(), "DSL ok: has_q=true");
        }

        // After DSL fail (NaN): error=true, via_dsl=false, has_q=false.
        {
            let (mut m, x) = mk();
            m.minimize(f64::NAN * (x * x));
            assert!(m.has_quad_dsl_error(), "DSL fail: error recorded");
            assert!(!m.is_quad_via_dsl(), "DSL fail: via_dsl=false");
            assert!(!m.has_quadratic_objective(), "DSL fail: has_q=false");
        }

        // DSL success → DSL fail: error=true, via_dsl=false, has_q=false.
        {
            let (mut m, x) = mk();
            m.minimize(x * x);
            m.minimize(f64::NAN * (x * x));
            assert!(m.has_quad_dsl_error(), "ok→fail: error recorded");
            assert!(!m.is_quad_via_dsl(), "ok→fail: via_dsl=false");
            assert!(!m.has_quadratic_objective(), "ok→fail: has_q=false");
        }

        // DSL success → linear minimize: error=false, via_dsl=false, has_q=false.
        {
            let (mut m, x) = mk();
            m.minimize(x * x);
            m.minimize(1.0 * x);
            assert!(!m.has_quad_dsl_error(), "dsl→linear: no error");
            assert!(!m.is_quad_via_dsl(), "dsl→linear: via_dsl=false");
            assert!(!m.has_quadratic_objective(), "dsl→linear: DSL Q cleared");
        }
    }

    // solve() result after each DSL transition (not just state — actual Optimal/Error).
    #[test]
    fn test_quad_state_solve_outcome_table() {
        let cases: &[(&str, bool)] = &[
            // (description, expect_ok)
            // DSL NaN then linear → Optimal (P2-a regression)
            ("nan_then_linear", true),
            // DSL NaN alone → error
            ("nan_alone", false),
            // DSL ok then NaN → error (P2-a reverse)
            ("ok_then_nan", false),
            // P2-i: DSL NaN then valid DSL quad → Optimal (stale error must not block)
            ("nan_then_valid_quad", true),
            // P2-i: DSL NaN × 2 then valid DSL quad → Optimal
            ("nan_nan_then_valid_quad", true),
        ];

        for &(name, expect_ok) in cases {
            let mut m = Model::new(name);
            let x = m.add_var("x", 0.0, f64::INFINITY);

            match name {
                "nan_then_linear" => {
                    m.minimize(f64::NAN * (x * x) + x);
                    m.minimize(1.0 * x);
                }
                "nan_alone" => {
                    m.minimize(f64::NAN * (x * x) + x);
                }
                "ok_then_nan" => {
                    m.minimize(x * x + (-4.0) * x);
                    m.minimize(f64::NAN * (x * x) + x);
                }
                "nan_then_valid_quad" => {
                    m.minimize(f64::NAN * (x * x));
                    m.minimize(x * x + (-4.0) * x);
                }
                "nan_nan_then_valid_quad" => {
                    m.minimize(f64::NAN * (x * x));
                    m.minimize(f64::NAN * (x * x));
                    m.minimize(x * x + (-4.0) * x);
                }
                _ => unreachable!(),
            }

            let result = m.solve();
            if expect_ok {
                assert!(
                    result.is_ok(),
                    "case '{name}': expected Optimal, got {result:?}"
                );
            } else {
                assert!(
                    matches!(result, Err(ModelError::InvalidInput(_))),
                    "case '{name}': expected InvalidInput, got {result:?}"
                );
            }
        }
    }

    // ---------------------------------------------------------------------------
    // P2-f: linear part of QuadExpr must also reject foreign-model variables
    // ---------------------------------------------------------------------------

    // Mixed: quad from m1 + linear from m2 → InvalidInput.
    #[test]
    fn test_p2f_mixed_quad_local_linear_foreign_rejected() {
        let mut m1 = Model::new("m1");
        let x1 = m1.add_var("x", 0.0, f64::INFINITY);

        let mut m2 = Model::new("m2");
        let y2 = m2.add_var("y", 0.0, f64::INFINITY);

        // x1 is local (quad ok), y2 is foreign (linear must be rejected).
        m1.minimize(x1 * x1 + y2);
        let result = m1.solve();
        assert!(
            matches!(result, Err(ModelError::InvalidInput(_))),
            "P2-f mixed: foreign linear term must give InvalidInput, got {result:?}"
        );
    }

    // Pure-linear path with a foreign variable → must also reject (not drop).
    #[test]
    fn test_p2f_pure_linear_foreign_rejected() {
        let mut m1 = Model::new("m1");
        let _x1 = m1.add_var("x", 0.0, f64::INFINITY);

        let mut m2 = Model::new("m2");
        let y2 = m2.add_var("y", 0.0, f64::INFINITY);

        // minimize(y2) on m1 — y2 is foreign, must not silently drop.
        m1.minimize(1.0 * y2);
        let result = m1.solve();
        assert!(
            matches!(result, Err(ModelError::InvalidInput(_))),
            "P2-f pure-linear: foreign variable must give InvalidInput (not silent drop), got {result:?}"
        );
    }

    // Sanity: mixed with all-local variables must succeed (no false positive).
    #[test]
    fn test_p2f_mixed_all_local_accepted() {
        let mut m = Model::new("m");
        let x = m.add_var("x", 0.0, f64::INFINITY);
        // min x^2 - 4x, x >= 0 → x*=2, obj=-4
        m.minimize(x * x + (-4.0) * x);
        let result = m.solve().unwrap();
        assert!(
            (result[x] - 2.0).abs() < EPS,
            "P2-f no false positive: x*=2, got {}",
            result[x]
        );
    }

    // Cross-term (from m1+m2) + additional linear foreign: both caught.
    #[test]
    fn test_p2f_cross_term_plus_linear_foreign() {
        let mut m1 = Model::new("m1");
        let x1 = m1.add_var("x", 0.0, f64::INFINITY);

        let mut m2 = Model::new("m2");
        let y2 = m2.add_var("y", 0.0, f64::INFINITY);

        // x1 * y2 is a cross-model quad; y2 also appears linear.
        // Both are foreign from m1's perspective.
        m1.minimize(x1 * y2 + 2.0 * y2);
        let result = m1.solve();
        assert!(
            matches!(result, Err(ModelError::InvalidInput(_))),
            "P2-f cross+linear: must give InvalidInput, got {result:?}"
        );
    }

    // maximize path: foreign linear variable also rejected via maximize.
    #[test]
    fn test_p2f_foreign_linear_maximize_rejected() {
        let mut m1 = Model::new("m1");
        let _x1 = m1.add_var("x", 0.0, 5.0);

        let mut m2 = Model::new("m2");
        let y2 = m2.add_var("y", 0.0, 5.0);

        m1.maximize(1.0 * y2);
        let result = m1.solve();
        assert!(
            matches!(result, Err(ModelError::InvalidInput(_))),
            "P2-f maximize foreign linear: must give InvalidInput, got {result:?}"
        );
    }

    // ---------------------------------------------------------------------------
    // P2-h: validate_objective rejects non-finite coefficients and constants
    // ---------------------------------------------------------------------------

    // Non-finite linear coefficient (NaN).
    #[test]
    fn test_p2h_nan_linear_coef_rejected_at_solve() {
        let mut m = Model::new("p2h_nan_coef");
        let x = m.add_var("x", 0.0, f64::INFINITY);
        m.minimize(f64::NAN * x);
        let err = m.solve().unwrap_err();
        assert!(
            matches!(err, ModelError::InvalidInput(_)),
            "P2-h: NaN linear coefficient must give InvalidInput, got {err:?}"
        );
    }

    // Non-finite linear coefficient (Inf).
    #[test]
    fn test_p2h_inf_linear_coef_rejected_at_solve() {
        let mut m = Model::new("p2h_inf_coef");
        let x = m.add_var("x", 0.0, f64::INFINITY);
        m.minimize(f64::INFINITY * x);
        let err = m.solve().unwrap_err();
        assert!(
            matches!(err, ModelError::InvalidInput(_)),
            "P2-h: Inf linear coefficient must give InvalidInput, got {err:?}"
        );
    }

    // Non-finite constant term (NaN via Expression add).
    #[test]
    fn test_p2h_nan_constant_rejected_at_solve() {
        let mut m = Model::new("p2h_nan_const");
        let x = m.add_var("x", 0.0, f64::INFINITY);
        m.minimize(1.0 * x + f64::NAN);
        let err = m.solve().unwrap_err();
        assert!(
            matches!(err, ModelError::InvalidInput(_)),
            "P2-h: NaN constant term must give InvalidInput, got {err:?}"
        );
    }

    // Non-finite constant term (Inf via Expression add).
    #[test]
    fn test_p2h_inf_constant_rejected_at_solve() {
        let mut m = Model::new("p2h_inf_const");
        let x = m.add_var("x", 0.0, f64::INFINITY);
        m.minimize(1.0 * x + f64::INFINITY);
        let err = m.solve().unwrap_err();
        assert!(
            matches!(err, ModelError::InvalidInput(_)),
            "P2-h: Inf constant term must give InvalidInput, got {err:?}"
        );
    }

    // Q-diagonal overflow → Inf stored in CscMatrix → validate_objective 287-293.
    // f64::MAX is finite so quad_to_csc's is_finite() check passes, but 2*MAX
    // overflows to INFINITY in the stored Q.  validate_objective must reject this.
    #[test]
    fn test_p2h_inf_q_coef_via_diagonal_overflow_rejected_at_solve() {
        let mut m = Model::new("p2h_inf_q_diagonal");
        let x = m.add_var("x", 0.0, f64::INFINITY);
        // f64::MAX is finite → quad_to_csc passes the is_finite check, but
        // stores 2.0 * f64::MAX = INFINITY in the diagonal Q entry.
        // validate_objective (lines 287-293) must catch this.
        m.minimize(f64::MAX * (x * x));
        let err = m.solve().unwrap_err();
        assert!(
            matches!(err, ModelError::InvalidInput(_)),
            "P2-h: Inf Q diagonal (2*MAX overflow) must give InvalidInput, got {err:?}"
        );
    }

    // DSL non-finite Q coefficient (NaN): caught by quad_to_csc → fail_dsl_quad
    // → quad_dsl_error fires at line 261, not 287-293. Still InvalidInput.
    #[test]
    fn test_p2h_nan_q_coef_dsl_rejected_at_solve() {
        let mut m = Model::new("p2h_nan_q_dsl");
        let x = m.add_var("x", 0.0, f64::INFINITY);
        // NaN coefficient is caught earlier (quad_to_csc), but the observable
        // result is still InvalidInput at solve time.
        m.minimize(f64::NAN * (x * x));
        let err = m.solve().unwrap_err();
        assert!(
            matches!(err, ModelError::InvalidInput(_)),
            "P2-h: NaN DSL Q coefficient must give InvalidInput, got {err:?}"
        );
    }

    // ---------------------------------------------------------------------------
    // P2-i: stale quad_dsl_error must not block a subsequent valid DSL quad
    // ---------------------------------------------------------------------------

    // Core repro: minimize(NaN*x*x) then minimize(x*x) then solve() → Optimal.
    #[test]
    fn test_p2i_nan_quad_replaced_by_valid_quad_is_optimal() {
        let mut model = Model::new("p2i_nan_then_valid");
        let x = model.add_var("x", 0.0, f64::INFINITY);
        model.minimize(f64::NAN * (x * x)); // DSL fail: quad_dsl_error set
        assert!(
            model.has_quad_dsl_error(),
            "P2-i setup: error must be recorded"
        );

        model.minimize(x * x + (-4.0) * x); // new minimize: clears quad_dsl_error, installs valid Q
        assert!(
            !model.has_quad_dsl_error(),
            "P2-i: valid minimize must clear quad_dsl_error"
        );
        assert!(
            model.has_quadratic_objective(),
            "P2-i: valid Q must be installed"
        );

        // min x² - 4x, x≥0 → x*=2, obj*=-4
        let result = model.solve();
        assert!(
            result.is_ok(),
            "P2-i: valid quad after NaN must be Optimal, got {result:?}"
        );
        let r = result.unwrap();
        assert!((r[x] - 2.0).abs() < EPS, "P2-i: x*=2, got {}", r[x]);
        assert!(
            (r.objective_value - (-4.0)).abs() < EPS,
            "P2-i: obj*=-4, got {}",
            r.objective_value
        );
    }

    // NaN quad alone still gives InvalidInput (regression guard).
    #[test]
    fn test_p2i_nan_quad_alone_is_invalid() {
        let mut model = Model::new("p2i_nan_alone");
        let x = model.add_var("x", 0.0, f64::INFINITY);
        model.minimize(f64::NAN * (x * x));
        let result = model.solve();
        assert!(
            matches!(result, Err(ModelError::InvalidInput(_))),
            "P2-i: NaN quad alone must give InvalidInput, got {result:?}"
        );
    }

    // Table: all setter orderings with ultimate valid/invalid state.
    #[test]
    fn test_p2i_setter_ordering_table() {
        // Each entry: (label, setup closure, expect_optimal)
        type Setup = fn(&mut Model, crate::variable::Variable);
        let cases: &[(&str, Setup, bool)] = &[
            // NaN → valid quad → Optimal (P2-i core)
            (
                "nan→valid_quad",
                |m, x| {
                    m.minimize(f64::NAN * (x * x));
                    m.minimize(x * x + (-4.0) * x);
                },
                true,
            ),
            // NaN → NaN → valid quad → Optimal
            (
                "nan→nan→valid_quad",
                |m, x| {
                    m.minimize(f64::NAN * (x * x));
                    m.minimize(f64::NAN * (x * x));
                    m.minimize(x * x + (-4.0) * x);
                },
                true,
            ),
            // valid quad → NaN → InvalidInput
            (
                "valid→nan",
                |m, x| {
                    m.minimize(x * x + (-4.0) * x);
                    m.minimize(f64::NAN * (x * x));
                },
                false,
            ),
            // NaN → linear → Optimal (P2-a, must still pass)
            (
                "nan→linear",
                |m, x| {
                    m.minimize(f64::NAN * (x * x));
                    m.minimize(1.0 * x); // minimize x, x≥0 → x*=0
                },
                true,
            ),
            // NaN → valid quad → NaN → InvalidInput
            (
                "nan→valid→nan",
                |m, x| {
                    m.minimize(f64::NAN * (x * x));
                    m.minimize(x * x + (-4.0) * x);
                    m.minimize(f64::NAN * (x * x));
                },
                false,
            ),
        ];

        for &(label, setup, expect_optimal) in cases {
            let mut m = Model::new(label);
            let x = m.add_var("x", 0.0, f64::INFINITY);
            setup(&mut m, x);
            let result = m.solve();
            if expect_optimal {
                assert!(
                    result.is_ok(),
                    "P2-i [{label}]: expected Optimal, got {result:?}"
                );
            } else {
                assert!(
                    matches!(result, Err(ModelError::InvalidInput(_))),
                    "P2-i [{label}]: expected InvalidInput, got {result:?}"
                );
            }
        }
    }

    /// Sentinel: set_obj_offset with NaN/Inf must cause solve() to return InvalidInput.
    /// Removing the obj_offset check from validate_objective → Ok instead of Err → assertion fails.
    #[test]
    fn test_sentinel_obj_offset_non_finite_rejected() {
        for &(label, bad_offset) in &[
            ("nan_offset", f64::NAN),
            ("inf_offset", f64::INFINITY),
            ("neg_inf_offset", f64::NEG_INFINITY),
        ] {
            let mut m = Model::new(label);
            let x = m.add_var("x", 0.0, f64::INFINITY);
            m.minimize(x);
            m.set_obj_offset(bad_offset);
            assert!(
                matches!(m.solve(), Err(ModelError::InvalidInput(_))),
                "[{label}]: non-finite obj_offset must be rejected at solve, got Ok"
            );
        }
    }
}

#[cfg(test)]
mod conic_dsl_tests {
    use super::*;
    use crate::constraint;

    #[test]
    fn mixed_cones_use_original_matrix_coefficients() {
        let mut m = Model::new("product");
        let x = m.add_var("x", 0., 10.);
        let t = m.add_var("t", 0., 10.);
        m.add_exp_cone(1.into(), 1.into(), x.into());
        m.add_psd(2, vec![t.into(), 2.into(), 1.into()]);
        m.add_soc_le(vec![1.into()], x.into());
        m.minimize(x + t);
        let result = m.solve().unwrap();
        assert_eq!(result.status, SolveStatus::Optimal);
        assert!((result.objective_value - std::f64::consts::E - 4.).abs() < 1e-5);
    }

    #[test]
    fn invalid_psd_dimensions_and_foreign_terms_fail() {
        let mut m = Model::new("bad dimension");
        let t = m.add_var("t", 0., 1.);
        m.add_psd(2, vec![t.into()]);
        m.minimize(1. * t);
        assert!(matches!(m.solve(), Err(ModelError::InvalidInput(_))));
        let mut other = Model::new("foreign");
        let x = other.add_var("x", 0., 1.);
        other.add_exp_cone(t.into(), 1.into(), x.into());
        other.minimize(1. * x);
        assert!(matches!(other.solve(), Err(ModelError::InvalidInput(_))));
    }

    #[test]
    fn clamped_model_uses_the_budget_for_spatial_search() {
        let mut m = Model::new("clamped");
        let x = m.add_var("x", -1., 1.);
        m.add_qc_le(-1e-10 * (x * x), 1.);
        m.minimize(1. * x);
        // Six units suffice for spatial search alone. The row is inactive.
        let parent =
            otspot_core::SolveContext::root(otspot_core::ScopeBudget::new().with_work_limit(6));
        m.conic_parent = Some(parent);
        let r = m.solve().unwrap();
        assert_eq!(r.status, SolveStatus::Optimal);
        assert_eq!(r.stats.route, SolveRoute::ConicQcqpNonconvex);
        assert!((r[x] + 1.).abs() < 1e-6);
        assert!((r.objective_value + 1.).abs() < 1e-6);
    }

    #[test]
    fn qcqp_disk_constraint_routes_to_conic_solver() {
        let mut m = Model::new("qcqp-disk");
        let x = m.add_var("x", 0.0, f64::INFINITY);
        let y = m.add_var("y", 0.0, f64::INFINITY);
        m.add_qc_le(x * x + y * y, 1.0);
        m.maximize(x + y);
        let res = m.solve().unwrap();
        assert_eq!(res.status, SolveStatus::Optimal);
        assert!((res.objective_value - 2.0_f64.sqrt()).abs() < 1e-4);
        assert!((res[x] - 1.0 / 2.0_f64.sqrt()).abs() < 1e-4);
        assert!((res[y] - 1.0 / 2.0_f64.sqrt()).abs() < 1e-4);
    }

    /// A fixed variable (`lb == ub`) in a QCQP model bridges to a single
    /// equality row -- the structurally correct encoding, matching the
    /// sibling `qp_problem_to_conic` (PR #25 review INLINE-B). The old
    /// two-inequality encoding (`x <= 2` and `-x <= -2` simultaneously
    /// binding) is degenerate in principle, but the conic IPM solves it fine
    /// here, so this end-to-end test does NOT fail on revert -- it is a
    /// correctness companion, not the INLINE-B sentinel. The row-encoding
    /// change itself is sentineled at the unit level by
    /// `bounds_to_rows_matches_hand_computed_unit_rows` (fails on revert);
    /// this test only confirms the equality-encoded model still solves to the
    /// correct closed-form optimum.
    ///
    /// Independent oracle: `x` fixed at 2 forces `x^2 = 4`, so `x^2 + y^2 <=
    /// 8` becomes `y^2 <= 4`, i.e. `y <= 2` (`y >= 0` from its own bound);
    /// maximizing `y` peaks at the constraint boundary `y = 2`.
    #[test]
    fn fixed_var_qcqp_bridges_to_equality_row_not_infeasible_ineq_pair() {
        let mut m = Model::new("fixed-var-qcqp");
        let x = m.add_var("x", 2.0, 2.0);
        let y = m.add_var("y", 0.0, 10.0);
        m.add_qc_le(x * x + y * y, 8.0);
        m.maximize(1.0 * y);
        let res = m.solve().unwrap();
        assert_eq!(res.status, SolveStatus::Optimal, "{:?}", res.status);
        assert!(
            (res.objective_value - 2.0).abs() < 1e-4,
            "obj={}",
            res.objective_value
        );
        assert!((res[x] - 2.0).abs() < 1e-4);
        assert!((res[y] - 2.0).abs() < 1e-3);
    }

    #[test]
    fn soc_norm_min_on_line() {
        // min t s.t. ||(x,y)|| <= t, x + y >= 2.  Optimum t=sqrt(2) at (1,1).
        let mut m = Model::new("soc-line");
        let x = m.add_var("x", f64::NEG_INFINITY, f64::INFINITY);
        let y = m.add_var("y", f64::NEG_INFINITY, f64::INFINITY);
        let t = m.add_var("t", 0.0, f64::INFINITY);
        m.add_constraint(constraint!((x + y) >= 2.0));
        m.add_soc_le(vec![1.0 * x, 1.0 * y], 1.0 * t);
        m.minimize(1.0 * t);
        let res = m.solve().unwrap();
        assert_eq!(res.status, SolveStatus::Optimal, "{:?}", res.status);
        assert!(
            (res.objective_value - 2.0_f64.sqrt()).abs() < 1e-4,
            "obj={}",
            res.objective_value
        );
        assert!((res[x] - 1.0).abs() < 1e-3 && (res[y] - 1.0).abs() < 1e-3);
    }

    #[test]
    fn soc_with_all_linear_constraint_kinds_and_finite_bounds() {
        // Same closed-form optimum as `soc_norm_min_on_line` (t=sqrt(2) at
        // (1,1)), but with an `Eq` row (x=y), a slack `Le` row, and finite
        // bounds on every variable added alongside the `Ge`/SOC rows — this
        // exercises `split_linear_rows`'s Le/Ge/Eq bucketing and
        // `bounds_to_rows` together with `append_soc` in one solve, not
        // just each in isolation.
        //
        // Independent oracle: `Eq` forces x=y; `Ge` (x+y>=2) then forces
        // x=y>=1; minimizing t=||(x,y)||=sqrt(2)*x is smallest at x=y=1
        // (the `Ge` row's boundary), giving t=sqrt(2). The `Le` row
        // (x-2y<=50) and all three bounds are slack there (1-2=-1<=50;
        // x,y=1 in [-100,100]; t=sqrt(2) in [0,100]).
        let mut m = Model::new("soc-all-linear-kinds");
        let x = m.add_var("x", -100.0, 100.0);
        let y = m.add_var("y", -100.0, 100.0);
        let t = m.add_var("t", 0.0, 100.0);
        m.add_constraint(constraint!((x - y) == 0.0));
        m.add_constraint(constraint!((x + y) >= 2.0));
        m.add_constraint(constraint!((x - 2.0 * y) <= 50.0));
        m.add_soc_le(vec![1.0 * x, 1.0 * y], 1.0 * t);
        m.minimize(1.0 * t);
        let res = m.solve().unwrap();
        assert_eq!(res.status, SolveStatus::Optimal, "{:?}", res.status);
        assert!(
            (res.objective_value - 2.0_f64.sqrt()).abs() < 1e-4,
            "obj={}",
            res.objective_value
        );
        assert!((res[x] - 1.0).abs() < 1e-3 && (res[y] - 1.0).abs() < 1e-3);
    }

    #[test]
    fn miqcp_disk_constraint_routes_to_conic_branch_and_bound() {
        let mut m = Model::new("miqcp-disk");
        let x = m.add_int_var("x", 0.0, 2.0);
        let y = m.add_int_var("y", 0.0, 2.0);
        m.add_qc_le(x * x + y * y, 2.5);
        m.maximize(x + y);
        let res = m.solve().unwrap();
        assert_eq!(res.status, SolveStatus::Optimal);
        assert!((res.objective_value - 2.0).abs() < 1e-6);
        assert!((res[x] - 1.0).abs() < 1e-6);
        assert!((res[y] - 1.0).abs() < 1e-6);
    }

    // set_timeout must reach the conic solve paths (ConicOptions::deadline +
    // BbOptions::deadline). A zero timeout expires before the first IPM
    // iteration / B&B node, so an unwired path would instead solve to
    // Optimal — each test fails if its deadline plumbing is dropped.

    #[test]
    fn conic_unrepresentable_timeout_is_not_an_unlimited_solve() {
        let mut m = Model::new("overflow-timeout");
        let x = m.add_var("x", 0., 2.);
        m.add_qc_le(x * x, 1.);
        m.maximize(1. * x);
        m.try_set_timeout(f64::MAX).unwrap();
        assert!(matches!(m.solve(), Err(ModelError::Timeout)));
    }

    #[test]
    fn miqcp_zero_timeout_returns_timeout_error() {
        let mut m = Model::new("miqcp-timeout");
        let x = m.add_int_var("x", 0.0, 2.0);
        let y = m.add_int_var("y", 0.0, 2.0);
        m.add_qc_le(x * x + y * y, 2.5);
        m.maximize(x + y);
        m.set_timeout(0.0);
        assert!(matches!(m.solve(), Err(ModelError::Timeout)));
    }

    #[test]
    fn misocp_zero_timeout_returns_timeout_error() {
        let mut m = Model::new("misocp-timeout");
        let x = m.add_int_var("x", 0.0, 2.0);
        let y = m.add_int_var("y", 0.0, 2.0);
        let t = m.add_var("t", 0.0, 10.0);
        m.add_soc_le(vec![1.0 * x, 1.0 * y], 1.0 * t);
        m.minimize(1.0 * t - x - y);
        m.set_timeout(0.0);
        assert!(matches!(m.solve(), Err(ModelError::Timeout)));
    }

    #[test]
    fn socp_zero_timeout_returns_timeout_error() {
        let mut m = Model::new("socp-timeout");
        let x = m.add_var("x", f64::NEG_INFINITY, f64::INFINITY);
        let y = m.add_var("y", f64::NEG_INFINITY, f64::INFINITY);
        let t = m.add_var("t", 0.0, f64::INFINITY);
        m.add_constraint(constraint!((x + y) >= 2.0));
        m.add_soc_le(vec![1.0 * x, 1.0 * y], 1.0 * t);
        m.minimize(1.0 * t);
        m.set_timeout(0.0);
        assert!(matches!(m.solve(), Err(ModelError::Timeout)));
    }
}

// Match the core QCQP route. Resource exhaustion ends the solve even when
// a clamped pivot would otherwise require the spatial solver.
fn use_convex_result(r: &otspot_core::conic::QcqpResult) -> Result<bool, ModelError> {
    if r.status == SolveStatus::ResourceExhausted {
        return Err(ModelError::SolveError(SolveError::ResourceExhausted));
    }
    if r.convexity_unproven {
        return Ok(false);
    }
    Ok(match r.status {
        SolveStatus::Optimal => r.objective.is_finite() && r.x.iter().all(|v| v.is_finite()),
        SolveStatus::Infeasible | SolveStatus::Unbounded | SolveStatus::Timeout => true,
        _ => false,
    })
}

fn socp_candidate(
    qp: &otspot_core::conic::QcqpProblem,
    r: &otspot_core::conic::ConicResult,
) -> Result<(Vec<f64>, f64), ModelError> {
    if let Some(err) = classify_status_error(r.status.clone()) {
        return Err(err);
    }
    let sol = truncate_conic_solution(&r.x, qp.n).to_vec();
    Ok((sol, qcqp_model_raw_objective(qp, &r.x)))
}

#[cfg(test)]
mod conic_resource_tests {
    use super::*;
    use otspot_core::conic::{self, ConicOptions, QcqpProblem, QcqpResult};
    use otspot_core::{ScopeBudget, SolveContext};

    #[test]
    fn exhausted_socp_skips_projection_and_objective() {
        let qp = QcqpProblem {
            n: 1,
            p0: None,
            q0: vec![1.],
            quad: vec![],
            g_lin: CscMatrix::from_triplets(&[0], &[0], &[-1.], 1, 1).unwrap(),
            h_lin: vec![-1.],
            a_eq: CscMatrix::new(0, 1),
            b_eq: vec![],
        };
        let (problem, _, _) = conic::to_conic(&qp).unwrap();
        let ctx = SolveContext::root(ScopeBudget::new().with_memory_limit_bytes(0));
        let r = conic::solve_socp_with_context(&problem, &ConicOptions::default(), &ctx);
        assert_eq!(r.status, SolveStatus::ResourceExhausted);
        assert!(r.x.is_empty());
        assert!(matches!(
            socp_candidate(&qp, &r),
            Err(ModelError::SolveError(SolveError::ResourceExhausted))
        ));
    }

    #[test]
    fn exhausted_qcqp_skips_spatial_fallback() {
        for convexity_unproven in [false, true] {
            let r = QcqpResult {
                status: SolveStatus::ResourceExhausted,
                objective: f64::INFINITY,
                x: vec![],
                iterations: 0,
                convexity_unproven,
            };
            assert!(matches!(
                use_convex_result(&r),
                Err(ModelError::SolveError(SolveError::ResourceExhausted))
            ));
        }
    }
}
