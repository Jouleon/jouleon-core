//! Parameter sweeps and bounded optimisation over caller-supplied objectives.
//!
//! Pure numerics, no physics: the caller passes an objective closure
//! `FnMut(&[f64]) -> Result<Evaluation>` that maps a parameter vector (in the parameters' own
//! SI units, e.g. Hz for f_sw, K/W for a heat-sink R_th, a count for turns) to objective and
//! constraint values. The closure usually runs a Jouleon model (losses, coupling, a transient);
//! this module only decides where to evaluate it.
//!
//! - [`grid_sweep`]: full grid over 1 to 3 axes ([`SweepAxis`], linear or log spacing, integer
//!   axes), all objective and constraint values per point; [`pareto_front`] /
//!   [`SweepResult::pareto_front`] give the non-dominated set of two objectives.
//! - [`minimize`]: bounded minimisation of one objective over up to 4 continuous parameters
//!   (golden section or Brent for one, Nelder–Mead with box bounds for 2–4) plus any number of
//!   integer parameters (part count, turns), which are enumerated.
//! - [`latin_hypercube`]: deterministic space-filling sample of the unit cube (start design of
//!   the surrogate models in `jouleon-surrogate`).
//!
//! Constraints are values g_i with g_i ≤ 0 meaning feasible (e.g. g = T_j − T_j,max in K,
//! g = B̂ − B_sat in T). [`ConstraintMode`] treats violations as hard rejects or as a
//! quadratic penalty. An objective that returns an error, a non-finite value or too few
//! objectives is recorded as a failed evaluation ([`EvaluationRecord::error`]) and the search
//! goes on; it never aborts the run.
//!
//! Both entry points take a progress observer like the circuit solvers
//! ([`Progress`](crate::circuit::Progress)): it is called after every evaluation with an
//! [`OptimizeProgress`], and [`Control::Stop`] ends the call with [`Error::Cancelled`]. All
//! algorithms are deterministic (fixed start simplex, fixed evaluation order, ties keep the
//! earliest point).

mod nelder_mead;
mod sampling;
mod scalar;
mod sweep;
#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};

pub use crate::circuit::Control;
pub use sampling::latin_hypercube;
pub use sweep::{
    grid_sweep, grid_sweep_values, pareto_front, Spacing, SweepAxis, SweepResult, MAX_SWEEP_POINTS,
};

use crate::{Error, Result};

/// Largest number of integer-parameter combinations [`minimize`] enumerates (count).
pub const MAX_ENUMERATION: usize = 100_000;

/// Largest number of continuous parameters [`minimize`] accepts (count).
pub const MAX_CONTINUOUS: usize = 4;

/// Result of one objective evaluation, returned by the caller's closure.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Evaluation {
    /// Objective values in the caller's units (e.g. total loss in W, a cost proxy in any unit).
    /// [`minimize`] minimises entry [`OptimizeOptions::objective`]; a sweep records all.
    /// Each value must be finite, otherwise the evaluation counts as failed.
    pub objectives: Vec<f64>,
    /// Constraint values g_i in the caller's units; g_i ≤ 0 is feasible (e.g. T_j − T_j,max
    /// in K). Each value must be finite. Empty means unconstrained.
    pub constraints: Vec<f64>,
}

impl Evaluation {
    /// Evaluation with one objective value (caller's unit) and no constraints.
    pub fn objective(value: f64) -> Self {
        Evaluation {
            objectives: vec![value],
            constraints: Vec::new(),
        }
    }

    /// True when every constraint value is ≤ 0.
    pub fn is_feasible(&self) -> bool {
        self.constraints.iter().all(|&g| g <= 0.0)
    }
}

/// One evaluated point, successful or failed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvaluationRecord {
    /// Parameter vector, in the parameters' units, in the order of the caller's parameter or
    /// axis list.
    pub x: Vec<f64>,
    /// The evaluation, `None` when it failed.
    pub evaluation: Option<Evaluation>,
    /// Why the evaluation failed (the objective's error or the rejected value), `None` on
    /// success.
    pub error: Option<String>,
    /// True when the evaluation succeeded and all constraints are ≤ 0.
    pub feasible: bool,
}

/// Kind of an optimisation parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ParameterKind {
    /// Real-valued in [lower, upper].
    #[default]
    Continuous,
    /// Integer-valued (part count, turns): every integer in [⌈lower⌉, ⌊upper⌋] is enumerated.
    Integer,
}

/// One bounded optimisation parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Parameter {
    /// Name for reports (e.g. "f_sw"); not used by the algorithms.
    pub name: String,
    /// Lower bound in the parameter's unit (finite, ≤ `upper`).
    pub lower: f64,
    /// Upper bound in the parameter's unit (finite, ≥ `lower`).
    pub upper: f64,
    /// Continuous or integer.
    pub kind: ParameterKind,
    /// Start value for Nelder–Mead in the parameter's unit (clamped into the bounds); `None`
    /// starts at the middle of the box. Ignored by golden section, Brent and enumeration.
    pub initial: Option<f64>,
}

impl Parameter {
    /// Continuous parameter on [lower, upper] (parameter's unit), no start value.
    pub fn continuous(name: &str, lower: f64, upper: f64) -> Self {
        Parameter {
            name: name.to_string(),
            lower,
            upper,
            kind: ParameterKind::Continuous,
            initial: None,
        }
    }

    /// Integer parameter on [lower, upper] (count).
    pub fn integer(name: &str, lower: i64, upper: i64) -> Self {
        Parameter {
            name: name.to_string(),
            lower: lower as f64,
            upper: upper as f64,
            kind: ParameterKind::Integer,
            initial: None,
        }
    }

    /// Checks finite bounds with `lower ≤ upper` (and at least one integer for an integer
    /// parameter) and a finite start value.
    pub fn validate(&self) -> Result<()> {
        let ok = self.lower.is_finite() && self.upper.is_finite() && self.lower <= self.upper;
        if !ok {
            return Err(Error::InvalidParameter(format!(
                "parameter '{}': bounds [{}, {}] must be finite with lower <= upper",
                self.name, self.lower, self.upper
            )));
        }
        if self.kind == ParameterKind::Integer && self.lower.ceil() > self.upper.floor() {
            return Err(Error::InvalidParameter(format!(
                "parameter '{}': no integer in [{}, {}]",
                self.name, self.lower, self.upper
            )));
        }
        if let Some(x0) = self.initial {
            if !x0.is_finite() {
                return Err(Error::InvalidParameter(format!(
                    "parameter '{}': initial = {x0} must be finite",
                    self.name
                )));
            }
        }
        Ok(())
    }
}

/// How [`minimize`] treats constraint violations (g_i > 0).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum ConstraintMode {
    /// Hard reject: an infeasible point is never the result (its merit is +∞).
    #[default]
    Reject,
    /// Quadratic exterior penalty: merit = f + weight · Σ max(0, g_i)² (Nocedal & Wright,
    /// Numerical Optimization, 2nd ed., eq. 17.2). `weight` in objective unit per
    /// (constraint unit)², finite and > 0. The result may be slightly infeasible; see
    /// [`OptimizeResult::feasible`].
    Penalty {
        /// Penalty weight, objective unit / (constraint unit)², > 0.
        weight: f64,
    },
}

/// One-dimensional method of [`minimize`] when exactly one parameter is continuous.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ScalarMethod {
    /// Golden-section search (Kiefer 1953; Press et al., Numerical Recipes 3rd ed., §10.2):
    /// robust, linear convergence with ratio 0.618 per evaluation.
    GoldenSection,
    /// Brent's method: golden section with parabolic interpolation (Brent, Algorithms for
    /// Minimization without Derivatives, 1973, ch. 5; Forsythe, Malcolm & Moler 1977 `fmin`).
    #[default]
    Brent,
}

/// Options of [`minimize`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizeOptions {
    /// Index into [`Evaluation::objectives`] that is minimised (default 0).
    pub objective: usize,
    /// Constraint handling (default [`ConstraintMode::Reject`]).
    pub constraint_mode: ConstraintMode,
    /// Method for one continuous parameter (default [`ScalarMethod::Brent`]).
    pub scalar_method: ScalarMethod,
    /// Position tolerance relative to each parameter's range (dimensionless, in (0, 0.1]):
    /// golden section and Brent stop when the bracket is below about 2·x_tol·(upper − lower),
    /// Nelder–Mead when all vertices lie within x_tol·(upper − lower) of the best one in every
    /// coordinate. Default 1e-10. The reachable accuracy is limited by the objective's own
    /// rounding noise (about √ε relative for a smooth minimum).
    pub x_tol: f64,
    /// Budget of objective evaluations over the whole call (count, ≥ 1, default 10 000). When
    /// it runs out, the best point so far is returned with `converged = false`.
    pub max_evaluations: usize,
}

impl Default for OptimizeOptions {
    fn default() -> Self {
        OptimizeOptions {
            objective: 0,
            constraint_mode: ConstraintMode::Reject,
            scalar_method: ScalarMethod::Brent,
            x_tol: 1e-10,
            max_evaluations: 10_000,
        }
    }
}

impl OptimizeOptions {
    /// Checks `x_tol` in (0, 0.1], `max_evaluations ≥ 1` and a finite positive penalty weight.
    pub fn validate(&self) -> Result<()> {
        if !(self.x_tol > 0.0 && self.x_tol <= 0.1) {
            return Err(Error::InvalidParameter(format!(
                "x_tol = {} must be in (0, 0.1]",
                self.x_tol
            )));
        }
        if self.max_evaluations == 0 {
            return Err(Error::InvalidParameter(
                "max_evaluations must be >= 1".into(),
            ));
        }
        if let ConstraintMode::Penalty { weight } = self.constraint_mode {
            if !(weight.is_finite() && weight > 0.0) {
                return Err(Error::InvalidParameter(format!(
                    "penalty weight = {weight} must be finite and > 0"
                )));
            }
        }
        Ok(())
    }
}

/// Progress of a sweep or optimisation, passed to the observer after every evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct OptimizeProgress {
    /// Evaluations done so far, including failed ones (count).
    pub evaluations: usize,
    /// Total evaluations of the call when known in advance (a sweep, or an optimisation that
    /// only enumerates), else `None` (count).
    pub total: Option<usize>,
    /// Failed evaluations so far (count).
    pub failed: usize,
    /// Best merit so far in the objective's unit (`minimize` only; `None` before the first
    /// usable point and in a sweep).
    pub best_merit: Option<f64>,
}

impl OptimizeProgress {
    /// Progress after `evaluations` evaluations (count) of `total` (count, `None` when not
    /// known), `failed` of them failed (count), with the best merit so far `best_merit` (the
    /// objective's unit). For callers outside the core that evaluate points themselves (the
    /// parallel sweeps of `jouleon-io`).
    pub fn new(
        evaluations: usize,
        total: Option<usize>,
        failed: usize,
        best_merit: Option<f64>,
    ) -> Self {
        OptimizeProgress {
            evaluations,
            total,
            failed,
            best_merit,
        }
    }
}

/// Result of [`minimize`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizeResult {
    /// Best parameter vector, in the parameters' units and order.
    pub x: Vec<f64>,
    /// The evaluation at `x`.
    pub evaluation: Evaluation,
    /// Merit at `x` in the objective's unit: the objective, plus the penalty in
    /// [`ConstraintMode::Penalty`].
    pub merit: f64,
    /// True when all constraints hold at `x` (always true with [`ConstraintMode::Reject`]).
    pub feasible: bool,
    /// True when every sub-search met its tolerance before the evaluation budget ran out.
    pub converged: bool,
    /// Number of evaluations (count), including failed ones.
    pub evaluations: usize,
    /// Number of failed evaluations (count).
    pub failed_evaluations: usize,
    /// Every evaluation in call order.
    pub history: Vec<EvaluationRecord>,
}

/// Why an algorithm stopped early (internal).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Halt {
    /// The observer returned [`Control::Stop`].
    Cancelled,
    /// The evaluation budget is spent.
    Budget,
}

/// Checks the shape and finiteness of an evaluation; `Err` holds the failure message.
fn check_evaluation(ev: &Evaluation, n_objectives: usize) -> std::result::Result<(), String> {
    if ev.objectives.len() < n_objectives {
        return Err(format!(
            "objective returned {} objective value(s), needs at least {n_objectives}",
            ev.objectives.len()
        ));
    }
    if let Some(v) = ev.objectives.iter().find(|v| !v.is_finite()) {
        return Err(format!("non-finite objective value {v}"));
    }
    if let Some(v) = ev.constraints.iter().find(|v| !v.is_finite()) {
        return Err(format!("non-finite constraint value {v}"));
    }
    Ok(())
}

/// Evaluation bookkeeping shared by the algorithms of [`minimize`]: records every call, turns
/// failures into a merit of +∞ and tracks the best point.
pub(crate) struct Runner<'a> {
    objective: &'a mut dyn FnMut(&[f64]) -> Result<Evaluation>,
    observer: &'a mut dyn FnMut(OptimizeProgress) -> Control,
    opts: &'a OptimizeOptions,
    total: Option<usize>,
    history: Vec<EvaluationRecord>,
    best: Option<(usize, f64)>,
    failed: usize,
}

impl Runner<'_> {
    /// Evaluates the objective at `x` and returns its merit (+∞ for a failed or rejected
    /// point).
    pub(crate) fn eval(&mut self, x: &[f64]) -> std::result::Result<f64, Halt> {
        if self.history.len() >= self.opts.max_evaluations {
            return Err(Halt::Budget);
        }
        let mut merit = f64::INFINITY;
        let record = match (self.objective)(x) {
            Err(e) => EvaluationRecord {
                x: x.to_vec(),
                evaluation: None,
                error: Some(e.to_string()),
                feasible: false,
            },
            Ok(ev) => match check_evaluation(&ev, self.opts.objective + 1) {
                Err(msg) => EvaluationRecord {
                    x: x.to_vec(),
                    evaluation: None,
                    error: Some(msg),
                    feasible: false,
                },
                Ok(()) => {
                    let f = ev.objectives[self.opts.objective];
                    let feasible = ev.is_feasible();
                    merit = match self.opts.constraint_mode {
                        ConstraintMode::Reject if feasible => f,
                        ConstraintMode::Reject => f64::INFINITY,
                        ConstraintMode::Penalty { weight } => {
                            let s: f64 = ev.constraints.iter().map(|g| g.max(0.0).powi(2)).sum();
                            f + weight * s
                        }
                    };
                    if !merit.is_finite() {
                        merit = f64::INFINITY;
                    }
                    EvaluationRecord {
                        x: x.to_vec(),
                        evaluation: Some(ev),
                        error: None,
                        feasible,
                    }
                }
            },
        };
        if record.evaluation.is_none() {
            self.failed += 1;
        }
        let index = self.history.len();
        self.history.push(record);
        if merit.is_finite() && self.best.is_none_or(|(_, m)| merit < m) {
            self.best = Some((index, merit));
        }
        let progress = OptimizeProgress {
            evaluations: self.history.len(),
            total: self.total,
            failed: self.failed,
            best_merit: self.best.map(|(_, m)| m),
        };
        if (self.observer)(progress) == Control::Stop {
            return Err(Halt::Cancelled);
        }
        Ok(merit)
    }
}

/// Minimises objective [`OptimizeOptions::objective`] of `objective` over the box given by
/// `parameters` (1 to [`MAX_CONTINUOUS`] continuous parameters plus any integer ones).
///
/// Per combination of the integer parameters (enumerated in order, last parameter fastest; at
/// most [`MAX_ENUMERATION`] combinations) the continuous parameters are searched with
/// - none: the combination itself is evaluated;
/// - one: [`ScalarMethod::GoldenSection`] or [`ScalarMethod::Brent`] on [lower, upper]; both
///   find the global minimum of a unimodal function and a local one otherwise;
/// - two to four: Nelder–Mead (Lagarias et al., SIAM J. Optim. 9 (1998) 112–147, standard
///   coefficients 1, 2, ½, ½) in coordinates scaled to the unit box, with trial points
///   projected onto the box, restarted from the best vertex until a restart no longer
///   improves the merit.
///
/// `objective` receives the full parameter vector (units of the parameters, order of
/// `parameters`). Failed evaluations are recorded and get merit +∞. `observer` is called after
/// every evaluation; [`Control::Stop`] ends the call with [`Error::Cancelled`].
///
/// Errors: [`Error::InvalidParameter`] for invalid parameters or options, no parameter, more
/// than [`MAX_CONTINUOUS`] continuous parameters or more than [`MAX_ENUMERATION`] integer
/// combinations; [`Error::NoConvergence`] (`iterations` = evaluations) when no evaluation gave
/// a finite merit (all failed or, with [`ConstraintMode::Reject`], infeasible);
/// [`Error::Cancelled`].
pub fn minimize(
    parameters: &[Parameter],
    objective: &mut dyn FnMut(&[f64]) -> Result<Evaluation>,
    options: &OptimizeOptions,
    observer: &mut dyn FnMut(OptimizeProgress) -> Control,
) -> Result<OptimizeResult> {
    options.validate()?;
    if parameters.is_empty() {
        return Err(Error::InvalidParameter(
            "minimize needs at least one parameter".into(),
        ));
    }
    for p in parameters {
        p.validate()?;
    }
    let continuous: Vec<usize> = (0..parameters.len())
        .filter(|&i| parameters[i].kind == ParameterKind::Continuous)
        .collect();
    let integer: Vec<usize> = (0..parameters.len())
        .filter(|&i| parameters[i].kind == ParameterKind::Integer)
        .collect();
    if continuous.len() > MAX_CONTINUOUS {
        return Err(Error::InvalidParameter(format!(
            "minimize: {} continuous parameters, at most {MAX_CONTINUOUS}",
            continuous.len()
        )));
    }
    // Integer values per integer parameter.
    let mut combos: usize = 1;
    let mut int_values: Vec<Vec<f64>> = Vec::with_capacity(integer.len());
    for &i in &integer {
        let lo = parameters[i].lower.ceil();
        let hi = parameters[i].upper.floor();
        let count = hi - lo + 1.0;
        if count > MAX_ENUMERATION as f64 {
            return Err(Error::InvalidParameter(format!(
                "parameter '{}': {count} integers, at most {MAX_ENUMERATION}",
                parameters[i].name
            )));
        }
        let count = count as usize;
        combos = combos.saturating_mul(count);
        int_values.push((0..count).map(|k| lo + k as f64).collect());
    }
    if combos > MAX_ENUMERATION {
        return Err(Error::InvalidParameter(format!(
            "minimize: {combos} integer combinations, at most {MAX_ENUMERATION}"
        )));
    }

    let total = continuous.is_empty().then_some(combos);
    let mut runner = Runner {
        objective,
        observer,
        opts: options,
        total,
        history: Vec::new(),
        best: None,
        failed: 0,
    };
    let mut converged = true;
    let mut x = vec![0.0; parameters.len()];
    let mut digit = vec![0usize; integer.len()];
    'combos: for _ in 0..combos {
        for (k, &i) in integer.iter().enumerate() {
            x[i] = int_values[k][digit[k]];
        }
        let outcome = match continuous.len() {
            0 => runner.eval(&x).map(|_| true),
            1 => {
                let i = continuous[0];
                let p = &parameters[i];
                let tol = options.x_tol * (p.upper - p.lower);
                let mut f = |t: f64| {
                    x[i] = t;
                    runner.eval(&x)
                };
                match options.scalar_method {
                    ScalarMethod::GoldenSection => {
                        scalar::golden_section(p.lower, p.upper, tol, &mut f)
                    }
                    ScalarMethod::Brent => scalar::brent(p.lower, p.upper, tol, &mut f),
                }
            }
            _ => {
                let lower: Vec<f64> = continuous.iter().map(|&i| parameters[i].lower).collect();
                let upper: Vec<f64> = continuous.iter().map(|&i| parameters[i].upper).collect();
                let start: Vec<f64> = continuous
                    .iter()
                    .map(|&i| {
                        let p = &parameters[i];
                        p.initial
                            .map_or(0.5 * (p.lower + p.upper), |v| v.clamp(p.lower, p.upper))
                    })
                    .collect();
                let mut f = |y: &[f64]| {
                    for (k, &i) in continuous.iter().enumerate() {
                        x[i] = y[k];
                    }
                    runner.eval(&x)
                };
                nelder_mead::minimize_box(&lower, &upper, &start, options.x_tol, &mut f)
            }
        };
        match outcome {
            Ok(c) => converged &= c,
            Err(Halt::Cancelled) => return Err(Error::Cancelled),
            Err(Halt::Budget) => {
                converged = false;
                break 'combos;
            }
        }
        // Odometer step, last integer parameter fastest.
        for k in (0..digit.len()).rev() {
            digit[k] += 1;
            if digit[k] < int_values[k].len() {
                break;
            }
            digit[k] = 0;
        }
    }

    let evaluations = runner.history.len();
    let Some((best, merit)) = runner.best else {
        return Err(Error::NoConvergence {
            iterations: evaluations,
        });
    };
    let record = runner.history[best].clone();
    Ok(OptimizeResult {
        x: record.x,
        evaluation: record
            .evaluation
            .expect("a point with finite merit has an evaluation"),
        merit,
        feasible: record.feasible,
        converged,
        evaluations,
        failed_evaluations: runner.failed,
        history: runner.history,
    })
}
