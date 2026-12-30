//! Periodic steady state (PSS) of switched circuits: brute-force period integration and Newton
//! shooting (simulation mode 3).
//!
//! The state x is the vector of capacitor voltages (V) and inductor and transformer winding
//! currents (A, the flux state of a transformer) in the order of
//! [`SwitchingResult::state_elements`]. One period integration Φ(x₀) = x(T; x₀) is a
//! [`Circuit::switching_transient`] run over [0, T] from x₀. The circuit must be T-periodic
//! (every gate signal and source repeats with period T, counted from t = 0). The periodic
//! steady state is the fixed point x₀ = Φ(x₀).
//!
//! **Brute force** ([`PeriodicMode::BruteForce`]): x_{k+1} = Φ(x_k) until the convergence test
//! below holds. The error decays like ρ^k with ρ the spectral radius of the monodromy matrix
//! M = ∂Φ/∂x₀, i.e. like e^(−t/τ) with the slowest time constant τ of the circuit, so lightly
//! damped circuits need many periods. The per-period change r_k = |x_{k+1} − x_k| that the
//! convergence test sees underestimates the remaining error |x_k − x*| by about 1/(1 − ρ)
//! (geometric series of the remaining corrections): 114× for the ideal buck of the tests
//! (ρ = e^(−T/(2RC)) = 0.9912 per period), so a brute-force result with `ss_tol` = 1e-9 is only
//! about 1e-7 from the fixed point. Shooting has no such factor.
//!
//! **Shooting** ([`PeriodicMode::Shooting`]): Newton's method on F(x₀) = Φ(x₀) − x₀ = 0,
//! (M − I)·Δx = −F, x₀ ← x₀ + λ·Δx (Aprille & Trick, "Steady-state analysis of nonlinear
//! circuits with periodic inputs", Proc. IEEE 60(1), 1972; Kundert, White,
//! Sangiovanni-Vincentelli, *Steady-State Methods for Simulating Analog and Microwave
//! Circuits*, Kluwer 1990, ch. 5). Its convergence does not depend on τ.
//!
//! - **Monodromy matrix from the state matrices:** within one switching sequence the
//!   piecewise-linear circuit is affine in x₀, Φ(x₀) = M·x₀ + b with M the product of the transition
//!   matrices of the segments (module `monodromy`). The recorded waveforms of the last period give M
//!   without a further integration, for any number of states. With state-dependent events (diode
//!   turn-off in DCM) the event instants move smoothly with x₀ and Newton converges quadratically near
//!   the solution. The tolerance of the integration leaves a small difference between M and the
//!   derivative of the integrated map; it only slows Newton down, it does not move the fixed point,
//!   which is defined by Φ itself.
//! - **Monodromy matrix by finite differences** (where the state matrices fail: too many segments, a
//!   singular matrix, a second Newton step without success): column j of M is
//!   (Φ(x₀ + δ_j·e_j) − Φ(x₀))/δ_j with δ_j = √rel_tol·max(|x₀,j|, 1), two extra period
//!   integrations per state with the backward check below. The step size control may choose a
//!   different step sequence for
//!   the perturbed run, which adds noise of the order of the LTE tolerance, ε ≈ rel_tol·|x|, to
//!   the difference; the quotient error ε/δ + |Φ″|·δ is smallest at δ ≈ √ε, hence √rel_tol
//!   (1e-2 for the default 1e-4). For the affine map of one switching sequence Φ″ = 0, so the
//!   large δ costs nothing. Forward and backward differences are
//!   compared; where they disagree the perturbation changes the switching sequence (a kink
//!   of the piecewise-smooth map, e.g. a buck near the CCM/DCM boundary, where a large δ in
//!   the capacitor voltage moves the inductor valley below zero) and δ is reduced (see
//!   `monodromy_column`); δ never falls below rel_tol·max(|x₀,j|, 1), where the
//!   integration noise of the order of rel_tol·|x| would dominate the quotient.
//! - **Damping:** a step is accepted if it gives the smallest scaled residual so far, or reduces the Newton step that is left
//!   with the same matrix (the natural monotonicity test; P. Deuflhard, *Newton Methods for Nonlinear
//!   Problems*, Springer 2004, section 3.3). The second one matters where a state decays slowly: far
//!   from the solution its residual is small, and grows on the way. If the full step fails, the
//!   transient of k periods takes its place, Σ_(j<k) M^j·F(x₀) for k = 4096, 256 and 16: the Newton step
//!   is its limit for k → ∞, the fast states have settled in it, and the slow ones go only as far as in
//!   k periods. Where an eigenvalue of M is above 1 (a saturating inductor far from the solution) the sum
//!   grows with k instead; a step far larger than the Newton step is not tried. Then ½·Δx and ¼·Δx follow,
//!   for a fast state whose step crosses a change of the switching sequence; they come first after an
//!   iteration that hardly led closer. If that fails too,
//!   `fallback_periods` brute-force periods are integrated and Newton restarts from there.
//! - **Range of solutions:** where a diode does not conduct, e.g. in a resonant converter without load,
//!   the voltage of a capacitor behind it can have any value in a range. The residual has no slope at
//!   the end of the range, and Newton's method converges only linearly there: each step is q times the
//!   last one (q = 1/2 for a double root). The sum of all of them, Δx/(1 − q), is tried first then.
//!
//! **Convergence** (both modes): the scaled residual
//! r = max_j |Φ_j(x₀) − x₀,j| / max(|x₀,j|, 1) (1 V or 1 A floor) is ≤ `ss_tol`, and the
//! dissipated power (resistors, switches, diodes; [`PowerBalance::p_dissipated`]) of two
//! consecutive periods changes by at most `loss_tol` relative. Otherwise
//! [`Error::NoConvergence`] with the number of Newton iterations (shooting) or periods (brute
//! force). Shooting also asks that the Newton step left at x₀ is at most 10·`ss_tol` in the same
//! scaling: the residual underestimates the error by the factor 1/(1 − ρ) above. The step is that with
//! the matrix at x₀ itself (with finite differences: of the last Newton iteration). If it is larger, it
//! is taken, up to 20 times in all; if the residual exceeds its tolerance again but the step left has
//! become smaller, Newton's method goes on. Where that leads no closer (a range of solutions, noise of
//! the integration, rarely a step across a change of the switching sequence), or there is no matrix,
//! the residual and the losses alone decide. The second of the two periods, which is the result, starts
//! from x₀ and this last step, which costs nothing more and is closer to the solution than the end of
//! the first period (brute force: from that end). The integration may then locate an event in another
//! way and end a little further away, within its own tolerance `rel_tol`; if only that is in the way,
//! the period from x₀ itself is repeated. If the last step changes the losses by more than `loss_tol`,
//! the period that follows the first one is compared instead.
//!
//! [`PowerBalance::p_dissipated`]: super::losses::PowerBalance::p_dissipated

use serde::{Deserialize, Serialize};

use super::losses::power_balance;
use super::lu::Lu;
use super::monodromy::{newton_matrix, StateMatrices};
use super::switching::{Run, RunCache, RunEnd, RunSetup};
use super::{
    Circuit, Control, ElementKind, Progress, SwitchingOptions, SwitchingResult, MAX_RECORDED_VALUES,
};
use crate::{Error, Result};

/// Maximum number of tenfold reductions of a finite-difference step that straddles a change
/// of the switching sequence.
pub const MAX_FD_REFINEMENTS: usize = 4;

/// Maximum number of step halvings of one Newton step, up to version 3.13. Transients of
/// fewer periods and the fixed `SHORT_STEPS` have taken their place (module docs, "Damping"), and this
/// number has no effect.
pub const MAX_LINE_SEARCH: usize = 4;

/// Largest Newton step that may be left in the periodic state, relative to `ss_tol` (module docs,
/// "Convergence").
const CORRECTION_TOL: f64 = 10.0;

/// Numbers of periods (count, powers of two) whose transient replaces a Newton step that fails (module
/// docs, "Damping").
const DAMPED_PERIODS: [usize; 3] = [4096, 256, 16];

/// Parts of a Newton step that are tried last (dimensionless).
const SHORT_STEPS: [f64; 2] = [0.5, 0.25];

/// Largest ratio of the Newton steps left after and before a step that is accepted although the residual
/// grew.
const MAX_CONTRACTION: f64 = 0.9;

/// Smallest ratio of a Newton step to the one before that counts as linear convergence.
const MIN_RATE: f64 = 0.3;

/// Largest scaled residual of the start values with which Newton's method starts from them, not from the
/// end of their period.
const MAX_START_RESIDUAL: f64 = 1.0;

/// Most further Newton steps after the residual has reached its tolerance (count).
const MAX_CORRECTIONS: usize = 20;

/// Largest step that is tried, relative to the Newton step, or to a scaled change of 1 if that is
/// larger. The transient of many periods grows without limit where an eigenvalue of M is above 1, which a
/// saturating inductor has far from the solution.
const MAX_STEP: f64 = 10.0;

/// Most states (count) for which the monodromy matrix always came from finite differences, up to
/// version 3.13. Now it comes from the state matrices for any number of states (module docs), and
/// this number has no effect.
pub const MAX_FD_STATES: usize = 8;

/// How [`periodic_steady_state`] finds the periodic steady state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PeriodicMode {
    /// Integrate period after period until the state repeats (start-up transient, "mode
    /// switching").
    BruteForce,
    /// Newton shooting on x(T; x₀) − x₀ = 0 (module docs).
    Shooting,
}

/// Settings of [`periodic_steady_state`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PeriodicOptions {
    /// Brute force or shooting.
    pub mode: PeriodicMode,
    /// Largest time step in s (finite, > 0), passed to [`SwitchingOptions::h_max`].
    pub h_max: f64,
    /// Relative LTE tolerance of the integration (dimensionless, > 0).
    pub rel_tol: f64,
    /// Absolute LTE tolerance and switching hysteresis in V or A (> 0).
    pub abs_tol: f64,
    /// Steady-state tolerance on the scaled residual max |x(T) − x₀| / max(|x₀|, 1)
    /// (dimensionless, > 0).
    pub ss_tol: f64,
    /// Tolerance on the relative change of the dissipated power between two consecutive
    /// periods (dimensionless, > 0).
    pub loss_tol: f64,
    /// Brute force: maximum number of periods (≥ 1).
    pub max_periods: usize,
    /// Shooting: maximum number of Newton iterations (Jacobian evaluations, ≥ 1).
    pub max_newton: usize,
    /// Shooting: brute-force periods integrated when a Newton step and its damped steps fail.
    pub fallback_periods: usize,
}

impl PeriodicOptions {
    /// Options for `mode` with largest step `h_max` (s): rel_tol = 1e-4, abs_tol = 1e-9,
    /// ss_tol = 1e-9, loss_tol = 1e-6, max_periods = 100 000, max_newton = 20,
    /// fallback_periods = 20.
    pub fn new(mode: PeriodicMode, h_max: f64) -> Self {
        Self {
            mode,
            h_max,
            rel_tol: 1e-4,
            abs_tol: 1e-9,
            ss_tol: 1e-9,
            loss_tol: 1e-6,
            max_periods: 100_000,
            max_newton: 20,
            fallback_periods: 20,
        }
    }

    /// Checks the ranges documented on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        let pos = |x: f64| x.is_finite() && x > 0.0;
        if pos(self.h_max)
            && pos(self.rel_tol)
            && pos(self.abs_tol)
            && pos(self.ss_tol)
            && pos(self.loss_tol)
            && self.max_periods >= 1
            && self.max_newton >= 1
        {
            Ok(())
        } else {
            Err(Error::InvalidParameter(format!(
                "periodic options {self:?}: need finite h_max, rel_tol, abs_tol, ss_tol, \
                 loss_tol > 0 and max_periods, max_newton >= 1"
            )))
        }
    }
}

/// Result of [`periodic_steady_state`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeriodicSolution {
    /// Period T in s.
    pub period: f64,
    /// Periodic state at t = 0 per `waveforms.state_elements`: capacitor voltages (V) and
    /// inductor currents (A). The first point of `waveforms` is the end of the period before, which
    /// differs from it by at most about the tolerances of the search.
    pub x0: Vec<f64>,
    /// Waveforms of one period [0, T] from `x0`. The counts of the steps, factorisations and linear
    /// solves are those of the whole search, all `period_integrations` together.
    pub waveforms: SwitchingResult,
    /// Scaled residual max_j |x_j(T) − x₀,j| / max(|x₀,j|, 1) of `waveforms` (dimensionless).
    pub residual: f64,
    /// Relative change of the dissipated power between the period of `waveforms` and the
    /// next one (dimensionless).
    pub loss_change: f64,
    /// Newton iterations up to the tolerance of the residual; 0 for brute force. The steps that follow
    /// for a small Newton step count only in `period_integrations`.
    pub newton_iterations: usize,
    /// Number of one-period integrations used in total (Newton, finite-difference,
    /// fallback and check periods).
    pub period_integrations: usize,
}

/// Scaled residual max_j |x1_j − x0_j| / max(|x0_j|, 1).
fn scaled_residual(x0: &[f64], x1: &[f64]) -> f64 {
    x0.iter()
        .zip(x1)
        .map(|(a, b)| (b - a).abs() / a.abs().max(1.0))
        .fold(0.0, f64::max)
}

struct Integrator<'c, 'o> {
    c: &'c Circuit,
    opts: SwitchingOptions,
    count: usize,
    /// Newton iterations so far (reported in [`Progress::shooting_iteration`]).
    newton: usize,
    /// Factors that the periods share.
    cache: RunCache,
    /// Switch states at the end of the last period: the thyristors that conduct into the next one.
    on: Option<Vec<bool>>,
    /// Steps and solver work of all periods (counts): accepted, rejected and SDIRK4 steps,
    /// factorisations, linear solves.
    work: [usize; 5],
    observer: &'o mut dyn FnMut(Progress) -> Control,
}

/// Two consecutive periods.
struct Check {
    /// Second period, times shifted to [0, T].
    waveforms: SwitchingResult,
    /// State at T and 2T.
    x1: Vec<f64>,
    x2: Vec<f64>,
    /// Relative change of the dissipated power from the first to the second period.
    dp: f64,
}

impl Check {
    fn passed(&self, opts: &PeriodicOptions) -> bool {
        scaled_residual(&self.x1, &self.x2) <= opts.ss_tol && self.dp <= opts.loss_tol
    }
}

impl Integrator<'_, '_> {
    fn period(&self) -> f64 {
        self.opts.t_stop
    }

    /// One period from `x0`; progress is reported with the totals of the whole call. Without `record`
    /// only the end state counts. After a period that ended with `after` it starts at the time given
    /// with it (s; a multiple of T).
    fn integrate(
        &mut self,
        x0: &[f64],
        record: bool,
        after: Option<(&RunEnd, f64)>,
    ) -> Result<Run> {
        let (period, newton, t_p) = (self.count, self.newton, self.period());
        let mut opts = self.opts;
        if !record {
            opts.record_from = f64::INFINITY;
        }
        if let Some((_, start)) = after {
            (opts.t_start, opts.t_stop) = (start, start + t_p);
        }
        let base = period as f64 * t_p;
        let obs = &mut *self.observer;
        let mut wrap = |p: Progress| {
            obs(Progress {
                t_simulated: base + p.t_simulated,
                period,
                shooting_iteration: newton,
                ..p
            })
        };
        let setup = RunSetup {
            cache: Some(&mut self.cache),
            after: after.map(|a| a.0),
            before: self.on.as_deref(),
            ..RunSetup::default()
        };
        let run = self
            .c
            .run_switching(&opts, Some(x0), setup, &mut wrap, MAX_RECORDED_VALUES)?;
        self.count += 1;
        self.on = Some(run.end.on.clone());
        let w = &run.waveforms;
        let work = [
            w.steps_accepted,
            w.steps_rejected,
            w.steps_sdirk,
            w.factorizations,
            w.linear_solves,
        ];
        self.work.iter_mut().zip(work).for_each(|(s, w)| *s += w);
        Ok(run)
    }

    /// One recorded period from a state `x0` that Newton's method suggests; `None` if it is not finite or
    /// the period cannot be integrated from there. Errors: [`Error::Cancelled`].
    fn attempt(&mut self, x0: &[f64]) -> Result<Option<Run>> {
        if x0.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }
        match self.integrate(x0, true, None) {
            Ok(run) => Ok(Some(run)),
            Err(
                Error::SingularMatrix
                | Error::NoConvergence { .. }
                | Error::NonFinite(_)
                | Error::StepTooSmall { .. },
            ) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// x(T; x0), nothing recorded.
    fn end_state(&mut self, x0: &[f64]) -> Result<Vec<f64>> {
        Ok(self.integrate(x0, false, None)?.waveforms.final_state)
    }

    /// The period from `x1` that follows the recorded period `first`, with the sources and gates from
    /// the time `start` (s). Its waveforms start with the solution at the end of `first` and the
    /// switching events at that instant (a gate edge of most converters).
    fn check(&mut self, first: &Run, x1: Vec<f64>, start: f64) -> Result<Check> {
        let t = self.period();
        let mut w = self
            .integrate(&x1, true, Some((&first.end, start)))?
            .waveforms;
        let p = |w: &SwitchingResult, from: f64| -> Result<f64> {
            Ok(power_balance(self.c, w, (from, from + t))?.p_dissipated)
        };
        let dp = relative_change(p(&first.waveforms, 0.0)?, p(&w, start)?);
        w.times.iter_mut().for_each(|s| *s -= start);
        w.events.iter_mut().for_each(|e| e.t -= start);
        w.late_events += first.waveforms.late_events;
        w.start_redistributed = first.waveforms.start_redistributed;
        w.nnz_lu = w.nnz_lu.max(first.waveforms.nnz_lu);
        Ok(Check {
            x2: w.final_state.clone(),
            waveforms: w,
            x1,
            dp,
        })
    }
}

fn relative_change(p0: f64, p1: f64) -> f64 {
    let d = (p1 - p0).abs();
    if d == 0.0 {
        0.0
    } else {
        d / p0.abs().max(p1.abs())
    }
}

fn solution(int: &Integrator, mut chk: Check, newton: usize) -> PeriodicSolution {
    let w = &mut chk.waveforms;
    [
        w.steps_accepted,
        w.steps_rejected,
        w.steps_sdirk,
        w.factorizations,
        w.linear_solves,
    ] = int.work;
    PeriodicSolution {
        period: int.period(),
        residual: scaled_residual(&chk.x1, &chk.x2),
        x0: chk.x1,
        waveforms: chk.waveforms,
        loss_change: chk.dp,
        newton_iterations: newton,
        period_integrations: int.count,
    }
}

/// Periodic steady state of `c` with period `period` (s) from the initial guess `x0`
/// (capacitor voltages in V, inductor currents in A per [`SwitchingResult::state_elements`];
/// `None` takes `v0`/`i0` of the elements); see the module docs for the methods and the
/// convergence test.
///
/// Errors: [`Error::InvalidParameter`] for invalid options, period, circuit or `x0`;
/// [`Error::NoConvergence`] when the tolerances are not reached within `max_newton` Newton
/// iterations or `max_periods` periods; [`Error::SingularMatrix`] when M − I is singular (a
/// state that does not decay and is not forced, e.g. an inductor between two ideal voltage
/// sources); the integration errors of [`Circuit::switching_transient`].
pub fn periodic_steady_state(
    c: &Circuit,
    period: f64,
    x0: Option<&[f64]>,
    opts: &PeriodicOptions,
) -> Result<PeriodicSolution> {
    periodic_steady_state_observed(c, period, x0, opts, &mut |_| Control::Continue)
}

/// [`periodic_steady_state`] with a progress observer, called after every accepted step of
/// every period integration (see [`Progress`]: `t_simulated` sums all integrated periods,
/// `period` counts them, `shooting_iteration` counts the Newton iterations). Returning
/// [`Control::Stop`] ends the call with [`Error::Cancelled`].
///
/// Errors: those of [`periodic_steady_state`], plus [`Error::Cancelled`].
pub fn periodic_steady_state_observed(
    c: &Circuit,
    period: f64,
    x0: Option<&[f64]>,
    opts: &PeriodicOptions,
    observer: &mut dyn FnMut(Progress) -> Control,
) -> Result<PeriodicSolution> {
    opts.validate()?;
    if !(period.is_finite() && period > 0.0) {
        return Err(Error::InvalidParameter(format!(
            "period = {period} s must be finite and > 0"
        )));
    }
    let sw = SwitchingOptions {
        rel_tol: opts.rel_tol,
        abs_tol: opts.abs_tol,
        // Every period boundary is a step point, also when no gate edge falls on it.
        t_break: period,
        ..SwitchingOptions::new(period, opts.h_max.min(period))
    };
    let mut int = Integrator {
        c,
        opts: sw,
        count: 0,
        newton: 0,
        cache: RunCache::default(),
        on: None,
        work: [0; 5],
        observer,
    };
    let x_start: Vec<f64> = match x0 {
        Some(x) => x.to_vec(),
        None => initial_state(c),
    };
    match opts.mode {
        PeriodicMode::BruteForce => brute_force(&mut int, x_start, opts),
        PeriodicMode::Shooting => shooting(&mut int, x_start, opts),
    }
}

impl Circuit {
    /// [`Circuit::linearized`] at the mean state of the periodic steady state with period `period` (s),
    /// found with `opts`: the incremental inductances and capacitances for the ripple and everything
    /// faster, for calculations that need a linear circuit ([`crate::emc`]). The linear elements
    /// start from the periodic state at t = 0. A linear circuit comes back unchanged.
    ///
    /// The approximation is good for a ripple that is small against the bend of the characteristic; for
    /// an inductor that saturates within each period it is not.
    ///
    /// Errors: those of [`periodic_steady_state_observed`].
    pub fn linearized_in_steady_state(
        &self,
        period: f64,
        opts: &PeriodicOptions,
        observer: &mut dyn FnMut(Progress) -> Control,
    ) -> Result<Circuit> {
        self.validate()?;
        if self.reject_nonlinear().is_ok() {
            return Ok(self.clone());
        }
        let s = periodic_steady_state_observed(self, period, None, opts, observer)?;
        let w = &s.waveforms;
        let (from, to) = (w.times[0], w.times[w.times.len() - 1]);
        let mean: Vec<f64> = w
            .state_elements
            .iter()
            .map(|&j| {
                let v;
                let x: &[f64] = if self.elements[j].kind.is_capacitor() {
                    v = w.element_voltage(self, j);
                    &v
                } else {
                    &w.element_currents[j]
                };
                w.integrate(x, None, from, to) / (to - from)
            })
            .collect();
        let mut c = self.linearized(Some(&mean))?;
        for (&j, x) in w.state_elements.iter().zip(&s.x0) {
            if self.elements[j].kind.curve().is_none() {
                continue;
            }
            match &mut c.elements[j].kind {
                ElementKind::Capacitor { v0: start, .. }
                | ElementKind::Inductor { i0: start, .. } => *start = *x,
                _ => {}
            }
        }
        Ok(c)
    }
}

/// `v0`/`i0` of the capacitors, inductors and transformer windings in element order.
fn initial_state(c: &Circuit) -> Vec<f64> {
    c.elements
        .iter()
        .filter(|e| e.is_state())
        .filter_map(|e| e.initial_state())
        .collect()
}

fn brute_force(
    int: &mut Integrator,
    mut x: Vec<f64>,
    opts: &PeriodicOptions,
) -> Result<PeriodicSolution> {
    loop {
        if int.count >= opts.max_periods {
            return Err(Error::NoConvergence {
                iterations: int.count,
            });
        }
        let x1 = int.end_state(&x)?;
        if scaled_residual(&x, &x1) <= opts.ss_tol {
            let first = int.integrate(&x1, true, None)?;
            let end = first.waveforms.final_state.clone();
            let chk = int.check(&first, end, int.period())?;
            if chk.passed(opts) {
                return Ok(solution(int, chk, 0));
            }
            x = chk.x2;
        } else {
            x = x1;
        }
    }
}

/// Newton step Δx = (M − I)⁻¹·(x − Φ(x)) with the factors of M − I.
fn newton_step(lu: &Lu, x: &[f64], phi: &[f64]) -> Result<Vec<f64>> {
    lu.solve(&difference(x, phi))
}

/// Newton step at the start state `x` of `run` with the matrix of `run` itself, if there is one.
fn exact_step(c: &Circuit, x: &[f64], run: &Run, matrices: &mut StateMatrices) -> Option<Vec<f64>> {
    let m = newton_matrix(c, &run.waveforms, matrices).ok()?;
    let lu = Lu::factor_dense(m, x.len()).ok()?;
    newton_step(&lu, x, &run.waveforms.final_state).ok()
}

/// `a` − `b`.
fn difference(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

fn moved(x: &[f64], dx: &[f64]) -> Vec<f64> {
    x.iter().zip(dx).map(|(a, b)| a + b).collect()
}

/// The change of the state x over k = [`DAMPED_PERIODS`] periods of the map with the matrix M (`a` = M − I,
/// row-major) and the first change `f` = Φ(x) − x: Σ_(j<k) M^j·f, summed by doubling
/// (S_2k = S_k + M^k·S_k).
fn damped_steps(a: &[f64], f: &[f64]) -> [Vec<f64>; DAMPED_PERIODS.len()] {
    let n = f.len();
    let mut m = a.to_vec();
    m.iter_mut().step_by(n + 1).for_each(|d| *d += 1.0);
    let mut sum = f.to_vec();
    let mut k = 1;
    let mut steps = DAMPED_PERIODS.map(|_| Vec::new());
    for (step, &periods) in steps.iter_mut().zip(&DAMPED_PERIODS).rev() {
        while k < periods {
            let more: Vec<f64> = m
                .chunks_exact(n)
                .map(|row| row.iter().zip(&sum).map(|(a, b)| a * b).sum())
                .collect();
            sum = moved(&sum, &more);
            let mut square = vec![0.0; n * n];
            for (out, row) in square.chunks_exact_mut(n).zip(m.chunks_exact(n)) {
                for (x, r) in row.iter().zip(m.chunks_exact(n)) {
                    out.iter_mut().zip(r).for_each(|(o, y)| *o += x * y);
                }
            }
            m = square;
            k *= 2;
        }
        step.clone_from(&sum);
    }
    steps
}

fn shooting(
    int: &mut Integrator,
    mut x: Vec<f64>,
    opts: &PeriodicOptions,
) -> Result<PeriodicSolution> {
    let n = x.len();
    let mut run = int.integrate(&x, true, None)?;
    if run.waveforms.start_redistributed
        || scaled_residual(&x, &run.waveforms.final_state) > MAX_START_RESIDUAL
    {
        // The start values violate the law of a capacitor loop, which the end of a period does not, or
        // are so far off that the switching sequence says little about that of the solution.
        x = run.waveforms.final_state;
        run = int.integrate(&x, true, None)?;
    }
    let mut newton = 0;
    let mut from_matrices = n > 0;
    let mut matrices = StateMatrices::default();
    // Factors of the last M − I.
    let mut factors: Option<Lu> = None;
    let mut r = scaled_residual(&x, &run.waveforms.final_state);
    // Smallest residual so far; against the last one a sequence of steps could return to its start.
    let mut best = r;
    // Size of the last Newton step.
    let mut last: Option<f64> = None;
    // Whether the last step hardly led closer; the next one then tries the short steps first.
    let mut stalled = false;
    let mut corrections = 0;
    let mut failures = 0;
    loop {
        if r <= opts.ss_tol {
            // The residual is (I − M) times the error, which is far larger than it where a state
            // decays slowly: go on while the step that is left is large (module docs).
            // The matrix of this state: near a boundary such as light load, the slow decay changes
            // strongly from one Newton step to the next.
            if from_matrices {
                factors = newton_matrix(int.c, &run.waveforms, &mut matrices)
                    .and_then(|m| Lu::factor_dense(m, n))
                    .ok();
            }
            let step = factors
                .as_ref()
                .and_then(|lu| newton_step(lu, &x, &run.waveforms.final_state).ok())
                .map(|dx| moved(&x, &dx));
            let left = step.as_ref().map(|xn| scaled_residual(&x, xn));
            let settled = left.is_some_and(|l| l <= CORRECTION_TOL * opts.ss_tol);
            if let Some(xn) = (step.clone()).filter(|_| !settled && corrections < MAX_CORRECTIONS) {
                corrections += 1;
                if let Some(next) = int.attempt(&xn)? {
                    let rn = scaled_residual(&xn, &next.waveforms.final_state);
                    let after = exact_step(int.c, &xn, &next, &mut matrices)
                        .map(|dx| scaled_residual(&xn, &moved(&xn, &dx)));
                    // Closer, although the residual has grown again: go on with Newton's method there.
                    let closer = after < left;
                    if rn <= opts.ss_tol || (after.is_some() && closer) {
                        (x, run, r) = (xn, next, rn);
                        (best, last) = (r, None);
                        continue;
                    }
                }
                corrections = MAX_CORRECTIONS;
            }
            // The second period starts at the solution as far as it is known: at the end of the first one,
            // or closer, the small step that is left away from the first start.
            let end = step.filter(|_| settled);
            let end = end.unwrap_or_else(|| run.waveforms.final_state.clone());
            let mut chk = int.check(&run, end, int.period())?;
            let noise = scaled_residual(&chk.x1, &chk.x2) <= opts.rel_tol;
            if settled && noise && chk.dp <= opts.loss_tol && !chk.passed(opts) {
                // Between x and Φ(x) lies less than the tolerance, but the integration locates an event
                // in another way, within its own tolerance. The period from x itself repeats.
                let dp = chk.dp;
                chk = int.check(&run, x, 0.0)?;
                chk.dp = dp;
            }
            if settled && !chk.passed(opts) && opts.loss_tol < chk.dp {
                // The step that is left moves the losses by more than their tolerance: compare with the
                // period that follows the first one instead.
                let end = run.waveforms.final_state.clone();
                chk = int.check(&run, end, int.period())?;
            }
            if chk.passed(opts) {
                return Ok(solution(int, chk, newton));
            }
            x = chk.x2;
            run = int.integrate(&x, true, None)?;
            r = scaled_residual(&x, &run.waveforms.final_state);
            if r <= opts.ss_tol {
                // Residual converged but the losses still drift: take Newton steps anyway.
                r = opts.ss_tol * (1.0 + f64::EPSILON);
            }
            best = r;
            continue;
        }
        if newton >= opts.max_newton {
            return Err(Error::NoConvergence { iterations: newton });
        }
        newton += 1;
        int.newton = newton;
        // M − I (row-major) with the monodromy matrix M.
        let exact = if from_matrices {
            newton_matrix(int.c, &run.waveforms, &mut matrices).ok()
        } else {
            None
        };
        from_matrices = exact.is_some();
        let phi = &run.waveforms.final_state;
        let a = match exact {
            Some(m) => m,
            None => {
                let mut m = vec![0.0; n * n];
                for j in 0..n {
                    let col = monodromy_column(int, &x, phi, j, opts.rel_tol)?;
                    for i in 0..n {
                        m[i * n + j] = col[i] - if i == j { 1.0 } else { 0.0 };
                    }
                }
                m
            }
        };
        let step =
            Lu::factor_dense(a.clone(), n).and_then(|lu| Ok((newton_step(&lu, &x, phi)?, lu)));
        let dx = match step {
            Ok((dx, lu)) => {
                factors = Some(lu);
                dx
            }
            Err(_) if from_matrices => {
                from_matrices = false;
                continue;
            }
            Err(e) => return Err(e),
        };
        let damped = || damped_steps(&a, &difference(phi, &x));
        // Size of the Newton step that is left at a state and its Φ, with the present matrix.
        let left = |at: &[f64], phi: &[f64]| {
            let step = factors
                .as_ref()
                .and_then(|lu| newton_step(lu, at, phi).ok());
            step.map_or(f64::INFINITY, |dx| scaled_residual(&x, &moved(&x, &dx)))
        };
        let distance = left(&x, phi);
        // Steps that shrink by the same factor q each time (0.5 where the solution lies at the end of a
        // range of solutions, such as a diode that just does not conduct): their sum, 1/(1 − q)·Δx.
        let q = last.map_or(0.0, |l| distance / l);
        let whole = (MIN_RATE..MAX_CONTRACTION)
            .contains(&q)
            .then(|| dx.iter().map(|d| d / (1.0 - q)).collect());
        last = Some(distance);
        let mut accepted = None;
        let short = || SHORT_STEPS.map(|s| dx.iter().map(|d| s * d).collect());
        let short_first = stalled.then(short);
        for dx in whole
            .into_iter()
            .chain([dx.clone()])
            .chain(short_first.into_iter().flatten())
            .chain(std::iter::once_with(damped).flatten())
            .chain((!stalled).then(short).into_iter().flatten())
        {
            let xn = moved(&x, &dx);
            // (Not a number is no step either.)
            let small = scaled_residual(&x, &xn) <= MAX_STEP * distance.max(1.0);
            let Some(next) = (if small { int.attempt(&xn)? } else { None }) else {
                continue;
            };
            let phi = &next.waveforms.final_state;
            let rn = scaled_residual(&xn, phi);
            let closer = left(&xn, phi) < MAX_CONTRACTION * distance;
            if rn < best || closer {
                stalled = !closer && rn > MAX_CONTRACTION * best;
                accepted = Some((xn, next, rn));
                break;
            }
        }
        if let Some(better) = accepted {
            (x, run, r) = better;
            best = best.min(r);
            continue;
        }
        last = None;
        // The next failure takes the matrix from finite differences.
        from_matrices &= failures == 0;
        failures += 1;
        if opts.fallback_periods > 0 {
            for _ in 0..opts.fallback_periods - 1 {
                x = run.waveforms.final_state;
                run.waveforms.final_state = int.end_state(&x)?;
            }
            x = run.waveforms.final_state;
            run = int.integrate(&x, true, None)?;
        }
        r = scaled_residual(&x, &run.waveforms.final_state);
        best = r;
    }
}

/// Column `j` of the monodromy matrix ∂Φ/∂x₀ at `x` (Φ(x) = `phi`): forward and backward
/// differences with δ = √`rel_tol`·max(|x_j|, 1). If they disagree by more than 1e-3 relative,
/// a switching sequence changes within ±δ (e.g. the diode turn-off of a buck near the CCM/DCM
/// boundary appears or disappears), and δ is reduced tenfold, up to [`MAX_FD_REFINEMENTS`]
/// times but not below the floor δ_min = `rel_tol`·max(|x_j|, 1): below it the integration
/// noise ε ≈ rel_tol·|x| of the two runs would dominate the quotient (ε/δ > 1). (A floor of
/// 10·rel_tol is too coarse at the CCM/DCM boundary: the async buck at D = 0.9 of
/// `tests/circuit_props_converters.rs` then needs δ = 1e-4 to resolve the kink.) The
/// reductions make the difference describe the piece of the piecewise-smooth map that
/// contains `x`. Agreeing differences are averaged (central difference). If `x` lies on the
/// kink itself the forward difference of the smallest δ is used: Newton then works with
/// the Jacobian of one adjacent piece, which the line search on the true residual keeps
/// convergent (piecewise-affine Newton; Kundert et al. 1990, ch. 5, on non-smooth
/// shooting).
fn monodromy_column(
    int: &mut Integrator,
    x: &[f64],
    phi: &[f64],
    j: usize,
    rel_tol: f64,
) -> Result<Vec<f64>> {
    let scale = x[j].abs().max(1.0);
    let d_min = rel_tol * scale;
    let mut d = (rel_tol.sqrt() * scale).max(d_min);
    let mut fwd = Vec::new();
    for _ in 0..=MAX_FD_REFINEMENTS {
        let mut xp = x.to_vec();
        xp[j] += d;
        let pf = int.end_state(&xp)?;
        xp[j] = x[j] - d;
        let pb = int.end_state(&xp)?;
        fwd = pf.iter().zip(phi).map(|(a, b)| (a - b) / d).collect();
        let bwd: Vec<f64> = phi.iter().zip(&pb).map(|(a, b)| (a - b) / d).collect();
        let diff = fwd
            .iter()
            .zip(&bwd)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let size = fwd.iter().chain(&bwd).map(|v| v.abs()).fold(0.0, f64::max);
        if diff <= 1e-3 * size + 1e-12 {
            return Ok(fwd.iter().zip(&bwd).map(|(a, b)| 0.5 * (a + b)).collect());
        }
        if d <= d_min {
            break;
        }
        d = (0.1 * d).max(d_min);
    }
    Ok(fwd)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::{NodeId, Pwm, ReactiveCurve, Waveform};

    const T: f64 = 10e-6;

    /// Σ_(j<k) M^j·f for a diagonal M is the geometric sum (1 − m^k)/(1 − m)·f; a rotation of the axes
    /// makes the matrix full.
    #[test]
    fn damped_steps_are_geometric_sums() {
        let (m, f) = ([0.999, -0.2], [1e-3, 2.0]);
        let (s, c) = 0.3f64.sin_cos();
        let rotated = |v: [f64; 2]| [c * v[0] - s * v[1], s * v[0] + c * v[1]];
        let a = [
            c * c * m[0] + s * s * m[1] - 1.0,
            c * s * (m[0] - m[1]),
            c * s * (m[0] - m[1]),
            s * s * m[0] + c * c * m[1] - 1.0,
        ];
        let steps = damped_steps(&a, &rotated(f));
        for (step, k) in steps.iter().zip(DAMPED_PERIODS) {
            let sum = |i: usize| (1.0 - m[i].powi(k as i32)) / (1.0 - m[i]) * f[i];
            for (got, want) in step.iter().zip(rotated([sum(0), sum(1)])) {
                assert!(
                    (got - want).abs() < 1e-9 * want.abs().max(1.0),
                    "{k}: {got} {want}"
                );
            }
        }
    }

    /// The two ways to the monodromy matrix agree: a buck converter with a diode, with a continuous
    /// inductor current and with one that ends at the turn-off of the diode.
    #[test]
    fn matrices_and_finite_differences_agree() {
        for (r, x) in [(5.0, [38.0, 3.0]), (200.0, [70.0, 0.0])] {
            let mut c = Circuit::new();
            let [p, sw, out] = ["p", "sw", "out"].map(|n| c.add_node(n));
            c.voltage_source("V", p, NodeId::GROUND, Waveform::Dc { value: 100.0 })
                .switch("S", p, sw, 10e-3, 1e8, Pwm::new(1.0 / T, 0.4))
                .diode("D", NodeId::GROUND, sw, 20e-3, 1e8, 0.8)
                .capacitor("C", out, NodeId::GROUND, 5e-6, 0.0)
                .inductor("L", sw, out, 100e-6, 0.0)
                .resistor("R", out, NodeId::GROUND, r);
            let sw = SwitchingOptions {
                rel_tol: 1e-7,
                t_break: T,
                ..SwitchingOptions::new(T, T / 200.0)
            };
            let mut int = Integrator {
                c: &c,
                opts: sw,
                count: 0,
                newton: 0,
                cache: RunCache::default(),
                on: None,
                work: [0; 5],
                observer: &mut |_| Control::Continue,
            };
            let run = int.integrate(&x, true, None).unwrap().waveforms;
            let exact = newton_matrix(&c, &run, &mut StateMatrices::default()).unwrap();
            for j in 0..2 {
                let col = monodromy_column(&mut int, &x, &run.final_state, j, 1e-7).unwrap();
                for i in 0..2 {
                    let want = col[i] - f64::from(u8::from(i == j));
                    let got = exact[2 * i + j];
                    assert!(
                        (got - want).abs() < 2e-4,
                        "R = {r}, ({i}, {j}): {got} {want}"
                    );
                }
            }
        }
    }

    /// A half bridge feeds R and a large L with τ = 10⁵·T: i(0) = V/R·(e^(D·T/τ) − 1)/(e^(T/τ) − 1).
    /// The start value is 0.05 A off, but its residual is below the tolerance.
    #[test]
    fn a_slow_state_is_not_accepted_with_a_small_residual_alone() {
        let (v, r, l, d) = (100.0, 10.0, 10.0, 0.3);
        let mut c = Circuit::new();
        let [p, sw, x] = ["p", "sw", "x"].map(|n| c.add_node(n));
        let g = Pwm::new(1.0 / T, d);
        c.voltage_source("V", p, NodeId::GROUND, Waveform::Dc { value: v })
            .switch("S1", p, sw, 1e-7, 1e9, g.clone())
            .switch("S2", sw, NodeId::GROUND, 1e-7, 1e9, g.complement())
            .inductor("L", sw, x, l, 0.0)
            .resistor("R", x, NodeId::GROUND, r);
        let k = T * r / l;
        let want = v / r * (d * k).exp_m1() / k.exp_m1();
        let mut o = PeriodicOptions::new(PeriodicMode::Shooting, T / 100.0);
        o.ss_tol = 1e-6;
        let s = periodic_steady_state(&c, T, Some(&[want + 0.05]), &o).unwrap();
        assert!((s.x0[0] - want).abs() < 3e-5, "{} {want}", s.x0[0]);
        assert!(s.residual < 1e-9 && s.period_integrations <= 4, "{s:?}");
    }

    /// Buck converter whose inductor saturates on the way to the solution: there an eigenvalue of the
    /// monodromy matrix is above 1, and the transient of many periods grows without limit. In the steady
    /// state the mean inductor voltage is zero. The flux is a straight line in both intervals over the same
    /// range, so the mean current I = V_o/R is that of each interval, and with it
    /// D·(V − r_S·I) − (1 − D)·(V_F + r_D·I) − r_L·I = V_o.
    #[test]
    fn a_buck_with_a_saturating_inductor() {
        let (v, d, r) = (100.0, 0.7, 2.0);
        let (r_s, r_d, r_l, v_f) = (10e-3, 20e-3, 20e-3, 0.8);
        let mut c = Circuit::new();
        let [p, sw, x, o] = ["p", "sw", "x", "o"].map(|n| c.add_node(n));
        let l = ReactiveCurve::soft_saturation(200e-6, 6.0, 0.5, 20e-6).unwrap();
        c.voltage_source("V", p, NodeId::GROUND, Waveform::Dc { value: v })
            .switch("S", p, sw, r_s, 1e7, Pwm::new(1.0 / T, d))
            .diode("D", NodeId::GROUND, sw, r_d, 1e7, v_f)
            .saturable_inductor("L", sw, x, l, 0.0)
            .resistor("Rl", x, o, r_l)
            .capacitor("C", o, NodeId::GROUND, 4.7e-3, 0.0)
            .resistor("R", o, NodeId::GROUND, r);
        let options = PeriodicOptions::new(PeriodicMode::Shooting, T / 200.0);
        let s = periodic_steady_state(&c, T, None, &options).unwrap();
        let want = (d * v - (1.0 - d) * v_f) / (1.0 + (d * r_s + (1.0 - d) * r_d + r_l) / r);
        // The formula takes the drop at the resistances as constant; the ripple of some 11 A at 30 to
        // 40 mΩ bends the flux a little (1e-5 of V_o in a solution of the differential equation).
        assert!((s.x0[1] / want - 1.0).abs() < 1e-3, "{} {want}", s.x0[1]);
    }

    /// Boost converters in discontinuous conduction with a small load and a large capacitor. The state of
    /// the capacitor decays over 10⁶ to 10⁸ periods, and how slowly depends on the voltage itself, so a
    /// small residual says nothing, and neither does the Newton step with the matrix of another voltage.
    /// Charge balance of the capacitor: the diode carries the triangle of the peak current V·D·T/L while
    /// the inductor discharges into V_o + V_F − V,
    /// V_o/R = V²·D²·T/(2·L·(V_o + V_F − V)) (Erickson & Maksimović, *Fundamentals of Power Electronics*,
    /// 3rd ed., ch. 5, with the drop of the diode).
    #[test]
    fn a_light_load_with_a_large_capacitor() {
        // D, L (H), C (F), R (Ω), r_off (Ω). In this order: a small residual far away; a transient of many
        // periods that hardly moves, while half the Newton step leads on; a first correction that brings
        // little; losses that follow the last step more than `loss_tol` allows.
        for (d, l, cap, r, r_off) in [
            (0.3496, 427.1e-6, 4.558e-3, 8646.0, 1e9),
            (0.06232, 39.323e-6, 2.0835e-3, 3235.9, 1e9),
            (0.078, 272.0e-6, 2.6693e-3, 17636.0, 1e7),
            (0.35, 200e-6, 20e-3, 20e3, 1e9),
        ] {
            let (v, v_f) = (50.0, 0.8);
            let mut c = Circuit::new();
            let [p, x, sw, o] = ["p", "x", "sw", "o"].map(|n| c.add_node(n));
            c.voltage_source("V", p, NodeId::GROUND, Waveform::Dc { value: v })
                .resistor("Rl", p, x, 0.05)
                .inductor("L", x, sw, l, 0.0)
                .switch("S", sw, NodeId::GROUND, 10e-3, r_off, Pwm::new(1.0 / T, d))
                .diode("D", sw, o, 20e-3, r_off, v_f)
                .capacitor("C", o, NodeId::GROUND, cap, 0.0)
                .resistor("R", o, NodeId::GROUND, r);
            let mut options = PeriodicOptions::new(PeriodicMode::Shooting, T / 200.0);
            options.ss_tol = 1e-6;
            let s = periodic_steady_state(&c, T, None, &options).unwrap();
            let (half, k) = (0.5 * (v - v_f), (v * d).powi(2) * T * r / (2.0 * l));
            let want = half + (half * half + k).sqrt();
            // The formula leaves out the resistances, 80 mΩ at a peak current of up to 0.9 A,
            // and the leakage of the diode, at most 6 µA of 5.6 mA.
            assert!(
                (s.x0[1] / want - 1.0).abs() < 1e-3,
                "{d}: {} {want}",
                s.x0[1]
            );
        }
    }

    /// Clamping circuit: a sine Â·sin(ωt) in series with a capacitor, and a diode to ground. The
    /// capacitor charges until the diode only just conducts, v_C = Â − V_F; the residual has no slope
    /// there. (The leakage of the diode discharges C by 1e-10 V per period, below the tolerance.)
    #[test]
    fn a_diode_that_just_does_not_conduct() {
        let mut c = Circuit::new();
        let [a, b, k] = ["a", "b", "k"].map(|n| c.add_node(n));
        let sine = Waveform::Sine {
            offset: 0.0,
            amplitude: 10.0,
            f: 1.0 / T,
            phase: 0.0,
        };
        c.voltage_source("V", a, NodeId::GROUND, sine)
            .capacitor("C", a, b, 1e-6, 0.0)
            .resistor("R", b, k, 2.0)
            .diode("D", k, NodeId::GROUND, 1e-3, 1e12, 0.7);
        let o = PeriodicOptions::new(PeriodicMode::Shooting, T / 100.0);
        let s = periodic_steady_state(&c, T, None, &o).unwrap();
        assert!((s.x0[0] - 9.3).abs() < 0.01, "{}", s.x0[0]);
        assert!(s.newton_iterations <= 12, "{}", s.newton_iterations);
    }
}
