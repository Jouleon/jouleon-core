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
//! - **Monodromy matrix by finite differences** (choice): column j of M is
//!   (Φ(x₀ + δ_j·e_j) − Φ(x₀))/δ_j with δ_j = √rel_tol·max(|x₀,j|, 1), one extra period
//!   integration per state (two with the backward check below). The step size control may choose a different step sequence for
//!   the perturbed run, which adds noise of the order of the LTE tolerance, ε ≈ rel_tol·|x|, to
//!   the difference; the quotient error ε/δ + |Φ″|·δ is smallest at δ ≈ √ε, hence √rel_tol
//!   (1e-2 for the default 1e-4). For the affine map of one switching sequence Φ″ = 0, so the
//!   large δ costs nothing; a Jacobian error only slows Newton down, it does not move the
//!   fixed point, which is defined by Φ itself. Forward and backward differences are
//!   compared; where they disagree the perturbation changes the switching sequence (a kink
//!   of the piecewise-smooth map, e.g. a buck near the CCM/DCM boundary, where a large δ in
//!   the capacitor voltage moves the inductor valley below zero) and δ is reduced (see
//!   `monodromy_column`); δ never falls below rel_tol·max(|x₀,j|, 1), where the
//!   integration noise of the order of rel_tol·|x| would dominate the quotient. Within one switching sequence the piecewise-linear circuit is affine in x₀
//!   (Φ(x₀) = M·x₀ + b with M the product of the segment transition matrices), so the
//!   difference quotient is exact up to the integration noise and Newton converges in one step
//!   in CCM. With state-dependent events (diode turn-off in DCM) the event instants move
//!   smoothly with x₀ and Newton converges quadratically near the solution. The cost of `n` extra
//!   integrations per Newton iteration is small for converter templates (2 states for the buck, 3
//!   for the B6).
//! - **Monodromy matrix from the state matrices:** with more than [`MAX_FD_STATES`] states, e.g. a
//!   circuit with an EMC filter and its parasitics, the matrix is the product of the segment
//!   transition matrices of the last run (module `monodromy`), which costs one integration for any
//!   number of states. Finite differences take over if a Newton step with it fails.
//! - **Damping:** if a full step does not reduce the scaled residual, λ is halved (up to
//!   [`MAX_LINE_SEARCH`] times). If that fails too, `fallback_periods` brute-force periods are
//!   integrated and Newton restarts from there.
//!
//! **Convergence** (both modes): the scaled residual
//! r = max_j |Φ_j(x₀) − x₀,j| / max(|x₀,j|, 1) (1 V or 1 A floor) is ≤ `ss_tol`, and the
//! dissipated power (resistors, switches, diodes; [`PowerBalance::p_dissipated`]) of two
//! consecutive periods changes by at most `loss_tol` relative. Otherwise
//! [`Error::NoConvergence`] with the number of Newton iterations (shooting) or periods (brute
//! force).
//!
//! [`PowerBalance::p_dissipated`]: super::losses::PowerBalance::p_dissipated

use serde::{Deserialize, Serialize};

use super::losses::circuit_losses;
use super::lu::Lu;
use super::monodromy::newton_matrix;
use super::{
    Circuit, Control, ElementKind, NodeId, Progress, SwitchingEvent, SwitchingOptions,
    SwitchingResult,
};
use crate::{Error, Result};

/// Maximum number of tenfold reductions of a finite-difference step that straddles a change
/// of the switching sequence.
pub const MAX_FD_REFINEMENTS: usize = 4;

/// Maximum number of step halvings of one Newton step.
pub const MAX_LINE_SEARCH: usize = 4;

/// Most states (count) for which the monodromy matrix always comes from finite differences.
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
    /// Shooting: brute-force periods integrated when a damped Newton step fails.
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
    /// inductor currents (A).
    pub x0: Vec<f64>,
    /// Waveforms of one period [0, T] from `x0`.
    pub waveforms: SwitchingResult,
    /// Scaled residual max_j |x_j(T) − x₀,j| / max(|x₀,j|, 1) of `waveforms` (dimensionless).
    pub residual: f64,
    /// Relative change of the dissipated power between the period of `waveforms` and the
    /// next one (dimensionless).
    pub loss_change: f64,
    /// Newton iterations (Jacobian evaluations); 0 for brute force.
    pub newton_iterations: usize,
    /// Number of one-period integrations used in total (base, finite-difference, line-search,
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
    observer: &'o mut dyn FnMut(Progress) -> Control,
}

/// Result of a check run over two periods.
struct Check {
    /// Second period, times shifted to [0, T].
    waveforms: SwitchingResult,
    /// State at T and 2T.
    x1: Vec<f64>,
    x2: Vec<f64>,
    /// Relative change of the dissipated power from the first to the second period.
    dp: f64,
}

impl Integrator<'_, '_> {
    fn period(&self) -> f64 {
        self.opts.t_stop
    }

    /// One switching run with `opts` from `x0` that counts as `periods` period integrations;
    /// progress is reported with the totals of the whole call.
    fn integrate(
        &mut self,
        opts: &SwitchingOptions,
        x0: &[f64],
        periods: usize,
    ) -> Result<SwitchingResult> {
        let (c, period, newton, t_p) = (self.c, self.count, self.newton, self.period());
        let base = period as f64 * t_p;
        let obs = &mut *self.observer;
        let mut wrap = |p: Progress| {
            obs(Progress {
                t_simulated: base + p.t_simulated,
                period: period + ((p.t_simulated / t_p) as usize).min(periods - 1),
                shooting_iteration: newton,
                ..p
            })
        };
        let res = c.switching_transient_observed(opts, Some(x0), &mut wrap)?;
        self.count += periods;
        Ok(res)
    }

    /// x(T; x0), nothing recorded.
    fn run(&mut self, x0: &[f64]) -> Result<Vec<f64>> {
        let opts = SwitchingOptions {
            record_from: f64::INFINITY,
            ..self.opts
        };
        Ok(self.integrate(&opts, x0, 1)?.final_state)
    }

    /// Two recorded periods from `x0`. The waveforms of the second period are returned, so
    /// that the switching events at its start (t = T, a gate edge of most converters) lie
    /// inside the run and are recorded; a run never reports an event at its own start.
    fn check(&mut self, x0: &[f64]) -> Result<Check> {
        let t = self.period();
        let opts = SwitchingOptions {
            t_stop: 2.0 * t,
            ..self.opts
        };
        let res = self.integrate(&opts, x0, 2)?;
        let p = |w: (f64, f64)| -> Result<f64> {
            Ok(circuit_losses(self.c, &res, w, &[], &[])?
                .power
                .p_dissipated)
        };
        let dp = relative_change(p((0.0, t))?, p((t, 2.0 * t))?);
        let k0 = res.times.partition_point(|&s| s < t);
        let x1: Vec<f64> = res
            .state_elements
            .iter()
            .map(|&j| state_value(self.c, &res, j, k0))
            .collect();
        let x2 = res.final_state.clone();
        let tail = |v: &Vec<Vec<f64>>| -> Vec<Vec<f64>> {
            v.iter()
                .map(|w| w.get(k0..).map_or_else(Vec::new, <[f64]>::to_vec))
                .collect()
        };
        let waveforms = SwitchingResult {
            times: res.times[k0..].iter().map(|s| s - t).collect(),
            node_voltages: tail(&res.node_voltages),
            element_currents: tail(&res.element_currents),
            on_states: res
                .on_states
                .iter()
                .map(|w| w.get(k0..).map_or_else(Vec::new, <[bool]>::to_vec))
                .collect(),
            events: res
                .events
                .iter()
                .filter(|e| e.t >= t)
                .map(|e| SwitchingEvent { t: e.t - t, ..*e })
                .collect(),
            final_state: x2.clone(),
            ..res
        };
        Ok(Check {
            waveforms,
            x1,
            x2,
            dp,
        })
    }
}

/// Capacitor voltage (V) or inductor current (A) of state element `j` at point `k` of `res`.
fn state_value(c: &Circuit, res: &SwitchingResult, j: usize, k: usize) -> f64 {
    match &c.elements[j].kind {
        kind if kind.is_capacitor() => {
            let v = |n: NodeId| n.0.checked_sub(1).map_or(0.0, |i| res.node_voltages[i][k]);
            v(c.elements[j].a) - v(c.elements[j].b)
        }
        _ => res.element_currents[j][k],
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

fn solution(int: &Integrator, chk: Check, newton: usize) -> PeriodicSolution {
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
        let x1 = int.run(&x)?;
        if scaled_residual(&x, &x1) <= opts.ss_tol {
            let chk = int.check(&x1)?;
            if scaled_residual(&chk.x1, &chk.x2) <= opts.ss_tol && chk.dp <= opts.loss_tol {
                return Ok(solution(int, chk, 0));
            }
            x = chk.x2;
        } else {
            x = x1;
        }
    }
}

fn shooting(
    int: &mut Integrator,
    mut x: Vec<f64>,
    opts: &PeriodicOptions,
) -> Result<PeriodicSolution> {
    let n = x.len();
    let mut phi = int.run(&x)?;
    let mut newton = 0;
    let mut from_matrices = n > MAX_FD_STATES;
    if from_matrices {
        // The start values may violate the law of a capacitor loop, the end of a period does not.
        x = phi;
        phi = int.run(&x)?;
    }
    let mut r = scaled_residual(&x, &phi);
    loop {
        if r <= opts.ss_tol {
            let chk = int.check(&x)?;
            if scaled_residual(&chk.x1, &chk.x2) <= opts.ss_tol && chk.dp <= opts.loss_tol {
                return Ok(solution(int, chk, newton));
            }
            x = chk.x2;
            phi = int.run(&x)?;
            r = scaled_residual(&x, &phi);
            if r <= opts.ss_tol {
                // Residual converged but the losses still drift: take Newton steps anyway.
                r = opts.ss_tol * (1.0 + f64::EPSILON);
            }
            continue;
        }
        if newton >= opts.max_newton {
            return Err(Error::NoConvergence { iterations: newton });
        }
        newton += 1;
        int.newton = newton;
        // M − I (row-major) with the monodromy matrix M.
        let exact = if from_matrices {
            let run = int.integrate(&int.opts.clone(), &x, 1)?;
            newton_matrix(int.c, &run).ok()
        } else {
            None
        };
        from_matrices = exact.is_some();
        let a = match exact {
            Some(m) => m,
            None => {
                let mut m = vec![0.0; n * n];
                for j in 0..n {
                    let col = monodromy_column(int, &x, &phi, j, opts.rel_tol)?;
                    for i in 0..n {
                        m[i * n + j] = col[i] - if i == j { 1.0 } else { 0.0 };
                    }
                }
                m
            }
        };
        let rhs: Vec<f64> = phi.iter().zip(&x).map(|(p, x)| x - p).collect();
        let dx = match Lu::factor_dense(a, n).and_then(|lu| lu.solve(&rhs)) {
            Ok(dx) if dx.iter().all(|v| v.is_finite()) => dx,
            _ if from_matrices => {
                from_matrices = false;
                continue;
            }
            Ok(_) => return Err(Error::NonFinite("Newton shooting step".into())),
            Err(e) => return Err(e),
        };
        let mut lambda = 1.0;
        let mut accepted = false;
        for _ in 0..=MAX_LINE_SEARCH {
            let xn: Vec<f64> = x.iter().zip(&dx).map(|(a, b)| a + lambda * b).collect();
            let pn = int.run(&xn)?;
            let rn = scaled_residual(&xn, &pn);
            if rn < r {
                (x, phi, r) = (xn, pn, rn);
                accepted = true;
                break;
            }
            lambda *= 0.5;
        }
        if !accepted && from_matrices {
            from_matrices = false;
        } else if !accepted {
            for _ in 0..opts.fallback_periods {
                x = phi;
                phi = int.run(&x)?;
            }
            r = scaled_residual(&x, &phi);
        }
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
        let pf = int.run(&xp)?;
        xp[j] = x[j] - d;
        let pb = int.run(&xp)?;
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
