//! Periodic steady state (PSS) of switched circuits: brute-force period integration and Newton
//! shooting (simulation mode 3).
//!
//! The state x is the vector of capacitor voltages (V) and inductor currents (A) in the order of
//! [`SwitchingResult::state_elements`]. One period integration Φ(x₀) = x(T; x₀) is a
//! [`Circuit::switching_transient`] run over [0, T] from x₀. The circuit must be T-periodic
//! (every gate signal and source repeats with period T, counted from t = 0). The periodic
//! steady state is the fixed point x₀ = Φ(x₀).
//!
//! **Brute force** ([`PeriodicMode::BruteForce`]): x_{k+1} = Φ(x_k) until the convergence test
//! below holds. The error decays like ρ^k with ρ the spectral radius of the monodromy matrix
//! M = ∂Φ/∂x₀, i.e. like e^(−t/τ) with the slowest time constant τ of the circuit, so lightly
//! damped circuits need many periods.
//!
//! **Shooting** ([`PeriodicMode::Shooting`]): Newton's method on F(x₀) = Φ(x₀) − x₀ = 0,
//! (M − I)·Δx = −F, x₀ ← x₀ + λ·Δx (Aprille & Trick, "Steady-state analysis of nonlinear
//! circuits with periodic inputs", Proc. IEEE 60(1), 1972; Kundert, White,
//! Sangiovanni-Vincentelli, *Steady-State Methods for Simulating Analog and Microwave
//! Circuits*, Kluwer 1990, ch. 5). Its convergence does not depend on τ.
//!
//! - **Monodromy matrix by finite differences** (choice): column j of M is
//!   (Φ(x₀ + δ_j·e_j) − Φ(x₀))/δ_j with δ_j = 1e-5·max(|x₀,j|, 1), one extra period integration
//!   per state. Within one switching sequence the piecewise-linear circuit is affine in x₀
//!   (Φ(x₀) = M·x₀ + b with M the product of the segment transition matrices), so the
//!   difference quotient is exact up to the integration noise and Newton converges in one step
//!   in CCM. With state-dependent events (diode turn-off in DCM) the event instants move
//!   smoothly with x₀ and Newton converges quadratically near the solution. The exact
//!   per-segment Jacobian (product of the segment transition matrices plus event-time
//!   saltation terms) would need the internals of every step and event of the engine; finite
//!   differences reuse the engine unchanged at the cost of `n` extra integrations per Newton
//!   iteration, which is small for converter templates (2 states for the buck, 3 for the B6).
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
use super::{Circuit, SwitchingOptions, SwitchingResult};
use crate::{Error, Result};

/// Maximum number of step halvings of one Newton step.
pub const MAX_LINE_SEARCH: usize = 4;

/// Relative finite-difference perturbation of the monodromy columns (dimensionless).
const FD_EPS: f64 = 1e-5;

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

struct Integrator<'c> {
    c: &'c Circuit,
    opts: SwitchingOptions,
    count: usize,
}

impl Integrator<'_> {
    /// One period from `x0`; waveforms recorded only with `record`.
    fn run(&mut self, x0: &[f64], record: bool) -> Result<SwitchingResult> {
        self.count += 1;
        let opts = SwitchingOptions {
            record_from: if record {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            },
            ..self.opts
        };
        self.c.switching_transient(&opts, Some(x0))
    }

    fn dissipated(&self, res: &SwitchingResult) -> Result<f64> {
        let t = self.opts.t_stop;
        Ok(circuit_losses(self.c, res, (0.0, t), &[], &[])?
            .power
            .p_dissipated)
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
    opts.validate()?;
    if !(period.is_finite() && period > 0.0) {
        return Err(Error::InvalidParameter(format!(
            "period = {period} s must be finite and > 0"
        )));
    }
    let sw = SwitchingOptions {
        rel_tol: opts.rel_tol,
        abs_tol: opts.abs_tol,
        ..SwitchingOptions::new(period, opts.h_max.min(period))
    };
    let mut int = Integrator {
        c,
        opts: sw,
        count: 0,
    };
    let x_start: Vec<f64> = match x0 {
        Some(x) => x.to_vec(),
        None => initial_state(c),
    };
    // Validates the circuit and x0.
    let first = int.run(&x_start, true)?;
    match opts.mode {
        PeriodicMode::BruteForce => brute_force(&mut int, x_start, first, opts),
        PeriodicMode::Shooting => shooting(&mut int, x_start, first, opts),
    }
}

/// `v0`/`i0` of the capacitors and inductors in element order.
fn initial_state(c: &Circuit) -> Vec<f64> {
    use super::ElementKind;
    c.elements
        .iter()
        .filter_map(|e| match e.kind {
            ElementKind::Capacitor { v0, .. } => Some(v0),
            ElementKind::Inductor { i0, .. } => Some(i0),
            _ => None,
        })
        .collect()
}

fn brute_force(
    int: &mut Integrator,
    mut x: Vec<f64>,
    mut w: SwitchingResult,
    opts: &PeriodicOptions,
) -> Result<PeriodicSolution> {
    let mut p = int.dissipated(&w)?;
    let mut prev: Option<(Vec<f64>, SwitchingResult, f64, f64)> = None;
    loop {
        let r = scaled_residual(&x, &w.final_state);
        if let Some((px, pw, pr, pp)) = prev.take() {
            let dp = relative_change(pp, p);
            if pr <= opts.ss_tol && dp <= opts.loss_tol {
                return Ok(PeriodicSolution {
                    period: int.opts.t_stop,
                    x0: px,
                    waveforms: pw,
                    residual: pr,
                    loss_change: dp,
                    newton_iterations: 0,
                    period_integrations: int.count,
                });
            }
        }
        if int.count >= opts.max_periods {
            return Err(Error::NoConvergence {
                iterations: int.count,
            });
        }
        let x_next = w.final_state.clone();
        let w_next = int.run(&x_next, true)?;
        let p_next = int.dissipated(&w_next)?;
        prev = Some((x, w, r, p));
        x = x_next;
        w = w_next;
        p = p_next;
    }
}

fn shooting(
    int: &mut Integrator,
    mut x: Vec<f64>,
    mut w: SwitchingResult,
    opts: &PeriodicOptions,
) -> Result<PeriodicSolution> {
    let n = x.len();
    let mut r = scaled_residual(&x, &w.final_state);
    let mut newton = 0;
    loop {
        if r <= opts.ss_tol {
            // Loss check on the next period.
            let w2 = int.run(&w.final_state, true)?;
            let dp = relative_change(int.dissipated(&w)?, int.dissipated(&w2)?);
            if dp <= opts.loss_tol {
                return Ok(PeriodicSolution {
                    period: int.opts.t_stop,
                    x0: x,
                    waveforms: w,
                    residual: r,
                    loss_change: dp,
                    newton_iterations: newton,
                    period_integrations: int.count,
                });
            }
            x = w.final_state.clone();
            w = w2;
            r = scaled_residual(&x, &w.final_state);
            continue;
        }
        if newton >= opts.max_newton {
            return Err(Error::NoConvergence { iterations: newton });
        }
        newton += 1;
        // Monodromy matrix by finite differences; a = M − I (row-major).
        let fx: Vec<f64> = w.final_state.iter().zip(&x).map(|(a, b)| a - b).collect();
        let mut a = vec![0.0; n * n];
        for j in 0..n {
            let d = FD_EPS * x[j].abs().max(1.0);
            let mut xp = x.clone();
            xp[j] += d;
            let phi = int.run(&xp, false)?.final_state;
            for i in 0..n {
                let m = (phi[i] - w.final_state[i]) / d;
                a[i * n + j] = m - if i == j { 1.0 } else { 0.0 };
            }
        }
        let rhs: Vec<f64> = fx.iter().map(|v| -v).collect();
        let dx = Lu::factor(a, n)?.solve(&rhs)?;
        if dx.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite("Newton shooting step".into()));
        }
        let mut lambda = 1.0;
        let mut accepted = false;
        for _ in 0..=MAX_LINE_SEARCH {
            let xn: Vec<f64> = x.iter().zip(&dx).map(|(a, b)| a + lambda * b).collect();
            let wn = int.run(&xn, true)?;
            let rn = scaled_residual(&xn, &wn.final_state);
            if rn < r {
                (x, w, r) = (xn, wn, rn);
                accepted = true;
                break;
            }
            lambda *= 0.5;
        }
        if !accepted {
            for _ in 0..opts.fallback_periods {
                x = w.final_state.clone();
                w = int.run(&x, true)?;
            }
            r = scaled_residual(&x, &w.final_state);
        }
    }
}
