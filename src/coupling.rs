//! Electro-thermal coupling: losses depend on the junction temperature and the junction
//! temperature depends on the losses. Solved by fixed-point iteration.
//!
//! - [`solve_junction_temperature`]: one device with its own thermal path `R_th,ja`.
//! - [`solve_network_coupled`]: several devices in one [`ThermalNetwork`] (e.g. a shared heat
//!   sink, [`crate::thermal::SharedHeatsink`]), with damping and runaway detection.

use serde::{Deserialize, Serialize};

use crate::thermal::network::check_t_ambient;
use crate::thermal::ThermalNetwork;
use crate::{Error, Result};

/// Result of an electro-thermal fixed-point iteration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoupledResult {
    /// Junction temperature in °C.
    pub t_j: f64,
    /// Loss at that temperature in W.
    pub loss: f64,
    /// Number of fixed-point iterations.
    pub iterations: usize,
}

/// Iterates `T_j = T_a + R_th · P(T_j)` until the temperature changes less than `tol` K.
///
/// `loss_at` returns the loss in W for a junction temperature in °C. `r_th_ja` in K/W must be
/// finite and `≥ 0` (a negative resistance would let the junction run colder than ambient
/// while dissipating), `t_ambient` in °C finite and above −273.15 °C and `tol` in K finite and
/// `> 0`; otherwise [`Error::InvalidParameter`]. Thermal runaway and a non-finite loss show up
/// as [`Error::NoConvergence`].
///
/// The plain iteration is tried first. When it does not converge within `max_iter`
/// iterations, it is repeated with the damped update `T ← T + λ·(T_a + R_th·P(T) − T)` for
/// λ = 0.5, 0.25 and 0.1. Damping does not move the fixed point; it makes the iteration
/// converge when the loss falls steeply with temperature (loop gain `R_th·dP/dT < −1`, where
/// the plain iteration oscillates), as long as `R_th·dP/dT > 1 − 2/λ`. A runaway
/// (`R_th·dP/dT > 1`) diverges at every λ and stays an error. `iterations` counts all
/// iterations, including those of failed attempts; a failure costs up to `4·max_iter` loss
/// evaluations, while [`Error::NoConvergence`] reports `max_iter` (the limit per attempt).
pub fn solve_junction_temperature(
    loss_at: impl Fn(f64) -> f64,
    r_th_ja: f64,
    t_ambient: f64,
    tol: f64,
    max_iter: usize,
) -> Result<CoupledResult> {
    check_thermal_inputs(r_th_ja, t_ambient)?;
    if !(tol.is_finite() && tol > 0.0) {
        return Err(Error::InvalidParameter(format!(
            "tolerance tol = {tol} K must be finite and > 0"
        )));
    }
    let mut total = 0;
    for damping in [1.0, 0.5, 0.25, 0.1] {
        let mut t_j = t_ambient;
        for _ in 0..max_iter {
            total += 1;
            let loss = loss_at(t_j);
            let next = t_ambient + r_th_ja * loss;
            if !next.is_finite() {
                break;
            }
            if (next - t_j).abs() < tol {
                let loss = loss_at(next);
                if !loss.is_finite() {
                    break;
                }
                return Ok(CoupledResult {
                    t_j: next,
                    loss,
                    iterations: total,
                });
            }
            if damping == 1.0 {
                // Plain iteration exactly as before damping existed.
                t_j = next;
            } else {
                t_j += damping * (next - t_j);
            }
        }
    }
    Err(Error::NoConvergence {
        iterations: max_iter,
    })
}

/// Checks a single-device thermal path: `r_th_ja` in K/W finite and `≥ 0`, `t_ambient` in °C
/// finite and above −273.15 °C.
pub(crate) fn check_thermal_inputs(r_th_ja: f64, t_ambient: f64) -> Result<()> {
    if !(r_th_ja.is_finite() && r_th_ja >= 0.0) {
        return Err(Error::InvalidParameter(format!(
            "thermal resistance r_th_ja = {r_th_ja} K/W must be finite and >= 0"
        )));
    }
    check_t_ambient(t_ambient)
}

/// Options of the multi-device fixed-point iteration [`solve_network_coupled`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FixedPointOptions {
    /// Stop when the undamped residual `max_k |T_a + (Z·P(T_j))_k − T_j,k| < tol`, in K
    /// (finite, `> 0`). Default 1e-6 K. This is not the error of the solution: for a loop gain
    /// ρ < 1 (see [`solve_network_coupled`]) the distance to the exact fixed point can be up to
    /// `ρ/(1 − ρ)·tol` (contraction estimate), e.g. about 1000·tol at ρ = 0.999.
    pub tol: f64,
    /// Maximum number of iterations (`≥ 1`). Default 500. Strong damping needs more
    /// iterations (the convergence rate is `1 − λ·(1 − μ)` per iteration).
    pub max_iter: usize,
    /// Relaxation factor λ in (0, 1]: `T_j ← T_j + λ·(T_a + Z·P(T_j) − T_j)`. 1 is the plain
    /// fixed point. Damping multiplies an eigenvalue μ of the loop gain `Z·∂P/∂T_j` into
    /// `1 − λ + λ·μ` for the iteration. It therefore helps only for `μ < −1` (negative
    /// temperature coefficient, oscillating iteration). For positive temperature coefficients
    /// (`∂P_k/∂T_j ≥ 0`) the matrix `Z·∂P/∂T_j` is entrywise `≥ 0`, because `Z` is a principal
    /// block of the inverse of the M-matrix `G`, so its dominant eigenvalue is real and equal
    /// to the spectral radius ρ (Perron–Frobenius). Then `1 − λ + λ·ρ ≥ 1` for ρ ≥ 1, and no
    /// damping makes a runaway converge. Default 1.
    pub damping: f64,
    /// Upper temperature limit in °C (finite, above ambient). Default 1000 °C, far above any
    /// rated T_j, so that hot but stable results are still returned and judged by the caller.
    /// See [`solve_network_coupled`] for the error an iterate above it gives.
    pub t_j_max: f64,
}

impl Default for FixedPointOptions {
    fn default() -> Self {
        Self {
            tol: 1e-6,
            max_iter: 500,
            damping: 1.0,
            t_j_max: 1000.0,
        }
    }
}

/// Result of [`solve_network_coupled`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NetworkCoupledResult {
    /// Junction temperature per device in °C (same order as `device_nodes`).
    pub t_j: Vec<f64>,
    /// Loss per device in W, evaluated by the last call of the loss function (at temperatures
    /// within `tol` of `t_j`); `t_j` are the temperatures of exactly these losses.
    pub losses: Vec<f64>,
    /// Temperature of every network node in °C for these losses.
    pub node_temperatures: Vec<f64>,
    /// Number of fixed-point iterations.
    pub iterations: usize,
}

/// Number of consecutive iterations with a Collatz–Wielandt lower bound ≥ 1 that
/// [`solve_network_coupled`] needs before it reports runaway (guards against a single
/// iteration of a strongly curved loss model).
const RUNAWAY_GROWTH_ITERATIONS: usize = 5;

/// Electro-thermal steady state of several devices in one thermal network.
///
/// Device `k` dissipates `P_k` in W at node `device_nodes[k]`; `loss_at(T_j)` returns all
/// device losses in W for all junction temperatures in °C (so a loss may depend on another
/// device's temperature). With the transfer resistances `Z` (K/W, see
/// [`ThermalNetwork::transfer_resistances`]) the steady state satisfies
/// `T_j = T_a + Z · P(T_j)` (superposition in the linear network), solved by the damped
/// fixed-point iteration `T_j ← T_j + λ·(T_a + Z·P(T_j) − T_j)` from `T_j = T_a`.
/// It converges when the loop gain `ρ(Z · ∂P/∂T_j) < 1` (Banach fixed-point theorem); for a
/// single device with `P = P_0·(1 + α·(T − 25 °C))` that is the classic stability condition
/// `R_th·P_0·α < 1`.
///
/// With λ = 1 and a residual that at least halves from one iteration to the next, the steps are
/// Anderson-accelerated (secant steps for one device), which saves loss evaluations: each can
/// be a whole circuit simulation. A slower iteration is never accelerated, so that near a runaway the
/// steps are plain ones.
///
/// # Runaway detection
///
/// For losses that rise with temperature the iteration map is order preserving, so the
/// iterates rise monotonically from `T_a` and either converge or grow without bound. Two
/// tests report [`Error::ThermalRunaway`] for such a rising device:
///
/// 1. **Growth test.** Let `d = T_j,n − T_j,n−1` be the last step and
///    `e = F(T_j,n) − F(T_j,n−1)` the change of the undamped target `F(T) = T_a + Z·P(T)`.
///    Then `e = B·d` with the secant (mean-value) loop-gain matrix `B`, which is entrywise
///    `≥ 0` for positive temperature coefficients. If `e ≥ d` componentwise with `d ≥ 0`,
///    `d ≠ 0`, then `ρ(B) ≥ 1` (Collatz–Wielandt bound for non-negative matrices: `B·x ≥ x`,
///    `x ≥ 0`, `x ≠ 0` ⇒ `ρ(B) ≥ 1`; R. A. Horn, C. R. Johnson, "Matrix Analysis", 2nd ed.,
///    Cambridge 2013, §8.1). When this holds for five consecutive iterations
///    (`RUNAWAY_GROWTH_ITERATIONS`) the iteration cannot converge at any damping. For a
///    linear or convex loss model a stable problem (ρ < 1 at the fixed point) never passes
///    this test, because the secant gain below the fixed point is at most the gain there.
/// 2. **Limit test.** The target of a device that has risen in every iteration so far
///    exceeds `options.t_j_max`: runaway, or a steady state above the limit.
///
/// A target above `t_j_max` for a device that has fallen in some iteration (oscillating
/// divergence, e.g. a negative temperature coefficient with `μ < −1` and too little damping)
/// and a target below −273.15 °C give [`Error::NoConvergence`], not `ThermalRunaway`.
///
/// # Errors
///
/// [`Error::ThermalRunaway`] (above), [`Error::NoConvergence`] for oscillating divergence or
/// after `options.max_iter` iterations, [`Error::InvalidParameter`] for bad options or a loss
/// vector of the wrong length or with non-finite entries, and errors of `loss_at` are passed
/// through. Never NaN.
pub fn solve_network_coupled(
    network: &ThermalNetwork,
    device_nodes: &[usize],
    mut loss_at: impl FnMut(&[f64]) -> Result<Vec<f64>>,
    t_ambient: f64,
    options: &FixedPointOptions,
) -> Result<NetworkCoupledResult> {
    check_t_ambient(t_ambient)?;
    let o = options;
    if !(o.tol.is_finite() && o.tol > 0.0)
        || o.max_iter == 0
        || !(o.damping > 0.0 && o.damping <= 1.0)
        || !(o.t_j_max.is_finite() && o.t_j_max > t_ambient)
    {
        return Err(Error::InvalidParameter(format!(
            "fixed-point options {o:?}: need tol > 0 K, max_iter >= 1, 0 < damping <= 1, \
             finite t_j_max above t_ambient = {t_ambient} °C"
        )));
    }
    let nd = device_nodes.len();
    // z[i][k]: rise at node i per watt in device k.
    let z = network.transfer_resistances(device_nodes)?;
    // Temperatures without device losses: ambient, or that of fixed temperatures and constant sources.
    let idle = network.idle_temperatures(t_ambient)?;
    let node_t = |p: &[f64]| -> Vec<f64> {
        z.iter()
            .zip(&idle)
            .map(|(row, t)| t + row.iter().zip(p).map(|(a, b)| a * b).sum::<f64>())
            .collect()
    };
    let mut eval = |t: &[f64]| -> Result<Vec<f64>> {
        let p = loss_at(t)?;
        if p.len() != nd {
            return Err(Error::InvalidParameter(format!(
                "loss function returned {} values for {nd} devices",
                p.len()
            )));
        }
        if let Some(k) = p.iter().position(|x| !x.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "loss of device {k} is {} W at T_j = {} °C",
                p[k], t[k]
            )));
        }
        Ok(p)
    };
    // rising[k]: device k has never moved down (target ≥ iterate in every iteration so far).
    let mut rising = vec![true; nd];
    let bounds = |t: &[f64], rising: &[bool], iterations: usize| -> Result<()> {
        for (k, &x) in t.iter().enumerate() {
            if x.is_nan() || x < -273.15 {
                return Err(Error::NoConvergence { iterations });
            }
            if x > o.t_j_max {
                return Err(if rising[k] {
                    Error::ThermalRunaway { device: k, t_j: x }
                } else {
                    Error::NoConvergence { iterations }
                });
            }
        }
        Ok(())
    };

    let mut t_j: Vec<f64> = device_nodes.iter().map(|&n| idle[n]).collect();
    let mut prev: Option<(Vec<f64>, Vec<f64>)> = None; // (iterate, target) of the last iteration
    let mut growth = 0usize;
    let mut acceleration = Acceleration::default();
    for iterations in 1..=o.max_iter {
        let p = eval(&t_j)?;
        let all = node_t(&p);
        let target: Vec<f64> = device_nodes.iter().map(|&n| all[n]).collect();
        for (r, (tg, t)) in rising.iter_mut().zip(target.iter().zip(&t_j)) {
            *r &= tg >= t;
        }
        bounds(&target, &rising, iterations)?;
        let residual = target
            .iter()
            .zip(&t_j)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        if residual < o.tol {
            // `target` belongs to the losses `p`; another evaluation at `target` would move it by
            // less than the loop gain times `tol` and can cost a whole circuit simulation.
            return Ok(NetworkCoupledResult {
                t_j: target,
                losses: p,
                node_temperatures: all,
                iterations,
            });
        }
        // Growth test (Collatz–Wielandt lower bound of the loop gain ≥ 1).
        if let Some((t_prev, f_prev)) = &prev {
            if collatz_wielandt_at_least_one(&t_j, t_prev, &target, f_prev) {
                growth += 1;
            } else {
                growth = 0;
            }
            if growth >= RUNAWAY_GROWTH_ITERATIONS {
                let (device, t) = target
                    .iter()
                    .copied()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap_or((0, t_ambient));
                return Err(Error::ThermalRunaway { device, t_j: t });
            }
        }
        let accelerated = (o.damping == 1.0)
            .then(|| acceleration.next(&t_j, &target, residual))
            .flatten()
            .filter(|t| t.iter().all(|&x| x > -273.15 && x <= o.t_j_max));
        let t_next: Vec<f64> = accelerated.unwrap_or_else(|| {
            t_j.iter()
                .zip(&target)
                .map(|(t, tg)| t + o.damping * (tg - t))
                .collect()
        });
        prev = Some((std::mem::replace(&mut t_j, t_next), target));
    }
    Err(Error::NoConvergence {
        iterations: o.max_iter,
    })
}

/// Number of earlier iterations [`Acceleration`] uses at most.
const ACCELERATION_DEPTH: usize = 3;

/// Largest ratio of two successive residuals with which [`Acceleration`] acts. A slower
/// iteration (loop gain near 1) stays the plain one. The growth test of [`solve_network_coupled`] holds
/// for any two iterates; and since it means residuals that do not fall while the devices heat up, the
/// steps between the five in a row that it needs are plain ones.
const ACCELERATION_MAX_RATIO: f64 = 0.5;

/// Anderson acceleration of the fixed-point iteration T ← F(T) (type II; D. G. Anderson,
/// "Iterative Procedures for Nonlinear Integral Equations", J. ACM 12 (1965) 547; H. F. Walker,
/// P. Ni, "Anderson Acceleration for Fixed-Point Iterations", SIAM J. Numer. Anal. 49 (2011)
/// 1715, eq. (2.2)): with r = F(T) − T and the differences ΔR, ΔF to the earlier iterations,
/// γ minimises ‖r − ΔR·γ‖₂ and the next iterate is F(T) − ΔF·γ. For one device this is the
/// secant method. The fixed point stays the same; only the way to it is shorter.
#[derive(Default)]
struct Acceleration {
    /// (target F(T), residual F(T) − T) of the earlier iterations, oldest first, in °C and K.
    history: Vec<(Vec<f64>, Vec<f64>)>,
    /// max|F(T) − T| of the last iteration in K.
    residual: f64,
}

impl Acceleration {
    /// Next iterate in °C from the iterate `t` and its target `f` (°C) with max|f − t| =
    /// `residual` (K), or `None` for the plain step: at the start, when the residual has not
    /// fallen enough ([`ACCELERATION_MAX_RATIO`]; the history starts again) and when the
    /// correction of the plain step is larger than the residual (the geometric series of a
    /// loop gain ≤ 0.5 adds at most that).
    fn next(&mut self, t: &[f64], f: &[f64], residual: f64) -> Option<Vec<f64>> {
        let r: Vec<f64> = f.iter().zip(t).map(|(a, b)| a - b).collect();
        if residual > ACCELERATION_MAX_RATIO * self.residual {
            self.history.clear();
        }
        self.residual = residual;
        let norm2 = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>();
        // Gram–Schmidt on the columns of ΔR, newest first, with the same operations on ΔF.
        let mut basis: Vec<(Vec<f64>, Vec<f64>, f64)> = Vec::new();
        let (mut rest, mut step) = (r.clone(), vec![0.0; f.len()]);
        for (f_old, r_old) in self.history.iter().rev() {
            let mut dr: Vec<f64> = r.iter().zip(r_old).map(|(a, b)| a - b).collect();
            let mut df: Vec<f64> = f.iter().zip(f_old).map(|(a, b)| a - b).collect();
            let before = norm2(&dr);
            for (q, g, qq) in &basis {
                let c = dr.iter().zip(q).map(|(a, b)| a * b).sum::<f64>() / qq;
                dr.iter_mut().zip(q).for_each(|(x, y)| *x -= c * y);
                df.iter_mut().zip(g).for_each(|(x, y)| *x -= c * y);
            }
            let qq = norm2(&dr);
            // Dependent on the newer ones (devices that behave alike): no new information.
            if qq.is_nan() || qq <= 1e-8 * before {
                continue;
            }
            let c = rest.iter().zip(&dr).map(|(a, b)| a * b).sum::<f64>() / qq;
            rest.iter_mut().zip(&dr).for_each(|(x, y)| *x -= c * y);
            step.iter_mut().zip(&df).for_each(|(x, y)| *x -= c * y);
            basis.push((dr, df, qq));
        }
        if self.history.len() == ACCELERATION_DEPTH {
            self.history.remove(0);
        }
        self.history.push((f.to_vec(), r));
        let size = step.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
        (!basis.is_empty() && size <= residual)
            .then(|| f.iter().zip(&step).map(|(a, b)| a + b).collect())
    }
}

/// True when the step `d = t − t_prev` is non-negative and non-zero and every component with
/// `d_k > 0` has `f_k − f_prev_k ≥ d_k` (Collatz–Wielandt lower bound of the secant loop
/// gain ≥ 1); a component with `d_k = 0` must not have a falling target.
fn collatz_wielandt_at_least_one(t: &[f64], t_prev: &[f64], f: &[f64], f_prev: &[f64]) -> bool {
    let mut any = false;
    for k in 0..t.len() {
        let d = t[k] - t_prev[k];
        let e = f[k] - f_prev[k];
        if d < 0.0 || e < 0.0 {
            return false;
        }
        if d > 0.0 {
            any = true;
            if e < d {
                return false;
            }
        }
    }
    any
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_closed_form() {
        // P(T) = P0 · (1 + α (T − 25)), T = Ta + R P(T)  ⇒  T = (Ta + R P0 (1 − 25α)) / (1 − R P0 α)
        let (p0, alpha, r, ta) = (10.0, 0.005, 2.0, 40.0);
        let res = solve_junction_temperature(|t| p0 * (1.0 + alpha * (t - 25.0)), r, ta, 1e-9, 200)
            .unwrap();
        let exact = (ta + r * p0 * (1.0 - 25.0 * alpha)) / (1.0 - r * p0 * alpha);
        assert!((res.t_j - exact).abs() < 1e-6, "{} vs {}", res.t_j, exact);
    }

    #[test]
    fn steeply_falling_loss_converges_with_damping() {
        // P(T) = P0 − c·(T − T_a) with R_th·c = 3: the plain iteration multiplies the error by
        // −3 per step and diverges, the damped one converges. Closed-form fixed point:
        // T − T_a = R_th·P0 / (1 + R_th·c) = 2·12/(1 + 3) = 6 K.
        let (p0, c, r, t_a) = (12.0, 1.5, 2.0, 40.0);
        let res = solve_junction_temperature(|t| p0 - c * (t - t_a), r, t_a, 1e-9, 200).unwrap();
        assert!((res.t_j - (t_a + 6.0)).abs() < 1e-8, "{res:?}");
        assert!((res.loss - (p0 - c * 6.0)).abs() < 1e-8, "{res:?}");
        // The plain iteration alone fails: one attempt of 200 steps was not enough.
        assert!(res.iterations > 200, "{res:?}");
        // R_th·c = 2.5: λ = 0.5 gives the error factor 1 − 0.5·3.5 = −0.75, so the damped
        // iteration converges over many steps. ΔT = R_th·P0/(1 + R_th·c) = 2·12/3.5 K.
        let c = 1.25;
        let res = solve_junction_temperature(|t| p0 - c * (t - t_a), r, t_a, 1e-9, 200).unwrap();
        let dt = r * p0 / (1.0 + r * c);
        assert!((res.t_j - (t_a + dt)).abs() < 1e-8, "{res:?}");
        assert!(res.iterations > 210, "{res:?}");
    }

    /// Two devices that heat each other, P_k = P_0,k·(1 + α_k·(T_k − 25)): the exact fixed point
    /// is a linear system of two equations (Cramer's rule). The accelerated iteration needs
    /// about half of the ≥ 9 plain ones (loop gain about 0.17: 50 K·0.17^n < 1e-6 K gives
    /// n ≥ 10), ends with temperatures that belong to its losses and calls the loss function
    /// once per iteration.
    #[test]
    fn accelerated_network_iteration_hits_the_linear_solution() {
        let (p0, a, t_a) = ([20.0, 35.0], [0.006, 0.004], 40.0);
        let (r_jc, r_sa) = ([0.6, 0.4], 0.5);
        let mut net = ThermalNetwork::new(3);
        net.add_resistance(Some(0), Some(2), r_jc[0]).unwrap();
        net.add_resistance(Some(1), Some(2), r_jc[1]).unwrap();
        net.add_resistance(Some(2), None, r_sa).unwrap();
        let mut calls = 0;
        let r = solve_network_coupled(
            &net,
            &[0, 1],
            |t| {
                calls += 1;
                Ok((0..2)
                    .map(|k| p0[k] * (1.0 + a[k] * (t[k] - 25.0)))
                    .collect())
            },
            t_a,
            &FixedPointOptions::default(),
        )
        .unwrap();
        // T_k − Σ_m z_km·P_0m·α_m·T_m = T_a + Σ_m z_km·P_0m·(1 − 25·α_m).
        let z = |k: usize, m: usize| r_sa + if k == m { r_jc[k] } else { 0.0 };
        let g = |k: usize, m: usize| f64::from(u8::from(k == m)) - z(k, m) * p0[m] * a[m];
        let b = |k: usize| {
            t_a + (0..2)
                .map(|m| z(k, m) * p0[m] * (1.0 - 25.0 * a[m]))
                .sum::<f64>()
        };
        let det = g(0, 0) * g(1, 1) - g(0, 1) * g(1, 0);
        let want = [
            (b(0) * g(1, 1) - g(0, 1) * b(1)) / det,
            (g(0, 0) * b(1) - g(1, 0) * b(0)) / det,
        ];
        for k in 0..2 {
            assert!((r.t_j[k] - want[k]).abs() < 1e-6, "{r:?} {want:?}");
            let own = t_a + z(k, 0) * r.losses[0] + z(k, 1) * r.losses[1];
            assert!((r.t_j[k] - own).abs() < 1e-10, "{r:?}");
        }
        assert_eq!(calls, r.iterations);
        assert!(r.iterations <= 6, "{r:?}");
    }

    /// A stable steady state above the limit `t_j_max` is still reported as runaway of the
    /// device that rises, also with accelerated steps.
    #[test]
    fn acceleration_does_not_hide_the_temperature_limit() {
        // T = 40 + 300·(1 + 0.001·(T − 25)) has the solution (40 + 292.5)/0.7 = 475 °C.
        let mut net = ThermalNetwork::new(1);
        net.add_resistance(Some(0), None, 3.0).unwrap();
        let solve = |t_j_max| {
            solve_network_coupled(
                &net,
                &[0],
                |t| Ok(vec![100.0 * (1.0 + 0.001 * (t[0] - 25.0))]),
                40.0,
                &FixedPointOptions {
                    t_j_max,
                    ..FixedPointOptions::default()
                },
            )
        };
        assert!((solve(480.0).unwrap().t_j[0] - 475.0).abs() < 1e-6);
        for limit in [474.9, 470.0, 400.0] {
            let e = solve(limit);
            assert!(
                matches!(e, Err(Error::ThermalRunaway { device: 0, .. })),
                "{limit}: {e:?}"
            );
        }
    }

    #[test]
    fn thermal_runaway_is_reported() {
        let res =
            solve_junction_temperature(|t| 10.0 * (1.0 + 0.1 * (t - 25.0)), 2.0, 25.0, 1e-6, 100);
        assert!(matches!(res, Err(Error::NoConvergence { .. })));
    }

    #[test]
    fn invalid_thermal_inputs_are_rejected() {
        let p = |_t: f64| 1.0;
        for (r, ta, tol) in [
            (-1.0, 25.0, 1e-6),
            (f64::NAN, 25.0, 1e-6),
            (f64::INFINITY, 25.0, 1e-6),
            (1.0, f64::NAN, 1e-6),
            (1.0, -300.0, 1e-6),
            (1.0, 25.0, 0.0),
            (1.0, 25.0, f64::NAN),
        ] {
            let res = solve_junction_temperature(p, r, ta, tol, 10);
            assert!(
                matches!(res, Err(Error::InvalidParameter(_))),
                "{r} {ta} {tol}"
            );
        }
        // R_th = 0 (ideal cooling): T_j = T_a.
        let res = solve_junction_temperature(p, 0.0, 25.0, 1e-6, 10).unwrap();
        assert_eq!(res.t_j, 25.0);
    }
}
