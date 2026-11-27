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
/// `loss_at` returns the loss in W for a junction temperature in °C. Thermal runaway shows up
/// as [`Error::NoConvergence`].
pub fn solve_junction_temperature(
    loss_at: impl Fn(f64) -> f64,
    r_th_ja: f64,
    t_ambient: f64,
    tol: f64,
    max_iter: usize,
) -> Result<CoupledResult> {
    let mut t_j = t_ambient;
    for iterations in 1..=max_iter {
        let loss = loss_at(t_j);
        let next = t_ambient + r_th_ja * loss;
        if !next.is_finite() {
            break;
        }
        if (next - t_j).abs() < tol {
            return Ok(CoupledResult {
                t_j: next,
                loss: loss_at(next),
                iterations,
            });
        }
        t_j = next;
    }
    Err(Error::NoConvergence {
        iterations: max_iter,
    })
}

/// Options of the multi-device fixed-point iteration [`solve_network_coupled`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FixedPointOptions {
    /// Stop when `max_k |T(P(T_j)) − T_j| < tol`, in K (finite, `> 0`). Default 1e-6 K.
    pub tol: f64,
    /// Maximum number of iterations (`≥ 1`). Default 500.
    pub max_iter: usize,
    /// Relaxation factor λ in (0, 1]: `T_j ← T_j + λ·(T(P(T_j)) − T_j)`. 1 is the plain
    /// fixed point. Damping does not hide runaway: for a loop gain ρ > 1 the damped iteration
    /// still diverges (its gain is 1 − λ + λ·ρ > 1). Default 1.
    pub damping: f64,
    /// Runaway limit for any junction temperature in °C (finite, above ambient). An iterate
    /// above it gives [`Error::ThermalRunaway`]. Default 1000 °C, far above any rated T_j, so
    /// that hot but stable results are still returned and judged by the caller.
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
    /// Loss per device in W, evaluated at the final iterate (within `tol` of `t_j`).
    pub losses: Vec<f64>,
    /// Temperature of every network node in °C for these losses.
    pub node_temperatures: Vec<f64>,
    /// Number of fixed-point iterations.
    pub iterations: usize,
}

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
/// Errors: [`Error::ThermalRunaway`] when an iterate exceeds `options.t_j_max`
/// (positive feedback, ρ ≥ 1), [`Error::NoConvergence`] after `options.max_iter`
/// iterations, [`Error::InvalidParameter`] for bad options or a loss vector of the wrong
/// length or with non-finite entries, and errors of `loss_at` are passed through. Never NaN.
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
    let node_t = |p: &[f64]| -> Vec<f64> {
        z.iter()
            .map(|row| t_ambient + row.iter().zip(p).map(|(a, b)| a * b).sum::<f64>())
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
    let runaway = |t: &[f64]| -> Result<()> {
        match t.iter().position(|x| x.is_nan() || *x > o.t_j_max) {
            Some(device) => Err(Error::ThermalRunaway {
                device,
                t_j: t[device],
            }),
            None => Ok(()),
        }
    };

    let mut t_j = vec![t_ambient; nd];
    for iterations in 1..=o.max_iter {
        let p = eval(&t_j)?;
        let all = node_t(&p);
        let target: Vec<f64> = device_nodes.iter().map(|&n| all[n]).collect();
        runaway(&target)?;
        let residual = target
            .iter()
            .zip(&t_j)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        if residual < o.tol {
            let losses = eval(&target)?;
            let node_temperatures = node_t(&losses);
            let t_j: Vec<f64> = device_nodes.iter().map(|&n| node_temperatures[n]).collect();
            runaway(&t_j)?;
            return Ok(NetworkCoupledResult {
                t_j,
                losses,
                node_temperatures,
                iterations,
            });
        }
        for (t, tgt) in t_j.iter_mut().zip(&target) {
            *t += o.damping * (tgt - *t);
        }
    }
    Err(Error::NoConvergence {
        iterations: o.max_iter,
    })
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
    fn thermal_runaway_is_reported() {
        let res =
            solve_junction_temperature(|t| 10.0 * (1.0 + 0.1 * (t - 25.0)), 2.0, 25.0, 1e-6, 100);
        assert!(matches!(res, Err(Error::NoConvergence { .. })));
    }
}
