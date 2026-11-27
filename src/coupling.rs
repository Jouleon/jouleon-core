//! Electro-thermal coupling: losses depend on the junction temperature and the junction
//! temperature depends on the losses. Solved by fixed-point iteration.

use crate::{Error, Result};

/// Result of an electro-thermal fixed-point iteration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoupledResult {
    /// Junction temperature in °C.
    pub t_j: f64,
    /// Loss at that temperature in W.
    pub loss: f64,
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
