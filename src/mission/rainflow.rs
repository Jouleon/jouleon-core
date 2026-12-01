//! Rainflow cycle counting per ASTM E1049-85 (reapproved 2017), "Standard Practices for
//! Cycle Counting in Fatigue Analysis", §5.4.4 (three-point method, history not assumed
//! repetitive).
//!
//! The signal is first reduced to its reversals (peaks and valleys; plateaus and points on a
//! monotone run are dropped). Then, with `S` the starting point and `X`, `Y` the most recent
//! and the previous range of the reversal stack:
//!
//! 1. Read the next reversal; at the end of data go to 6.
//! 2. With fewer than three points go to 1; otherwise form `X` and `Y`.
//! 3. If `X < Y` go to 1.
//! 4. If `Y` contains `S` go to 5; otherwise count `Y` as one cycle, discard both points of
//!    `Y` and go to 2.
//! 5. Count `Y` as a half cycle, discard the first point of `Y`, move `S` to the second
//!    point of `Y`, go to 2.
//! 6. Count every remaining range as a half cycle.

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// One counted cycle (or half cycle) of a temperature history.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RainflowCycle {
    /// Range (peak-to-valley swing) in the unit of the signal, e.g. ΔT_j in K.
    pub range: f64,
    /// Mean of the two reversals, e.g. T_j,mean in °C.
    pub mean: f64,
    /// 1.0 for a full cycle, 0.5 for a half cycle.
    pub count: f64,
}

/// Incremental reversal (turning point) extractor; feed it samples in time order.
#[derive(Debug, Clone, Default)]
pub(crate) struct Reversals {
    pts: Vec<f64>,
}

impl Reversals {
    pub(crate) fn push(&mut self, x: f64) {
        let n = self.pts.len();
        if n == 0 {
            self.pts.push(x);
            return;
        }
        let last = self.pts[n - 1];
        if x == last {
            return;
        }
        if n >= 2 {
            let prev = self.pts[n - 2];
            // Same direction as the last run: extend it.
            if (last - prev) * (x - last) > 0.0 {
                self.pts[n - 1] = x;
                return;
            }
        }
        self.pts.push(x);
    }

    pub(crate) fn into_vec(self) -> Vec<f64> {
        self.pts
    }
}

/// Peaks and valleys of `series` (first and last sample included; plateaus collapsed).
pub fn reversals(series: &[f64]) -> Vec<f64> {
    let mut r = Reversals::default();
    for &x in series {
        r.push(x);
    }
    r.into_vec()
}

fn cycle(a: f64, b: f64, count: f64) -> RainflowCycle {
    RainflowCycle {
        range: (a - b).abs(),
        mean: 0.5 * (a + b),
        count,
    }
}

/// Rainflow counting of `series` per ASTM E1049-85 §5.4.4 (module docs). Returns the cycles
/// in the order they are counted. Every sample must be finite ([`Error::InvalidParameter`]
/// otherwise); fewer than two reversals give no cycle.
pub fn rainflow(series: &[f64]) -> Result<Vec<RainflowCycle>> {
    if let Some(x) = series.iter().find(|x| !x.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "rainflow: non-finite sample {x}"
        )));
    }
    Ok(rainflow_reversals(&reversals(series)))
}

/// Rainflow counting of an already extracted reversal sequence (finite values).
pub(crate) fn rainflow_reversals(rev: &[f64]) -> Vec<RainflowCycle> {
    let mut out = Vec::new();
    let mut stack: Vec<f64> = Vec::with_capacity(rev.len().min(1024));
    for &x in rev {
        stack.push(x);
        while stack.len() >= 3 {
            let n = stack.len();
            let x_range = (stack[n - 1] - stack[n - 2]).abs();
            let y_range = (stack[n - 2] - stack[n - 3]).abs();
            if x_range < y_range {
                break;
            }
            if n == 3 {
                // Y contains the starting point S = stack[0].
                out.push(cycle(stack[0], stack[1], 0.5));
                stack.remove(0);
            } else {
                out.push(cycle(stack[n - 3], stack[n - 2], 1.0));
                stack.drain(n - 3..n - 1);
            }
        }
    }
    for w in stack.windows(2) {
        out.push(cycle(w[0], w[1], 0.5));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reversals_drop_monotone_points_and_plateaus() {
        assert_eq!(
            reversals(&[0.0, 1.0, 2.0, 2.0, 1.0, 1.0, 3.0]),
            vec![0.0, 2.0, 1.0, 3.0]
        );
        assert_eq!(reversals(&[1.0, 1.0]), vec![1.0]);
        assert!(rainflow(&[1.0, 1.0]).unwrap().is_empty());
        assert!(rainflow(&[0.0, f64::NAN]).is_err());
    }

    #[test]
    fn single_ramp_is_half_cycle() {
        assert_eq!(
            rainflow(&[0.0, 4.0]).unwrap(),
            vec![RainflowCycle {
                range: 4.0,
                mean: 2.0,
                count: 0.5
            }]
        );
    }
}
