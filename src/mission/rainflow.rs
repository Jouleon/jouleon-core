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

/// Reversals of `series` with a hysteresis (range) filter of `h` in the unit of the signal
/// (finite, `≥ 0`): a turning point is only accepted when the signal has moved back from it by
/// at least `h`, so every range between consecutive reversals is `≥ h` (except possibly the
/// last one, which ends at the final extreme candidate).
///
/// Start: the running minimum and maximum are tracked until `max − min ≥ h`; the earlier of
/// the two becomes the first reversal and the later one the candidate. Then the candidate is
/// extended while the signal keeps going in its direction and confirmed once the signal has
/// reversed by `≥ h`; the last candidate is appended at the end. Samples before the first
/// accepted extreme are dropped (they lie inside the band of width `h`). If the signal never
/// spans `h`, only the first sample is returned (no cycle).
///
/// `h = 0` gives [`reversals`] exactly. This is the hysteresis (range) gate common in fatigue
/// practice: it removes small swings below `h` (sensor noise, ripple) before counting, so they
/// neither count as cycles nor split larger ones.
pub fn reversals_hysteresis(series: &[f64], h: f64) -> Result<Vec<f64>> {
    if !(h.is_finite() && h >= 0.0) {
        return Err(Error::InvalidParameter(format!(
            "rainflow hysteresis = {h} must be finite and >= 0"
        )));
    }
    if let Some(x) = series.iter().find(|x| !x.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "rainflow: non-finite sample {x}"
        )));
    }
    if h == 0.0 {
        return Ok(reversals(series));
    }
    let mut out = Vec::new();
    let Some(&first) = series.first() else {
        return Ok(out);
    };
    // Start phase: running extremes with their indices.
    let (mut lo, mut hi, mut i_lo, mut i_hi) = (first, first, 0usize, 0usize);
    let mut start = None;
    for (i, &x) in series.iter().enumerate() {
        if x < lo {
            lo = x;
            i_lo = i;
        }
        if x > hi {
            hi = x;
            i_hi = i;
        }
        if hi - lo >= h {
            start = Some(i);
            break;
        }
    }
    let Some(i0) = start else {
        out.push(first);
        return Ok(out);
    };
    // Candidate direction: +1 when the candidate is a maximum.
    let (mut cand, mut dir) = if i_lo < i_hi {
        out.push(lo);
        (hi, 1.0)
    } else {
        out.push(hi);
        (lo, -1.0)
    };
    for &x in &series[i0 + 1..] {
        if (x - cand) * dir > 0.0 {
            cand = x;
        } else if (cand - x) * dir >= h {
            out.push(cand);
            cand = x;
            dir = -dir;
        }
    }
    out.push(cand);
    Ok(out)
}

/// Rainflow counting (ASTM E1049-85 §5.4.4) after the hysteresis filter
/// [`reversals_hysteresis`] with range threshold `h` (finite, `≥ 0`, unit of the signal).
/// `h = 0` is identical to [`rainflow()`].
pub fn rainflow_hysteresis(series: &[f64], h: f64) -> Result<Vec<RainflowCycle>> {
    Ok(rainflow_reversals(&reversals_hysteresis(series, h)?))
}

/// Rainflow cycles of one pass of a history that repeats without end (ASTM E1049-85 §5.4.5
/// idea for repeating histories): the reversal sequence `rev` (finite values, e.g. from
/// [`reversals_hysteresis`]) is rotated to start at its largest value and closed with it, so
/// the residue of a single pass closes into the cycles that every repetition produces. The
/// Miner damage of the result equals the damage that each further pass adds to a long
/// repeated history (half cycles of the closed sequence pair up; their counts sum to the full
/// cycles). Fewer than two reversals give no cycle.
pub fn rainflow_repeating(rev: &[f64]) -> Vec<RainflowCycle> {
    let Some(k) = (0..rev.len()).max_by(|&a, &b| rev[a].total_cmp(&rev[b])) else {
        return Vec::new();
    };
    let closed: Vec<f64> = rev[k..]
        .iter()
        .chain(&rev[..k])
        .chain(std::iter::once(&rev[k]))
        .copied()
        .collect();
    rainflow_reversals(&reversals(&closed))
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

    /// ASTM E1049-85 Fig. 6 history (-2, 1, -3, 5, -1, 3, -4, 4, -2). Unfiltered the standard
    /// lists half cycles 3, 4, 8, 9, 8, 6 and one full cycle 4. With h = 3.5 the gate drops the
    /// leading sample -2 (inside the first 3 K band) and with it the range-3 half cycle; with
    /// h = 4.5 the reversals become (-3, 5, -4, 4, -2) by hand (the -1→3 swing of 4 is filtered),
    /// which counts to half cycles 8, 9, 8, 6.
    #[test]
    fn hysteresis_on_astm_history() {
        let s = [-2.0, 1.0, -3.0, 5.0, -1.0, 3.0, -4.0, 4.0, -2.0];
        let c = |range, mean, count| RainflowCycle { range, mean, count };
        assert_eq!(rainflow_hysteresis(&s, 0.0).unwrap(), rainflow(&s).unwrap());
        assert_eq!(
            reversals_hysteresis(&s, 3.5).unwrap(),
            vec![1.0, -3.0, 5.0, -1.0, 3.0, -4.0, 4.0, -2.0]
        );
        assert_eq!(
            rainflow_hysteresis(&s, 3.5).unwrap(),
            vec![
                c(4.0, -1.0, 0.5),
                c(4.0, 1.0, 1.0),
                c(8.0, 1.0, 0.5),
                c(9.0, 0.5, 0.5),
                c(8.0, 0.0, 0.5),
                c(6.0, 1.0, 0.5)
            ]
        );
        assert_eq!(
            reversals_hysteresis(&s, 4.5).unwrap(),
            vec![-3.0, 5.0, -4.0, 4.0, -2.0]
        );
        assert_eq!(
            rainflow_hysteresis(&s, 4.5).unwrap(),
            vec![
                c(8.0, 1.0, 0.5),
                c(9.0, 0.5, 0.5),
                c(8.0, 0.0, 0.5),
                c(6.0, 1.0, 0.5)
            ]
        );
        // Never spans h: no cycle.
        assert_eq!(reversals_hysteresis(&s, 20.0).unwrap(), vec![-2.0]);
        assert!(rainflow_hysteresis(&s, 20.0).unwrap().is_empty());
        assert!(rainflow_hysteresis(&s, -1.0).is_err());
        assert!(rainflow_hysteresis(&s, f64::NAN).is_err());
    }

    /// Per-pass damage of a repeated history: the closed (rotated) count equals the damage
    /// that the third pass adds to two passes, by hand for a heat-up/cool-down step history
    /// and against the difference rule on the ASTM history (Miner with exponent 4).
    #[test]
    fn repeating_history_closes_the_residue() {
        // One rise 40 → 100 (no cool-down in the pass): repeated, it is one full 60 K cycle.
        // (Counted as two half cycles 100 → 40 → 100 of the closed sequence.)
        let c = rainflow_repeating(&[40.0, 100.0]);
        assert!(c.iter().all(|x| (x.range, x.mean) == (60.0, 70.0)));
        let w: f64 = c.iter().map(|x| x.count).sum();
        assert_eq!(w, 1.0);
        let d = |cs: &[RainflowCycle]| cs.iter().map(|x| x.count * x.range.powi(4)).sum::<f64>();
        let astm = [-2.0, 1.0, -3.0, 5.0, -1.0, 3.0, -4.0, 4.0, -2.0];
        let one = reversals(&astm);
        let rep = |n: usize| {
            let s: Vec<f64> = (0..n).flat_map(|_| astm).collect();
            rainflow_reversals(&reversals(&s))
        };
        let per_pass = d(&rep(3)) - d(&rep(2));
        assert!((d(&rainflow_repeating(&one)) - per_pass).abs() < 1e-9 * per_pass);
        assert!(rainflow_repeating(&[]).is_empty());
    }
}
