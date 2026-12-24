//! Overshoot, undershoot and settling time of a waveform after a step, for example the output
//! voltage of a controlled converter after a load step.
//!
//! The definitions are the usual ones of the step response (K. Ogata, *Modern Control
//! Engineering*, 5th ed., Prentice Hall 2010, §5-3), with the set point instead of the final
//! value as the reference, so that a remaining control error shows up. For a switched converter
//! use the samples of the controller ([`super::ControlTrace::inputs`]): they are taken at the
//! same point of every switching period and contain no switching ripple.

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Share of the window at its end that counts as "settled" for the mean value and the ringing.
const TAIL: f64 = 0.1;

/// What to evaluate in a waveform.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepWindow {
    /// Time of the step in s.
    pub t_step: f64,
    /// End of the evaluation in s (> `t_step`); `None`: the end of the waveform. Set it to the
    /// time of the next step when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_end: Option<f64>,
    /// Set point, in the unit of the waveform.
    pub reference: f64,
    /// Half the width of the band around the set point in which the waveform counts as settled
    /// (> 0), in the unit of the waveform.
    pub band: f64,
}

/// Result of [`step_response`]; values in the unit of the waveform.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct StepFigures {
    /// Largest value above the set point after the step (≥ 0).
    pub overshoot: f64,
    /// Largest value below the set point after the step (≥ 0, as a magnitude).
    pub undershoot: f64,
    /// Time from the step to the largest deviation of either sign in s.
    pub t_peak: f64,
    /// Time from the step until the waveform stays inside the band in s (0: it never leaves
    /// it); `None`: it is outside at the end of the window.
    pub t_settling: Option<f64>,
    /// Mean value of the last tenth of the window minus the set point: the control error that
    /// remains.
    pub final_error: f64,
    /// Largest minus smallest value in the last tenth of the window: large when the loop still
    /// rings.
    pub final_ripple: f64,
}

/// Evaluates the points of the waveform (`times` in s, ascending; `values`) in `window`. The
/// instant of settling is interpolated linearly between two points.
///
/// Errors: [`Error::InvalidParameter`] for a window without at least two points, unequal
/// lengths, times that do not ascend, and a band that is not > 0; [`Error::NonFinite`] for NaN
/// or infinite values.
pub fn step_response(times: &[f64], values: &[f64], window: &StepWindow) -> Result<StepFigures> {
    let bad = |m: &str| Err(Error::InvalidParameter(m.into()));
    if times.len() != values.len() {
        return bad("times and values must have the same length");
    }
    if !(window.band > 0.0 && window.band.is_finite()) {
        return bad("band must be > 0");
    }
    if !(window.t_step.is_finite() && window.reference.is_finite()) {
        return bad("t_step and reference must be finite");
    }
    if times.iter().chain(values).any(|x| !x.is_finite()) {
        return Err(Error::NonFinite("waveform of the step response".into()));
    }
    if times.windows(2).any(|w| w[1] < w[0]) {
        return bad("times must ascend");
    }
    let t_end = window.t_end.unwrap_or(f64::INFINITY);
    if t_end.is_nan() || t_end <= window.t_step {
        return bad("t_end must be after t_step");
    }
    let first = times.partition_point(|&t| t < window.t_step);
    let end = times.partition_point(|&t| t <= t_end);
    if end < first + 2 {
        return bad("the waveform has fewer than two points after t_step");
    }
    let (t, v) = (&times[first..end], &values[first..end]);
    let error: Vec<f64> = v.iter().map(|x| x - window.reference).collect();
    let (mut overshoot, mut undershoot, mut peak) = (0.0f64, 0.0f64, 0);
    for (i, e) in error.iter().enumerate() {
        overshoot = overshoot.max(*e);
        undershoot = undershoot.max(-e);
        if e.abs() > error[peak].abs() {
            peak = i;
        }
    }
    let t_settling = match error.iter().rposition(|e| e.abs() > window.band) {
        None => Some(0.0),
        Some(i) if i + 1 == error.len() => None,
        Some(i) => {
            // The error enters the band between the points i and i + 1.
            let edge = window.band.copysign(error[i]);
            let share = (error[i] - edge) / (error[i] - error[i + 1]);
            Some(t[i] + share * (t[i + 1] - t[i]) - window.t_step)
        }
    };
    let last = t[t.len() - 1];
    let tail = t.partition_point(|&x| x < last - TAIL * (last - window.t_step));
    let tail = &error[tail.min(error.len() - 1)..];
    let (low, high) = tail
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &e| {
            (a.min(e), b.max(e))
        });
    Ok(StepFigures {
        overshoot,
        undershoot,
        t_peak: t[peak] - window.t_step,
        t_settling,
        final_error: tail.iter().sum::<f64>() / tail.len() as f64,
        final_ripple: high - low,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window(t_step: f64, reference: f64, band: f64) -> StepWindow {
        StepWindow {
            t_step,
            t_end: None,
            reference,
            band,
        }
    }

    /// Damped oscillation v = 12 − A·e^(−σt)·sin(ωt) after the step at 1 ms. Closed form:
    /// extrema at ωt = atan(ω/σ) + nπ with the values A·e^(−σt)·ω/√(σ² + ω²).
    #[test]
    fn damped_oscillation_matches_its_closed_form() {
        let (a, sigma, omega, t0) = (2.0, 3e3, 2e4, 1e-3);
        let times: Vec<f64> = (0..200_001).map(|i| i as f64 * 2e-8).collect();
        let v: Vec<f64> = times
            .iter()
            .map(|&t| {
                let x = (t - t0).max(0.0);
                12.0 - a * (-sigma * x).exp() * (omega * x).sin()
            })
            .collect();
        let f = step_response(&times, &v, &window(t0, 12.0, 0.05)).unwrap();
        let t1 = (omega / sigma).atan() / omega;
        let extremum = |t: f64| a * (-sigma * t).exp() * omega / sigma.hypot(omega);
        assert!((f.undershoot - extremum(t1)).abs() < 1e-6);
        assert!((f.t_peak - t1).abs() < 3e-8);
        let half = std::f64::consts::PI / omega;
        assert!((f.overshoot - extremum(t1 + half)).abs() < 1e-6);
        // Last extremum above the band, then the crossing of ±0.05 V after it.
        let n = (0..100)
            .rev()
            .find(|&n| extremum(t1 + n as f64 * half) > 0.05)
            .unwrap() as f64;
        let (mut lo, mut hi) = (t1 + n * half, (n + 1.0) * half);
        for _ in 0..60 {
            let m = 0.5 * (lo + hi);
            if a * (-sigma * m).exp() * (omega * m).sin().abs() > 0.05 {
                lo = m;
            } else {
                hi = m;
            }
        }
        assert!((f.t_settling.unwrap() - lo).abs() < 1e-9);
        assert!(f.final_error.abs() < 1e-3 && f.final_ripple < 1e-3);
    }

    /// Straight lines: every figure by hand.
    #[test]
    fn piecewise_linear_waveform_by_hand() {
        // Step at 1 s: 5 → 3 → 7 → 5.5, then constant 5.5; set point 5.
        let t = [0.0, 1.0, 2.0, 3.0, 4.0, 14.0];
        let v = [9.0, 5.0, 3.0, 7.0, 5.5, 5.5];
        let f = step_response(&t, &v, &window(1.0, 5.0, 1.0)).unwrap();
        assert_eq!((f.undershoot, f.overshoot, f.t_peak), (2.0, 2.0, 1.0));
        // From 7 at 3 s to 5.5 at 4 s: 6 is reached after 2/3 s.
        assert!((f.t_settling.unwrap() - (2.0 + 2.0 / 3.0)).abs() < 1e-12);
        assert_eq!((f.final_error, f.final_ripple), (0.5, 0.0));
        // A narrower band is never reached.
        let f = step_response(&t, &v, &window(1.0, 5.0, 0.4)).unwrap();
        assert_eq!(f.t_settling, None);
        // A wide one is never left; the value before the step does not count.
        let f = step_response(&t, &v, &window(1.0, 5.0, 3.0)).unwrap();
        assert_eq!(f.t_settling, Some(0.0));
        // The end of the window hides what comes later.
        let w = StepWindow {
            t_end: Some(2.0),
            ..window(1.0, 5.0, 1.0)
        };
        let f = step_response(&t, &v, &w).unwrap();
        assert_eq!((f.overshoot, f.undershoot, f.t_settling), (0.0, 2.0, None));
    }

    #[test]
    fn bad_input_is_an_error() {
        let (t, v) = ([0.0, 1.0, 2.0], [1.0, 1.0, 1.0]);
        let w = window(0.0, 1.0, 0.1);
        assert!(step_response(&t[..2], &v, &w).is_err());
        assert!(step_response(&t, &[1.0, f64::NAN, 1.0], &w).is_err());
        assert!(step_response(&[0.0, 2.0, 1.0], &v, &w).is_err());
        assert!(step_response(&t, &v, &window(1.5, 1.0, 0.1)).is_err());
        assert!(step_response(&t, &v, &window(0.0, 1.0, 0.0)).is_err());
        assert!(step_response(&t, &v, &window(f64::NAN, 1.0, 0.1)).is_err());
        let end = StepWindow {
            t_end: Some(0.0),
            ..w
        };
        assert!(step_response(&t, &v, &end).is_err());
        assert!(step_response(&[], &[], &window(0.0, 1.0, 0.1)).is_err());
    }
}
