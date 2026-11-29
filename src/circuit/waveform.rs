//! Time functions for independent sources.

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Value of an independent source over time. The value is in V for a voltage source and in A
/// for a current source; all times are in s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Waveform {
    /// Constant `value` (V or A).
    Dc { value: f64 },
    /// `v0` for t < `t0`, `v1` for t ≥ `t0` (V or A; `t0` in s, any finite value).
    Step { v0: f64, v1: f64, t0: f64 },
    /// Rectangular pulse train (PWM) with zero rise and fall time: `v_high` for
    /// `delay + k·period ≤ t < delay + k·period + width` (k = 0, 1, …), else `v_low` (also
    /// before `delay`). Values in V or A; `delay` ≥ 0 s, `period` > 0 s,
    /// 0 ≤ `width` ≤ `period` (s). Duty cycle D = width / period.
    Pulse {
        v_low: f64,
        v_high: f64,
        delay: f64,
        width: f64,
        period: f64,
    },
    /// Piecewise linear through `points` (t in s, value in V or A), times strictly increasing,
    /// at least one point. Constant (first / last value) outside the time range.
    Pwl { points: Vec<(f64, f64)> },
    /// `offset + amplitude · sin(2π·f·t + phase)`: offset and amplitude in V or A,
    /// `f` ≥ 0 Hz, `phase` in rad.
    Sine {
        offset: f64,
        amplitude: f64,
        f: f64,
        phase: f64,
    },
}

impl Waveform {
    /// Checks finiteness and ranges; `name` is the owning element (used in the message).
    pub fn validate(&self, name: &str) -> Result<()> {
        let bad = |p: &str, range: &str| {
            Err(Error::InvalidParameter(format!(
                "{name}.{p} must be {range}"
            )))
        };
        let fin = |p: &str, v: f64| {
            if v.is_finite() {
                Ok(())
            } else {
                bad(p, "finite")
            }
        };
        match self {
            Waveform::Dc { value } => fin("value", *value),
            Waveform::Step { v0, v1, t0 } => {
                fin("v0", *v0)?;
                fin("v1", *v1)?;
                fin("t0", *t0)
            }
            Waveform::Pulse {
                v_low,
                v_high,
                delay,
                width,
                period,
            } => {
                fin("v_low", *v_low)?;
                fin("v_high", *v_high)?;
                if !(delay.is_finite() && *delay >= 0.0) {
                    return bad("delay", "finite and >= 0 s");
                }
                if !(period.is_finite() && *period > 0.0) {
                    return bad("period", "finite and > 0 s");
                }
                if !(*width >= 0.0 && width <= period) {
                    return bad("width", "in [0, period] s");
                }
                Ok(())
            }
            Waveform::Pwl { points } => {
                if points.is_empty() {
                    return bad("points", "a non-empty list");
                }
                for (k, &(t, v)) in points.iter().enumerate() {
                    if !(t.is_finite() && v.is_finite()) {
                        return bad(&format!("points[{k}]"), "finite");
                    }
                    if k > 0 && t <= points[k - 1].0 {
                        return bad(&format!("points[{k}].t"), "strictly increasing in time");
                    }
                }
                Ok(())
            }
            Waveform::Sine {
                offset,
                amplitude,
                f,
                phase,
            } => {
                fin("offset", *offset)?;
                fin("amplitude", *amplitude)?;
                fin("phase", *phase)?;
                if !(f.is_finite() && *f >= 0.0) {
                    return bad("f", "finite and >= 0 Hz");
                }
                Ok(())
            }
        }
    }

    /// Value at time `t` (s), in V or A. Assumes [`Waveform::validate`] passed.
    pub fn value(&self, t: f64) -> f64 {
        match self {
            Waveform::Dc { value } => *value,
            Waveform::Step { v0, v1, t0 } => {
                if t < *t0 {
                    *v0
                } else {
                    *v1
                }
            }
            Waveform::Pulse {
                v_low,
                v_high,
                delay,
                width,
                period,
            } => {
                if t < *delay {
                    return *v_low;
                }
                let phase = (t - delay).rem_euclid(*period);
                if phase < *width {
                    *v_high
                } else {
                    *v_low
                }
            }
            Waveform::Pwl { points } => {
                let first = points[0];
                let last = points[points.len() - 1];
                if t <= first.0 {
                    return first.1;
                }
                if t >= last.0 {
                    return last.1;
                }
                // First index with time > t; t lies in [points[k-1].0, points[k].0).
                let k = points.partition_point(|p| p.0 <= t);
                let (t_a, v_a) = points[k - 1];
                let (t_b, v_b) = points[k];
                v_a + (v_b - v_a) * (t - t_a) / (t_b - t_a)
            }
            Waveform::Sine {
                offset,
                amplitude,
                f,
                phase,
            } => offset + amplitude * (2.0 * std::f64::consts::PI * f * t + phase).sin(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values() {
        let p = Waveform::Pulse {
            v_low: 0.0,
            v_high: 5.0,
            delay: 1.0,
            width: 0.25,
            period: 1.0,
        };
        assert_eq!(p.value(0.5), 0.0);
        assert_eq!(p.value(1.0), 5.0);
        assert_eq!(p.value(2.2), 5.0);
        assert_eq!(p.value(2.25), 0.0);
        let w = Waveform::Pwl {
            points: vec![(0.0, 0.0), (1.0, 2.0), (3.0, -2.0)],
        };
        assert_eq!(w.value(-1.0), 0.0);
        assert_eq!(w.value(0.5), 1.0);
        assert_eq!(w.value(2.0), 0.0);
        assert_eq!(w.value(9.0), -2.0);
        let s = Waveform::Sine {
            offset: 1.0,
            amplitude: 2.0,
            f: 50.0,
            phase: 0.0,
        };
        assert!((s.value(0.005) - 3.0).abs() < 1e-12); // quarter period: sin = 1
        let st = Waveform::Step {
            v0: 1.0,
            v1: 2.0,
            t0: 0.0,
        };
        assert_eq!((st.value(-1e-9), st.value(0.0)), (1.0, 2.0));
    }

    #[test]
    fn validation_names_parameter() {
        let w = Waveform::Pwl {
            points: vec![(1.0, 0.0), (1.0, 1.0)],
        };
        let e = w.validate("V1").unwrap_err();
        assert_eq!(
            e,
            Error::InvalidParameter("V1.points[1].t must be strictly increasing in time".into())
        );
        let p = Waveform::Pulse {
            v_low: 0.0,
            v_high: 1.0,
            delay: 0.0,
            width: 2.0,
            period: 1.0,
        };
        assert!(p.validate("V1").is_err());
        assert!(Waveform::Dc { value: f64::NAN }.validate("I1").is_err());
    }
}
