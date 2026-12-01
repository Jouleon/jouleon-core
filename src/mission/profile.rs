//! Load profiles: time series of operating-point values.

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// How a [`LoadProfile`] is evaluated between its rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Interpolation {
    /// Piecewise constant: row `i` holds on `[t_i, t_{i+1})`; the last row only marks the end
    /// of the profile (its values apply at the end instant only).
    #[default]
    Step,
    /// Piecewise linear between consecutive rows.
    Linear,
}

/// A mission (load) profile: operating-point values over time, optionally repeated.
///
/// Channel `c` of row `i` is `values[i][c]`, named `names[c]` (e.g. `"i_out"` in A,
/// `"v_in"` in V, `"t_ambient"` in °C; the units are those the caller's loss function expects,
/// SI by convention). One period spans `time[0] … time[last]`; mission time `t` (s) starts at
/// 0 and the profile repeats `repeat` times.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoadProfile {
    /// Channel names, one per value column.
    pub names: Vec<String>,
    /// Sample times in s: finite, strictly increasing, at least two.
    pub time: Vec<f64>,
    /// Rows of channel values (finite), one row per sample time, `names.len()` values each.
    pub values: Vec<Vec<f64>>,
    /// Interpolation between rows.
    pub interpolation: Interpolation,
    /// Number of repetitions of the period (`≥ 1`).
    pub repeat: usize,
}

impl LoadProfile {
    /// Creates and validates a profile (see the field docs for the rules).
    pub fn new(
        names: Vec<String>,
        time: Vec<f64>,
        values: Vec<Vec<f64>>,
        interpolation: Interpolation,
        repeat: usize,
    ) -> Result<Self> {
        let p = Self {
            names,
            time,
            values,
            interpolation,
            repeat,
        };
        p.validate()?;
        Ok(p)
    }

    /// Checks: at least two rows, finite strictly increasing times, one row of finite values
    /// per time with one value per name, `repeat ≥ 1`.
    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(Error::InvalidParameter(format!("load profile: {m}")));
        if self.time.len() < 2 {
            return bad(format!("needs at least 2 samples, has {}", self.time.len()));
        }
        if self.values.len() != self.time.len() {
            return bad(format!(
                "{} value rows for {} sample times",
                self.values.len(),
                self.time.len()
            ));
        }
        if self.repeat == 0 {
            return bad("repeat must be >= 1".into());
        }
        for (i, t) in self.time.iter().enumerate() {
            if !t.is_finite() {
                return bad(format!("time[{i}] = {t} s is not finite"));
            }
            if i > 0 && *t <= self.time[i - 1] {
                return bad(format!(
                    "time must be strictly increasing: time[{i}] = {t} s <= time[{}] = {} s",
                    i - 1,
                    self.time[i - 1]
                ));
            }
        }
        for (i, row) in self.values.iter().enumerate() {
            if row.len() != self.names.len() {
                return bad(format!(
                    "row {i} has {} values for {} channels",
                    row.len(),
                    self.names.len()
                ));
            }
            if let Some(v) = row.iter().find(|v| !v.is_finite()) {
                return bad(format!("row {i} has a non-finite value {v}"));
            }
        }
        Ok(())
    }

    /// Number of channels.
    pub fn channel_count(&self) -> usize {
        self.names.len()
    }

    /// Index of the channel called `name`, if any.
    pub fn channel(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    /// Length of one period in s (`time[last] − time[0]`).
    pub fn period(&self) -> f64 {
        self.time[self.time.len() - 1] - self.time[0]
    }

    /// Total mission duration in s (`repeat · period`).
    pub fn duration(&self) -> f64 {
        self.repeat as f64 * self.period()
    }

    /// Values of segment `seg` (rows `seg`, `seg + 1`) at the fraction `x ∈ [0, 1]` of the
    /// segment.
    pub(crate) fn segment_value(&self, seg: usize, x: f64, out: &mut [f64]) {
        let (a, b) = (&self.values[seg], &self.values[seg + 1]);
        match self.interpolation {
            Interpolation::Step => out.copy_from_slice(a),
            Interpolation::Linear => {
                for ((o, va), vb) in out.iter_mut().zip(a).zip(b) {
                    *o = va + x * (vb - va);
                }
            }
        }
    }

    /// Channel values at mission time `t` in s (finite; `0 ≤ t ≤ duration`). Step profiles
    /// are right-continuous; at the end of the mission the last row is returned.
    pub fn value_at(&self, t: f64) -> Result<Vec<f64>> {
        self.validate()?;
        let total = self.duration();
        if !(t.is_finite() && t >= 0.0 && t <= total) {
            return Err(Error::InvalidParameter(format!(
                "time t = {t} s outside the mission 0 … {total} s"
            )));
        }
        if t == total {
            return Ok(self.values[self.values.len() - 1].clone());
        }
        let period = self.period();
        let k = ((t / period).floor() as usize).min(self.repeat - 1);
        let local = self.time[0] + (t - k as f64 * period).clamp(0.0, period);
        // Last segment with time[seg] <= local.
        let seg = self
            .time
            .partition_point(|&x| x <= local)
            .saturating_sub(1)
            .min(self.time.len() - 2);
        let x = (local - self.time[seg]) / (self.time[seg + 1] - self.time[seg]);
        let mut out = vec![0.0; self.names.len()];
        self.segment_value(seg, x.clamp(0.0, 1.0), &mut out);
        Ok(out)
    }

    /// Resamples one period onto steps of `h` in s (finite, `> 0`): a [`Interpolation::Step`]
    /// profile with rows at `time[0] + k·h` (the last step ends at `time[last]` and may be
    /// shorter), each row holding the value at the midpoint of its step (for a linear profile
    /// the mean over the step when no breakpoint lies inside). `repeat` is kept. At most
    /// 10⁷ rows.
    pub fn resample(&self, h: f64) -> Result<LoadProfile> {
        self.validate()?;
        if !(h.is_finite() && h > 0.0) {
            return Err(Error::InvalidParameter(format!(
                "resampling step h = {h} s must be finite and > 0"
            )));
        }
        let period = self.period();
        let n = (period / h).ceil();
        if n > 1e7 {
            return Err(Error::InvalidParameter(format!(
                "resampling a {period} s period at h = {h} s gives more than 1e7 rows"
            )));
        }
        let n = (n as usize).max(1);
        let mut time = Vec::with_capacity(n + 1);
        let mut values = Vec::with_capacity(n + 1);
        for k in 0..n {
            let a = k as f64 * h;
            let b = ((k + 1) as f64 * h).min(period);
            time.push(self.time[0] + a);
            values.push(self.value_at(0.5 * (a + b))?);
        }
        time.push(self.time[self.time.len() - 1]);
        values.push(values[n - 1].clone());
        LoadProfile::new(
            self.names.clone(),
            time,
            values,
            Interpolation::Step,
            self.repeat,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prof(interp: Interpolation) -> LoadProfile {
        LoadProfile::new(
            vec!["i".into()],
            vec![1.0, 2.0, 4.0],
            vec![vec![0.0], vec![10.0], vec![20.0]],
            interp,
            2,
        )
        .unwrap()
    }

    #[test]
    fn evaluation() {
        let p = prof(Interpolation::Step);
        assert_eq!(p.period(), 3.0);
        assert_eq!(p.duration(), 6.0);
        assert_eq!(p.value_at(0.5).unwrap(), vec![0.0]);
        assert_eq!(p.value_at(1.0).unwrap(), vec![10.0]);
        assert_eq!(p.value_at(3.0).unwrap(), vec![0.0]); // second repetition starts
        assert_eq!(p.value_at(6.0).unwrap(), vec![20.0]);
        let p = prof(Interpolation::Linear);
        assert_eq!(p.value_at(0.5).unwrap(), vec![5.0]);
        assert_eq!(p.value_at(2.0).unwrap(), vec![15.0]);
        assert_eq!(p.value_at(4.5).unwrap(), vec![12.5]); // second repetition, local time 2.5 s
        assert!(p.value_at(6.1).is_err());
        assert_eq!(p.channel("i"), Some(0));
    }

    #[test]
    fn resample_midpoints() {
        let r = prof(Interpolation::Linear).resample(1.0).unwrap();
        assert_eq!(r.time, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(
            r.values,
            vec![vec![5.0], vec![12.5], vec![17.5], vec![17.5]]
        );
        assert_eq!(r.repeat, 2);
        let r = prof(Interpolation::Step).resample(2.0).unwrap();
        assert_eq!(r.time, vec![1.0, 3.0, 4.0]);
        assert_eq!(r.values[1], vec![10.0]);
    }

    #[test]
    fn validation() {
        let ok = |t: Vec<f64>, v: Vec<Vec<f64>>, r| {
            LoadProfile::new(vec!["a".into()], t, v, Interpolation::Step, r).is_ok()
        };
        assert!(!ok(vec![0.0], vec![vec![1.0]], 1));
        assert!(!ok(vec![0.0, 0.0], vec![vec![1.0], vec![1.0]], 1));
        assert!(!ok(vec![1.0, 0.0], vec![vec![1.0], vec![1.0]], 1));
        assert!(!ok(vec![0.0, f64::NAN], vec![vec![1.0], vec![1.0]], 1));
        assert!(!ok(vec![0.0, 1.0], vec![vec![1.0], vec![f64::NAN]], 1));
        assert!(!ok(vec![0.0, 1.0], vec![vec![1.0], vec![1.0, 2.0]], 1));
        assert!(!ok(vec![0.0, 1.0], vec![vec![1.0]], 1));
        assert!(!ok(vec![0.0, 1.0], vec![vec![1.0], vec![1.0]], 0));
        assert!(ok(vec![0.0, 1.0], vec![vec![1.0], vec![1.0]], 1));
    }
}
