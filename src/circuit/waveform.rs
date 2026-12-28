//! Time functions for independent sources ([`Waveform`]) and pure post-processing of sampled
//! waveforms: the [`ringdown`] measure, the [`fundamental_phasor`], [`interpolate_linear`],
//! [`first_rising_crossing`] and min/max decimation for display
//! ([`decimate_min_max`], [`decimate_min_max_window`]). The post-processing only reads
//! samples (e.g. of a [`super::SwitchingResult`]) and models no physical quantity; every
//! interface (AI tools, FFI) uses these single implementations.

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
    /// True for an infinitely differentiable waveform ([`Waveform::Dc`], [`Waveform::Sine`]);
    /// false for [`Waveform::Step`], [`Waveform::Pulse`] and [`Waveform::Pwl`], whose jumps
    /// and kinks are not breakpoints of the transient engine (module docs of
    /// [`super::switching`], "SDIRK4 for error-controlled steps").
    pub fn is_smooth(&self) -> bool {
        matches!(self, Waveform::Dc { .. } | Waveform::Sine { .. })
    }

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
                // Period that contains `t`, with the edges as rounded in `next_jump`, so that the value
                // at the time of an edge is the one after it.
                let start = |k: f64| delay + k * period;
                let mut k = ((t - delay) / period).floor();
                if t < start(k) {
                    k -= 1.0;
                } else if t >= start(k + 1.0) {
                    k += 1.0;
                }
                if width >= period || t < start(k) + width {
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

    /// The next time after `t` (s) at which the value jumps: `t0` of a [`Waveform::Step`], the
    /// next rising or falling edge of a [`Waveform::Pulse`]; infinity for a waveform without
    /// jumps (also a step or pulse between equal values, or a pulse of width 0). A pulse of
    /// the full period jumps once, at its `delay`. Assumes [`Waveform::validate`] passed.
    pub fn next_jump(&self, t: f64) -> f64 {
        match self {
            Waveform::Step { v0, v1, t0 } if v0 != v1 && t < *t0 => *t0,
            Waveform::Pulse {
                v_low,
                v_high,
                delay,
                width,
                period,
            } if v_low != v_high && width == period && t < *delay => *delay,
            Waveform::Pulse {
                v_low,
                v_high,
                delay,
                width,
                period,
            } if v_low != v_high && *width > 0.0 && width < period => {
                // Edges at delay + k·period (rising) and delay + k·period + width (falling).
                let k = ((t - delay) / period).floor().max(0.0);
                [k, k + 1.0]
                    .into_iter()
                    .flat_map(|k| [delay + k * period, delay + k * period + width])
                    .filter(|&edge| edge > t)
                    .fold(f64::INFINITY, f64::min)
            }
            _ => f64::INFINITY,
        }
    }

    /// Time derivative at time `t` (s), in V/s or A/s: the right-hand derivative where the
    /// waveform has a kink ([`Waveform::Pwl`] at a point), and 0 at the jumps of
    /// [`Waveform::Step`] and [`Waveform::Pulse`] (the derivative of the constant value after
    /// the jump). Assumes [`Waveform::validate`] passed.
    pub fn derivative(&self, t: f64) -> f64 {
        match self {
            Waveform::Dc { .. } | Waveform::Step { .. } | Waveform::Pulse { .. } => 0.0,
            Waveform::Pwl { points } => {
                if t < points[0].0 || t >= points[points.len() - 1].0 {
                    return 0.0;
                }
                // First index with time > t; t lies in [points[k-1].0, points[k].0).
                let k = points.partition_point(|p| p.0 <= t);
                let ((t_a, v_a), (t_b, v_b)) = (points[k - 1], points[k]);
                (v_b - v_a) / (t_b - t_a)
            }
            Waveform::Sine {
                amplitude,
                f,
                phase,
                ..
            } => {
                let w = 2.0 * std::f64::consts::PI * f;
                amplitude * w * (w * t + phase).cos()
            }
        }
    }
}

/// Fundamental (first-harmonic) phasor of a sampled periodic waveform, peak value, e^{jωt}
/// convention: x(t) ≈ Re(X·e^{jωt}) with X = `re` + j·`im` in the unit of x.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Phasor {
    /// Real part (unit of x).
    pub re: f64,
    /// Imaginary part (unit of x).
    pub im: f64,
}

impl Phasor {
    /// Magnitude |X| (peak, unit of x).
    pub fn abs(&self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Quotient self / other as (re, im) (unit of self over unit of other), e.g. the impedance
    /// Z = V / I in Ω. Errors with [`Error::InvalidParameter`] if `other` is zero.
    pub fn div(&self, other: &Phasor) -> Result<Phasor> {
        let d = other.re * other.re + other.im * other.im;
        if !(d > 0.0 && d.is_finite()) {
            return Err(Error::InvalidParameter(
                "phasor division by a zero or non-finite phasor".into(),
            ));
        }
        Ok(Phasor {
            re: (self.re * other.re + self.im * other.im) / d,
            im: (self.im * other.re - self.re * other.im) / d,
        })
    }
}

/// Fundamental phasor of the last `n` samples of `x` (unit of x) at times `t` (s), frequency
/// `f` (Hz): X = 2/n·Σ x_k·e^(−j·2πf·t_k) (discrete Fourier coefficient). Exact for a sampled
/// sinusoid when the `n` samples are equally spaced and span exactly one period (n·Δt = 1/f)
/// with n ≥ 3; harmonics below n/2 do not leak into it.
///
/// Errors ([`Error::InvalidParameter`]): `n` < 3 or larger than the number of samples, `t`
/// and `x` of different length, `f` not finite and > 0, a sample not finite.
pub fn fundamental_phasor(t: &[f64], x: &[f64], n: usize, f: f64) -> Result<Phasor> {
    if t.len() != x.len() || n < 3 || n > t.len() {
        return Err(Error::InvalidParameter(format!(
            "fundamental_phasor: need 3 <= n <= samples and equal lengths (n = {n}, t: {}, x: {})",
            t.len(),
            x.len()
        )));
    }
    if !(f > 0.0 && f.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "fundamental_phasor: f must be finite and > 0 Hz, got {f}"
        )));
    }
    let k0 = t.len() - n;
    if t[k0..].iter().chain(&x[k0..]).any(|v| !v.is_finite()) {
        return Err(Error::InvalidParameter(
            "fundamental_phasor: samples must be finite".into(),
        ));
    }
    let w = 2.0 * std::f64::consts::PI * f;
    let (mut re, mut im) = (0.0, 0.0);
    for k in k0..t.len() {
        let (s, c) = (-w * t[k]).sin_cos();
        re += x[k] * c;
        im += x[k] * s;
    }
    Ok(Phasor {
        re: 2.0 * re / n as f64,
        im: 2.0 * im / n as f64,
    })
}

/// Linear interpolation of the samples `y` (any unit) at times `t` (s, non-decreasing) at the
/// time `x` (s); `None` outside [t_0, t_last] or for empty input. At a repeated time point the
/// first sample with that time is returned.
pub fn interpolate_linear(t: &[f64], y: &[f64], x: f64) -> Option<f64> {
    let n = t.len().min(y.len());
    let t = &t[..n];
    let k = t.partition_point(|&v| v < x);
    if k == n {
        return None;
    }
    if t[k] == x {
        return Some(y[k]);
    }
    if k == 0 {
        return None;
    }
    let s = (x - t[k - 1]) / (t[k] - t[k - 1]);
    Some(y[k - 1] + s * (y[k] - y[k - 1]))
}

/// First time (s) at which |x| rises through `level` (unit of x, compared with |level|) in the
/// direction of sign(`level`): the first k with s·x_(k−1) < |level| ≤ s·x_k, s = sign(level),
/// located by linear interpolation between the two samples. Used for the rise time of a step
/// response, e.g. τ as the 63.2 % crossing of a first-order response
/// (x(τ) = (1 − e^(−1))·x_∞). `None` if the level is never crossed or `level` is 0 or not
/// finite.
pub fn first_rising_crossing(t: &[f64], x: &[f64], level: f64) -> Option<f64> {
    if !(level != 0.0 && level.is_finite()) {
        return None;
    }
    let (s, g) = (level.signum(), level.abs());
    let n = t.len().min(x.len());
    (1..n).find_map(|k| {
        let (a, b) = (x[k - 1] * s, x[k] * s);
        (a < g && b >= g).then(|| t[k - 1] + (g - a) / (b - a) * (t[k] - t[k - 1]))
    })
}

/// Result of [`ringdown`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Ringdown {
    /// Damped angular frequency ω_d in rad/s: π / mean spacing of successive zero crossings.
    pub omega_d: f64,
    /// Decay rate α in 1/s: −slope of the least-squares line through (t_k, ln|d(t_k)|) at the
    /// extrema t_k of d.
    pub alpha: f64,
    /// Number of zero crossings used (count).
    pub crossings: usize,
    /// Number of extrema used (count).
    pub extrema: usize,
}

/// Extrema with |d| below this fraction of max |d| are ignored (integration noise in a decayed
/// tail would otherwise add spurious extrema). Dimensionless.
pub const RINGDOWN_EXTREMUM_FLOOR: f64 = 1e-6;

/// Ringdown measure of the waveform `x` (unit of x, samples at non-decreasing times `t` in s)
/// around `final_value` (unit of x): d(t) = x(t) − `final_value`.
///
/// - ω_d = π / (mean spacing of successive zero crossings of d) in rad/s, the crossings
///   located by linear interpolation between samples;
/// - α = −slope of the least-squares line through (t_k, ln|d(t_k)|) at the interior extrema
///   t_k of d, in 1/s, each extremum refined by the parabola through the extremal sample and
///   its two neighbours; extrema below [`RINGDOWN_EXTREMUM_FLOOR`]·max|d| are ignored.
///
/// Both are exact for a single damped mode e^(−αt)·cos(ω_d·t + φ), whose zero crossings and
/// extrema are spaced exactly π/ω_d (a waveform measurement in the sense of SPICE `.meas`;
/// definition in `tests/reference/transient/README.md`, case `transient/rlc-ringdown`).
/// Repeated time points (left and right limits at an event) keep the right limit. If `t` and
/// `x` differ in length the common prefix is used.
///
/// Errors: [`Error::InvalidParameter`] if fewer than two zero crossings or two extrema exist
/// or a sample is not finite; [`Error::NonFinite`] if the fit is not finite.
pub fn ringdown(t: &[f64], x: &[f64], final_value: f64) -> Result<Ringdown> {
    if !final_value.is_finite() || t.iter().chain(x).any(|v| !v.is_finite()) {
        return Err(Error::InvalidParameter(
            "ringdown: samples and final_value must be finite".into(),
        ));
    }
    // Drop the left limit of every repeated time point.
    let mut ts: Vec<f64> = Vec::with_capacity(t.len());
    let mut ds: Vec<f64> = Vec::with_capacity(t.len());
    for (&tk, &xk) in t.iter().zip(x) {
        let d = xk - final_value;
        match (ts.last(), ds.last_mut()) {
            (Some(&tl), Some(dl)) if tl == tk => *dl = d,
            _ => {
                ts.push(tk);
                ds.push(d);
            }
        }
    }
    let mut crossings = Vec::new();
    for k in 1..ts.len() {
        let (d0, d1) = (ds[k - 1], ds[k]);
        if (d0 >= 0.0) != (d1 >= 0.0) {
            crossings.push(ts[k - 1] + d0 / (d0 - d1) * (ts[k] - ts[k - 1]));
        }
    }
    let d_max = ds.iter().fold(0.0_f64, |m, d| m.max(d.abs()));
    let mut extrema: Vec<(f64, f64)> = Vec::new();
    for k in 1..ts.len().saturating_sub(1) {
        let (d0, d1, d2) = (ds[k - 1], ds[k], ds[k + 1]);
        let is_extremum = (d1 > d0 && d1 >= d2) || (d1 < d0 && d1 <= d2);
        if !is_extremum || d1.abs() <= RINGDOWN_EXTREMUM_FLOOR * d_max {
            continue;
        }
        let (t0, t1, t2) = (ts[k - 1], ts[k], ts[k + 1]);
        let f01 = (d1 - d0) / (t1 - t0);
        let f12 = (d2 - d1) / (t2 - t1);
        let f012 = (f12 - f01) / (t2 - t0);
        let (te, de) = if f012 != 0.0 {
            let te = (0.5 * (t0 + t1) - f01 / (2.0 * f012)).clamp(t0, t2);
            (te, d0 + f01 * (te - t0) + f012 * (te - t0) * (te - t1))
        } else {
            (t1, d1)
        };
        // A flat run of equal samples gives one extremum, not one per sample.
        if extrema.last().is_some_and(|&(tp, _)| tp >= te) {
            continue;
        }
        extrema.push((te, de));
    }
    if crossings.len() < 2 {
        return Err(Error::InvalidParameter(format!(
            "ringdown: needs at least 2 zero crossings of the probe minus final_value, found {}",
            crossings.len()
        )));
    }
    if extrema.len() < 2 {
        return Err(Error::InvalidParameter(format!(
            "ringdown: needs at least 2 extrema of the probe minus final_value, found {}",
            extrema.len()
        )));
    }
    let spacing = (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f64;
    let n = extrema.len() as f64;
    let (st, sy) = extrema
        .iter()
        .fold((0.0, 0.0), |(a, b), &(te, de)| (a + te, b + de.abs().ln()));
    let (mt, my) = (st / n, sy / n);
    let (sxy, sxx) = extrema.iter().fold((0.0, 0.0), |(a, b), &(te, de)| {
        (
            a + (te - mt) * (de.abs().ln() - my),
            b + (te - mt) * (te - mt),
        )
    });
    let r = Ringdown {
        omega_d: std::f64::consts::PI / spacing,
        alpha: -sxy / sxx,
        crossings: crossings.len(),
        extrema: extrema.len(),
    };
    if !(r.omega_d.is_finite() && r.alpha.is_finite()) {
        return Err(Error::NonFinite("ringdown fit".into()));
    }
    Ok(r)
}

/// Appends to `keep` the indices lo..hi grouped into `columns` columns of equal width in t,
/// column(v) = ⌊(v − t_min)·scale⌋ clamped to [0, columns − 1]: per column the index of the
/// lowest and of the highest y, in index order (one index if they coincide).
#[allow(clippy::too_many_arguments)]
fn min_max_columns(
    t: &[f64],
    y: &[f64],
    (lo, hi): (usize, usize),
    t_min: f64,
    scale: f64,
    columns: usize,
    keep: &mut Vec<usize>,
) {
    if lo >= hi {
        return;
    }
    let column = |v: f64| -> usize {
        let c = ((v - t_min) * scale).floor();
        if c > 0.0 {
            (c as usize).min(columns - 1)
        } else {
            0
        }
    };
    let mut push = |a: usize, b: usize| {
        let (a, b) = if a <= b { (a, b) } else { (b, a) };
        keep.push(a);
        if b != a {
            keep.push(b);
        }
    };
    let mut col = column(t[lo]);
    let (mut i_min, mut i_max) = (lo, lo);
    for i in lo + 1..hi {
        let c = column(t[i]);
        if c != col {
            push(i_min, i_max);
            (col, i_min, i_max) = (c, i, i);
        } else {
            // A NaN sample (gap of a computed signal) yields to any finite one.
            if y[i] < y[i_min] || (y[i_min].is_nan() && !y[i].is_nan()) {
                i_min = i;
            }
            if y[i] > y[i_max] || (y[i_max].is_nan() && !y[i].is_nan()) {
                i_max = i;
            }
        }
    }
    push(i_min, i_max);
}

/// Indices (ascending) of at most `max_points` samples of `y` (any unit, at non-decreasing
/// finite times `t` in s) that draw the same line as all samples on a plot
/// (`max_points` − 2)/2 columns wide: the first and the last sample, plus per column of equal
/// width in t over the interior samples the one with the lowest and the one with the highest
/// value. All indices if there are at most `max_points` samples; `max_points` below 4 counts
/// as 4. Display logic only (min/max per pixel column plus first/last, the M4 scheme of
/// U. Jugel et al., "M4: A Visualization-Oriented Time Series Data Aggregation", PVLDB 7(10),
/// 2014). If `t` and `y` differ in length the common prefix is used.
pub fn decimate_min_max(t: &[f64], y: &[f64], max_points: usize) -> Vec<usize> {
    let n = t.len().min(y.len());
    if n <= max_points.max(2) {
        return (0..n).collect();
    }
    let columns = (max_points.max(4) - 2) / 2;
    let span = t[n - 1] - t[0];
    let scale = if span > 0.0 {
        columns as f64 / span
    } else {
        0.0
    };
    let mut keep = vec![0];
    min_max_columns(t, y, (1, n - 1), t[0], scale, columns, &mut keep);
    keep.push(n - 1);
    keep
}

/// Indices (ascending) of at most 2·`columns` samples of the curve (`t`, `y`) that draw the
/// same line as all samples inside the visible range [`t_min`, `t_max`] (unit of t, e.g. s)
/// on a plot `columns` pixel columns wide.
///
/// - `t` must be non-decreasing and finite, `y` finite; with different lengths the common
///   prefix is used.
/// - The visible range is split into `columns` equal columns; per column holding samples the
///   lowest and the highest y are kept (one index if they coincide), in index order, so the
///   minimum and the maximum of every column (and of all visible samples) survive.
/// - The nearest sample left of `t_min` and the nearest right of `t_max` are included too,
///   in the first and the last column, so that a zoomed line runs to the plot edges.
/// - If the visible samples with those two neighbours number at most 2·`columns`, all of
///   them are returned.
/// - Degenerate input gives no indices: no samples, `columns` = 0, a non-finite range or
///   `t_max` ≤ `t_min`.
///
/// Cost O(log n + m) for m visible samples. Reference: min/max per pixel column (M4 without
/// first/last), U. Jugel et al., PVLDB 7(10), 2014.
pub fn decimate_min_max_window(
    t: &[f64],
    y: &[f64],
    t_min: f64,
    t_max: f64,
    columns: usize,
) -> Vec<usize> {
    let n = t.len().min(y.len());
    let (t, y) = (&t[..n], &y[..n]);
    if n == 0 || columns == 0 || !t_min.is_finite() || !t_max.is_finite() || t_max <= t_min {
        return Vec::new();
    }
    // Visible samples: first with t >= t_min, first with t > t_max; widen by one neighbour.
    let lo = t.partition_point(|&v| v < t_min).saturating_sub(1);
    let hi = (t.partition_point(|&v| v <= t_max) + 1).min(n);
    if lo >= hi {
        return Vec::new();
    }
    if hi - lo <= 2 * columns {
        return (lo..hi).collect();
    }
    let mut keep = Vec::with_capacity(2 * columns);
    let scale = columns as f64 / (t_max - t_min);
    min_max_columns(t, y, (lo, hi), t_min, scale, columns, &mut keep);
    keep
}

#[cfg(test)]
mod tests {
    #[test]
    fn fundamental_phasor_of_a_sampled_sinusoid_is_exact() {
        // x(t) = 3·cos(ωt + 0.4) + 0.7 + 0.5·cos(3ωt): X = 3·e^{j0.4} (closed form), the DC
        // part and the 3rd harmonic do not leak for n = 16 samples per period.
        let f = 50.0;
        let w = 2.0 * std::f64::consts::PI * f;
        let n = 16;
        let t: Vec<f64> = (0..40).map(|k| k as f64 / (f * n as f64)).collect();
        let x: Vec<f64> = t
            .iter()
            .map(|&t| 3.0 * (w * t + 0.4).cos() + 0.7 + 0.5 * (3.0 * w * t).cos())
            .collect();
        let p = fundamental_phasor(&t, &x, n, f).unwrap();
        assert!((p.re - 3.0 * 0.4f64.cos()).abs() < 1e-12);
        assert!((p.im - 3.0 * 0.4f64.sin()).abs() < 1e-12);
        assert!((p.abs() - 3.0).abs() < 1e-12);
        // Z = V/I with V = (2 + j) and I = (1 − j): Z = (1 + 3j)/2.
        let z = Phasor { re: 2.0, im: 1.0 }
            .div(&Phasor { re: 1.0, im: -1.0 })
            .unwrap();
        assert!((z.re - 0.5).abs() < 1e-15 && (z.im - 1.5).abs() < 1e-15);
        assert!(Phasor { re: 1.0, im: 0.0 }
            .div(&Phasor { re: 0.0, im: 0.0 })
            .is_err());
        assert!(fundamental_phasor(&t, &x, 2, f).is_err());
        assert!(fundamental_phasor(&t, &x, 41, f).is_err());
        assert!(fundamental_phasor(&t, &x, n, 0.0).is_err());
    }

    #[test]
    fn interpolation_and_rising_crossing() {
        let t = [0.0, 1.0, 2.0, 3.0];
        let y = [0.0, 2.0, 4.0, 4.0];
        assert_eq!(interpolate_linear(&t, &y, 0.5), Some(1.0));
        assert_eq!(interpolate_linear(&t, &y, 2.0), Some(4.0));
        assert_eq!(interpolate_linear(&t, &y, -0.1), None);
        assert_eq!(interpolate_linear(&t, &y, 3.5), None);
        assert_eq!(first_rising_crossing(&t, &y, 3.0), Some(1.5));
        let neg: Vec<f64> = y.iter().map(|v| -v).collect();
        assert_eq!(first_rising_crossing(&t, &neg, -3.0), Some(1.5));
        assert_eq!(first_rising_crossing(&t, &y, 5.0), None);
        assert_eq!(first_rising_crossing(&t, &y, 0.0), None);
    }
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

    /// Jump times: the step time once, the edges of the pulse train in order.
    #[test]
    fn jumps() {
        let st = Waveform::Step {
            v0: 1.0,
            v1: 2.0,
            t0: 0.5,
        };
        assert_eq!(st.next_jump(0.0), 0.5);
        assert_eq!(st.next_jump(0.5), f64::INFINITY);
        let flat = Waveform::Step {
            v0: 1.0,
            v1: 1.0,
            t0: 0.5,
        };
        assert_eq!(flat.next_jump(0.0), f64::INFINITY);
        let pulse = |width: f64| Waveform::Pulse {
            v_low: 0.0,
            v_high: 5.0,
            delay: 1.0,
            width,
            period: 1.0,
        };
        let p = pulse(0.25);
        assert_eq!(p.next_jump(-3.0), 1.0);
        assert_eq!(p.next_jump(1.0), 1.25);
        assert_eq!(p.next_jump(1.25), 2.0);
        assert_eq!(p.next_jump(7.5), 8.0);
        assert_eq!(pulse(0.0).next_jump(0.0), f64::INFINITY);
        // Full width: low before the delay, high from it on, one jump.
        assert_eq!(pulse(1.0).next_jump(0.0), 1.0);
        assert_eq!(pulse(1.0).next_jump(1.0), f64::INFINITY);
        for w in [
            Waveform::Dc { value: 3.0 },
            Waveform::Pwl {
                points: vec![(0.0, 0.0), (1.0, 2.0)],
            },
        ] {
            assert_eq!(w.next_jump(0.0), f64::INFINITY);
        }
    }

    /// d/dt of the waveforms: slopes of the PWL segments (right-hand at a point, 0 outside),
    /// A·ω·cos(ωt + φ) of the sine, 0 for the piecewise constant kinds.
    #[test]
    fn derivatives() {
        let w = Waveform::Pwl {
            points: vec![(0.0, 0.0), (1.0, 2.0), (3.0, -2.0)],
        };
        assert_eq!(w.derivative(-1.0), 0.0);
        assert_eq!(w.derivative(0.0), 2.0);
        assert_eq!(w.derivative(0.5), 2.0);
        assert_eq!(w.derivative(1.0), -2.0);
        assert_eq!(w.derivative(3.0), 0.0);
        let one = Waveform::Pwl {
            points: vec![(1.0, 5.0)],
        };
        assert_eq!(one.derivative(1.0), 0.0);
        let s = Waveform::Sine {
            offset: 1.0,
            amplitude: 2.0,
            f: 50.0,
            phase: 0.0,
        };
        let w0 = 2.0 * std::f64::consts::PI * 50.0;
        assert!((s.derivative(0.0) - 2.0 * w0).abs() < 1e-12 * w0);
        assert!((s.derivative(0.01) + 2.0 * w0).abs() < 1e-12 * w0); // half period: cos = −1
        assert!(s.derivative(0.005).abs() < 1e-12 * w0);
        for w in [
            Waveform::Dc { value: 3.0 },
            Waveform::Step {
                v0: 1.0,
                v1: 2.0,
                t0: 0.0,
            },
            Waveform::Pulse {
                v_low: 0.0,
                v_high: 5.0,
                delay: 1.0,
                width: 0.25,
                period: 1.0,
            },
        ] {
            assert_eq!((w.derivative(0.0), w.derivative(1.1)), (0.0, 0.0));
        }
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

    /// Samples of offset + 3·e^(−αt)·cos(ω t + φ) on a uniform grid of step h (s).
    fn damped(
        alpha: f64,
        omega: f64,
        phi: f64,
        offset: f64,
        h: f64,
        n: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let t: Vec<f64> = (0..n).map(|k| k as f64 * h).collect();
        let x = t
            .iter()
            .map(|&t| offset + 3.0 * (-alpha * t).exp() * (omega * t + phi).cos())
            .collect();
        (t, x)
    }

    #[test]
    fn ringdown_of_a_damped_cosine_is_exact() {
        // Closed-form input: α = 1e4 1/s, ω_d = 1e5 rad/s, arbitrary phase and offset. The
        // acceptance bound of P4-CORE-05 is rel 1e-3; the measure is far better on h = T/63.
        let (t, x) = damped(1e4, 1e5, 0.7, 2.0, 1e-7, 3001);
        let r = ringdown(&t, &x, 2.0).unwrap();
        assert!((r.omega_d / 1e5 - 1.0).abs() < 1e-6, "{r:?}");
        assert!((r.alpha / 1e4 - 1.0).abs() < 1e-5, "{r:?}");
        assert!(r.crossings >= 9 && r.extrema >= 9, "{r:?}");
    }

    #[test]
    fn ringdown_of_a_coarse_damped_sine_meets_1e_3() {
        // Damped sine (φ = −π/2) sampled with only 20 points per period, α/ω = 0.05.
        let omega = 2.0 * std::f64::consts::PI * 1e3;
        let alpha = 0.05 * omega;
        let h = 1e-3 / 20.0;
        let (t, x) = damped(alpha, omega, -std::f64::consts::FRAC_PI_2, 0.0, h, 200);
        let r = ringdown(&t, &x, 0.0).unwrap();
        assert!((r.omega_d / omega - 1.0).abs() < 1e-3, "{r:?}");
        assert!((r.alpha / alpha - 1.0).abs() < 1e-3, "{r:?}");
    }

    #[test]
    fn ringdown_keeps_the_right_limit_of_repeated_times() {
        let (mut t, mut x) = damped(2e3, 3e4, 0.0, 0.0, 1e-6, 2001);
        t.insert(500, t[500]);
        x.insert(500, 1e3); // left limit, discarded
        let r = ringdown(&t, &x, 0.0).unwrap();
        assert!((r.omega_d / 3e4 - 1.0).abs() < 1e-5, "{r:?}");
        assert!((r.alpha / 2e3 - 1.0).abs() < 1e-4, "{r:?}");
    }

    #[test]
    fn ringdown_without_oscillation_is_an_error() {
        let t: Vec<f64> = (0..100).map(|k| k as f64).collect();
        let x: Vec<f64> = t.iter().map(|t| (-t / 10.0).exp()).collect();
        let e = ringdown(&t, &x, 0.0).unwrap_err();
        assert!(e.to_string().contains("zero crossings"), "{e}");
        let bad = [0.0, f64::NAN];
        assert!(ringdown(&t[..2], &bad, 0.0).is_err());
    }

    /// Every column of equal width over the interior keeps its min and max (computed here by
    /// brute force over the column, not by the code under test); ends are kept.
    #[test]
    fn decimation_keeps_ends_and_every_column_extreme() {
        let n = 10_000;
        let t: Vec<f64> = (0..n).map(|k| k as f64 * 1e-6).collect();
        let y: Vec<f64> = t
            .iter()
            .map(|t| (2e4 * t).sin() + 0.3 * (7.3e5 * t).sin())
            .collect();
        let max_points = 202;
        let keep = decimate_min_max(&t, &y, max_points);
        assert!(keep.len() <= max_points, "{}", keep.len());
        assert_eq!(keep[0], 0);
        assert_eq!(*keep.last().unwrap(), n - 1);
        assert!(keep.windows(2).all(|w| w[0] < w[1]));
        let columns = (max_points - 2) / 2;
        let width = (t[n - 1] - t[0]) / columns as f64;
        for c in 0..columns {
            let (a, b) = (t[0] + c as f64 * width, t[0] + (c + 1) as f64 * width);
            let idx: Vec<usize> = (1..n - 1)
                .filter(|&k| t[k] >= a && (t[k] < b || c == columns - 1))
                // Samples within 1 ulp of a column edge may fall on either side.
                .filter(|&k| (t[k] - a).abs() > 1e-15 && (t[k] - b).abs() > 1e-15)
                .collect();
            let lo = idx.iter().map(|&k| y[k]).fold(f64::INFINITY, f64::min);
            let hi = idx.iter().map(|&k| y[k]).fold(f64::NEG_INFINITY, f64::max);
            let kept: Vec<f64> = keep
                .iter()
                .filter(|&&k| t[k] >= a && t[k] <= b)
                .map(|&k| y[k])
                .collect();
            assert!(kept.contains(&lo) && kept.contains(&hi), "column {c}");
        }
        assert_eq!(decimate_min_max(&t[..50], &y[..50], 202).len(), 50);
    }

    #[test]
    fn decimation_of_constant_time_keeps_ends_and_extremes() {
        let t = vec![1.0; 20];
        let y: Vec<f64> = (0..20).map(|k| ((k * 7) % 11) as f64).collect();
        let keep = decimate_min_max(&t, &y, 4);
        // Interior 1..19 is one column: min 0 at k = 11, max 10 at k = 3 (7·3 = 21 ≡ 10).
        assert_eq!(keep, vec![0, 3, 11, 19]);
    }

    /// Ramp t = 0, 1, …, n−1 (s).
    fn ramp(n: usize) -> Vec<f64> {
        (0..n).map(|i| i as f64).collect()
    }

    #[test]
    fn window_hand_built_case() {
        // 8 samples, range [0, 8), 2 columns of width 4: column 0 holds t = 0..3, column 1
        // holds t = 4..7. No neighbours exist outside the range.
        let t = ramp(8);
        let y = [0.0, 5.0, -1.0, 2.0, 3.0, 3.0, 9.0, -4.0];
        // Column 0: max 5 at 1, min −1 at 2; column 1: max 9 at 6, min −4 at 7.
        assert_eq!(
            decimate_min_max_window(&t, &y, 0.0, 7.999, 2),
            vec![1, 2, 6, 7]
        );
    }

    #[test]
    fn window_neighbours_join_the_edge_columns() {
        // Range [10, 19.5] with 1 column over t = 0..29: visible 10..19, neighbours 9 and 20.
        let t = ramp(30);
        let mut y = vec![0.0; 30];
        y[9] = -7.0; // left neighbour is the column minimum
        y[15] = 3.0; // visible maximum
        y[25] = 100.0; // far outside the range: must not appear
        assert_eq!(decimate_min_max_window(&t, &y, 10.0, 19.5, 1), vec![9, 15]);
    }

    #[test]
    fn window_every_column_keeps_its_extremes() {
        // 4 columns of 25 samples; in column k the max 10+k is at offset 3, the min −10−k at
        // offset 20. Expected indices written down from that construction.
        let t = ramp(100);
        let mut y = vec![0.0; 100];
        for k in 0..4 {
            y[25 * k + 3] = 10.0 + k as f64;
            y[25 * k + 20] = -10.0 - k as f64;
        }
        let keep = decimate_min_max_window(&t, &y, 0.0, 99.999, 4);
        assert_eq!(keep, vec![3, 20, 28, 45, 53, 70, 78, 95]);
    }

    #[test]
    fn window_degenerate_and_outside_ranges() {
        let t = ramp(10);
        let y: Vec<f64> = (0..10).map(|i| i as f64 * 2.0).collect();
        assert!(decimate_min_max_window(&[], &[], 0.0, 1.0, 100).is_empty());
        assert!(decimate_min_max_window(&t, &y, 0.0, 9.0, 0).is_empty());
        assert!(decimate_min_max_window(&t, &y, 5.0, 5.0, 100).is_empty());
        assert!(decimate_min_max_window(&t, &y, f64::NAN, 9.0, 100).is_empty());
        assert_eq!(
            decimate_min_max_window(&t, &y[..3], 0.0, 9.0, 100),
            vec![0, 1, 2]
        );
        // Right of the data: only the last sample; left: only the first; between two: both.
        assert_eq!(decimate_min_max_window(&t, &y, 20.0, 30.0, 100), vec![9]);
        assert_eq!(decimate_min_max_window(&t, &y, -30.0, -20.0, 100), vec![0]);
        assert_eq!(decimate_min_max_window(&t, &y, 3.2, 3.8, 100), vec![3, 4]);
    }
}
