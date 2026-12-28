//! Harmonics, distortion and power of calculated signals.
//!
//! A signal is given by its values `y` at the times `t` in s (non-decreasing, straight between the
//! points, a repeated time is a jump), as a transient writes it. All figures refer to a whole number of
//! periods of the fundamental frequency f_1: the last ones in the wanted range.
//!
//! **Definitions.** Y_h is the RMS value of the harmonic of order h, Y_0 the mean, n the highest order
//! that counts (40 for the mains, IEC 61000-4-7):
//!
//! ```text
//! THD_F = √(Σ_{h=2…n} Y_h²)/Y_1        against the fundamental (IEC 61000-4-7, IEC 61000-3-2)
//! THD_R = √(Σ_{h=2…n} Y_h²)/Y_rms      against the RMS value of the whole signal
//! P     = mean of v·i                   active power in W
//! S     = V_rms·I_rms                   apparent power in VA
//! Q_1   = V_1·I_1·sin φ_1               fundamental reactive power in var, > 0 for a lagging current
//! cos φ_1                                displacement factor
//! λ     = P/S                           power factor
//! ```
//!
//! P, S, Q_1 and λ follow IEEE Std 1459-2010, section 3.1.2. For three phases P, Q_1 and S are the sums
//! over the phases (arithmetic apparent power, section 3.2.2.5 there) and λ = P/S.

use serde::{Deserialize, Serialize};

use crate::circuit::ac::Complex;
use crate::emc::{harmonics, Corners, TrainPlan};
use crate::{Error, Result};

/// Highest order of the harmonics that count for the mains (IEC 61000-4-7, IEC 61000-3-2).
pub const MAINS_ORDERS: usize = 40;

/// Largest number of orders times periods of a spectrum (count).
pub const MAX_LINES: usize = 1 << 21;

/// Lines times points up to which the sums are calculated directly (count).
const DIRECT: usize = 1_000_000;

/// Harmonics of a signal over a whole number of periods.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignalSpectrum {
    /// Fundamental frequency f_1 in Hz.
    pub f_1: f64,
    /// Number of evaluated periods (count).
    pub periods: usize,
    /// Start of the evaluated time in s.
    pub start: f64,
    /// Mean value Y_0 (unit of the signal).
    pub mean: f64,
    /// RMS value of the whole signal, the mean included (unit of the signal).
    pub rms: f64,
    /// RMS value of the harmonic of order h at the index h − 1 (unit of the signal).
    pub harmonics: Vec<f64>,
    /// Phase in rad, −π … π, of a cosine that starts at [`Self::start`], per order.
    pub phase: Vec<f64>,
    /// THD_F (1); `None` without a fundamental.
    pub thd_f: Option<f64>,
    /// THD_R (1); `None` for a signal of 0.
    pub thd_r: Option<f64>,
}

/// The points of `y` (any number of signals) over `t` (s) in [`from`, `to`], with interpolated ends
/// and times from 0. A jump at `from` counts with its right value, one at `to` with its left value.
fn cut(t: &[f64], ys: &[&[f64]], from: f64, to: f64) -> (Vec<f64>, Vec<Vec<f64>>) {
    let a = t.partition_point(|&x| x <= from);
    let b = t.partition_point(|&x| x < to);
    let mut times = Vec::with_capacity(b.saturating_sub(a) + 2);
    times.push(0.0);
    times.extend(t[a.min(b)..b].iter().map(|x| x - from));
    times.push(to - from);
    let ys = ys
        .iter()
        .map(|y| {
            // Between the points k − 1 and k.
            let at = |k: usize, x: f64| match k {
                0 => y[0],
                k if k == t.len() => y[k - 1],
                k if t[k] == t[k - 1] => y[k],
                k => y[k - 1] + (y[k] - y[k - 1]) * (x - t[k - 1]) / (t[k] - t[k - 1]),
            };
            let mut out = Vec::with_capacity(times.len());
            out.push(at(a, from));
            out.extend_from_slice(&y[a.min(b)..b]);
            out.push(at(b, to));
            out
        })
        .collect();
    (times, ys)
}

/// Start and end in s, and number of periods of `f_1` (Hz) at the end of `range` (s). Without `f_1` the
/// range is one period.
fn window(t: &[f64], ys: &[&[f64]], range: [f64; 2], f_1: Option<f64>) -> Result<Window> {
    let bad = |m: String| Err(Error::InvalidParameter(format!("spectrum: {m}")));
    if t.len() < 2 || ys.iter().any(|y| y.len() != t.len()) {
        return bad("needs at least 2 points and one value per point".into());
    }
    if t.iter().any(|t| !t.is_finite()) || t.windows(2).any(|w| w[1] < w[0]) {
        return bad("the times must be finite and must not decrease".into());
    }
    let from = range[0].max(t[0]);
    let to = range[1].min(t[t.len() - 1]);
    if !(from.is_finite() && to.is_finite() && from < to) {
        return bad(format!(
            "the signal has no points between {} s and {} s",
            range[0], range[1]
        ));
    }
    let Some(f_1) = f_1 else {
        return Ok(Window {
            from,
            to,
            periods: 1,
            f_1: 1.0 / (to - from),
        });
    };
    if !(f_1.is_finite() && f_1 > 0.0) {
        return bad(format!(
            "the fundamental frequency must be finite and > 0 Hz, got {f_1}"
        ));
    }
    // A range of exactly n periods must not lose one by rounding.
    let periods = ((to - from) * f_1 * (1.0 + 1e-9) + 1e-6).floor();
    if periods < 1.0 {
        return bad(format!(
            "the range of {} s is shorter than one period of {f_1} Hz",
            to - from
        ));
    }
    Ok(Window {
        from: (to - periods / f_1).max(from),
        to,
        periods: periods as usize,
        f_1,
    })
}

struct Window {
    from: f64,
    to: f64,
    periods: usize,
    f_1: f64,
}

/// Mean of u·w over the time of the points, exact for signals that are straight between them:
/// Δt/6·(2·u₀w₀ + u₀w₁ + u₁w₀ + 2·u₁w₁) per segment.
fn mean_product(t: &[f64], u: &[f64], w: &[f64]) -> f64 {
    let mut sum = 0.0;
    for k in 1..t.len() {
        let (a, b, c, d) = (u[k - 1], u[k], w[k - 1], w[k]);
        sum += (t[k] - t[k - 1]) / 6.0 * (2.0 * a * c + a * d + b * c + 2.0 * b * d);
    }
    sum / (t[t.len() - 1] - t[0])
}

/// Harmonics up to the order `orders` (count, ≥ 1) of the signal `y` (any unit) over `t` (s) in `range`
/// (s): the last whole number of periods of `f_1` in Hz, or the range as one period without `f_1`.
///
/// Errors: [`Error::InvalidParameter`] for signals or a range that do not fit (module docs), values that
/// are not finite, a range shorter than one period, no orders or more than [`MAX_LINES`] with the
/// periods.
pub fn signal_spectrum(
    t: &[f64],
    y: &[f64],
    range: [f64; 2],
    f_1: Option<f64>,
    orders: usize,
) -> Result<SignalSpectrum> {
    let w = window(t, &[y], range, f_1)?;
    let (times, ys) = cut(t, &[y], w.from, w.to);
    spectrum_of(&times, &ys[0], &w, orders)
}

fn spectrum_of(t: &[f64], y: &[f64], w: &Window, orders: usize) -> Result<SignalSpectrum> {
    let lines = orders.saturating_mul(w.periods);
    if orders == 0 || lines > MAX_LINES {
        return Err(Error::InvalidParameter(format!(
            "spectrum: 1 to {MAX_LINES} orders times periods, got {orders} orders and {} periods",
            w.periods
        )));
    }
    if y.iter().any(|y| !y.is_finite()) {
        return Err(Error::InvalidParameter(
            "spectrum: the signal has values that are not finite in the range".into(),
        ));
    }
    let every = |z: Vec<Complex>| -> Vec<Complex> {
        z.into_iter()
            .skip(w.periods - 1)
            .step_by(w.periods)
            .collect()
    };
    let z = if lines.saturating_mul(t.len()) <= DIRECT {
        every(harmonics(t, y, lines)?.phasors())
    } else {
        // The gap between the ends goes out as a straight line there, so it is added as the jump it is.
        let plan = TrainPlan::new(t[t.len() - 1], lines);
        let mut corners = Corners::new(&plan, true);
        for (t, y) in t.iter().zip(y) {
            corners.point(&plan, *t, *y);
        }
        corners.point(&plan, t[t.len() - 1], y[0]);
        every(corners.phasors(&plan))
    };
    let harmonics: Vec<f64> = z
        .iter()
        .map(|z| z.abs() * std::f64::consts::FRAC_1_SQRT_2)
        .collect();
    let one = vec![1.0; t.len()];
    let rms = mean_product(t, y, y).max(0.0).sqrt();
    let distortion = harmonics[1..].iter().map(|y| y * y).sum::<f64>().sqrt();
    // Below the rounding of the sums there is no fundamental.
    let part = |of: f64| (of > 1e-12 * rms && rms > 0.0).then_some(distortion / of);
    let out = SignalSpectrum {
        f_1: w.f_1,
        periods: w.periods,
        start: w.from,
        mean: mean_product(t, y, &one),
        rms,
        thd_f: part(harmonics[0]),
        thd_r: part(rms),
        phase: z.iter().map(|z| z.arg()).collect(),
        harmonics,
    };
    if out.rms.is_finite() && out.harmonics.iter().all(|x| x.is_finite()) {
        Ok(out)
    } else {
        Err(Error::NonFinite("harmonics of a signal".into()))
    }
}

/// Power of a voltage and a current over a whole number of periods (module docs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PowerFigures {
    /// Fundamental frequency f_1 in Hz.
    pub f_1: f64,
    /// Number of evaluated periods (count).
    pub periods: usize,
    /// RMS voltage in V.
    pub v_rms: f64,
    /// RMS current in A.
    pub i_rms: f64,
    /// Fundamental RMS voltage in V.
    pub v_1: f64,
    /// Fundamental RMS current in A.
    pub i_1: f64,
    /// Active power P in W.
    pub p: f64,
    /// Apparent power S in VA.
    pub s: f64,
    /// Fundamental reactive power Q_1 in var, > 0 for a lagging current.
    pub q_1: f64,
    /// Angle φ_1 in rad, −π … π, by which the fundamental current lags the fundamental voltage; `None`
    /// without a fundamental in both.
    pub phi_1: Option<f64>,
    /// Displacement factor cos φ_1; `None` as for `phi_1`.
    pub cos_phi_1: Option<f64>,
    /// Power factor λ = P/S; `None` for S = 0.
    pub power_factor: Option<f64>,
    /// THD_F of the voltage up to the order [`MAINS_ORDERS`] (1).
    pub thd_v: Option<f64>,
    /// THD_F of the current up to the order [`MAINS_ORDERS`] (1).
    pub thd_i: Option<f64>,
}

/// Power figures of the voltage `v` (V) and the current `i` (A) over `t` (s) in `range` (s), for the
/// last whole number of periods of `f_1` in Hz, or for the range as one period without `f_1`. The power
/// counts > 0 when the current flows into the positive terminal of the voltage.
///
/// Errors: as [`signal_spectrum`].
pub fn power_figures(
    t: &[f64],
    v: &[f64],
    i: &[f64],
    range: [f64; 2],
    f_1: Option<f64>,
) -> Result<PowerFigures> {
    let w = window(t, &[v, i], range, f_1)?;
    let (times, ys) = cut(t, &[v, i], w.from, w.to);
    let (v, i) = (&ys[0], &ys[1]);
    let of = |y: &[f64]| spectrum_of(&times, y, &w, MAINS_ORDERS);
    let (sv, si) = (of(v)?, of(i)?);
    let p = mean_product(&times, v, i);
    let s = sv.rms * si.rms;
    let (v_1, i_1) = (sv.harmonics[0], si.harmonics[0]);
    let phi_1 = sv.thd_f.and(si.thd_f).map(|_| {
        let d = sv.phase[0] - si.phase[0];
        d.sin().atan2(d.cos())
    });
    Ok(PowerFigures {
        f_1: w.f_1,
        periods: w.periods,
        v_rms: sv.rms,
        i_rms: si.rms,
        v_1,
        i_1,
        p,
        s,
        q_1: phi_1.map_or(0.0, |phi| v_1 * i_1 * phi.sin()),
        phi_1,
        cos_phi_1: phi_1.map(f64::cos),
        power_factor: (s > 0.0).then_some(p / s),
        thd_v: sv.thd_f,
        thd_i: si.thd_f,
    })
}

/// Power of several phases together.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TotalPower {
    /// Active power in W.
    pub p: f64,
    /// Arithmetic apparent power in VA: the sum of the apparent powers of the phases.
    pub s: f64,
    /// Fundamental reactive power in var.
    pub q_1: f64,
    /// Power factor λ = P/S; `None` for S = 0.
    pub power_factor: Option<f64>,
}

/// The sum over `phases`.
pub fn total_power(phases: &[PowerFigures]) -> TotalPower {
    let sum = |f: fn(&PowerFigures) -> f64| phases.iter().map(f).sum::<f64>();
    let (p, s) = (sum(|x| x.p), sum(|x| x.s));
    TotalPower {
        p,
        s,
        q_1: sum(|x| x.q_1),
        power_factor: (s > 0.0).then_some(p / s),
    }
}

/// Harmonic currents of a device at the mains in the terms of IEC 61000-3-12.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HarmonicContent {
    /// Total harmonic current THC = √(Σ_{h=2…40} I_h²) in A.
    pub thc: f64,
    /// Partial weighted harmonic current PWHC = √(Σ_{h=14…40} h·I_h²) in A.
    pub pwhc: f64,
}

impl HarmonicContent {
    /// From the RMS currents in A of the orders 1, 2, …; orders above 40 do not count.
    pub fn new(currents: &[f64]) -> Self {
        let sum = |from: usize, weight: fn(f64) -> f64| {
            let orders = currents.iter().enumerate().take(MAINS_ORDERS);
            let terms = orders.map(|(k, i)| (k + 1, i)).filter(|(h, _)| *h >= from);
            terms.map(|(h, i)| weight(h as f64) * i * i).sum::<f64>()
        };
        Self {
            thc: sum(2, |_| 1.0).sqrt(),
            pwhc: sum(14, |h| h).sqrt(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn sampled(n: usize, end: f64, y: impl Fn(f64) -> f64) -> (Vec<f64>, Vec<f64>) {
        let t: Vec<f64> = (0..=n).map(|k| end * k as f64 / n as f64).collect();
        let y = t.iter().map(|t| y(*t)).collect();
        (t, y)
    }

    fn close(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol * b.abs().max(1.0), "{a} {b}");
    }

    /// Square wave ±A: Y_h = 4·A/(π·h·√2) for odd h. With all harmonics THD_F = √(π²/8 − 1) = 48.34 %
    /// and THD_R = √(1 − 8/π²) = 43.52 %; up to order 40 the sum ends earlier.
    #[test]
    fn square_wave() {
        let (a, f) = (5.0, 50.0);
        let mut t = vec![0.0];
        let mut y = vec![a];
        for k in 1..=7 {
            let at = k as f64 * 0.5 / f;
            let s = if k % 2 == 1 { a } else { -a };
            t.extend([at, at]);
            y.extend([s, -s]);
        }
        // 3.5 periods: the last three count, from 10 ms on.
        let s = signal_spectrum(&t, &y, [0.0, 1.0], Some(f), 40).unwrap();
        assert_eq!(s.periods, 3);
        close(s.start, 0.01, 1e-12);
        close(s.mean, 0.0, 1e-12);
        close(s.rms, a, 1e-12);
        let mut sum = 0.0;
        for h in 1..=40usize {
            let want = if h % 2 == 1 {
                4.0 * a / (PI * h as f64 * 2f64.sqrt())
            } else {
                0.0
            };
            close(s.harmonics[h - 1], want, 1e-12);
            if h > 1 {
                sum += want * want;
            }
        }
        let first = 4.0 * a / (PI * 2f64.sqrt());
        close(s.thd_f.unwrap(), sum.sqrt() / first, 1e-12);
        close(s.thd_r.unwrap(), sum.sqrt() / a, 1e-12);
        let many = signal_spectrum(&t, &y, [0.0, 1.0], Some(f), 20_000).unwrap();
        close(many.thd_f.unwrap(), (PI * PI / 8.0 - 1.0).sqrt(), 1e-4);
        close(many.thd_r.unwrap(), (1.0 - 8.0 / PI / PI).sqrt(), 1e-4);
    }

    /// Triangle ±A: Y_h = 8·A/(π²·h²·√2) for odd h, THD_F = √(π⁴/96 − 1) = 12.12 %.
    #[test]
    fn triangle_with_an_offset() {
        let t = [0.0, 0.25, 0.75, 1.25, 1.75, 2.0];
        let y = [2.0, 5.0, -1.0, 5.0, -1.0, 2.0];
        let s = signal_spectrum(&t, &y, [0.0, 2.0], Some(1.0), 99).unwrap();
        assert_eq!(s.periods, 2);
        close(s.mean, 2.0, 1e-12);
        close(s.rms, (4.0f64 + 3.0).sqrt(), 1e-12);
        for h in [1usize, 2, 3, 5, 99] {
            let odd = f64::from(u8::from(h % 2 == 1));
            let want = odd * 24.0 / (PI * h as f64).powi(2) / 2f64.sqrt();
            close(s.harmonics[h - 1], want, 1e-12);
        }
        close(s.thd_f.unwrap(), (PI.powi(4) / 96.0 - 1.0).sqrt(), 1e-5);
        // THD_R refers to the RMS value with the mean: the harmonics have √(3 − 288/π⁴), all together √7.
        let harmonics = (3.0 - 288.0 / PI.powi(4)).sqrt();
        close(s.thd_r.unwrap(), harmonics / 7f64.sqrt(), 1e-5);
        // Without a fundamental frequency the range is one period: order 2 is 1 Hz.
        let r = signal_spectrum(&t, &y, [0.0, 2.0], None, 4).unwrap();
        close(r.harmonics[1], s.harmonics[0], 1e-12);
        close(r.harmonics[0], 0.0, 1e-12);
    }

    /// Voltage of a leg with naturally sampled sine PWM (trailing edge, carrier f_c, ±1): order 1 has the
    /// modulation index m, and the carrier groups the double Fourier series of Holmes, Lipo, *Pulse Width
    /// Modulation for Power Converters* (2003), section 3.3.2: line at f_c with 2/π·(1 + J_0(πm)) (4/π of the square wave for m = 0), lines at
    /// f_c ± n·f_1 with 2/π·|J_n(πm)|. Both ways of the calculation: 500 orders × 1 period directly
    /// and 500 orders × 40 periods by the transform.
    #[test]
    fn sine_pwm_has_the_lines_of_its_double_fourier_series() {
        let (m, ratio) = (0.8, 400usize);
        let bessel = |n: f64, x: f64| {
            let steps = 2000;
            let f = |k: usize| {
                let a = PI * (k as f64 + 0.5) / steps as f64;
                (n * a - x * a.sin()).cos()
            };
            (0..steps).map(f).sum::<f64>() / steps as f64
        };
        for periods in [1usize, 40] {
            let (mut t, mut y) = (vec![0.0], vec![1.0]);
            for k in 0..ratio * periods {
                let at = |x: f64| (k as f64 + x) / ratio as f64;
                // On until the falling edge x with x = 1/2 + m/2·sin(2π·t), by bisection.
                let (mut a, mut b) = (0.0, 1.0);
                for _ in 0..50 {
                    let x = 0.5 * (a + b);
                    if x < 0.5 + 0.5 * m * (2.0 * PI * at(x)).sin() {
                        a = x;
                    } else {
                        b = x;
                    }
                }
                t.extend([at(a), at(a), at(1.0), at(1.0)]);
                y.extend([1.0, -1.0, -1.0, 1.0]);
            }
            let s = signal_spectrum(&t, &y, [0.0, periods as f64], Some(1.0), 500).unwrap();
            assert_eq!(s.periods, periods);
            let peak = |h: usize| s.harmonics[h - 1] * 2f64.sqrt();
            assert!((peak(1) - m).abs() < 1e-6, "{}", peak(1));
            let carrier = 2.0 / PI * (1.0 + bessel(0.0, PI * m));
            assert!((peak(ratio) - carrier).abs() < 1e-5, "{}", peak(ratio));
            for n in 1..=4usize {
                let want = 2.0 / PI * bessel(n as f64, PI * m).abs();
                for h in [ratio - n, ratio + n] {
                    assert!((peak(h) - want).abs() < 1e-5, "{h}: {} {want}", peak(h));
                }
            }
        }
    }

    /// The transform for long signals gives the same as the direct sums, also with a jump between the
    /// end and the start.
    #[test]
    fn long_signals_by_the_transform() {
        let (t, y) = sampled(4000, 0.1, |t| {
            (2.0 * PI * 50.0 * t).cos() + 0.3 * (2.0 * PI * 1234.0 * t).sin() + 40.0 * t
        });
        let few = signal_spectrum(&t, &y, [0.0, 0.1], Some(50.0), 100).unwrap();
        let many = signal_spectrum(&t, &y, [0.0, 0.1], Some(50.0), 3000).unwrap();
        for k in 0..100 {
            close(many.harmonics[k], few.harmonics[k], 1e-9);
            let d = many.phase[k] - few.phase[k];
            assert!(d.sin().abs() < 1e-6, "{k} {d}");
        }
    }

    /// V and I as sines with a phase shift: P = V·I·cos φ, Q_1 = V·I·sin φ, λ = cos φ.
    #[test]
    fn power_of_shifted_sines() {
        let w = 2.0 * PI * 50.0;
        for phi in [0.0, PI / 3.0, -PI / 4.0, 2.5] {
            let (t, v) = sampled(20_000, 0.047, |t| 325.0 * (w * t).sin());
            let (_, i) = sampled(20_000, 0.047, |t| 10.0 * (w * t - phi).sin());
            let p = power_figures(&t, &v, &i, [0.0, 0.047], Some(50.0)).unwrap();
            assert_eq!(p.periods, 2);
            let s = 325.0 * 10.0 / 2.0;
            close(p.s, s, 1e-5);
            assert!((p.p - s * phi.cos()).abs() < 1e-5 * s);
            assert!((p.q_1 - s * phi.sin()).abs() < 1e-5 * s);
            close(p.power_factor.unwrap(), phi.cos(), 1e-5);
            close(p.cos_phi_1.unwrap(), phi.cos(), 1e-5);
            close(p.phi_1.unwrap(), phi, 1e-5);
            assert!(p.thd_i.unwrap() < 1e-4);
            let three = total_power(&[p.clone(), p.clone(), p]);
            assert!((three.p - 3.0 * s * phi.cos()).abs() < 1e-4 * s);
            close(three.power_factor.unwrap(), phi.cos(), 1e-5);
        }
    }

    /// Diode bridge with a smooth direct current I: the mains current is a square wave in phase with
    /// the voltage. λ = 2·√2/π = 0.9003, cos φ_1 = 1, THD_F = 48.34 % (N. Mohan et al., *Power
    /// Electronics*, 3rd ed., section 5-3-2).
    #[test]
    fn diode_bridge_with_smooth_current() {
        let (n, f) = (10_000, 50.0);
        let (mut t, mut v, mut i) = (vec![], vec![], vec![]);
        for half in 0..2 {
            for k in 0..=n {
                let x = (half as f64 + k as f64 / n as f64) * 0.5 / f;
                t.push(x);
                v.push(325.0 * (2.0 * PI * f * x).sin());
                i.push(if half == 0 { 8.0 } else { -8.0 });
            }
        }
        let p = power_figures(&t, &v, &i, [0.0, 0.02], Some(f)).unwrap();
        close(p.power_factor.unwrap(), 2.0 * 2f64.sqrt() / PI, 1e-6);
        close(p.cos_phi_1.unwrap(), 1.0, 1e-9);
        close(p.p, 2.0 * 325.0 / PI * 8.0, 1e-6);
        let s = signal_spectrum(&t, &i, [0.0, 0.02], Some(f), 40).unwrap();
        let c = HarmonicContent::new(&s.harmonics);
        let i_1 = s.harmonics[0];
        // I_h = I_1/h for odd h: PWHC² = I_1²·Σ 1/h over 15 … 39.
        let sum = |from: usize, p: i32| -> f64 {
            (from..40).step_by(2).map(|h| (h as f64).powi(-p)).sum()
        };
        close(c.thc, i_1 * sum(3, 2).sqrt(), 1e-9);
        close(c.pwhc, i_1 * sum(15, 1).sqrt(), 1e-9);
    }

    #[test]
    fn bad_input_is_an_error() {
        let (t, y) = ([0.0, 1.0, 2.0], [0.0, 1.0, 0.0]);
        let e = |t: &[f64], y: &[f64], r, f, n| {
            matches!(
                signal_spectrum(t, y, r, f, n),
                Err(Error::InvalidParameter(_))
            )
        };
        assert!(e(&t, &y[..2], [0.0, 2.0], None, 5));
        assert!(e(&t[..1], &y[..1], [0.0, 2.0], None, 5));
        assert!(e(&t, &y, [3.0, 4.0], None, 5));
        assert!(e(&t, &y, [f64::NAN, 4.0], None, 0));
        assert!(e(&t, &y, [0.0, 2.0], Some(0.4), 5));
        assert!(e(&t, &y, [0.0, 2.0], Some(-1.0), 5));
        assert!(e(&t, &y, [0.0, 2.0], None, 0));
        assert!(e(&t, &y, [0.0, 2.0], None, MAX_LINES + 1));
        assert!(e(&t, &[0.0, f64::NAN, 1.0], [0.0, 2.0], None, 5));
        assert!(e(&[0.0, 2.0, 1.0], &y, [0.0, 2.0], None, 5));
        // A signal of 0 has no distortion.
        let s = signal_spectrum(&t, &[0.0; 3], [0.0, 2.0], None, 5).unwrap();
        assert_eq!((s.rms, s.thd_f, s.thd_r), (0.0, None, None));
    }
}
