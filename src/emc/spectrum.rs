//! Harmonics of a piecewise-linear signal.

use serde::{Deserialize, Serialize};

use crate::circuit::ac::Complex;
use crate::losses::fourier;
use crate::{Error, Result};

/// Fourier series of a periodic signal:
/// `y(t) = mean + Σ_k √2·rms[k−1]·cos(2π·k·f_0·(t − t_0) + phase[k−1])`, k = 1 … n, with t_0 the
/// first time point of the signal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Harmonics {
    /// Fundamental frequency f_0 = 1/T in Hz.
    pub f_0: f64,
    /// Mean value (unit of the signal).
    pub mean: f64,
    /// RMS value of harmonic k at index k − 1 (unit of the signal).
    pub rms: Vec<f64>,
    /// Phase of harmonic k at index k − 1 in rad, −π … π, of a cosine; 0 for an amplitude of 0.
    pub phase: Vec<f64>,
}

impl Harmonics {
    /// Frequency of harmonic `k` (count, from 1) in Hz.
    pub fn frequency(&self, k: usize) -> f64 {
        k as f64 * self.f_0
    }

    /// Phasors (peak, of a cosine; unit of the signal) of the harmonics 1, 2, …
    pub fn phasors(&self) -> Vec<Complex> {
        let of = |(rms, phase): (&f64, &f64)| {
            let (s, c) = phase.sin_cos();
            Complex::new(c, s) * (std::f64::consts::SQRT_2 * rms)
        };
        self.rms.iter().zip(&self.phase).map(of).collect()
    }
}

/// Harmonics k = 1 … `n` (≥ 1) of one period of the signal `y` (any unit) at the times `t` in s:
/// non-decreasing, any spacing, a repeated time is a jump (left, then right limit). The period is
/// `t[last] − t[0]` > 0; between the points the signal is linear.
///
/// The integrals are exact for every linear segment, as in
/// [`crate::losses::periodic_current_spectrum`]: with ω_k = 2πk/T
///
/// ```text
/// c_k = (1/T) Σ_corners e^{−jω_k (t_p − t_0)} · [ j·(y_p⁻ − y_p⁺)/ω_k + (s_p⁻ − s_p⁺)/ω_k² ]
/// rms_k = √2·|c_k|,   phase_k = arg c_k
/// ```
///
/// with the values y and slopes s left and right of each corner. No aliasing occurs, so the step
/// length of the solver sets the accuracy, not a sampling grid.
///
/// A signal that does not end where it began has a jump at the end of the period.
///
/// Errors: [`Error::InvalidParameter`] for fewer than 2 points, different lengths, values that
/// are not finite, decreasing times, a period of 0 or `n = 0`; [`Error::NonFinite`] on overflow.
pub fn harmonics(t: &[f64], y: &[f64], n: usize) -> Result<Harmonics> {
    let f = fourier(t, y, n)?;
    let rms: Vec<f64> =
        f.re.iter()
            .zip(&f.im)
            .map(|(re, im)| std::f64::consts::SQRT_2 * re.hypot(*im) / f.period)
            .collect();
    if !f.mean.is_finite() || rms.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFinite("harmonics of a signal".into()));
    }
    let phase = f.re.iter().zip(&f.im).map(|(re, im)| im.atan2(*re));
    Ok(Harmonics {
        f_0: 1.0 / f.period,
        mean: f.mean,
        phase: phase.collect(),
        rms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Trapezoid from 0 to `a` with equal edges `t_e` and pulse width `t_w` at half height
    /// (Paul, *Introduction to Electromagnetic Compatibility*, 2nd ed., section 3.2):
    /// |c_k|·2 = 2·a·(t_w/T)·|sinc(π k t_w/T)|·|sinc(π k t_e/T)|.
    #[test]
    fn trapezoid_matches_the_closed_form() {
        let (period, a, t_w, t_e) = (10e-6, 400.0, 3.7e-6, 50e-9);
        let t = [0.0, t_e, t_w, t_w + t_e, period];
        let y = [0.0, a, a, 0.0, 0.0];
        let h = harmonics(&t, &y, 400).unwrap();
        assert!((h.mean - a * t_w / period).abs() < 1e-9 * a);
        let sinc = |x: f64| x.sin() / x;
        for k in 1..=400 {
            let x = PI * k as f64 / period;
            let rms = 2.0 * a * t_w / period * (sinc(x * t_w) * sinc(x * t_e)).abs() / 2f64.sqrt();
            assert!((h.rms[k - 1] - rms).abs() < 1e-9 * a, "harmonic {k}");
        }
        assert!((h.frequency(3) - 300e3).abs() < 1e-3);
    }

    /// Square wave ±1 that starts with its rising edge: 4/(π k)·sin(k ω t) for odd k, i.e. a
    /// cosine of phase −π/2; even harmonics are 0. Shifting it by τ turns the phase by −k ω τ.
    #[test]
    fn square_wave_amplitude_and_phase() {
        let t = [0.0, 0.5, 0.5, 1.0];
        let y = [1.0, 1.0, -1.0, -1.0];
        let h = harmonics(&t, &y, 9).unwrap();
        for k in (1..=9).step_by(2) {
            let rms = 4.0 / (PI * k as f64) / 2f64.sqrt();
            assert!((h.rms[k - 1] - rms).abs() < 1e-12);
            assert!((h.phase[k - 1] + PI / 2.0).abs() < 1e-9);
        }
        for k in (2..=8).step_by(2) {
            assert!(h.rms[k - 1] < 1e-12);
        }
        let tau = 0.1;
        let t = [0.0, tau, tau, 0.5 + tau, 0.5 + tau, 1.0];
        let y = [-1.0, -1.0, 1.0, 1.0, -1.0, -1.0];
        let h = harmonics(&t, &y, 3).unwrap();
        assert!((h.phase[0] - (-PI / 2.0 - 2.0 * PI * tau)).abs() < 1e-9);
    }

    /// The series sums up to the signal (uneven time steps, no symmetry).
    #[test]
    fn series_gives_the_signal_back() {
        let t = [2.0, 2.3, 2.35, 2.9, 3.0];
        let y = [1.0, 4.0, -2.0, 0.5, 1.0];
        let h = harmonics(&t, &y, 4000).unwrap();
        for (x, want) in [(2.15, 2.5), (2.6, -2.0 + 2.5 * 0.25 / 0.55), (2.95, 0.75)] {
            let mut sum = h.mean;
            for k in 1..=4000 {
                let arg = 2.0 * PI * h.frequency(k) * (x - 2.0) + h.phase[k - 1];
                sum += 2f64.sqrt() * h.rms[k - 1] * arg.cos();
            }
            assert!((sum - want).abs() < 2e-3, "at {x}: {sum} instead of {want}");
        }
    }

    #[test]
    fn bad_input_is_an_error() {
        assert!(harmonics(&[0.0, 1.0], &[0.0, 1.0], 0).is_err());
        assert!(harmonics(&[0.0], &[0.0], 1).is_err());
        assert!(harmonics(&[0.0, 0.0], &[0.0, 1.0], 1).is_err());
        assert!(harmonics(&[0.0, 1.0], &[0.0, f64::NAN], 1).is_err());
        assert!(harmonics(&[1.0, 0.0], &[0.0, 1.0], 1).is_err());
    }
}
