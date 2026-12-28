//! Measuring receiver of CISPR 16-1-1 for band B (150 kHz to 30 MHz) and bands C and D (30 MHz to 1 GHz):
//! what its peak, quasi-peak and average detectors read for a signal with many spectral lines in its
//! bandwidth.
//!
//! A receiver tuned to the frequency f_t passes the lines c_k around it with the weight H of its
//! intermediate-frequency filter and rectifies the sum. The envelope of a periodic signal is
//! periodic too:
//!
//! ```text
//! A(t) = |Σ_k H(k·f_0 − f_t)·c_k·e^(j2π·k·f_0·t)|,   H(Δf) = 2^(−(2·Δf/B)²)
//! ```
//!
//! with the bandwidth B at −6 dB ([`Band::bandwidth`]). CISPR 16-1-1 gives a tolerance scheme for the filter and no
//! formula; the Gaussian shape is the one of common receivers.
//!
//! - **Peak** detector: the largest value of A.
//! - **Quasi-peak** detector: a capacitor that a diode charges from the intermediate-frequency
//!   voltage through a resistor and that another resistor discharges. While A exceeds the capacitor
//!   voltage V, the diode conducts for a part of every cycle of the carrier, and the mean charging
//!   current gives
//!
//!   ```text
//!   dV/dt = A·(√(1 − x²) − x·arccos x)/(π·τ_1) − V/τ_d,   x = V/A
//!   ```
//!
//!   The standard defines the charge time constant by the response to a sine that is switched on: 63 %
//!   of the final value after 1 ms. That sets the time constant τ_1 of the resistor
//!   (`Constants::charge_rc`), and not 1 ms itself. A plain RC charging from A would miss the pulse response of
//!   the standard at low repetition frequencies.
//! - **Average** detector: the mean of A.
//!
//! Quasi-peak and average voltage then pass the critically damped meter with its time constant; the reading is the largest deflection. All readings are the RMS value of a sine that gives
//! the same reading, so for a single line in the bandwidth all three are its RMS value.
//!
//! Time constants and bandwidth: CISPR 16-1-1:2006, 4.2, Table 1 and Table 2. The pulse response is
//! checked in `tests/emc_receiver.rs`. Noise, overload and the step times of a real receiver are not
//! part of the model.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use super::transform::Fft;
use super::{dbuv, Disturbance, LimitLine, Margin, F_MIN};
use crate::circuit::ac::Complex;
use crate::{Error, Result};

/// Bandwidth of the receiver in band B at −6 dB in Hz.
pub const BANDWIDTH: f64 = 9e3;

/// Bandwidth of the receiver in bands C and D at −6 dB in Hz.
pub const BANDWIDTH_CD: f64 = 120e3;

/// Frequency band of the receiver, which sets its bandwidth and its time constants (CISPR 16-1-1:2006,
/// Table 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Band {
    /// Band B, 150 kHz to 30 MHz: 9 kHz, discharge in 160 ms, meter 160 ms.
    #[default]
    B,
    /// Bands C and D, 30 MHz to 1 GHz: 120 kHz, discharge in 550 ms, meter 100 ms.
    Cd,
}

/// Values of the receiver in one band.
#[derive(Clone, Copy)]
struct Constants {
    /// Bandwidth at −6 dB in Hz.
    bandwidth: f64,
    /// Discharge time constant of the quasi-peak detector in s.
    discharge: f64,
    /// Time constant of the critically damped meter in s.
    meter: f64,
    /// Time constant τ_1 in s of the charging resistor with the capacitor of the quasi-peak detector:
    /// the detector reaches 63.2 % of its final value 1 ms after a sine is switched on (test
    /// `the_charge_time_constant_is_1_ms`).
    charge_rc: f64,
    /// Reading of the quasi-peak detector for a sine with A = 1, where charge and discharge are equal.
    sine_reading: f64,
}

impl Band {
    fn constants(self) -> Constants {
        match self {
            Self::B => Constants {
                bandwidth: BANDWIDTH,
                discharge: 160e-3,
                meter: 160e-3,
                charge_rc: 2.547e-4,
                sine_reading: 0.970_208,
            },
            Self::Cd => Constants {
                bandwidth: BANDWIDTH_CD,
                discharge: 550e-3,
                meter: 100e-3,
                charge_rc: 2.458e-4,
                sine_reading: 0.986_934,
            },
        }
    }

    /// Bandwidth at −6 dB in Hz.
    pub fn bandwidth(self) -> f64 {
        self.constants().bandwidth
    }

    /// Largest distance between two tuned frequencies in Hz: a line in the middle between them reads
    /// 0.4 dB low.
    pub fn tuning_step(self) -> f64 {
        self.bandwidth() / 4.0
    }
}

/// Distance from the tuned frequency in bandwidths beyond which the filter passes nothing: 104 dB
/// down.
pub(super) const FILTER_REACH: f64 = 2.08;

/// Smallest number of samples of the envelope over a period (count).
const MIN_SAMPLES: usize = 512;

/// Largest distance between two tuned frequencies in Hz: a line in the middle between them reads
/// 0.4 dB low.
pub const TUNING_STEP: f64 = BANDWIDTH / 4.0;

/// Detector of a [`Receiver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectorKind {
    /// Peak.
    Peak,
    /// Quasi-peak.
    QuasiPeak,
    /// Average.
    Average,
}

/// Readings of the three detectors at one tuned frequency, or levels of them.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Reading {
    /// Peak detector in V (RMS of the sine that gives the same reading).
    pub peak: f64,
    /// Quasi-peak detector in V.
    pub quasi_peak: f64,
    /// Average detector in V.
    pub average: f64,
}

/// A receiver for a signal that repeats with a given frequency.
pub struct Receiver {
    band: Constants,
    f_0: f64,
    fft: Fft,
    envelope: Vec<f64>,
    detected: Vec<f64>,
    /// Voltage of the quasi-peak detector at the end of the period for the last reading, as a part of
    /// the peak value (1): the start of the search for the next one.
    held: f64,
}

impl Receiver {
    /// For band B and signals whose spectral lines are multiples of `f_0` in Hz (finite, > 0).
    ///
    /// Errors: as [`Self::for_band`].
    pub fn new(f_0: f64) -> Result<Self> {
        Self::for_band(f_0, Band::B)
    }

    /// For `band` and signals whose spectral lines are multiples of `f_0` in Hz (finite, > 0).
    ///
    /// Errors: [`Error::InvalidParameter`] for another `f_0`, or one so low (in band B below about
    /// 0.01 Hz, else 0.13 Hz) that more than 2²⁴ samples of the envelope are needed.
    pub fn for_band(f_0: f64, band: Band) -> Result<Self> {
        let band = band.constants();
        let lines = 2.0 * FILTER_REACH * band.bandwidth / f_0;
        if !(f_0.is_finite() && f_0 > 0.0 && lines < 4e6) {
            return Err(Error::InvalidParameter(format!(
                "receiver: the repetition frequency must be finite and at least {:.2} Hz, got {f_0}",
                band.bandwidth / 9e5
            )));
        }
        // Four times the lines within the reach, which is 16 samples per 1/B of the envelope. Two equal
        // lines at ±10 kHz, whose sum beats fastest and has cusps, then read 0.1 dB low with the
        // quasi-peak detector; twice the lines give 0.4 dB.
        let samples = (4.0 * lines) as usize;
        let samples = samples.next_power_of_two().max(MIN_SAMPLES);
        Ok(Self {
            band,
            f_0,
            fft: Fft::new(samples),
            envelope: Vec::new(),
            detected: Vec::new(),
            held: 0.5,
        })
    }

    /// Numbers of the harmonics that pass the filter at the tuned frequency `f_t` in Hz, first and last.
    fn passed(&self, f_t: f64) -> [usize; 2] {
        let reach = FILTER_REACH * self.band.bandwidth;
        [
            ((f_t - reach) / self.f_0).ceil().max(1.0) as usize,
            ((f_t + reach) / self.f_0).floor() as usize,
        ]
    }

    /// Part that the filter tuned to `f_t` in Hz passes of the amplitude of harmonic `k`.
    fn pass(&self, f_t: f64, k: usize) -> f64 {
        let d = (k as f64 * self.f_0 - f_t) / (0.5 * self.band.bandwidth);
        (-(d * d)).exp2()
    }

    /// Sum of the squares of the filtered harmonics in V² at the tuned frequency `f_t` in Hz, twice the
    /// mean square of the filtered signal. `line` as for [`Self::read`].
    pub(super) fn power(&self, f_t: f64, line: impl Fn(usize) -> Complex) -> f64 {
        let [first, last] = self.passed(f_t);
        (first..=last)
            .map(|k| (line(k).abs() * self.pass(f_t, k)).powi(2))
            .sum()
    }

    /// Filtered signal in V (peak) over one period at the tuned frequency `f_t` in Hz (finite, > 0),
    /// against a carrier close to it. `line(k)` is the phasor (peak, in V) of the harmonic k ≥ 1.
    fn filtered(&self, f_t: f64, line: impl Fn(usize) -> Complex) -> Vec<Complex> {
        let n = self.fft.n();
        let [first, last] = self.passed(f_t);
        let mut z = vec![Complex::ZERO; n];
        for k in first..=last {
            // The transform has e^(−j…): with the lines in reverse it sums e^(+j…), so time runs forward.
            z[(n - (k - first) % n) % n] = line(k) * self.pass(f_t, k);
        }
        self.fft.forward(&mut z);
        z
    }

    /// Readings of the envelope |`z`| (V, peak) over one period.
    fn detect(&mut self, z: impl Iterator<Item = Complex>) -> Reading {
        self.envelope.clear();
        self.envelope
            .extend(z.map(|z| (z.re * z.re + z.im * z.im).sqrt()));
        let a = &self.envelope;
        let dt = 1.0 / (self.f_0 * a.len() as f64);
        let peak = a.iter().fold(0.0f64, |m, x| m.max(*x));
        let average = metered(a, dt, self.band.meter);
        quasi_peak(&self.band, a, dt, peak, &mut self.held, &mut self.detected);
        let quasi_peak = metered(&self.detected, dt, self.band.meter) / self.band.sine_reading;
        // A constant envelope reads the same everywhere; rounding must not change the order.
        let quasi_peak = quasi_peak.min(peak).max(average);
        let rms = std::f64::consts::FRAC_1_SQRT_2;
        Reading {
            peak: peak * rms,
            quasi_peak: quasi_peak * rms,
            average: average * rms,
        }
    }

    /// Readings at the tuned frequency `f_t` in Hz (finite, > 0) for the signal whose harmonic k ≥ 1
    /// has the phasor `line(k)` (peak, in V).
    pub fn read(&mut self, f_t: f64, line: impl Fn(usize) -> Complex) -> Reading {
        let z = self.filtered(f_t, line);
        self.detect(z.into_iter())
    }
}

/// √(1 − x²) − x·arccos x and arccos x for 0 ≤ x ≤ 1 with an error below 1e-8: the detector needs them
/// some 10⁸ times. arccos x = √(1 − x)·p(x), where p has no singularity; its coefficients are a least
/// squares fit on the Chebyshev nodes.
fn conduction(x: f64) -> (f64, f64) {
    const P: [f64; 9] = [
        1.570_796_323_177,
        -0.214_601_226_250,
        0.089_031_471_643,
        -0.050_604_003_732,
        0.032_611_384_069,
        -0.020_812_150_699,
        0.011_126_960_108,
        -0.004_034_589_388,
        0.000_699_396_134,
    ];
    let root = (1.0 - x).max(0.0).sqrt();
    let p = P.iter().rev().fold(0.0, |s, c| s * x + c);
    // Close to x = 1 the difference is (2√2/3)·(1 − x)^1.5: the rounding of p must not make it < 0.
    let g = (root * ((1.0 + x).sqrt() - x * p)).max(0.0);
    (g, root * p)
}

/// Voltage of the quasi-peak detector in V over one period of the envelope `a` (V, samples every `dt` in
/// s, largest value `peak`), in the periodic steady state. `held` is the voltage at the start and at the
/// end as a part of `peak`: on entry a guess.
fn quasi_peak(band: &Constants, a: &[f64], dt: f64, peak: f64, held: &mut f64, out: &mut Vec<f64>) {
    out.clear();
    if peak <= 0.0 {
        out.resize(a.len(), 0.0);
        return;
    }
    let rate = 1.0 / (PI * band.charge_rc);
    // Charging rate in V/s and its derivative by V in 1/s.
    let charge = |a: f64, v: f64| {
        if v >= a {
            return (0.0, 0.0);
        }
        let (g, angle) = conduction(v / a);
        (rate * a * g, -rate * angle)
    };
    // Exponential midpoint rule. Newton's iteration for V(T) = V(0): V(T) is a convex and rising
    // function of V(0) with a slope below 1.
    let half = (-0.5 * dt / band.discharge).exp();
    let full = half * half;
    let mut start = *held * peak;
    for _ in 0..30 {
        out.clear();
        let (mut v, mut slope) = (start, 1.0);
        for (&now, &next) in a.iter().zip(a[1..].iter().chain(a.first())) {
            let middle = 0.5 * (now + next);
            if v >= now.max(middle) {
                v *= full;
                slope *= full;
            } else {
                let (c, _) = charge(now, v);
                let (c, d) = charge(middle, (v + 0.5 * dt * c) * half);
                v = v * full + dt * c * half;
                slope *= full + dt * d * half;
            }
            out.push(v);
        }
        let gap = v - start;
        start = (start + gap / (1.0 - slope).max(1e-6)).clamp(0.0, peak);
        if gap.abs() <= 1e-5 * v {
            break;
        }
    }
    *held = start / peak;
}

/// Largest deflection of the critically damped meter for the periodic signal `y` with samples every
/// `dt` in s and the time constant `tau` in s: two equal first-order lags in series, each in its periodic steady state.
fn metered(y: &[f64], dt: f64, tau: f64) -> f64 {
    let keep = (-dt / tau).exp();
    let lag = |y: &[f64]| -> Vec<f64> {
        let run = |start: f64, out: &mut dyn FnMut(f64)| {
            y.iter().fold(start, |s, y| {
                let s = s * keep + y * (1.0 - keep);
                out(s);
                s
            })
        };
        let end = run(0.0, &mut |_| {});
        let start = end / -(-(dt * y.len() as f64) / tau).exp_m1();
        let mut out = Vec::with_capacity(y.len());
        run(start, &mut |s| out.push(s));
        out
    };
    lag(&lag(y)).into_iter().fold(0.0, f64::max)
}

/// Levels of the three detectors over the tuned frequencies in dBµV, or in dBµA for a current.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Detected {
    /// Peak detector.
    pub peak: Vec<f64>,
    /// Quasi-peak detector.
    pub quasi_peak: Vec<f64>,
    /// Average detector.
    pub average: Vec<f64>,
}

impl Detected {
    pub(super) fn push(&mut self, r: Reading) {
        self.peak.push(dbuv(r.peak));
        self.quasi_peak.push(dbuv(r.quasi_peak));
        self.average.push(dbuv(r.average));
    }

    /// Levels of `detector` in dBµV.
    pub fn levels(&self, detector: DetectorKind) -> &[f64] {
        match detector {
            DetectorKind::Peak => &self.peak,
            DetectorKind::QuasiPeak => &self.quasi_peak,
            DetectorKind::Average => &self.average,
        }
    }
}

/// Disturbance voltage of two lines as a receiver reads it (parts as in [`Disturbance`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReceiverSpectrum {
    /// Frequency in Hz with which the disturbance voltage repeats.
    pub f_0: f64,
    /// Tuned frequencies in Hz, ascending, at most [`TUNING_STEP`] apart.
    pub f: Vec<f64>,
    /// Line 1.
    pub line_1: Detected,
    /// Line 2.
    pub line_2: Detected,
    /// Common mode.
    pub common: Detected,
    /// Differential mode.
    pub differential: Detected,
}

impl ReceiverSpectrum {
    /// Readings for the voltages of both lines whose harmonics 1, 2, … of `f_0` (Hz) have the phasors
    /// `v_1` and `v_2` (peak, in V), at the tuned frequencies `f` in Hz (finite, > 0).
    ///
    /// The filter reaches 19 kHz beyond the tuned frequency; harmonics that the slices do not hold
    /// count as 0.
    ///
    /// Errors: [`Error::InvalidParameter`] for invalid frequencies or slices of different length.
    pub fn from_phasors(f_0: f64, v_1: &[Complex], v_2: &[Complex], f: Vec<f64>) -> Result<Self> {
        if v_1.len() != v_2.len() {
            return Err(Error::InvalidParameter(
                "receiver: both lines need the same number of harmonics".into(),
            ));
        }
        if let Some(f) = f.iter().find(|f| !(f.is_finite() && **f > 0.0)) {
            return Err(Error::InvalidParameter(format!(
                "receiver: tuned frequencies must be finite and > 0 Hz, got {f}"
            )));
        }
        let mut receiver = Receiver::new(f_0)?;
        let mut out = Self {
            f_0,
            f: Vec::new(),
            line_1: Detected::default(),
            line_2: Detected::default(),
            common: Detected::default(),
            differential: Detected::default(),
        };
        for &f_t in &f {
            let line = |v: &[Complex], k: usize| v.get(k - 1).copied().unwrap_or(Complex::ZERO);
            let a = receiver.filtered(f_t, |k| line(v_1, k));
            let b = receiver.filtered(f_t, |k| line(v_2, k));
            let both = || a.iter().zip(&b);
            out.line_1.push(receiver.detect(a.iter().copied()));
            out.line_2.push(receiver.detect(b.iter().copied()));
            let common = both().map(|(a, b)| (*a + *b) * 0.5);
            out.common.push(receiver.detect(common));
            let differential = both().map(|(a, b)| (*a - *b) * 0.5);
            out.differential.push(receiver.detect(differential));
        }
        out.f = f;
        Ok(out)
    }

    /// Tuned frequencies in Hz from [`F_MIN`] to `f_max` at most [`TUNING_STEP`] apart, with every
    /// multiple of `carrier` in Hz among them if there is one: the strongest lines of a converter.
    pub fn tuning(carrier: Option<f64>, f_max: f64) -> Vec<f64> {
        tuned_frequencies(carrier, [F_MIN, f_max], TUNING_STEP)
    }

    /// The levels of one detector as a [`Disturbance`], whose frequencies are the tuned ones here.
    pub fn disturbance(&self, detector: DetectorKind) -> Disturbance {
        let levels = |d: &Detected| d.levels(detector).to_vec();
        Disturbance {
            f_0: self.f_0,
            f: self.f.clone(),
            line_1: levels(&self.line_1),
            line_2: levels(&self.line_2),
            common: levels(&self.common),
            differential: levels(&self.differential),
        }
    }

    /// Margins of the readings of `detector` to `limit`, as [`Disturbance::margins`].
    ///
    /// Errors: [`Error::InvalidParameter`] for an invalid limit.
    pub fn margins(&self, limit: &LimitLine, detector: DetectorKind) -> Result<Vec<Margin>> {
        self.disturbance(detector).margins(limit)
    }
}

/// Frequencies in Hz over the range [first, last] at most `spacing` (Hz) apart, with every multiple of
/// `carrier` in Hz among them if there is one, and with both ends.
pub(super) fn tuned_frequencies(
    carrier: Option<f64>,
    [from, to]: [f64; 2],
    spacing: f64,
) -> Vec<f64> {
    let step = match carrier.filter(|c| c.is_finite() && *c > 0.0) {
        // More than 1000 multiples to a bandwidth are no single lines any more.
        Some(c) if c >= 1e-3 * spacing => {
            if c >= spacing {
                c / (c / spacing * (1.0 - 1e-9)).ceil()
            } else {
                c * (spacing / c).floor()
            }
        }
        _ => spacing,
    };
    let first = (from / step * (1.0 - 1e-9)).ceil() as usize;
    let last = (to / step * (1.0 + 1e-9)).floor() as usize;
    let mut f: Vec<f64> = (first..=last).map(|k| k as f64 * step).collect();
    // The ends of the range belong to the measurement.
    if f.first().is_none_or(|f| *f > from * (1.0 + 1e-9)) {
        f.insert(0, from);
    }
    if f.last().is_some_and(|f| *f < to * (1.0 - 1e-9)) {
        f.push(to);
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two equal lines on both sides of the tuned frequency: the envelope 2·|cos(2π·Δf·t)| has the mean
    /// 2/π of its peak, and the quasi-peak reading does not depend on the length of the period.
    #[test]
    fn two_beating_lines() {
        let db = |x: f64| 20.0 * x.log10();
        let mut quasi = Vec::new();
        for f_0 in [10e3, 2e3, 50.0] {
            let mut r = Receiver::new(f_0).unwrap();
            let line = |k: usize| match (k as f64 * f_0 - 1e6).abs() - 10e3 {
                d if d.abs() < 1.0 => Complex::new(1.0, 0.0),
                _ => Complex::ZERO,
            };
            let x = r.read(1e6, line);
            // 2·H(10 kHz) = 2·2^(−(20/9)²).
            let peak = 2.0 * (-(20.0f64 / 9.0).powi(2)).exp2() * std::f64::consts::FRAC_1_SQRT_2;
            assert!(db(x.peak / peak).abs() < 0.01, "{f_0}: {x:?}");
            assert!(
                db(x.average / x.peak * PI / 2.0).abs() < 0.01,
                "{f_0}: {x:?}"
            );
            quasi.push(db(x.quasi_peak / x.peak));
        }
        // −0.60 dB is the limit for many samples.
        assert!(quasi.iter().all(|q| (q + 0.60).abs() < 0.11), "{quasi:?}");
    }

    /// A sine that is switched on at t = 0: 63.2 % of the final value after 1 ms (the definition of
    /// the charge time constant, CISPR 16-1-1, 3.2), and `sine_reading` at the end. Integrated here
    /// with steps of 0.1 µs, not with the code above.
    #[test]
    fn the_charge_time_constant_is_1_ms() {
        for band in [Band::B, Band::Cd] {
            let c = band.constants();
            let dt = 1e-7;
            let rate = |v: f64| {
                ((1.0 - v * v).sqrt() - v * v.acos()) / (PI * c.charge_rc) - v / c.discharge
            };
            let mut v = 0.0;
            let mut at_1_ms = 0.0;
            for k in 0..300_000 {
                if k == 10_000 {
                    at_1_ms = v;
                }
                let half = v + 0.5 * dt * rate(v);
                v += dt * rate(half);
            }
            assert!((v - c.sine_reading).abs() < 1e-5, "{band:?}: {v}");
            let part = at_1_ms / v;
            assert!(
                (part - (1.0 - (-1f64).exp())).abs() < 1e-3,
                "{band:?}: {part}"
            );
        }
    }

    #[test]
    fn conduction_equals_the_exact_functions() {
        for k in 0..=1000 {
            let x = k as f64 / 1000.0;
            let (g, angle) = conduction(x);
            assert!((angle - x.acos()).abs() < 1e-8, "{x}");
            let want = (1.0 - x * x).sqrt() - x * x.acos();
            assert!((g - want).abs() < 1e-8, "{x}: {g} {want}");
        }
    }

    #[test]
    fn a_sine_reads_its_rms_value_with_all_detectors() {
        for f_0 in [50.0, 9e3, 100e3] {
            let k_0 = (300e3 / f_0) as usize;
            let line = |k: usize| {
                if k == k_0 {
                    Complex::new(0.0, 2f64.sqrt())
                } else {
                    Complex::ZERO
                }
            };
            let mut r = Receiver::new(f_0).unwrap();
            let on = r.read(k_0 as f64 * f_0, line);
            // Half a bandwidth beside the line the filter is 6 dB down.
            let beside = r.read(k_0 as f64 * f_0 + 4.5e3, line);
            for (x, want) in [(on, 1.0), (beside, 0.5)] {
                assert!((x.peak - want).abs() < 1e-9, "{f_0}: {x:?}");
                assert!((x.quasi_peak - want).abs() < 1e-3 * want, "{f_0}: {x:?}");
                assert!((x.average - want).abs() < 1e-9, "{f_0}: {x:?}");
            }
        }
    }

    #[test]
    fn tuned_frequencies_hold_the_multiples_of_the_carrier() {
        for carrier in [None, Some(20e3), Some(16.7e3), Some(1e3), Some(100e3)] {
            let f = ReceiverSpectrum::tuning(carrier, 30e6);
            assert!((f[0] - 150e3).abs() < 1.0 && (f[f.len() - 1] - 30e6).abs() < 1.0);
            assert!(f.windows(2).all(|w| w[1] > w[0] && w[1] - w[0] <= 2250.001));
            if let Some(c) = carrier.filter(|c| *c > 2250.0) {
                let m = 20.0 * c;
                assert!(f.iter().any(|f| (f - m).abs() < 1e-3), "{carrier:?}");
            }
        }
    }
}
