//! Loop gain of a closed loop with any controller, measured in the simulation as with a frequency
//! response analyser.

use std::cell::Cell;
use std::f64::consts::{PI, TAU};

use serde::{Deserialize, Serialize};

use super::super::ac::Complex;
use super::super::switching::RunSetup;
use super::super::{
    Circuit, Control, ControlLoop, ControlSample, Controller, DriveKind, Progress, Recording,
    SwitchingOptions, MAX_RECORDED_VALUES,
};
use super::cis;
use crate::{Error, Result};

/// Most frequencies of one measurement of the loop gain (count): they share the amplitude.
pub const MAX_LOOP_FREQUENCIES: usize = 200;

/// Most samples in a window of the measurement (count).
const MAX_WINDOW: f64 = 2e6;

/// Options of [`loop_gain`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoopGainOptions {
    /// Index of the output of the controller at which the loop is opened: a duty cycle, or after these an
    /// entry of [`ControlLoop::drives`] other than a state.
    pub output: usize,
    /// Peak value of the test signal in the unit of the output (finite, > 0): small enough for the
    /// loop to stay linear, large enough against the tolerance of the integration.
    pub amplitude: f64,
    /// Time in s (≥ 0, at most 1e9 sampling periods) that the loop gets to settle before the test signal
    /// starts.
    pub t_settle: f64,
    /// The measurement ends when no value of the loop gain changes by more than this part between two
    /// windows (finite, > 0).
    pub tolerance: f64,
    /// Most windows (≥ 2) that are measured until then.
    pub max_windows: usize,
}

impl LoopGainOptions {
    /// Test signal with the peak value `amplitude` at the output `output` after the time `t_settle` (s);
    /// tolerance 1 %, at most 10 windows.
    pub fn new(output: usize, amplitude: f64, t_settle: f64) -> Self {
        Self {
            output,
            amplitude,
            t_settle,
            tolerance: 0.01,
            max_windows: 10,
        }
    }
}

/// Measured loop gain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoopGain {
    /// Frequencies in Hz: the wanted ones, moved to the raster of the measurement (half of the lowest
    /// one), each once.
    pub f: Vec<f64>,
    /// Loop gain L (dimensionless) of the negative feedback loop: the closed loop has the factor
    /// 1/(1 + L), and −1 is the stability limit.
    pub gain: Vec<Complex>,
    /// Largest relative change of a value in the last window (dimensionless). Above the tolerance of
    /// the options the loop had not settled after the last window, or it is not linear, e.g. in a limit
    /// cycle.
    pub change: f64,
    /// Number of windows measured.
    pub windows: usize,
}

/// Distances of a loop gain from the stability limit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoopMargins {
    /// Highest frequency in Hz at which the magnitude is 1; `None` without one in the range.
    pub f_crossover: Option<f64>,
    /// Smallest distance of the phase from −180° in ° over all crossovers. Where the magnitude falls through
    /// 1 it is negative beyond −180°; where it rises (the lower end of a band-pass) only the distance
    /// counts, because the side does not tell whether the loop is stable.
    pub phase_margin_deg: Option<f64>,
    /// Smallest factor > 1 on the loop gain (dimensionless) with which it reaches −1; `None` without a
    /// crossing of the negative real axis between −1 and 0.
    pub gain_margin: Option<f64>,
    /// Frequency in Hz of that crossing.
    pub f_gain_margin: Option<f64>,
    /// Maximum sensitivity max|1/(1 + L)| (dimensionless) at the given points.
    pub m_s: f64,
}

impl LoopMargins {
    /// Margins of the loop gain `l` at the ascending frequencies `f` (Hz), with straight lines over
    /// the logarithm of the frequency between them: of the logarithm of the magnitude and of the phase.
    ///
    /// Errors: [`Error::InvalidParameter`] for different lengths, no point or frequencies that do not
    /// ascend from above 0 Hz.
    pub fn of(f: &[f64], l: &[Complex]) -> Result<Self> {
        let ascending = f.windows(2).all(|w| w[0] < w[1]) && f.first().is_some_and(|f| *f > 0.0);
        if f.len() != l.len() || !ascending {
            return Err(Error::InvalidParameter(
                "loop margins: one value per frequency, frequencies ascending from above 0 Hz"
                    .into(),
            ));
        }
        let sensitivity = l.iter().map(|l| (Complex::ONE + *l).recip().abs());
        let mut m = Self {
            f_crossover: None,
            phase_margin_deg: None,
            gain_margin: None,
            f_gain_margin: None,
            m_s: sensitivity.fold(0.0, f64::max),
        };
        for (f, l) in f.windows(2).zip(l.windows(2)) {
            // Magnitude (logarithm) and distance of the phase from −180° (rad) at both ends.
            let (g0, g1) = (l[0].abs().ln(), l[1].abs().ln());
            let p0 = (-l[0]).arg();
            let p1 = p0 + (l[1] / l[0]).arg();
            let at = |s: f64| f[0] * (f[1] / f[0]).powf(s);
            if (g0 > 0.0) != (g1 > 0.0) {
                let s = g0 / (g0 - g1);
                let p = p0 + s * (p1 - p0);
                // Back to −180° … 180°.
                let p = (p - TAU * (p / TAU).round()).to_degrees();
                let p = if g1 > g0 { p.abs() } else { p };
                m.f_crossover = Some(at(s));
                m.phase_margin_deg = Some(m.phase_margin_deg.map_or(p, |q: f64| q.min(p)));
            }
            // The phase crosses −180° + n·360° where p is a multiple of 2π.
            let (n0, n1) = ((p0 / TAU).floor(), (p1 / TAU).floor());
            if n0 != n1 {
                let s = (TAU * n0.max(n1) - p0) / (p1 - p0);
                let k = (-(g0 + s * (g1 - g0))).exp();
                if k > 1.0 && m.gain_margin.is_none_or(|g| k < g) {
                    (m.gain_margin, m.f_gain_margin) = (Some(k), Some(at(s)));
                }
            }
        }
        Ok(m)
    }
}

/// The controller with the test signal behind one of its outputs.
struct Analyser<'a> {
    controller: &'a mut dyn Controller,
    spec: &'a ControlLoop,
    options: &'a LoopGainOptions,
    /// Test signal of a window.
    signal: Vec<f64>,
    /// Number of the frequencies in multiples of the inverse window.
    lines: &'a [usize],
    /// Values that the controller has set.
    own: Vec<f64>,
    /// Sampling instants before the test signal starts.
    wait: usize,
    sample: usize,
    /// Σ u·e^(−jωt) and Σ d·e^(−jωt) of the present window: before and behind the test signal.
    sums: Vec<(Complex, Complex)>,
    result: &'a Cell<Option<LoopGain>>,
    gain: Vec<Complex>,
    windows: usize,
}

impl Controller for Analyser<'_> {
    fn sample(&mut self, sample: &ControlSample<'_>, out: &mut [f64]) -> Result<()> {
        if self.own.is_empty() {
            self.own = out.to_vec();
        }
        self.controller.sample(sample, &mut self.own)?;
        self.spec.limit_outputs(&mut self.own);
        out.copy_from_slice(&self.own);
        let n = self.signal.len();
        if sample.event.is_none() {
            self.sample += 1;
        }
        // Samples since the start of the test signal, with this one.
        let count = self.sample.saturating_sub(self.wait);
        if count == 0 {
            return Ok(());
        }
        let at = (count - 1) % n;
        let k = self.options.output;
        let (u, d) = (self.own[k], self.own[k] + self.signal[at]);
        out[k] = d;
        self.spec.limit_outputs(out);
        if (out[k] - d).abs() > 1e-3 * self.options.amplitude {
            return Err(Error::InvalidParameter(format!(
                "loop gain: the output {k} of the controller reaches its limit at t = {} s (value {u}); \
                 the loop is not linear there",
                sample.t
            )));
        }
        if sample.event.is_some() {
            return Ok(());
        }
        for (s, line) in self.sums.iter_mut().zip(self.lines) {
            // The product line·at stays exact.
            let e = cis(-TAU * ((line * at) % n) as f64 / n as f64);
            *s = (s.0 + e * u, s.1 + e * d);
        }
        if at + 1 == n {
            let new: Vec<Complex> = self.sums.iter().map(|s| -(s.0 / s.1)).collect();
            let change = (new.iter().zip(&self.gain))
                .map(|(a, b)| (*a - *b).abs() / a.abs())
                .fold(0.0, f64::max);
            self.windows += 1;
            let settled = self.windows > 1 && change <= self.options.tolerance;
            if settled || self.windows >= self.options.max_windows {
                self.result.set(Some(LoopGain {
                    f: Vec::new(),
                    gain: new.clone(),
                    change,
                    windows: self.windows,
                }));
            }
            self.gain = new;
            self.sums.fill((Complex::ZERO, Complex::ZERO));
        }
        Ok(())
    }
}

/// Loop gain of the closed loop `control` with `controller` around `c`, at about the frequencies `f` (Hz,
/// ascending, between 0 and half the sampling frequency). The simulation runs in closed loop from the
/// states `x0` (as [`Circuit::switching_transient_controlled`], best the steady state), and after
/// [`LoopGainOptions::t_settle`] a small signal e with all frequencies at once is added behind one output u
/// of the controller. In the steady response the spectra of u and of d = u + e at the sampling instants
/// give L = −U/D (R. D. Middlebrook, "Measurement of loop gain in feedback systems", Int. J. Electronics
/// 38(4), 1975, voltage injection). It contains all of the loop: sampling, computation delay, modulator,
/// the circuit with its ripple and the controller, whatever its code does.
///
/// `opts` has the step limits; its `t_start` and `t_stop` are not used. The run is as long as the
/// frequencies need: two to [`LoopGainOptions::max_windows`] windows of two periods of the lowest one.
/// Check [`LoopGain::change`]. The loop has to be stable: in an unstable one the controller reaches a
/// limit.
///
/// Errors: [`Error::InvalidParameter`] for options out of range, a state output, more than
/// [`MAX_LOOP_FREQUENCIES`] frequencies, or an output that reaches its limits; those of
/// [`Circuit::switching_transient_controlled`]; [`Error::Cancelled`] by the observer.
#[allow(clippy::too_many_arguments)]
pub fn loop_gain(
    c: &Circuit,
    control: &ControlLoop,
    controller: &mut dyn Controller,
    f: &[f64],
    options: &LoopGainOptions,
    opts: &SwitchingOptions,
    x0: Option<&[f64]>,
    observer: &mut dyn FnMut(Progress) -> Control,
) -> Result<LoopGain> {
    let bad = |m: &str| Err(Error::InvalidParameter(format!("loop gain: {m}")));
    control.validate(c)?;
    let positive = |x: f64| x.is_finite() && x > 0.0;
    if !(positive(options.amplitude) && positive(options.tolerance)) {
        return bad("amplitude and tolerance must be finite and > 0");
    }
    if !(0.0..=1e9 * control.t_sample).contains(&options.t_settle) || options.max_windows < 2 {
        return bad("t_settle must be 0 s to 1e9 sampling periods, max_windows at least 2");
    }
    let duties = control.outputs.len();
    let state = |k: usize| control.drives.get(k).map(|d| d.kind == DriveKind::State);
    if options.output >= duties && state(options.output - duties) != Some(false) {
        return bad("the output must be a duty cycle, a frequency, a phase shift or a level");
    }
    let half = 0.5 / control.t_sample;
    let ascending = f.windows(2).all(|w| w[0] < w[1]);
    if f.is_empty() || f.len() > MAX_LOOP_FREQUENCIES || !ascending || !positive(f[0]) {
        return bad(&format!(
            "1 to {MAX_LOOP_FREQUENCIES} ascending frequencies above 0 Hz"
        ));
    }
    if f[f.len() - 1] >= half {
        return bad(&format!(
            "the frequencies must be below half the sampling frequency, {half} Hz"
        ));
    }
    let window = (2.0 / (f[0] * control.t_sample)).ceil();
    if window > MAX_WINDOW {
        return bad("the lowest frequency is too low for the sampling period");
    }
    let n = (window as usize).max(4);
    let raster = 1.0 / (n as f64 * control.t_sample);
    let mut lines: Vec<usize> = (f.iter())
        .map(|f| ((f / raster).round() as usize).clamp(1, (n - 1) / 2))
        .collect();
    lines.dedup();
    // Sines of the same amplitude with the phases of M. R. Schroeder, IEEE Trans. Inf. Theory 16(1),
    // 1970, for a small peak value.
    let count = lines.len() as f64;
    let phases: Vec<f64> = (0..lines.len())
        .map(|m| -PI * (m * (m + 1)) as f64 / count)
        .collect();
    let mut signal: Vec<f64> = (0..n)
        .map(|k| {
            (lines.iter().zip(&phases))
                .map(|(line, p)| (TAU * ((line * k) % n) as f64 / n as f64 + p).cos())
                .sum()
        })
        .collect();
    let peak = signal.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    signal
        .iter_mut()
        .for_each(|v| *v *= options.amplitude / peak);

    let wait = (options.t_settle / control.t_sample).ceil() as usize;
    let result = Cell::new(None);
    let mut analyser = Analyser {
        controller,
        spec: control,
        options,
        signal,
        lines: &lines,
        own: Vec::new(),
        wait,
        sample: 0,
        sums: vec![(Complex::ZERO, Complex::ZERO); lines.len()],
        result: &result,
        gain: vec![Complex::ZERO; lines.len()],
        windows: 0,
    };
    let samples = (wait + options.max_windows * n + 2) as f64;
    let mut run = *opts;
    (run.t_start, run.t_stop) = (0.0, control.t_offset + samples * control.t_sample);
    let recording = Recording::none();
    let setup = RunSetup {
        control: Some((control, &mut analyser)),
        recording: Some(&recording),
        ..RunSetup::default()
    };
    let mut until_done = |p: Progress| {
        let done = result.take();
        let stop = done.is_some();
        result.set(done);
        if stop {
            Control::Stop
        } else {
            observer(p)
        }
    };
    let end = c.run_switching(&run, x0, setup, &mut until_done, MAX_RECORDED_VALUES);
    match (result.take(), end) {
        (Some(mut r), _) => {
            r.f = lines.iter().map(|&line| line as f64 * raster).collect();
            if r.gain.iter().all(|l| l.is_finite()) {
                Ok(r)
            } else {
                Err(Error::NonFinite("loop gain".into()))
            }
        }
        (None, Err(e)) => Err(e),
        (None, Ok(_)) => Err(Error::NoConvergence {
            iterations: options.max_windows,
        }),
    }
}
