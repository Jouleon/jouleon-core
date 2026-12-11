//! Measurement-chain blocks: what a controller or a data logger really sees of a computed
//! signal (#308, package A4).
//!
//! A signal from the circuit solver (e.g. an inductor current) passes two behavioural blocks:
//!
//! - [`Sensor`]: sensitivity S (output volts per input unit), offset, a single pole at the
//!   bandwidth f_bw, noise and a linear range with clamping. It covers a shunt with amplifier,
//!   a Hall or TMR current sensor or a current transformer as behaviour, without a part name.
//!
//!   ```text
//!   H_s(f) = S / (1 + j·f/f_bw)                 (first-order low pass)
//!   NBW    = π/2 · f_bw                         (noise bandwidth of one pole)
//!   ```
//!
//! - [`Converter`]: an analogue-to-digital converter with output data rate f_data, input range
//!   v_min … v_max, resolution, quantisation and a sinc filter of order N with decimation (a
//!   delta-sigma converter; N = 0 is a plain sample-and-hold converter).
//!
//!   ```text
//!   T      = 1/f_data
//!   H_c(f) = (sin(π·f·T)/(π·f·T))^N · e^(−j·π·f·T·N)   (N moving averages over T)
//!   τ_g    = N·T/2                                   (group delay, 1.5·T for sinc³)
//!   LSB    = (v_max − v_min)/2^bits,  e_q,rms = LSB/√12
//!   f_alias= |f − round(f/f_data)·f_data|           (folding after decimation)
//!   ```
//!
//! The sinc filter is modelled in its continuous-time form (moving averages over T on the
//! input grid). A real delta-sigma converter samples at f_mod = OSR·f_data first, so input
//! content near multiples of f_mod folds into the pass band unfiltered; that is not modelled,
//! the sensor pole has to suppress it.
//!
//! Noise comes from a caller-supplied source of standard normal numbers or from
//! [`GaussianNoise`] with a seed; the core keeps no global random state.
//!
//! Sources: R. Schreier, G. C. Temes, *Understanding Delta-Sigma Data Converters*, Wiley 2005,
//! §1 and §9 (sinc filters, quantisation noise LSB/√12); A. V. Oppenheim, R. W. Schafer,
//! *Discrete-Time Signal Processing*, 3rd ed., §4 (sampling and aliasing); noise bandwidth of a
//! first-order low pass: H. W. Ott, *Electromagnetic Compatibility Engineering*, Wiley 2009,
//! §8.6. The blocks generalise the CT220/ADS131M04 chain of the NILM project (`nilm-sensor`)
//! without part values.

use std::f64::consts::{PI, TAU};

use crate::{Error, Result};

fn invalid<T>(msg: String) -> Result<T> {
    Err(Error::InvalidParameter(msg))
}

fn finite(name: &str, v: f64) -> Result<()> {
    if v.is_finite() {
        Ok(())
    } else {
        invalid(format!("{name} must be finite, got {v}"))
    }
}

/// Seeded source of standard normal numbers (SplitMix64 and the Box–Muller transform). It holds
/// its own state; the same seed gives the same sequence on every platform.
///
/// Sources: S. Vigna, "Further scramblings of Marsaglia's xorshift generators" (SplitMix64);
/// G. E. P. Box, M. E. Muller, Ann. Math. Statist. 29 (1958) 610–611.
#[derive(Debug, Clone)]
pub struct GaussianNoise {
    state: u64,
    spare: Option<f64>,
}

impl GaussianNoise {
    /// Generator with the given seed.
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in (0, 1], 53 bits.
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) + 1) as f64 / (1u64 << 53) as f64
    }

    /// Next standard normal number (mean 0, variance 1).
    pub fn next_normal(&mut self) -> f64 {
        if let Some(z) = self.spare.take() {
            return z;
        }
        let r = (-2.0 * self.uniform().ln()).sqrt();
        let phi = TAU * self.uniform();
        self.spare = Some(r * phi.sin());
        r * phi.cos()
    }
}

/// A signal on the uniform time grid t_k = t0 + k·h.
#[derive(Debug, Clone, PartialEq)]
pub struct UniformSignal {
    /// Time of the first sample in s.
    pub t0: f64,
    /// Sample spacing h in s (> 0).
    pub h: f64,
    /// Sample values (unit of the signal, e.g. A or V); at least two.
    pub x: Vec<f64>,
}

impl UniformSignal {
    /// Time of the last sample in s.
    pub fn t_end(&self) -> f64 {
        self.t0 + (self.x.len() - 1) as f64 * self.h
    }

    fn check(&self) -> Result<()> {
        if self.x.len() < 2 {
            return invalid(format!(
                "the signal needs at least 2 samples, got {}",
                self.x.len()
            ));
        }
        if !(self.h > 0.0 && self.h.is_finite()) {
            return invalid(format!("sample spacing h must be > 0 s, got {}", self.h));
        }
        finite("t0", self.t0)?;
        if let Some(v) = self.x.iter().find(|v| !v.is_finite()) {
            return invalid(format!("the signal has a non-finite value {v}"));
        }
        Ok(())
    }

    /// Linear interpolation of a signal given at increasing times `t` (s) onto the grid
    /// t[0] + k·h, k = 0 … floor((t_last − t[0])/h). Use it for the variable-step output of the
    /// circuit solver.
    ///
    /// Errors ([`Error::InvalidParameter`]): fewer than 2 samples, lengths differ, times not
    /// strictly increasing or not finite, h not > 0, more than 10⁷ grid points.
    pub fn resample(t: &[f64], x: &[f64], h: f64) -> Result<Self> {
        if t.len() != x.len() {
            return invalid(format!("t has {} samples, x has {}", t.len(), x.len()));
        }
        if t.len() < 2 {
            return invalid(format!(
                "the signal needs at least 2 samples, got {}",
                t.len()
            ));
        }
        if !(h > 0.0 && h.is_finite()) {
            return invalid(format!("sample spacing h must be > 0 s, got {h}"));
        }
        if t.iter().chain(x).any(|v| !v.is_finite()) {
            return invalid("t and x must be finite".into());
        }
        if t.windows(2).any(|w| w[1] <= w[0]) {
            return invalid("t must be strictly increasing".into());
        }
        let span = t[t.len() - 1] - t[0];
        let n = (span / h * (1.0 + 1e-12)).floor() as usize + 1;
        if n > 10_000_000 {
            return invalid(format!(
                "{n} grid points (limit 10 000 000); use a larger h"
            ));
        }
        let mut j = 0;
        let out = (0..n)
            .map(|k| {
                let tk = t[0] + k as f64 * h;
                while j + 2 < t.len() && t[j + 1] < tk {
                    j += 1;
                }
                let f = ((tk - t[j]) / (t[j + 1] - t[j])).clamp(0.0, 1.0);
                x[j] + f * (x[j + 1] - x[j])
            })
            .collect();
        Ok(Self {
            t0: t[0],
            h,
            x: out,
        })
    }
}

/// Behaviour of an analogue sensor: y = offset + S·x through one pole, plus noise, with a
/// linear input range and output rails.
#[derive(Debug, Clone, PartialEq)]
pub struct Sensor {
    /// Sensitivity S in V per unit of the input (e.g. V/A for a current sensor); finite, ≠ 0.
    pub sensitivity: f64,
    /// Output at zero input in V (offset, e.g. the mid-rail of a unipolar sensor).
    pub offset: f64,
    /// −3 dB bandwidth f_bw of the single pole in Hz (> 0).
    pub f_bw: f64,
    /// Output noise in V rms over the full bandwidth (≥ 0): white noise through the pole, so its
    /// density is noise_rms/√(π/2·f_bw).
    pub noise_rms: f64,
    /// Linear input range in input units (> 0): |x| beyond it is clamped before the pole
    /// (e.g. the field range of a magnetic sensor as current). `None`: unlimited.
    pub input_range: Option<f64>,
    /// Output rails in V (min < max): the output is clamped to them. `None`: unlimited.
    pub output_rails: Option<(f64, f64)>,
}

impl Sensor {
    fn check(&self) -> Result<()> {
        if !(self.sensitivity.is_finite() && self.sensitivity != 0.0) {
            return invalid(format!(
                "sensitivity must be finite and non-zero, got {}",
                self.sensitivity
            ));
        }
        finite("offset", self.offset)?;
        if !(self.f_bw > 0.0 && self.f_bw.is_finite()) {
            return invalid(format!("f_bw must be > 0 Hz, got {}", self.f_bw));
        }
        if !(self.noise_rms >= 0.0 && self.noise_rms.is_finite()) {
            return invalid(format!("noise_rms must be >= 0 V, got {}", self.noise_rms));
        }
        if let Some(r) = self.input_range {
            if !(r > 0.0 && r.is_finite()) {
                return invalid(format!("input_range must be > 0, got {r}"));
            }
        }
        if let Some((lo, hi)) = self.output_rails {
            if !(lo.is_finite() && hi.is_finite() && lo < hi) {
                return invalid(format!(
                    "output_rails must be finite with min < max, got ({lo}, {hi})"
                ));
            }
        }
        Ok(())
    }

    /// Complex response (re, im) of output volts per input unit at `f` (Hz, ≥ 0), without the
    /// offset: S/(1 + j·f/f_bw).
    pub fn response(&self, f: f64) -> (f64, f64) {
        let u = f / self.f_bw;
        let d = 1.0 + u * u;
        (self.sensitivity / d, -self.sensitivity * u / d)
    }

    /// Noise bandwidth of the single pole in Hz, π/2·f_bw.
    pub fn noise_bandwidth(&self) -> f64 {
        PI / 2.0 * self.f_bw
    }

    /// Largest input step in s for which the simulated noise holds its rms after averaging,
    /// τ/4 = 1/(8π·f_bw) (see [`Sensor::apply`]).
    pub fn max_noise_step(&self) -> f64 {
        1.0 / (8.0 * PI * self.f_bw)
    }

    /// Output noise density in V/√Hz, noise_rms/√(π/2·f_bw).
    pub fn noise_density(&self) -> f64 {
        self.noise_rms / self.noise_bandwidth().sqrt()
    }

    /// The sensor output on the grid of `input` (V). The pole is integrated exactly for an
    /// input that is linear between the samples (first-order hold); the state starts in the
    /// steady state of the first sample. The noise is the pole-filtered white noise, sampled
    /// exactly (an Ornstein–Uhlenbeck process with standard deviation noise_rms and
    /// correlation time τ = 1/(2π·f_bw)), drawn from `normal` (one standard normal number per
    /// sample).
    ///
    /// The converter averages the linear interpolation of these samples, which raises the
    /// noise after averaging by √((h/2τ)·coth(h/2τ)) against the continuous process. With
    /// noise the step therefore has to be h ≤ τ/4 ([`Sensor::max_noise_step`]; then the rms
    /// is at most 0.3 % high).
    ///
    /// Errors ([`Error::InvalidParameter`]): parameters out of range, invalid signal, noise
    /// with h > τ/4, a non-finite number from `normal`.
    pub fn apply(
        &self,
        input: &UniformSignal,
        normal: &mut dyn FnMut() -> f64,
    ) -> Result<Vec<f64>> {
        self.check()?;
        input.check()?;
        let clamp_in = |x: f64| match self.input_range {
            Some(r) => x.clamp(-r, r),
            None => x,
        };
        let tau = 1.0 / (TAU * self.f_bw);
        let e = (-input.h / tau).exp();
        let a = tau / input.h * (1.0 - e);
        let s_noise = self.noise_rms * (1.0 - e * e).sqrt();
        if self.noise_rms > 0.0 && input.h > self.max_noise_step() * (1.0 + 1e-12) {
            return invalid(format!(
                "with sensor noise the signal step h = {} s must be <= tau/4 = {} s \
                 (f_bw = {} Hz); resample the signal to a smaller step",
                input.h,
                self.max_noise_step(),
                self.f_bw
            ));
        }
        let mut draw = || {
            let w = normal();
            if w.is_finite() {
                Ok(w)
            } else {
                invalid(format!("the noise source returned {w}"))
            }
        };
        let mut x0 = clamp_in(input.x[0]);
        let mut y = x0;
        let mut n = self.noise_rms * draw()?;
        let mut out = Vec::with_capacity(input.x.len());
        for (k, &raw) in input.x.iter().enumerate() {
            let x1 = clamp_in(raw);
            if k > 0 {
                // τ·y' + y = x(t), x linear from x0 to x1 over h (exact solution).
                y = e * y + (1.0 - a) * x1 + (a - e) * x0;
                n = e * n + s_noise * draw()?;
            }
            x0 = x1;
            let v = self.offset + self.sensitivity * y + n;
            out.push(match self.output_rails {
                Some((lo, hi)) => v.clamp(lo, hi),
                None => v,
            });
        }
        Ok(out)
    }
}

/// Analogue-to-digital converter: sinc filter of order N with decimation to f_data,
/// quantisation to `bits` over v_min … v_max, input-referred noise per sample.
#[derive(Debug, Clone, PartialEq)]
pub struct Converter {
    /// Output data rate f_data in Hz (> 0).
    pub f_data: f64,
    /// Order N of the sinc filter, 0 … 5 (0: sample and hold, 3: the usual delta-sigma sinc³).
    pub sinc_order: u32,
    /// Lower end of the input range in V.
    pub v_min: f64,
    /// Upper end of the input range in V (> v_min).
    pub v_max: f64,
    /// Resolution in bits, 1 … 32; codes 0 … 2^bits − 1.
    pub bits: u32,
    /// Input-referred noise in V rms per output sample (≥ 0), added before quantisation.
    pub noise_rms: f64,
}

impl Converter {
    fn check(&self) -> Result<()> {
        if !(self.f_data > 0.0 && self.f_data.is_finite()) {
            return invalid(format!("f_data must be > 0 Hz, got {}", self.f_data));
        }
        if self.sinc_order > 5 {
            return invalid(format!("sinc_order must be 0 … 5, got {}", self.sinc_order));
        }
        if !(self.v_min.is_finite() && self.v_max.is_finite() && self.v_min < self.v_max) {
            return invalid(format!(
                "the input range needs finite v_min < v_max, got {} … {}",
                self.v_min, self.v_max
            ));
        }
        if !(1..=32).contains(&self.bits) {
            return invalid(format!("bits must be 1 … 32, got {}", self.bits));
        }
        if !(self.noise_rms >= 0.0 && self.noise_rms.is_finite()) {
            return invalid(format!("noise_rms must be >= 0 V, got {}", self.noise_rms));
        }
        Ok(())
    }

    /// Sample period T = 1/f_data in s.
    pub fn period(&self) -> f64 {
        1.0 / self.f_data
    }

    /// Code step in V, (v_max − v_min)/2^bits.
    pub fn lsb(&self) -> f64 {
        (self.v_max - self.v_min) / 2f64.powi(self.bits as i32)
    }

    /// Largest code, 2^bits − 1.
    pub fn max_code(&self) -> u64 {
        (1u64 << self.bits) - 1
    }

    /// Quantisation noise in V rms, LSB/√12 (uniform error, input well inside the range).
    pub fn quantization_noise_rms(&self) -> f64 {
        self.lsb() / 12f64.sqrt()
    }

    /// Group delay of the sinc filter in s, N·T/2.
    pub fn group_delay(&self) -> f64 {
        self.sinc_order as f64 * self.period() / 2.0
    }

    /// Code of a voltage (V): round((v − v_min)/LSB), clamped to 0 … 2^bits − 1.
    pub fn quantize(&self, v: f64) -> u64 {
        let c = ((v - self.v_min) / self.lsb()).round();
        c.clamp(0.0, self.max_code() as f64) as u64
    }

    /// Voltage of a code in V, v_min + code·LSB.
    pub fn value(&self, code: u64) -> f64 {
        self.v_min + code as f64 * self.lsb()
    }

    /// Complex response (re, im) of the sinc filter at `f` (Hz):
    /// (sin(πfT)/(πfT))^N·e^(−jπfT·N); zero at every multiple k·f_data, k ≥ 1, for N ≥ 1.
    pub fn response(&self, f: f64) -> (f64, f64) {
        let x = PI * f * self.period();
        let s = if x == 0.0 { 1.0 } else { x.sin() / x };
        let mag = s.powi(self.sinc_order as i32);
        let ph = -x * self.sinc_order as f64;
        (mag * ph.cos(), mag * ph.sin())
    }

    /// Frequency in Hz at which a tone at `f` (Hz) appears after the decimation to f_data:
    /// |f − round(f/f_data)·f_data|, in 0 … f_data/2.
    pub fn alias(&self, f: f64) -> f64 {
        (f - (f / self.f_data).round() * self.f_data).abs()
    }

    /// Sample times of the converter on a signal from t_start to t_end (s): t_start + N·T + k·T
    /// (the first output whose filter window lies inside the signal), k = 0, 1, … while ≤ t_end.
    pub fn sample_times(&self, t_start: f64, t_end: f64) -> Vec<f64> {
        let t = self.period();
        let first = t_start + self.sinc_order as f64 * t;
        if first > t_end {
            return Vec::new();
        }
        let n = ((t_end - first) / t * (1.0 + 1e-12)).floor() as usize + 1;
        (0..n).map(|k| first + k as f64 * t).collect()
    }

    /// The filtered input (V) at the sample times [`Converter::sample_times`] of the signal,
    /// before noise and quantisation: N moving averages over T (trapezoidal integrals of the
    /// piecewise-linear input; T need not be a whole number of steps). Each average integrates
    /// a piecewise-linear signal, so a tone at f loses N·(2πf·h)²/12 of its amplitude (h the
    /// input step): choose h ≪ 1/(2πf) for the highest frequency of interest.
    ///
    /// Errors ([`Error::InvalidParameter`]): parameters out of range, invalid signal.
    pub fn filter(&self, input: &UniformSignal) -> Result<(Vec<f64>, Vec<f64>)> {
        self.check()?;
        input.check()?;
        let times = self.sample_times(input.t0, input.t_end());
        let t = self.period();
        let rel: Vec<f64> = times.iter().map(|&ti| ti - input.t0).collect();
        let values = if self.sinc_order == 0 {
            rel.iter()
                .map(|&ti| interpolate(&input.x, input.h, ti))
                .collect()
        } else {
            let mut x = input.x.clone();
            for _ in 1..self.sinc_order {
                x = boxcar(&x, input.h, t);
            }
            boxcar_at(&x, input.h, t, &rel)
        };
        Ok((times, values))
    }

    /// Filters, adds the noise (one standard normal number from `normal` per sample) and
    /// quantises: the sample times in s, the codes and their voltages in V. A signal shorter
    /// than N·T gives no samples.
    ///
    /// Errors: those of [`Converter::filter`], a non-finite number from `normal`.
    pub fn convert(
        &self,
        input: &UniformSignal,
        normal: &mut dyn FnMut() -> f64,
    ) -> Result<Conversion> {
        let (times, filtered) = self.filter(input)?;
        let mut overrange = 0;
        let half = self.lsb() / 2.0;
        let mut codes = Vec::with_capacity(filtered.len());
        for &f in &filtered {
            let w = normal();
            if !w.is_finite() {
                return invalid(format!("the noise source returned {w}"));
            }
            let v = f + self.noise_rms * w;
            // Clamping starts where round() leaves the code range (halves round away from 0).
            if v <= self.v_min - half || v >= self.v_max - half {
                overrange += 1;
            }
            codes.push(self.quantize(v));
        }
        let values = codes.iter().map(|&c| self.value(c)).collect();
        Ok(Conversion {
            times,
            filtered,
            codes,
            values,
            overrange,
        })
    }
}

/// Output of [`Converter::convert`].
#[derive(Debug, Clone, PartialEq)]
pub struct Conversion {
    /// Sample times in s.
    pub times: Vec<f64>,
    /// Filtered input in V before noise and quantisation.
    pub filtered: Vec<f64>,
    /// Codes, 0 … 2^bits − 1.
    pub codes: Vec<u64>,
    /// Voltages of the codes in V.
    pub values: Vec<f64>,
    /// Number of samples outside the input range (clamped to the end codes).
    pub overrange: usize,
}

/// A sensor (optional) followed by a converter.
#[derive(Debug, Clone, PartialEq)]
pub struct MeasurementChain {
    /// Sensor; `None`: the signal is already a voltage at the converter input.
    pub sensor: Option<Sensor>,
    /// Converter.
    pub converter: Converter,
}

/// Output of [`MeasurementChain::simulate`].
#[derive(Debug, Clone, PartialEq)]
pub struct ChainResult {
    /// The converter output.
    pub conversion: Conversion,
    /// The code voltages referred back to the input, (value − offset)/S in input units (the
    /// values themselves without a sensor).
    pub estimate: Vec<f64>,
    /// Samples of the sensor input beyond its linear range.
    pub sensor_input_clipped: usize,
    /// Samples of the sensor output on a rail.
    pub sensor_output_clipped: usize,
}

impl MeasurementChain {
    /// Code step referred to the input (input units): LSB/|S|, or LSB in V without a sensor.
    pub fn lsb_input(&self) -> f64 {
        let s = self.sensor.as_ref().map_or(1.0, |s| s.sensitivity.abs());
        self.converter.lsb() / s
    }

    /// Complex response (re, im) of the chain at `f` (Hz), converter volts per input unit (per
    /// volt without a sensor): sensor pole times sinc filter.
    pub fn response(&self, f: f64) -> (f64, f64) {
        let (a, b) = self.sensor.as_ref().map_or((1.0, 0.0), |s| s.response(f));
        let (c, d) = self.converter.response(f);
        (a * c - b * d, a * d + b * c)
    }

    /// Output noise of the chain in V rms per sample, without quantisation: the sensor noise
    /// through the sinc filter (density² · ∫|H_pole/S|²·|H_c|² df, integrated numerically,
    /// relative error below 2e-4) and the converter noise, added in quadrature. Without a sinc filter (N = 0) the sensor noise is noise_rms.
    pub fn noise_rms(&self) -> f64 {
        let c = &self.converter;
        let sensor = match &self.sensor {
            // Without a filter the pole alone: ∫|1/(1 + j·f/f_bw)|² df = π/2·f_bw exactly.
            Some(s) if c.sinc_order == 0 => s.noise_rms,
            Some(s) if s.noise_rms > 0.0 => {
                // Up to 2000·min(f_bw, f_data) with 50 points per min(f_bw, f_data), Simpson's
                // rule. Beyond, the pole falls as f⁻² and the sinc as f^(−2N): the missing tail
                // holds below 4e-4 of the variance (pole, 1/(2000·π/2)) or 5e-5 (sinc, N = 1),
                // so the rms is low by less than 2e-4.
                let fmin = s.f_bw.min(c.f_data);
                let top = 2000.0 * fmin;
                let n = 100_000usize;
                let df = top / n as f64;
                let g = |f: f64| {
                    let u = f / s.f_bw;
                    let (re, im) = c.response(f);
                    (re * re + im * im) / (1.0 + u * u)
                };
                let mut acc = g(0.0) + g(top);
                for i in 1..n {
                    acc += if i % 2 == 1 { 4.0 } else { 2.0 } * g(i as f64 * df);
                }
                let integral = acc * df / 3.0;
                s.noise_density() * integral.sqrt()
            }
            _ => 0.0,
        };
        sensor.hypot(c.noise_rms)
    }

    /// Runs the signal through the chain. `seed`: noise from [`GaussianNoise`] with this seed;
    /// `None`: no noise.
    ///
    /// Errors ([`Error::InvalidParameter`]): parameters out of range, invalid signal, sensor
    /// noise with a step above [`Sensor::max_noise_step`].
    pub fn simulate(&self, input: &UniformSignal, seed: Option<u64>) -> Result<ChainResult> {
        let mut rng = seed.map(GaussianNoise::new);
        let mut normal = || rng.as_mut().map_or(0.0, GaussianNoise::next_normal);
        let (v, in_clip, out_clip) = match &self.sensor {
            Some(s) => {
                let y = s.apply(input, &mut normal)?;
                let in_clip = s
                    .input_range
                    .map_or(0, |r| input.x.iter().filter(|x| x.abs() > r).count());
                let out_clip = s.output_rails.map_or(0, |(lo, hi)| {
                    y.iter().filter(|&&v| v <= lo || v >= hi).count()
                });
                (y, in_clip, out_clip)
            }
            None => (input.x.clone(), 0, 0),
        };
        let at_adc = UniformSignal {
            t0: input.t0,
            h: input.h,
            x: v,
        };
        let conversion = self.converter.convert(&at_adc, &mut normal)?;
        let estimate = conversion
            .values
            .iter()
            .map(|&v| match &self.sensor {
                Some(s) => (v - s.offset) / s.sensitivity,
                None => v,
            })
            .collect();
        Ok(ChainResult {
            conversion,
            estimate,
            sensor_input_clipped: in_clip,
            sensor_output_clipped: out_clip,
        })
    }
}

/// Linear interpolation at time `t` (s from the first sample), constant beyond the ends.
fn interpolate(x: &[f64], h: f64, t: f64) -> f64 {
    let n = x.len();
    if t <= 0.0 {
        return x[0];
    }
    let s = t / h;
    let i = s.floor() as usize;
    if i >= n - 1 {
        return x[n - 1];
    }
    let f = s - i as f64;
    x[i] + f * (x[i + 1] - x[i])
}

/// Running trapezoidal integral P[i] = ∫₀^{i·h} x dτ.
fn prefix(x: &[f64], h: f64) -> Vec<f64> {
    let mut p = vec![0.0; x.len()];
    for i in 1..x.len() {
        p[i] = p[i - 1] + h * (x[i - 1] + x[i]) / 2.0;
    }
    p
}

/// ∫₀ᵗ x dτ for any t (x constant before the first and after the last sample).
fn integral_at(x: &[f64], p: &[f64], h: f64, t: f64) -> f64 {
    let n = x.len();
    if t <= 0.0 {
        return t * x[0];
    }
    let s = t / h;
    let i = s.floor() as usize;
    if i >= n - 1 {
        return p[n - 1] + (t - (n - 1) as f64 * h) * x[n - 1];
    }
    let fr = s - i as f64;
    let xe = x[i] + (x[i + 1] - x[i]) * fr;
    p[i] + h * fr * (x[i] + xe) / 2.0
}

/// Moving average over the window `t` (s) ending at each grid point.
fn boxcar(x: &[f64], h: f64, t: f64) -> Vec<f64> {
    let p = prefix(x, h);
    (0..x.len())
        .map(|i| (p[i] - integral_at(x, &p, h, i as f64 * h - t)) / t)
        .collect()
}

/// The same moving average, only at the times `times` (s from the first sample).
fn boxcar_at(x: &[f64], h: f64, t: f64, times: &[f64]) -> Vec<f64> {
    let p = prefix(x, h);
    times
        .iter()
        .map(|&ti| (integral_at(x, &p, h, ti) - integral_at(x, &p, h, ti - t)) / t)
        .collect()
}
