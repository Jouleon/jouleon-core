//! Verification of the measurement-chain blocks (`jouleon_core::measurement`, #308 A4) against
//! closed forms computed here, never from the code under test:
//!
//! - one pole: |H| = S/√(1 + (f/f_bw)²), phase −atan(f/f_bw); noise bandwidth π/2·f_bw;
//! - sinc of order N over T = 1/f_data: |H| = |sin(πfT)/(πfT)|^N, zeros at k·f_data, group
//!   delay N·T/2 (1.5·T for sinc³); noise bandwidth ∫₀^∞ sinc^(2N)(fT) df = f_data/2, f_data/3,
//!   11/40·f_data for N = 1, 2, 3 (∫ sinc² = 1, ∫ sinc⁴ = 2/3, ∫ sinc⁶ = 11/20 over the real
//!   line; Gradshteyn–Ryzhik 3.836);
//! - quantisation noise LSB/√12 (Schreier and Temes, *Understanding Delta-Sigma Data
//!   Converters*, §1);
//! - aliasing: a tone at f appears at |f − round(f/f_data)·f_data| (Oppenheim and Schafer, §4).

use std::f64::consts::{PI, TAU};

use jouleon_core::measurement::{
    Converter, GaussianNoise, MeasurementChain, Sensor, UniformSignal,
};

fn sine(f: f64, amp: f64, h: f64, t_end: f64) -> UniformSignal {
    let n = (t_end / h).round() as usize + 1;
    UniformSignal {
        t0: 0.0,
        h,
        x: (0..n)
            .map(|k| amp * (TAU * f * k as f64 * h).sin())
            .collect(),
    }
}

/// Least-squares a·sin(2πft) + b·cos(2πft) + c; returns (amplitude, phase of a sine).
#[allow(clippy::needless_range_loop)]
fn fit(t: &[f64], y: &[f64], f: f64) -> (f64, f64) {
    // Normal equations for the three columns.
    let cols = |ti: f64| [(TAU * f * ti).sin(), (TAU * f * ti).cos(), 1.0];
    let mut m = [[0.0; 3]; 3];
    let mut r = [0.0; 3];
    for (&ti, &yi) in t.iter().zip(y) {
        let c = cols(ti);
        for i in 0..3 {
            r[i] += c[i] * yi;
            for j in 0..3 {
                m[i][j] += c[i] * c[j];
            }
        }
    }
    // Gaussian elimination.
    for k in 0..3 {
        for i in k + 1..3 {
            let q = m[i][k] / m[k][k];
            for j in k..3 {
                m[i][j] -= q * m[k][j];
            }
            r[i] -= q * r[k];
        }
    }
    let mut x = [0.0; 3];
    for i in (0..3).rev() {
        let s: f64 = (i + 1..3).map(|j| m[i][j] * x[j]).sum();
        x[i] = (r[i] - s) / m[i][i];
    }
    (x[0].hypot(x[1]), x[1].atan2(x[0]))
}

fn converter(f_data: f64, n: u32) -> Converter {
    Converter {
        f_data,
        sinc_order: n,
        v_min: -1.2,
        v_max: 1.2,
        bits: 24,
        noise_rms: 0.0,
    }
}

fn sensor(s: f64, f_bw: f64) -> Sensor {
    Sensor {
        sensitivity: s,
        offset: 0.0,
        f_bw,
        noise_rms: 0.0,
        input_range: None,
        output_rails: None,
    }
}

/// A tone through the sinc filter in the time domain: amplitude |sinc(fT)|^N and delay N·T/2
/// (phase −2πf·N·T/2) for N = 1, 2, 3. Each moving average integrates the piecewise-linear
/// samples, which loses N·(2πfh)²/12 of the amplitude (h = 0.1 µs: 5.2e-7 for N = 3, as
/// measured); limit 1e-5.
#[test]
fn sinc_filter_has_the_closed_form_gain_and_delay() {
    let (f_data, f) = (10e3, 2.3e3);
    let x = sine(f, 1.0, 1e-7, 0.02);
    for n in 1..=3 {
        let c = converter(f_data, n);
        let (t, y) = c.filter(&x).unwrap();
        let (amp, phase) = fit(&t, &y, f);
        let u = PI * f / f_data;
        let want = (u.sin() / u).powi(n as i32);
        assert!((amp / want - 1.0).abs() < 1e-5, "N {n}: {amp} vs {want}");
        let lag = TAU * f * n as f64 / (2.0 * f_data);
        assert!(
            (phase + lag).abs() < 1e-5,
            "N {n}: phase {phase} vs {}",
            -lag
        );
        // The closed form of the response itself.
        let (re, im) = c.response(f);
        assert!((re.hypot(im) / want - 1.0).abs() < 1e-12);
    }
    assert!((converter(f_data, 3).group_delay() - 1.5 / f_data).abs() < 1e-18);
}

/// Zeros of the sinc at k·f_data: a tone at 2·f_data vanishes after the filter.
#[test]
fn sinc_filter_nulls_multiples_of_the_data_rate() {
    let f_data = 10e3;
    let x = sine(2.0 * f_data, 1.0, 1e-7, 0.01);
    for n in 1..=3 {
        let c = converter(f_data, n);
        let (_, y) = c.filter(&x).unwrap();
        let peak = y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(peak < 1e-6, "N {n}: {peak}");
        let (re, im) = c.response(3.0 * f_data);
        assert!(re.hypot(im) < 1e-15);
    }
}

/// The sensor pole on a tone: S/√(1 + (f/f_bw)²) and −atan(f/f_bw), with the offset. The
/// first-order hold is exact for the piecewise-linear input; limit 1e-6.
#[test]
fn sensor_pole_has_the_closed_form_response() {
    let (f_bw, f, s) = (10e3, 3e3, 0.05);
    let mut sen = sensor(s, f_bw);
    sen.offset = 1.65;
    let x = sine(f, 2.0, 1e-7, 0.005);
    let y = sen.apply(&x, &mut || 0.0).unwrap();
    // Fit after 2 ms (τ = 16 µs).
    let k0 = 20_000;
    let t: Vec<f64> = (k0..x.x.len()).map(|k| k as f64 * x.h).collect();
    let (amp, phase) = fit(&t, &y[k0..], f);
    let want = 2.0 * s / (1.0 + (f / f_bw).powi(2)).sqrt();
    assert!((amp / want - 1.0).abs() < 1e-6, "{amp} vs {want}");
    assert!((phase + (f / f_bw).atan()).abs() < 1e-6, "{phase}");
    let mean = y[k0..].iter().sum::<f64>() / (y.len() - k0) as f64;
    assert!((mean - 1.65).abs() < 1e-4, "{mean}");
}

/// Input range and output rails clamp.
#[test]
fn sensor_clamps_input_range_and_output_rails() {
    let mut sen = sensor(1.0, 1e6);
    sen.input_range = Some(0.5);
    let x = UniformSignal {
        t0: 0.0,
        h: 1e-3,
        x: vec![2.0; 50],
    };
    let y = sen.apply(&x, &mut || 0.0).unwrap();
    assert!((y[49] - 0.5).abs() < 1e-12);
    sen.input_range = None;
    sen.output_rails = Some((-0.2, 0.3));
    let y = sen.apply(&x, &mut || 0.0).unwrap();
    assert!(y.iter().all(|&v| v == 0.3));
}

/// Sensor noise: white noise through the pole sampled exactly. Its standard deviation is
/// noise_rms and the correlation from one step to the next e^(−h/τ), τ = 1/(2π·f_bw)
/// (Ornstein–Uhlenbeck). 200 000 samples at h = τ/4: the estimates scatter by about 0.6 %
/// (variance) and 0.003 (correlation); limits 2 % and 0.015.
#[test]
fn sensor_noise_has_the_stated_rms_and_correlation() {
    let f_bw = 1e4;
    let tau = 1.0 / (TAU * f_bw);
    let mut sen = sensor(1.0, f_bw);
    sen.noise_rms = 3e-3;
    let x = UniformSignal {
        t0: 0.0,
        h: tau / 4.0,
        x: vec![0.0; 200_000],
    };
    let mut g = GaussianNoise::new(7);
    let y = sen.apply(&x, &mut || g.next_normal()).unwrap();
    let n = y.len() as f64;
    let var = y.iter().map(|v| v * v).sum::<f64>() / n;
    assert!((var.sqrt() / 3e-3 - 1.0).abs() < 2e-2, "{}", var.sqrt());
    let c1 = y.windows(2).map(|w| w[0] * w[1]).sum::<f64>() / (n - 1.0) / var;
    assert!((c1 - (-0.25f64).exp()).abs() < 0.015, "{c1}");
    // Noise bandwidth and density of one pole.
    assert!((sen.noise_bandwidth() - PI / 2.0 * f_bw).abs() < 1e-9);
    assert!((sen.noise_density() * (PI / 2.0 * f_bw).sqrt() - 3e-3).abs() < 1e-15);
}

/// Noise after the sinc filter with a sensor far wider than f_data: density·√(B_N) with the
/// noise bandwidth of the sinc, f_data/2, f_data/3, 11/40·f_data for N = 1, 2, 3. The pole at
/// f_bw = 10⁴·f_data changes it by below 1e-4; the integration error is below 2e-4 (docs of
/// `noise_rms`); limit 3e-4. N = 0: the sensor noise itself.
#[test]
fn chain_noise_has_the_sinc_noise_bandwidth() {
    let f_data = 1e3;
    let mut sen = sensor(1.0, 1e4 * f_data);
    sen.noise_rms = 1e-3;
    let density = 1e-3 / (PI / 2.0 * 1e4 * f_data).sqrt();
    for (n, bw) in [(1u32, 0.5), (2, 1.0 / 3.0), (3, 11.0 / 40.0)] {
        let chain = MeasurementChain {
            sensor: Some(sen.clone()),
            converter: converter(f_data, n),
        };
        let want = density * (bw * f_data).sqrt();
        let got = chain.noise_rms();
        assert!((got / want - 1.0).abs() < 3e-4, "N {n}: {got} vs {want}");
    }
    let chain = MeasurementChain {
        sensor: Some(sen),
        converter: converter(f_data, 0),
    };
    assert!((chain.noise_rms() - 1e-3).abs() < 1e-15);
}

/// The time-domain chain gives the noise of the formula: sensor noise (f_bw = 20 kHz)
/// through sinc³ at 5 kHz plus converter noise, 4000 samples (estimate scatter about 2.2 %
/// in rms); limit 7 %.
#[test]
fn simulated_noise_agrees_with_the_noise_formula() {
    let mut sen = sensor(1.0, 20e3);
    sen.noise_rms = 1e-3;
    let mut conv = converter(5e3, 3);
    conv.noise_rms = 2e-4;
    let chain = MeasurementChain {
        sensor: Some(sen),
        converter: conv,
    };
    let x = UniformSignal {
        t0: 0.0,
        h: 1e-6,
        x: vec![0.0; 800_001],
    };
    let r = chain.simulate(&x, Some(11)).unwrap();
    let v = &r.conversion.values;
    let rms = (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt();
    let want = chain.noise_rms();
    assert!((rms / want - 1.0).abs() < 0.07, "{rms} vs {want}");
    // Without a seed no noise.
    let quiet = chain.simulate(&x, None).unwrap();
    assert!(quiet
        .conversion
        .values
        .iter()
        .all(|&v| v.abs() <= chain.converter.lsb()));
}

/// Quantisation error of a slow ramp across 4096 codes: uniform, rms LSB/√12; limit 1 %.
#[test]
fn quantisation_noise_is_lsb_over_root_twelve() {
    let c = Converter {
        f_data: 1e3,
        sinc_order: 0,
        v_min: 0.0,
        v_max: 3.3,
        bits: 12,
        noise_rms: 0.0,
    };
    let n = 1_000_000;
    let err2: f64 = (0..n)
        .map(|k| {
            let v = 0.05 + 3.2 * k as f64 / n as f64;
            (c.value(c.quantize(v)) - v).powi(2)
        })
        .sum::<f64>()
        / n as f64;
    let want = 3.3 / 4096.0 / 12f64.sqrt();
    assert!((err2.sqrt() / want - 1.0).abs() < 1e-2);
    assert!((c.quantization_noise_rms() - want).abs() < 1e-15);
    // End codes and overrange.
    assert_eq!(c.quantize(-1.0), 0);
    assert_eq!(c.quantize(9.0), 4095);
}

/// What the converter sees of a 50 Hz current with a 20.1 kHz ripple: current sensor
/// (S = 0.1 V/A, f_bw = 10 kHz), sinc³ at 25.6 kHz. The fundamental arrives with
/// |H_pole(50)|·|sinc(50/25 600)|³, the ripple folds to 25.6 − 20.1 = 5.5 kHz with
/// |H_pole(20.1k)|·|sinc(20.1k/25.6k)|³ (both from the closed forms). 2048 samples are whole
/// periods of both. Limits: 2e-4 (fundamental), 2e-3 of the ripple: with the step
/// h = 0.2 µs the pole and the three averages each lose about (ωh)²/12 = 5.3e-5 of the ripple
/// amplitude, 2.1e-4 in all (measured −2.1e-4); 24-bit quantisation is negligible.
#[test]
fn fundamental_and_ripple_alias_through_the_chain() {
    let (f0, fr, f_data, f_bw) = (50.0, 20.1e3, 25.6e3, 10e3);
    let h = 2e-7;
    let n = (0.12 / h) as usize + 1;
    let x = UniformSignal {
        t0: 0.0,
        h,
        x: (0..n)
            .map(|k| {
                let t = k as f64 * h;
                10.0 * (TAU * f0 * t).sin() + 0.5 * (TAU * fr * t).sin()
            })
            .collect(),
    };
    let chain = MeasurementChain {
        sensor: Some(sensor(0.1, f_bw)),
        converter: converter(f_data, 3),
    };
    let r = chain.simulate(&x, None).unwrap();
    let t = &r.conversion.times;
    let k0 = t.iter().position(|&ti| ti >= 0.02).unwrap();
    let (tt, est) = (&t[k0..k0 + 2048], &r.estimate[k0..k0 + 2048]);
    let pole = |f: f64| 1.0 / (1.0 + (f / f_bw).powi(2)).sqrt();
    let sinc3 = |f: f64| {
        let u = PI * f / f_data;
        (u.sin() / u).powi(3)
    };
    let (a0, _) = fit(tt, est, f0);
    let want0 = 10.0 * pole(f0) * sinc3(f0);
    assert!((a0 / want0 - 1.0).abs() < 2e-4, "{a0} vs {want0}");
    let alias = chain.converter.alias(fr);
    assert!((alias - 5.5e3).abs() < 1e-9);
    let (ar, _) = fit(tt, est, alias);
    let want_r = 0.5 * pole(fr) * sinc3(fr).abs();
    assert!((ar / want_r - 1.0).abs() < 2e-3, "{ar} vs {want_r}");
    // The chain response is the product of both closed forms.
    let (re, im) = chain.response(fr);
    assert!((re.hypot(im) / (0.1 * pole(fr) * sinc3(fr).abs()) - 1.0).abs() < 1e-12);
    assert!((chain.lsb_input() - 2.4 / 2f64.powi(24) / 0.1).abs() < 1e-18);
}

/// Resampling a variable-step signal: exact for a linear signal, the grid starts at t[0].
#[test]
fn resample_is_linear_interpolation() {
    let t = [0.0, 0.1, 0.25, 0.7, 1.0];
    let x: Vec<f64> = t.iter().map(|&ti| 2.0 - 3.0 * ti).collect();
    let s = UniformSignal::resample(&t, &x, 0.05).unwrap();
    assert_eq!(s.x.len(), 21);
    for (k, v) in s.x.iter().enumerate() {
        assert!((v - (2.0 - 3.0 * 0.05 * k as f64)).abs() < 1e-12);
    }
    assert!(UniformSignal::resample(&[0.0, 0.0], &[1.0, 2.0], 0.1).is_err());
    assert!(UniformSignal::resample(&[0.0, 1.0], &[1.0], 0.1).is_err());
    assert!(UniformSignal::resample(&[0.0, 1.0], &[1.0, 2.0], 0.0).is_err());
}

/// Invalid parameters are errors, never NaN.
#[test]
fn invalid_parameters_are_rejected() {
    let x = sine(50.0, 1.0, 1e-4, 0.01);
    let mut c = converter(1e3, 3);
    c.v_max = c.v_min;
    assert!(c.filter(&x).is_err());
    let mut c = converter(1e3, 6);
    assert!(c.filter(&x).is_err());
    c.sinc_order = 3;
    c.bits = 0;
    assert!(c.filter(&x).is_err());
    let mut s = sensor(0.0, 1e3);
    assert!(s.apply(&x, &mut || 0.0).is_err());
    s.sensitivity = 1.0;
    s.f_bw = -1.0;
    assert!(s.apply(&x, &mut || 0.0).is_err());
    let short = UniformSignal {
        t0: 0.0,
        h: 1e-3,
        x: vec![1.0],
    };
    assert!(converter(1e3, 3).filter(&short).is_err());
}

/// The seeded generator: mean 0, variance 1, reproducible.
#[test]
fn gaussian_noise_is_standard_normal_and_reproducible() {
    let mut g = GaussianNoise::new(1);
    let v: Vec<f64> = (0..400_000).map(|_| g.next_normal()).collect();
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64;
    assert!(mean.abs() < 6e-3, "{mean}");
    assert!((var - 1.0).abs() < 1e-2, "{var}");
    let mut a = GaussianNoise::new(42);
    let mut b = GaussianNoise::new(42);
    assert!((0..10).all(|_| a.next_normal() == b.next_normal()));
}

/// With noise the input step must be h <= tau/4: the converter averages the linear
/// interpolation of the noise samples, which raises the averaged noise by
/// sqrt((h/2tau)·coth(h/2tau)) (30 % at h = pi·tau). A coarse step is an error; without noise
/// it is fine.
#[test]
fn coarse_step_with_noise_is_rejected() {
    let f_bw = 1e5;
    let tau = 1.0 / (TAU * f_bw);
    let mut sen = sensor(1.0, f_bw);
    sen.noise_rms = 1e-3;
    assert!((sen.max_noise_step() - tau / 4.0).abs() < 1e-20);
    let x = UniformSignal {
        t0: 0.0,
        h: 3.0 * tau,
        x: vec![0.0; 100],
    };
    let e = sen.apply(&x, &mut || 0.0).unwrap_err();
    assert!(e.to_string().contains("tau/4"), "{e}");
    sen.noise_rms = 0.0;
    assert!(sen.apply(&x, &mut || 0.0).is_ok());
}

/// A non-finite number from the noise source is an error, never a NaN output or a silent
/// code 0; a signal shorter than N·T gives no samples.
#[test]
fn non_finite_noise_is_an_error_and_short_signals_give_no_samples() {
    let x = UniformSignal {
        t0: 0.0,
        h: 1e-5,
        x: vec![0.1; 100],
    };
    assert!(sensor(1.0, 1e3).apply(&x, &mut || f64::NAN).is_err());
    assert!(converter(1e4, 1).convert(&x, &mut || f64::NAN).is_err());
    let r = converter(1e3, 3).convert(&x, &mut || 0.0).unwrap();
    assert!(r.times.is_empty());
    // Overrange from the first value that leaves the code range.
    let c = Converter {
        f_data: 1e3,
        sinc_order: 0,
        v_min: 0.0,
        v_max: 1.0,
        bits: 2,
        noise_rms: 0.0,
    };
    let edge = UniformSignal {
        t0: 0.0,
        h: 1e-3,
        x: vec![0.875, 0.875],
    };
    assert_eq!(c.convert(&edge, &mut || 0.0).unwrap().overrange, 2);
}
