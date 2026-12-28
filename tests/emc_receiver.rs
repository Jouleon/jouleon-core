//! Verification of the measuring receiver (jouleon/jouleon#448): its response to pulses against
//! CISPR 16-1-1.

use std::f64::consts::PI;

use jouleon_core::circuit::ac::Complex;
use jouleon_core::circuit::{Circuit, Control, NodeId, Pwm, Waveform};
use jouleon_core::emc::{
    conducted_emission_with, dbuv, ArtificialNetwork, Band, DetectorKind, EmissionDetail,
    EmissionExtras, EmissionOptions, MeasuringPorts, NetworkPort, Reading, Receiver,
    ReceiverSpectrum, Trace,
};
use jouleon_core::Error;

const GND: NodeId = NodeId::GROUND;

/// Pulses of the area `area` (V·s) with the repetition frequency `f` in Hz and a uniform spectrum:
/// every line has the amplitude 2·area·f.
fn pulses(area: f64, f: f64) -> Reading {
    let line = |_: usize| Complex::new(2.0 * area * f, 0.0);
    Receiver::new(f).unwrap().read(10e6, line)
}

/// The same with the receiver of bands C and D, tuned to 100 MHz.
fn pulses_cd(area: f64, f: f64) -> Reading {
    let line = |_: usize| Complex::new(2.0 * area * f, 0.0);
    let mut r = Receiver::for_band(f, Band::Cd).unwrap();
    r.read(100e6, line)
}

fn db(ratio: f64) -> f64 {
    20.0 * ratio.log10()
}

/// Relative pulse response of a quasi-peak receiver in band B: change of the pulse level in dB that keeps
/// the reading, against 100 Hz, with the tolerance. CISPR 16-1-1 (EN 55016-1-1 ed. 3), 4.4.2, Table 3,
/// as printed in M. Hudlička, "Measurement receivers with quasi-peak detector", Czech Metrology
/// Institute, p. 18. The reading falls with the repetition frequency by the same number.
///
/// An isolated pulse is one every 5 s: the detector discharges with 160 ms and the meter follows with
/// 160 ms.
#[test]
fn quasi_peak_follows_the_pulse_response_of_cispr_16() {
    let reference = pulses(1e-6, 100.0).quasi_peak;
    for (f, want, tol) in [
        (1000.0, -4.5, 1.0),
        (20.0, 6.5, 1.0),
        (10.0, 10.0, 1.5),
        (2.0, 20.5, 2.0),
        (1.0, 22.5, 2.0),
        (0.2, 23.5, 2.0),
    ] {
        let got = db(reference / pulses(1e-6, f).quasi_peak);
        println!("{f} Hz: {got:.2} dB, CISPR {want} ± {tol}");
        assert!((got - want).abs() <= tol, "{f} Hz: {got} instead of {want}");
    }
}

/// Absolute calibration, CISPR 16-1-1:2006, 4.4.1, Table 2: pulses of 0.316 µV·s at 100 Hz read as a
/// sine of 2 mV (RMS), ± 1.5 dB.
#[test]
fn quasi_peak_of_the_calibration_pulse() {
    let got = db(pulses(0.316e-6, 100.0).quasi_peak / 2e-3);
    println!("calibration pulse: {got:.2} dB");
    assert!(got.abs() <= 1.5, "{got}");
}

/// Bands C and D (jouleon/jouleon#453): pulse response as above, same source and table; the calibration
/// pulse has 0.044 µV·s (CISPR 16-1-1:2006, 4.4.1, Table 2, 30 MHz to 300 MHz), again for the reading of a
/// sine of 2 mV, ± 1.5 dB.
#[test]
fn quasi_peak_of_bands_c_and_d_follows_cispr_16() {
    let reference = pulses_cd(1e-6, 100.0).quasi_peak;
    for (f, want, tol) in [
        (1000.0, -8.0, 1.0),
        (20.0, 9.0, 1.0),
        (10.0, 14.0, 1.5),
        (2.0, 26.0, 2.0),
        (1.0, 28.5, 2.0),
        (0.2, 31.5, 2.0),
    ] {
        let got = db(reference / pulses_cd(1e-6, f).quasi_peak);
        println!("{f} Hz: {got:.2} dB, CISPR {want} ± {tol}");
        assert!((got - want).abs() <= tol, "{f} Hz: {got} instead of {want}");
    }
    let got = db(pulses_cd(0.044e-6, 100.0).quasi_peak / 2e-3);
    println!("calibration pulse: {got:.2} dB");
    assert!(got.abs() <= 1.5, "{got}");
}

/// Peak: √2 times the pulse area times the impulse bandwidth, which is B·√(π/(4·ln 2)) for a Gaussian
/// filter with 6 dB at ± B/2. Average: the mean of the envelope is the line spectrum again, the area
/// under every envelope pulse is H(0) = 1 times 2·area, so that the reading is √2·area·f.
#[test]
fn peak_and_average_of_pulses_in_closed_form() {
    let area = 1e-6;
    let b = 9e3 * (PI / (4.0 * 2f64.ln())).sqrt();
    for f in [20.0, 100.0, 1000.0] {
        let r = pulses(area, f);
        assert!(
            (r.peak / (2f64.sqrt() * area * b) - 1.0).abs() < 1e-3,
            "{f}: {r:?}"
        );
        let mean = 2f64.sqrt() * area * f;
        // The meter follows the pulses a little at a low repetition frequency.
        assert!((r.average / mean - 1.0).abs() < 0.02, "{f}: {r:?}");
        assert!(r.average <= r.quasi_peak && r.quasi_peak <= r.peak);
    }
}

/// Two lines of the same level Δf apart give the envelope 2·|cos(πΔf·t)|: peak 2, average 4/π times
/// that of one line, with the weights of the filter (both lie Δf/2 beside the tuned frequency).
#[test]
fn beat_of_two_lines_in_closed_form() {
    let f_0 = 500.0;
    let line = |k: usize| match k {
        999 | 1001 => Complex::new(1.0, 0.0),
        _ => Complex::ZERO,
    };
    let r = Receiver::new(f_0).unwrap().read(500e3, line);
    let weight = (-(500f64 / 4.5e3).powi(2)).exp2() / 2f64.sqrt();
    assert!((r.peak / (2.0 * weight) - 1.0).abs() < 1e-4, "{r:?}");
    let mean = 4.0 / PI * weight;
    assert!((r.average / mean - 1.0).abs() < 1e-3, "{r:?}");
    assert!(r.quasi_peak > r.average && r.quasi_peak < r.peak);
}

/// Two phase legs with ideal switches on 400 V, each with a divider 1 kΩ : 1 Ω to its measuring port:
/// the port voltage is that of the leg divided by 1001 (`r_on` = 1 mΩ).
fn legs(gates: [Pwm; 2]) -> (Circuit, MeasuringPorts) {
    let mut c = Circuit::new();
    let p = c.add_node("p");
    c.voltage_source("V", p, GND, Waveform::Dc { value: 400.0 });
    let ports = gates.map(|g| {
        let k = c.elements.len();
        let [leg, port] = ["leg", "port"].map(|n| c.add_node(&format!("{n}{k}")));
        c.switch(&format!("H{k}"), p, leg, 1e-3, 1e9, g.clone())
            .switch(&format!("L{k}"), leg, GND, 1e-3, 1e9, g.complement())
            .resistor(&format!("Ra{k}"), leg, port, 1e3)
            .resistor(&format!("Rb{k}"), port, GND, 1.0);
        port
    });
    let ports = MeasuringPorts {
        line_1: ports[0],
        line_2: ports[1],
        reference: GND,
    };
    (c, ports)
}

fn run(c: &Circuit, ports: MeasuringPorts, o: &EmissionOptions) -> EmissionDetail {
    let none = EmissionExtras::default();
    conducted_emission_with(c, ports, o, &none, &mut |_| Control::Continue).unwrap()
}

/// Sine PWM against the definition of the receiver, evaluated here with plain sums: the edges of the
/// legs follow from the sampling rule of `Pwm`, c_k = Σ_edges ± e^(−jω_k·t)·V/(jω_k·T), the envelope is
/// the sum of the weighted lines at 4000 instants, and the quasi-peak detector and its meter are
/// integrated over 40 periods with small explicit steps.
#[test]
fn sine_pwm_equals_the_sums_over_its_edges() {
    let (f_sw, f_out, m) = (16e3, 400.0, 0.8);
    let gate = |angle| Pwm::sine(f_sw, m, f_out, angle);
    let angles = [0.0, PI];
    let (c, ports) = legs(angles.map(gate));
    let mut o = EmissionOptions::new(1.0 / f_out);
    o.f_max = 1e6;
    let got = run(&c, ports, &o).receiver.unwrap();
    let period = 1.0 / f_out;
    for f_t in [160e3, 320e3, 322e3, 400e3, 960e3] {
        let at = got.f.iter().position(|f| (f - f_t).abs() < 1.0).unwrap();
        for (angle, line) in angles.into_iter().zip([&got.line_1, &got.line_2]) {
            let mut lines = Vec::new();
            for k in ((f_t - 20e3) / f_out) as usize..=((f_t + 20e3) / f_out) as usize {
                let w = 2.0 * PI * k as f64 * f_out;
                let (mut re, mut im) = (0.0, 0.0);
                for n in 0..(f_sw / f_out) as usize {
                    let start = n as f64 / f_sw;
                    let centre = start + 0.5 / f_sw;
                    let d = 0.5 + 0.5 * m * (2.0 * PI * f_out * centre + angle).sin();
                    // 2·c_k = 2/(jωT)·Σ(e^(−jω·on) − e^(−jω·off))
                    for (t, sign) in [(start, 1.0), (start + d / f_sw, -1.0)] {
                        re -= sign * (w * t).sin();
                        im -= sign * (w * t).cos();
                    }
                }
                let scale = 400.0 / 1001.0 * 2.0 / (w * period);
                let x = (k as f64 * f_out - f_t) / 4.5e3;
                let weight = (-(x * x)).exp2() * scale;
                lines.push((w, re * weight, im * weight));
            }
            let steps = 4000;
            let dt = period / steps as f64;
            let envelope: Vec<f64> = (0..steps)
                .map(|n| {
                    let t = n as f64 * dt;
                    let sum = lines.iter().fold((0.0, 0.0), |s, (w, re, im)| {
                        let (si, co) = (w * t).sin_cos();
                        (s.0 + re * co - im * si, s.1 + re * si + im * co)
                    });
                    sum.0.hypot(sum.1)
                })
                .collect();
            let peak = envelope.iter().fold(0.0f64, |a, b| a.max(*b));
            let average = envelope.iter().sum::<f64>() / steps as f64;
            // Charge as derived in the module `receiver`; the ripple of the meter (160 ms) at 400 Hz
            // is nothing, so that its reading is the mean.
            let reads = |envelope: &mut dyn Iterator<Item = f64>, last: usize| {
                let (mut v, mut sum, mut n) = (0.9 * peak, 0.0, 0);
                for (k, a) in envelope.enumerate() {
                    let x: f64 = v / a;
                    if x < 1.0 {
                        v += dt * a * ((1.0 - x * x).sqrt() - x * x.acos()) / (PI * 2.547e-4);
                    }
                    v -= dt * v / 160e-3;
                    if k >= last {
                        sum += v;
                        n += 1;
                    }
                }
                sum / n as f64
            };
            let quasi_peak = reads(
                &mut envelope.iter().copied().cycle().take(40 * steps),
                39 * steps,
            );
            let sine = reads(&mut std::iter::repeat_n(peak, 400_000), 399_999) / peak;
            for (got, want) in [
                (line.peak[at], peak),
                (line.quasi_peak[at], quasi_peak / sine),
                (line.average[at], average),
            ] {
                let want = dbuv(want / 2f64.sqrt());
                assert!(
                    (got - want).abs() < 0.05,
                    "{f_t} Hz: {got} dBµV, not {want}"
                );
            }
        }
    }
}

/// Network of 5 µH in both lines between a supply of 400 V and a synchronous buck converter with the
/// switching frequency `f_sw` in Hz.
fn buck(f_sw: f64) -> (Circuit, MeasuringPorts) {
    let mut c = Circuit::new();
    let [q, r, p, n, sw, out] = ["q", "r", "p", "n", "sw", "out"].map(|x| c.add_node(x));
    c.voltage_source("V", q, r, Waveform::Dc { value: 400.0 });
    let mut port = |name: &str, supply, equipment| {
        let port = NetworkPort {
            supply,
            equipment,
            reference: GND,
        };
        ArtificialNetwork::LINE_5_UH
            .add_to(&mut c, name, port)
            .unwrap()
    };
    let ports = MeasuringPorts {
        line_1: port("AN1", q, p),
        line_2: port("AN2", r, n),
        reference: GND,
    };
    let g = Pwm::new(f_sw, 0.3);
    c.capacitor("Cx", p, n, 5e-6, 400.0)
        .switch("S1", p, sw, 0.05, 1e8, g.clone())
        .switch("S2", sw, n, 0.05, 1e8, g.complement())
        .inductor("L", sw, out, 200e-6, 10.0)
        .capacitor("C", out, n, 20e-6, 120.0)
        .resistor("R", out, n, 12.0)
        .capacitor("Cp", sw, GND, 100e-12, 0.0);
    (c, ports)
}

/// A converter with a constant switching frequency, calculated over 20 cycles as if it repeated only
/// then: every detector reads the level of the line spectrum of one cycle.
#[test]
fn constant_switching_frequency_gives_the_line_spectrum() {
    let (c, ports) = buck(50e3);
    let lines = run(&c, ports, &EmissionOptions::new(20e-6));
    assert!(lines.receiver.is_none());
    let lines = lines.run.disturbance;
    let long = run(&c, ports, &EmissionOptions::new(400e-6));
    let r = long.receiver.unwrap();
    assert_eq!(long.run.disturbance.line_1, r.line_1.peak);
    let mut count = 0;
    for trace in [
        Trace::Line1,
        Trace::Line2,
        Trace::Common,
        Trace::Differential,
    ] {
        for kind in [
            DetectorKind::Peak,
            DetectorKind::QuasiPeak,
            DetectorKind::Average,
        ] {
            let read = r.disturbance(kind);
            for (f, want) in lines.f.iter().zip(lines.levels(trace)) {
                if *want < 20.0 {
                    continue;
                }
                let at = read.f.iter().position(|x| (x - f).abs() < 1.0).unwrap();
                let got = read.levels(trace)[at];
                assert!(
                    (got - want).abs() < 0.05,
                    "{trace:?} {kind:?} {f}: {got} {want}"
                );
                count += 1;
            }
        }
    }
    assert!(count > 1000, "{count}");
}

/// 12 kHz: the line spectrum stays, and the receiver adds the neighbours 12 kHz beside every line, of
/// about the same level, with 2^(−(12/4.5)²) = −42.8 dB each: at most 0.13 dB.
#[test]
fn neighbour_lines_at_12_khz() {
    let (c, ports) = buck(12e3);
    let mut o = EmissionOptions::new(1.0 / 12e3);
    o.f_max = 2e6;
    let d = run(&c, ports, &o);
    let r = d.receiver.unwrap();
    let lines = &d.run.disturbance;
    let mut largest = 0.0f64;
    for (k, f) in lines.f.iter().enumerate().skip(2) {
        let at = r.f.iter().position(|x| (x - f).abs() < 1.0).unwrap();
        // Next to a line that is 20 dB stronger the reading rises more.
        let near = &lines.common[k - 1..(k + 2).min(lines.f.len())];
        if near.iter().all(|x| x - lines.common[k] < 3.0) {
            let more = r.common.peak[at] - lines.common[k];
            assert!((-0.01..0.2).contains(&more), "{f}: {more}");
            largest = largest.max(more);
        }
    }
    assert!(largest > 0.05, "{largest}");
}

/// A bridge rectifier at the mains behind two networks, with `l_line` in H in one line.
fn rectifier(l_line: f64) -> (Circuit, MeasuringPorts) {
    let mut c = Circuit::new();
    let [l, l1, l2, n2, p, m] = ["l", "l1", "l2", "n2", "p", "m"].map(|x| c.add_node(x));
    let sine = Waveform::Sine {
        offset: 0.0,
        amplitude: 325.0,
        f: 50.0,
        phase: 0.0,
    };
    c.voltage_source("V", l, n2, sine);
    let mut port = |name: &str, supply, equipment| {
        let port = NetworkPort {
            supply,
            equipment,
            reference: GND,
        };
        ArtificialNetwork::LINE_50_UH
            .add_to(&mut c, name, port)
            .unwrap()
    };
    let line_1 = port("AN1", l, l1);
    let line_2 = port("AN2", n2, l2);
    let ports = MeasuringPorts {
        line_1,
        line_2,
        reference: GND,
    };
    let a = c.add_node("a");
    c.inductor("L", l1, a, l_line, 0.0)
        .diode("D1", a, p, 0.05, 1e7, 0.8)
        .diode("D2", l2, p, 0.05, 1e7, 0.8)
        .diode("D3", m, a, 0.05, 1e7, 0.8)
        .diode("D4", m, l2, 0.05, 1e7, 0.8)
        .capacitor("C", p, m, 100e-6, 310.0)
        .resistor("R", p, m, 300.0)
        .capacitor("Cy", m, GND, 1e-9, -150.0);
    (c, ports)
}

/// The sine source needs no line of its own, the diodes give a low level that falls with the frequency.
#[test]
fn a_mains_rectifier_gives_readings() {
    let (c, ports) = rectifier(1e-9);
    let mut o = EmissionOptions::new(20e-3);
    o.f_max = 2e6;
    let d = run(&c, ports, &o);
    let r = d.receiver.unwrap();
    let at = |f: f64| r.f.iter().position(|x| *x >= f).unwrap();
    let (low, high) = (r.line_1.peak[at(200e3)], r.line_1.peak[at(1.9e6)]);
    assert!(high < low && low < 100.0, "{low} {high}");
    assert!(r
        .line_1
        .average
        .iter()
        .zip(&r.line_1.peak)
        .all(|(a, p)| a <= p));
}

#[test]
fn too_low_a_repetition_frequency_is_an_error() {
    let (c, ports) = buck(50e3);
    let none = EmissionExtras::default();
    let o = EmissionOptions::new(0.2);
    let e = conducted_emission_with(&c, ports, &o, &none, &mut |_| Control::Continue);
    assert!(matches!(e, Err(Error::Unsupported(_))));
    let o = EmissionOptions::new(1e-3);
    let e = conducted_emission_with(&c, ports, &o, &none, &mut |_| Control::Stop);
    assert!(matches!(e, Err(Error::Cancelled)));
}

/// The average detector reads the lines between the pulses of the diodes, where the straight lines between
/// the time steps would show. A switch without a path to the ports forces steps of 0.2 µs, less than half of
/// those of the circuit alone, and moves no reading.
#[test]
fn the_average_of_a_rectifier_does_not_depend_on_the_time_step() {
    let readings = |fine: bool| {
        let (mut c, ports) = rectifier(1e-6);
        if fine {
            let [x, y] = ["x", "y"].map(|n| c.add_node(n));
            c.voltage_source("Vx", x, GND, Waveform::Dc { value: 1e-9 });
            c.switch("Sx", x, y, 1e-3, 1e9, Pwm::new(100e3, 0.5));
            c.resistor("Rx", y, GND, 1e9);
        }
        let mut o = EmissionOptions::new(20e-3);
        o.f_max = 1.1e6;
        run(&c, ports, &o).receiver.unwrap()
    };
    let (own, fine) = (readings(false), readings(true));
    let near = |r: &ReceiverSpectrum, f: f64| {
        let at = |a: &f64, b: &f64| (a - f).abs().total_cmp(&(b - f).abs());
        let k = (0..r.f.len())
            .min_by(|a, b| at(&r.f[*a], &r.f[*b]))
            .unwrap();
        [
            r.line_1.average[k],
            r.line_1.quasi_peak[k],
            r.line_1.peak[k],
        ]
    };
    for f in [150e3, 198e3, 300e3, 450e3, 1e6] {
        let (a, b) = (near(&own, f), near(&fine, f));
        println!("{f}: {a:.2?} {b:.2?}");
        assert!(
            a.iter().zip(b).all(|(a, b)| (a - b).abs() < 0.5),
            "{f}: {a:?} {b:?}"
        );
    }
}
