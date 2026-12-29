//! Verification of the small-signal frequency response around the periodic steady state and of the loop
//! gain (jouleon/jouleon#427) against closed forms that are written out in each test.

mod common;

use std::f64::consts::{PI, TAU};

use common::assert_close;
use jouleon_core::circuit::ac::{log_frequencies, AcSource, Complex};
use jouleon_core::circuit::frequency_response::{
    frequency_response, input_impedance, loop_gain, output_impedance, Injection, LoopGainOptions,
    LoopMargins, PwmSampling,
};
use jouleon_core::circuit::{
    periodic_steady_state, Circuit, Control, ControlLoop, ControlSample, ControlSignal, DutyOutput,
    NodeId, PeriodicMode, PeriodicOptions, PeriodicSolution, Progress, Pwm, SwitchingOptions,
    Waveform,
};
use jouleon_core::{Error, Result};

const G: NodeId = NodeId::GROUND;
const R_OFF: f64 = 1e9;

fn go(_: Progress) -> Control {
    Control::Continue
}

fn dc(value: f64) -> Waveform {
    Waveform::Dc { value }
}

fn re(x: f64) -> Complex {
    Complex::new(x, 0.0)
}

/// jω at the frequency `f` (Hz).
fn jw(f: f64) -> Complex {
    Complex::new(0.0, TAU * f)
}

fn par(a: Complex, b: Complex) -> Complex {
    (a.recip() + b.recip()).recip()
}

#[track_caller]
fn assert_complex(got: Complex, want: Complex, rel: f64, what: &str) {
    let d = (got - want).abs() / want.abs();
    assert!(
        d <= rel,
        "{what}: got {got:?}, want {want:?}, relative difference {d:e}"
    );
}

fn steady(c: &Circuit, period: f64) -> PeriodicSolution {
    let mut o = PeriodicOptions::new(PeriodicMode::Shooting, period / 100.0);
    (o.rel_tol, o.ss_tol) = (1e-7, 1e-10);
    periodic_steady_state(c, period, None, &o).unwrap()
}

fn volt(a: NodeId) -> ControlSignal {
    ControlSignal::Voltage { a, b: G }
}

fn amp(element: &str) -> ControlSignal {
    ControlSignal::Current {
        element: element.into(),
    }
}

fn names(gates: &[&str]) -> Vec<String> {
    gates.iter().map(|g| g.to_string()).collect()
}

fn duty(gates: &[&str], sampling: PwmSampling) -> Injection {
    Injection::Duty {
        gates: names(gates),
        sampling,
    }
}

const V_IN: f64 = 48.0;
const F_SW: f64 = 200e3;
const D: f64 = 0.3;
const L: f64 = 22e-6;
const R_L: f64 = 0.05;
const C: f64 = 100e-6;
const ESR: f64 = 0.01;
const R: f64 = 2.0;

struct Buck {
    c: Circuit,
    out: NodeId,
}

/// Synchronous buck converter with the on-resistances `r_hs` and `r_ls` (Ω).
fn buck(r_hs: f64, r_ls: f64, pwm: &Pwm) -> Buck {
    let mut c = Circuit::new();
    let (n_in, sw, m, out, cap) = (
        c.add_node("in"),
        c.add_node("sw"),
        c.add_node("m"),
        c.add_node("out"),
        c.add_node("cap"),
    );
    c.voltage_source("Vin", n_in, G, dc(V_IN))
        .switch("HS", n_in, sw, r_hs, R_OFF, pwm.clone())
        .switch("LS", sw, G, r_ls, R_OFF, pwm.complement())
        .inductor("L", sw, m, L, 0.0)
        .resistor("RL", m, out, R_L)
        .resistor("ESR", out, cap, ESR)
        .capacitor("C", cap, G, C, 0.0)
        .resistor("R", out, G, R);
    Buck { c, out }
}

/// Impedance (Ω) of the output capacitor with its ESR in parallel to the load.
fn z_out(f: f64) -> Complex {
    par(re(ESR) + (jw(f) * C).recip(), re(R))
}

/// A circuit without switches has the same matrix all the time: the response is that of the filter,
/// v_o/v_in = Z_p/(jωL + R_s + Z_p) with Z_p = R ‖ 1/(jωC).
#[test]
fn linear_filter_matches_closed_form_and_ac_analysis() {
    let mut c = Circuit::new();
    let (a, b, o) = (c.add_node("a"), c.add_node("b"), c.add_node("o"));
    c.voltage_source("V", a, G, dc(5.0))
        .resistor("Rs", a, b, 0.2)
        .inductor("L", b, o, 10e-6, 0.0)
        .capacitor("C", o, G, 4.7e-6, 0.0)
        .resistor("R", o, G, 8.0);
    let s = steady(&c, 1e-5);
    // Below, at and above the resonance (23 kHz) and f_sw, no multiple of 1/(2·T).
    let f = log_frequencies(110.0, 1.7e6, 40).unwrap();
    let source = Injection::Source {
        element: "V".into(),
    };
    let r = frequency_response(&c, &s, &source, &[volt(o), amp("L")], &f).unwrap();
    let unit = AcSource {
        element: "V".into(),
        value: Complex::ONE,
    };
    let ac = c.ac_analysis(&[unit], &f).unwrap();
    for (k, &f) in f.iter().enumerate() {
        let z = par(re(8.0), (jw(f) * 4.7e-6).recip());
        let i = (jw(f) * 10e-6 + re(0.2) + z).recip();
        assert_complex(r.outputs[0][k], z * i, 1e-8, &format!("v_o at {f} Hz"));
        assert_complex(r.outputs[1][k], i, 1e-8, &format!("i_L at {f} Hz"));
        assert_complex(r.outputs[0][k], ac.voltage(o, k), 1e-8, "AC analysis");
    }
}

/// Synchronous buck with the same resistance r in both switches: the matrix is constant, and the
/// moved edge adds the impulse area (V_in)·T·d̂ to the switch node in each period. Its component at ω is
/// V_in·d̂ with natural sampling at any frequency, without averaging, so v_o/d = V_in·Z_o/(jωL + r + R_L +
/// Z_o) holds exactly, and i_L/d without the factor Z_o. The edge comes D·T after the start of the period,
/// so that regular sampling there adds the factor e^(−jωDT) (Holmes & Lipo, Pulse Width Modulation for
/// Power Converters, 2003, regular sampling with trailing edge).
#[test]
fn buck_control_to_output_is_exact_with_equal_switches() {
    let r_on = 0.02;
    let b = buck(r_on, r_on, &Pwm::new(F_SW, D));
    let s = steady(&b.c, 1.0 / F_SW);
    let f = log_frequencies(100.0, 0.9 * F_SW, 25).unwrap();
    let out = [volt(b.out), amp("L")];
    let gates = ["HS", "LS"];
    let natural = duty(&gates, PwmSampling::Natural);
    let regular = duty(&gates, PwmSampling::PeriodStart);
    let r = frequency_response(&b.c, &s, &natural, &out, &f).unwrap();
    let q = frequency_response(&b.c, &s, &regular, &out, &f).unwrap();
    for (k, &f) in f.iter().enumerate() {
        let i = re(V_IN) / (jw(f) * L + re(r_on + R_L) + z_out(f));
        assert_complex(r.outputs[1][k], i, 1e-6, &format!("i_L/d at {f} Hz"));
        assert_complex(
            r.outputs[0][k],
            i * z_out(f),
            1e-6,
            &format!("v_o/d at {f} Hz"),
        );
        let a = -TAU * f * D / F_SW;
        let late = i * Complex::new(a.cos(), a.sin());
        assert_complex(
            q.outputs[1][k],
            late,
            1e-6,
            &format!("regular sampling at {f} Hz"),
        );
    }
}

/// With both edges moved together or a frequency at constant duty cycle the mean value of the switch
/// node stays the same: the response at ω is zero.
#[test]
fn buck_ignores_phase_and_frequency() {
    let b = buck(0.02, 0.02, &Pwm::new(F_SW, D));
    let s = steady(&b.c, 1.0 / F_SW);
    let gates = names(&["HS", "LS"]);
    let phase = Injection::Phase {
        gates: gates.clone(),
        sampling: PwmSampling::Natural,
    };
    let frequency = Injection::Frequency { gates };
    let f = [1e3, 13e3];
    let r = frequency_response(&b.c, &s, &phase, &[volt(b.out)], &f).unwrap();
    let q = frequency_response(&b.c, &s, &frequency, &[volt(b.out)], &f).unwrap();
    for k in 0..2 {
        // Compared with V_in per period and V_in per f_sw.
        assert!(r.outputs[0][k].abs() < 1e-6 * V_IN, "{:?}", r.outputs);
        assert!(
            q.outputs[0][k].abs() < 1e-6 * V_IN / F_SW,
            "{:?}",
            q.outputs
        );
    }
}

/// Impedances of the same buck. Output: the constant matrix gives Z_o ‖ (jωL + r + R_L) exactly.
/// Input: averaged model, Z_in = (jωL + r + R_L + Z_o)/D² (Erickson & Maksimović, Fundamentals of Power
/// Electronics, 3rd ed., ch. 8, canonical model of the buck), far below f_sw.
#[test]
fn buck_impedances() {
    let r_on = 0.02;
    let b = buck(r_on, r_on, &Pwm::new(F_SW, D));
    let s = steady(&b.c, 1.0 / F_SW);
    let f = log_frequencies(100.0, F_SW / 20.0, 15).unwrap();
    let z = output_impedance(&b.c, &s, b.out, G, &f).unwrap();
    let y = input_impedance(&b.c, &s, "Vin", &f).unwrap();
    for (k, &f) in f.iter().enumerate() {
        let branch = jw(f) * L + re(r_on + R_L);
        assert_complex(
            z[k],
            par(z_out(f), branch),
            1e-6,
            &format!("Z_out at {f} Hz"),
        );
        let want = (branch + z_out(f)) * (1.0 / (D * D));
        assert_complex(y[k], want, 0.02, &format!("Z_in at {f} Hz"));
    }
}

/// Boost converter, averaged model (Erickson & Maksimović, table 8.2): v_o/d = G₀·(1 − s·L/(D'²R)) /
/// (1 + s·L/(D'²R) + s²·LC/D'²), G₀ = V/D'. The right half-plane zero turns the phase the other way
/// than a plain filter, which catches a wrong jump at the edge. The averaged model leaves out terms of the
/// order ω·T, so it is compared up to f_sw/50.
#[test]
fn boost_control_to_output_far_below_f_sw() {
    let (v, d, l, cap, r, f_sw) = (24.0, 0.45, 47e-6, 100e-6, 10.0, 200e3);
    let mut c = Circuit::new();
    let (i, sw, o) = (c.add_node("in"), c.add_node("sw"), c.add_node("out"));
    let pwm = Pwm::new(f_sw, d);
    c.voltage_source("Vin", i, G, dc(v))
        .inductor("L", i, sw, l, 0.0)
        .switch("LS", sw, G, 0.0, R_OFF, pwm.clone())
        .switch("HS", sw, o, 0.0, R_OFF, pwm.complement())
        .capacitor("C", o, G, cap, 0.0)
        .resistor("R", o, G, r);
    let s = steady(&c, 1.0 / f_sw);
    let f = log_frequencies(20.0, f_sw / 50.0, 15).unwrap();
    let inj = duty(&["HS", "LS"], PwmSampling::Natural);
    let res = frequency_response(&c, &s, &inj, &[volt(o)], &f).unwrap();
    let q = 1.0 - d;
    for (k, &f) in f.iter().enumerate() {
        let s = jw(f);
        let e = l / (q * q * r);
        let den = Complex::ONE + s * e + s * s * (l * cap / (q * q));
        let want = (Complex::ONE - s * e) * (v / (q * q)) / den;
        assert_complex(res.outputs[0][k], want, 0.03, &format!("{f} Hz"));
    }
}

struct Dcm {
    c: Circuit,
    out: NodeId,
}

const DCM_L: f64 = 4e-6;
const DCM_R: f64 = 20.0;

/// Buck with a diode in discontinuous conduction, nearly ideal parts.
fn dcm(f_sw: f64, d: f64, cap: f64) -> Dcm {
    let mut c = Circuit::new();
    let (i, sw, out) = (c.add_node("in"), c.add_node("sw"), c.add_node("out"));
    c.voltage_source("Vin", i, G, dc(V_IN))
        .switch("HS", i, sw, 1e-5, 1e8, Pwm::new(f_sw, d))
        .diode("D", G, sw, 1e-5, 1e8, 0.0)
        .inductor("L", sw, out, DCM_L, 0.0)
        .capacitor("C", out, G, cap, 0.0)
        .resistor("R", out, G, DCM_R);
    Dcm { c, out }
}

/// M = V_o/V_in = 2/(1 + √(1 + 4K/D²)) with K = 2·L·f_sw/R of the buck in discontinuous conduction
/// (Erickson & Maksimović, ch. 5).
fn dcm_output(f_sw: f64, d: f64) -> f64 {
    let k = 2.0 * DCM_L * f_sw / DCM_R;
    V_IN * 2.0 / (1.0 + (1.0 + 4.0 * k / (d * d)).sqrt())
}

/// Discontinuous conduction: at low frequency the response to the duty cycle and to the frequency are the
/// derivatives of the closed form of V_o, with one pole ω_p = (2 − M)/((1 − M)·R·C) (Erickson &
/// Maksimović, table 11.3, buck). Here the diode's turn-off moves with the state. The output capacitor
/// is large because the closed form has no ripple at the output.
#[test]
fn buck_in_discontinuous_conduction() {
    let (f_sw, d) = (100e3, 0.25);
    let cap = 1e-3;
    let b = dcm(f_sw, d, cap);
    let s = steady(&b.c, 1.0 / f_sw);
    let v = dcm_output(f_sw, d);
    let m = v / V_IN;
    let by_d = (dcm_output(f_sw, d + 1e-5) - dcm_output(f_sw, d - 1e-5)) / 2e-5;
    let by_f = (dcm_output(f_sw + 1.0, d) - dcm_output(f_sw - 1.0, d)) / 2.0;
    let pole = (2.0 - m) / ((1.0 - m) * DCM_R * cap);
    let f = [0.3, 5.0, 50.0, 1000.0];
    let out = [volt(b.out)];
    let duty = duty(&["HS"], PwmSampling::Natural);
    let frequency = Injection::Frequency {
        gates: names(&["HS"]),
    };
    let r = frequency_response(&b.c, &s, &duty, &out, &f).unwrap();
    let q = frequency_response(&b.c, &s, &frequency, &out, &f).unwrap();
    for (k, &f) in f.iter().enumerate() {
        let low = (Complex::ONE + jw(f) * (1.0 / pole)).recip();
        assert_complex(
            r.outputs[0][k],
            low * by_d,
            0.01,
            &format!("v_o/d at {f} Hz"),
        );
        assert_complex(
            q.outputs[0][k],
            low * by_f,
            0.01,
            &format!("v_o/f at {f} Hz"),
        );
    }
}

/// At a very low frequency the response is the slope of the mean output voltage over the duty cycle or
/// the frequency between neighbouring steady states, here with a visible ripple at the output.
#[test]
fn low_frequency_limit_is_the_slope_of_the_steady_state() {
    let (f_sw, d) = (100e3, 0.25);
    let mean = |f_sw: f64, d: f64| {
        let b = dcm(f_sw, d, 47e-6);
        let s = steady(&b.c, 1.0 / f_sw);
        let (t, v) = (&s.waveforms.times, s.waveforms.voltage(b.out));
        let area = |k: usize| 0.5 * (v[k] + v[k - 1]) * (t[k] - t[k - 1]);
        (1..t.len()).map(area).sum::<f64>() * f_sw
    };
    let by_f = (mean(f_sw + 100.0, d) - mean(f_sw - 100.0, d)) / 200.0;
    let by_d = (mean(f_sw, d + 1e-3) - mean(f_sw, d - 1e-3)) / 2e-3;
    let b = dcm(f_sw, d, 47e-6);
    let s = steady(&b.c, 1.0 / f_sw);
    let at = |i: Injection| {
        let r = frequency_response(&b.c, &s, &i, &[volt(b.out)], &[0.1]).unwrap();
        r.outputs[0][0]
    };
    let duty = duty(&["HS"], PwmSampling::Natural);
    let frequency = Injection::Frequency {
        gates: names(&["HS"]),
    };
    assert_close(at(duty).re, by_d, 1e-4, 0.0);
    assert_close(at(frequency).re, by_f, 1e-4, 0.0);
}

/// The same discontinuous converter near half the switching frequency, where no averaged model holds:
/// compared with a simulated sine. The duty cycle of period n is D + a·cos(ωnT), set by a controller without
/// delay, which is the sampling at the period start. One frequency on the raster 1/(N·T).
#[test]
fn discontinuous_conduction_matches_a_simulated_sine() {
    let (f_sw, d) = (100e3, 0.25);
    let b = dcm(f_sw, d, 47e-6);
    let t = 1.0 / f_sw;
    let s = steady(&b.c, t);
    // f = 7/20 f_sw.
    let (line, n, a) = (7usize, 20usize, 1e-3);
    let f = line as f64 / n as f64 * f_sw;
    let inj = duty(&["HS"], PwmSampling::PeriodStart);
    let r = frequency_response(&b.c, &s, &inj, &[amp("L")], &[f]).unwrap();

    let mut spec = ControlLoop::new(t);
    spec.t_delay = 0.0;
    spec.inputs = vec![amp("L")];
    spec.outputs = vec![DutyOutput {
        gates: names(&["HS"]),
        initial: Some(d),
    }];
    let mut k = 0usize;
    let mut law = |_: &ControlSample<'_>, out: &mut [f64]| -> Result<()> {
        out[0] = d + a * (TAU * ((line * k) % n) as f64 / n as f64).cos();
        k += 1;
        Ok(())
    };
    let settle = 40 * n;
    let mut o = SwitchingOptions::new((settle + n) as f64 * t, t / 400.0);
    (o.rel_tol, o.record_from) = (1e-7, settle as f64 * t);
    let run =
        b.c.switching_transient_controlled(&o, Some(&s.x0), &spec, &mut law, &mut go)
            .unwrap();
    let w = &run.waveforms;
    let j = 3; // L
    let i = &w.element_currents[j];
    // Component at ω: exact integral of the straight lines between the points.
    let mut sum = Complex::ZERO;
    for k in 1..w.times.len() {
        let (t0, t1) = (w.times[k - 1], w.times[k]);
        let h = t1 - t0;
        if h <= 0.0 {
            continue;
        }
        let e = |t: f64| Complex::new((TAU * f * t).cos(), -(TAU * f * t).sin());
        let s = -jw(f);
        let slope = (i[k] - i[k - 1]) / h;
        // ∫(i₀ + m·τ)·e^(sτ)dτ by parts.
        let part = (e(t1) * i[k] - e(t0) * i[k - 1]) / s - (e(t1) - e(t0)) * slope / (s * s);
        sum = sum + part;
    }
    let got = sum * (2.0 / (n as f64 * t) / a);
    assert_complex(got, r.outputs[0][0], 0.01, "i_L/d");
}

/// Dual active bridge with a phase shift φ (as a fraction of the period) between two full bridges of the
/// same voltage ratio 1: the mean current into the output is I = V₁·φ·(1 − 2φ)/(L·f_sw) (De
/// Doncker et al., IEEE Trans. Ind. Appl. 27(1), 1991, with d = 2φ), independent of the output voltage. So
/// v_o/φ = dI/dφ·R/(1 + jωRC) far below f_sw.
#[test]
fn dual_active_bridge_phase_to_output() {
    let (v1, l, cap, f_sw, phi) = (100.0, 20e-6, 100e-6, 100e3, 0.1);
    let i = |phi: f64| v1 * phi * (1.0 - 2.0 * phi) / (l * f_sw);
    let r = v1 / i(phi);
    let mut c = Circuit::new();
    let (p, a, b, x, o, n) = (
        c.add_node("p"),
        c.add_node("a"),
        c.add_node("b"),
        c.add_node("x"),
        c.add_node("o"),
        c.add_node("n"),
    );
    let one = Pwm::new(f_sw, 0.5);
    let two = Pwm {
        phase: phi,
        ..one.clone()
    };
    // The secondary side (rails o and n) floats, so that the ratio 1 needs no transformer.
    let r_on = 1e-3;
    c.voltage_source("V1", p, G, dc(v1))
        .switch("S1", p, a, r_on, R_OFF, one.clone())
        .switch("S2", a, G, r_on, R_OFF, one.complement())
        .switch("S3", p, b, r_on, R_OFF, one.complement())
        .switch("S4", b, G, r_on, R_OFF, one.clone())
        .inductor("L", a, x, l, 0.0)
        .switch("S5", o, x, r_on, R_OFF, two.clone())
        .switch("S6", x, n, r_on, R_OFF, two.complement())
        .switch("S7", o, b, r_on, R_OFF, two.complement())
        .switch("S8", b, n, r_on, R_OFF, two)
        .capacitor("C", o, n, cap, v1)
        .resistor("R", o, n, r);
    let s = steady(&c, 1.0 / f_sw);
    let phase = Injection::Phase {
        gates: names(&["S5", "S6", "S7", "S8"]),
        sampling: PwmSampling::Natural,
    };
    let f = [3.0, 30.0, 300.0, 1900.0];
    let out = ControlSignal::Voltage { a: o, b: n };
    let g = frequency_response(&c, &s, &phase, &[out], &f).unwrap();
    let slope = v1 * (1.0 - 4.0 * phi) / (l * f_sw);
    for (k, &f) in f.iter().enumerate() {
        let want = re(slope * r) / (Complex::ONE + jw(f) * (r * cap));
        assert_complex(g.outputs[0][k], want, 0.02, &format!("{f} Hz"));
    }
}

/// Proportional current control of a phase leg on a stiff output voltage, sampled at the start of each
/// period with a delay of one period: i[n+1] = i[n] + a/K·d[n−1] with a = K·V_in·T/L (no resistance), so
/// L(z) = a/(z·(z − 1)). Margins from |L| = a/|z − 1| = 1: ωT = 2·asin(a/2), phase margin 90° − 1.5·ωT; the phase
/// reaches −180° at ωT = π/3 with |L| = a: gain margin 1/a.
#[test]
fn loop_gain_of_a_sampled_current_loop() {
    let (v_o, a, f_sw) = (12.0, 0.25, 100e3);
    let t = 1.0 / f_sw;
    let k_p = a * L / (V_IN * t);
    let mut c = Circuit::new();
    let (i, sw, o) = (c.add_node("in"), c.add_node("sw"), c.add_node("out"));
    let pwm = Pwm::new(f_sw, v_o / V_IN);
    c.voltage_source("Vin", i, G, dc(V_IN))
        .switch("HS", i, sw, 0.0, R_OFF, pwm.clone())
        .switch("LS", sw, G, 0.0, R_OFF, pwm.complement())
        .inductor("L", sw, o, L, 0.0)
        .voltage_source("Vo", o, G, dc(v_o));
    let mut spec = ControlLoop::new(t);
    spec.inputs = vec![amp("L")];
    spec.outputs = vec![DutyOutput {
        gates: names(&["HS", "LS"]),
        initial: Some(v_o / V_IN),
    }];
    let mut law = |s: &ControlSample<'_>, d: &mut [f64]| -> Result<()> {
        d[0] = v_o / V_IN + k_p * (10.0 - s.inputs[0]);
        Ok(())
    };
    let f = log_frequencies(1e3, 0.45 * f_sw, 60).unwrap();
    let options = LoopGainOptions::new(0, 0.01, 60.0 * t);
    let opts = SwitchingOptions::new(1.0, t / 20.0);
    let l = loop_gain(&c, &spec, &mut law, &f, &options, &opts, None, &mut go).unwrap();
    assert!(l.change < 0.01, "{}", l.change);
    for (f, got) in l.f.iter().zip(&l.gain) {
        let w = TAU * f * t;
        let z = Complex::new(w.cos(), w.sin());
        let want = re(a) / (z * (z - Complex::ONE));
        assert_complex(*got, want, 2e-3, &format!("L at {f} Hz"));
    }
    let m = LoopMargins::of(&l.f, &l.gain).unwrap();
    let w = 2.0 * (0.5 * a).asin();
    assert_close(m.f_crossover.unwrap(), w / (TAU * t), 0.01, 0.0);
    assert_close(
        m.phase_margin_deg.unwrap(),
        90.0 - (1.5 * w).to_degrees(),
        0.0,
        0.5,
    );
    assert_close(m.gain_margin.unwrap(), 1.0 / a, 0.01, 0.0);
    assert_close(m.f_gain_margin.unwrap(), f_sw / 6.0, 0.01, 0.0);
}

/// Margins of L = K/(s·(1 + s·τ)²) (textbook third order): phase −180° at ω = 1/τ with |L| = Kτ/2.
#[test]
fn margins_of_a_third_order_loop() {
    let (k, tau) = (500.0, 1e-3);
    let f = log_frequencies(1.0, 1e4, 400).unwrap();
    let l: Vec<Complex> = (f.iter())
        .map(|&f| {
            let p = Complex::ONE + jw(f) * tau;
            re(k) / (jw(f) * p * p)
        })
        .collect();
    let m = LoopMargins::of(&f, &l).unwrap();
    assert_close(m.gain_margin.unwrap(), 2.0 / (k * tau), 1e-3, 0.0);
    assert_close(m.f_gain_margin.unwrap(), 1.0 / (TAU * tau), 1e-3, 0.0);
    // |L| = 1: ω(1 + ω²τ²) = K, by bisection.
    let (mut lo, mut hi) = (0.0, k);
    for _ in 0..60 {
        let w: f64 = 0.5 * (lo + hi);
        if w * (1.0 + (w * tau).powi(2)) < k {
            lo = w;
        } else {
            hi = w;
        }
    }
    assert_close(m.f_crossover.unwrap(), lo / TAU, 1e-3, 0.0);
    let phase = 0.5 * PI - 2.0 * (lo * tau).atan();
    assert_close(m.phase_margin_deg.unwrap(), phase.to_degrees(), 0.0, 0.05);
}

#[test]
fn errors() {
    let b = buck(0.01, 0.02, &Pwm::new(F_SW, D));
    let s = steady(&b.c, 1.0 / F_SW);
    let out = [volt(b.out)];
    let bad = |i: &Injection, o: &[ControlSignal], f: &[f64]| {
        let e = frequency_response(&b.c, &s, i, o, f).unwrap_err();
        assert!(matches!(e, Error::InvalidParameter(_)), "{e:?}");
        e.to_string()
    };
    let gates = duty(&["HS", "LS"], PwmSampling::Natural);
    bad(&gates, &out, &[0.0]);
    bad(&gates, &out, &[f64::NAN]);
    bad(&gates, &[], &[1e3]);
    bad(&gates, &[amp("nothing")], &[1e3]);
    bad(&gates, &[volt(NodeId(99))], &[1e3]);
    bad(&duty(&["L"], PwmSampling::Natural), &out, &[1e3]);
    bad(&duty(&[], PwmSampling::Natural), &out, &[1e3]);
    // The low side switches at the instant that moves.
    let e = bad(&duty(&["HS"], PwmSampling::Natural), &out, &[1e3]);
    assert!(e.contains("LS"), "{e}");
    let source = |element: &str| Injection::Source {
        element: element.into(),
    };
    bad(&source("R"), &out, &[1e3]);
    let same = Injection::Current { from: G, into: G };
    bad(&same, &out, &[1e3]);
    assert!(input_impedance(&b.c, &s, "R", &[1e3]).is_err());
    assert!(LoopMargins::of(&[2.0, 1.0], &[Complex::ONE; 2]).is_err());
}
