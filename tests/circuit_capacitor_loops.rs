//! Verification of capacitor loops in the adaptive transient (issue #303; `circuit::switching`
//! module docs, "Capacitor loops"): loops of capacitors alone and of capacitors with voltage
//! sources, VCVS and the virtual short of an ideal amplifier.
//!
//! Expected values are closed forms of first-order circuits (phasor solution plus the decaying
//! start transient), computed here and never by the solver.

mod common;

use std::f64::consts::PI;

use common::assert_close;
use jouleon_core::circuit::{
    periodic_steady_state, Circuit, NodeId, OpAmpModel, PeriodicMode, PeriodicOptions, Pwm,
    SwitchingOptions, Waveform,
};
use jouleon_core::Error;

const GND: NodeId = NodeId::GROUND;

fn sine(amplitude: f64, f: f64) -> Waveform {
    Waveform::Sine {
        offset: 0.0,
        amplitude,
        f,
        phase: 0.0,
    }
}

fn dc(value: f64) -> Waveform {
    Waveform::Dc { value }
}

/// Response x(t) of τ·dx/dt + x = k·τ·dV/dt to V = V̂·sin(ωt) from x(0) = x0:
/// the phasor X = V̂·k·jωτ/(1 + jωτ) gives the steady state Im(X·e^(jωt)), and the start
/// transient (x0 − Im X)·e^(−t/τ) is added.
fn high_pass(v_peak: f64, k: f64, w: f64, tau: f64, x0: f64, t: f64) -> f64 {
    let d = 1.0 + (w * tau) * (w * tau);
    // X = V̂·k·(jωτ)(1 − jωτ)/d
    let (re, im) = (
        v_peak * k * (w * tau) * (w * tau) / d,
        v_peak * k * (w * tau) / d,
    );
    re * (w * t).sin() + im * (w * t).cos() + (x0 - im) * (-t / tau).exp()
}

/// Worst deviation of probe values from `want(t)` over a run, relative to `scale`.
fn worst(times: &[f64], got: &[f64], scale: f64, want: impl Fn(f64) -> f64) -> f64 {
    times
        .iter()
        .zip(got)
        .map(|(t, g)| (g - want(*t)).abs() / scale)
        .fold(0.0, f64::max)
}

/// The reproduction of issue #303: 325 V at 50 Hz over the capacitive divider C1 = C2 = 1 µF
/// with R = 1 kΩ across C2 (loop V – C1 – C2).
///
/// Node b: (C1 + C2)·dv/dt + v/R = C1·dV/dt, so τ = R·(C1 + C2) = 2 ms, k = C1/(C1 + C2) and
/// v(0) = 0. Steady-state amplitude V̂·ωR·C1/√(1 + (ωR(C1 + C2))²) = 86.45 V (the value the
/// issue names). The source current is the current of C1, C1·d(V − v)/dt.
///
/// rel_tol 1e-7; limit 1e-6 of the amplitude for the voltage (ten times the tolerance of the
/// integration) and 1e-5 for the current, which is a derivative of the states.
#[test]
fn capacitive_divider_on_a_sine_source() {
    let (v_peak, f, c1, c2, r) = (325.0, 50.0, 1e-6, 1e-6, 1e3);
    let w = 2.0 * PI * f;
    let (tau, k) = (r * (c1 + c2), c1 / (c1 + c2));
    let mut c = Circuit::new();
    let (a, b) = (c.add_node("a"), c.add_node("b"));
    c.voltage_source("V", a, GND, sine(v_peak, f))
        .capacitor("C1", a, b, c1, 0.0)
        .capacitor("C2", b, GND, c2, 0.0)
        .resistor("R", b, GND, r);
    let opts = SwitchingOptions {
        rel_tol: 1e-7,
        ..SwitchingOptions::new(0.1, 1.0 / (128.0 * f))
    };
    let res = c.switching_transient(&opts, None).unwrap();
    let amplitude = v_peak * w * r * c1 / (1.0 + (w * tau) * (w * tau)).sqrt();
    assert_close(amplitude, 86.45, 1e-4, 0.0);
    let v = res.voltage(b);
    let e_v = worst(&res.times, &v, amplitude, |t| {
        high_pass(v_peak, k, w, tau, 0.0, t)
    });
    assert!(e_v < 1e-6, "voltage error {e_v}");
    // i(V) = −C1·d(V − v_b)/dt, with dv_b/dt = (k·τ·dV/dt − v_b)/τ from the node equation.
    let i = res.current(&c, "V").unwrap();
    let i_peak = c1 * w * v_peak;
    let e_i = worst(&res.times, i, i_peak, |t| {
        let dv = v_peak * w * (w * t).cos();
        let dvb = (k * tau * dv - high_pass(v_peak, k, w, tau, 0.0, t)) / tau;
        -c1 * (dv - dvb)
    });
    assert!(e_i < 1e-5, "current error {e_i}");
}

/// A DC source switched onto the divider with empty capacitors: the start state violates the
/// loop law (0 V + 0 V ≠ 10 V), so the charges redistribute at t = 0. The same charge flows
/// through both capacitors: v_b(0+) = V·C1/(C1 + C2) = 2.5 V (C1 = 1 µF, C2 = 3 µF). Then C2
/// discharges through R while C1 charges: v_b(t) = 2.5 V·e^(−t/τ), τ = R·(C1 + C2) = 4 ms.
///
/// The start value is exact up to the length of the redistribution step (1e-9·h_max against
/// τ): limit 1e-9. The decay with h ≤ τ/200: the trapezoidal rule is within
/// (t/τ)·e^(−t/τ)·(h/τ)²/12 ≤ 0.368/(12·200²) = 7.7e-7 of the start value; limit 1e-6.
#[test]
fn dc_source_on_empty_divider_redistributes_the_charge() {
    let (v, c1, c2, r) = (10.0, 1e-6, 3e-6, 1e3);
    let tau = r * (c1 + c2);
    let mut c = Circuit::new();
    let (a, b) = (c.add_node("a"), c.add_node("b"));
    c.voltage_source("V", a, GND, dc(v))
        .capacitor("C1", a, b, c1, 0.0)
        .capacitor("C2", b, GND, c2, 0.0)
        .resistor("R", b, GND, r);
    let opts = SwitchingOptions {
        rel_tol: 1e-7,
        ..SwitchingOptions::new(5.0 * tau, tau / 200.0)
    };
    let res = c.switching_transient(&opts, None).unwrap();
    let vb = res.voltage(b);
    assert_close(vb[0], 2.5, 1e-9, 0.0);
    let e = worst(&res.times, &vb, 2.5, |t| 2.5 * (-t / tau).exp());
    assert!(e < 1e-6, "error {e}");
    // Both capacitor voltages add up to the source at every time.
    let (k1, k2) = (0, 1);
    assert_eq!(res.state_elements.len(), 2);
    assert_close(res.final_state[k1] + res.final_state[k2], v, 1e-12, 0.0);
}

/// A loop of capacitors alone: C1 = 2 µF (6 V) in parallel with C2 = 1 µF (0 V), discharged by
/// R = 1 kΩ. The charge 12 µC spreads over 3 µF at t = 0: 4 V; then v(t) = 4 V·e^(−t/τ),
/// τ = R·(C1 + C2) = 3 ms. With both at 6 V nothing jumps: v(t) = 6 V·e^(−t/τ).
/// Limits as in [`dc_source_on_empty_divider_redistributes_the_charge`] (h ≤ τ/200).
#[test]
fn parallel_capacitors_share_their_charge() {
    let (c1, c2, r) = (2e-6, 1e-6, 1e3);
    let tau = r * (c1 + c2);
    for (v2, start) in [(0.0, 4.0), (6.0, 6.0)] {
        let mut c = Circuit::new();
        let a = c.add_node("a");
        c.capacitor("C1", a, GND, c1, 6.0)
            .capacitor("C2", a, GND, c2, v2)
            .resistor("R", a, GND, r);
        let opts = SwitchingOptions {
            rel_tol: 1e-7,
            ..SwitchingOptions::new(3.0 * tau, tau / 200.0)
        };
        let res = c.switching_transient(&opts, None).unwrap();
        let v = res.voltage(a);
        assert_close(v[0], start, 1e-9, 0.0);
        let e = worst(&res.times, &v, start, |t| start * (-t / tau).exp());
        assert!(e < 1e-6, "v2 = {v2}: error {e}");
    }
}

/// Differentiator with an ideal amplifier (loop source – C – virtual short):
/// v_out = −R·C·dV/dt = −R·C·ω·V̂·cos(ωt), here 1 V·2π·1 kHz·10 kΩ·10 nF = 0.6283 V peak. The
/// capacitor voltage is the source voltage, so there is no start transient.
/// rel_tol 1e-7, limit 1e-5 of the peak (the output is a derivative of the state).
#[test]
fn ideal_differentiator() {
    let (f, r, cap) = (1e3, 10e3, 10e-9);
    let w = 2.0 * PI * f;
    let mut c = Circuit::new();
    let (vin, n, out) = (c.add_node("in"), c.add_node("n"), c.add_node("out"));
    c.voltage_source("V", vin, GND, sine(1.0, f))
        .capacitor("C", vin, n, cap, 0.0)
        .resistor("R", n, out, r)
        .op_amp("U", out, GND, [GND, n]);
    let opts = SwitchingOptions {
        rel_tol: 1e-7,
        ..SwitchingOptions::new(3.0 / f, 1.0 / (200.0 * f))
    };
    let res = c.switching_transient(&opts, None).unwrap();
    let peak = r * cap * w;
    let e = worst(&res.times, &res.voltage(out), peak, |t| {
        -peak * (w * t).cos()
    });
    assert!(e < 1e-5, "error {e}");
}

/// Charge amplifier with an ideal amplifier: C1 from the source to the virtual ground, C_f ∥ R_f
/// as feedback. C_f·dv_out/dt + v_out/R_f = −C1·dV/dt: gain −C1/C_f above the corner
/// 1/(2π·R_f·C_f). C1 = 10 nF, C_f = 1 nF, R_f = 1 MΩ (τ = 1 ms), 0.1 V at 1 kHz.
///
/// Sine from v_out(0) = 0: `high_pass` with k = −C1/C_f. DC source of 0.1 V switched on with
/// empty capacitors: the charge C1·V goes through C_f at once, v_out(0+) = −1 V, then C_f
/// discharges through R_f, v_out = −1 V·e^(−t/τ).
/// rel_tol 1e-7 and h ≤ τ/200 (trapezoidal bound 7.7e-7 as above); limit 1e-6 of 1 V.
#[test]
fn ideal_charge_amplifier() {
    let (c1, cf, rf, v_peak, f) = (10e-9, 1e-9, 1e6, 0.1, 1e3);
    let (w, tau, k) = (2.0 * PI * f, rf * cf, -c1 / cf);
    let run = |source: Waveform| {
        let mut c = Circuit::new();
        let (vin, n, out) = (c.add_node("in"), c.add_node("n"), c.add_node("out"));
        c.voltage_source("V", vin, GND, source)
            .capacitor("C1", vin, n, c1, 0.0)
            .capacitor("CF", n, out, cf, 0.0)
            .resistor("RF", n, out, rf)
            .op_amp("U", out, GND, [GND, n]);
        let opts = SwitchingOptions {
            rel_tol: 1e-7,
            ..SwitchingOptions::new(5.0 * tau, tau / 200.0)
        };
        let res = c.switching_transient(&opts, None).unwrap();
        (res.times.clone(), res.voltage(out))
    };
    let (t, v) = run(sine(v_peak, f));
    let e = worst(&t, &v, 1.0, |t| high_pass(v_peak, k, w, tau, 0.0, t));
    assert!(e < 1e-6, "sine: error {e}");
    let (t, v) = run(dc(v_peak));
    assert_close(v[0], -1.0, 1e-9, 0.0);
    let e = worst(&t, &v, 1.0, |t| -(-t / tau).exp());
    assert!(e < 1e-6, "step: error {e}");
}

/// A capacitor directly at a voltage-defined output: an ideal follower, a VCVS of gain 2 and
/// the single-pole amplifier without output resistance, each with C = 100 nF at its output
/// and a 1 kHz sine of 1 V at the input.
///
/// Follower and VCVS: v_out = gain·V, and the output delivers the capacitor current
/// C·gain·dV/dt (branch current a → b through the element: minus that).
/// Single-pole follower (A_OL = 1e5, GBW = 1 MHz): the capacitor does not load the internal
/// node, so v_out is the unloaded closed loop: τ_c·dv/dt + v = G·V with
/// G = A/(1 + A) and τ_c = 1/(2π·GBW·(1 + 1/A)); from v(0) = 0 this is the low-pass response
/// G·V̂·(sin(ωt) − ωτ_c·cos(ωt) + ωτ_c·e^(−t/τ_c))/(1 + (ωτ_c)²).
/// rel_tol 1e-7; limits 1e-6 (voltages) and 1e-5 (currents) of the peak.
#[test]
fn capacitor_at_a_voltage_defined_output() {
    let (f, cap) = (1e3, 100e-9);
    let w = 2.0 * PI * f;
    let opts = |h: f64| SwitchingOptions {
        rel_tol: 1e-7,
        ..SwitchingOptions::new(2.0 / f, h)
    };
    for (name, gain) in [("U", 1.0), ("E", 2.0)] {
        let mut c = Circuit::new();
        let (vin, out) = (c.add_node("in"), c.add_node("out"));
        c.voltage_source("V", vin, GND, sine(1.0, f))
            .resistor("RS", vin, GND, 1e3)
            .capacitor("C", out, GND, cap, 0.0);
        if name == "U" {
            c.op_amp(name, out, GND, [vin, out]);
        } else {
            c.vcvs(name, out, GND, [vin, GND], gain);
        }
        let res = c
            .switching_transient(&opts(1.0 / (200.0 * f)), None)
            .unwrap();
        let e_v = worst(&res.times, &res.voltage(out), gain, |t| {
            gain * (w * t).sin()
        });
        assert!(e_v < 1e-6, "{name}: voltage error {e_v}");
        let i_peak = cap * gain * w;
        let e_i = worst(&res.times, res.current(&c, name).unwrap(), i_peak, |t| {
            -i_peak * (w * t).cos()
        });
        assert!(e_i < 1e-5, "{name}: current error {e_i}");
    }
    let (a_ol, gbw) = (1e5, 1e6);
    let mut c = Circuit::new();
    let (vin, out) = (c.add_node("in"), c.add_node("out"));
    c.voltage_source("V", vin, GND, sine(1.0, f))
        .resistor("RS", vin, GND, 1e3)
        .capacitor("C", out, GND, cap, 0.0);
    let model = OpAmpModel {
        a_ol,
        gbw,
        r_out: 0.0,
    };
    c.op_amp_single_pole("U", out, GND, [vin, out], &model)
        .unwrap();
    let (g, tau_c) = (
        a_ol / (1.0 + a_ol),
        1.0 / (2.0 * PI * gbw * (1.0 + 1.0 / a_ol)),
    );
    let res = c.switching_transient(&opts(tau_c), None).unwrap();
    let x = w * tau_c;
    let e = worst(&res.times, &res.voltage(out), 1.0, |t| {
        g * ((w * t).sin() - x * (w * t).cos() + x * (-t / tau_c).exp()) / (1.0 + x * x)
    });
    assert!(e < 1e-6, "single pole: error {e}");
}

/// A source jump during the run: the divider C1 = 1 µF, C2 = 3 µF, R = 1 kΩ on a step of 10 V
/// at 1 ms and on a 10 V pulse train (period 20 ms, width 8 ms).
///
/// Every jump ΔV of the source moves the node by ΔV·C1/(C1 + C2) = ±2.5 V at once (the same
/// charge flows through both capacitors); between the jumps the node decays with
/// τ = R·(C1 + C2) = 4 ms. So v_b(t) = Σ_jumps ±2.5 V·e^(−(t − t_jump)/τ) over the jumps up to
/// t. Both limits of a jump are recorded at the same time; the comparison takes the left
/// limit for the first and the right limit for the second point.
///
/// h ≤ τ/200: limit 1e-6 of 2.5 V per decay as in
/// [`dc_source_on_empty_divider_redistributes_the_charge`], here 4e-6 for up to four jumps.
#[test]
fn source_jumps_redistribute_the_charge_during_the_run() {
    let (c1, c2, r) = (1e-6, 3e-6, 1e3);
    let tau = r * (c1 + c2);
    let cases = [
        (
            Waveform::Step {
                v0: 0.0,
                v1: 10.0,
                t0: 1e-3,
            },
            vec![(1e-3, 2.5)],
        ),
        (
            Waveform::Pulse {
                v_low: 0.0,
                v_high: 10.0,
                delay: 2e-3,
                width: 8e-3,
                period: 20e-3,
            },
            vec![(2e-3, 2.5), (10e-3, -2.5), (22e-3, 2.5), (30e-3, -2.5)],
        ),
    ];
    for (source, jumps) in cases {
        let mut c = Circuit::new();
        let (a, b) = (c.add_node("a"), c.add_node("b"));
        c.voltage_source("V", a, GND, source)
            .capacitor("C1", a, b, c1, 0.0)
            .capacitor("C2", b, GND, c2, 0.0)
            .resistor("R", b, GND, r);
        let opts = SwitchingOptions {
            rel_tol: 1e-7,
            ..SwitchingOptions::new(40e-3, tau / 200.0)
        };
        let res = c.switching_transient(&opts, None).unwrap();
        let vb = res.voltage(b);
        let mut doubled = 0;
        for (k, &t) in res.times.iter().enumerate() {
            // Second point at the same time: the right limit, which includes the jump at t.
            let right = k > 0 && res.times[k - 1] == t;
            doubled += usize::from(right);
            let want: f64 = jumps
                .iter()
                .filter(|(tj, _)| *tj < t || (*tj == t && right))
                .map(|(tj, dv)| dv * (-(t - tj) / tau).exp())
                .sum();
            assert_close(vb[k], want, 0.0, 4e-6 * 2.5);
        }
        assert_eq!(doubled, jumps.len());
        // The source current is finite at every recorded point: C1·d(V − v_b)/dt = C1·v_b/τ.
        let i = res.current(&c, "V").unwrap();
        for (i_k, vb_k) in i.iter().zip(&vb) {
            assert_close(*i_k, -c1 * vb_k / tau, 1e-5, 1e-11);
        }
    }
}

/// The divider of the issue with a third capacitor C3 across the source (two loops: V – C3
/// and V – C1 – C2; with C1 – C2 – C3 a loop of capacitors alone, as in the table of the
/// issue). C3 does not change v_b; it adds its own current C3·dV/dt to the source.
///
/// Limits as in `capacitive_divider_on_a_sine_source`.
#[test]
fn capacitor_across_the_source_adds_a_second_loop() {
    let (v_peak, f, c1, c2, c3, r) = (325.0, 50.0, 1e-6, 1e-6, 0.47e-6, 1e3);
    let w = 2.0 * PI * f;
    let (tau, k) = (r * (c1 + c2), c1 / (c1 + c2));
    let mut c = Circuit::new();
    let (a, b) = (c.add_node("a"), c.add_node("b"));
    c.voltage_source("V", a, GND, sine(v_peak, f))
        .capacitor("C1", a, b, c1, 0.0)
        .capacitor("C2", b, GND, c2, 0.0)
        .capacitor("C3", a, GND, c3, 0.0)
        .resistor("R", b, GND, r);
    let opts = SwitchingOptions {
        rel_tol: 1e-7,
        ..SwitchingOptions::new(0.1, 1.0 / (128.0 * f))
    };
    let res = c.switching_transient(&opts, None).unwrap();
    let amplitude = v_peak * w * r * c1 / (1.0 + (w * tau) * (w * tau)).sqrt();
    let v = res.voltage(b);
    let e_v = worst(&res.times, &v, amplitude, |t| {
        high_pass(v_peak, k, w, tau, 0.0, t)
    });
    assert!(e_v < 1e-6, "voltage error {e_v}");
    let i = res.current(&c, "V").unwrap();
    let i_peak = (c1 + c3) * w * v_peak;
    let e_i = worst(&res.times, i, i_peak, |t| {
        let dv = v_peak * w * (w * t).cos();
        let dvb = (k * tau * dv - high_pass(v_peak, k, w, tau, 0.0, t)) / tau;
        -c1 * (dv - dvb) - c3 * dv
    });
    assert!(e_i < 1e-5, "current error {e_i}");
    let i3 = res.current(&c, "C3").unwrap();
    let e_3 = worst(&res.times, i3, c3 * w * v_peak, |t| {
        c3 * v_peak * w * (w * t).cos()
    });
    assert!(e_3 < 1e-9, "C3 current error {e_3}");
}

/// A piecewise-linear source on the divider: a ramp of slope s = 10 V / 4 ms, then constant.
/// Node b: τ·dv/dt + v = R·C1·dV/dt, so v = s·R·C1·(1 − e^(−t/τ)) during the ramp and a decay
/// with τ = R·(C1 + C2) = 4 ms after it. The source current −C1·d(V − v)/dt jumps at the
/// kink; a recorded point carries the right-hand derivative of the source.
///
/// The kink is not a breakpoint, so one step crosses it with a kink in v_b; the error control
/// (rel_tol 1e-7) keeps that step short. Limit 1e-6 of s·R·C1 = 2.5 V for the voltage, and
/// 1e-5 of the ramp current C1·s for the current outside the step that crosses the kink.
#[test]
fn pwl_ramp_on_the_divider() {
    let (v_end, t_r, c1, c2, r) = (10.0, 4e-3, 1e-6, 3e-6, 1e3);
    let (s, tau) = (v_end / t_r, r * (c1 + c2));
    let mut c = Circuit::new();
    let (a, b) = (c.add_node("a"), c.add_node("b"));
    let ramp = Waveform::Pwl {
        points: vec![(0.0, 0.0), (t_r, v_end)],
    };
    c.voltage_source("V", a, GND, ramp)
        .capacitor("C1", a, b, c1, 0.0)
        .capacitor("C2", b, GND, c2, 0.0)
        .resistor("R", b, GND, r);
    let opts = SwitchingOptions {
        rel_tol: 1e-7,
        ..SwitchingOptions::new(20e-3, tau / 200.0)
    };
    let res = c.switching_transient(&opts, None).unwrap();
    let v_scale = s * r * c1;
    let v_ramp_end = v_scale * (1.0 - (-t_r / tau).exp());
    let want_v = |t: f64| {
        if t < t_r {
            v_scale * (1.0 - (-t / tau).exp())
        } else {
            v_ramp_end * (-(t - t_r) / tau).exp()
        }
    };
    let vb = res.voltage(b);
    let e_v = worst(&res.times, &vb, v_scale, want_v);
    assert!(e_v < 1e-6, "voltage error {e_v}");
    let i = res.current(&c, "V").unwrap();
    for (k, &t) in res.times.iter().enumerate() {
        let dv = if t < t_r { s } else { 0.0 };
        // dv_b/dt from the node equation with the exact v_b.
        let dvb = (r * c1 * dv - want_v(t)) / tau;
        assert_close(i[k], -c1 * (dv - dvb), 0.0, 1e-5 * c1 * s);
    }
}

/// A diode branch elsewhere in the circuit (row "extra diode" of the issue): the source also
/// feeds R2 = 100 Ω through a diode (V_F0 = 0.7 V, r_on = 0.1 Ω, r_off = 1 GΩ). The diode
/// switches twice per period, and each event solves the consistent system with the loop. An
/// ideal source decouples the branches: v_b is the divider response, and the diode current is
/// (V − V_F0)/(R2 + r_on) while V > V_F0, else the leakage V/(R2 + r_off).
///
/// A circuit with a diode keeps the trapezoidal rule on every step, whose global error goes
/// with rel_tol^(2/3) (module docs, "Step control"; measured here 5.3e-6, 1.3e-6 of the
/// amplitude for rel_tol 1e-7, 1e-8). rel_tol 1e-9 for the same limit as without the diode,
/// 1e-6 of the amplitude. Diode current: the hysteresis band of the switching instant is
/// abs_tol over r_on = 1e-8 A wide (on-state current down to −abs_tol, off-state voltage up to
/// V_F0 + abs_tol); limit 1e-7 A at every point.
#[test]
fn diode_branch_elsewhere_in_the_circuit() {
    let (v_peak, f, c1, c2, r) = (325.0, 50.0, 1e-6, 1e-6, 1e3);
    let (r2, r_on, r_off, v_f0) = (100.0, 0.1, 1e9, 0.7);
    let w = 2.0 * PI * f;
    let (tau, k) = (r * (c1 + c2), c1 / (c1 + c2));
    let mut c = Circuit::new();
    let (a, b, d) = (c.add_node("a"), c.add_node("b"), c.add_node("d"));
    c.voltage_source("V", a, GND, sine(v_peak, f))
        .capacitor("C1", a, b, c1, 0.0)
        .capacitor("C2", b, GND, c2, 0.0)
        .resistor("R", b, GND, r)
        .diode("D", a, d, r_on, r_off, v_f0)
        .resistor("R2", d, GND, r2);
    let opts = SwitchingOptions {
        rel_tol: 1e-9,
        ..SwitchingOptions::new(60e-3, 1.0 / (128.0 * f))
    };
    let res = c.switching_transient(&opts, None).unwrap();
    // Three periods: on in each positive half wave, off in each negative one.
    assert!(res.events.len() >= 5, "{} events", res.events.len());
    let amplitude = v_peak * w * r * c1 / (1.0 + (w * tau) * (w * tau)).sqrt();
    let v = res.voltage(b);
    let e_v = worst(&res.times, &v, amplitude, |t| {
        high_pass(v_peak, k, w, tau, 0.0, t)
    });
    assert!(e_v < 1e-6, "voltage error {e_v}");
    let i_d = res.current(&c, "D").unwrap();
    for (k, &t) in res.times.iter().enumerate() {
        let v_s = v_peak * (w * t).sin();
        let on = (v_s - v_f0) / (r2 + r_on);
        let off = v_s / (r2 + r_off);
        // Either state is right within the hysteresis band of the switching instant.
        let err = (i_d[k] - on.max(off)).abs().min((i_d[k] - off).abs());
        assert!(err < 1e-7, "t = {t}: i_D = {}, on {on}, off {off}", i_d[k]);
    }
}

/// An ideal switch (r_on = 0) that connects a capacitor straight to a voltage source is a
/// short with an unbounded current, not a capacitor loop: the on-state stays an error.
#[test]
fn ideal_switch_onto_a_capacitor_is_still_singular() {
    let mut c = Circuit::new();
    let (a, b) = (c.add_node("a"), c.add_node("b"));
    c.voltage_source("V", a, GND, dc(10.0))
        .switch("S", a, b, 0.0, 1e9, Pwm::new(1e3, 0.5))
        .capacitor("C", b, GND, 1e-6, 0.0)
        .resistor("R", b, GND, 1e3);
    let res = c.switching_transient(&SwitchingOptions::new(2e-3, 1e-5), None);
    assert!(matches!(res, Err(Error::SingularMatrix)), "{res:?}");
}

/// Periodic steady state of the issue's divider by Newton shooting. The two capacitor
/// voltages are not independent (v_C1 + v_C2 = V), so the period map has rank one; the start
/// state that comes back satisfies the loop law. Expected: the phasor solution without the
/// start transient, v_b(0) = V̂·k·ωτ/(1 + (ωτ)²) and v_C1(0) = −v_b(0) (V(0) = 0).
///
/// Shooting ss_tol 1e-9, rel_tol 1e-7; limit 1e-6 of the amplitude, as for the transient.
#[test]
fn periodic_steady_state_of_the_divider() {
    let (v_peak, f, c1, c2, r) = (325.0, 50.0, 1e-6, 1e-6, 1e3);
    let w = 2.0 * PI * f;
    let (tau, k) = (r * (c1 + c2), c1 / (c1 + c2));
    let mut c = Circuit::new();
    let (a, b) = (c.add_node("a"), c.add_node("b"));
    c.voltage_source("V", a, GND, sine(v_peak, f))
        .capacitor("C1", a, b, c1, 0.0)
        .capacitor("C2", b, GND, c2, 0.0)
        .resistor("R", b, GND, r);
    let opts = PeriodicOptions {
        rel_tol: 1e-7,
        ..PeriodicOptions::new(PeriodicMode::Shooting, 1.0 / (128.0 * f))
    };
    let sol = periodic_steady_state(&c, 1.0 / f, None, &opts).unwrap();
    let amplitude = v_peak * w * r * c1 / (1.0 + (w * tau) * (w * tau)).sqrt();
    let vb0 = v_peak * k * (w * tau) / (1.0 + (w * tau) * (w * tau));
    // State order: the capacitors in element order (C1, C2).
    assert_close(sol.x0[0], -vb0, 0.0, 1e-6 * amplitude);
    assert_close(sol.x0[1], vb0, 0.0, 1e-6 * amplitude);
    let v = sol.waveforms.voltage(b);
    // Steady state: the response with the start value of the phasor solution (no transient).
    let e_v = worst(&sol.waveforms.times, &v, amplitude, |t| {
        high_pass(v_peak, k, w, tau, vb0, t)
    });
    assert!(e_v < 1e-6, "voltage error {e_v}");
}

/// Phasor response of τ·dx/dt + x = k·τ·dV/dt to V = V̂·sin(ωt + φ) from x(0) = x0:
/// X = V̂·k·jωτ/(1 + jωτ), x(t) = Im(X·e^(j(ωt + φ))) + (x0 − Im(X·e^(jφ)))·e^(−t/τ).
fn high_pass_phase(v_peak: f64, k: f64, w: f64, tau: f64, phi: f64, x0: f64, t: f64) -> f64 {
    let d = 1.0 + (w * tau) * (w * tau);
    let (re, im) = (
        v_peak * k * (w * tau) * (w * tau) / d,
        v_peak * k * (w * tau) / d,
    );
    let steady = |a: f64| re * a.sin() + im * a.cos();
    steady(w * t + phi) + (x0 - steady(phi)) * (-t / tau).exp()
}

/// A sine source that does not start at zero on empty capacitors: V(0) = V̂·sin φ violates the
/// loop law, the charges redistribute at t = 0 to v_b(0+) = k·V(0), and the run continues
/// with the phasor solution from that value. φ = 0.7 rad, otherwise the divider of the issue.
///
/// Limits as in `capacitive_divider_on_a_sine_source`; the start value to 1e-9 (the
/// redistribution leaves (1e-9·h_max/τ)², far below).
#[test]
fn sine_with_a_phase_redistributes_at_the_start() {
    let (v_peak, f, phi, c1, c2, r) = (325.0, 50.0, 0.7, 1e-6, 1e-6, 1e3);
    let w = 2.0 * PI * f;
    let (tau, k) = (r * (c1 + c2), c1 / (c1 + c2));
    let mut c = Circuit::new();
    let (a, b) = (c.add_node("a"), c.add_node("b"));
    let source = Waveform::Sine {
        offset: 0.0,
        amplitude: v_peak,
        f,
        phase: phi,
    };
    c.voltage_source("V", a, GND, source)
        .capacitor("C1", a, b, c1, 0.0)
        .capacitor("C2", b, GND, c2, 0.0)
        .resistor("R", b, GND, r);
    let opts = SwitchingOptions {
        rel_tol: 1e-7,
        ..SwitchingOptions::new(0.1, 1.0 / (128.0 * f))
    };
    let res = c.switching_transient(&opts, None).unwrap();
    assert!(res.start_redistributed);
    let v0 = k * v_peak * phi.sin();
    let v = res.voltage(b);
    assert_close(v[0], v0, 1e-9, 0.0);
    let amplitude = v_peak * w * r * c1 / (1.0 + (w * tau) * (w * tau)).sqrt();
    let e_v = worst(&res.times, &v, amplitude, |t| {
        high_pass_phase(v_peak, k, w, tau, phi, v0, t)
    });
    assert!(e_v < 1e-6, "voltage error {e_v}");
    // A consistent start is left alone.
    let mut c = Circuit::new();
    let (a, b) = (c.add_node("a"), c.add_node("b"));
    c.voltage_source("V", a, GND, sine(v_peak, f))
        .capacitor("C1", a, b, c1, 0.0)
        .capacitor("C2", b, GND, c2, 0.0)
        .resistor("R", b, GND, r);
    assert!(
        !c.switching_transient(&opts, None)
            .unwrap()
            .start_redistributed
    );
}

/// The redistributed start value does not depend on the step limit. DC 10 V on the empty
/// divider C1 = 1 µF, C2 = 3 µF with R = 1 Ω across C2: τ = R·(C1 + C2) = 4 µs, and
/// v_b(0+) = 2.5 V whatever h_max is. A single backward-Euler step of the length
/// h = 1e-9·h_max would give 2.5 V/(1 + h/τ), 2.5e-4 low at h_max = 1 s; the extrapolation to
/// h = 0 leaves (h/τ)² = 6e-8 there and 6e-14 at h_max = 1 ms.
#[test]
fn redistribution_does_not_depend_on_the_step_limit() {
    for (h_max, limit) in [(1e-6, 1e-12), (1e-3, 1e-12), (1.0, 1e-6)] {
        let mut c = Circuit::new();
        let (a, b) = (c.add_node("a"), c.add_node("b"));
        c.voltage_source("V", a, GND, dc(10.0))
            .capacitor("C1", a, b, 1e-6, 0.0)
            .capacitor("C2", b, GND, 3e-6, 0.0)
            .resistor("R", b, GND, 1.0);
        let res = c
            .switching_transient(&SwitchingOptions::new(1e-6, h_max), None)
            .unwrap();
        assert_close(res.voltage(b)[0], 2.5, limit, 0.0);
    }
}

/// A pulse of the full period (`width == period`) is a single step at its `delay`:
/// v_b = 0 before 0.3 ms, then 2.5 V·e^(−(t − 0.3 ms)/τ) with τ = 4 ms. The jump is a
/// breakpoint with both limits recorded.
///
/// Limit 4e-6 of 2.5 V as in `source_jumps_redistribute_the_charge_during_the_run`.
#[test]
fn full_width_pulse_jumps_once_at_its_delay() {
    let (c1, c2, r, t0) = (1e-6, 3e-6, 1e3, 0.3e-3);
    let tau = r * (c1 + c2);
    let mut c = Circuit::new();
    let (a, b) = (c.add_node("a"), c.add_node("b"));
    let pulse = Waveform::Pulse {
        v_low: 0.0,
        v_high: 10.0,
        delay: t0,
        width: 1e-3,
        period: 1e-3,
    };
    c.voltage_source("V", a, GND, pulse)
        .capacitor("C1", a, b, c1, 0.0)
        .capacitor("C2", b, GND, c2, 0.0)
        .resistor("R", b, GND, r);
    let opts = SwitchingOptions {
        rel_tol: 1e-7,
        ..SwitchingOptions::new(5e-3, tau / 200.0)
    };
    let res = c.switching_transient(&opts, None).unwrap();
    let vb = res.voltage(b);
    let mut doubled = 0;
    for (k, &t) in res.times.iter().enumerate() {
        let right = k > 0 && res.times[k - 1] == t;
        doubled += usize::from(right);
        let want = if t > t0 || (t == t0 && right) {
            2.5 * (-(t - t0) / tau).exp()
        } else {
            0.0
        };
        assert_close(vb[k], want, 0.0, 4e-6 * 2.5);
    }
    assert_eq!(doubled, 1);
}

/// A gate edge that coincides with a jump of a loop source up to rounding. Pulse 0 … 10 V at
/// 3 kHz (50 %) on the divider C1 = 1 µF, C2 = 3 µF, R = 1 kΩ; a switch (r_on = 1 Ω,
/// r_off = 1 GΩ) with 1 kHz, 50 % connects R2 = 500 Ω across C2. Every gate edge k·0.5 ms is
/// also a pulse edge, and the two times differ by rounding (k·T_g/2 against m·T_p/2), so the
/// gate edge must be taken with the jump.
///
/// Expected: v_b jumps by ±10 V·C1/(C1 + C2) = ±2.5 V at every pulse edge (rising at the
/// even multiples of 1/6 ms, starting at t = 0) and decays between them with
/// τ = (C1 + C2)/(1/R + 1/(R2 + r_s)), r_s = r_on in the first half of each millisecond
/// (τ = 1.3351 ms) and r_off in the second (τ = 4.000 ms). The exponentials are chained here.
///
/// rel_tol 1e-7 with the trapezoidal rule (switched circuit), h ≤ τ/200: limit 1e-5 of the
/// jump.
#[test]
fn gate_edge_next_to_a_loop_source_jump_is_not_lost() {
    let (c1, c2, r, r2, r_on, r_off) = (1e-6, 3e-6, 1e3, 500.0, 1.0, 1e9);
    let t_p = 1.0 / 3e3;
    let gate = Pwm::new(1e3, 0.5);
    let mut c = Circuit::new();
    let (a, b, x) = (c.add_node("a"), c.add_node("b"), c.add_node("x"));
    let pulse = Waveform::Pulse {
        v_low: 0.0,
        v_high: 10.0,
        delay: 0.0,
        width: 0.5 * t_p,
        period: t_p,
    };
    c.voltage_source("V", a, GND, pulse)
        .capacitor("C1", a, b, c1, 0.0)
        .capacitor("C2", b, GND, c2, 0.0)
        .resistor("R", b, GND, r)
        .switch("S", b, x, r_on, r_off, gate.clone())
        .resistor("R2", x, GND, r2);
    let s = c.elements.iter().position(|e| e.name == "S").unwrap();
    let opts = SwitchingOptions {
        rel_tol: 1e-7,
        ..SwitchingOptions::new(4e-3, t_p / 50.0)
    };
    let res = c.switching_transient(&opts, None).unwrap();
    // The switch follows its gate in every half period.
    for m in 0..8 {
        let t = (m as f64 + 0.5) * 0.5e-3;
        let k = res.times.partition_point(|&u| u <= t);
        assert_eq!(res.on_states[s][k], m % 2 == 0, "t = {t}");
    }
    // v_b just after the pulse edge m (at m/6 ms), by chaining the decays.
    let tau = |on: bool| (c1 + c2) / (1.0 / r + 1.0 / (r2 + if on { r_on } else { r_off }));
    let seg = 0.5 * t_p;
    let v_after = |m: usize| {
        (1..=m).fold(2.5, |v: f64, j| {
            // Segment j − 1 … j lies in the half millisecond (j − 1)/3 (three segments each).
            let on = ((j - 1) / 3) % 2 == 0;
            v * (-seg / tau(on)).exp() + if j % 2 == 0 { 2.5 } else { -2.5 }
        })
    };
    let vb = res.voltage(b);
    for m in [4, 7, 10, 13, 17, 23] {
        // 0.4 of a segment after the edge m; the segment m … m + 1 lies in the half
        // millisecond m/3.
        let on = (m / 3) % 2 == 0;
        let t = (m as f64 + 0.4) * seg;
        let want = v_after(m) * (-0.4 * seg / tau(on)).exp();
        assert_close(res.interpolate(&vb, t), want, 0.0, 1e-5 * 2.5);
    }
}

/// Overlapping loops without any resistor: a source on node a and the capacitances C_ab,
/// C_ac, C_bc, C_b0, C_c0 (the partial capacitances of three conductors over ground; loops
/// V – C_ab – C_b0, V – C_ac – C_c0 and C_ab – C_bc – C_ac). The nodes b and c only touch
/// capacitors, so their charge is conserved and they follow the source without delay:
///   (C_ab + C_b0 + C_bc)·v_b − C_bc·v_c = C_ab·V,
///   −C_bc·v_b + (C_ac + C_c0 + C_bc)·v_c = C_ac·V,
/// solved by Cramer's rule: v_b = α_b·V, v_c = α_c·V. With empty capacitors and
/// V(0) = V̂·sin 0.7 ≠ 0 the start is a redistribution to the same ratios. The source current
/// is −(C_ab·(1 − α_b) + C_ac·(1 − α_c))·dV/dt.
///
/// The ratios are algebraic: limit 1e-9 of V̂ for the voltages (rounding of the loop rows),
/// 1e-9 of the peak current.
#[test]
fn overlapping_loops_of_a_capacitance_matrix() {
    let (v_peak, f, phi) = (10.0, 1e3, 0.7);
    let (c_ab, c_ac, c_bc, c_b0, c_c0) = (2e-12, 0.5e-12, 3e-12, 10e-12, 4e-12);
    let w = 2.0 * PI * f;
    let (m_bb, m_cc) = (c_ab + c_b0 + c_bc, c_ac + c_c0 + c_bc);
    let det = m_bb * m_cc - c_bc * c_bc;
    let alpha_b = (c_ab * m_cc + c_bc * c_ac) / det;
    let alpha_c = (m_bb * c_ac + c_bc * c_ab) / det;
    let mut c = Circuit::new();
    let (a, b, n_c) = (c.add_node("a"), c.add_node("b"), c.add_node("c"));
    let source = Waveform::Sine {
        offset: 0.0,
        amplitude: v_peak,
        f,
        phase: phi,
    };
    c.voltage_source("V", a, GND, source)
        .capacitor("Cab", a, b, c_ab, 0.0)
        .capacitor("Cac", a, n_c, c_ac, 0.0)
        .capacitor("Cbc", b, n_c, c_bc, 0.0)
        .capacitor("Cb0", b, GND, c_b0, 0.0)
        .capacitor("Cc0", n_c, GND, c_c0, 0.0);
    let res = c
        .switching_transient(&SwitchingOptions::new(2e-3, 1.0 / (64.0 * f)), None)
        .unwrap();
    assert!(res.start_redistributed);
    let (vb, vc) = (res.voltage(b), res.voltage(n_c));
    let i = res.current(&c, "V").unwrap();
    let c_in = c_ab * (1.0 - alpha_b) + c_ac * (1.0 - alpha_c);
    for (k, &t) in res.times.iter().enumerate() {
        let v = v_peak * (w * t + phi).sin();
        assert_close(vb[k], alpha_b * v, 0.0, 1e-9 * v_peak);
        assert_close(vc[k], alpha_c * v, 0.0, 1e-9 * v_peak);
        let dv = v_peak * w * (w * t + phi).cos();
        assert_close(i[k], -c_in * dv, 0.0, 1e-9 * c_in * w * v_peak);
    }
}

/// A loop law whose source coefficient is a VCVS gain: V drives a VCVS of gain g = −3.7, whose
/// output feeds the divider. The loop E – C1 – C2 holds v_C1 + v_C2 = g·V, so node b answers
/// like the divider of the issue on a source g·V̂.
///
/// Limits as in `capacitive_divider_on_a_sine_source`.
#[test]
fn loop_through_a_vcvs_with_a_gain() {
    let (v_peak, f, gain, c1, c2, r) = (2.0, 50.0, -3.7, 1e-6, 1e-6, 1e3);
    let w = 2.0 * PI * f;
    let (tau, k) = (r * (c1 + c2), c1 / (c1 + c2));
    let mut c = Circuit::new();
    let (n_in, a, b) = (c.add_node("in"), c.add_node("a"), c.add_node("b"));
    c.voltage_source("V", n_in, GND, sine(v_peak, f))
        .resistor("Rin", n_in, GND, 1e3)
        .vcvs("E", a, GND, [n_in, GND], gain)
        .capacitor("C1", a, b, c1, 0.0)
        .capacitor("C2", b, GND, c2, 0.0)
        .resistor("R", b, GND, r);
    let opts = SwitchingOptions {
        rel_tol: 1e-7,
        ..SwitchingOptions::new(0.1, 1.0 / (128.0 * f))
    };
    let res = c.switching_transient(&opts, None).unwrap();
    let amplitude = (gain * v_peak).abs() * w * r * c1 / (1.0 + (w * tau) * (w * tau)).sqrt();
    let v = res.voltage(b);
    let e_v = worst(&res.times, &v, amplitude, |t| {
        high_pass(gain * v_peak, k, w, tau, 0.0, t)
    });
    assert!(e_v < 1e-6, "voltage error {e_v}");
    // The VCVS delivers the current of C1: i(E) = −C1·d(g·V − v_b)/dt.
    let i = res.current(&c, "E").unwrap();
    let e_i = worst(&res.times, i, c1 * w * (gain * v_peak).abs(), |t| {
        let dv = gain * v_peak * w * (w * t).cos();
        let dvb = (k * tau * dv - high_pass(gain * v_peak, k, w, tau, 0.0, t)) / tau;
        -c1 * (dv - dvb)
    });
    assert!(e_i < 1e-5, "current error {e_i}");
}

/// Order of the trapezoidal rule with a capacitor loop: the divider of the issue with fixed
/// steps (tolerances so wide that every step has the length h_max). Halving the step divides
/// the error of v_b and of the source current by four.
#[test]
fn fixed_steps_converge_with_order_two() {
    let (v_peak, f, c1, c2, r) = (325.0, 50.0, 1e-6, 1e-6, 1e3);
    let w = 2.0 * PI * f;
    let (tau, k) = (r * (c1 + c2), c1 / (c1 + c2));
    let mut c = Circuit::new();
    let (a, b) = (c.add_node("a"), c.add_node("b"));
    c.voltage_source("V", a, GND, sine(v_peak, f))
        .capacitor("C1", a, b, c1, 0.0)
        .capacitor("C2", b, GND, c2, 0.0)
        .resistor("R", b, GND, r);
    let errors = |n: f64| {
        let opts = SwitchingOptions {
            rel_tol: 1e3,
            abs_tol: 1e3,
            ..SwitchingOptions::new(0.04, 1.0 / (n * f))
        };
        let res = c.switching_transient(&opts, None).unwrap();
        assert_eq!(res.steps_sdirk, 0);
        let e_v = worst(&res.times, &res.voltage(b), 1.0, |t| {
            high_pass(v_peak, k, w, tau, 0.0, t)
        });
        let e_i = worst(&res.times, res.current(&c, "V").unwrap(), 1.0, |t| {
            let dv = v_peak * w * (w * t).cos();
            -c1 * (dv - (k * tau * dv - high_pass(v_peak, k, w, tau, 0.0, t)) / tau)
        });
        (e_v, e_i)
    };
    let (coarse, fine) = (errors(64.0), errors(128.0));
    for ratio in [coarse.0 / fine.0, coarse.1 / fine.1] {
        assert!((3.8..4.2).contains(&ratio), "error ratio {ratio}");
    }
}

/// A capacitor loop does not hide another singularity: with a floating resistor (two nodes
/// that nothing ties to the rest) the circuit still has no solution.
#[test]
fn floating_node_next_to_a_loop_is_still_singular() {
    let mut c = Circuit::new();
    let (a, b, x, y) = (
        c.add_node("a"),
        c.add_node("b"),
        c.add_node("x"),
        c.add_node("y"),
    );
    c.voltage_source("V", a, GND, sine(10.0, 50.0))
        .capacitor("C1", a, b, 1e-6, 0.0)
        .capacitor("C2", b, GND, 1e-6, 0.0)
        .resistor("R", b, GND, 1e3)
        .resistor("Rf", x, y, 1e3);
    let res = c.switching_transient(&SwitchingOptions::new(1e-3, 1e-5), None);
    assert!(matches!(res, Err(Error::SingularMatrix)), "{res:?}");
}

/// A capacitor straight across the DC input of a buck converter in discontinuous conduction
/// (the inductor is a stiff off-state loop while switch and diode block). An ideal source
/// fixes the capacitor voltage, so the capacitor changes nothing and carries no current: the
/// run agrees with the run without it. In the stiff states the loop current comes from the
/// trapezoidal companion of the step (module docs), here exactly zero.
///
/// Same circuit otherwise, same steps: limit 1e-9 relative for output voltage and inductor
/// current at the sample times (different matrix ordering, rounding only).
#[test]
fn capacitor_across_the_input_of_a_dcm_buck_changes_nothing() {
    let buck = |with_c_in: bool| {
        let mut c = Circuit::new();
        let (i, sw, o) = (c.add_node("in"), c.add_node("sw"), c.add_node("out"));
        c.voltage_source("V_in", i, GND, dc(48.0))
            .switch("HS", i, sw, 0.01, 1e9, Pwm::new(200e3, 0.2))
            .diode("D", GND, sw, 0.01, 1e9, 0.5)
            .inductor("L", sw, o, 2.2e-6, 0.0)
            .capacitor("C", o, GND, 47e-6, 12.0)
            .resistor("R", o, GND, 24.0);
        if with_c_in {
            c.capacitor("C_in", i, GND, 1e-6, 48.0);
        }
        let opts = SwitchingOptions::new(100e-6, 5e-6 / 50.0);
        let res = c.switching_transient(&opts, None).unwrap();
        (c, o, res)
    };
    let (c0, o0, plain) = buck(false);
    let (c1, o1, with) = buck(true);
    // The inductor current returns to zero in every period (DCM).
    let i_l = plain.current(&c0, "L").unwrap();
    assert!(i_l.iter().filter(|i| i.abs() < 1e-6).count() > 20);
    let (v0, v1) = (plain.voltage(o0), with.voltage(o1));
    let i_l1 = with.current(&c1, "L").unwrap();
    for n in 1..40 {
        let t = n as f64 * 2.5e-6;
        assert_close(
            with.interpolate(&v1, t),
            plain.interpolate(&v0, t),
            1e-9,
            0.0,
        );
        assert_close(
            with.interpolate(i_l1, t),
            plain.interpolate(i_l, t),
            1e-9,
            1e-9,
        );
    }
    let i_c = with.current(&c1, "C_in").unwrap();
    assert!(i_c.iter().all(|i| i.abs() < 1e-9), "C_in carries current");
}

/// Periodic steady state with a pulse edge on the period boundary up to rounding: the period
/// T = 0.1 ms holds 13 pulse periods T_p = T/13 (13·(T/13) differs from T by rounding), 50 %
/// duty, 0 … 10 V, on the divider C1 = 1 µF, C2 = 3 µF with R = 1 Ω (τ = 4 µs).
///
/// With a = e^(−T_p/(2τ)) the value after a rising edge repeats when
/// (v_r·a − 2.5 V)·a + 2.5 V = v_r, so v_r = 2.5 V/(1 + a). The period starts on a rising
/// edge; its start state is the left limit (v_r·a − 2.5 V)·a = v_r − 2.5 V, with the source
/// still low: v_C2 = v_r − 2.5 V, v_C1 = −v_C2.
///
/// rel_tol 1e-7, trapezoidal steps h ≤ τ/50 between the edges, ss_tol 1e-9: limit 1e-5 of
/// the jump.
#[test]
fn periodic_steady_state_with_a_jump_on_the_period_boundary() {
    let (c1, c2, r, period) = (1e-6, 3e-6, 1.0, 1e-4);
    let tau = r * (c1 + c2);
    let t_p = period / 13.0;
    let mut c = Circuit::new();
    let (a, b) = (c.add_node("a"), c.add_node("b"));
    let pulse = Waveform::Pulse {
        v_low: 0.0,
        v_high: 10.0,
        delay: 0.0,
        width: 0.5 * t_p,
        period: t_p,
    };
    c.voltage_source("V", a, GND, pulse)
        .capacitor("C1", a, b, c1, 0.0)
        .capacitor("C2", b, GND, c2, 0.0)
        .resistor("R", b, GND, r);
    let v_r = 2.5 / (1.0 + (-t_p / (2.0 * tau)).exp());
    for mode in [PeriodicMode::Shooting, PeriodicMode::BruteForce] {
        let opts = PeriodicOptions {
            rel_tol: 1e-7,
            ..PeriodicOptions::new(mode, tau / 50.0)
        };
        let sol = periodic_steady_state(&c, period, None, &opts).unwrap();
        assert_close(sol.x0[1], v_r - 2.5, 0.0, 1e-5 * 2.5);
        assert_close(sol.x0[0], 2.5 - v_r, 0.0, 1e-5 * 2.5);
        // The waveforms start with both limits of the rising edge at t = 0.
        let (ts, vb) = (&sol.waveforms.times, sol.waveforms.voltage(b));
        assert_eq!((ts[0], ts[1]), (0.0, 0.0));
        assert_close(vb[0], v_r - 2.5, 0.0, 1e-5 * 2.5);
        assert_close(vb[1], v_r, 0.0, 1e-5 * 2.5);
    }
}

/// A run that starts on an edge of a loop source starts from the right limit of that edge,
/// whatever the rounding of the edge time. Pulse 0 … 10 V, period 1 ms, 0.4 ms high: t_start
/// = 1.4 ms is a falling edge. The start state fits the source before the edge
/// (v_C1 = 8 V, v_C2 = 2 V at 10 V); the edge of −10 V shifts v_b by −10 V·C1/(C1 + C2) =
/// −2.5 V, so the run starts at v_b = −0.5 V and decays with τ = 4 ms.
///
/// Limits as in `dc_source_on_empty_divider_redistributes_the_charge`.
#[test]
fn run_that_starts_on_a_source_edge_starts_after_it() {
    let (c1, c2, r, t0) = (1e-6, 3e-6, 1e3, 1.4e-3);
    let tau = r * (c1 + c2);
    let mut c = Circuit::new();
    let (a, b) = (c.add_node("a"), c.add_node("b"));
    let pulse = Waveform::Pulse {
        v_low: 0.0,
        v_high: 10.0,
        delay: 0.0,
        width: 0.4e-3,
        period: 1e-3,
    };
    c.voltage_source("V", a, GND, pulse)
        .capacitor("C1", a, b, c1, 0.0)
        .capacitor("C2", b, GND, c2, 0.0)
        .resistor("R", b, GND, r);
    let opts = SwitchingOptions {
        t_start: t0,
        rel_tol: 1e-7,
        ..SwitchingOptions::new(1.9e-3, tau / 200.0)
    };
    let res = c.switching_transient(&opts, Some(&[8.0, 2.0])).unwrap();
    assert!(res.start_redistributed);
    let vb = res.voltage(b);
    assert_close(vb[0], -0.5, 1e-9, 0.0);
    for (k, &t) in res.times.iter().enumerate() {
        assert_close(vb[k], -0.5 * (-(t - t0) / tau).exp(), 1e-6, 0.0);
    }
}

/// The power balance of a window with a redistribution (module docs, "Capacitor loops",
/// *Energy*). Pulse 0 … 10 V on the divider C1 = 1 µF, C2 = 3 µF, R = 1 kΩ: C_s = C1·C2/(C1 + C2)
/// = 0.75 µF, ΔV = ±10 V. The waveforms hold the stored-energy jump C_s·ΔV·(V_old + V_new)/2
/// = ±37.5 µJ but not the impulse, so the residual over a window around one edge is minus
/// that jump; around both edges of a period the jumps cancel (the impulse loss
/// 2·½·C_s·ΔV² = 75 µJ is in no term).
///
/// Limit 1e-6 relative of 37.5 µJ (rel_tol 1e-8, h_max 1 µs = τ/4000), and 1e-9 of it for
/// the cancelling sum.
#[test]
fn power_balance_holds_the_stored_energy_jump_of_a_redistribution() {
    use jouleon_core::circuit::losses::circuit_losses;
    let (c1, c2, r) = (1e-6, 3e-6, 1e3);
    let mut c = Circuit::new();
    let (a, b) = (c.add_node("a"), c.add_node("b"));
    let pulse = Waveform::Pulse {
        v_low: 0.0,
        v_high: 10.0,
        delay: 1e-3,
        width: 1e-3,
        period: 2e-3,
    };
    c.voltage_source("V", a, GND, pulse)
        .capacitor("C1", a, b, c1, 0.0)
        .capacitor("C2", b, GND, c2, 0.0)
        .resistor("R", b, GND, r);
    let opts = SwitchingOptions {
        rel_tol: 1e-8,
        ..SwitchingOptions::new(3e-3, 1e-6)
    };
    let res = c.switching_transient(&opts, None).unwrap();
    let c_s = c1 * c2 / (c1 + c2);
    let jump = 0.5 * c_s * 100.0;
    let energy = |ta: f64, tb: f64| {
        circuit_losses(&c, &res, (ta, tb), &[], &[])
            .unwrap()
            .power
            .residual
            * (tb - ta)
    };
    assert_close(energy(0.5e-3, 1.5e-3), -jump, 1e-6, 0.0);
    assert_close(energy(1.5e-3, 2.5e-3), jump, 1e-6, 0.0);
    assert_close(energy(0.5e-3, 2.5e-3), 0.0, 0.0, 1e-9 * jump);
}

/// Two loop sources whose edges lie a few femtoseconds apart, next to a gate edge: both are
/// taken at the gate edge, together. V1 and V2 (pulses 0 … 10 V, 0.25 ms high, period 1 ms,
/// delays 0.5 ms − 5 fs and 0.5 ms + 4 fs) feed node b through C1 = C3 = 1 µF; C2 = 3 µF and
/// R = 1 kΩ to ground, a switch with 1 kHz, 50 % connects R2 = 500 Ω. Each rising edge shifts
/// v_b by 10 V·1 µF/5 µF = 2 V; together 4 V from 0 V (the sources start low and the
/// capacitors empty). No point at 0.5 ms may lie between 0 V and 4 V, nor return below 4 V.
#[test]
fn two_loop_sources_jumping_together_are_taken_once() {
    let mut c = Circuit::new();
    let (a1, a2, b, x) = (
        c.add_node("a1"),
        c.add_node("a2"),
        c.add_node("b"),
        c.add_node("x"),
    );
    let pulse = |delay: f64| Waveform::Pulse {
        v_low: 0.0,
        v_high: 10.0,
        delay,
        width: 0.25e-3,
        period: 1e-3,
    };
    c.voltage_source("V1", a1, GND, pulse(0.5e-3 - 5e-15))
        .voltage_source("V2", a2, GND, pulse(0.5e-3 + 4e-15))
        .capacitor("C1", a1, b, 1e-6, 0.0)
        .capacitor("C3", a2, b, 1e-6, 0.0)
        .capacitor("C2", b, GND, 3e-6, 0.0)
        .resistor("R", b, GND, 1e3)
        .switch("S", b, x, 1.0, 1e9, Pwm::new(1e3, 0.5))
        .resistor("R2", x, GND, 500.0);
    let res = c
        .switching_transient(&SwitchingOptions::new(0.6e-3, 1e-5), None)
        .unwrap();
    let vb = res.voltage(b);
    let around: Vec<f64> = res
        .times
        .iter()
        .zip(&vb)
        .filter(|(t, _)| (**t - 0.5e-3).abs() < 1e-12)
        .map(|(_, v)| *v)
        .collect();
    assert!(!around.is_empty());
    for v in &around {
        assert!(v.abs() < 1e-9 || (v - 4.0).abs() < 1e-9, "{around:?}");
    }
    assert_close(*around.last().unwrap(), 4.0, 1e-9, 0.0);
}
