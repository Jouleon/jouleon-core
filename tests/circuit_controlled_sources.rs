//! Verification of the controlled sources and the operational amplifiers (issue #308, package
//! A3): [`ElementKind::Vcvs`], [`ElementKind::Vccs`], the ideal amplifier
//! [`ElementKind::OpAmp`] and the single-pole amplifier [`Circuit::op_amp_single_pole`],
//! against closed forms of the standard amplifier circuits (Sedra & Smith, *Microelectronic
//! Circuits*, 7th ed., ch. 2 and sec. 11.1; Horowitz & Hill, *The Art of Electronics*, 3rd
//! ed., ch. 4). Expected values are computed here from the formulas, never by the solver.
//!
//! Tolerances: the DC cases are linear solves, exact to rounding (1e-12 relative). The
//! transient cases state their own estimate.

mod common;

use std::f64::consts::PI;

use common::assert_close;
use jouleon_core::circuit::losses::circuit_losses;
use jouleon_core::circuit::{
    periodic_steady_state, Circuit, ElementKind, InitialCondition, IntegrationMethod, NodeId,
    OpAmpModel, PeriodicMode, PeriodicOptions, SwitchingOptions, TransientOptions, Waveform,
};
use jouleon_core::Error;

const GND: NodeId = NodeId::GROUND;

fn dc(value: f64) -> Waveform {
    Waveform::Dc { value }
}

fn sine(amplitude: f64, f: f64) -> Waveform {
    Waveform::Sine {
        offset: 0.0,
        amplitude,
        f,
        phase: 0.0,
    }
}

fn step(v1: f64) -> Waveform {
    Waveform::Step {
        v0: 0.0,
        v1,
        t0: 0.0,
    }
}

/// VCVS: v_out = gain·(v_cp − v_cn). Divider 10 V over 3 kΩ + 1 kΩ gives 2.5 V across the
/// lower resistor; gain 4 makes 10 V at the output, loaded with 2 kΩ (5 mA delivered, branch
/// current −5 mA). The control nodes draw no current: the source current stays 10 V/4 kΩ.
#[test]
fn vcvs_amplifies_the_control_voltage() {
    let mut c = Circuit::new();
    let (vin, mid, out) = (c.add_node("in"), c.add_node("mid"), c.add_node("out"));
    c.voltage_source("V1", vin, GND, dc(10.0))
        .resistor("R1", vin, mid, 3e3)
        .resistor("R2", mid, GND, 1e3)
        .vcvs("E1", out, GND, [mid, GND], 4.0)
        .resistor("RL", out, GND, 2e3);
    let op = c.dc_operating_point().unwrap();
    assert_close(op.voltage(mid), 2.5, 1e-12, 0.0);
    assert_close(op.voltage(out), 10.0, 1e-12, 0.0);
    assert_close(op.current("E1").unwrap(), -5e-3, 1e-12, 0.0);
    assert_close(op.current("V1").unwrap(), -2.5e-3, 1e-12, 0.0);
    // Swapped control nodes invert the output.
    let ElementKind::Vcvs { control, .. } = &mut c.elements[3].kind else {
        panic!("E1 is a VCVS")
    };
    control.swap(0, 1);
    assert_close(
        c.dc_operating_point().unwrap().voltage(out),
        -10.0,
        1e-12,
        0.0,
    );
}

/// VCCS: g_m·v_c flows from `a` through the source into `b`. With a = ground and b = out the
/// current enters the load, v_out = +g_m·v_c·R_L = 2 mS · 2.5 V · 1.5 kΩ = 7.5 V; with the
/// terminals swapped −7.5 V.
#[test]
fn vccs_drives_the_load_with_gm_times_the_control_voltage() {
    for (swap, want) in [(false, 7.5), (true, -7.5)] {
        let mut c = Circuit::new();
        let (vc, out) = (c.add_node("c"), c.add_node("out"));
        c.voltage_source("V1", vc, GND, dc(2.5))
            .resistor("RL", out, GND, 1.5e3);
        let (a, b) = if swap { (out, GND) } else { (GND, out) };
        c.vccs("G1", a, b, [vc, GND], 2e-3);
        let op = c.dc_operating_point().unwrap();
        assert_close(op.voltage(out), want, 1e-12, 0.0);
        // No current into the control node: the source V1 is unloaded.
        assert_close(op.current("V1").unwrap(), 0.0, 0.0, 1e-15);
    }
}

/// Inverting amplifier with an ideal amplifier: v_out = −R2/R1·v_in, virtual ground at the
/// inverting input, input current v_in/R1. 1.5 V, 1 kΩ, 4.7 kΩ: −7.05 V. The output sinks the
/// feedback current 1.5 mA and the load current flows out of the load into the output:
/// i_out(a → b) = 1.5 mA + 7.05 V/10 kΩ = 2.205 mA.
#[test]
fn ideal_inverting_amplifier() {
    let mut c = Circuit::new();
    let (vin, n, out) = (c.add_node("in"), c.add_node("n"), c.add_node("out"));
    c.voltage_source("V1", vin, GND, dc(1.5))
        .resistor("R1", vin, n, 1e3)
        .resistor("R2", n, out, 4.7e3)
        .op_amp("U1", out, GND, [GND, n])
        .resistor("RL", out, GND, 10e3);
    let op = c.dc_operating_point().unwrap();
    assert_close(op.voltage(n), 0.0, 0.0, 1e-12);
    assert_close(op.voltage(out), -7.05, 1e-12, 0.0);
    assert_close(op.current("V1").unwrap(), -1.5e-3, 1e-12, 0.0);
    assert_close(op.current("U1").unwrap(), 2.205e-3, 1e-12, 0.0);
}

/// Non-inverting amplifier: v_out = (1 + R2/R1)·v_in = 11 · 0.2 V; no input current.
#[test]
fn ideal_non_inverting_amplifier() {
    let mut c = Circuit::new();
    let (vin, n, out) = (c.add_node("in"), c.add_node("n"), c.add_node("out"));
    c.voltage_source("V1", vin, GND, dc(0.2))
        .resistor("R1", n, GND, 1e3)
        .resistor("R2", n, out, 10e3)
        .op_amp("U1", out, GND, [vin, n]);
    let op = c.dc_operating_point().unwrap();
    assert_close(op.voltage(out), 2.2, 1e-12, 0.0);
    assert_close(op.voltage(n), 0.2, 1e-12, 0.0);
    assert_close(op.current("V1").unwrap(), 0.0, 0.0, 1e-15);
}

/// Difference amplifier (R1 from v1 to the inverting input, R2 feedback, R3 from v2 to the
/// non-inverting input, R4 to ground):
/// v_out = v2·R4/(R3 + R4)·(1 + R2/R1) − v1·R2/R1.
/// Matched (R2/R1 = R4/R3 = 10): v_out = 10·(v2 − v1), no common-mode gain. With R4 1 % high
/// the common-mode gain is R4/(R3 + R4)·(1 + R2/R1) − R2/R1 = (R1·R4 − R2·R3)/(R1·(R3 + R4))
/// = 0.1/11.1 = 9.009e-3.
#[test]
fn difference_amplifier_and_its_common_mode_gain() {
    let run = |v1: f64, v2: f64, r4: f64| {
        let mut c = Circuit::new();
        let (a, b) = (c.add_node("v1"), c.add_node("v2"));
        let (n, p, out) = (c.add_node("n"), c.add_node("p"), c.add_node("out"));
        c.voltage_source("V1", a, GND, dc(v1))
            .voltage_source("V2", b, GND, dc(v2))
            .resistor("R1", a, n, 1e3)
            .resistor("R2", n, out, 10e3)
            .resistor("R3", b, p, 1e3)
            .resistor("R4", p, GND, r4)
            .op_amp("U1", out, GND, [p, n]);
        c.dc_operating_point().unwrap().voltage(out)
    };
    assert_close(run(1.0, 1.25, 10e3), 2.5, 1e-12, 0.0);
    // Common mode 100 V on both inputs: nothing at the output of the matched amplifier.
    assert_close(run(100.0, 100.0, 10e3), 0.0, 0.0, 1e-10);
    let r4 = 10.1e3;
    let a_cm = r4 / (1e3 + r4) * 11.0 - 10.0;
    assert_close(a_cm, 0.1 / 11.1, 1e-9, 0.0);
    assert_close(run(100.0, 100.0, r4), 100.0 * a_cm, 1e-9, 0.0);
}

/// Integrator: R from the input to the virtual ground, C as feedback. A constant input V
/// gives the ramp v_out(t) = −V·t/(R·C): 1 V, 10 kΩ, 100 nF → −1 V/ms.
///
/// The capacitor current is constant, so backward Euler, the trapezoidal rule and BDF2 are
/// all exact for the ramp (1e-9 relative for rounding). Fixed-step and adaptive engine.
#[test]
fn integrator_ramps_with_one_over_rc() {
    let build = || {
        let mut c = Circuit::new();
        let (vin, n, out) = (c.add_node("in"), c.add_node("n"), c.add_node("out"));
        c.voltage_source("V1", vin, GND, dc(1.0))
            .resistor("R1", vin, n, 10e3)
            .capacitor("C1", n, out, 100e-9, 0.0)
            .op_amp("U1", out, GND, [GND, n]);
        (c, out)
    };
    let (c, out) = build();
    for method in [IntegrationMethod::Trapezoidal, IntegrationMethod::Bdf2] {
        let r = c
            .transient(&TransientOptions {
                t_stop: 2e-3,
                h: 1e-5,
                method,
                initial: InitialCondition::Elements,
            })
            .unwrap();
        let v = r.voltage(out);
        for (t, v) in r.times.iter().zip(&v) {
            assert_close(*v, -t / 1e-3, 1e-9, 1e-12);
        }
    }
    let r = c
        .switching_transient(&SwitchingOptions::new(2e-3, 1e-5), None)
        .unwrap();
    let v = r.voltage(out);
    assert!(r.times.len() > 100);
    for (t, v) in r.times.iter().zip(&v) {
        assert_close(*v, -t / 1e-3, 1e-7, 1e-10);
    }
    // The amplifier sinks the input current V/R = 0.1 mA at every time.
    let i = r.current(&c, "U1").unwrap();
    assert_close(i[i.len() - 1], 1e-4, 1e-7, 0.0);
}

/// Voltage follower in front of an RC low pass: the ideal amplifier copies the step and the
/// source sees no load, v_C(t) = V·(1 − e^(−t/τ)), τ = R·C = 1 ms.
///
/// Trapezoidal at h = τ/1000 after a backward-Euler start: error ≈ (h/τ)²/2 = 5e-7 of V (see
/// `circuit_transient.rs`); limit 1e-5.
#[test]
fn follower_drives_an_rc_low_pass() {
    let mut c = Circuit::new();
    let (vin, buf, out) = (c.add_node("in"), c.add_node("buf"), c.add_node("out"));
    c.voltage_source("V1", vin, GND, step(5.0))
        .resistor("RS", vin, GND, 1e6)
        .op_amp("U1", buf, GND, [vin, buf])
        .resistor("R1", buf, out, 1e3)
        .capacitor("C1", out, GND, 1e-6, 0.0);
    let r = c
        .transient(&TransientOptions {
            t_stop: 5e-3,
            h: 1e-6,
            method: IntegrationMethod::Trapezoidal,
            initial: InitialCondition::Elements,
        })
        .unwrap();
    let v = r.voltage(out);
    let worst = r
        .times
        .iter()
        .zip(&v)
        .map(|(t, v)| (v - 5.0 * (1.0 - (-t / 1e-3).exp())).abs() / 5.0)
        .fold(0.0, f64::max);
    assert!(worst < 1e-5, "worst error {worst}");
    // The source only feeds RS: 5 V / 1 MΩ.
    let i = r.current("V1").unwrap();
    assert_close(i[i.len() - 1], -5e-6, 1e-9, 0.0);
}

/// Single-pole amplifier as non-inverting amplifier, β = R1/(R1 + R2) = 1/11, A_OL = 1e5,
/// GBW = 1 MHz. Closed loop: gain A_OL/(1 + β·A_OL) = 10.99879, one pole at
/// f_c = GBW·(β + 1/A_OL) = 90.919 kHz, so the step response is
/// v_out(t) = G·V·(1 − e^(−t/τ)), τ = 1/(2π·f_c) = 1.7505 µs.
///
/// With an output resistance r_o the feedback network loads the output: v_out = k·v_x with
/// k = (R1 + R2)/(R1 + R2 + r_o), so β·A_OL becomes β·k·A_OL and the gain k·A_OL/(1 + β·k·A_OL).
///
/// Adaptive engine with h ≤ τ/50 and rel_tol 1e-6. Trapezoidal rule on the exponential: the
/// global error is at most (t/τ)·e^(−t/τ)·(h/τ)²/12 ≤ 0.368·(1/50)²/12 = 1.2e-5 of the final
/// value (largest at t = τ); limit 3e-5 at every recorded time.
#[test]
fn single_pole_amplifier_gain_and_bandwidth() {
    let (a_ol, gbw, r1, r2, v) = (1e5, 1e6, 1e3, 10e3, 0.1);
    let beta = r1 / (r1 + r2);
    for r_out in [0.0, 50.0] {
        let mut c = Circuit::new();
        let (vin, n, out) = (c.add_node("in"), c.add_node("n"), c.add_node("out"));
        c.voltage_source("V1", vin, GND, step(v))
            .resistor("R1", n, GND, r1)
            .resistor("R2", n, out, r2);
        let model = OpAmpModel { a_ol, gbw, r_out };
        c.op_amp_single_pole("U1", out, GND, [vin, n], &model)
            .unwrap();
        let k = (r1 + r2) / (r1 + r2 + r_out);
        let gain = k * a_ol / (1.0 + beta * k * a_ol);
        let tau = 1.0 / (2.0 * PI * gbw * (beta * k + 1.0 / a_ol));
        if r_out == 0.0 {
            assert_close(gain, 10.998_79, 1e-6, 0.0);
            assert_close(tau, 1.7505e-6, 1e-4, 0.0);
        }
        // DC: the operating point of a constant input.
        let mut dc_circuit = c.clone();
        dc_circuit.elements[0].kind = ElementKind::VoltageSource(dc(v));
        let op = dc_circuit.dc_operating_point().unwrap();
        assert_close(op.voltage(out), gain * v, 1e-10, 0.0);
        // Step response.
        let mut opts = SwitchingOptions::new(10.0 * tau, tau / 50.0);
        opts.rel_tol = 1e-6;
        let r = c.switching_transient(&opts, None).unwrap();
        let w = r.voltage(out);
        let worst = r
            .times
            .iter()
            .zip(&w)
            .map(|(t, w)| (w - gain * v * (1.0 - (-t / tau).exp())).abs() / (gain * v))
            .fold(0.0, f64::max);
        assert!(worst < 3e-5, "r_out = {r_out}: worst error {worst}");
    }
}

/// The single-pole amplifier approaches the ideal one: inverting amplifier −R2/R1 = −4.7
/// with A_OL = 1e6 is within (1 + R2/R1)/A_OL = 5.7e-6 of it (gain error 1/(β·A_OL)).
#[test]
fn single_pole_amplifier_approaches_the_ideal_one() {
    let mut c = Circuit::new();
    let (vin, n, out) = (c.add_node("in"), c.add_node("n"), c.add_node("out"));
    c.voltage_source("V1", vin, GND, dc(1.0))
        .resistor("R1", vin, n, 1e3)
        .resistor("R2", n, out, 4.7e3);
    let model = OpAmpModel {
        a_ol: 1e6,
        gbw: 1e6,
        r_out: 0.0,
    };
    c.op_amp_single_pole("U1", out, GND, [GND, n], &model)
        .unwrap();
    let v = c.dc_operating_point().unwrap().voltage(out);
    let exact = -4.7 / (1.0 + 5.7 / 1e6);
    assert_close(v, exact, 1e-10, 0.0);
    assert!((v + 4.7).abs() < 5.7e-6 * 4.7 * 1.001);
}

#[test]
fn invalid_controlled_elements_are_rejected() {
    let base = || {
        let mut c = Circuit::new();
        let (vin, out) = (c.add_node("in"), c.add_node("out"));
        c.voltage_source("V1", vin, GND, dc(1.0))
            .resistor("RL", out, GND, 1e3);
        (c, vin, out)
    };
    let message = |c: &Circuit| match c.dc_operating_point() {
        Err(Error::InvalidParameter(m)) => m,
        other => panic!("expected InvalidParameter, got {other:?}"),
    };
    // Control nodes must differ.
    let (mut c, vin, out) = base();
    c.vcvs("E1", out, GND, [vin, vin], 2.0);
    assert!(message(&c).contains("E1.control"));
    let (mut c, vin, out) = base();
    c.op_amp("U1", out, GND, [vin, vin]);
    assert!(message(&c).contains("U1.inputs"));
    // Control node out of range.
    let (mut c, vin, out) = base();
    c.vccs("G1", GND, out, [vin, NodeId(9)], 1e-3);
    assert!(message(&c).contains("G1: node 9"));
    // Non-finite gain and transconductance.
    let (mut c, vin, out) = base();
    c.vcvs("E1", out, GND, [vin, GND], f64::NAN);
    assert!(message(&c).contains("E1.gain"));
    let (mut c, vin, out) = base();
    c.vccs("G1", GND, out, [vin, GND], f64::INFINITY);
    assert!(message(&c).contains("G1.gm"));
    // Single-pole amplifier parameters.
    let (mut c, vin, out) = base();
    for (a_ol, gbw, r_out, field) in [
        (0.0, 1e6, 0.0, "a_ol"),
        (1e5, -1.0, 0.0, "gbw"),
        (1e5, 1e6, -1.0, "r_out"),
        (f64::NAN, 1e6, 0.0, "a_ol"),
    ] {
        let model = OpAmpModel { a_ol, gbw, r_out };
        let e = c
            .op_amp_single_pole("U1", out, GND, [vin, GND], &model)
            .unwrap_err();
        assert!(e.to_string().contains(field), "{e}");
    }
    // An ideal amplifier without feedback has no solution: singular, not a wrong number.
    let (mut c, vin, out) = base();
    c.op_amp("U1", out, GND, [vin, GND]);
    assert!(matches!(c.dc_operating_point(), Err(Error::SingularMatrix)));
}

/// A VCCS controlled by the voltage across its own terminals is a conductance g_m. The
/// stiff-loop detection of the adaptive engine must see that path: here it is the only
/// conducting one behind the inductor (the diode stays off), so the loop V – R – L – VCCS is an
/// ordinary RL circuit and must not be relaxed to a short.
///
/// 10 V, R = 1 kΩ, L = 1 mH, g_m = 1 mS (1 kΩ): i_L(t) = 5 mA·(1 − e^(−t/τ)),
/// τ = L/(R + 1/g_m) = 0.5 µs (first-order RL step response). The same holds when a unity
/// VCVS senses the node voltage and the VCCS is controlled by its output.
///
/// Limit 1e-5 of the final value at rel_tol 1e-8. The limit is not a derived bound: the
/// adaptive engine reaches 6e-6 for this RL step with a plain 1 kΩ resistor in place of the
/// VCCS (first variant, the reference for the two others). A relaxed loop returns a flat
/// 5 mA, error 1.
#[test]
fn vccs_across_its_own_terminals_is_a_conductance_for_the_stiff_loop_test() {
    let build = |variant: &str| {
        let mut c = Circuit::new();
        let (vin, a, b) = (c.add_node("in"), c.add_node("a"), c.add_node("b"));
        c.voltage_source("V1", vin, GND, dc(10.0))
            .resistor("R1", vin, a, 1e3)
            .inductor("L1", a, b, 1e-3, 0.0)
            .diode("D1", GND, b, 1e-3, 1e9, 0.0);
        match variant {
            "resistor" => {
                c.resistor("G1", b, GND, 1e3);
            }
            "vccs" => {
                c.vccs("G1", b, GND, [b, GND], 1e-3);
            }
            _ => {
                let x = c.add_node("x");
                c.vcvs("E1", x, GND, [b, GND], 1.0)
                    .resistor("RX", x, GND, 1e3)
                    .vccs("G1", b, GND, [x, GND], 1e-3);
            }
        }
        c
    };
    let tau = 1e-3 / 2e3;
    for variant in ["resistor", "vccs", "vccs behind a vcvs"] {
        let c = build(variant);
        let opts = SwitchingOptions {
            rel_tol: 1e-8,
            ..SwitchingOptions::new(10.0 * tau, tau / 5.0)
        };
        let r = c.switching_transient(&opts, None).unwrap();
        let i = r.current(&c, "L1").unwrap();
        let worst = r
            .times
            .iter()
            .zip(i)
            .map(|(t, i)| (i - 5e-3 * (1.0 - (-t / tau).exp())).abs() / 5e-3)
            .fold(0.0, f64::max);
        assert!(worst < 1e-5, "{variant}: worst error {worst}");
    }
}

/// A VCCS with an independent control voltage is a current source for the stiff-loop
/// detection, exactly like [`ElementKind::CurrentSource`]: behind an off-state diode
/// (r_off = 1 GΩ) the inductor carries the forced current g_m·v_c(t) minus the leakage
/// v_a/r_off. v_a = R·i + L·di/dt peaks at 2 V + √(1 + 0.628²) V = 3.18 V, so the leakage is
/// at most 3.2 nA. i(t) = 1 mA·(2 + sin(2π·1 kHz·t)), limit 10 nA (1e-5 of 1 mA).
#[test]
fn vccs_with_an_independent_control_is_a_current_source_for_the_stiff_loop_test() {
    for as_current_source in [true, false] {
        let mut c = Circuit::new();
        let (vc, a, b) = (c.add_node("c"), c.add_node("a"), c.add_node("b"));
        let w = |amplitude: f64| Waveform::Sine {
            offset: 2.0 * amplitude,
            amplitude,
            f: 1e3,
            phase: 0.0,
        };
        c.voltage_source("V1", vc, GND, w(1.0))
            .resistor("RC", vc, GND, 1e3);
        if as_current_source {
            c.current_source("G1", GND, a, w(1e-3));
        } else {
            c.vccs("G1", GND, a, [vc, GND], 1e-3);
        }
        c.diode("D1", GND, a, 1e-3, 1e9, 0.0)
            .inductor("L1", a, b, 0.1, 2e-3)
            .resistor("R1", b, GND, 1e3);
        let r = c
            .switching_transient(&SwitchingOptions::new(2e-3, 1e-5), None)
            .unwrap();
        let i = r.current(&c, "L1").unwrap();
        for (t, i) in r.times.iter().zip(i) {
            assert_close(*i, 1e-3 * (2.0 + (2.0 * PI * 1e3 * t).sin()), 0.0, 1e-8);
        }
    }
}

/// Controlled sources with floating terminals and floating control nodes.
///
/// Divider 6 V – 1 kΩ – m – 3 kΩ – 2 V: 1 V across the upper resistor (control voltage, neither
/// control node grounded).
/// - VCVS (gain 2.5) in series on top of a 3 V source: v_out = 3 V + 2.5 V = 5.5 V; the load
///   1.1 kΩ draws 5 mA through both sources.
/// - VCCS (2 mS) between x and y with 1.5 kΩ across it: 2 mA from x through the source into y
///   return through the resistor, v_y − v_x = 3 V; x is tied to ground by a resistor that
///   carries no current.
#[test]
fn floating_controlled_sources_and_control_nodes() {
    let mut c = Circuit::new();
    let (p, m, q) = (c.add_node("p"), c.add_node("m"), c.add_node("q"));
    let (a, out) = (c.add_node("a"), c.add_node("out"));
    let (x, y) = (c.add_node("x"), c.add_node("y"));
    c.voltage_source("VP", p, GND, dc(6.0))
        .voltage_source("VQ", q, GND, dc(2.0))
        .resistor("RA", p, m, 1e3)
        .resistor("RB", m, q, 3e3)
        .voltage_source("V1", a, GND, dc(3.0))
        .vcvs("E1", out, a, [p, m], 2.5)
        .resistor("RL", out, GND, 1.1e3)
        .vccs("G1", x, y, [p, m], 2e-3)
        .resistor("RXY", x, y, 1.5e3)
        .resistor("RX", x, GND, 1e3);
    let op = c.dc_operating_point().unwrap();
    assert_close(op.voltage(p) - op.voltage(m), 1.0, 1e-12, 0.0);
    assert_close(op.voltage(out), 5.5, 1e-12, 0.0);
    assert_close(op.current("E1").unwrap(), -5e-3, 1e-12, 0.0);
    assert_close(op.current("V1").unwrap(), -5e-3, 1e-12, 0.0);
    assert_close(op.voltage(x), 0.0, 0.0, 1e-12);
    assert_close(op.voltage(y), 3.0, 1e-12, 0.0);
    // The control nodes draw nothing: the divider current is (6 V − 2 V)/4 kΩ from VP into VQ.
    assert_close(op.current("VP").unwrap(), -1e-3, 1e-12, 0.0);
    assert_close(op.current("VQ").unwrap(), 1e-3, 1e-12, 0.0);
}

/// The output current of an amplifier returns through its reference node. Inverting amplifier
/// of [`ideal_inverting_amplifier`] (i_out = 2.205 mA into the output) with the reference
/// node on a −15 V supply behind 100 Ω: the output voltage is unchanged (the virtual short
/// fixes it), the supply takes the 2.205 mA and the reference node sits at
/// −15 V + 2.205 mA·100 Ω = −14.7795 V.
#[test]
fn amplifier_output_current_returns_through_the_reference_node() {
    let mut c = Circuit::new();
    let (vin, n, out) = (c.add_node("in"), c.add_node("n"), c.add_node("out"));
    let (vee, supply) = (c.add_node("vee"), c.add_node("supply"));
    c.voltage_source("V1", vin, GND, dc(1.5))
        .resistor("R1", vin, n, 1e3)
        .resistor("R2", n, out, 4.7e3)
        .op_amp("U1", out, vee, [GND, n])
        .resistor("RL", out, GND, 10e3)
        .resistor("RS", vee, supply, 100.0)
        .voltage_source("VS", supply, GND, dc(-15.0));
    let op = c.dc_operating_point().unwrap();
    assert_close(op.voltage(out), -7.05, 1e-12, 0.0);
    assert_close(op.current("U1").unwrap(), 2.205e-3, 1e-12, 0.0);
    assert_close(op.current("VS").unwrap(), 2.205e-3, 1e-12, 0.0);
    assert_close(op.voltage(vee), -14.7795, 1e-12, 0.0);
}

/// Second order of the trapezoidal rule with an amplifier in the circuit: follower in front
/// of the RC low pass of [`follower_drives_an_rc_low_pass`], constant input from t = 0 (the
/// operating-point start is replaced by v_C(0) = 0). The error at t = τ against
/// 5 V·(1 − e^(−1)) falls by 4 per halving of h (h = τ/10 … τ/80).
///
/// Leading term with x = h/τ: the backward-Euler start step leaves −V·x²/2, which decays with
/// e^(−t/τ); the trapezoidal steps add +V·(t/τ)·x²/12·e^(−t/τ) (amplification factor
/// (1 − x/2)/(1 + x/2) = e^(−x)·(1 − x³/12 + …)). At t = τ: |error| = V·e^(−1)·x²·5/12, with
/// relative corrections of order x (limit 3 % at x = 1/80).
#[test]
fn trapezoidal_rule_keeps_its_second_order_with_an_amplifier() {
    let error = |h: f64| {
        let mut c = Circuit::new();
        let (vin, buf, out) = (c.add_node("in"), c.add_node("buf"), c.add_node("out"));
        c.voltage_source("V1", vin, GND, dc(5.0))
            .op_amp("U1", buf, GND, [vin, buf])
            .resistor("R1", buf, out, 1e3)
            .capacitor("C1", out, GND, 1e-6, 0.0);
        let r = c
            .transient(&TransientOptions {
                t_stop: 1e-3,
                h,
                method: IntegrationMethod::Trapezoidal,
                initial: InitialCondition::Elements,
            })
            .unwrap();
        let v = r.voltage(out);
        (v[v.len() - 1] - 5.0 * (1.0 - (-1.0f64).exp())).abs()
    };
    let e: Vec<f64> = [1e-4, 5e-5, 2.5e-5, 1.25e-5].map(error).to_vec();
    for k in 1..e.len() {
        let ratio = e[k - 1] / e[k];
        assert!((3.8..4.2).contains(&ratio), "errors {e:?}");
    }
    assert_close(
        e[3],
        5.0 * (-1.0f64).exp() * 5.0 / (12.0 * 80.0 * 80.0),
        0.03,
        0.0,
    );
}

/// Inverting precision half-wave rectifier (Horowitz & Hill, 3rd ed., sec. 4.3.1; Sedra &
/// Smith, 7th ed., sec. 4.5.5): R1 from the input to the
/// inverting input n, D1 from n to the amplifier output o, D2 from o to the output node,
/// R2 from the output node back to n. One of the diodes conducts in every half wave, so the
/// loop is always closed:
/// - v_in > 0: the input current flows through D1, no current in R2, v_out = v_n = 0;
/// - v_in < 0: the amplifier drives D2 and R2, v_out = −R2/R1·v_in.
///
/// The diode drop (0.6 V) does not appear at the output: the amplifier output sits one drop
/// outside. 1 V peak at 1 kHz, R2/R1 = 2: v_out = max(0, −2·v_in); the period average is
/// 2 V/π. The on resistance 1 mΩ is inside the loop; the zero crossings are located events.
/// The off diode (r_off = 1 GΩ) leaks, to first order in R2/r_off = 2e-5:
/// - v_in < 0: D1 blocks v_out + 0.6 V and feeds that leakage into n,
///   v_out = −2·v_in·(1 − 2e-5) − 0.6 V·2e-5;
/// - v_in > 0: D2 blocks 0.6 V, the leakage 0.6 nA flows out of the output node through
///   R2 ∥ RL = 6.667 kΩ, v_out = −4 µV.
///
/// Limit 1e-4 V per sample against the ideal max(0, −2·v_in): the leakage terms are at most
/// 2e-5·(2 V + 0.6 V) = 52 µV. The average includes them:
/// (2 V/π)·(1 − 2e-5) − 6 µV − 2 µV. It is taken from the recorded samples by the trapezoidal
/// rule, whose error for a half sine on N intervals is (π/N)²/12 relative: 3.3e-6 at N = 500
/// (h = T/1000); limit 1e-5 relative.
#[test]
fn precision_rectifier_removes_the_diode_drop() {
    let mut c = Circuit::new();
    let (vin, n, o, out) = (
        c.add_node("in"),
        c.add_node("n"),
        c.add_node("o"),
        c.add_node("out"),
    );
    let f = 1e3;
    c.voltage_source("V1", vin, GND, sine(1.0, f))
        .resistor("R1", vin, n, 10e3)
        .resistor("R2", out, n, 20e3)
        .diode("D1", n, o, 1e-3, 1e9, 0.6)
        .diode("D2", o, out, 1e-3, 1e9, 0.6)
        .op_amp("U1", o, GND, [GND, n])
        .resistor("RL", out, GND, 10e3);
    let opts = SwitchingOptions::new(2.0 / f, 1.0 / (1000.0 * f));
    let r = c.switching_transient(&opts, None).unwrap();
    let v = r.voltage(out);
    for (t, v) in r.times.iter().zip(&v) {
        let v_in = (2.0 * PI * f * t).sin();
        assert_close(*v, (-2.0 * v_in).max(0.0), 0.0, 1e-4);
    }
    let mean = r.integrate(&v, None, 0.0, 2.0 / f) / (2.0 / f);
    assert_close(mean, 2.0 / PI * (1.0 - 2e-5) - 8e-6, 1e-5, 0.0);
    // The amplifier output is one diode drop outside the output: −0.6 V while D1 conducts.
    let v_o = r.voltage(o);
    let k = r.times.iter().position(|t| *t >= 0.25 / f).unwrap();
    assert_close(v_o[k], -0.6, 1e-3, 0.0);
}

/// Power balance with controlled sources (`circuit::losses`, [`PowerBalance`]): a controlled
/// source and an amplifier output deliver power from a supply outside the circuit, so they
/// count as sources.
///
/// VCCS: 1 V peak at 1 kHz over R_c = 1 kΩ controls g_m = 2 mS into R = 1 kΩ ∥ C = 159.155 nF
/// (ω·R·C = 1). Periodic steady state (phasors): the control source delivers V̂²/(2·R_c) =
/// 0.5 mW; the VCCS delivers (g_m·V̂)²/2·Re Z with Re Z = R/(1 + (ω·R·C)²) = 500 Ω: 1 mW,
/// all of it dissipated in R. No net stored energy over a period.
///
/// Integrated with rel_tol 1e-7 and h ≤ T/200 (fourth-order steps: the circuit has no
/// switches). Limit 1e-6 relative, ten times the integration tolerance; a wrong bookkeeping of
/// the VCCS would be off by two thirds.
///
/// [`PowerBalance`]: jouleon_core::circuit::losses::PowerBalance
#[test]
fn power_balance_counts_a_vccs_as_a_source() {
    let (f, r, gm) = (1e3, 1e3, 2e-3);
    let cap = 1.0 / (2.0 * PI * f * r);
    let mut c = Circuit::new();
    let (vc, out) = (c.add_node("c"), c.add_node("out"));
    c.voltage_source("V1", vc, GND, sine(1.0, f))
        .resistor("RC", vc, GND, 1e3)
        .vccs("G1", GND, out, [vc, GND], gm)
        .resistor("R", out, GND, r)
        .capacitor("C", out, GND, cap, 0.0);
    let mut o = PeriodicOptions::new(PeriodicMode::Shooting, 1.0 / (200.0 * f));
    o.rel_tol = 1e-7;
    let s = periodic_steady_state(&c, 1.0 / f, None, &o).unwrap();
    let p = circuit_losses(&c, &s.waveforms, (0.0, 1.0 / f), &[], &[])
        .unwrap()
        .power;
    assert_close(p.p_sources, 1.5e-3, 1e-6, 0.0);
    assert_close(p.p_dissipated, 1.5e-3, 1e-6, 0.0);
    assert_close(p.p_stored, 0.0, 0.0, 1.5e-9);
    assert_close(p.residual, 0.0, 0.0, 1.5e-9);
    // Periodic state: v_C(0) of v = g_m·V̂·|Z|·sin(ωt − 45°) with |Z| = R/√2: −1 V.
    assert_close(s.x0[0], -1.0, 1e-6, 0.0);
}

/// Power balance with an ideal amplifier and a VCVS: inverting amplifier (R1 = 1 kΩ,
/// R2 = 4.7 kΩ, load 10 kΩ) with 1 V peak at 1 kHz, and a VCVS of gain 3 on the input
/// driving 2 kΩ. Averages over whole periods (P = V̂²/(2R)):
/// R1 0.5 mW, R2 (1 mA)²·4.7 kΩ/2 = 2.35 mW, RL (4.7 V)²/(2·10 kΩ) = 1.1045 mW,
/// VCVS load (3 V)²/(2·2 kΩ) = 2.25 mW; total 6.2045 mW, all delivered by the input source
/// (0.5 mW), the amplifier output (R2 and RL: 3.4545 mW) and the VCVS (2.25 mW).
///
/// The circuit is resistive, so the only error is the quadrature of v·i between the recorded
/// samples: the product of two linear interpolants of a sine is low by (ω·h)²/6 relative,
/// 1.6e-6 at h = T/2000; limit 1e-5 relative.
#[test]
fn power_balance_counts_amplifier_outputs_as_sources() {
    let f = 1e3;
    let mut c = Circuit::new();
    let (vin, n, out, e) = (
        c.add_node("in"),
        c.add_node("n"),
        c.add_node("out"),
        c.add_node("e"),
    );
    c.voltage_source("V1", vin, GND, sine(1.0, f))
        .resistor("R1", vin, n, 1e3)
        .resistor("R2", n, out, 4.7e3)
        .op_amp("U1", out, GND, [GND, n])
        .resistor("RL", out, GND, 10e3)
        .vcvs("E1", e, GND, [vin, GND], 3.0)
        .resistor("RE", e, GND, 2e3);
    let t_stop = 2.0 / f;
    let r = c
        .switching_transient(&SwitchingOptions::new(t_stop, 1.0 / (2000.0 * f)), None)
        .unwrap();
    let p = circuit_losses(&c, &r, (0.0, t_stop), &[], &[])
        .unwrap()
        .power;
    assert_close(p.p_dissipated, 6.2045e-3, 1e-5, 0.0);
    assert_close(p.p_sources, 6.2045e-3, 1e-5, 0.0);
    assert_close(p.residual, 0.0, 0.0, 6.2045e-8);
    let avg = |name: &str| {
        let j = c.elements.iter().position(|x| x.name == name).unwrap();
        r.average_power(&c, j, 0.0, t_stop).unwrap()
    };
    // Element power v·i is negative for an element that delivers power.
    assert_close(avg("U1"), -3.4545e-3, 1e-5, 0.0);
    assert_close(avg("E1"), -2.25e-3, 1e-5, 0.0);
    assert_close(avg("V1"), -0.5e-3, 1e-5, 0.0);
}
