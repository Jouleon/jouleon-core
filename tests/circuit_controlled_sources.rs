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
use jouleon_core::circuit::{
    Circuit, ElementKind, InitialCondition, IntegrationMethod, NodeId, OpAmpModel,
    SwitchingOptions, TransientOptions, Waveform,
};
use jouleon_core::Error;

const GND: NodeId = NodeId::GROUND;

fn dc(value: f64) -> Waveform {
    Waveform::Dc { value }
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
/// Adaptive engine with rel_tol 1e-6; limit 1e-4 of the final value at every recorded time.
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
        assert!(worst < 1e-4, "r_out = {r_out}: worst error {worst}");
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
