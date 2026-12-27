//! Circuits in which only inductors, windings and current sources connect a node to the rest, against
//! closed forms or the circuit with the inductances put together.

use jouleon_core::circuit::{
    Circuit, NodeId, Pwm, SwitchingOptions, SwitchingResult, TransformerWinding, Waveform,
};

const GND: NodeId = NodeId::GROUND;

fn dc(value: f64) -> Waveform {
    Waveform::Dc { value }
}

fn run(c: &Circuit, t_stop: f64, h_max: f64) -> SwitchingResult {
    c.switching_transient(&SwitchingOptions::new(t_stop, h_max), None)
        .unwrap()
}

/// 10 V on 1 Ω and two inductors of 2 mH and 3 mH in series: i = 10·(1 − e^(−t/5 ms)), and each
/// inductor has its part of the voltage.
#[test]
fn two_inductors_in_series() {
    let mut c = Circuit::new();
    let [a, b, d] = ["a", "b", "d"].map(|n| c.add_node(n));
    c.voltage_source("V", a, GND, dc(10.0))
        .inductor("L1", a, b, 2e-3, 0.0)
        .inductor("L2", b, d, 3e-3, 0.0)
        .resistor("R", d, GND, 1.0);
    let r = run(&c, 10e-3, 50e-6);
    let (i1, i2) = (r.current(&c, "L1").unwrap(), r.current(&c, "L2").unwrap());
    let v = r.voltage(b);
    for (k, t) in r.times.iter().enumerate() {
        let i = 10.0 * (1.0 - (-t / 5e-3f64).exp());
        assert!((i1[k] - i).abs() < 1e-3 && (i2[k] - i).abs() < 1e-3);
        // v_b = 10 V − 2/5 of the inductor voltage 10 V − i·R.
        assert!(
            (v[k] - (10.0 - 0.4 * (10.0 - i))).abs() < 1e-3,
            "{t}: {}",
            v[k]
        );
    }
}

/// The currents 10 A and 0 A cannot flow through the same line. The flux linkage 2 mH·10 A stays:
/// both carry 4 A at once.
#[test]
fn start_currents_that_disagree_keep_the_flux() {
    let mut c = Circuit::new();
    let [b, d] = ["b", "d"].map(|n| c.add_node(n));
    c.inductor("L1", GND, b, 2e-3, 10.0)
        .inductor("L2", b, d, 3e-3, 0.0)
        .resistor("R", d, GND, 1.0);
    let r = run(&c, 1e-3, 10e-6);
    assert!(r.start_redistributed);
    for name in ["L1", "L2"] {
        let i = r.current(&c, name).unwrap();
        assert!((i[0] - 4.0).abs() < 1e-5, "{name}: {}", i[0]);
        let end = 4.0 * (-0.2f64).exp();
        assert!((i[i.len() - 1] - end).abs() < 1e-3);
    }
}

/// A current source with a jump in series with an inductor: its current jumps with it. A sine source
/// gives v = L·di/dt.
#[test]
fn a_current_source_in_series_with_an_inductor() {
    let build = |w: Waveform| {
        let mut c = Circuit::new();
        let [a, b] = ["a", "b"].map(|n| c.add_node(n));
        c.current_source("I", GND, a, w)
            .inductor("L", a, b, 1e-3, 0.0)
            .resistor("R", b, GND, 2.0);
        (c, a)
    };
    let (c, _) = build(Waveform::Step {
        v0: 0.0,
        v1: 3.0,
        t0: 1e-4,
    });
    let r = run(&c, 2e-4, 1e-5);
    let i = r.current(&c, "L").unwrap();
    assert!(i[0].abs() < 1e-9 && (i[i.len() - 1] - 3.0).abs() < 1e-6);
    let w = 2.0 * std::f64::consts::PI * 1e3;
    let (c, a) = build(Waveform::Sine {
        offset: 0.0,
        amplitude: 2.0,
        f: 1e3,
        phase: 0.0,
    });
    let r = run(&c, 2e-3, 1e-5);
    let v = r.voltage(a);
    for (k, t) in r.times.iter().enumerate() {
        let want = 4.0 * (w * t).sin() + 2.0 * w * 1e-3 * (w * t).cos();
        assert!((v[k] - want).abs() < 1e-3, "{t}: {} {want}", v[k]);
    }
}

/// Buck converter behind an inductor and a common-mode choke, without any path for a common-mode
/// current. Reference: one inductor with the sum of the inductances that the line current sees.
#[test]
fn a_converter_behind_a_common_mode_choke() {
    let (l_m, leak, l_f) = (1e-3, 2e-6, 4e-6);
    let build = |choke: bool| {
        let mut c = Circuit::new();
        let [q, x, p, n, sw, out] = ["q", "x", "p", "n", "sw", "out"].map(|k| c.add_node(k));
        c.voltage_source("V", q, GND, dc(100.0));
        if choke {
            c.inductor("Lf", q, x, l_f, 0.0).transformer(
                "Lcm",
                l_m,
                &[
                    TransformerWinding::new(x, p, 1.0, 0.05, leak),
                    TransformerWinding::new(GND, n, 1.0, 0.05, leak),
                ],
                None,
            );
        } else {
            c.inductor("Lf", q, x, l_f + 2.0 * leak, 0.0)
                .resistor("Rf", x, p, 0.1)
                .voltage_source("short", n, GND, dc(0.0));
        }
        c.capacitor("Ci", p, n, 10e-6, 100.0)
            .switch("S", p, sw, 10e-3, 1e8, Pwm::new(1e5, 0.4))
            .diode("D", n, sw, 20e-3, 1e8, 0.8)
            .inductor("L", sw, out, 50e-6, 8.0)
            .capacitor("C", out, n, 20e-6, 40.0)
            .resistor("R", out, n, 4.0);
        c
    };
    let (a, b) = (build(true), build(false));
    let (ra, rb) = (run(&a, 3e-4, 5e-8), run(&b, 3e-4, 5e-8));
    let ts: Vec<f64> = (1..300).map(|k| k as f64 * 1e-6 + 0.3e-6).collect();
    for name in ["Lf", "L"] {
        let ia = ra.interpolate_all(ra.current(&a, name).unwrap(), &ts);
        let ib = rb.interpolate_all(rb.current(&b, name).unwrap(), &ts);
        for (x, y) in ia.iter().zip(&ib) {
            assert!((x - y).abs() < 5e-3, "{name}: {x} {y}");
        }
    }
    let sum = ra.current(&a, "Lcm").unwrap().iter();
    for (x, y) in sum.zip(ra.current(&a, "Lcm.2").unwrap()) {
        assert!((x + y).abs() < 1e-9, "{x} {y}");
    }
}

/// A square wave of ±100 V at the primary, half of it at the secondary, which feeds 4 Ω through an
/// output inductor in series. With a large L_m the line sees L = 20 µH + L_σ2 + n²·L_σ1:
/// at the end of a half wave i = V/R·tanh(T·R/(4·L)).
#[test]
fn a_winding_in_series_with_an_output_inductor() {
    let mut c = Circuit::new();
    let [p, q, s, m, out] = ["p", "q", "s", "m", "out"].map(|k| c.add_node(k));
    let g = Pwm::new(1e5, 0.5);
    c.voltage_source("V+", p, GND, dc(100.0))
        .voltage_source("V-", q, GND, dc(-100.0))
        .switch("S1", p, s, 1e-6, 1e9, g.clone())
        .switch("S2", s, q, 1e-6, 1e9, g.complement())
        .transformer(
            "T",
            1.0,
            &[
                TransformerWinding::new(s, GND, 2.0, 0.0, 4e-6),
                TransformerWinding::new(m, GND, 1.0, 0.0, 1e-6),
            ],
            None,
        )
        .inductor("L", m, out, 20e-6, 0.0)
        .resistor("R", out, GND, 4.0);
    let r = run(&c, 1e-4, 5e-8);
    let want = 50.0 / 4.0 * (1e-5f64 * 4.0 / (4.0 * 22e-6)).tanh();
    let at = r.interpolate_all(r.current(&c, "L").unwrap(), &[9.5e-5 - 1e-12])[0];
    assert!((at / want - 1.0).abs() < 2e-3, "{at} {want}");
}
