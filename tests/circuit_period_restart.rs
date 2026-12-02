//! Switching engine: every multiple of `SwitchingOptions::t_break` restarts the integration as
//! a run that starts there, so a run over two periods equals two one-period runs (the map
//! x(T; x₀) that shooting iterates is the same function as the check run's second period).

use jouleon_core::circuit::{Circuit, NodeId, Pwm, SwitchingOptions, Waveform};

/// Half bridge (48 V) into a series resonant tank (L = 10 µH, C = 100 nF, f_r = 159 kHz) with
/// a diode bridge into 10 V, driven at 180 kHz: sinusoidal currents, so the step control and
/// not h_max sets most steps, and diode events inside the period.
fn resonant_rectifier() -> (Circuit, f64) {
    let f = 180e3;
    let g = NodeId::GROUND;
    let mut c = Circuit::new();
    let (p, a, x, y, o) = (
        c.add_node("p"),
        c.add_node("a"),
        c.add_node("x"),
        c.add_node("y"),
        c.add_node("o"),
    );
    let hs = Pwm::new(f, 0.5);
    c.voltage_source("V_in", p, g, Waveform::Dc { value: 48.0 })
        .switch("HS", p, a, 0.01, 1e9, hs.clone())
        .switch("LS", a, g, 0.01, 1e9, hs.complement())
        .inductor("L", a, x, 10e-6, 0.0)
        .capacitor("C", x, y, 100e-9, 0.0)
        .diode("D1", y, o, 0.01, 1e9, 0.0)
        .diode("D2", g, y, 0.01, 1e9, 0.0)
        .resistor("R_y", y, g, 1e4)
        .voltage_source("V_out", o, g, Waveform::Dc { value: 10.0 });
    (c, 1.0 / f)
}

#[test]
fn two_period_run_equals_two_one_period_runs() {
    let (c, t) = resonant_rectifier();
    let opts = |periods: f64| SwitchingOptions {
        t_break: t,
        record_from: f64::INFINITY,
        ..SwitchingOptions::new(periods * t, t / 100.0)
    };
    // Start from the state after a start-up transient, so that the periods carry diode events.
    let x0 = c
        .switching_transient(&opts(20.0), None)
        .unwrap()
        .final_state;
    let one = |x: &[f64]| c.switching_transient(&opts(1.0), Some(x)).unwrap();
    let r1 = one(&x0);
    assert!(r1.steps_rejected > 0, "the step control must act");
    let x2 = one(&r1.final_state).final_state;
    let both = c
        .switching_transient(&opts(2.0), Some(&x0))
        .unwrap()
        .final_state;
    let scale = x0.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    for (a, b) in both.iter().zip(&x2) {
        // Same steps and events: only the rounding of the absolute time differs.
        assert!((a - b).abs() <= 1e-12 * scale, "{both:?} vs {x2:?}");
    }
}
