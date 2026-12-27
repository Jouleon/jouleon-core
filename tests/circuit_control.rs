//! Verification of the sampled closed loop ([`jouleon_core::circuit::control`]) against closed
//! forms that are written out in each test: the discrete-time closed loop of a buck converter
//! with a constant output voltage (a first-order plant whose sampled model is exact), the
//! timing of samples, delay and duty register, and the equality with the open-loop run.

mod common;

use common::assert_close;
use jouleon_core::circuit::{
    Circuit, Control, ControlLoop, ControlSample, ControlSignal, DutyOutput, NodeId, Pwm,
    SwitchingOptions, Waveform,
};
use jouleon_core::{Error, Result};

const G: NodeId = NodeId::GROUND;
const R_OFF: f64 = 1e9;

fn go(_: jouleon_core::circuit::Progress) -> Control {
    Control::Continue
}

/// Phase leg of ideal switches at `v_in` (V) with an inductor `l` (H) into a stiff voltage
/// `v_o` (V). In one period of length T with duty d the current changes by exactly
/// (d·V_in − V_o)·T/L, whatever the pulse position.
fn leg(v_in: f64, v_o: f64, l: f64, pwm: &Pwm) -> Circuit {
    let mut c = Circuit::new();
    let (n_in, sw, out) = (c.add_node("in"), c.add_node("sw"), c.add_node("out"));
    c.voltage_source("Vin", n_in, G, Waveform::Dc { value: v_in })
        .switch("HS", n_in, sw, 0.0, R_OFF, pwm.clone())
        .switch("LS", sw, G, 0.0, R_OFF, pwm.complement())
        .inductor("L", sw, out, l, 0.0)
        .voltage_source("Vo", out, G, Waveform::Dc { value: v_o });
    c
}

fn current_loop(t_sample: f64, t_delay: f64) -> ControlLoop {
    let mut l = ControlLoop::new(t_sample);
    l.t_delay = t_delay;
    l.inputs = vec![ControlSignal::Current {
        element: "L".into(),
    }];
    l.outputs = vec![DutyOutput {
        gates: vec!["HS".into(), "LS".into()],
        initial: None,
    }];
    l
}

/// Digital proportional current control with one period of delay:
/// d_{k+1} = D0 + K·(I_ref − i_k), i_{k+1} = i_k + (d_k·V_in − V_o)·T/L with D0 = V_o/V_in.
/// With e_k = I_ref − i_k and a = K·V_in·T/L: e_{k+1} = e_k − a·e_{k−1}
/// (Buso & Mattavelli, 2nd ed., §3.2: characteristic equation z² − z + a = 0; a = 1/4 gives the
/// double pole z = 1/2, a = 1 is the stability limit with |z| = 1).
/// Expected values from this recursion, not from the simulation.
#[test]
fn proportional_current_loop_follows_the_discrete_closed_form() {
    let (v_in, v_o, l, f) = (48.0, 12.0, 47e-6, 100e3);
    let (t, i_ref) = (1.0 / f, 2.0);
    let d0 = v_o / v_in;
    let c = leg(v_in, v_o, l, &Pwm::new(f, d0));
    for a in [0.25, 0.1, 0.6] {
        let k_p = a * l / (v_in * t);
        let n = 40;
        let mut ctl = |s: &ControlSample, d: &mut [f64]| -> Result<()> {
            d[0] = d0 + k_p * (i_ref - s.inputs[0]);
            Ok(())
        };
        let opts = SwitchingOptions::new((n as f64 + 0.5) * t, t / 20.0);
        let r = c
            .switching_transient_controlled(&opts, None, &current_loop(t, t), &mut ctl, &mut go)
            .unwrap();
        assert_eq!(r.trace.times.len(), n + 1);
        let (mut e_prev, mut e) = (0.0, i_ref);
        for k in 0..=n {
            assert_close(r.trace.times[k], k as f64 * t, 0.0, 1e-15);
            assert_close(r.trace.inputs[0][k], i_ref - e, 0.0, 1e-7);
            assert_close(r.trace.duties[0][k], d0 + k_p * e, 0.0, 1e-7);
            // The initial duty D0 acts in period 0 (e_{-1} = 0).
            (e_prev, e) = (e, e - a * e_prev);
        }
        // a = 1/4: closed form of the double pole, e_k = I_ref·(1 + k)·2^(−k).
        if a == 0.25 {
            for k in [1usize, 5, 12] {
                let e_k = i_ref * (1.0 + k as f64) * 0.5f64.powi(k as i32);
                assert_close(i_ref - r.trace.inputs[0][k], e_k, 0.0, 1e-7);
            }
        }
    }
}

/// Without delay the duty acts in the period of its sample: e_{k+1} = (1 − a)·e_k; a = 1 is the
/// dead-beat controller, which reaches the set point after exactly one period.
#[test]
fn dead_beat_without_delay_settles_in_one_period() {
    let (v_in, v_o, l, f) = (48.0, 12.0, 47e-6, 100e3);
    let (t, i_ref) = (1.0 / f, 3.0);
    let d0 = v_o / v_in;
    let c = leg(v_in, v_o, l, &Pwm::new(f, d0));
    for a in [1.0, 0.5] {
        let k_p = a * l / (v_in * t);
        let mut ctl = |s: &ControlSample, d: &mut [f64]| -> Result<()> {
            d[0] = d0 + k_p * (i_ref - s.inputs[0]);
            Ok(())
        };
        let opts = SwitchingOptions::new(10.5 * t, t / 20.0);
        let r = c
            .switching_transient_controlled(&opts, None, &current_loop(t, 0.0), &mut ctl, &mut go)
            .unwrap();
        for k in 0..=10 {
            let e = i_ref * (1.0f64 - a).powi(k);
            assert_close(r.trace.inputs[0][k as usize], i_ref - e, 0.0, 1e-7);
        }
    }
}

/// A controller that returns the fixed duty gives the open-loop run: same events and the same
/// final state, also with dead time, body diodes, a phase shift and samples between the edges
/// (extra breakpoints change the steps, so the tolerance is that of the step control).
#[test]
fn constant_duty_reproduces_the_open_loop_run() {
    let f = 200e3;
    let t = 1.0 / f;
    let pwm = Pwm {
        t_dead: 60e-9,
        phase: 0.2,
        ..Pwm::new(f, 0.3)
    };
    let mut c = Circuit::new();
    let (n_in, sw, out) = (c.add_node("in"), c.add_node("sw"), c.add_node("out"));
    c.voltage_source("Vin", n_in, G, Waveform::Dc { value: 48.0 })
        .mosfet("HS", n_in, sw, 3e-3, 1e6, pwm.clone(), 1e-3, 0.7)
        .mosfet("LS", sw, G, 3e-3, 1e6, pwm.complement(), 1e-3, 0.7)
        .inductor("L", sw, out, 4.7e-6, 0.0)
        .capacitor("C", out, G, 100e-6, 10.0)
        .resistor("R", out, G, 1.0);
    let opts = SwitchingOptions {
        rel_tol: 1e-7,
        ..SwitchingOptions::new(20.0 * t, t / 40.0)
    };
    let open = c.switching_transient(&opts, None).unwrap();
    for (offset, delay) in [(0.0, 0.0), (0.37, 1.0)] {
        let mut l = current_loop(t, delay * t);
        l.t_offset = offset * t;
        let mut ctl = |_: &ControlSample, d: &mut [f64]| -> Result<()> {
            d[0] = 0.3;
            Ok(())
        };
        let r = c
            .switching_transient_controlled(&opts, None, &l, &mut ctl, &mut go)
            .unwrap()
            .waveforms;
        for (a, b) in r.final_state.iter().zip(&open.final_state) {
            assert_close(*a, *b, 1e-5, 0.0);
        }
        assert_eq!(r.events.len(), open.events.len());
        for (a, b) in r.events.iter().zip(&open.events) {
            assert_eq!((a.element, a.on), (b.element, b.on));
            assert_close(a.t, b.t, 0.0, 1e-6 * t);
        }
    }
}

/// A sampling instant closer to a switching edge than the time resolution does not swallow the
/// edge: with an untouched duty the leg switches as often as the open-loop run and ends at the
/// same current. The cases put the sample just before and just after an edge, and on it up to
/// rounding (t_offset = phase + duty). Tolerance: a moved edge changes i by V·Δt/L, at
/// Δt = 1e-7·T that is 1e-6 A per edge.
#[test]
fn a_sample_next_to_an_edge_does_not_swallow_it() {
    let (f, t) = (100e3, 1e-5);
    let cases = [
        (0.0, 0.25, 0.25 - 5e-8),
        (0.0, 0.25, 0.25 + 5e-8),
        (0.0, 0.25, 0.25 - 2e-7),
        (0.2, 0.3, 0.5),
        (0.37, 0.45, 0.82),
        (0.1, 0.2, 0.3),
        (0.3, 0.3, 0.6),
        (0.15, 0.6, 0.75),
        (0.7, 0.1, 0.8),
    ];
    for (phase, duty, offset) in cases {
        let pwm = Pwm {
            phase,
            ..Pwm::new(f, duty)
        };
        let c = leg(48.0, 48.0 * duty, 47e-6, &pwm);
        let opts = SwitchingOptions::new(50.5 * t, t / 20.0);
        let open = c.switching_transient(&opts, None).unwrap();
        let mut l = current_loop(t, t);
        l.t_offset = offset * t;
        let mut ctl = |_: &ControlSample, _: &mut [f64]| -> Result<()> { Ok(()) };
        let r = c
            .switching_transient_controlled(&opts, None, &l, &mut ctl, &mut go)
            .unwrap()
            .waveforms;
        let what = format!("phase {phase}, duty {duty}, offset {offset}");
        assert_eq!(r.events.len(), open.events.len(), "{what}");
        for (a, b) in r.final_state.iter().zip(&open.final_state) {
            assert!((a - b).abs() < 1e-4, "{what}: {a} A, open loop {b} A");
        }
    }
}

/// The same for a gate the loop does not control: S3 (duty 0.4) turns off at 0.4 T of every
/// period although a sample of the loop of S1 lies 5e-10·T before that edge.
#[test]
fn a_sample_next_to_an_edge_of_another_gate_does_not_swallow_it() {
    let (f, t) = (100e3, 1e-5);
    let mut c = Circuit::new();
    let (a, b, d) = (c.add_node("a"), c.add_node("b"), c.add_node("d"));
    c.voltage_source("V", a, G, Waveform::Dc { value: 10.0 })
        .inductor("L", a, G, 1e-3, 0.0)
        .switch("S1", a, b, 0.0, R_OFF, Pwm::new(f, 0.7))
        .resistor("R1", b, G, 10.0)
        .switch("S3", a, d, 0.0, R_OFF, Pwm::new(f, 0.4))
        .resistor("R3", d, G, 10.0);
    let mut l = ControlLoop::new(t);
    l.t_offset = (0.4 - 5e-10) * t;
    l.outputs = vec![DutyOutput {
        gates: vec!["S1".into()],
        initial: None,
    }];
    let mut ctl = |_: &ControlSample, _: &mut [f64]| -> Result<()> { Ok(()) };
    let r = c
        .switching_transient_controlled(
            &SwitchingOptions::new(3.5 * t, t / 10.0),
            None,
            &l,
            &mut ctl,
            &mut go,
        )
        .unwrap()
        .waveforms;
    let s3 = c.elements.iter().position(|e| e.name == "S3").unwrap();
    let off: Vec<f64> = r
        .events
        .iter()
        .filter(|e| e.element == s3 && !e.on)
        .map(|e| e.t / t)
        .collect();
    assert_eq!(off.len(), 4, "{off:?}");
    for (k, e) in off.iter().enumerate() {
        assert_close(*e, k as f64 + 0.4, 0.0, 1e-7);
    }
}

/// Voltage control of a buck converter, a second-order plant: PI controller, sample at the
/// period start, one period of delay, start from zero, 200 periods.
///
/// Expected: the exact solution of the piecewise affine circuit. Between two edges x = (i, v)
/// follows x' = A·x + b with A = [[−r/L, −1/L], [1/C, −1/(R·C)]] and b = (V/L, 0), V = V_in or
/// 0, so x(t) = x∞ + e^(A·t)·(x(0) − x∞) with x∞ = V/(R + r)·(1, R); the matrix exponential is
/// that of a 2×2 matrix with complex eigenvalues α ± jβ:
/// e^(A·t) = e^(α·t)·(cos βt·I + sin βt/β·(A − α·I)). The controller is written again here.
/// Tolerance: the trapezoidal rule is of second order in h_max, so a four times smaller step has
/// to reduce the deviation at least by 8 (exact: 16).
#[test]
fn buck_with_pi_voltage_control_converges_to_the_exact_solution() {
    let (v_in, r_on, l, cap, r_load, f) = (48.0_f64, 10e-3, 47e-6, 100e-6, 2.0, 100e3);
    let t = 1.0 / f;
    let pi = |v: f64, integral: &mut f64| -> f64 {
        let e = 12.0 - v;
        *integral = (*integral + 20.0 * t * e).clamp(0.0, 0.9);
        (*integral + 2e-3 * e).clamp(0.0, 0.9)
    };

    // Exact samples of v at k·T.
    let (a11, a12, a21, a22): (f64, f64, f64, f64) =
        (-r_on / l, -1.0 / l, 1.0 / cap, -1.0 / (r_load * cap));
    let alpha = 0.5 * (a11 + a22);
    let beta: f64 = (a11 * a22 - a12 * a21 - alpha * alpha).sqrt();
    let advance = |x: [f64; 2], v: f64, dt: f64| -> [f64; 2] {
        let i_end = v / (r_load + r_on);
        let end = [i_end, i_end * r_load];
        let d = [x[0] - end[0], x[1] - end[1]];
        let (g, c, s) = (
            (alpha * dt).exp(),
            (beta * dt).cos(),
            (beta * dt).sin() / beta,
        );
        [
            end[0] + g * (c * d[0] + s * ((a11 - alpha) * d[0] + a12 * d[1])),
            end[1] + g * (c * d[1] + s * (a21 * d[0] + (a22 - alpha) * d[1])),
        ]
    };
    let (mut x, mut integral, mut duty) = ([0.0, 0.0], 0.0, 0.0);
    let mut exact = Vec::new();
    for _ in 0..200 {
        exact.push(x[1]);
        let next = pi(x[1], &mut integral);
        x = advance(x, v_in, duty * t);
        x = advance(x, 0.0, (1.0 - duty) * t);
        duty = next;
    }

    let mut c = Circuit::new();
    let (n_in, sw, out) = (c.add_node("in"), c.add_node("sw"), c.add_node("out"));
    let pwm = Pwm::new(f, 0.5);
    c.voltage_source("Vin", n_in, G, Waveform::Dc { value: v_in })
        .switch("HS", n_in, sw, r_on, 1e9, pwm.clone())
        .switch("LS", sw, G, r_on, 1e9, pwm.complement())
        .inductor("L", sw, out, l, 0.0)
        .capacitor("C", out, G, cap, 0.0)
        .resistor("R", out, G, r_load);
    let mut spec = ControlLoop::new(t);
    spec.inputs = vec![ControlSignal::Voltage { a: out, b: G }];
    spec.outputs = vec![DutyOutput {
        gates: vec!["HS".into(), "LS".into()],
        initial: Some(0.0),
    }];
    let deviation = |h_max: f64| -> f64 {
        let mut integral = 0.0;
        let mut ctl = |s: &ControlSample, d: &mut [f64]| -> Result<()> {
            d[0] = pi(s.inputs[0], &mut integral);
            Ok(())
        };
        let opts = SwitchingOptions {
            // Loose, so that h_max alone sets the step.
            rel_tol: 1e-2,
            ..SwitchingOptions::new(199.5 * t, h_max)
        };
        let r = c
            .switching_transient_controlled(&opts, None, &spec, &mut ctl, &mut go)
            .unwrap();
        let v = &r.trace.inputs[0];
        assert_eq!(v.len(), exact.len());
        v.iter()
            .zip(&exact)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    };
    let (coarse, fine) = (deviation(t / 20.0), deviation(t / 80.0));
    assert!(coarse < 5e-5, "{coarse} V at h = T/20");
    assert!(fine < coarse / 8.0, "{fine} V at T/80, {coarse} V at T/20");
}

/// Timing: the sample at t_k = t_off + k·T_s is the linear ramp i(t) = V·t/L at that instant,
/// sampling slower than the carrier holds the duty, and a result acts from the first period
/// start at or after t_k + t_delay. The controller returns 0.2 + 0.1·k, so each pulse width
/// names the sample it came from.
#[test]
fn samples_delay_and_duty_register_have_the_documented_timing() {
    let f = 100e3;
    let t = 1.0 / f;
    let mut c = Circuit::new();
    let (a, b) = (c.add_node("a"), c.add_node("b"));
    // Ramp: 10 V on 1 mH. Switch S1 only carries the pulse pattern.
    c.voltage_source("V", a, G, Waveform::Dc { value: 10.0 })
        .inductor("L", a, G, 1e-3, 0.0)
        .switch("S1", a, b, 0.0, R_OFF, Pwm::new(f, 0.5))
        .resistor("R", b, G, 10.0);
    let mut l = ControlLoop::new(2.0 * t);
    l.t_offset = 0.3 * t;
    l.t_delay = 0.9 * t;
    l.inputs = vec![
        ControlSignal::Current {
            element: "L".into(),
        },
        ControlSignal::Voltage { a: G, b: a },
    ];
    l.outputs = vec![DutyOutput {
        gates: vec!["S1".into()],
        initial: Some(0.0),
    }];
    let mut ctl = |s: &ControlSample, d: &mut [f64]| -> Result<()> {
        d[0] = 0.2 + 0.1 * s.index as f64;
        Ok(())
    };
    let r = c
        .switching_transient_controlled(
            &SwitchingOptions::new(8.0 * t, t / 10.0),
            None,
            &l,
            &mut ctl,
            &mut go,
        )
        .unwrap();
    for (k, &tk) in r.trace.times.iter().enumerate() {
        assert_close(tk, (0.3 + 2.0 * k as f64) * t, 0.0, 1e-15);
        assert_close(r.trace.inputs[0][k], 10.0 * tk / 1e-3, 1e-9, 0.0);
        assert_close(r.trace.inputs[1][k], -10.0, 1e-12, 0.0);
    }
    assert_eq!(r.trace.times.len(), 4);
    // Results at 1.2, 3.2, 5.2, 7.2 T: loaded at 2, 4, 6 T (8 T is the end). Periods 0 and 1
    // keep the initial duty 0: no pulse.
    let edges: Vec<(f64, bool)> = r.waveforms.events.iter().map(|e| (e.t / t, e.on)).collect();
    let expected = [
        (2.0, true),
        (2.2, false),
        (3.0, true),
        (3.2, false),
        (4.0, true),
        (4.3, false),
        (5.0, true),
        (5.3, false),
        (6.0, true),
        (6.4, false),
        (7.0, true),
        (7.4, false),
    ];
    assert_eq!(edges.len(), expected.len(), "{edges:?}");
    for (e, x) in edges.iter().zip(expected) {
        assert_close(e.0, x.0, 0.0, 1e-9);
        assert_eq!(e.1, x.1);
    }
}

/// A sample on a switching edge is the value before the edge: the switch node of the leg at
/// every period start is still at 0 V (low side on), although the high side turns on there.
#[test]
fn a_sample_on_an_edge_is_the_left_limit() {
    let (f, t) = (100e3, 1e-5);
    let c = leg(48.0, 12.0, 47e-6, &Pwm::new(f, 0.25));
    let mut l = current_loop(t, t);
    l.inputs = vec![ControlSignal::Voltage {
        a: c.node("sw").unwrap(),
        b: G,
    }];
    let mut ctl = |_: &ControlSample, _: &mut [f64]| -> Result<()> { Ok(()) };
    let opts = SwitchingOptions::new(5.5 * t, t / 10.0);
    let r = c
        .switching_transient_controlled(&opts, None, &l, &mut ctl, &mut go)
        .unwrap();
    assert_eq!(r.trace.inputs[0].len(), 6);
    for v in &r.trace.inputs[0][1..] {
        assert_close(*v, 0.0, 0.0, 1e-6);
    }
    // Untouched duties keep the initial value.
    assert!(r.trace.duties[0].iter().all(|&d| d == 0.25));
}

/// Saturated duties: 0 keeps the high side off and 1 the low side, so the inductor current is
/// one straight line, i = (V_in − V_o)·t/L or −V_o·t/L (volt-second balance), without events
/// after the start.
#[test]
fn saturated_duty_keeps_the_leg_in_one_state() {
    let (v_in, v_o, l, f) = (48.0, 12.0, 47e-6, 100e3);
    let t = 1.0 / f;
    let pwm = Pwm {
        t_dead: 100e-9,
        ..Pwm::new(f, 0.25)
    };
    let c = leg(v_in, v_o, l, &pwm);
    for (d, v_l) in [
        (0.0_f64, -v_o),
        (1.0, v_in - v_o),
        (-5.0, -v_o),
        (9.0, v_in - v_o),
    ] {
        let mut spec = current_loop(t, 0.0);
        spec.outputs[0].initial = Some(d.clamp(0.0, 1.0));
        let mut ctl = |_: &ControlSample, x: &mut [f64]| -> Result<()> {
            x[0] = d;
            Ok(())
        };
        // After the dead time of the first turn-on (from t = 0.01 T on) there is one state.
        let opts = SwitchingOptions {
            t_start: 0.0,
            ..SwitchingOptions::new(4.0 * t, t / 10.0)
        };
        let r = c
            .switching_transient_controlled(&opts, None, &spec, &mut ctl, &mut go)
            .unwrap()
            .waveforms;
        let i = r.current(&c, "L").unwrap();
        let (i1, i2) = (r.value_at(i, t), r.value_at(i, 4.0 * t));
        assert_close(i2 - i1, v_l * 3.0 * t / l, 1e-6, 0.0);
        assert!(r.events.iter().all(|e| e.t < t), "{:?}", r.events);
    }
}

#[test]
fn invalid_loops_and_controller_errors_are_reported() {
    let f = 100e3;
    let t = 1.0 / f;
    let c = leg(48.0, 12.0, 47e-6, &Pwm::new(f, 0.25));
    let opts = SwitchingOptions::new(3.0 * t, t / 10.0);
    let ok = current_loop(t, t);
    assert!(ok.validate(&c).is_ok());
    type Change = fn(&mut ControlLoop);
    let changes: [Change; 12] = [
        |l| l.t_sample = 0.0,
        |l| l.t_sample = f64::NAN,
        |l| l.t_offset = l.t_sample,
        |l| l.t_delay = -1e-6,
        |l| l.t_delay = f64::INFINITY,
        |l| l.outputs.clear(),
        |l| l.outputs[0].gates.clear(),
        |l| l.outputs[0].gates.push("nope".into()),
        |l| l.outputs[0].gates.push("L".into()),
        |l| l.outputs[0].gates.push("HS".into()),
        |l| l.outputs[0].initial = Some(1.5),
        |l| {
            l.inputs = vec![ControlSignal::Current {
                element: "nope".into(),
            }]
        },
    ];
    for (k, change) in changes.iter().enumerate() {
        let mut l = ok.clone();
        change(&mut l);
        assert!(
            matches!(l.validate(&c), Err(Error::InvalidParameter(_))),
            "change {k}"
        );
    }
    let mut l = ok.clone();
    l.inputs = vec![ControlSignal::Voltage { a: NodeId(9), b: G }];
    assert!(l.validate(&c).is_err());
    let mut sine = c.clone();
    sine.elements[1].kind = jouleon_core::circuit::ElementKind::Switch {
        r_on: 0.0,
        r_off: R_OFF,
        gate: Pwm::sine(f, 0.5, 50.0, 0.0),
    };
    assert!(ok.validate(&sine).is_err());

    let mut fail = |s: &ControlSample, _: &mut [f64]| -> Result<()> {
        if s.index == 2 {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    };
    assert_eq!(
        c.switching_transient_controlled(&opts, None, &ok, &mut fail, &mut go)
            .unwrap_err(),
        Error::Cancelled
    );
    let mut nan = |_: &ControlSample, d: &mut [f64]| -> Result<()> {
        d[0] = f64::NAN;
        Ok(())
    };
    assert!(matches!(
        c.switching_transient_controlled(&opts, None, &ok, &mut nan, &mut go),
        Err(Error::NonFinite(_))
    ));
}

/// The trace of the controller counts as stored values too, also when no waveform is recorded.
#[test]
fn more_samples_than_the_memory_limit_are_refused() {
    let c = leg(48.0, 12.0, 47e-6, &Pwm::new(100e3, 0.25));
    let opts = SwitchingOptions {
        record_from: 100.0,
        ..SwitchingOptions::new(100.0, 1e-5)
    };
    let spec = current_loop(1e-6, 0.0);
    let mut law =
        |_: &ControlSample<'_>, _: &mut [f64]| -> Result<()> { panic!("no sample must be taken") };
    let e = c
        .switching_transient_controlled(&opts, None, &spec, &mut law, &mut go)
        .unwrap_err();
    assert!(
        matches!(&e, Error::InvalidParameter(m) if m.contains("stored values")),
        "{e}"
    );
}
