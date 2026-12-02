//! Verification of the switched-circuit transient (P4-CORE-02, issue #120) against closed
//! forms of ideal converters, written out in each test.

mod common;

use common::assert_close;
use jouleon_core::circuit::{Circuit, NodeId, Pwm, SwitchingOptions, Waveform};
use jouleon_core::Error;

const R_OFF: f64 = 1e6;

/// Ideal synchronous buck from start-up: 48 V, D = 0.25, 100 kHz, L = 45 µH, C = 250 µF,
/// R = 1.2 Ω, ideal switches (r_on = 0) with body diodes.
///
/// Closed forms (Erickson & Maksimović, 3rd ed., §2.2–2.4, volt-second and charge balance):
/// V_out = D·V_in = 12 V, avg I_L = V_out/R = 10 A, ΔI_L = (V_in − V_out)·D/(L·f_sw) = 2 A.
/// The output ripple ΔV ≈ ΔI/(8·f·C) = 10 mV changes the inductor volt-seconds: the mean of
/// v_C over the on-time lies ΔI·T·(1 − D)/(12·C) = 5 mV below V_out (integral of the
/// triangular capacitor charge), so ΔI_L is larger by 5 mV/36 V = 1.4e-4 relative; the
/// tolerance 1e-3 covers it. 2RC = 0.6 ms: after 8 ms (13 time constants) the start-up
/// transient is below 1e-5.
#[test]
fn ideal_buck_start_up_reaches_closed_form_steady_state() {
    let (v_in, d, f, l, c, r) = (48.0, 0.25, 100e3, 45e-6, 250e-6, 1.2);
    let t = 1.0 / f;
    let mut ck = Circuit::new();
    let (n_in, sw, out) = (ck.add_node("in"), ck.add_node("sw"), ck.add_node("out"));
    let g = NodeId::GROUND;
    let pwm = Pwm::new(f, d);
    ck.voltage_source("Vin", n_in, g, Waveform::Dc { value: v_in })
        .mosfet("HS", n_in, sw, 0.0, R_OFF, pwm.clone(), 0.0, 0.7)
        .mosfet("LS", sw, g, 0.0, R_OFF, pwm.complement(), 0.0, 0.7)
        .inductor("L", sw, out, l, 0.0)
        .capacitor("C", out, g, c, 0.0)
        .resistor("R", out, g, r);
    let t_stop = 800.0 * t;
    let opts = SwitchingOptions {
        record_from: t_stop - t,
        ..SwitchingOptions::new(t_stop, t / 40.0)
    };
    let res = ck.switching_transient(&opts, None).unwrap();
    let i_l = res.current(&ck, "L").unwrap();
    let (max, min) = i_l
        .iter()
        .fold((f64::MIN, f64::MAX), |(a, b), &x| (a.max(x), b.min(x)));
    let v_out = d * v_in;
    assert_close(max - min, (v_in - v_out) * d / (l * f), 1e-3, 0.0);
    let (ta, tb) = (t_stop - t, t_stop);
    assert_close(res.integrate(i_l, None, ta, tb) / t, v_out / r, 1e-3, 0.0);
    // Charge balance: avg i_C over a steady-state period is 0. The remaining start-up decay
    // e^(−13) of the 10 A step gives at most ~2e-5 A; tolerance 1e-4·I_out.
    let i_c = res.current(&ck, "C").unwrap();
    assert_close(
        res.integrate(i_c, None, ta, tb) / t,
        0.0,
        0.0,
        1e-4 * v_out / r,
    );
    // Gate events sit exactly on the edges k·T and (k + D)·T (breakpoints).
    for e in &res.events {
        let frac = (e.t / t).fract();
        let on_edge = [0.0, d, 1.0].iter().any(|x| (frac - x).abs() < 1e-9);
        assert!(on_edge, "event at {} T", e.t / t);
    }
}

/// Non-synchronous buck: ideal switch + ideal freewheeling diode (V_F0 = 0, r_on = 0); same
/// parameters as above, so I_peak = 10 + 1 = 11 A and I_valley = 9 A (CCM).
#[test]
fn freewheeling_diode_takes_over_at_switch_turn_off() {
    let (v_in, d, f, l, c, r) = (48.0, 0.25, 100e3, 45e-6, 250e-6, 1.2);
    let t = 1.0 / f;
    let mut ck = Circuit::new();
    let (n_in, sw, out) = (ck.add_node("in"), ck.add_node("sw"), ck.add_node("out"));
    let g = NodeId::GROUND;
    // Start near the steady state (12 V, valley current) to keep the run short.
    ck.voltage_source("Vin", n_in, g, Waveform::Dc { value: v_in })
        .switch("S", n_in, sw, 0.0, R_OFF, Pwm::new(f, d))
        .diode("D", g, sw, 0.0, R_OFF, 0.0)
        .inductor("L", sw, out, l, 9.0)
        .capacitor("C", out, g, c, 12.0)
        .resistor("R", out, g, r);
    let t_stop = 400.0 * t;
    let opts = SwitchingOptions {
        record_from: t_stop - 2.0 * t,
        ..SwitchingOptions::new(t_stop, t / 40.0)
    };
    let res = ck.switching_transient(&opts, None).unwrap();
    let (s, dd) = (1, 2);
    let s_off: Vec<_> = res
        .events
        .iter()
        .filter(|e| e.element == s && !e.on)
        .collect();
    assert!(!s_off.is_empty());
    for e in s_off {
        // The diode turns on at the same instant (zero steps later) with the same current.
        let d_on = res
            .events
            .iter()
            .find(|x| x.element == dd && x.on && x.t == e.t)
            .expect("diode turns on at the switch turn-off");
        assert_close(e.current, 11.0, 1e-3, 0.0);
        // Same current up to the off-state leakage of the switch and the diode, 2·V_in/R_off
        // = 96 µA (rel 1e-5).
        assert_close(d_on.current, e.current, 1e-5, 0.0);
        // Diode on-state voltage before: blocking −V_in; switch blocks V_in after.
        assert_close(d_on.voltage, -v_in, 1e-3, 0.0);
        assert_close(e.voltage, v_in, 1e-3, 0.0);
    }
    for e in res.events.iter().filter(|e| e.element == dd && !e.on) {
        assert_close(e.current, 9.0, 1e-3, 0.0);
    }
}

/// Half bridge with dead time, constant load current ±10 A out of the switch node: during
/// both dead times the body diode of the low side conducts for I > 0 and that of the high
/// side for I < 0 (the only path for the current; Mohan, Undeland, Robbins, *Power
/// Electronics*, 3rd ed., §8.6.3 "blanking time").
#[test]
fn dead_time_current_flows_in_the_correct_body_diode() {
    let (v_dc, f, td) = (100.0, 100e3, 0.5e-6);
    let t = 1.0 / f;
    for i_load in [10.0, -10.0] {
        let mut ck = Circuit::new();
        let (p, sw) = (ck.add_node("p"), ck.add_node("sw"));
        let g = NodeId::GROUND;
        let pwm = Pwm {
            t_dead: td,
            ..Pwm::new(f, 0.5)
        };
        ck.voltage_source("Vdc", p, g, Waveform::Dc { value: v_dc })
            .mosfet("HS", p, sw, 0.0, R_OFF, pwm.clone(), 0.0, 0.8)
            .mosfet("LS", sw, g, 0.0, R_OFF, pwm.complement(), 0.0, 0.8)
            .current_source("I", sw, g, Waveform::Dc { value: i_load });
        let res = ck
            .switching_transient(&SwitchingOptions::new(3.0 * t, t / 20.0), None)
            .unwrap();
        let hs_d = res.current(&ck, "HS.body").unwrap();
        let ls_d = res.current(&ck, "LS.body").unwrap();
        // Dead-time midpoints: after the high side turns off (0.5 T + td/2) and after the
        // low side turns off (T + td/2), in the second period.
        for tm in [1.5 * t + td / 2.0, 2.0 * t + td / 2.0] {
            let (ih, il) = (res.value_at(hs_d, tm), res.value_at(ls_d, tm));
            let v_sw = res.value_at(&res.voltage(sw), tm);
            // The diode carries the load current minus the off-state leakage of the other
            // three elements' R_off paths, ≤ 2·(V_dc + V_F0)/R_off = 202 µA (rel 2e-5).
            if i_load > 0.0 {
                assert_close(il, i_load, 5e-5, 0.0);
                assert_close(ih, 0.0, 0.0, 1e-3);
                assert_close(v_sw, -0.8, 1e-6, 0.0);
            } else {
                assert_close(ih, -i_load, 5e-5, 0.0);
                assert_close(il, 0.0, 0.0, 1e-3);
                assert_close(v_sw, v_dc + 0.8, 1e-6, 0.0);
            }
        }
    }
}

fn rc(tau: f64) -> Circuit {
    let mut ck = Circuit::new();
    let (a, b) = (ck.add_node("a"), ck.add_node("b"));
    let g = NodeId::GROUND;
    ck.voltage_source("V", a, g, Waveform::Dc { value: 1.0 })
        .resistor("R", a, b, 1e3)
        .capacitor("C", b, g, tau / 1e3, 0.0);
    ck
}

/// A time constant far below h_min cannot be resolved: StepTooSmall at t = 0.
#[test]
fn unresolvable_time_constant_returns_step_too_small() {
    let opts = SwitchingOptions {
        h_min: 1e-7,
        ..SwitchingOptions::new(1e-5, 1e-6)
    };
    match rc(1e-9).switching_transient(&opts, None) {
        Err(Error::StepTooSmall { t, h }) => assert!(t == 0.0 && h < 1e-7),
        other => panic!("expected StepTooSmall, got {other:?}"),
    }
}

/// RC charging v(t) = 1 − e^(−t/τ) (closed form): each halving of the LTE tolerance reduces
/// the largest error over the accepted points, with the order-2 slope.
#[test]
fn halving_lte_tolerance_reduces_error() {
    let tau = 1e-3;
    let err = |rel_tol: f64| {
        let opts = SwitchingOptions {
            rel_tol,
            abs_tol: 1e-12,
            ..SwitchingOptions::new(5.0 * tau, tau)
        };
        let ck = rc(tau);
        let res = ck.switching_transient(&opts, None).unwrap();
        let v = res.voltage(ck.node("b").unwrap());
        res.times
            .iter()
            .zip(&v)
            .map(|(t, v)| (v - (1.0 - (-t / tau).exp())).abs())
            .fold(0.0, f64::max)
    };
    let tols = [1e-4, 5e-5, 2.5e-5, 1.25e-5, 6.25e-6];
    let errs: Vec<f64> = tols.iter().map(|&t| err(t)).collect();
    for w in errs.windows(2) {
        assert!(
            w[1] < w[0],
            "error does not fall with the tolerance: {errs:?}"
        );
    }
    // Least-squares slope of ln(error) over ln(tol). The global error of a second-order method
    // under LTE control scales as tol^(2/3) (local error h³ ∝ tol, so h ∝ tol^(1/3), global
    // error ∝ h² ∝ tol^(2/3)); a first-order method would give 1/2. Measured 0.63 (errors
    // 2.7e-4 … 4.7e-5); the safety factor and the growth limit of the step control pull the
    // slope slightly below 2/3.
    let (xs, ys): (Vec<f64>, Vec<f64>) = tols
        .iter()
        .zip(&errs)
        .map(|(t, e)| (t.ln(), e.ln()))
        .unzip();
    let n = xs.len() as f64;
    let (mx, my) = (xs.iter().sum::<f64>() / n, ys.iter().sum::<f64>() / n);
    let slope = xs
        .iter()
        .zip(&ys)
        .map(|(x, y)| (x - mx) * (y - my))
        .sum::<f64>()
        / xs.iter().map(|x| (x - mx).powi(2)).sum::<f64>();
    assert!(
        (slope - 2.0 / 3.0).abs() < 0.1,
        "slope {slope}, errors {errs:?}"
    );
}

/// Switched RC (τ = 10 ns ≪ h_max = 1 µs) starting with a switch turn-on at t = 0: the error
/// control must resolve it with steps ≈ (12·rel_tol)^(1/3)·τ ≈ 1e-9 s, far above h_min =
/// 1e-10 s (regression: a shortened restart step once triggered a spurious StepTooSmall).
#[test]
fn fast_switched_rc_needs_no_step_below_h_min() {
    let f = 100e3;
    let t = 1.0 / f;
    let mut ck = Circuit::new();
    let (i, a, b) = (ck.add_node("i"), ck.add_node("a"), ck.add_node("b"));
    let g = NodeId::GROUND;
    ck.voltage_source("V", i, g, Waveform::Dc { value: 1.0 })
        .switch("S", i, a, 0.0, R_OFF, Pwm::new(f, 0.5))
        .resistor("R", a, b, 10.0)
        .capacitor("C", b, g, 1e-9, 0.0)
        .resistor("Rl", b, g, 1e3);
    let opts = SwitchingOptions {
        h_min: 1e-10,
        ..SwitchingOptions::new(2.0 * t, 1e-6)
    };
    let res = ck.switching_transient(&opts, None).unwrap();
    // v_C at the end of the on-time: settled to the divider 1 V·1000/1010 (≫ 10 τ' later).
    let v = res.voltage(b);
    let k = res.times.iter().position(|&x| x == 1.5 * t).unwrap();
    assert_close(v[k], 1000.0 / 1010.0, 1e-6, 0.0);
}

/// Diode turn-off inside a step (DCM): buck 48 V into a 12 V source, D = 0.2, 100 kHz,
/// L = 10 µH, i_L(0) = 0. i_L rises (48 − 12)/L for DT = 2 µs to 7.2 A and falls
/// (12 + V_F0)/L, reaching 0 at t_off = DT + 36·DT/(12 + V_F0): 8 µs for V_F0 = 0 and
/// 7.66929 µs for V_F0 = 0.7 V. Leakage correction: while the diode conducts, the open switch
/// passes (48 + V_F0)/R_off into the switch node, so the diode current reaches 0 when
/// i_L = (48 + V_F0)/R_off, earlier by that current·L/(12 + V_F0) (4.0e-11 s for V_F0 = 0).
/// h_max = T/7 puts no grid point near t_off.
#[test]
fn dcm_diode_turn_off_is_located_inside_the_step() {
    let (f, l, v_in, v_o, dt) = (100e3, 10e-6, 48.0, 12.0, 2e-6);
    let t = 1.0 / f;
    for v_f0 in [0.0, 0.7] {
        let mut ck = Circuit::new();
        let (i, sw, o) = (ck.add_node("i"), ck.add_node("sw"), ck.add_node("o"));
        let g = NodeId::GROUND;
        ck.voltage_source("Vin", i, g, Waveform::Dc { value: v_in })
            .switch("S", i, sw, 0.0, R_OFF, Pwm::new(f, 0.2))
            .diode("D", g, sw, 0.0, R_OFF, v_f0)
            .inductor("L", sw, o, l, 0.0)
            .voltage_source("Vo", o, g, Waveform::Dc { value: v_o });
        let res = ck
            .switching_transient(&SwitchingOptions::new(3.0 * t, t / 7.0), None)
            .unwrap();
        let leak = (v_in + v_f0) / R_OFF * l / (v_o + v_f0);
        let want = dt + (v_in - v_o) * dt / (v_o + v_f0) - leak;
        let off: Vec<f64> = res
            .events
            .iter()
            .filter(|e| e.element == 2 && !e.on)
            .map(|e| e.t % t)
            .collect();
        assert_eq!(off.len(), 3);
        // First period starts at exactly i_L = 0: linear current, the interpolation is exact.
        assert_close(off[0], want, 1e-9, 0.0);
        // Later periods start from the off-state equilibrium of the idle interval: v_L = 0,
        // so v_sw = 12 V and i_L = (48 − 12)/R_off − 12/R_off = 24 µA (the switch feeds the
        // node, the reverse-biased diode drains it), which shifts t_off by
        // 24 µA·L/(12 V + V_F0) (2e-11 s for V_F0 = 0). The idle inductor is a stiff
        // off-state loop (τ = L/(R_off/2) = 2e-11 s ≪ h_max), so the engine must reach this
        // equilibrium (backward Euler, module docs of `switching`) and not alternate around
        // it (trapezoidal rule).
        let want_later = want + 24.0 / R_OFF * l / (v_o + v_f0);
        for t_off in &off[1..] {
            assert_close(*t_off, want_later, 1e-9, 0.0);
        }
        assert_eq!(res.late_events, 0);
    }
}

/// Sine PWM gate (regular sampling, P4-CORE-04): f_sw = 10 kHz, m = 0.8, f_out = 50 Hz. In
/// carrier period k the duty is d_k = (1 + m·sin(2π·50·(k + ½)·100 µs))/2; the high side is on
/// during [k·T, (k + d_k)·T), the complementary low side during [(k + d_k)·T, (k + 1)·T).
#[test]
fn sine_pwm_edges_follow_the_sampled_duty() {
    let (f, m, f_out) = (10e3, 0.8, 50.0);
    let t = 1.0 / f;
    let hs = Pwm::sine(f, m, f_out, 0.0);
    let ls = hs.complement();
    assert!(hs.validate("S").is_ok() && ls.validate("S").is_ok());
    for k in [0usize, 3, 49, 50, 151] {
        let t0 = k as f64 * t;
        let d = (1.0 + m * (std::f64::consts::TAU * f_out * (t0 + 0.5 * t)).sin()) / 2.0;
        assert_close(hs.next_edge(t0 + 1e-3 * t), t0 + d * t, 1e-12, 0.0);
        assert!(hs.is_on(t0 + 0.5 * d * t) && !hs.is_on(t0 + (d + 0.5 * (1.0 - d)) * t));
        assert!(ls.is_on(t0 + (d + 0.5 * (1.0 - d)) * t) && !ls.is_on(t0 + 0.5 * d * t));
        assert_close(ls.next_edge(t0 + d * t), t0 + t, 1e-12, 0.0);
    }
    // m ≥ 1 leaves no off-time; a dead time longer than the shortest on-time is invalid.
    assert!(Pwm::sine(f, 1.0, f_out, 0.0).validate("S").is_err());
    let dead = Pwm {
        t_dead: 0.2 * t,
        ..hs.clone()
    };
    assert!(dead.validate("S").is_err());
}

/// IGBT element: forward conduction v_ce = V_CE0 + r_on·i with the gate high; it blocks
/// reverse current (only r_off) and turns off with the gate. Circuit: 10 V source, 1 Ω,
/// IGBT (V_CE0 = 1 V, r_on = 0.5 Ω), gate on for the first half of each 1 kHz period.
/// Forward: i = (10 − 1)/(1 + 0.5) = 6 A; reverse (source −10 V): i = −10/(1 + R_off).
#[test]
fn igbt_conducts_forward_only_while_gated() {
    for (v, want_on) in [(10.0, 6.0), (-10.0, -10.0 / (1.0 + R_OFF))] {
        let mut ck = Circuit::new();
        let (a, c) = (ck.add_node("a"), ck.add_node("c"));
        let g = NodeId::GROUND;
        ck.voltage_source("V", a, g, Waveform::Dc { value: v })
            .resistor("R", a, c, 1.0)
            .add(
                "T",
                c,
                g,
                jouleon_core::circuit::ElementKind::Igbt {
                    r_on: 0.5,
                    r_off: R_OFF,
                    v_ce0: 1.0,
                    gate: Pwm::new(1e3, 0.5),
                },
            );
        let res = ck
            .switching_transient(&SwitchingOptions::new(1.5e-3, 1e-5), None)
            .unwrap();
        let i = res.current(&ck, "T").unwrap();
        assert_close(res.value_at(i, 0.25e-3), want_on, 1e-9, 1e-15);
        // Gate low: off-state leakage only.
        assert_close(res.value_at(i, 0.75e-3), v / (1.0 + R_OFF), 1e-9, 1e-15);
        assert_close(res.value_at(i, 1.25e-3), want_on, 1e-9, 1e-15);
    }
}
