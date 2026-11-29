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

/// RC charging v(t) = 1 − e^(−t/τ) (closed form): halving the LTE tolerance reduces the
/// largest error over the accepted points.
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
    let (e1, e2) = (err(1e-3), err(5e-4));
    // Measured 1.07e-3 and 7.1e-4. The global error of a second-order method with LTE control
    // scales as tol^(2/3) (h ∝ tol^(1/3)), i.e. by 2^(2/3) = 1.59 here.
    assert!(e2 < e1, "error {e2:e} at tol/2 not below {e1:e}");
    assert!((1.2..2.2).contains(&(e1 / e2)), "ratio {}", e1 / e2);
    assert!(e1 < 1e-2, "error {e1:e}");
}
