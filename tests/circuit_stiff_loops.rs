//! Verification of the stiff off-state loop treatment of the switching engine (V23-CORE-07,
//! `circuit::switching` module docs, "Stiff off-state loops").
//!
//! Test circuit: V (10 V) – R (1 Ω) – L – switch S (r_on = 1 mΩ, r_off) to ground, S driven
//! by a 100 kHz PWM with D = 0.5, i_L(0) = 0. Closed forms (first-order RL circuit, e.g.
//! Hayt, Kemmerly & Durbin, *Engineering Circuit Analysis*, 8th ed., §8.4): with
//! R_t = R + r and τ = L/R_t, i(t) = V/R_t + (i(t₀) − V/R_t)·e^{−(t − t₀)/τ}.

mod common;

use common::assert_close;
use jouleon_core::circuit::{Circuit, NodeId, Pwm, SwitchingOptions, Waveform};

const V: f64 = 10.0;
const R: f64 = 1.0;
const R_ON: f64 = 1e-3;
const F_SW: f64 = 100e3;

fn rl_switch(l: f64, r_off: f64) -> Circuit {
    let mut c = Circuit::new();
    let n_in = c.add_node("in");
    let a = c.add_node("a");
    let b = c.add_node("b");
    c.voltage_source("V", n_in, NodeId::GROUND, Waveform::Dc { value: V });
    c.resistor("R", n_in, a, R);
    c.inductor("L", a, b, l, 0.0);
    c.switch("S", b, NodeId::GROUND, R_ON, r_off, Pwm::new(F_SW, 0.5));
    c
}

/// First-order step response from i0 (A) after `dt` (s) with resistance `r_t` (Ω).
fn rl(i0: f64, r_t: f64, l: f64, dt: f64) -> f64 {
    V / r_t + (i0 - V / r_t) * (-dt * r_t / l).exp()
}

/// Inductor current at t_stop (s), integrated with rel_tol = 1e-7 so that the comparison
/// tests the method, not the LTE tolerance (the default 1e-4 leaves a global error of a few
/// 1e-4 over the 1 µs time constants).
fn i_l(c: &Circuit, t_stop: f64, h_max: f64) -> f64 {
    let opts = SwitchingOptions {
        rel_tol: 1e-7,
        ..SwitchingOptions::new(t_stop, h_max)
    };
    let r = c.switching_transient(&opts, None).unwrap();
    *r.current(c, "L").unwrap().last().unwrap()
}

/// A moderate off-state loop (L = 1 mH, r_off = 1 kΩ: τ_off = 1 µs ≫ 1e-3·h_max = 1e-10 s)
/// is not stiff and keeps the trapezoidal rule: the off-state decay follows the closed form.
#[test]
fn moderate_off_state_loop_follows_the_rl_decay() {
    let (l, r_off) = (1e-3, 1e3);
    let c = rl_switch(l, r_off);
    let t = 1.0 / F_SW;
    let i_on = rl(0.0, R + R_ON, l, t / 2.0);
    for frac in [0.55, 0.75, 1.0] {
        let want = rl(i_on, R + r_off, l, (frac - 0.5) * t);
        assert_close(i_l(&c, frac * t, t / 100.0), want, 1e-4, 1e-9);
    }
}

/// A stiff off-state loop (L = 1 µH, r_off = 1 GΩ: τ_off = 1e-15 s ≪ 1e-3·h_max) jumps to its
/// quasi-static value V/(R + r_off) = 1e-8 A at the turn-off instead of ringing the
/// trapezoidal rule's ±i alternation (which ended in `StepTooSmall` before V23-CORE-07), and
/// the next on-interval starts from it: i = V/R_t·(1 − e^{−t/τ}) again. The energy ½·L·i² of
/// the cut current is not seen by any element (module docs, limitation).
#[test]
fn stiff_off_state_loop_is_quasi_static() {
    let (l, r_off) = (1e-6, 1e9);
    let c = rl_switch(l, r_off);
    let t = 1.0 / F_SW;
    let i_q = V / (R + r_off);
    for h_max in [t / 100.0, t / 1000.0] {
        for frac in [0.51, 0.75, 0.99] {
            assert_close(i_l(&c, frac * t, h_max), i_q, 1e-6, 0.0);
        }
        // Second on-interval from i_q (the first ended at 10/1.001·(1 − e^{−5·1.001}) A; τ = L/R_t = 1e-6/1.001 s).
        let want = rl(i_q, R + R_ON, l, 0.3 * t);
        assert_close(i_l(&c, 1.3 * t, h_max), want, 1e-4, 1e-9);
        assert_close(
            want,
            V / (R + R_ON) * (1.0 - (-3.0 * 1.001f64).exp()),
            1e-8,
            0.0,
        );
    }
}
