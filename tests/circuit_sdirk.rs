//! Verification of the SDIRK4 steps and the sampled output of the adaptive engine (#262)
//! against closed forms of linear RC and RL circuits, written out in each test. Covers the
//! cases where the fourth-order steps must not be used (sources with jumps) and the loss
//! integration over the longer SDIRK4 steps.

mod common;

use std::f64::consts::TAU;

use common::assert_close;
use jouleon_core::circuit::losses::circuit_losses;
use jouleon_core::circuit::{Circuit, NodeId, SwitchingOptions, Waveform};

/// RC low-pass (R = 1 kΩ, C = 1 µF, τ = 1 ms) from an empty capacitor, driven by `w`.
fn rc(w: Waveform) -> (Circuit, NodeId) {
    let mut c = Circuit::new();
    let (a, b) = (c.add_node("a"), c.add_node("b"));
    c.voltage_source("V", a, NodeId::GROUND, w)
        .resistor("R", a, b, 1e3)
        .capacitor("C", b, NodeId::GROUND, 1e-6, 0.0);
    (c, b)
}

/// A step source at t₀ = 0.37·τ, inside a step: closed form v_C = 0 for t < t₀,
/// 1 − e^(−(t − t₀)/τ) after. The jump is not a breakpoint, so the run must not take SDIRK4
/// steps (their first stage is at h/4: a jump in the first quarter of a step moved to the step
/// start, 0.039 V = 390 × rel_tol off) and the sampled output must not ring across it (a cubic
/// through the points on both sides overshot the 1 mA resistor current by 0.9 mA). Tolerance
/// 10 × rel_tol on the 1 V step: the trapezoidal error control holds it to 2.1 × rel_tol here
/// (independent review of #262).
#[test]
fn step_source_is_not_smoothed_over() {
    let (tau, t0) = (1e-3, 0.37e-3);
    let (ck, b) = rc(Waveform::Step {
        v0: 0.0,
        v1: 1.0,
        t0,
    });
    let opts = SwitchingOptions {
        rel_tol: 1e-4,
        ..SwitchingOptions::new(5.0 * tau, tau)
    };
    let res = ck.switching_transient(&opts, None).unwrap();
    assert_eq!(res.steps_sdirk, 0);
    assert!(!res.smooth_sources);
    let v = res.voltage(b);
    let exact = |t: f64| {
        if t < t0 {
            0.0
        } else {
            1.0 - (-(t - t0) / tau).exp()
        }
    };
    for (t, v) in res.times.iter().zip(&v) {
        assert_close(*v, exact(*t), 0.0, 10.0 * opts.rel_tol);
    }
    // Sampled resistor current: between 0 and 1 V / 1 kΩ, no overshoot at the jump.
    let i_r = res.current(&ck, "R").unwrap();
    let grid: Vec<f64> = (0..=2000).map(|k| k as f64 * 5.0 * tau / 2000.0).collect();
    for (t, i) in grid.iter().zip(res.interpolate_all(i_r, &grid)) {
        assert!((-1e-12..=1e-3 + 1e-12).contains(&i), "i_R({t}) = {i}");
    }
}

/// RC driven by a 0/1 V pulse train with period T = τ and duty 0.5, after 20 τ (start-up
/// e^(−20) = 2e-9 gone). Periodic steady state: the on-phase charges from v_min towards 1 V,
/// the off-phase discharges, v_max = 1 − (1 − v_min)·e^(−a), v_min = v_max·e^(−a) with
/// a = T/(2τ) = 1/2, so v_max = 1/(1 + e^(−1/2)) = 0.622459. The resistor dissipates per period
/// what the source delivers, C·(v_max − v_min) (charge in the on-phase times 1 V; the capacitor
/// energy is periodic), so P_R = C·v_max·(1 − e^(−1/2))/T = v_max·(1 − e^(−1/2))/R = 0.244918 mW
/// for R = 1 kΩ. Pulse edges are not breakpoints and must keep the trapezoidal rule (with SDIRK4
/// steps P_R was 3.2 % low and v_max 8e-3 low, independent review of #262). Tolerance 1e-3
/// relative: the trapezoidal points are accurate (v_max measured 5.2e-5 low), but P_R comes
/// from the quadrature of R·i² with i linear between the points, and the step that contains a
/// pulse edge (about 1e-3·τ long) takes the 1 mA jump of i_R as a linear ramp; measured 4.8e-4
/// low at rel_tol 1e-6 (the edge steps −5.7e-4, the chords over the exponentials +5e-5; the
/// same on main before #262: no SDIRK4 step here).
#[test]
fn pulse_driven_rc_reaches_its_closed_form_steady_state() {
    let tau = 1e-3;
    let (ck, b) = rc(Waveform::Pulse {
        v_low: 0.0,
        v_high: 1.0,
        delay: 0.0,
        width: 0.5 * tau,
        period: tau,
    });
    let opts = SwitchingOptions {
        rel_tol: 1e-6,
        abs_tol: 1e-12,
        record_from: 18.9 * tau,
        ..SwitchingOptions::new(20.0 * tau, tau)
    };
    let res = ck.switching_transient(&opts, None).unwrap();
    assert_eq!(res.steps_sdirk, 0);
    let a = 0.5f64;
    let v_max = 1.0 / (1.0 + (-a).exp());
    let v = res.voltage(b);
    let got_max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert_close(got_max, v_max, 1e-3, 0.0);
    let p_r = circuit_losses(&ck, &res, (19.0 * tau, 20.0 * tau), &[], &[])
        .unwrap()
        .power
        .p_dissipated;
    assert_close(p_r, v_max * (1.0 - (-a).exp()) / 1e3, 1e-3, 0.0);
}

/// Sine-driven RL (V̂ = 10 V, f = 1 kHz, R = 1 Ω, L = 1 mH, τ = L/R = 1 ms) after 20 periods
/// (the DC offset of the start, e^(−20) relative, is gone). Closed form (phasors):
/// P_R = V̂²·R/(2·(R² + (ωL)²)). A circuit without switches and with a smooth source takes its
/// error-controlled steps with SDIRK4, a few per period at rel_tol 1e-4; the loss integral then
/// uses the cubic output and Gauss quadrature. With the linear quadrature P_R was 1.4 % low
/// (≈ (ωh)²/6, independent review of #262). Tolerance on P_R 10 × rel_tol: the accepted points
/// are within 0.05 × rel_tol of the closed form, and the error of P_R comes from the cubic
/// interpolation between them (for equal steps about (ωh)⁴/33 = 5.6e-4 of P_R with 17 steps per
/// period, ωh = 0.37; the cubic through the exact point values gives 3.9e-4); measured
/// 3.9 × rel_tol low (6.5 × at rel_tol 1e-6, 10.1 × at 1e-8). The power-balance
/// residual checks how well the interpolated waveforms satisfy L·di/dt = v − R·i between the
/// points, i.e. the derivative of the cubic, one order lower than its values: measured
/// 14.5 / 20 / 29 × rel_tol at rel_tol 1e-4 / 1e-6 / 1e-8 (the trapezoidal rule before #262:
/// 5.3e-5 relative at rel_tol 1e-4 with 6 times more steps, but P_R 2.9e-3 low). Tolerance on
/// the residual 50 × rel_tol of the source power.
#[test]
fn sine_driven_rl_losses_over_sdirk_steps() {
    let (v_hat, f, r, l) = (10.0, 1e3, 1.0, 1e-3);
    let t = 1.0 / f;
    let mut ck = Circuit::new();
    let (a, b) = (ck.add_node("a"), ck.add_node("b"));
    ck.voltage_source(
        "V",
        a,
        NodeId::GROUND,
        Waveform::Sine {
            offset: 0.0,
            amplitude: v_hat,
            f,
            phase: 0.0,
        },
    )
    .resistor("R", a, b, r)
    .inductor("L", b, NodeId::GROUND, l, 0.0);
    let opts = SwitchingOptions {
        rel_tol: 1e-4,
        abs_tol: 1e-12,
        ..SwitchingOptions::new(20.0 * t, t / 3.3)
    };
    let res = ck.switching_transient(&opts, None).unwrap();
    assert!(res.steps_sdirk > 0 && res.smooth_sources);
    let wl = TAU * f * l;
    let p_exact = v_hat * v_hat * r / (2.0 * (r * r + wl * wl));
    let bal = circuit_losses(&ck, &res, (19.0 * t, 20.0 * t), &[], &[])
        .unwrap()
        .power;
    assert_close(bal.p_dissipated, p_exact, 10.0 * opts.rel_tol, 0.0);
    assert_close(bal.residual, 0.0, 0.0, 50.0 * opts.rel_tol * bal.p_sources);
}
