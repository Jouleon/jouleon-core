//! Transient verification (P4-CORE-01) against closed-form step and ring-down responses.
//!
//! Error metric for the step responses: e(h) = max over all time points of
//! |x_sim − x_exact| / X_final, normalised to the final value because the pointwise relative
//! error is undefined at t = 0 where x_exact = 0.

mod common;

use common::assert_close;
use jouleon_core::circuit::{
    Circuit, InitialCondition, IntegrationMethod, NodeId, TransientOptions, Waveform,
};

const GND: NodeId = NodeId::GROUND;
const METHODS: [IntegrationMethod; 2] = [IntegrationMethod::Trapezoidal, IntegrationMethod::Bdf2];

fn step10() -> Waveform {
    Waveform::Step {
        v0: 0.0,
        v1: 10.0,
        t0: 0.0,
    }
}

fn opts(t_stop: f64, h: f64, method: IntegrationMethod) -> TransientOptions {
    TransientOptions {
        t_stop,
        h,
        method,
        initial: InitialCondition::Elements,
    }
}

/// RC: 10 V step → R = 1 kΩ → out, C = 1 µF out–ground, τ = RC = 1 ms.
/// Exact: v_C(t) = 10·(1 − e^(−t/τ)) V.
fn rc_error(h: f64, method: IntegrationMethod) -> (f64, f64) {
    let tau = 1e-3;
    let mut c = Circuit::new();
    let (vin, out) = (c.add_node("in"), c.add_node("out"));
    c.voltage_source("V1", vin, GND, step10())
        .resistor("R1", vin, out, 1e3)
        .capacitor("C1", out, GND, 1e-6, 0.0);
    let r = c.transient(&opts(5.0 * tau, h, method)).unwrap();
    let v = r.voltage(out);
    let exact = |t: f64| 10.0 * (1.0 - (-t / tau).exp());
    let e = r
        .times
        .iter()
        .zip(&v)
        .map(|(&t, &x)| (x - exact(t)).abs())
        .fold(0.0, f64::max);
    // Pointwise relative error at t = τ (index τ/h).
    let k = (tau / h).round() as usize;
    (
        e / 10.0,
        (v[k] - exact(r.times[k])).abs() / exact(r.times[k]),
    )
}

/// RL: 10 V step → R = 10 Ω → L = 10 mH to ground, τ = L/R = 1 ms.
/// Exact: i_L(t) = V/R·(1 − e^(−tR/L)) = 1 A·(1 − e^(−t/τ)).
fn rl_error(h: f64, method: IntegrationMethod) -> f64 {
    let tau = 1e-3;
    let mut c = Circuit::new();
    let (vin, x) = (c.add_node("in"), c.add_node("x"));
    c.voltage_source("V1", vin, GND, step10())
        .resistor("R1", vin, x, 10.0)
        .inductor("L1", x, GND, 10e-3, 0.0);
    let r = c.transient(&opts(5.0 * tau, h, method)).unwrap();
    let i = r.current("L1").unwrap();
    let exact = |t: f64| 1.0 - (-t / tau).exp();
    r.times
        .iter()
        .zip(i)
        .map(|(&t, &x)| (x - exact(t)).abs())
        .fold(0.0, f64::max)
        / 1.0
}

/// Observed orders log2(e(h)/e(h/2)) over three levels h, h/2, h/4.
fn orders(e: impl Fn(f64) -> f64, h: f64) -> [f64; 2] {
    let (e1, e2, e3) = (e(h), e(h / 2.0), e(h / 4.0));
    [(e1 / e2).log2(), (e2 / e3).log2()]
}

#[test]
fn rc_step_accuracy_and_order() {
    for m in METHODS {
        let (e, rel_tau) = rc_error(1e-6, m); // h = τ/1000
        assert!(
            e < 1e-4 && rel_tau < 1e-4,
            "{m:?}: e = {e:e}, rel(τ) = {rel_tau:e}"
        );
        for p in orders(|h| rc_error(h, m).0, 2e-5) {
            assert!((p - 2.0).abs() <= 0.15, "{m:?}: order {p}");
        }
    }
}

#[test]
fn rl_step_accuracy_and_order() {
    for m in METHODS {
        let e = rl_error(1e-6, m);
        assert!(e < 1e-4, "{m:?}: e = {e:e}");
        for p in orders(|h| rl_error(h, m), 2e-5) {
            assert!((p - 2.0).abs() <= 0.15, "{m:?}: order {p}");
        }
    }
}

/// Series RLC ring-down: C = 1 µF charged to 10 V, L = 1 mH, R = 10 Ω, i_L(0) = 0.
/// Closed form (underdamped): ω_d = √(1/(LC) − (R/2L)²), α = R/(2L) = 5000 1/s.
/// v_C(t) = A·e^(−αt)·cos(ω_d t + φ): zero crossings and extrema are spaced π/ω_d exactly and
/// consecutive extrema have the magnitude ratio e^(−απ/ω_d).
#[test]
fn rlc_ring_down_frequency_and_decay() {
    let (l, cap, r): (f64, f64, f64) = (1e-3, 1e-6, 10.0);
    let alpha = r / (2.0 * l);
    let omega_d = (1.0 / (l * cap) - alpha * alpha).sqrt();
    let t_d = 2.0 * std::f64::consts::PI / omega_d;
    for m in METHODS {
        let mut c = Circuit::new();
        let (top, mid) = (c.add_node("top"), c.add_node("mid"));
        c.capacitor("C1", top, GND, cap, 10.0)
            .inductor("L1", top, mid, l, 0.0)
            .resistor("R1", mid, GND, r);
        let h = t_d / 2000.0;
        let res = c.transient(&opts(4.0 * t_d, h, m)).unwrap();
        let (t, v) = (&res.times, res.voltage(top));
        // Zero crossings, linearly interpolated.
        let zc: Vec<f64> = (1..v.len())
            .filter(|&k| v[k - 1] * v[k] < 0.0)
            .map(|k| t[k - 1] + h * v[k - 1] / (v[k - 1] - v[k]))
            .collect();
        assert!(zc.len() >= 6, "{m:?}: {} zero crossings", zc.len());
        let w_meas = (zc.len() - 1) as f64 * std::f64::consts::PI / (zc[zc.len() - 1] - zc[0]);
        assert_close(w_meas, omega_d, 1e-3, 0.0);
        // Extrema after t = 0, refined with a parabola through three samples.
        let peaks: Vec<(f64, f64)> = (2..v.len() - 1)
            .filter(|&k| (v[k] - v[k - 1]) * (v[k + 1] - v[k]) < 0.0)
            .map(|k| {
                let (a, b, cc) = (v[k - 1], v[k], v[k + 1]);
                let d = a - 2.0 * b + cc;
                (
                    t[k] + 0.5 * h * (a - cc) / d,
                    b - (cc - a).powi(2) / (8.0 * d),
                )
            })
            .collect();
        assert!(peaks.len() >= 6, "{m:?}: {} peaks", peaks.len());
        let (p0, pn) = (peaks[0], peaks[peaks.len() - 1]);
        let a_meas = (p0.1.abs() / pn.1.abs()).ln() / (pn.0 - p0.0);
        assert_close(a_meas, alpha, 1e-3, 0.0);
    }
}

/// Starting from the DC operating point, an RC with a DC source stays at rest.
#[test]
fn operating_point_start_is_steady() {
    let mut c = Circuit::new();
    let (vin, out) = (c.add_node("in"), c.add_node("out"));
    c.voltage_source("V1", vin, GND, Waveform::Dc { value: 5.0 })
        .resistor("R1", vin, out, 1e3)
        .resistor("R2", out, GND, 1e3)
        .capacitor("C1", out, GND, 1e-6, 0.0);
    let mut o = opts(1e-3, 1e-5, IntegrationMethod::Bdf2);
    o.initial = InitialCondition::OperatingPoint;
    let r = c.transient(&o).unwrap();
    for v in r.voltage(out) {
        assert_close(v, 2.5, 1e-12, 0.0);
    }
}

/// Same input gives bit-identical output; the LU is factorised once for the backward Euler
/// step and once for all later steps (reuse while h and topology are unchanged).
#[test]
fn deterministic_and_factorisation_reuse() {
    let mut c = Circuit::new();
    let (vin, x, out) = (c.add_node("in"), c.add_node("x"), c.add_node("out"));
    c.voltage_source(
        "V1",
        vin,
        GND,
        Waveform::Pulse {
            v_low: 0.0,
            v_high: 48.0,
            delay: 0.0,
            width: 2.5e-6,
            period: 5e-6,
        },
    )
    .inductor("L1", vin, x, 10e-6, 0.0)
    .resistor("R1", x, out, 0.1)
    .capacitor("C1", out, GND, 10e-6, 0.0)
    .resistor("RL", out, GND, 2.0);
    for m in METHODS {
        let o = opts(100e-6, 50e-9, m);
        let (a, b) = (c.transient(&o).unwrap(), c.transient(&o).unwrap());
        assert_eq!(a, b);
        assert_eq!(a.factorizations, 2);
        assert_eq!(a.times.len(), 2001);
        assert!(a.node_voltages.iter().flatten().all(|v| v.is_finite()));
    }
}
