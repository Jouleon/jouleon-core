//! Verification of the B6 sine-PWM inverter (P1-CORE-04) against independent expected values.
//!
//! - The reference case `tests/reference/topology/b6-spwm-igbt` (inputs and expected numbers
//!   copied from its `case.json`; derived independently by `oracle.py` with scipy quadrature
//!   and the application-note closed forms).
//! - A direct numerical integration over the output period, written out in this file, for
//!   nonlinear energy scaling (K_i ≠ 1, K_v ≠ 1) and temperature coefficients.
//! - Hand-derived closed forms of the shared heat-sink network for the coupled variant.
//!
//! All device parameters are generic example values, not a real part; the case devices are
//! `example-igbt-1200v`.

mod common;

use common::assert_close;
use jouleon_core::coupling::FixedPointOptions;
use jouleon_core::losses::{DiodeParams, EnergyScaling, IgbtParams};
use jouleon_core::thermal::{Foster, FosterElement, HeatsinkDevice, SharedHeatsink};
use jouleon_core::topology::{sine_half_wave_factor, B6OperatingPoint};
use std::f64::consts::PI;

/// `device` of case.json mapped onto the core parameter structs (no temperature dependence,
/// linear energy scaling at i_ref = 150 A, v_ref = 600 V).
fn case_devices() -> (IgbtParams, DiodeParams) {
    let scaling = EnergyScaling::linear(150.0, 600.0, 125.0);
    (
        IgbtParams {
            t_j_ref: 125.0,
            v_ce0_ref: 0.8,
            v_ce0_tc: 0.0,
            r_ce_ref: 0.008,
            r_ce_tc: 0.0,
            e_on_ref: 0.006,
            e_off_ref: 0.008,
            e_scaling: scaling.clone(),
        },
        DiodeParams {
            t_j_ref: 125.0,
            v_f0_ref: 0.9,
            v_f0_tc: 0.0,
            r_f_ref: 0.006,
            r_f_tc: 0.0,
            e_rec_ref: 0.004,
            recovery: None,
            e_scaling: scaling,
        },
    )
}

fn case_op() -> B6OperatingPoint {
    B6OperatingPoint {
        v_dc: 600.0,
        i_peak: 100.0,
        m: 0.9,
        cos_phi: 0.85,
        f_sw: 10000.0,
    }
}

/// Reference case topology/b6-spwm-igbt: every `expected` entry of case.json, rel 1e-9.
#[test]
fn reference_case_b6_spwm_igbt() {
    let (t, d) = case_devices();
    let l = case_op().losses(&t, &d, 125.0, 125.0).unwrap();
    assert_close(l.igbt.conduction, 36.87591712550096, 1e-9, 0.0);
    assert_close(l.igbt.switching, 29.708922710487133, 1e-9, 0.0);
    assert_close(l.diode.conduction, 8.347553619658582, 1e-9, 0.0);
    assert_close(l.diode.switching, 8.488263631567753, 1e-9, 0.0);
    assert_close(l.total(), 500.52394252328656, 1e-9, 0.0);
}

/// Half-wave factor k(0.6) by midpoint quadrature of (1/2π)·∫₀^π sin^0.6 θ dθ (independent of
/// the Γ-function route in the code).
#[test]
fn half_wave_factor_matches_quadrature() {
    let n = 400_000;
    let h = PI / n as f64;
    let s: f64 = (0..n).map(|k| ((k as f64 + 0.5) * h).sin().powf(0.6)).sum();
    let k_num = s * h / (2.0 * PI);
    // Tolerance: the integrand has a sin^0.6 endpoint singularity in its derivative, so the
    // midpoint error is O(h^1.6) ≈ 2e-9 here rather than O(h²); 1e-8 leaves margin.
    assert_close(sine_half_wave_factor(0.6).unwrap(), k_num, 1e-8, 0.0);
    // Value quoted in the losses::igbt module docs.
    assert_close(sine_half_wave_factor(0.6).unwrap(), 0.365943, 1e-6, 0.0);
}

/// Nonlinear energy law and temperature coefficients: integrate the local switching-period
/// averages over θ directly, with the hand-evaluated device values at T_j written out.
///
/// IGBT at 100 °C (t_j_ref 25 °C): V_CE0 = 0.8 − 1e-3·75 = 0.725 V, r_CE = 0.01·(1 + 0.004·75)
/// = 0.013 Ω; E scaling K_i = 1.2, K_v = 1.3, TC_E = 0.003 at t_j_ref,E = 125 °C → factor 0.925.
/// Diode at 90 °C: V_F0 = 1.0 − 2e-3·65 = 0.87 V, r_F = 0.008·(1 + 0.002·65) = 0.00904 Ω;
/// K_i = 0.6, K_v = 0.6, TC_E = 0.006 → factor 1 − 0.006·35 = 0.79.
#[test]
fn nonlinear_scaling_matches_period_integral() {
    let igbt = IgbtParams {
        t_j_ref: 25.0,
        v_ce0_ref: 0.8,
        v_ce0_tc: -1e-3,
        r_ce_ref: 0.010,
        r_ce_tc: 0.004,
        e_on_ref: 2e-3,
        e_off_ref: 3e-3,
        e_scaling: EnergyScaling {
            i_ref: 100.0,
            v_ref: 600.0,
            t_j_ref: 125.0,
            k_i: 1.2,
            k_v: 1.3,
            tc_e: 0.003,
        },
    };
    let diode = DiodeParams {
        t_j_ref: 25.0,
        v_f0_ref: 1.0,
        v_f0_tc: -2e-3,
        r_f_ref: 0.008,
        r_f_tc: 0.002,
        e_rec_ref: 1e-3,
        recovery: None,
        e_scaling: EnergyScaling {
            i_ref: 100.0,
            v_ref: 600.0,
            t_j_ref: 125.0,
            k_i: 0.6,
            k_v: 0.6,
            tc_e: 0.006,
        },
    };
    let op = B6OperatingPoint {
        v_dc: 800.0,
        i_peak: 150.0,
        m: 0.7,
        cos_phi: -0.4, // generator operation
        f_sw: 8e3,
    };
    let l = op.losses(&igbt, &diode, 100.0, 90.0).unwrap();

    // Upper IGBT / lower diode of leg a, i(θ) = Î·sin(θ − φ) > 0 on (φ, φ + π).
    let phi = op.cos_phi.acos();
    let n = 400_000;
    let h = PI / n as f64;
    let (mut pt_c, mut pd_c, mut pt_s, mut pd_s) = (0.0, 0.0, 0.0, 0.0);
    let v_ratio: f64 = 800.0 / 600.0;
    for k in 0..n {
        let th = phi + (k as f64 + 0.5) * h;
        let i = op.i_peak * (th - phi).sin();
        let d = 0.5 * (1.0 + op.m * th.sin());
        pt_c += d * (0.725 + 0.013 * i) * i;
        pd_c += (1.0 - d) * (0.87 + 0.00904 * i) * i;
        pt_s += op.f_sw * 5e-3 * (i / 100.0).powf(1.2) * v_ratio.powf(1.3) * 0.925;
        pd_s += op.f_sw * 1e-3 * (i / 100.0).powf(0.6) * v_ratio.powf(0.6) * 0.79;
    }
    let s = h / (2.0 * PI);
    // Conduction: smooth integrand, midpoint error O(h²) ≈ 1e-11.
    assert_close(l.igbt.conduction, pt_c * s, 1e-9, 0.0);
    assert_close(l.diode.conduction, pd_c * s, 1e-9, 0.0);
    // Switching: sin^K endpoint behaviour limits midpoint accuracy to O(h^(1+K)) for K < 1
    // (≈ 2e-9 for K = 0.6); 1e-8 leaves margin.
    assert_close(l.igbt.switching, pt_s * s, 1e-8, 0.0);
    assert_close(l.diode.switching, pd_s * s, 1e-8, 0.0);
}

fn heatsink(r_jc: f64, r_cs: f64, r_sa: f64) -> SharedHeatsink {
    let dev = HeatsinkDevice {
        junction_case: Foster::new(vec![FosterElement { r: r_jc, tau: 0.1 }]).unwrap(),
        r_case_sink: r_cs,
    };
    SharedHeatsink {
        devices: vec![dev; 12],
        r_sink_ambient: r_sa,
    }
}

/// Without temperature coefficients the coupled losses equal the fixed-T_j losses, and the
/// temperatures follow the series/parallel reduction of the heat-sink network by hand:
/// T_s = T_a + R_sa·ΣP, T_j,k = T_s + (R_cs + R_jc)·P_k.
#[test]
fn coupled_without_temperature_dependence_matches_closed_form() {
    let (t, d) = case_devices();
    let op = case_op();
    let hs = heatsink(0.3, 0.1, 0.05);
    let r = op
        .losses_coupled(&t, &d, &hs, 40.0, &FixedPointOptions::default())
        .unwrap();
    // Case values: P_T = 36.87591712550096 + 29.708922710487133 = 66.58483983598809 W,
    // P_D = 8.347553619658582 + 8.488263631567753 = 16.835817251226335 W, ΣP = 500.5239425 W.
    let (p_t, p_d, p_sum) = (66.58483983598809, 16.835817251226335, 500.52394252328656);
    let t_s = 40.0 + 0.05 * p_sum;
    assert_close(r.total(), p_sum, 1e-9, 0.0);
    assert_close(r.temperatures.t_sink, t_s, 1e-9, 0.0);
    for k in 0..6 {
        assert_close(r.devices[k].total(), p_t, 1e-9, 0.0);
        assert_close(r.devices[6 + k].total(), p_d, 1e-9, 0.0);
        assert_close(r.temperatures.t_j[k], t_s + 0.4 * p_t, 1e-9, 0.0);
        assert_close(r.temperatures.t_j[6 + k], t_s + 0.4 * p_d, 1e-9, 0.0);
    }
}

/// With temperature coefficients the steady state must satisfy the network equations with the
/// losses evaluated at the returned temperatures (self-consistency of the fixed point).
#[test]
fn coupled_with_temperature_dependence_is_consistent() {
    let (mut t, mut d) = case_devices();
    t.t_j_ref = 25.0;
    t.r_ce_tc = 0.004;
    t.v_ce0_tc = -1e-3;
    t.e_scaling.tc_e = 0.003;
    d.t_j_ref = 25.0;
    d.r_f_tc = 0.002;
    d.v_f0_tc = -2e-3;
    d.e_scaling.tc_e = 0.006;
    let op = case_op();
    let hs = heatsink(0.3, 0.1, 0.05);
    let opts = FixedPointOptions {
        tol: 1e-10,
        ..FixedPointOptions::default()
    };
    let r = op.losses_coupled(&t, &d, &hs, 40.0, &opts).unwrap();
    let p_sum: f64 = r.total();
    let t_s = 40.0 + 0.05 * p_sum;
    assert_close(r.temperatures.t_sink, t_s, 1e-9, 0.0);
    for k in 0..12 {
        let p = r.devices[k].total();
        assert_close(r.temperatures.t_j[k], t_s + 0.4 * p, 1e-8, 0.0);
        let fixed = if k < 6 {
            op.igbt_losses(&t, r.temperatures.t_j[k]).unwrap()
        } else {
            op.diode_losses(&d, r.temperatures.t_j[k]).unwrap()
        };
        assert_eq!(r.devices[k], fixed);
    }

    // Independent expected value. With linear temperature coefficients each loss is affine in
    // its own junction temperature, P_X(T) = a_X + b_X·T, written out from the parameters above
    // and the application-note currents (m·cos φ = 0.765, Î = 100 A):
    let mc = 0.9 * 0.85;
    let i_avg_t = 100.0 * (1.0 / (2.0 * PI) + mc / 8.0);
    let i_sq_t = 1e4 * (1.0 / 8.0 + mc / (3.0 * PI));
    let i_avg_d = 100.0 * (1.0 / (2.0 * PI) - mc / 8.0);
    let i_sq_d = 1e4 * (1.0 / 8.0 - mc / (3.0 * PI));
    // Switching at 125 °C from the case: P_T,sw = 29.708922710487133 W, P_D,sw = 8.488263631567753 W.
    let p_t = |tj: f64| {
        (0.8 - 1e-3 * (tj - 25.0)) * i_avg_t
            + 0.008 * (1.0 + 0.004 * (tj - 25.0)) * i_sq_t
            + 29.708922710487133 * (1.0 + 0.003 * (tj - 125.0))
    };
    let p_d = |tj: f64| {
        (0.9 - 2e-3 * (tj - 25.0)) * i_avg_d
            + 0.006 * (1.0 + 0.002 * (tj - 25.0)) * i_sq_d
            + 8.488263631567753 * (1.0 + 0.006 * (tj - 125.0))
    };
    let (a_t, a_d) = (p_t(0.0), p_d(0.0));
    let (b_t, b_d) = (p_t(1.0) - a_t, p_d(1.0) - a_d);
    // By symmetry the steady state is (R_sa·6 = 0.3 K/W, R_jc + R_cs = 0.4 K/W):
    //   T_s = T_a + 0.3·(P_T(T_T) + P_D(T_D)),  T_X = T_s + 0.4·P_X(T_X).
    // Eliminate T_X = (T_s + 0.4·a_X)/c_X with c_X = 1 − 0.4·b_X, then solve for T_s.
    let (c_t, c_d) = (1.0 - 0.4 * b_t, 1.0 - 0.4 * b_d);
    let t_s_exp =
        (40.0 + 0.3 * (a_t + a_d) + 0.3 * b_t * 0.4 * a_t / c_t + 0.3 * b_d * 0.4 * a_d / c_d)
            / (1.0 - 0.3 * b_t / c_t - 0.3 * b_d / c_d);
    let t_t_exp = (t_s_exp + 0.4 * a_t) / c_t;
    let t_d_exp = (t_s_exp + 0.4 * a_d) / c_d;
    // Tolerance: fixed-point tol 1e-10 K with a loop gain ≪ 1, far below rel 1e-9.
    assert_close(r.temperatures.t_sink, t_s_exp, 1e-9, 0.0);
    for k in 0..6 {
        assert_close(r.temperatures.t_j[k], t_t_exp, 1e-9, 0.0);
        assert_close(r.temperatures.t_j[6 + k], t_d_exp, 1e-9, 0.0);
        assert_close(r.devices[k].total(), p_t(t_t_exp), 1e-9, 0.0);
        assert_close(r.devices[6 + k].total(), p_d(t_d_exp), 1e-9, 0.0);
    }
    // Physics reviewer's independent numpy solution of the same 3×3 system.
    assert_close(r.temperatures.t_sink, 63.94742458085625, 1e-9, 0.0);
    assert_close(r.temperatures.t_j[0], 90.4076188525709, 1e-9, 0.0);
    assert_close(r.temperatures.t_j[6], 69.41712975028328, 1e-9, 0.0);
    assert_close(r.devices[0].total(), 66.15048567928662, 1e-9, 0.0);
    assert_close(r.devices[6].total(), 13.674262923567547, 1e-9, 0.0);

    // Wrong device count is rejected.
    let mut bad = hs.clone();
    bad.devices.pop();
    assert!(op.losses_coupled(&t, &d, &bad, 40.0, &opts).is_err());
}
