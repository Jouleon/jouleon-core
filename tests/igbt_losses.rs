//! Verification of the IGBT/diode loss model (P1-CORE-03) against independent closed forms.
//!
//! Expected values are derived by hand in the comments or by numerical integration of the
//! instantaneous power v(i)·i written out in this file; none is taken from running the model.
//! Parameters are generic example values (`example-igbt`, `example-diode`), not a real part.

use jouleon_core::losses::{DiodeParams, EnergyScaling, IgbtParams, SwitchOperatingPoint};
use std::f64::consts::PI;

fn igbt() -> IgbtParams {
    IgbtParams {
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
            k_i: 1.0,
            k_v: 1.4,
            tc_e: 0.003,
        },
    }
}

fn diode() -> DiodeParams {
    DiodeParams {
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
    }
}

fn assert_rel(got: f64, want: f64, tol: f64) {
    let err = (got - want).abs() / want.abs();
    assert!(
        err <= tol,
        "got {got}, want {want}, rel err {err:e} > {tol:e}"
    );
}

/// Trapezoidal IGBT current (buck high side): on for D·T, ramping from I1 to I2.
/// Closed form: I_avg = D·(I1 + I2)/2, I_rms² = D·(I1² + I1·I2 + I2²)/3.
/// D = 0.5, I1 = 40 A, I2 = 60 A, T_j = 125 °C: V_CE0 = 0.7 V, r_CE = 14 mΩ,
/// I_avg = 25 A, I_rms² = 0.5·7600/3 A², P = 0.7·25 + 0.014·3800/3 = 17.5 + 53.2/3 W.
#[test]
fn trapezoid_current_conduction_matches_closed_form_and_integral() {
    let (d, i1, i2): (f64, f64, f64) = (0.5, 40.0, 60.0);
    let i_avg = d * (i1 + i2) / 2.0;
    let i_rms = (d * (i1 * i1 + i1 * i2 + i2 * i2) / 3.0).sqrt();
    let p = igbt().conduction_loss(i_avg, i_rms, 125.0).unwrap();
    assert_rel(p, 17.5 + 53.2 / 3.0, 1e-12);

    // Independent route: (1/T)·∫ (V_CE0 + r_CE·i)·i dt with the hand values V_CE0 = 0.7 V,
    // r_CE = 0.014 Ω; midpoint rule is exact up to O(h²) for this quadratic integrand.
    let n = 100_000;
    let mut e = 0.0;
    for k in 0..n {
        let x = (k as f64 + 0.5) / n as f64; // fraction of the on-time
        let i = i1 + (i2 - i1) * x;
        e += (0.7 + 0.014 * i) * i;
    }
    let p_int = d * e / n as f64;
    assert_rel(p, p_int, 1e-9);
}

/// Sine-PWM conduction losses of one IGBT and one diode of a bridge leg (Graovac/Pürschel,
/// Infineon AN 2009, section 4; Wintrich et al., Application Manual, section 3.3):
/// P_T = V_CE0·Î·(1/(2π) + m·cosφ/8) + r_CE·Î²·(1/8 + m·cosφ/(3π))
/// P_D = V_F0·Î·(1/(2π) − m·cosφ/8) + r_F·Î²·(1/8 − m·cosφ/(3π)).
/// The model receives I_avg and I_rms obtained by numerically integrating the duty-weighted
/// sine current i(θ) = Î·sin θ, τ(θ) = (1 ± m·sin(θ + φ))/2 over the conducting half wave.
#[test]
fn sine_pwm_conduction_matches_application_note_formula() {
    let (i_hat, m, phi, t_j) = (150.0, 0.8, 0.5_f64, 125.0);
    let n = 200_000;
    let h = PI / n as f64;
    let (mut avg_t, mut sq_t, mut avg_d, mut sq_d) = (0.0, 0.0, 0.0, 0.0);
    for k in 0..n {
        let th = (k as f64 + 0.5) * h;
        let i = i_hat * th.sin();
        let tau_t = (1.0 + m * (th + phi).sin()) / 2.0;
        let tau_d = 1.0 - tau_t;
        avg_t += i * tau_t * h;
        sq_t += i * i * tau_t * h;
        avg_d += i * tau_d * h;
        sq_d += i * i * tau_d * h;
    }
    let two_pi = 2.0 * PI;
    let (i_avg_t, i_rms_t) = (avg_t / two_pi, (sq_t / two_pi).sqrt());
    let (i_avg_d, i_rms_d) = (avg_d / two_pi, (sq_d / two_pi).sqrt());

    // Hand values at 125 °C: V_CE0 = 0.7 V, r_CE = 0.014 Ω, V_F0 = 0.8 V, r_F = 0.0096 Ω.
    let c = m * phi.cos();
    let p_t_ref =
        0.7 * i_hat * (1.0 / two_pi + c / 8.0) + 0.014 * i_hat.powi(2) * (0.125 + c / (3.0 * PI));
    let p_d_ref =
        0.8 * i_hat * (1.0 / two_pi - c / 8.0) + 0.0096 * i_hat.powi(2) * (0.125 - c / (3.0 * PI));

    let p_t = igbt().conduction_loss(i_avg_t, i_rms_t, t_j).unwrap();
    let p_d = diode().conduction_loss(i_avg_d, i_rms_d, t_j).unwrap();
    // Tolerance: midpoint quadrature error ≈ h²/24 relative (h = π/2e5 → ~1e-11); 1e-9 leaves margin.
    assert_rel(p_t, p_t_ref, 1e-9);
    assert_rel(p_d, p_d_ref, 1e-9);
}

/// At the datasheet test point the switching loss equals (E_on + E_off)·f_sw and E_rec·f_sw.
#[test]
fn switching_loss_at_reference_point() {
    // (2 + 3) mJ · 8 kHz = 40 W; 1 mJ · 8 kHz = 8 W.
    assert_rel(
        igbt().switching_loss(100.0, 600.0, 8e3, 125.0).unwrap(),
        40.0,
        1e-12,
    );
    assert_rel(
        diode().recovery_loss(100.0, 600.0, 8e3, 125.0).unwrap(),
        8.0,
        1e-12,
    );
}

/// Power-law scaling, Wintrich et al. section 3.3:
/// E_on(50 A, 1200 V, 150 °C) = 2 mJ · 0.5 · 2^1.4 · (1 + 0.003·25)
/// = 1 mJ · 2.6390158215457884 · 1.075 = 2.8369420081617224 mJ (2^1.4 from Python `2**1.4`).
/// Diode: E_rec(25 A, 150 V, 75 °C) = 1 mJ · (1/4)^0.6 · (1/4)^0.6 · (1 − 0.3)
/// = 1 mJ · 4^(−1.2) · 0.7 = 1 mJ · 2^(−2.4) · 0.7; 2^(−2.4) = 0.18946457081379978.
#[test]
fn switching_energy_power_law_scaling() {
    assert_rel(
        igbt().e_on(50.0, 1200.0, 150.0).unwrap(),
        2.8369420081617224e-3,
        1e-12,
    );
    assert_rel(
        diode().e_rec(25.0, 150.0, 75.0).unwrap(),
        0.189_464_570_813_799_8e-3 * 0.7,
        1e-12,
    );
    // Linear special case (Graovac/Pürschel): half current, half voltage → a quarter.
    let lin = IgbtParams {
        e_scaling: EnergyScaling::linear(100.0, 600.0, 125.0),
        ..igbt()
    };
    assert_rel(
        lin.switching_loss(50.0, 300.0, 10e3, 25.0).unwrap(),
        50.0 / 4.0,
        1e-12,
    );
}

/// `losses()` combines conduction and switching at one operating point.
#[test]
fn combined_losses_operating_point() {
    let op = SwitchOperatingPoint {
        i_avg: 25.0,
        i_rms: (0.5_f64 * 7600.0 / 3.0).sqrt(),
        i_sw: 100.0,
        v_sw: 600.0,
        f_sw: 8e3,
    };
    let l = igbt().losses(&op, 125.0).unwrap();
    assert_rel(l.conduction, 17.5 + 53.2 / 3.0, 1e-12);
    assert_rel(l.switching, 40.0, 1e-12);
    assert_rel(l.total(), 40.0 + 17.5 + 53.2 / 3.0, 1e-12);
}

/// Limits: zero current gives zero conduction loss and (for K_i > 0) zero switching energy;
/// f_sw = 0 gives zero switching loss; K_i = 0 keeps E = E_ref at zero current (documented).
#[test]
fn zero_current_and_zero_frequency_limits() {
    let t = igbt();
    let d = diode();
    assert_eq!(t.conduction_loss(0.0, 0.0, 125.0).unwrap(), 0.0);
    assert_eq!(d.conduction_loss(0.0, 0.0, 125.0).unwrap(), 0.0);
    assert_eq!(t.e_on(0.0, 600.0, 125.0).unwrap(), 0.0);
    assert_eq!(d.e_rec(0.0, 600.0, 125.0).unwrap(), 0.0);
    assert_eq!(t.switching_loss(100.0, 600.0, 0.0, 125.0).unwrap(), 0.0);
    assert_eq!(d.recovery_loss(100.0, 600.0, 0.0, 125.0).unwrap(), 0.0);
    // K_i = 0: current-independent energy, 0^0 = 1 → E_on = E_on,ref = 2 mJ at I = 0.
    let mut k0 = igbt();
    k0.e_scaling.k_i = 0.0;
    assert_rel(k0.e_on(0.0, 600.0, 125.0).unwrap(), 2e-3, 1e-12);
    // RMS < mean is rejected on the direct conduction call too.
    assert!(t.conduction_loss(10.0, 5.0, 125.0).is_err());
}

/// Sine output: period-average switching loss over one fundamental period equals the loss at
/// the equivalent current Î·k(K_i)^(1/K_i), k(K_i) = (1/2π)∫₀^π sin^K_i θ dθ.
/// Hand/oracle values: k(1) = 1/π; k(0.6) = Γ(0.8)/(2√π·Γ(1.3)) = 0.3659430218969746 (Python).
/// The period average is computed here by midpoint quadrature of E(Î·sin θ) over the half wave.
#[test]
fn sine_output_equivalent_switching_current() {
    let (i_hat, v, f_sw, t_j) = (150.0_f64, 600.0, 10e3, 125.0);
    let n = 200_000;
    let h = PI / n as f64;
    let (mut e_t, mut e_d) = (0.0, 0.0);
    for k in 0..n {
        let i = i_hat * ((k as f64 + 0.5) * h).sin();
        e_t += igbt().e_on(i, v, t_j).unwrap() + igbt().e_off(i, v, t_j).unwrap();
        e_d += diode().e_rec(i, v, t_j).unwrap();
    }
    let p_t_avg = f_sw * e_t * h / (2.0 * PI);
    let p_d_avg = f_sw * e_d * h / (2.0 * PI);

    let k_d: f64 = 0.365_943_021_896_974_6;
    let i_eq_t = i_hat / PI; // K_i = 1
    let i_eq_d = i_hat * k_d.powf(1.0 / 0.6);
    // Tolerance: midpoint quadrature of sin^0.6 (derivative singular at the ends) converges
    // slower than h²; at n = 2e5 the error is below 1e-7 relative.
    assert_rel(
        igbt().switching_loss(i_eq_t, v, f_sw, t_j).unwrap(),
        p_t_avg,
        1e-9,
    );
    assert_rel(
        diode().recovery_loss(i_eq_d, v, f_sw, t_j).unwrap(),
        p_d_avg,
        1e-7,
    );
    // Closed form for K_i = 1: (E_on + E_off)·f_sw·(Î/I_ref)/π = 5 mJ·10 kHz·1.5/π.
    assert_rel(p_t_avg, 50.0 * 1.5 / PI, 1e-9);
}
