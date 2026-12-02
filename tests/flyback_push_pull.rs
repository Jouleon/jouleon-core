//! Verification of the flyback and push-pull models (V23-CORE-05, issue #237).
//!
//! References:
//! - Erickson & Maksimović, *Fundamentals of Power Electronics*, 3rd ed. (2020), ch. 6
//!   (flyback M = n'·D/(1 − D) with the book's 1:n' = N_p:N_s, i.e. M = D/((1 − D)·n) with
//!   n = N_p/N_s; push-pull isolated buck M = 2·D/n with D per switch) and ch. 5 (DCM of the
//!   buck-boost family, M = D/√K, K = 2·L/(R·T_s)).
//! - Graovac/Pürschel (diode conduction V_F0·I_avg + r_F·I_rms²), linear energy scaling as
//!   `MosfetParams::switching_loss`.
//! - Mode 3: the circuit engine as reference solver for the flyback (energy balance of the
//!   clamp source, device losses from the simulated waveforms).
//!
//! Every expected value is written out from the closed forms in the test (hand-calculated
//! numbers in the comments), never taken from the code under test.

mod common;

use common::assert_close;
use jouleon_core::circuit::templates::{
    simulate_periodic, FlybackTemplate, JunctionTemperature, PeriodicTemplate, PushPullTemplate,
};
use jouleon_core::circuit::{PeriodicMode, PeriodicOptions};
use jouleon_core::losses::{DiodeParams, EnergyScaling, MosfetParams};
use jouleon_core::topology::{FlybackMode, FlybackOperatingPoint, PushPullOperatingPoint};
use jouleon_core::Error;

/// Generic example MOSFET (not a real part).
fn fet() -> MosfetParams {
    MosfetParams {
        r_ds_on_25: 0.02,
        r_ds_on_tc: 0.005,
        e_on_ref: 20e-6,
        e_off_ref: 10e-6,
        i_ref: 10.0,
        v_ref: 100.0,
    }
}

/// Generic example diode (not a real part), temperature independent.
fn diode() -> DiodeParams {
    DiodeParams {
        t_j_ref: 25.0,
        v_f0_ref: 0.4,
        v_f0_tc: 0.0,
        r_f_ref: 0.01,
        r_f_tc: 0.0,
        e_rec_ref: 5e-6,
        e_scaling: EnergyScaling::linear(10.0, 100.0, 25.0),
    }
}

fn flyback(i_out: f64, l_lk: f64) -> FlybackOperatingPoint {
    FlybackOperatingPoint {
        v_in: 48.0,
        v_out: 12.0,
        i_out,
        n: 2.0,
        l_m: 100e-6,
        l_lk,
        v_clamp: 60.0,
        f_sw: 100e3,
    }
}

/// CCM without leakage: D = n·M/(1 + n·M) = 2·0.25/1.5 = 1/3 (E&M, M = D/((1 − D)·n));
/// I_m = I_out/(n·(1 − D)) = 2/(2·2/3) = 1.5 A; ΔI = V_in·D·T/L_m = 48·(1/3)·1e-5/1e-4 =
/// 1.6 A, so I_v = 0.7 A, I_pk = 2.3 A.
#[test]
fn flyback_ccm_conversion_ratio_and_currents() {
    let w = flyback(2.0, 0.0).waveforms().unwrap();
    assert_eq!(w.mode, FlybackMode::Continuous);
    assert_close(w.duty, 1.0 / 3.0, 1e-12, 0.0);
    // M = D/((1 − D)·n) recovers V_out/V_in = 0.25.
    assert_close(w.duty / ((1.0 - w.duty) * 2.0), 0.25, 1e-12, 0.0);
    assert_close(w.d2, 2.0 / 3.0, 1e-12, 0.0);
    assert_close(w.i_valley, 0.7, 1e-12, 0.0);
    assert_close(w.i_peak, 2.3, 1e-12, 0.0);
    // Switch RMS² = D·(I_m² + ΔI²/12) = (1/3)·(2.25 + 0.21333) = 0.82111 A².
    assert_close(
        w.i_switch_rms.powi(2),
        (2.25 + 1.6 * 1.6 / 12.0) / 3.0,
        1e-12,
        0.0,
    );
    // Rectifier RMS² = n²·(1 − D)·(I_m² + ΔI²/12) = 4·(2/3)·2.46333 = 6.56889 A².
    assert_close(
        w.i_rectifier_rms.powi(2),
        4.0 * (2.0 / 3.0) * (2.25 + 1.6 * 1.6 / 12.0),
        1e-12,
        0.0,
    );
    assert_close(w.i_rectifier_avg, 2.0, 1e-12, 0.0);
    assert_close(w.v_switch_off, 48.0 + 24.0, 1e-12, 0.0);
    assert_close(w.v_rectifier_off, 24.0 + 12.0, 1e-12, 0.0);
    assert_eq!(w.p_clamp, 0.0);
}

/// DCM without leakage (E&M ch. 5, buck-boost family): R = V_out/I_out = 24 Ω,
/// K = 2·L_m·f_sw/R = 2·1e-4·1e5/24 = 0.83333, D = M·√K = 0.25·0.912871 = 0.228218;
/// demagnetization D_2 = D·V_in/(n·V_out) = 0.456435; I_pk = V_in·D·T/L_m = 1.095445 A.
#[test]
fn flyback_dcm_conversion_ratio() {
    let w = flyback(0.5, 0.0).waveforms().unwrap();
    assert_eq!(w.mode, FlybackMode::Discontinuous);
    let k: f64 = 2.0 * 100e-6 * 100e3 / 24.0;
    let d = 0.25 * k.sqrt();
    assert_close(w.duty, d, 1e-12, 0.0);
    assert_close(w.d2, d * 48.0 / 24.0, 1e-12, 0.0);
    assert_close(w.i_peak, 48.0 * d * 1e-5 / 100e-6, 1e-12, 0.0);
    assert_eq!(w.i_valley, 0.0);
    // Triangles: switch RMS² = D·I_pk²/3, rectifier RMS² = D_2·(n·I_pk)²/3.
    assert_close(
        w.i_switch_rms.powi(2),
        d * w.i_peak.powi(2) / 3.0,
        1e-12,
        0.0,
    );
    assert_close(
        w.i_rectifier_rms.powi(2),
        2.0 * d * (2.0 * w.i_peak).powi(2) / 3.0,
        1e-12,
        0.0,
    );
    // Output energy per period ½·L_m·I_pk² = V_out·I_out·T = 6e-5 J.
    assert_close(
        0.5 * 100e-6 * w.i_peak.powi(2),
        12.0 * 0.5 * 1e-5,
        1e-12,
        0.0,
    );
}

/// CCM/DCM boundary: the CCM valley I_m − ΔI/2 is zero
/// at I_out = n·(1 − D)·ΔI/2 = 2·(2/3)·0.8 = 1.0667 A. Just above it is CCM, just below DCM,
/// and the duty is continuous across it (both forms give 1/3).
#[test]
fn flyback_mode_boundary() {
    let i_b = 2.0 * (2.0 / 3.0) * 0.8;
    let above = flyback(i_b * 1.001, 0.0).waveforms().unwrap();
    let below = flyback(i_b * 0.999, 0.0).waveforms().unwrap();
    assert_eq!(above.mode, FlybackMode::Continuous);
    assert_eq!(below.mode, FlybackMode::Discontinuous);
    assert_close(below.duty, 1.0 / 3.0, 1e-3, 0.0);
    assert_close(below.i_peak, 1.6, 1e-3, 0.0);
}

/// Leakage: D = n·V_out/(k·V_in + n·V_out) with k = L_m/(L_m + L_lk) = 100/101;
/// I_pk = I_m + ΔI/2 with ΔI = V_in·D·T/(L_m + L_lk); clamp power
/// ½·L_lk·I_pk²·V_cl/(V_cl − n·V_out)·f_sw (issue #237); switch blocks V_in + V_cl.
#[test]
fn flyback_clamp_loss_closed_form() {
    let w = flyback(2.0, 1e-6).waveforms().unwrap();
    let k = 100.0 / 101.0;
    let d = 24.0 / (k * 48.0 + 24.0);
    let i_m = 2.0 / (2.0 * (1.0 - d));
    let d_i = 48.0 * d * 1e-5 / 101e-6;
    let i_pk = i_m + 0.5 * d_i;
    assert_close(w.duty, d, 1e-12, 0.0);
    assert_close(w.i_peak, i_pk, 1e-12, 0.0);
    assert_close(
        w.p_clamp,
        0.5 * 1e-6 * i_pk * i_pk * 60.0 / (60.0 - 24.0) * 100e3,
        1e-12,
        0.0,
    );
    assert_close(w.v_switch_off, 108.0, 1e-12, 0.0);
}

/// Device losses, CCM without leakage at T_j = 100 °C (switch) and 25 °C (rectifier):
/// R_DS(on)(100 °C) = 0.02·(1 + 0.005·75) = 0.0275 Ω;
/// switch: 0.0275·0.821111 W; f·(E_on·I_v + E_off·I_pk)/I_ref·(V_in + n·V_out)/V_ref
///   = 1e5·(20e-6·0.7 + 10e-6·2.3)/10·0.72 = 0.2664 W;
/// rectifier: 0.4·2 + 0.01·6.568889 W; recovery f·E_rec·(n·I_v/I_ref)·(V_in/n + V_out)/V_ref
///   = 1e5·5e-6·0.14·0.36 = 0.0252 W.
/// With leakage (l_lk > 0) the turn-on is at zero current and the rectifier does not recover.
#[test]
fn flyback_losses_closed_form() {
    let l = flyback(2.0, 0.0)
        .losses(&fet(), &diode(), (100.0, 25.0))
        .unwrap();
    let ms_sw = (2.25 + 1.6 * 1.6 / 12.0) / 3.0;
    assert_close(l.switch.conduction, 0.0275 * ms_sw, 1e-12, 0.0);
    assert_close(l.switch.switching, 0.2664, 1e-12, 0.0);
    let ms_d = 4.0 * (2.0 / 3.0) * (2.25 + 1.6 * 1.6 / 12.0);
    assert_close(l.rectifier.conduction, 0.8 + 0.01 * ms_d, 1e-12, 0.0);
    assert_close(l.rectifier.switching, 0.0252, 1e-12, 0.0);
    assert_eq!(l.p_clamp, 0.0);

    let op = flyback(2.0, 1e-6);
    let w = op.waveforms().unwrap();
    let l = op.losses(&fet(), &diode(), (25.0, 25.0)).unwrap();
    // Turn-off only: 1e5·10e-6·I_pk/10·108/100.
    assert_close(
        l.switch.switching,
        1e5 * 10e-6 * w.i_peak / 10.0 * 1.08,
        1e-12,
        0.0,
    );
    assert_eq!(l.rectifier.switching, 0.0);
    assert_close(l.p_clamp, w.p_clamp, 0.0, 0.0);
    assert_close(l.total(), l.semiconductors() + l.p_clamp, 1e-15, 0.0);
}

/// A synchronous rectifier is a diode with V_F0 = 0 and r_F = R_DS(on)(T_j): conduction
/// R_DS(on)·I_rms², no recovery.
#[test]
fn synchronous_rectifier_equivalent() {
    let sr = DiodeParams::synchronous_rectifier(&fet());
    let l = flyback(2.0, 0.0)
        .losses(&fet(), &sr, (25.0, 100.0))
        .unwrap();
    let ms_d = 4.0 * (2.0 / 3.0) * (2.25 + 1.6 * 1.6 / 12.0);
    assert_close(l.rectifier.conduction, 0.0275 * ms_d, 1e-12, 0.0);
    assert_eq!(l.rectifier.switching, 0.0);
}

#[test]
fn flyback_rejects_invalid_operating_points() {
    let bad = [
        FlybackOperatingPoint {
            v_clamp: 24.0,
            ..flyback(2.0, 1e-6)
        },
        FlybackOperatingPoint {
            n: 0.0,
            ..flyback(2.0, 0.0)
        },
        FlybackOperatingPoint {
            i_out: f64::NAN,
            ..flyback(2.0, 0.0)
        },
        FlybackOperatingPoint {
            l_lk: -1e-6,
            ..flyback(2.0, 0.0)
        },
    ];
    for op in bad {
        assert!(
            matches!(op.waveforms(), Err(Error::InvalidParameter(_))),
            "{op:?}"
        );
    }
}

/// Mode 1 against mode 3 (circuit engine, shooting) in CCM with the leakage 1 µH (1 % of
/// L_m) at a fixed junction temperature.
///
/// Expected differences: the mode-1 currents neglect the leakage reset
/// t_r = L_lk·I_pk/(V_cl − n·V_out) = 1e-6·2.31/36 = 64 ns (0.64 % of T) and the turn-on
/// commutation L_lk·I_v/(V_in + n·V_out) ≈ 10 ns: during the reset the secondary carries
/// n·(i_m − i_p), so the magnetizing current rises by about ½·I_pk·t_r/((1 − D)·T·I_m) ≈
/// 7e-3 relative to keep I_out, which changes the turn-off current by about that and the
/// RMS² by about half of it (the ripple part does not change). The on-state drops of the
/// circuit change the output voltage, not the currents (current-sink load, fixed duty).
/// Tolerance 2 % on the device losses and the clamp power (the clamp energy is exact for
/// constant I_m during the reset; its change n·V_out/L_m·t_r is 0.3 % of I_pk).
#[test]
fn flyback_mode1_matches_mode3_in_ccm() {
    let op = flyback(2.0, 1e-6);
    let t_j = 100.0;
    let m1 = op.losses(&fet(), &diode(), (t_j, t_j)).unwrap();
    let tpl = FlybackTemplate::from_operating_point(&op, 100e-6, &fet(), &diode()).unwrap();
    let opts = PeriodicOptions::new(PeriodicMode::Shooting, 1e-5 / 100.0);
    let r = simulate_periodic(
        &PeriodicTemplate::Flyback(tpl),
        &JunctionTemperature::Fixed(t_j),
        &opts,
    )
    .unwrap();
    let sw = r.losses.devices[0].losses;
    let rect = r.losses.devices[1].losses;
    assert_close(sw.conduction, m1.switch.conduction, 2e-2, 0.0);
    assert_close(sw.switching, m1.switch.switching, 2e-2, 0.0);
    assert_close(rect.conduction, m1.rectifier.conduction, 2e-2, 0.0);
    assert_eq!(m1.rectifier.switching, 0.0);
    assert!(rect.switching.abs() <= 1e-6 * rect.conduction);
    // Clamp loss = average power absorbed by the clamp source V_cl.
    assert_close(r.power("V_cl").unwrap(), m1.p_clamp, 2e-2, 0.0);
    // The average rectifier current is I_out (charge balance of the current sink).
    assert_close(r.current_stats("D").unwrap().avg, 2.0, 1e-4, 0.0);
}

#[test]
fn flyback_template_rejects_dcm_and_zero_leakage() {
    let dcm = FlybackTemplate::from_operating_point(&flyback(0.5, 1e-6), 1e-4, &fet(), &diode());
    assert!(matches!(dcm, Err(Error::Unsupported(_))));
    let no_lk = FlybackTemplate::from_operating_point(&flyback(2.0, 0.0), 1e-4, &fet(), &diode());
    assert!(matches!(no_lk, Err(Error::InvalidParameter(_))));
}

fn push_pull() -> PushPullOperatingPoint {
    PushPullOperatingPoint {
        v_in: 24.0,
        v_out: 12.0,
        i_out: 10.0,
        n: 1.5,
        i_ripple: 2.0,
        f_sw: 100e3,
    }
}

/// E&M push-pull: M = 2·D/n, so D = n·M/2 = 1.5·0.5/2 = 0.375; the output inductor for
/// ΔI = 2 A: L = (V_in/n − V_out)·D/(ΔI·f_sw) = 4·0.375/2e5 = 7.5 µH (equivalently
/// V_out·(½ − D)·T/ΔI = 12·0.125·1e-5/2).
#[test]
fn push_pull_conversion_ratio() {
    let op = push_pull();
    assert_close(op.duty(), 0.375, 1e-12, 0.0);
    assert_close(2.0 * op.duty() / op.n, 0.5, 1e-12, 0.0);
    assert_close(op.output_inductance().unwrap(), 7.5e-6, 1e-12, 0.0);
    assert_close(12.0 * 0.125 * 1e-5 / 2.0, 7.5e-6, 1e-12, 0.0);
}

/// Push-pull losses at 25 °C, hand numbers: I_v = 9 A, I_p = 11 A, mean square
/// I² + ΔI²/12 = 100.3333 A².
/// Switch: R·D·100.3333/n² = 0.02·0.375·44.5926 = 0.334444 W;
///   f·(E_on·I_v/n + E_off·I_p/n)/I_ref·2·V_in/V_ref = 1e5·(20e-6·6 + 10e-6·7.3333)/10·0.48
///   = 0.928 W.
/// Rectifier: the RMS² is checked by integrating the piecewise-linear rectifier current over
/// one period (independent of the closed form D + (½ − D)/2); conduction
/// 0.4·5 + 0.01·I_rms²; recovery 1e5·5e-6·(4.5/10)·(32/100) = 0.072 W.
#[test]
fn push_pull_losses_closed_form() {
    let op = push_pull();
    let d = op.duty();
    let l = op
        .losses([&fet(), &fet()], [&diode(), &diode()], [25.0; 4])
        .unwrap();
    for s in l.switches {
        assert_close(
            s.conduction,
            0.02 * d * (100.0 + 4.0 / 12.0) / 2.25,
            1e-12,
            0.0,
        );
        assert_close(
            s.switching,
            1e5 * (20e-6 * 6.0 + 10e-6 * 11.0 / 1.5) / 10.0 * 0.48,
            1e-12,
            0.0,
        );
    }
    // Rectifier a over one period T (t in units of T): i_L rises 9 → 11 A during [0, D),
    // falls 11 → 9 A during [D, ½) (rectifier a carries half), rises during [½, ½ + D)
    // (rectifier a off), falls during [½ + D, 1) (half). Midpoint rule, 400 000 points.
    let steps = 400_000;
    let (mut s1, mut s2) = (0.0, 0.0);
    for k in 0..steps {
        let t = (k as f64 + 0.5) / steps as f64;
        let i_l = |x: f64, rising: bool, len: f64| {
            if rising {
                9.0 + 2.0 * x / len
            } else {
                11.0 - 2.0 * x / len
            }
        };
        let i = if t < d {
            i_l(t, true, d)
        } else if t < 0.5 {
            0.5 * i_l(t - d, false, 0.5 - d)
        } else if t < 0.5 + d {
            0.0
        } else {
            0.5 * i_l(t - 0.5 - d, false, 0.5 - d)
        };
        s1 += i / steps as f64;
        s2 += i * i / steps as f64;
    }
    assert_close(s1, 5.0, 1e-9, 0.0);
    for r in l.rectifiers {
        assert_close(r.conduction, 0.4 * 5.0 + 0.01 * s2, 1e-9, 0.0);
        assert_close(r.switching, 1e5 * 5e-6 * 0.45 * 0.32, 1e-12, 0.0);
    }
    assert_close(
        l.total(),
        2.0 * (l.switches[0].total() + l.rectifiers[0].total()),
        1e-12,
        0.0,
    );
}

#[test]
fn push_pull_rejects_invalid_and_has_no_circuit_template_yet() {
    for op in [
        PushPullOperatingPoint {
            v_out: 16.0, // ≥ V_in/n
            ..push_pull()
        },
        PushPullOperatingPoint {
            i_out: 0.5, // DCM of the output inductor
            ..push_pull()
        },
        PushPullOperatingPoint {
            f_sw: 0.0,
            ..push_pull()
        },
    ] {
        assert!(matches!(op.validate(), Err(Error::InvalidParameter(_))));
    }
    let t = PushPullTemplate::from_operating_point(&push_pull(), Vec::new());
    assert!(matches!(t, Err(Error::Unsupported(_))));
}
