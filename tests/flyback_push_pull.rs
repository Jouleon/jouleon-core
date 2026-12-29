//! Verification of the flyback and push-pull models (V23-CORE-05, issue #237).
//!
//! References:
//! - Erickson & Maksimović, *Fundamentals of Power Electronics*, 3rd ed. (2020), ch. 6
//!   (flyback M = n'·D/(1 − D) with the book's 1:n' = N_p:N_s, i.e. M = D/((1 − D)·n) with
//!   n = N_p/N_s; push-pull isolated buck M = 2·D/n with D per switch) and ch. 5 (DCM of the
//!   buck-boost family, M = D/√K, K = 2·L/(R·T_s)).
//! - Graovac/Pürschel (diode conduction V_F0·I_avg + r_F·I_rms²), linear energy scaling as
//!   `MosfetParams::switching_loss`.
//! - Mode 3: the circuit engine as reference solver (energy balance of the clamp source,
//!   device losses from the simulated waveforms) for the flyback in CCM and DCM (V23-CORE-07,
//!   issue #245: M = D/√K in DCM) and the push-pull (M = 2·D/n, mode 1 against mode 3).
//!
//! Every expected value is written out from the closed forms in the test (hand-calculated
//! numbers in the comments), never taken from the code under test.

mod common;

use common::assert_close;
use jouleon_core::circuit::templates::{
    simulate_periodic, FlybackTemplate, JunctionTemperature, PeriodicResult, PeriodicTemplate,
    PushPullTemplate, TemplateDevice,
};
use jouleon_core::circuit::{NodeId, PeriodicMode, PeriodicOptions};
use jouleon_core::losses::{DiodeParams, EnergyScaling, MosfetParams};
use jouleon_core::topology::{FlybackMode, FlybackOperatingPoint, PushPullOperatingPoint};

/// Mean and mean square over one period (t in units of T) of `i(t)` by the midpoint rule with
/// `steps` points: an integration of the piecewise-linear waveform drawn in each test,
/// independent of the closed forms under test.
fn mean_and_ms(steps: usize, i: impl Fn(f64) -> f64) -> (f64, f64) {
    let (mut s1, mut s2) = (0.0, 0.0);
    for k in 0..steps {
        let x = i((k as f64 + 0.5) / steps as f64);
        s1 += x;
        s2 += x * x;
    }
    (s1 / steps as f64, s2 / steps as f64)
}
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
        e_on_tc: 0.0,
        e_off_tc: 0.0,
        freewheel: Default::default(),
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
        recovery: None,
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
        c_oss: 0.0,
    }
}

/// The windings the flyback template builds (and its schematic draws): the leakage split
/// keeps the total L_lk referred to the primary, (1 − ε)·L_lk + n²·ε·L_lk/n² = L_lk, and the
/// secondary starts with the magnetizing valley current referred to it, n·I_v (CCM: I_v =
/// I_m − ΔI/2 with I_m = I_out/(n·(1 − D)), ΔI = V_in·D/(f_sw·L_m) for L_lk = 0, 0.7 A
/// here; DCM: 0 A).
#[test]
fn flyback_template_windings() {
    use jouleon_core::circuit::templates::{FlybackTemplate, FLYBACK_SECONDARY_LEAKAGE_SHARE};
    let op = flyback(2.0, 2e-6);
    let [w1, w2] = FlybackTemplate::windings(&op).unwrap();
    assert_eq!((w1.turns, w2.turns), (2.0, 1.0));
    assert_close(w1.l_leak + 4.0 * w2.l_leak, 2e-6, 1e-15, 0.0);
    assert_close(
        w2.l_leak,
        FLYBACK_SECONDARY_LEAKAGE_SHARE * 2e-6 / 4.0,
        1e-15,
        0.0,
    );
    assert_eq!(w1.i0, 0.0);
    // v2.11.0: the secondary starts with the magnetizing current at the switch turn-on,
    // I_on = I_min + n·V_out·t_c/L_m (exact CCM model with turn-on commutation; it was I_v
    // when the commutation was neglected).
    let w = op.waveforms().unwrap();
    assert_close(
        w.i_m_turn_on,
        w.i_valley + 24.0 * w.t_commutation / 100e-6,
        1e-12,
        0.0,
    );
    assert_close(w2.i0, 2.0 * w.i_m_turn_on, 1e-15, 0.0);
    let [_, w2] = FlybackTemplate::windings(&flyback(2.0, 0.0)).unwrap();
    assert_close(w2.i0, 2.0 * 0.7, 1e-12, 0.0);
    let gate = FlybackTemplate::gate(&op).unwrap();
    assert_eq!(gate.duty, op.waveforms().unwrap().duty);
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

/// I_mid of the exact CCM model with leakage (module docs of `topology::flyback`, v2.11.0),
/// written out here from the four linear intervals of the ideal circuit: charge balance
/// I_out/n = I_mid·(1 − D_eff) − a_r·I_pk² − a_c·I_min², I_pk,min = I_mid ± ΔI/2,
/// a_r = L_lk/(2T·(V_cl − V_r)), a_c = L_lk/(2T·(V_in + V_r)); smaller root of the
/// quadratic. Returns (D_eff, ΔI, I_mid) for `flyback(i_out, l_lk)` (V_r = 24 V, T = 10 µs).
fn ccm_exact(i_out: f64, l_lk: f64) -> (f64, f64, f64) {
    let (t, v_r, l_m) = (1e-5, 24.0, 100e-6);
    let k = l_m / (l_m + l_lk);
    let d_eff = v_r / (k * 48.0 + v_r);
    let d_i = 48.0 * d_eff * t / (l_m + l_lk);
    let a_r = l_lk / (2.0 * t * (60.0 - v_r));
    let a_c = l_lk / (2.0 * t * (48.0 + v_r));
    let qa = a_r + a_c;
    let qb = (1.0 - d_eff) - (a_r - a_c) * d_i;
    let qc = i_out / 2.0 + qa * d_i * d_i / 4.0;
    let i_mid = (qb - (qb * qb - 4.0 * qa * qc).sqrt()) / (2.0 * qa);
    (d_eff, d_i, i_mid)
}

/// Leakage: D_eff = n·V_out/(k·V_in + n·V_out) with k = L_m/(L_m + L_lk) = 100/101;
/// I_pk = I_mid + ΔI/2 with ΔI = V_in·D_eff·T/(L_m + L_lk) and I_mid from the exact charge
/// balance ([`ccm_exact`]); clamp power ½·L_lk·I_pk²·V_cl/(V_cl − n·V_out)·f_sw (issue #237);
/// switch blocks V_in + V_cl. The gate duty adds the turn-on commutation,
/// D = D_eff + L_lk·I_min/((V_in + n·V_out)·T).
///
/// Constants changed in v2.11.0 (issue #246): I_mid was I_out/(n·(1 − D)), which neglected
/// the charge that the leakage reset and the turn-on commutation take from the secondary, and
/// D was D_eff. The tolerance is unchanged.
#[test]
fn flyback_clamp_loss_closed_form() {
    let w = flyback(2.0, 1e-6).waveforms().unwrap();
    let (d_eff, d_i, i_mid) = ccm_exact(2.0, 1e-6);
    let i_pk = i_mid + 0.5 * d_i;
    let i_min = i_mid - 0.5 * d_i;
    let t_c = 1e-6 * i_min / 72.0;
    assert_close(w.duty_eff, d_eff, 1e-12, 0.0);
    assert_close(w.duty, d_eff + t_c / 1e-5, 1e-12, 0.0);
    assert_close(w.t_commutation, t_c, 1e-12, 0.0);
    assert_close(w.i_peak, i_pk, 1e-12, 0.0);
    assert_close(w.i_valley, i_min, 1e-12, 0.0);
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
/// With the leakage 1 µH the current of the switch rises with di/dt = I_ref·(V_ref·I_ref/E_on)·√(I_v/I_ref), so
/// 1/(1 + L_lk·di/dt/72 V) of the turn-on energy is left; the rectifier recovers from n·I_on.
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
    // Turn-off 1e5·10e-6·I_pk/10·108/100, turn-on 1e5·20e-6·I_v/10·72/100 times the part that is left.
    let di_dt = 10.0 * (100.0 * 10.0 / 20e-6) * (w.i_valley / 10.0).sqrt();
    let left = 1.0 / (1.0 + 1e-6 * di_dt / 72.0);
    assert!(left > 0.3 && left < 0.4, "{left}");
    assert_close(
        l.switch.switching,
        w.i_peak / 10.0 * 1.08 + left * 2.0 * w.i_valley / 10.0 * 0.72,
        1e-12,
        0.0,
    );
    let rec = 1e5 * 5e-6 * (2.0 * w.i_m_turn_on / 10.0) * 0.36;
    assert_close(l.rectifier.switching, rec, 1e-12, 0.0);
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
    assert_close(rect.switching, m1.rectifier.switching, 2e-2, 0.0);
    // Clamp loss = average power absorbed by the clamp source V_cl.
    assert_close(r.power("V_cl").unwrap(), m1.p_clamp, 2e-2, 0.0);
    // The average rectifier current is I_out (charge balance of the current sink).
    assert_close(r.current_stats("D").unwrap().avg, 2.0, 1e-4, 0.0);
}

#[test]
fn flyback_template_accepts_dcm_and_rejects_zero_leakage() {
    let dcm = FlybackTemplate::from_operating_point(&flyback(0.5, 1e-6), 1e-4, &fet(), &diode());
    assert!(dcm.is_ok(), "{dcm:?}");
    let no_lk = FlybackTemplate::from_operating_point(&flyback(2.0, 0.0), 1e-4, &fet(), &diode());
    assert!(matches!(no_lk, Err(Error::InvalidParameter(_))));
}

/// Ideal switch and rectifier (no on-state drops, no switching energies).
fn ideal_switch() -> TemplateDevice {
    TemplateDevice::Resistive { r_on: 0.0 }
}

fn ideal_diode() -> TemplateDevice {
    TemplateDevice::Diode(DiodeParams {
        v_f0_ref: 0.0,
        r_f_ref: 0.0,
        e_rec_ref: 0.0,
        recovery: None,
        ..diode()
    })
}

/// Shooting with the tolerances the transformer templates reach reliably (ideal rectifiers
/// leave a period-to-period noise of a few 1e-9 of the state, `FullBridgeTemplate` docs).
fn shooting_opts(f_sw: f64) -> PeriodicOptions {
    PeriodicOptions {
        ss_tol: 1e-7,
        loss_tol: 1e-5,
        ..PeriodicOptions::new(PeriodicMode::Shooting, 1.0 / (100.0 * f_sw))
    }
}

/// Average output voltage (V) of a converter template result with output node `out` and
/// return node `ret` (`"0"` is ground).
fn v_out(r: &PeriodicResult, out: &str, ret: &str) -> f64 {
    let c = &r.template.circuit;
    let w = &r.solution.waveforms;
    let node = |n: &str| {
        if n == "0" {
            NodeId::GROUND
        } else {
            c.node(n).unwrap()
        }
    };
    let (a, b) = (w.voltage(node(out)), w.voltage(node(ret)));
    let v: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x - y).collect();
    w.integrate(&v, None, 0.0, r.solution.period) / r.solution.period
}

/// Flyback in DCM, mode 3 with ideal devices and 10 nH leakage (V23-CORE-07): the stored
/// magnetizing energy ½·L_m·I_pk² per period, I_pk = V_in·D·T/(L_m + L_lk), reaches the
/// current-sink load, so V_out = ½·L_m·I_pk²·f_sw/I_out, which is E&M's DCM conversion ratio
/// M = D/√K, K = 2·L_m/(R·T_s) with R = V_out/I_out (Erickson & Maksimović, 3rd ed., ch. 5,
/// buck-boost family; the turns ratio drops out of the energy balance). Hand numbers for
/// L_lk → 0: D = 0.228218, I_pk = 1.095445 A, V_out = ½·1e-4·1.2·1e5/0.5 = 12 V.
/// Error budget: the clamp takes from the magnetizing branch n·V_out·½·I_pk·t_r with
/// t_r = L_lk·I_pk/(V_cl − n·V_out), relative n·V_out·L_lk/(L_m·(V_cl − n·V_out)) = 6.7e-5;
/// the quasi-static off-state currents V/r_off ≈ 1e-7 A against 0.5 A. Tolerance 1e-3.
#[test]
fn flyback_dcm_mode3_conversion_ratio() {
    let op = flyback(0.5, 1e-8);
    let d = op.waveforms().unwrap().duty;
    let tpl = FlybackTemplate {
        operating_point: op,
        c_out: 100e-6,
        devices: vec![ideal_switch(), ideal_diode()],
    };
    let r = simulate_periodic(
        &PeriodicTemplate::Flyback(tpl),
        &JunctionTemperature::Fixed(25.0),
        &shooting_opts(op.f_sw),
    )
    .unwrap();
    let (l_m, l_lk, t) = (100e-6, 1e-8, 1e-5);
    let i_pk = 48.0 * d * t / (l_m + l_lk);
    let want = 0.5 * l_m * i_pk * i_pk / t / 0.5;
    let v = v_out(&r, "out", "0");
    assert_close(v, want, 1e-3, 0.0);
    assert_close(want, 12.0, 2e-4, 0.0);
    // M = D/√K at R = V_out/I_out.
    let k = 2.0 * l_m / ((v / 0.5) * t);
    assert_close(v / 48.0, d / k.sqrt(), 1e-3, 0.0);
    // DCM: the rectifier current returns to zero before the next turn-on.
    let i_d = r.current_stats("D").unwrap();
    assert!(i_d.min.abs() < 1e-6, "{i_d:?}");
    assert_close(i_d.avg, 0.5, 1e-4, 0.0);
}

/// Mode 1 against mode 3 in DCM (I_out = 0.5 A, L_lk = 1 µH, T_j = 100 °C): the switch
/// current is the triangle 0 → I_pk in both modes (same duty), the rectifier triangle
/// 0 → n·i_m(t_r) → 0 (rise during the leakage reset t_r = L_lk·I_pk/(V_cl − n·V_out) =
/// 1e-6·1.1/36 = 31 ns, both modes) lasts L_m·I_pk/(n·(V_out + V_F)) in mode 3, where the
/// energy balance of the current-sink load sets V_out + V_F to the mode-1 V_out. Difference:
/// the on-state drops on the energy split. Tolerance 1 % on the device losses and the clamp
/// power.
#[test]
fn flyback_mode1_matches_mode3_in_dcm() {
    let op = flyback(0.5, 1e-6);
    let t_j = 100.0;
    let m1 = op.losses(&fet(), &diode(), (t_j, t_j)).unwrap();
    let tpl = FlybackTemplate::from_operating_point(&op, 100e-6, &fet(), &diode()).unwrap();
    let r = simulate_periodic(
        &PeriodicTemplate::Flyback(tpl),
        &JunctionTemperature::Fixed(t_j),
        &shooting_opts(op.f_sw),
    )
    .unwrap();
    let sw = r.losses.devices[0].losses;
    let rect = r.losses.devices[1].losses;
    assert_close(sw.conduction, m1.switch.conduction, 1e-2, 0.0);
    assert_close(sw.switching, m1.switch.switching, 1e-2, 0.0);
    assert_close(rect.conduction, m1.rectifier.conduction, 1e-2, 0.0);
    assert!(rect.switching.abs() <= 1e-6 * rect.conduction);
    assert_close(r.power("V_cl").unwrap(), m1.p_clamp, 1e-2, 0.0);
    assert_close(r.current_stats("D").unwrap().avg, 0.5, 1e-4, 0.0);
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
///   f·(E_on·(I_v/n)·V_in + E_off·(I_p/n)·2·V_in)/(I_ref·V_ref)
///   = 1e5·(20e-6·6·0.24 + 10e-6·7.3333·0.48)/10 = 0.288 + 0.352 = 0.640 W. The turn-on
///   commutates V_in = 24 V: with D < ½ it follows a freewheeling interval in which both
///   rectifiers conduct, the transformer voltage is zero and the drain sits at V_in (Erickson
///   & Maksimović, 3rd ed., ch. 6, push-pull switch voltage: 2·V_g only while the other
///   switch conducts). The turn-off is scaled at the blocking voltage 2·V_in = 48 V (module
///   docs: the leakage drives the drain above V_in).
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
            1e5 * (20e-6 * 6.0 * 0.24 + 10e-6 * 11.0 / 1.5 * 0.48) / 10.0,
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
fn push_pull_rejects_invalid_operating_points() {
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
}

fn push_pull_devices(switch: TemplateDevice, rectifier: TemplateDevice) -> Vec<TemplateDevice> {
    vec![switch.clone(), switch, rectifier.clone(), rectifier]
}

fn fet_device() -> TemplateDevice {
    TemplateDevice::Mosfet {
        params: fet(),
        body_diode: None,
    }
}

#[test]
fn push_pull_template_checks_devices_and_clamp() {
    let op = push_pull();
    let ok = PushPullTemplate::from_operating_point(
        &op,
        10e-6,
        push_pull_devices(fet_device(), TemplateDevice::Diode(diode())),
    )
    .unwrap();
    // Defaults: L_out = 7.5 µH (ripple 2 A), l_lk = 1e-3·n²·L_out, L_m = 100·n²·L_out,
    // V_cl = 1.5·2·V_in = 72 V.
    assert_close(ok.l_out, 7.5e-6, 1e-12, 0.0);
    assert_close(ok.l_lk, 1e-3 * 2.25 * 7.5e-6, 1e-12, 0.0);
    assert_close(ok.l_m, 100.0 * 2.25 * 7.5e-6, 1e-12, 0.0);
    assert_close(ok.v_clamp, 72.0, 1e-12, 0.0);
    assert_close(ok.duty, 0.375, 1e-12, 0.0);
    // Windings (template docs): primary halves n turns, l_lk/2; secondary halves 1 turn,
    // l_lk/(2·n²), carrying ∓I_v/2 at t = 0 with I_v = I_out − ΔI/2 (the ideal ripple of
    // L_out is ΔI).
    let w = ok.windings();
    let i_v = op.i_out - 0.5 * op.i_ripple;
    for k in 0..2 {
        assert_close(w[k].turns, 1.5, 1e-15, 0.0);
        assert_close(w[k].l_leak, 0.5 * ok.l_lk, 1e-15, 0.0);
        assert_eq!(w[k].i0, 0.0);
        assert_close(w[2 + k].turns, 1.0, 1e-15, 0.0);
        assert_close(w[2 + k].l_leak, 0.5 * ok.l_lk / 2.25, 1e-15, 0.0);
    }
    assert_close(w[2].i0, -0.5 * i_v, 1e-12, 0.0);
    assert_close(w[3].i0, 0.5 * i_v, 1e-12, 0.0);
    let bad = [
        // Three devices.
        PushPullTemplate {
            devices: ok.devices[..3].to_vec(),
            ..ok.clone()
        },
        // A diode in a switch position.
        PushPullTemplate {
            devices: push_pull_devices(TemplateDevice::Diode(diode()), fet_device()),
            ..ok.clone()
        },
        // The clamp would conduct while the other switch is on.
        PushPullTemplate {
            v_clamp: 48.0,
            ..ok.clone()
        },
        PushPullTemplate {
            duty: 0.5,
            ..ok.clone()
        },
    ];
    for t in bad {
        assert!(
            matches!(t.validate(), Err(Error::InvalidParameter(_))),
            "{t:?}"
        );
    }
    // No ripple: no output inductor to size.
    let flat = PushPullOperatingPoint {
        i_ripple: 0.0,
        ..op
    };
    assert!(PushPullTemplate::from_operating_point(&flat, 10e-6, ok.devices.clone()).is_err());
}

/// Push-pull mode 3 with ideal devices (V23-CORE-07, issue #245): the averaged rectifier
/// output is V_in/n during both on-times D·T and 0 in between, so V_out = 2·D·V_in/n
/// (Erickson & Maksimović, 3rd ed., ch. 6, push-pull isolated buck: M = 2·D/n with
/// n = N_p/N_s) = 2·0.375·24/1.5 = 12 V with the current-sink load (charge balance of C_out
/// gives ⟨i_L⟩ = I_out, volt-second balance of L_out gives ⟨v_p⟩ = V_out). Error budget: the
/// leakage commutation at each turn-on, t_c ≈ (leakage loop ≤ 1.5·l_lk/n² = 11 nH)·
/// (I_v/2 = 4.5 A)/(V_in/n = 16 V) = 3.2 ns, loses at most t_c/(D·T) = 8.5e-4 of the
/// volt-seconds; the clamp reset after each turn-off ends within 2 ns. Tolerance 2e-3.
#[test]
fn push_pull_mode3_conversion_ratio() {
    let op = push_pull();
    let tpl = PushPullTemplate::from_operating_point(
        &op,
        10e-6,
        push_pull_devices(ideal_switch(), ideal_diode()),
    )
    .unwrap();
    let r = simulate_periodic(
        &PeriodicTemplate::PushPull(tpl),
        &JunctionTemperature::Fixed(25.0),
        // The only dissipation with ideal devices is the snubber R_sn (≈ 35 mW). Its 100 MHz
        // ring after each commutation is integrated to the LTE tolerance (rel_tol 1e-4), so two
        // periods with different step sequences differ by ≈ 2e-4 in dissipated power while the
        // state residual is below 1e-9 (seen with h_max T/100 and T/1000 alike). The loss
        // criterion is therefore relaxed to 1e-3; the state criterion ss_tol stays 1e-7.
        &PeriodicOptions {
            loss_tol: 1e-3,
            ..shooting_opts(op.f_sw)
        },
    )
    .unwrap();
    let v = v_out(&r, "out", "m");
    assert_close(v / 24.0, 2.0 * 0.375 / 1.5, 2e-3, 0.0);
    assert!(v < 12.0, "the commutation can only lose volt-seconds: {v}");
    // Charge balance: ⟨i_L⟩ = I_out, each rectifier carries half.
    assert_close(r.current_stats("L_out").unwrap().avg, 10.0, 1e-6, 0.0);
    for d in ["D_a", "D_b"] {
        assert_close(r.current_stats(d).unwrap().avg, 5.0, 1e-4, 0.0);
    }
    // Output inductor ripple ΔI = 2 A at 2·f_sw (the template sizes L_out for it).
    assert_close(r.current_stats("L_out").unwrap().pp(), 2.0, 1e-2, 0.0);
    // Input power = output power for ideal devices, minus the clamp and snubber losses.
    let p_in = -r.power("V_in").unwrap();
    let p_loss = r.power("V_cl").unwrap() + r.power("R_sn").unwrap();
    assert_close(p_in, v * 10.0 + p_loss, 1e-3, 0.0);
}

/// Mode 1 against mode 3 for the push-pull with the generic example MOSFETs and diodes at
/// T_j = 25 °C (hand numbers of `push_pull_losses_closed_form`).
///
/// - Conduction (switches and rectifiers): same currents up to the magnetizing current
///   (ripple ΔI_m = V_in·D·T/L_m = 24·3.75e-6/1.6875e-3 = 0.053 A, 0.7 % of I_p/n, which
///   enters the RMS² by about ΔI_m²/12) and the commutation intervals (3 ns): 1 %.
/// - Switch turn-off: hard in both modes, at I_p/n + ΔI_m/2 = 7.3333 + 0.0267 = 7.36 A in
///   mode 3: E_off part 1e5·10e-6·7.36/10·0.48 = 0.3533 W (mode 1: 0.352 W at 7.333 A),
///   1 %.
/// - Switch turn-on: E_on at I_v/n and V_in, lowered by the leakage of 16.875 nH (loop
///   L_eff = 12.66 nH, see the clamp): t_ri = 20e-6/(10·100) = 20 ns, di/dt = 10 A/20 ns·√0.6 =
///   0.387298 A/ns, L_c = 24/0.387298 = 61.968 nH, factor 1/(1 + 12.656/61.968) = 0.830400:
///   0.288·0.830400 = 0.239155 W. (Until 3.15 mode 3 had no
///   turn-on energy and no recovery, because ideal switches commutate through the leakage at zero
///   current; real parts do not.)
/// - Rectifier recovery at I_v/2 in both modes: 0.072 W, 1 %.
/// - Clamp: each turn-off resets the primary half's leakage l_lk/2 in series with the two
///   secondary halves in parallel (n²·l_lk/(4·n²)), L_eff = 0.75·l_lk = 12.66 nH, against
///   V_cl − V_in (the secondary freewheels, emf ≈ 0): P = 2·f_sw·½·L_eff·I_off²·V_cl/(V_cl −
///   V_in) = 2e5·½·12.66e-9·7.36²·72/48 = 0.1028 W, 3 % (rectifier drops shift the emf).
#[test]
fn push_pull_mode1_matches_mode3() {
    let op = push_pull();
    let m1 = op
        .losses([&fet(), &fet()], [&diode(), &diode()], [25.0; 4])
        .unwrap();
    let tpl = PushPullTemplate::from_operating_point(
        &op,
        PushPullTemplate::nominal_c_out(&op).unwrap(),
        push_pull_devices(fet_device(), TemplateDevice::Diode(diode())),
    )
    .unwrap();
    let r = simulate_periodic(
        &PeriodicTemplate::PushPull(tpl),
        &JunctionTemperature::Fixed(25.0),
        &shooting_opts(op.f_sw),
    )
    .unwrap();
    let i_off = 11.0 / 1.5 + 0.5 * 24.0 * 0.375e-5 / (100.0 * 2.25 * 7.5e-6);
    for k in 0..2 {
        let sw = r.losses.devices[k].losses;
        let rect = r.losses.devices[2 + k].losses;
        assert_close(sw.conduction, m1.switches[k].conduction, 1e-2, 0.0);
        let p_off = 1e5 * 10e-6 * i_off / 10.0 * 0.48;
        assert_close(sw.switching, p_off + 0.239_155, 1e-2, 0.0);
        assert!(sw.switching < m1.switches[k].switching);
        assert_close(rect.conduction, m1.rectifiers[k].conduction, 1e-2, 0.0);
        assert_close(rect.switching, 0.072, 1e-2, 0.0);
    }
    let l_eff = 0.75 * 1e-3 * 2.25 * 7.5e-6;
    let p_clamp = 2.0 * 1e5 * 0.5 * l_eff * i_off * i_off * 72.0 / 48.0;
    assert_close(r.power("V_cl").unwrap(), p_clamp, 3e-2, 0.0);
    // Symmetry of the two halves.
    let (a, b) = (r.losses.devices[0].losses, r.losses.devices[1].losses);
    assert_close(a.total(), b.total(), 1e-4, 0.0);
}

/// Flyback transition currents (V23-AI-02): the hard/soft rule of the module docs, written
/// out for the three cases.
///
/// - CCM without leakage (`flyback-ccm` reference case, hand numbers of
///   `flyback_ccm_conversion_ratio_and_currents`): hard turn-on at I_v = 0.7 A, turn-off at
///   I_pk = 2.3 A, the rectifier takes n·I_pk = 4.6 A and recovers at n·I_v = 1.4 A; mean
///   on-time magnetizing current (I_v + I_pk)/2 = I_out/(n·(1 − D)) = 1.5 A.
/// - CCM with leakage: the leakage limits di/dt, the switch turns on at zero current and the
///   rectifier current falls to zero through the leakage (no recovery) and rises from zero
///   during the clamp reset.
/// - DCM without leakage (`flyback-dcm`): turn-on at zero current, the rectifier takes
///   n·I_pk at once and stops at zero current.
#[test]
fn flyback_transition_currents() {
    let w = flyback(2.0, 0.0).waveforms().unwrap();
    assert!(!w.zero_current_turn_on);
    assert_close(w.i_m_on_avg, 1.5, 1e-12, 0.0);
    assert_close(w.i_switch_on, 0.7, 1e-12, 0.0);
    assert_close(w.i_switch_off, 2.3, 1e-12, 0.0);
    assert_close(w.i_rectifier_on, 4.6, 1e-12, 0.0);
    assert_close(w.i_rectifier_off, 1.4, 1e-12, 0.0);
    assert_eq!(w.t_reset, 0.0);

    let w = flyback(2.0, 1e-6).waveforms().unwrap();
    assert!(w.zero_current_turn_on);
    assert_eq!(
        (w.i_switch_on, w.i_rectifier_on, w.i_rectifier_off),
        (0.0, 0.0, 0.0)
    );
    // I_pk of `flyback_clamp_loss_closed_form` (exact CCM model since v2.11.0, the constant
    // changed from I_out/(n·(1 − D)) + ΔI/2 with the issue #246 fix); t_r = L_lk·I_pk/(V_cl −
    // n·V_out).
    let (_, d_i, i_mid) = ccm_exact(2.0, 1e-6);
    let i_pk = i_mid + 0.5 * d_i;
    assert_close(w.i_switch_off, i_pk, 1e-12, 0.0);
    assert_close(w.t_reset, 1e-6 * i_pk / 36.0, 1e-12, 0.0);

    let w = flyback(0.5, 0.0).waveforms().unwrap();
    assert!(w.zero_current_turn_on);
    let i_pk = 48.0 * 0.25 * (2.0f64 * 100e-6 * 100e3 / 24.0).sqrt() * 1e-5 / 100e-6;
    assert_close(w.i_m_on_avg, 0.5 * i_pk, 1e-12, 0.0);
    assert_eq!(w.i_switch_on, 0.0);
    assert_close(w.i_rectifier_on, 2.0 * i_pk, 1e-12, 0.0);
    assert_close(w.i_rectifier_peak, 2.0 * i_pk, 1e-12, 0.0);
    assert_eq!(w.i_rectifier_off, 0.0);
}

/// Flyback in DCM with leakage and RCD clamp against the exact solution of the ideal circuit
/// (reference case `tests/reference/topology/flyback-dcm-rcd-clamp`, V23-VER-02: closed form
/// from the energy balance (Erickson & Maksimović, 3rd ed., ch. 5/6; RCD-clamp energy as in
/// Basso, *Switch-Mode Power Supplies*), cross-checked by the simulating oracle
/// `tests/oracle/v23_flyback.py`). Hand numbers of the case README:
/// κ = L_m − L_lk·n·V_out/(V_cl − n·V_out) = 99.3333 µH, I_pk = √(2·P_out·T/κ) = 1.099115 A,
/// D = (L_m + L_lk)·I_pk/(V_in·T) = 0.231272, t_r = L_lk·I_pk/36 V = 30.53 ns,
/// i_m(t_r) = I_pk − 24·t_r/L_m = 1.091788 A, secondary peak 2.183576 A, rectifier I_rms =
/// 0.853146 A, I_avg = 0.5 A, clamp 0.100671 W.
///
/// The rectifier current is also integrated here over the period from the piecewise-linear
/// circuit waveform (rise 0 → n·i_m(t_r) during t_r, linear fall at n²·V_out/L_m to zero):
/// its mean must be I_out (charge balance of the output) and its RMS the case value.
#[test]
fn flyback_dcm_with_clamp_matches_the_exact_circuit() {
    let op = flyback(0.5, 1e-6);
    let w = op.waveforms().unwrap();
    assert_eq!(w.mode, FlybackMode::Discontinuous);
    assert_close(w.duty, 0.231_272_105_781_807_76, 1e-9, 0.0);
    assert_close(w.i_peak, 1.099_114_958_170_967_6, 1e-9, 0.0);
    assert_close(w.p_clamp, 0.100_671_140_939_597_31, 1e-9, 0.0);
    assert_close(w.i_switch_avg, 0.127_097_315_436_241_61, 1e-9, 0.0);
    assert_close(w.i_switch_rms, 0.305_171_602_588_168_94, 1e-9, 0.0);
    assert_close(w.i_rectifier_rms, 0.853_146_148_135_044_3, 1e-9, 0.0);
    assert_close(w.i_rectifier_avg, 0.5, 1e-12, 0.0);
    assert_close(w.t_reset, 30.53e-9, 1e-3, 0.0);
    assert_close(w.i_rectifier_peak, 2.183_576, 1e-6, 0.0);
    assert_eq!((w.i_rectifier_on, w.i_rectifier_off), (0.0, 0.0));

    // Independent integration of the circuit waveform (time in units of T = 10 µs).
    let i_pk = 1.099_114_958_170_967_6;
    let d = 0.231_272_105_781_807_76;
    let t_r = 1e-6 * i_pk / 36.0 / 1e-5;
    let i_m1 = i_pk - 24.0 * t_r * 1e-5 / 100e-6;
    let t_f = 100e-6 * i_m1 / 24.0 / 1e-5;
    let (avg, ms) = mean_and_ms(2_000_000, |t| {
        let x = t - d;
        if x < 0.0 {
            0.0
        } else if x < t_r {
            2.0 * i_m1 * x / t_r
        } else if x < t_r + t_f {
            2.0 * i_m1 * (1.0 - (x - t_r) / t_f)
        } else {
            0.0
        }
    });
    assert_close(avg, 0.5, 1e-5, 0.0);
    assert_close(ms.sqrt(), w.i_rectifier_rms, 1e-5, 0.0);
}

/// Push-pull waveform quantities (V23-AI-02) at the hand-number point of
/// `push_pull_losses_closed_form` (D = 0.375, I_v = 9 A, I_p = 11 A, n = 1.5): the switch
/// and rectifier currents are integrated over one period from the piecewise-linear waveforms
/// of the push-pull isolated buck (Erickson & Maksimović, 3rd ed., ch. 6): switch a carries
/// i_L/n during [0, D·T); rectifier a carries i_L then, i_L/2 while freewheeling and 0 while
/// switch b conducts. Transition currents: switch on I_v/n = 6 A, off I_p/n = 7.3333 A;
/// rectifier on I_p/2 = 5.5 A (switch b turns off and the freewheeling share starts), off
/// I_v/2 = 4.5 A (switch a turns on); blocking 2·V_in = 48 V and 2·V_in/n = 32 V; input
/// current from the power balance V_out·I_out/V_in = 120/24 = 5 A.
#[test]
fn push_pull_waveforms_closed_form() {
    let w = push_pull().waveforms().unwrap();
    let d = 0.375;
    let i_l = |x: f64, rising: bool, len: f64| {
        if rising {
            9.0 + 2.0 * x / len
        } else {
            11.0 - 2.0 * x / len
        }
    };
    let (sw_avg, sw_ms) = mean_and_ms(400_000, |t| if t < d { i_l(t, true, d) / 1.5 } else { 0.0 });
    let (re_avg, re_ms) = mean_and_ms(400_000, |t| {
        if t < d {
            i_l(t, true, d)
        } else if t < 0.5 {
            0.5 * i_l(t - d, false, 0.5 - d)
        } else if t < 0.5 + d {
            0.0
        } else {
            0.5 * i_l(t - 0.5 - d, false, 0.5 - d)
        }
    });
    assert_close(w.duty, d, 1e-12, 0.0);
    assert_close(w.i_valley, 9.0, 1e-12, 0.0);
    assert_close(w.i_peak, 11.0, 1e-12, 0.0);
    assert_close(w.i_switch_avg, 2.5, 1e-12, 0.0);
    assert_close(w.i_switch_avg, sw_avg, 1e-9, 0.0);
    assert_close(w.i_switch_rms, sw_ms.sqrt(), 1e-9, 0.0);
    assert_close(w.i_switch_on, 6.0, 1e-12, 0.0);
    assert_close(w.i_switch_off, 11.0 / 1.5, 1e-12, 0.0);
    assert_close(w.v_switch_off, 48.0, 1e-12, 0.0);
    assert_close(w.i_rectifier_avg, 5.0, 1e-12, 0.0);
    assert_close(w.i_rectifier_avg, re_avg, 1e-9, 0.0);
    assert_close(w.i_rectifier_rms, re_ms.sqrt(), 1e-9, 0.0);
    assert_close(w.i_rectifier_on, 5.5, 1e-12, 0.0);
    assert_close(w.i_rectifier_off, 4.5, 1e-12, 0.0);
    assert_close(w.v_rectifier_off, 32.0, 1e-12, 0.0);
    assert_close(w.i_in_avg, 5.0, 1e-12, 0.0);
    // The input current is the two switch currents (lossless converter).
    assert_close(w.i_in_avg, 2.0 * sw_avg, 1e-9, 0.0);
}

/// The push-pull template's recommended steady-state tolerances (V23-AI-02): ss_tol 1e-7
/// for the rectifier noise and loss_tol 1e-4 for the snubber ring (`PushPullTemplate` docs);
/// the example devices converge with them at h_max = T/100.
#[test]
fn push_pull_recommended_options_converge() {
    let op = push_pull();
    let t = PeriodicTemplate::PushPull(
        PushPullTemplate::from_operating_point(
            &op,
            PushPullTemplate::nominal_c_out(&op).unwrap(),
            push_pull_devices(fet_device(), TemplateDevice::Diode(diode())),
        )
        .unwrap(),
    );
    let o = t.recommended_options(PeriodicMode::Shooting, 1.0 / (100.0 * op.f_sw));
    assert_eq!((o.ss_tol, o.loss_tol), (1e-7, 1e-4));
    assert_eq!(o.h_max, 1e-7);
    assert!(simulate_periodic(&t, &JunctionTemperature::Fixed(25.0), &o).is_ok());
}

/// Reference case `tests/reference/topology/flyback-ccm-clamp-reset` (v2.11.0, issue #246):
/// flyback 48 V → 12 V, 4 A, n = 2, L_m = 100 µH, L_lk = 1 µH, V_cl = 60 V, 100 kHz in CCM,
/// exact for the ideal circuit (module docs of `topology::flyback`, intervals A–D). Hand
/// numbers (closed form evaluated in double precision by a separate script, see the case
/// README; 12 significant digits in the assertions, the rounded values here):
/// D_eff = 24/(48·100/101 + 24) = 0.335548173, ΔI = 48·D_eff·10 µs/101 µH = 1.594684385 A,
/// a_r = 1 µH/(2·10 µs·36 V), a_c = 1 µH/(2·10 µs·72 V), I_mid = 3.046164192 A (smaller root),
/// I_min = 2.248821999 A, I_pk = 3.843506384 A, t_r = L_lk·I_pk/36 V = 106.7641 ns,
/// t_c = L_lk·I_min/72 V = 31.2336 ns, D = D_eff + t_c/T = 0.338671537,
/// I_on = I_min + 24·t_c/L_m = 2.256318072 A, P_clamp = 1.231045111 W,
/// I_sw,avg = 1.025646773 A, P_in = 48·I_sw,avg = 49.231045111 W = P_out + P_clamp,
/// I_sw,rms = 1.786047153 A, I_rec,rms = 4.976341109 A. The old model (reset and commutation
/// neglected) gave I_pk = 3.807342 A and P_clamp = 1.207988 W.
///
/// The switch and rectifier currents are also integrated over the period from the
/// piecewise-linear waveform of the four intervals (independent of the closed-form RMS
/// expressions of the code): the rectifier mean must be I_out (charge balance) and the
/// switch mean times V_in must be P_out + P_clamp (energy balance).
#[test]
fn flyback_ccm_clamp_reset_reference() {
    let op = flyback(4.0, 1e-6);
    let w = op.waveforms().unwrap();
    assert_eq!(w.mode, FlybackMode::Continuous);
    assert_close(w.duty_eff, 0.335_548_172_757, 1e-9, 0.0);
    assert_close(w.duty, 0.338_671_536_645, 1e-9, 0.0);
    assert_close(w.i_valley, 2.248_821_998_95, 1e-9, 0.0);
    assert_close(w.i_peak, 3.843_506_384_34, 1e-9, 0.0);
    assert_close(w.i_m_on_avg, 3.046_164_191_65, 1e-9, 0.0);
    assert_close(w.i_peak - w.i_valley, 1.594_684_385_38, 1e-9, 0.0);
    assert_close(w.i_m_turn_on, 2.256_318_072_28, 1e-9, 0.0);
    assert_close(w.t_reset, 106.764_066_232e-9, 1e-9, 0.0);
    assert_close(w.t_commutation, 31.233_638_874_4e-9, 1e-9, 0.0);
    assert_close(w.p_clamp, 1.231_045_110_54, 1e-9, 0.0);
    assert_close(w.i_switch_avg, 1.025_646_773_14, 1e-9, 0.0);
    assert_close(48.0 * w.i_switch_avg, 49.231_045_110_5, 1e-9, 0.0);
    assert_close(w.i_switch_rms, 1.786_047_153_38, 1e-9, 0.0);
    assert_close(w.i_rectifier_rms, 4.976_341_108_85, 1e-9, 0.0);
    assert_close(w.i_rectifier_avg, 4.0, 1e-12, 0.0);
    assert!((48.0 * w.i_switch_avg - 48.0 - w.p_clamp).abs() < 1e-9);
    assert_eq!(
        (w.i_switch_on, w.i_rectifier_on, w.i_rectifier_off),
        (0.0, 0.0, 0.0)
    );

    // Independent integration (time in units of T = 10 µs), period starting at the turn-on.
    let (t, l_m) = (1e-5, 100e-6);
    let (i_min, i_pk, i_on) = (2.248_821_998_95, 3.843_506_384_34, 2.256_318_072_28);
    let (d, d_eff) = (0.338_671_536_645, 0.335_548_172_757);
    let x_c = 31.233_638_874_4e-9 / t;
    let x_r = 106.764_066_232e-9 / t;
    let i_mr = i_pk - 24.0 * x_r * t / l_m;
    let switch = |x: f64| {
        if x < x_c {
            i_min * x / x_c
        } else if x < d {
            i_min + (i_pk - i_min) * (x - x_c) / d_eff
        } else {
            0.0
        }
    };
    let rect = |x: f64| {
        let y = x - d;
        let x_off = 1.0 - d - x_r;
        if x < x_c {
            2.0 * i_on * (1.0 - x / x_c)
        } else if y < 0.0 {
            0.0
        } else if y < x_r {
            2.0 * i_mr * y / x_r
        } else {
            2.0 * (i_mr + (i_on - i_mr) * (y - x_r) / x_off)
        }
    };
    let (avg, ms) = mean_and_ms(4_000_000, switch);
    assert_close(48.0 * avg, 48.0 + 1.231_045_110_54, 1e-5, 0.0);
    assert_close(ms.sqrt(), w.i_switch_rms, 1e-5, 0.0);
    let (avg, ms) = mean_and_ms(4_000_000, rect);
    assert_close(avg, 4.0, 1e-5, 0.0);
    assert_close(ms.sqrt(), w.i_rectifier_rms, 1e-5, 0.0);
}

/// Mode 1 (exact CCM, reference case `flyback-ccm-clamp-reset`) against mode 3 with ideal
/// devices (r_on = 0, V_F = 0, no switching energies) and a large output capacitor (1 mF):
/// the circuit engine is the reference solver. Remaining differences: the ε share of the
/// leakage on the secondary (`FLYBACK_SECONDARY_LEAKAGE_SHARE` = 1e-3 of L_lk) and the output
/// voltage ripple I_out·D·T/C = 1.4 mV (1.1e-4 of V_out). Tolerance 0.3 % (plan v2.11.0 §2).
/// The mode-1 power balance P_in = P_out + P_clamp holds to 1e-9 W.
#[test]
fn flyback_ccm_clamp_reset_mode3() {
    let op = flyback(4.0, 1e-6);
    let w = op.waveforms().unwrap();
    assert!((op.v_in * w.i_switch_avg - op.p_out().unwrap() - w.p_clamp).abs() < 1e-9);
    let tpl = FlybackTemplate {
        operating_point: op,
        c_out: 1e-3,
        devices: vec![ideal_switch(), ideal_diode()],
    };
    let r = simulate_periodic(
        &PeriodicTemplate::Flyback(tpl),
        &JunctionTemperature::Fixed(25.0),
        &shooting_opts(op.f_sw),
    )
    .unwrap();
    let s = r.current_stats("S").unwrap();
    // Tolerances from the review of v2.11.0: the ε = 1e-3 leakage share of the template and the
    // output ripple (≈ 1.1e-4) bound P_clamp to ≈ 1e-3 and the currents to ≈ 2e-4 (measured:
    // −5.3e-4 and ≤ 4.4e-5).
    assert_close(r.power("V_cl").unwrap(), w.p_clamp, 1e-3, 0.0);
    assert_close(s.max, w.i_peak, 2e-4, 0.0);
    assert_close(s.rms, w.i_switch_rms, 2e-4, 0.0);
    assert_close(s.avg, w.i_switch_avg, 2e-4, 0.0);
    assert_close(
        r.current_stats("D").unwrap().rms,
        w.i_rectifier_rms,
        2e-4,
        0.0,
    );
    assert_close(r.current_stats("D").unwrap().avg, 4.0, 1e-4, 0.0);
}
