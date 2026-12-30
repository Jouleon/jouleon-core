//! Verification of the filter inductor (`topology::inductor`, jouleon#398) and of the output
//! capacitor current (`passives::CapacitorCurrent`, jouleon#399) of the converter operating
//! points, and of the capacitor of a simulated circuit (`PeriodicResult::capacitor`).
//!
//! Expected values are independent of the code under test: closed forms and hand values
//! written out in the comments, a brute-force integration of the waveform in this file, the
//! time-reversed buck, and the switched simulation (modes 1 and 3 share no code for the
//! currents).

mod common;

use std::f64::consts::PI;

use common::assert_close;
use jouleon_core::circuit::templates::{
    simulate_periodic, BoostTemplate, BuckLoad, BuckTemplate, FlybackTemplate, FullBridgeTemplate,
    JunctionTemperature, PeriodicResult, PeriodicTemplate, PushPullTemplate, TemplateDevice,
};
use jouleon_core::circuit::{PeriodicMode, PeriodicOptions};
use jouleon_core::losses::{
    AcResistanceFactor, DiodeParams, EnergyScaling, Excitation, InductorParams, LossWarning,
    MosfetParams, SteinmetzFitRange, SteinmetzParams, SteinmetzTemperature, WindingResistance,
};
use jouleon_core::topology::{
    BoostOperatingPoint, BuckOperatingPoint, FlybackMode, FlybackOperatingPoint,
    FullBridgeOperatingPoint, HalfBridgeOperatingPoint, PushPullOperatingPoint,
};
use jouleon_core::Error;

/// Generic inductor: ferrite-like Steinmetz parameters, E core with A_e = 800 mm²,
/// V_e = 150 cm³, N = 50, 20 mΩ, no AC factor.
fn inductor() -> InductorParams {
    InductorParams {
        core: SteinmetzParams {
            k: 1.5,
            alpha: 1.4,
            beta: 2.4,
        },
        v_e: 150e-6,
        a_e: 800e-6,
        turns: 50,
        winding: WindingResistance {
            r_dc_20: 0.02,
            alpha_t: 0.0,
            ac_factor: AcResistanceFactor::None,
        },
        steinmetz_t: None,
    }
}

/// Core loss in W by the iGSE (Venkatachalam et al. 2002, eq. (13)) of straight flux ramps
/// `(ΔB_k in T, Δt_k in s)` that form one minor-loop-free cycle with the swing `db` in T:
/// `P = V_e·k_i·ΔB^(β−α)·(1/T)·Σ |ΔB_k/Δt_k|^α·Δt_k`,
/// `k_i = k/((2π)^(α−1)·∫₀^{2π}|cos θ|^α·2^(β−α) dθ)`, the integral by the midpoint rule.
fn igse(p: &InductorParams, period: f64, db: f64, ramps: &[(f64, f64)]) -> f64 {
    let (a, b) = (p.core.alpha, p.core.beta);
    let n = 2_000_000;
    let h = 2.0 * PI / f64::from(n);
    let integral: f64 = (0..n)
        .map(|j| ((f64::from(j) + 0.5) * h).cos().abs().powf(a) * h)
        .sum();
    let k_i = p.core.k / ((2.0 * PI).powf(a - 1.0) * integral * 2f64.powf(b - a));
    let sum: f64 = ramps
        .iter()
        .map(|(d, dt)| (d.abs() / dt).powf(a) * dt)
        .sum();
    p.v_e * k_i * db.powf(b - a) * sum / period
}

/// Boost of the get-started guide: 400 V to 850 V, 25 A input current, 5 A ripple, 100 kHz.
fn boost() -> BoostOperatingPoint {
    BoostOperatingPoint {
        v_in: 400.0,
        v_out: 850.0,
        i_out: 25.0 * 400.0 / 850.0,
        i_ripple: 5.0,
        f_sw: 100e3,
    }
}

#[test]
fn boost_inductor_by_hand() {
    let (op, ind) = (boost(), inductor());
    let w = op.inductor_waveform(true).unwrap();
    // D = 1 − 400/850 = 9/17, L = V_in·D/(ΔI·f) = 400·(9/17)/(5·1e5) = 423.529 µH.
    let d = 9.0 / 17.0;
    assert_close(w.l, 423.529_411_764_7e-6, 1e-12, 0.0);
    // Faraday: ΔB = V_in·D·T/(N·A_e) = 400·5.294 118 µs/(50·800 mm²) = 52.941 mT, B̂ = ΔB/2.
    let db = 52.941_176_47e-3;
    let r = w.losses(&ind, 60.0, None).unwrap();
    assert_close(r.b_peak, db / 2.0, 1e-9, 0.0);
    // B_max = L·I_pk/(N·A_e) = 423.529 µH·27.5 A/0.04 m² = 291.176 mT.
    assert_close(r.b_max, 0.291_176_470_6, 1e-9, 0.0);
    // I_rms² = 25² + 5²/12 = 627.083 33 A², P_Cu = 0.02 Ω·627.083 33 A² = 12.541 667 W.
    assert_close(r.i_rms, 627.083_333_333_f64.sqrt(), 1e-9, 0.0);
    assert_close(r.losses.p_winding, 12.541_666_67, 1e-9, 0.0);
    let t = 1e-5;
    let want = igse(&ind, t, db, &[(db, d * t), (-db, (1.0 - d) * t)]);
    assert_close(r.losses.p_core, want, 1e-6, 0.0);
    // The DC flux is 10 times B̂: the core loss ignores the bias and says so.
    assert!(r
        .warnings
        .iter()
        .any(|w| matches!(w, LossWarning::DcBiasNotModelled { .. })));
}

/// A boost from V_1 to V_2 is the time-reversed buck from V_2 to V_1 (same inductor current
/// average, ripple and volt-seconds; the iGSE and the harmonic amplitudes do not change under
/// time reversal), so its inductor has the losses of the buck's closed-form model.
#[test]
fn boost_equals_the_mirrored_buck() {
    let (op, mut ind) = (boost(), inductor());
    ind.winding.alpha_t = 0.00393;
    ind.steinmetz_t = Some(SteinmetzTemperature {
        ct0: 2.0,
        ct1: 0.02,
        ct2: 1e-4,
    });
    let buck = BuckOperatingPoint {
        v_in: op.v_out,
        v_out: op.v_in,
        i_out: 25.0,
        i_ripple: 5.0,
        f_sw: 100e3,
    };
    let w = op.inductor_waveform(true).unwrap();
    let (a, b) = (
        w.losses(&ind, 80.0, None).unwrap().losses,
        buck.inductor_losses(&ind, 80.0).unwrap(),
    );
    assert_close(a.p_core, b.p_core, 1e-9, 0.0);
    assert_close(a.p_winding, b.p_winding, 1e-9, 0.0);
    let (a, b) = (
        w.losses_coupled(&ind, 2.0, 40.0, None).unwrap(),
        buck.inductor_losses_coupled(&ind, 2.0, 40.0).unwrap(),
    );
    assert_close(a.t_winding, b.t_winding, 1e-7, 0.0);
    assert_close(a.losses.losses.total(), b.losses.total(), 1e-7, 0.0);
    // The same through the buck's own waveform.
    let c = buck
        .inductor_waveform()
        .unwrap()
        .losses(&ind, 80.0, None)
        .unwrap();
    let d = buck.inductor_losses(&ind, 80.0).unwrap();
    assert_close(c.losses.total(), d.total(), 1e-9, 0.0);
}

/// Core-loss temperature factor c_T(T) = ct0 − ct1·T + ct2·T² in the waveform model
/// (simulation modes 2/3 use the same function): c_T(80 °C) = 2 − 1.6 + 0.64 = 1.04.
#[test]
fn waveform_core_loss_follows_the_temperature_factor() {
    let mut ind = inductor();
    let w = boost().inductor_waveform(true).unwrap();
    let base = w.losses(&ind, 80.0, None).unwrap().losses.p_core;
    ind.steinmetz_t = Some(SteinmetzTemperature {
        ct0: 2.0,
        ct1: 0.02,
        ct2: 1e-4,
    });
    let got = w.losses(&ind, 80.0, None).unwrap().losses.p_core;
    assert_close(got, 1.04 * base, 1e-12, 0.0);
}

#[test]
fn boost_inductor_in_dcm() {
    // 12 V to 24 V, D_c = 0.5, ΔI = 4 A, I_L = 0.5 A < ΔI/2 (diode): r = √(2·0.5/4) = 0.5,
    // D = D_2 = 0.25, I_pk = √(2·0.5·4) = 2 A (Erickson & Maksimović, ch. 5).
    let op = BoostOperatingPoint {
        v_in: 12.0,
        v_out: 24.0,
        i_out: 0.25,
        i_ripple: 4.0,
        f_sw: 100e3,
    };
    let ind = inductor();
    let w = op.inductor_waveform(false).unwrap();
    // L = 12·0.5/(4·1e5) = 15 µH; I_rms² = I_pk²·(D + D_2)/3 = 4·0.5/3.
    assert_close(w.l, 15e-6, 1e-12, 0.0);
    let r = w.losses(&ind, 25.0, None).unwrap();
    assert_close(r.i_rms, (2.0_f64 / 3.0).sqrt(), 1e-9, 0.0);
    assert_close(r.losses.p_winding, 0.02 * 2.0 / 3.0, 1e-9, 0.0);
    // ΔB = L·I_pk/(N·A_e) = 30 µVs/0.04 m² = 0.75 mT, no loss in the zero-current interval.
    let (db, t) = (0.75e-3, 1e-5);
    assert_close(r.b_peak, db / 2.0, 1e-9, 0.0);
    let want = igse(&ind, t, db, &[(db, 0.25 * t), (-db, 0.25 * t)]);
    assert_close(r.losses.p_core, want, 1e-6, 0.0);
    match w.excitation {
        Excitation::TriangleDcm {
            i_peak,
            d_rise,
            d_fall,
            ..
        } => {
            assert_close(i_peak, 2.0, 1e-12, 0.0);
            assert_close(d_rise, 0.25, 1e-12, 0.0);
            assert_close(d_fall, 0.25, 1e-12, 0.0);
        }
        e => panic!("{e:?}"),
    }
    // A synchronous rectifier stays in CCM: I_rms² = 0.5² + 4²/12.
    let r = op
        .inductor_waveform(true)
        .unwrap()
        .losses(&ind, 25.0, None)
        .unwrap();
    assert_close(r.i_rms, (0.25_f64 + 16.0 / 12.0).sqrt(), 1e-9, 0.0);
}

#[test]
fn half_bridge_inductor_in_both_directions() {
    let ind = inductor();
    let buck = BuckOperatingPoint {
        v_in: 800.0,
        v_out: 300.0,
        i_out: 30.0,
        i_ripple: 8.0,
        f_sw: 50e3,
    };
    let want = buck.inductor_losses(&ind, 70.0).unwrap();
    for sign in [1.0, -1.0] {
        let op = HalfBridgeOperatingPoint {
            v_dc: 800.0,
            v_out: 300.0,
            i_l_avg: 30.0 * sign,
            i_ripple: 8.0,
            f_sw: 50e3,
        };
        // L = (800 − 300)·0.375/(8·50e3) = 468.75 µH.
        assert_close(op.inductance().unwrap(), 468.75e-6, 1e-12, 0.0);
        let r = op
            .inductor_waveform()
            .unwrap()
            .losses(&ind, 70.0, None)
            .unwrap();
        assert_close(r.losses.p_core, want.p_core, 1e-9, 0.0);
        assert_close(r.losses.p_winding, want.p_winding, 1e-9, 0.0);
        // The capacitor takes the ripple only: ΔI/√12 = 2.309 401 A.
        let c = op.output_capacitor_current().unwrap();
        assert_close(c.i_rms().unwrap(), 2.309_401_077, 1e-9, 0.0);
        // |B| peaks at |I| + ΔI/2 = 34 A in both directions.
        assert_close(r.b_max, 468.75e-6 * 34.0 / 0.04, 1e-9, 0.0);
    }
}

fn push_pull() -> PushPullOperatingPoint {
    PushPullOperatingPoint {
        v_in: 48.0,
        v_out: 12.0,
        i_out: 20.0,
        n: 1.5,
        i_ripple: 4.0,
        f_sw: 100e3,
    }
}

/// Behind the rectifier the push-pull and the full bridge without leakage are a buck from
/// V_in/n at twice the switching frequency (Erickson & Maksimović, ch. 6).
#[test]
fn isolated_bucks_equal_the_buck_at_twice_the_frequency() {
    let ind = inductor();
    let buck = BuckOperatingPoint {
        v_in: 32.0,
        v_out: 12.0,
        i_out: 20.0,
        i_ripple: 4.0,
        f_sw: 200e3,
    };
    let want = buck.inductor_losses(&ind, 50.0).unwrap();
    let fb = full_bridge(0.0);
    for (name, w) in [
        ("push-pull", push_pull().inductor_waveform().unwrap()),
        ("full bridge", fb.inductor_waveform().unwrap()),
    ] {
        // L = (32 − 12)·0.375/(4·200e3) = 9.375 µH.
        assert_close(w.l, 9.375e-6, 1e-9, 0.0);
        let r = w.losses(&ind, 50.0, None).unwrap().losses;
        println!("{name}");
        assert_close(r.p_core, want.p_core, 1e-7, 0.0);
        assert_close(r.p_winding, want.p_winding, 1e-7, 0.0);
    }
}

fn full_bridge(l_lk: f64) -> FullBridgeOperatingPoint {
    FullBridgeOperatingPoint {
        v_in: 48.0,
        v_out: 12.0,
        i_out: 20.0,
        n: 1.5,
        l_lk,
        i_ripple: 4.0,
        f_sw: 100e3,
        c_oss: 0.0,
    }
}

/// With leakage the volt-seconds of the inductor still balance: ΔB·N·A_e = L_o·ΔI, and the
/// falling part of the period takes the volt-seconds V_out·t_c + (V_out/L′)·L_o·t_f.
#[test]
fn full_bridge_inductor_with_leakage() {
    let (op, ind) = (full_bridge(0.3e-6), inductor());
    let wf = op.waveforms().unwrap();
    let w = op.inductor_waveform().unwrap();
    assert_eq!(w.t.len(), 4);
    let r = w.losses(&ind, 50.0, None).unwrap();
    let (t_h, l_o) = (5e-6, wf.l_out.unwrap());
    let db = l_o * 4.0 / 0.04;
    assert_close(r.b_peak, db / 2.0, 1e-9, 0.0);
    // Ramps by hand from the slopes: −V_out/L_o over t_c, rise ΔI over D_eff·T_h, rest.
    let t_c = wf.t_commutation;
    let db_c = 12.0 * t_c / 0.04;
    let want = igse(
        &ind,
        t_h,
        db,
        &[
            (-db_c, t_c),
            (db, wf.duty_eff * t_h),
            (-(db - db_c), t_h * (1.0 - wf.duty_eff) - t_c),
        ],
    );
    assert_close(r.losses.p_core, want, 1e-6, 0.0);
}

#[test]
fn inductor_needs_ripple_and_reports_the_fit_range() {
    let flat = BoostOperatingPoint {
        i_ripple: 0.0,
        ..boost()
    };
    assert!(matches!(
        flat.inductor_waveform(true),
        Err(Error::InvalidParameter(_))
    ));
    let no_load = BoostOperatingPoint {
        i_out: 0.0,
        ..boost()
    };
    let idle = no_load.inductor_waveform(false).unwrap();
    let r = idle.losses(&inductor(), 60.0, None).unwrap();
    assert_eq!((r.losses.total(), r.i_rms, r.b_max), (0.0, 0.0, 0.0));
    let mut pp = push_pull();
    pp.i_ripple = 0.0;
    let invalid = |r: jouleon_core::Result<_>| matches!(r, Err(Error::InvalidParameter(_)));
    assert!(invalid(pp.inductor_waveform()));
    let fb = FullBridgeOperatingPoint {
        i_ripple: 0.0,
        ..full_bridge(0.0)
    };
    assert!(invalid(fb.inductor_waveform()));
    // One rounding step below V_out = V_in/n the on-time fills the period; far outside every
    // real converter L underflows to 0 H. Both are errors, not a waveform.
    let mut full = push_pull();
    (full.v_in, full.n) = (49.5, 0.4);
    full.v_out = 123.749_999_999_999_99;
    assert!(invalid(full.inductor_waveform()));
    let tiny = BoostOperatingPoint {
        v_in: 1e-200,
        v_out: 2e-200,
        i_ripple: 1e200,
        ..boost()
    };
    assert!(invalid(tiny.inductor_waveform(true)));
    // Rising ramp at f/(2D) = 94.4 kHz, falling at f/(2(1 − D)) = 106.25 kHz: a fit up to
    // 100 kHz is left by the falling ramp.
    let fit = SteinmetzFitRange {
        f_max: Some(100e3),
        ..SteinmetzFitRange::default()
    };
    let w = boost().inductor_waveform(true).unwrap();
    let r = w.losses(&inductor(), 60.0, Some(&fit)).unwrap();
    let f: Vec<f64> = r
        .warnings
        .iter()
        .filter_map(|w| match w {
            LossWarning::OutsideSteinmetzFitRange { value, .. } => Some(*value),
            _ => None,
        })
        .collect();
    assert_eq!(f.len(), 1, "only the falling ramp: {:?}", r.warnings);
    assert!((f[0] / 106.25e3 - 1.0).abs() < 1e-9);
}

/// The waveform of a diode boost is continuous where CCM ends (I_L = ΔI/2, Erickson &
/// Maksimović, ch. 5): on both sides 0 → ΔI → 0 over the whole period.
#[test]
fn boost_waveform_is_continuous_at_the_dcm_boundary() {
    let edge = boost().i_ripple / 2.0 * boost().v_in / boost().v_out;
    for scale in [1.0 - 1e-9, 1.0, 1.0 + 1e-9] {
        let op = BoostOperatingPoint {
            i_out: edge * scale,
            ..boost()
        };
        let w = op.inductor_waveform(false).unwrap();
        let peak = w.i.iter().copied().fold(f64::MIN, f64::max);
        let valley = w.i.iter().copied().fold(f64::MAX, f64::min);
        assert!((peak / op.i_ripple - 1.0).abs() < 1e-8, "{scale}: {peak} A");
        assert!(valley.abs() < 1e-8 * op.i_ripple, "{scale}: {valley} A");
        let r = w.losses(&inductor(), 60.0, None).unwrap();
        // RMS of a triangle that starts at zero.
        assert!((r.i_rms / (op.i_ripple / 3f64.sqrt()) - 1.0).abs() < 1e-7);
    }
}

// ---------------------------------------------------------------------------------------
// Output capacitor

/// Brute force: RMS current in A and peak-to-peak voltage in V of C in series with ESR for the
/// node current `i(t)` with the period `t`, by a midpoint sum over `steps` samples.
fn brute_force(t: f64, steps: usize, c: f64, esr: f64, i: impl Fn(f64) -> f64) -> (f64, f64) {
    let dt = t / steps as f64;
    let x: Vec<f64> = (0..steps).map(|k| i((k as f64 + 0.5) * dt)).collect();
    let mean = x.iter().sum::<f64>() / steps as f64;
    let ms = x.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / steps as f64;
    let (mut q, mut lo, mut hi) = (0.0_f64, f64::INFINITY, f64::NEG_INFINITY);
    for x in x {
        let ic = x - mean;
        let v = (q + 0.5 * ic * dt) / c + esr * ic;
        q += ic * dt;
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (ms.sqrt(), hi - lo)
}

#[test]
fn buck_capacitor_by_hand() {
    let op = BuckOperatingPoint {
        v_in: 48.0,
        v_out: 12.0,
        i_out: 20.0,
        i_ripple: 6.0,
        f_sw: 100e3,
    };
    let c = op.output_capacitor_current().unwrap();
    // ΔI/√12 = 1.732 051 A; 10 mΩ: 30 mW.
    assert_close(c.i_rms().unwrap(), 3f64.sqrt(), 1e-12, 0.0);
    assert_close(c.esr_loss(0.01).unwrap(), 0.03, 1e-12, 0.0);
    // Without ESR ΔV = ΔI/(8·f·C) = 6/(8·1e5·100 µF) = 75 mV, as `output_voltage_ripple`.
    assert_close(c.voltage_ripple(100e-6, 0.0).unwrap(), 0.075, 1e-12, 0.0);
    // Large capacitance: only the ESR counts, ΔV = ESR·ΔI = 60 mV.
    assert_close(c.voltage_ripple(1e3, 0.01).unwrap(), 0.06, 1e-6, 0.0);
    // Both parts together: more than each, less than the sum; brute force for the value.
    let (d, t) = (0.25, 1e-5);
    let tri = |x: f64| {
        if x < d * t {
            17.0 + 6.0 * x / (d * t)
        } else {
            23.0 - 6.0 * (x - d * t) / ((1.0 - d) * t)
        }
    };
    let (rms, dv) = brute_force(t, 400_000, 100e-6, 0.01, tri);
    assert_close(c.i_rms().unwrap(), rms, 1e-5, 0.0);
    let got = c.voltage_ripple(100e-6, 0.01).unwrap();
    assert_close(got, dv, 1e-5, 0.0);
    assert!(got > 0.075 && got < 0.135);
}

#[test]
fn boost_capacitor_by_hand() {
    let op = boost();
    let c = op.output_capacitor_current(true).unwrap();
    // Rectifier: (1 − D)·(25² + 5²/12) = (8/17)·627.083 33 = 295.098 04 A²;
    // minus I_out² = (200/17)² = 138.408 30 A²: I_C = √156.689 74 = 12.517 577 A.
    assert_close(c.i_rms().unwrap(), 12.517_577, 1e-7, 0.0);
    // The current jumps by I_pk = 27.5 A when the rectifier takes over: ESR step 0.55 V with
    // 20 mΩ. Compared with the brute-force integration.
    let (d, t, cap, esr) = (9.0 / 17.0, 1e-5, 7.5e-6, 0.02);
    let i = |x: f64| {
        if x < d * t {
            0.0
        } else {
            27.5 - 5.0 * (x - d * t) / ((1.0 - d) * t)
        }
    };
    let (rms, dv) = brute_force(t, 400_000, cap, esr, i);
    assert_close(c.i_rms().unwrap(), rms, 1e-5, 0.0);
    assert_close(c.voltage_ripple(cap, esr).unwrap(), dv, 1e-4, 0.0);
    assert_close(
        c.voltage_ripple(cap, 0.0).unwrap(),
        op.output_voltage_ripple(true, cap).unwrap(),
        1e-9,
        0.0,
    );
}

#[test]
fn inductance_overflow_is_an_error() {
    let op = BoostOperatingPoint {
        v_in: 1e200,
        v_out: 2e200,
        i_ripple: 1e-200,
        ..boost()
    };
    assert!(op.inductance().is_err());
    assert!(op.inductor_waveform(true).is_err());
}

#[test]
fn other_output_capacitors() {
    // Push-pull and full bridge without leakage: ΔI/√12.
    let want = 4.0 / 12f64.sqrt();
    let pp = push_pull().output_capacitor_current().unwrap();
    assert_close(pp.i_rms().unwrap(), want, 1e-12, 0.0);
    let fb = full_bridge(0.0).output_capacitor_current().unwrap();
    assert_close(fb.i_rms().unwrap(), want, 1e-9, 0.0);
    // Flyback: √(I_rect,rms² − I_out²) with the model's own closed-form rectifier RMS.
    for i_out in [0.3, 3.0] {
        let op = flyback(i_out);
        let w = op.waveforms().unwrap();
        assert_eq!(w.mode == FlybackMode::Continuous, i_out > 1.0);
        let want = (w.i_rectifier_rms.powi(2) - i_out * i_out).sqrt();
        let c = op.output_capacitor_current().unwrap();
        assert_close(c.i_rms().unwrap(), want, 1e-9, 0.0);
    }
    // Flyback in DCM by hand: I_pk = √(2·V_out·I_out·T/L_m), rectifier for D₂ = L_m·I_pk·f/(n·V_out)
    // with the peak n·I_pk, so I_C² = (n·I_pk)²·D₂/3 − I_out².
    let op = flyback(0.3);
    let i_pk = (2.0 * op.v_out * op.i_out / (op.l_m * op.f_sw)).sqrt();
    let d_2 = op.l_m * i_pk * op.f_sw / (op.n * op.v_out);
    let want = ((op.n * i_pk).powi(2) * d_2 / 3.0 - op.i_out * op.i_out).sqrt();
    let c = op.output_capacitor_current().unwrap();
    assert_close(c.i_rms().unwrap(), want, 1e-9, 0.0);
    // Diode boost in DCM, 12 V to 24 V, 0.25 A, 4 A CCM ripple: the energy balance
    // L·I_pk²·f/2 = P_out·(1 − V_in/V_out) gives I_pk = 2 A and D₂ = 0.25, so
    // I_C² = 2²·0.25/3 − 0.25² = 0.270 833 A², I_C = 0.520 416 5 A.
    let dcm = BoostOperatingPoint {
        v_in: 12.0,
        v_out: 24.0,
        i_out: 0.25,
        i_ripple: 4.0,
        ..boost()
    };
    let c = dcm.output_capacitor_current(false).unwrap();
    assert_close(c.i_rms().unwrap(), 0.520_416_5, 1e-6, 0.0);
    // No ripple, no capacitor current, no loss.
    let flat = BuckOperatingPoint {
        v_in: 48.0,
        v_out: 12.3,
        i_out: 19.7,
        i_ripple: 0.0,
        f_sw: 100e3,
    };
    let c = flat.output_capacitor_current().unwrap();
    assert_eq!(c.i_rms().unwrap(), 0.0);
    assert_eq!(c.voltage_ripple(1e-6, 0.1).unwrap(), 0.0);
    for esr in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(c.esr_loss(esr), Err(Error::InvalidParameter(_))));
        assert!(c.voltage_ripple(1e-6, esr).is_err());
    }
    assert!(c.voltage_ripple(0.0, 0.0).is_err());
}

fn flyback(i_out: f64) -> FlybackOperatingPoint {
    FlybackOperatingPoint {
        v_in: 48.0,
        v_out: 12.0,
        i_out,
        n: 4.0,
        l_m: 100e-6,
        l_lk: 0.0,
        v_clamp: 100.0,
        f_sw: 100e3,
        c_oss: 0.0,
    }
}

// ---------------------------------------------------------------------------------------
// Mode 1 against the switched simulation (mode 3)

fn run(t: &PeriodicTemplate, f: f64) -> PeriodicResult {
    let mut opts = PeriodicOptions::new(PeriodicMode::Shooting, 1.0 / (200.0 * f));
    // The same tolerances as the reference tests of the isolated converters.
    opts.ss_tol = 1e-7;
    opts.loss_tol = 1e-5;
    simulate_periodic(t, &JunctionTemperature::Fixed(25.0), &opts).unwrap()
}

fn small_fet() -> MosfetParams {
    MosfetParams {
        r_ds_on_25: 1e-4,
        r_ds_on_tc: 0.0,
        e_on_ref: 0.0,
        e_off_ref: 0.0,
        i_ref: 10.0,
        v_ref: 100.0,
        e_on_tc: 0.0,
        e_off_tc: 0.0,
        freewheel: Default::default(),
    }
}

fn small_diode() -> DiodeParams {
    DiodeParams {
        t_j_ref: 25.0,
        v_f0_ref: 0.0,
        v_f0_tc: 0.0,
        r_f_ref: 1e-4,
        r_f_tc: 0.0,
        e_rec_ref: 0.0,
        recovery: None,
        e_scaling: EnergyScaling::linear(10.0, 100.0, 25.0),
    }
}

fn fet_device() -> TemplateDevice {
    TemplateDevice::Mosfet {
        params: small_fet(),
        body_diode: None,
    }
}

/// `switches` MOSFETs, then `rectifiers` diodes.
fn devices(switches: usize, rectifiers: usize) -> Vec<TemplateDevice> {
    let mut d = vec![fet_device(); switches];
    d.extend(vec![TemplateDevice::Diode(small_diode()); rectifiers]);
    d
}

#[test]
fn simulated_buck_and_boost_match_the_analytic_passives() {
    let ind = inductor();
    let buck = BuckOperatingPoint {
        v_in: 48.0,
        v_out: 12.0,
        i_out: 20.0,
        i_ripple: 6.0,
        f_sw: 100e3,
    };
    let (c, esr) = (300e-6, 0.005);
    let r = run(
        &PeriodicTemplate::Buck(BuckTemplate {
            v_in: 48.0,
            duty: 0.25,
            f_sw: 100e3,
            t_dead: 0.0,
            l: buck.inductance().unwrap(),
            r_l: 0.0,
            c_out: c,
            esr,
            load: BuckLoad::Resistor { r: 0.6 },
            high_side: fet_device(),
            low_side: fet_device(),
        }),
        100e3,
    );
    check(
        &r,
        ("L", "C"),
        &buck.inductor_waveform().unwrap(),
        &buck.output_capacitor_current().unwrap(),
        c,
        esr,
        &ind,
    );
    // The resistor in the circuit dissipates the same loss.
    let p = r.capacitor("C", esr).unwrap().p_esr;
    assert_close(p, r.power("ESR").unwrap(), 1e-3, 0.0);

    let op = boost();
    let c = 30e-6;
    let mut t = BoostTemplate::from_operating_point(
        &op,
        c,
        &jouleon_core::topology::BoostRectifier::Synchronous(small_fet()),
        &small_fet(),
    )
    .unwrap();
    t.esr = 0.01;
    let r = run(&PeriodicTemplate::Boost(t), op.f_sw);
    check(
        &r,
        ("L", "C"),
        &op.inductor_waveform(true).unwrap(),
        &op.output_capacitor_current(true).unwrap(),
        c,
        0.01,
        &ind,
    );
}

/// Inductor losses, RMS current, ESR loss and ripple of `r` against the analytic waveforms.
/// Tolerance 1 %: the simulated output ripple and the device drops change the currents by a
/// few parts in 1000. The ESR loss goes with the square of the RMS current: twice as much.
fn check(
    r: &PeriodicResult,
    names: (&str, &str),
    l: &jouleon_core::topology::InductorWaveform,
    c: &jouleon_core::passives::CapacitorCurrent,
    c_out: f64,
    esr: f64,
    ind: &InductorParams,
) {
    let m3 = r.inductor_losses(names.0, ind, 60.0, None).unwrap();
    let m1 = l.losses(ind, 60.0, None).unwrap();
    assert_close(m3.i_rms, m1.i_rms, 1e-2, 0.0);
    assert_close(m3.losses.p_core, m1.losses.p_core, 1e-2, 0.0);
    assert_close(m3.losses.p_winding, m1.losses.p_winding, 1e-2, 0.0);
    let s = r.capacitor(names.1, esr).unwrap();
    assert_close(s.i_rms, c.i_rms().unwrap(), 1e-2, 0.0);
    assert_close(s.p_esr, c.esr_loss(esr).unwrap(), 2e-2, 0.0);
    assert_close(s.v_ripple, c.voltage_ripple(c_out, esr).unwrap(), 1e-2, 0.0);
}

#[test]
fn simulated_isolated_converters_match_the_analytic_passives() {
    let ind = inductor();
    let (c, esr) = (300e-6, 0.005);
    let pp = push_pull();
    let t = PushPullTemplate::from_operating_point(&pp, c, devices(2, 2)).unwrap();
    println!("push-pull");
    let r = run(&PeriodicTemplate::PushPull(t), pp.f_sw);
    check(
        &r,
        ("L_out", "C_out"),
        &pp.inductor_waveform().unwrap(),
        &pp.output_capacitor_current().unwrap(),
        c,
        esr,
        &ind,
    );
    let fb = full_bridge(0.3e-6);
    let t = FullBridgeTemplate::from_operating_point(&fb, c, devices(4, 4)).unwrap();
    println!("full bridge");
    let r = run(&PeriodicTemplate::FullBridge(t), fb.f_sw);
    check(
        &r,
        ("L_out", "C_out"),
        &fb.inductor_waveform().unwrap(),
        &fb.output_capacitor_current().unwrap(),
        c,
        esr,
        &ind,
    );
    // The circuit needs a leakage: 0.2 % of L_m, in both models.
    let mut fly = flyback(3.0);
    fly.l_lk = 0.2e-6;
    let t = FlybackTemplate::from_operating_point(&fly, c, &small_fet(), &small_diode()).unwrap();
    let r = run(&PeriodicTemplate::Flyback(t), fly.f_sw);
    let s = r.capacitor("C", esr).unwrap();
    let a = fly.output_capacitor_current().unwrap();
    assert_close(s.i_rms, a.i_rms().unwrap(), 1e-2, 0.0);
    assert_close(s.v_ripple, a.voltage_ripple(c, esr).unwrap(), 1e-2, 0.0);
    // Only capacitors have a capacitor result.
    assert!(r.capacitor("nope", 0.0).is_err());
    assert!(r.capacitor("C", -1.0).is_err());
}
