//! Verification of BETA-CORE-01 (issue #146): ripple from the inductance, Steinmetz fit-range
//! warnings, the summed buck loss and inductor losses from a simulated current waveform
//! (modes 2/3). Every expected value is a hand-derived closed form.

use std::f64::consts::{PI, SQRT_2};

use jouleon_core::circuit::templates::{
    simulate_periodic, BuckLoad, BuckTemplate, JunctionTemperature, PeriodicTemplate,
    TemplateDevice,
};
use jouleon_core::circuit::{PeriodicMode, PeriodicOptions};
use jouleon_core::losses::{
    periodic_current_spectrum, AcFactorTable, AcResistanceFactor, DiodeParams, EnergyScaling,
    FitQuantity, InductorParams, LossWarning, MosfetParams, SteinmetzFitRange, SteinmetzParams,
    WindingResistance,
};
use jouleon_core::topology::BuckOperatingPoint;

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

fn assert_rel(name: &str, got: f64, want: f64, tol: f64) {
    assert!(
        rel(got, want) <= tol,
        "{name}: got {got}, want {want}, rel {:e} > {tol:e}",
        rel(got, want)
    );
}

/// α = β = 2: k_i = k/((2π)^(α−1)·∫₀^{2π}|cos θ|^α dθ·2^(β−α)) = 1/(2π·π) for k = 1.
fn quadratic_core() -> SteinmetzParams {
    SteinmetzParams {
        k: 1.0,
        alpha: 2.0,
        beta: 2.0,
    }
}

fn inductor(core: SteinmetzParams, ac: AcResistanceFactor) -> InductorParams {
    InductorParams {
        core,
        v_e: 2e-6,
        a_e: 50e-6,
        turns: 10,
        winding: WindingResistance {
            r_dc_20: 0.01,
            alpha_t: 0.0,
            ac_factor: ac,
        },
        steinmetz_t: None,
    }
}

/// ΔI = (V_in − V_out)·D/(L·f_sw): 48 V → 12 V, D = 1/4, 10 µH, 200 kHz gives
/// 36·0.25/(10e-6·200e3) = 4.5 A.
#[test]
fn ripple_from_inductance_closed_form() {
    let di = BuckOperatingPoint::ripple_from_inductance(48.0, 12.0, 10e-6, 200e3).unwrap();
    assert_rel("ΔI", di, 4.5, 1e-12);
    let op = BuckOperatingPoint::from_inductance(48.0, 12.0, 20.0, 10e-6, 200e3).unwrap();
    assert_rel("op.i_ripple", op.i_ripple, 4.5, 1e-12);
    assert_rel("L back", op.inductance().unwrap(), 10e-6, 1e-12);
    // Explicit ripple stays an alternative; both given must agree.
    let f = BuckOperatingPoint::from_ripple_or_inductance;
    assert_eq!(
        f(48.0, 12.0, 20.0, 200e3, Some(4.0), None)
            .unwrap()
            .i_ripple,
        4.0
    );
    assert_rel(
        "only L",
        f(48.0, 12.0, 20.0, 200e3, None, Some(10e-6))
            .unwrap()
            .i_ripple,
        4.5,
        1e-12,
    );
    assert!(f(48.0, 12.0, 20.0, 200e3, Some(4.5), Some(10e-6)).is_ok());
    assert!(f(48.0, 12.0, 20.0, 200e3, Some(4.0), Some(10e-6)).is_err());
    assert!(f(48.0, 12.0, 20.0, 200e3, None, None).is_err());
    assert!(BuckOperatingPoint::ripple_from_inductance(48.0, 12.0, 0.0, 200e3).is_err());
    assert!(BuckOperatingPoint::ripple_from_inductance(12.0, 48.0, 1e-6, 200e3).is_err());
}

/// B̂ = ΔB/2 with ΔB = (V_in − V_out)·D/(f_sw·N·A_e) = 9/(200e3·10·50e-6) = 0.09 T. The
/// frequency is checked at the iGSE equivalent frequencies of the two flux ramps
/// (P6-CORE-01): D = 12/48 = 0.25, T = 5 µs, on-time 1.25 µs → 1/(2·1.25 µs) = 400 kHz,
/// off-time 3.75 µs → 1/(2·3.75 µs) = 133.33 kHz. A warning appears just outside each bound
/// and none just inside; the loss value is still returned.
#[test]
fn fit_range_warning_just_outside_absent_inside() {
    let op = BuckOperatingPoint::from_inductance(48.0, 12.0, 20.0, 10e-6, 200e3).unwrap();
    let ind = inductor(quadratic_core(), AcResistanceFactor::None);
    let inside = SteinmetzFitRange {
        f_min: Some(133.3e3),
        f_max: Some(400.1e3),
        b_peak_min: Some(0.0449),
        b_peak_max: Some(0.0451),
        t_min: Some(99.0),
        t_max: Some(101.0),
    };
    assert!(op
        .inductor_fit_warnings(&ind, &inside, 100.0)
        .unwrap()
        .is_empty());
    let fet = MosfetParams {
        r_ds_on_25: 0.01,
        r_ds_on_tc: 0.0,
        e_on_ref: 0.0,
        e_off_ref: 0.0,
        i_ref: 1.0,
        v_ref: 1.0,
        e_on_tc: 0.0,
        e_off_tc: 0.0,
        freewheel: Default::default(),
    };
    for (quantity, range) in [
        (
            FitQuantity::Frequency,
            SteinmetzFitRange {
                f_max: Some(399.9e3),
                ..inside
            },
        ),
        (
            FitQuantity::Frequency,
            SteinmetzFitRange {
                f_min: Some(133.4e3),
                ..inside
            },
        ),
        (
            FitQuantity::FluxDensityPeak,
            SteinmetzFitRange {
                b_peak_max: Some(0.04499),
                ..inside
            },
        ),
        (
            FitQuantity::Temperature,
            SteinmetzFitRange {
                t_max: Some(99.99),
                ..inside
            },
        ),
    ] {
        let w = op.inductor_fit_warnings(&ind, &range, 100.0).unwrap();
        assert_eq!(w.len(), 1, "{quantity:?}");
        assert!(
            matches!(w[0], LossWarning::OutsideSteinmetzFitRange { quantity: q, .. } if q == quantity)
        );
        let t = op
            .losses_with_inductor(&fet, &fet, (25.0, 25.0), &ind, Some(&range), 100.0)
            .unwrap();
        // The fit-range warning, then the DC-bias warning (V1-CORE-01) that every CCM point
        // away from the boundary carries: see `assert_dc_bias_0_4_t`.
        assert_eq!(t.total.warnings.len(), 2, "{:?}", t.total.warnings);
        assert_eq!(t.total.warnings[0], w[0]);
        assert_dc_bias_0_4_t(&t.total.warnings[1]);
        assert!(t.total.p_core > 0.0);
    }
}

/// Total = devices + core + winding, each part by its closed form:
/// conduction I_rms²·R·D and I_rms²·R·(1−D), I_rms² = I² + ΔI²/12 = 400 + 20.25/12;
/// winding I_rms²·R_dc; core (α = β = 2) k_i·ΔB²·f²·(1/D + 1/(1−D)) · V_e.
#[test]
fn buck_total_loss_closed_form() {
    let op = BuckOperatingPoint::from_inductance(48.0, 12.0, 20.0, 10e-6, 200e3).unwrap();
    let fet = MosfetParams {
        r_ds_on_25: 0.01,
        r_ds_on_tc: 0.0,
        e_on_ref: 0.0,
        e_off_ref: 0.0,
        i_ref: 1.0,
        v_ref: 1.0,
        e_on_tc: 0.0,
        e_off_tc: 0.0,
        freewheel: Default::default(),
    };
    let ind = inductor(quadratic_core(), AcResistanceFactor::None);
    let r = op
        .losses_with_inductor(&fet, &fet, (25.0, 25.0), &ind, None, 20.0)
        .unwrap();
    let i2 = 400.0 + 4.5 * 4.5 / 12.0;
    let k_i = 1.0 / (2.0 * PI * PI);
    let p_core = k_i * 0.09 * 0.09 * 200e3 * 200e3 * (4.0 + 4.0 / 3.0) * 2e-6;
    let want = i2 * 0.01 + i2 * 0.01 + p_core;
    assert_rel("p_core", r.total.p_core, p_core, 1e-12);
    assert_rel("p_winding", r.total.p_winding, i2 * 0.01, 1e-9);
    assert_rel("p_devices", r.total.p_devices, i2 * 0.01, 1e-12);
    assert_rel("total", r.total.total, want, 1e-9);
    assert_eq!(r.total.warnings.len(), 1, "{:?}", r.total.warnings);
    assert_dc_bias_0_4_t(&r.total.warnings[0]);
}

/// DC-bias warning of the 48 V → 12 V, 20 A, L = 10 µH buck on the N·A_e = 10 · 50 mm² core:
/// B_dc = L·I/(N·A_e) = 10e-6 · 20 / 5e-4 = 0.4 T > ΔB/2 = 0.045 T (ΔB = 0.09 T).
fn assert_dc_bias_0_4_t(w: &LossWarning) {
    let LossWarning::DcBiasNotModelled { b_dc, delta_b } = *w else {
        panic!("{w:?}")
    };
    assert_rel("b_dc", b_dc, 0.4, 1e-12);
    assert_rel("delta_b", delta_b, 0.09, 1e-12);
}

/// Fourier series of a triangle (rise ΔI over D·T): I_k,rms = ΔI·|sin(kπD)|/(π²k²D(1−D)·√2)
/// (Erickson & Maksimović, 3rd ed.). The waveform is given with a repeated event time point.
#[test]
fn piecewise_linear_spectrum_of_triangle() {
    let (t_p, d, di, i0) = (1e-5, 0.3, 4.0, 10.0);
    let t = [0.0, d * t_p, d * t_p, t_p];
    let i = [i0 - di / 2.0, i0 + di / 2.0, i0 + di / 2.0, i0 - di / 2.0];
    let s = periodic_current_spectrum(&t, &i, 50).unwrap();
    assert_rel("f_0", s.f_0, 1e5, 1e-12);
    assert_rel("I_dc", s.i_dc, i0, 1e-12);
    for k in 1..=50 {
        let kf = k as f64;
        let want = di * (kf * PI * d).sin().abs() / (PI * PI * kf * kf * d * (1.0 - d) * SQRT_2);
        assert!((s.i_rms[k - 1] - want).abs() <= 1e-12 * di, "k = {k}");
    }
    assert_rel(
        "I_rms",
        s.i_rms_total(),
        (i0 * i0 + di * di / 12.0).sqrt(),
        1e-12,
    );
}

/// Synthetic DCM current: 0 → I_pk over D₁T, back to 0 over D₂T, zero for the rest.
/// F_R ≡ 1: P_w = R_dc·I_pk²·(D₁ + D₂)/3. Core (α = β = 2, iGSE, dwell segment adds 0):
/// P_v = k_i·(1/T)·Σ|ΔB_j|²/Δt_j = k_i·ΔB²·f²·(1/D₁ + 1/D₂), ΔB = L·I_pk/(N·A_e).
#[test]
fn dcm_waveform_losses_closed_form() {
    let (f, d1, d2, i_pk, l) = (100e3, 0.25, 0.4, 3.0, 20e-6);
    let tp = 1.0 / f;
    let t = [0.0, d1 * tp, (d1 + d2) * tp, tp];
    let i = [0.0, i_pk, 0.0, 0.0];
    let ind = inductor(quadratic_core(), AcResistanceFactor::None);
    let r = ind
        .losses_from_current_waveform(l, &t, &i, 20.0, 200, None)
        .unwrap();
    let db = l * i_pk / (10.0 * 50e-6);
    let k_i = 1.0 / (2.0 * PI * PI);
    assert_rel(
        "p_winding",
        r.losses.p_winding,
        0.01 * i_pk * i_pk * (d1 + d2) / 3.0,
        1e-12,
    );
    assert_rel(
        "p_core",
        r.losses.p_core,
        k_i * db * db * f * f * (1.0 / d1 + 1.0 / d2) * 2e-6,
        1e-12,
    );
    assert_rel("b_peak", r.b_peak, db / 2.0, 1e-12);
}

fn ac_table() -> AcResistanceFactor {
    AcResistanceFactor::Table(AcFactorTable {
        frequencies: vec![1e4, 1e5, 1e6, 1e7],
        factors: vec![1.0, 2.0, 6.0, 20.0],
    })
}

fn general_core() -> SteinmetzParams {
    SteinmetzParams {
        k: 3.0,
        alpha: 1.4,
        beta: 2.6,
    }
}

/// Mode 3, CCM: ideal switches, current-sink load and a large output capacitor give a
/// triangular inductor current, so the losses from the simulated current equal the analytic
/// operating-point model (iGSE of the triangle, harmonic winding loss with F_R(f) from a
/// table). Acceptance of #146 is 1 %; the test uses rel 1e-3. Reason: the only modelled
/// deviation from the ideal triangle is the output-voltage ripple ΔV ≈ ΔI/(8·f·C) =
/// 4.09/(8·1e5·1e-3) ≈ 5 mV (4e-4 of V_out), which changes the ramp slopes by the same order;
/// the observed deviation is ≤ 2e-4 (core), the harmonic truncation is covered by the tail.
#[test]
fn mode3_ccm_inductor_losses_match_analytic() {
    let op = BuckOperatingPoint::from_inductance(48.0, 12.0, 10.0, 22e-6, 100e3).unwrap();
    let tpl = PeriodicTemplate::Buck(BuckTemplate {
        v_in: 48.0,
        duty: op.duty(),
        f_sw: op.f_sw,
        t_dead: 0.0,
        l: 22e-6,
        r_l: 0.0,
        c_out: 1e-3,
        esr: 0.0,
        load: BuckLoad::CurrentSink { i: op.i_out },
        high_side: TemplateDevice::Resistive { r_on: 0.0 },
        low_side: TemplateDevice::Resistive { r_on: 0.0 },
    });
    let po = PeriodicOptions::new(PeriodicMode::Shooting, 1e-7);
    let r = simulate_periodic(&tpl, &JunctionTemperature::Fixed(25.0), &po).unwrap();
    let ind = inductor(general_core(), ac_table());
    let sim = r.inductor_losses("L", &ind, 60.0, None).unwrap();
    let ana = op.inductor_losses(&ind, 60.0).unwrap();
    assert_rel("p_core", sim.losses.p_core, ana.p_core, 1e-3);
    assert_rel("p_winding", sim.losses.p_winding, ana.p_winding, 1e-3);
    assert_rel("total", sim.losses.total(), ana.total(), 1e-3);
    assert!(r.inductor_losses("C", &ind, 60.0, None).is_err());
    let c = r
        .inductor_losses_coupled("L", &ind, 10.0, 40.0, None)
        .unwrap();
    assert!((c.t_winding - (40.0 + 10.0 * c.losses.losses.total())).abs() < 1e-5);
}

/// Mode 3, DCM: the light-load asynchronous buck of `circuit_periodic.rs` (48 V, D = 0.25,
/// 100 kHz, 22 µH, 50 Ω, ideal diode). DCM closed form (Erickson & Maksimović, 3rd ed.,
/// §5.3): K = 2L·f/R, M = 2/(1 + √(1 + 4K/D²)), I_pk = (V_in − V)·D/(L·f),
/// D₂ = D·(V_in − V)/V. The losses from the simulated current match the DCM closed forms of
/// `dcm_waveform_losses_closed_form` (rel 1e-3, reason: the closed form assumes a constant
/// output voltage, ripple ≈ 1e-4) and differ visibly (> 20 %) from the analytic CCM model,
/// which assumes a triangle around I_out without the zero-current interval.
#[test]
fn mode3_dcm_inductor_losses_differ_from_ccm_model() {
    let (v_in, d, f, l, r_load) = (48.0, 0.25, 100e3, 22e-6, 50.0);
    let diode = DiodeParams {
        t_j_ref: 25.0,
        v_f0_ref: 0.0,
        v_f0_tc: 0.0,
        r_f_ref: 0.0,
        r_f_tc: 0.0,
        e_rec_ref: 0.0,
        recovery: None,
        e_scaling: EnergyScaling::linear(1.0, 1.0, 25.0),
    };
    let tpl = PeriodicTemplate::Buck(BuckTemplate {
        v_in,
        duty: d,
        f_sw: f,
        t_dead: 0.0,
        l,
        r_l: 0.0,
        c_out: 1e-3,
        esr: 0.0,
        load: BuckLoad::Resistor { r: r_load },
        high_side: TemplateDevice::Resistive { r_on: 0.0 },
        low_side: TemplateDevice::Diode(diode),
    });
    let po = PeriodicOptions::new(PeriodicMode::Shooting, 1e-7);
    let r = simulate_periodic(&tpl, &JunctionTemperature::Fixed(25.0), &po).unwrap();
    let ind = inductor(quadratic_core(), AcResistanceFactor::None);
    let sim = r.inductor_losses("L", &ind, 20.0, None).unwrap();

    let k = 2.0 * l * f / r_load;
    let m = 2.0 / (1.0 + (1.0 + 4.0 * k / (d * d)).sqrt());
    let v = m * v_in;
    let i_pk = (v_in - v) * d / (l * f);
    let d2 = d * (v_in - v) / v;
    let db = l * i_pk / (10.0 * 50e-6);
    let k_i = 1.0 / (2.0 * PI * PI);
    let p_w = 0.01 * i_pk * i_pk * (d + d2) / 3.0;
    let p_c = k_i * db * db * f * f * (1.0 / d + 1.0 / d2) * 2e-6;
    assert_rel("DCM p_winding", sim.losses.p_winding, p_w, 1e-3);
    assert_rel("DCM p_core", sim.losses.p_core, p_c, 1e-3);

    // The CCM operating-point model of the same converter: D = V/V_in, ripple from L.
    let op = BuckOperatingPoint::from_inductance(v_in, v, v / r_load, l, f).unwrap();
    let ana = op.inductor_losses(&ind, 20.0).unwrap();
    assert!(
        rel(ana.p_core, sim.losses.p_core) > 0.2 && rel(ana.p_winding, sim.losses.p_winding) > 0.2,
        "analytic {ana:?} vs simulated {:?}",
        sim.losses
    );
}

/// CCM/DCM boundary of the analytic buck model: ΔI = 2·I_out. With 48 V → 12 V, 10 µH,
/// 200 kHz the ripple is ΔI = 4.5 A (closed form above), so the boundary is I_out = 2.25 A:
/// no warning at 2.25 A, a DCM warning just below (2.2 A) with ΔI/2 = 2.25 A.
#[test]
fn dcm_warning_at_ccm_boundary() {
    let at = BuckOperatingPoint::from_inductance(48.0, 12.0, 2.25, 10e-6, 200e3).unwrap();
    assert!(at.model_warnings().unwrap().is_empty());
    let below = BuckOperatingPoint::from_inductance(48.0, 12.0, 2.2, 10e-6, 200e3).unwrap();
    let w = below.model_warnings().unwrap();
    assert_eq!(w.len(), 1);
    match w[0] {
        LossWarning::BuckDiscontinuousConduction { i_out, half_ripple } => {
            assert_eq!(i_out, 2.2);
            assert_rel("ΔI/2", half_ripple, 2.25, 1e-12);
        }
        other => panic!("unexpected warning {other:?}"),
    }
    let fet = MosfetParams {
        r_ds_on_25: 0.01,
        r_ds_on_tc: 0.0,
        e_on_ref: 0.0,
        e_off_ref: 0.0,
        i_ref: 1.0,
        v_ref: 1.0,
        e_on_tc: 0.0,
        e_off_tc: 0.0,
        freewheel: Default::default(),
    };
    let ind = inductor(quadratic_core(), AcResistanceFactor::None);
    let t = below
        .losses_with_inductor(&fet, &fet, (25.0, 25.0), &ind, None, 20.0)
        .unwrap();
    assert_eq!(t.total.warnings, w);
    assert!(t.total.total > 0.0);
}
