//! Verification of the Steinmetz fit-range check for triangular and piecewise-linear flux
//! (P6-CORE-01, `SteinmetzFitRange::check_triangle` / `check_piecewise_linear`).
//!
//! Convention under test: a linear segment of duration Δt_j and flux change ΔB_j inside a
//! period of peak-to-peak swing ΔB has the iGSE equivalent frequency
//! `f_eq,j = |ΔB_j| / (2·ΔB·Δt_j)`: the iGSE integrand k_i·|dB/dt|^α·ΔB^(β−α)
//! (Venkatachalam et al. 2002, eq. (11)) on the segment equals that of a symmetric triangle of
//! swing ΔB and frequency f_eq, whose slope is 2·f_eq·ΔB. For a full-swing ramp this is
//! 1/(2·Δt_j) (composite waveform hypothesis, Sullivan et al., APEC 2010; Mühlethaler et al.,
//! IEEE TPEL 27(2), 2012). Every expected value below is worked out by hand in the comments,
//! never taken from the code under test.

use jouleon_core::losses::{
    piecewise_linear_equivalent_frequencies, triangle_equivalent_frequencies, AcResistanceFactor,
    FitQuantity, InductorParams, LossWarning, SteinmetzFitRange, SteinmetzParams,
    WindingResistance,
};

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

/// Inductor with N = 10 turns, A_e = 50 mm², V_e = 2 cm³, quadratic example core.
fn example_inductor() -> InductorParams {
    InductorParams {
        core: SteinmetzParams {
            k: 1.0,
            alpha: 2.0,
            beta: 2.0,
        },
        v_e: 2e-6,
        a_e: 50e-6,
        turns: 10,
        winding: WindingResistance {
            r_dc_20: 0.01,
            alpha_t: 0.0,
            ac_factor: AcResistanceFactor::None,
        },
    }
}

/// Frequency values of the frequency warnings, in order.
fn freq_warnings(w: &[LossWarning]) -> Vec<f64> {
    w.iter()
        .filter_map(|w| match w {
            LossWarning::OutsideSteinmetzFitRange {
                quantity: FitQuantity::Frequency,
                value,
                ..
            } => Some(*value),
            _ => None,
        })
        .collect()
}

fn f_range(f_min: f64, f_max: f64) -> SteinmetzFitRange {
    SteinmetzFitRange {
        f_min: Some(f_min),
        f_max: Some(f_max),
        ..Default::default()
    }
}

/// Symmetric triangle, f = 100 kHz, D = 0.5: T = 10 µs, rise and fall last 5 µs each, both span
/// the full swing, so f_eq = 1/(2·5 µs) = 100 kHz for both ramps (= f).
#[test]
fn symmetric_triangle_equivalent_frequency_is_f() {
    let [rise, fall] = triangle_equivalent_frequencies(100e3, 0.5).unwrap();
    assert!(rel(rise, 100e3) < 1e-15, "{rise}");
    assert!(rel(fall, 100e3) < 1e-15, "{fall}");
    // Same through the general piecewise-linear route: corners (0, −0.1 T), (5 µs, +0.1 T).
    let f = piecewise_linear_equivalent_frequencies(10e-6, &[0.0, 5e-6], &[-0.1, 0.1]).unwrap();
    assert_eq!(f.len(), 2);
    for x in f {
        assert!(rel(x, 100e3) < 1e-12, "{x}");
    }
    // Inside 20 … 500 kHz: no warning. f_max = 80 kHz: both ramps at 100 kHz are above, one
    // warning (equal frequencies are reported once).
    assert!(f_range(20e3, 500e3)
        .check_triangle(100e3, 0.2, 0.5, 25.0)
        .unwrap()
        .is_empty());
    let w = f_range(20e3, 80e3)
        .check_triangle(100e3, 0.2, 0.5, 25.0)
        .unwrap();
    assert_eq!(freq_warnings(&w), vec![100e3]);
    assert_eq!(w.len(), 1);
}

/// Asymmetric triangle, f = 100 kHz, D = 0.2: T = 10 µs, rise 2 µs, fall 8 µs.
/// f_rise = 1/(2·2 µs) = 250 kHz, f_fall = 1/(2·8 µs) = 62.5 kHz. The fundamental 100 kHz lies
/// between them, so a range around 100 kHz that the sine check accepts can still be exceeded.
#[test]
fn asymmetric_triangle_equivalent_frequencies() {
    let [rise, fall] = triangle_equivalent_frequencies(100e3, 0.2).unwrap();
    assert!(rel(rise, 250e3) < 1e-15, "{rise}");
    assert!(rel(fall, 62.5e3) < 1e-15, "{fall}");
    let f = piecewise_linear_equivalent_frequencies(10e-6, &[0.0, 2e-6], &[-0.1, 0.1]).unwrap();
    assert!(
        rel(f[0], 250e3) < 1e-12 && rel(f[1], 62.5e3) < 1e-12,
        "{f:?}"
    );

    let tri = |r: SteinmetzFitRange| r.check_triangle(100e3, 0.2, 0.2, 25.0).unwrap();
    // 20 … 200 kHz: the rise (250 kHz) is above.
    assert_eq!(freq_warnings(&tri(f_range(20e3, 200e3))), vec![250e3]);
    // 100 … 500 kHz: the fall (62.5 kHz) is below.
    assert_eq!(freq_warnings(&tri(f_range(100e3, 500e3))), vec![62.5e3]);
    // 80 … 200 kHz: both, rise first; f = 100 kHz itself would be inside.
    assert_eq!(
        freq_warnings(&tri(f_range(80e3, 200e3))),
        vec![250e3, 62.5e3]
    );
    assert!(f_range(80e3, 200e3)
        .check(100e3, 0.1, 25.0)
        .unwrap()
        .is_empty());
    // 20 … 50 kHz: both ramps above; one warning names the highest (250 kHz).
    assert_eq!(freq_warnings(&tri(f_range(20e3, 50e3))), vec![250e3]);
    // 300 … 500 kHz: both below; one warning names the lowest (62.5 kHz).
    assert_eq!(freq_warnings(&tri(f_range(300e3, 500e3))), vec![62.5e3]);
    // 62.5 … 250 kHz: bounds are inclusive.
    assert!(tri(f_range(62.5e3, 250e3)).is_empty());
}

/// Peak flux and temperature: B̂ = ΔB/2 = 0.15 T for ΔB = 0.3 T; t = 120 °C.
#[test]
fn triangle_checks_b_peak_and_temperature() {
    let r = SteinmetzFitRange {
        b_peak_max: Some(0.1),
        t_max: Some(100.0),
        ..Default::default()
    };
    let w = r.check_triangle(100e3, 0.3, 0.2, 120.0).unwrap();
    assert_eq!(
        w,
        vec![
            LossWarning::OutsideSteinmetzFitRange {
                quantity: FitQuantity::FluxDensityPeak,
                value: 0.15,
                min: None,
                max: Some(0.1),
            },
            LossWarning::OutsideSteinmetzFitRange {
                quantity: FitQuantity::Temperature,
                value: 120.0,
                min: None,
                max: Some(100.0),
            },
        ]
    );
    // Zero swing: no core loss, no frequency check (f_eq would be 250 / 62.5 kHz).
    assert!(f_range(1e6, 2e6)
        .check_triangle(100e3, 0.0, 0.2, 25.0)
        .unwrap()
        .is_empty());
    // Invalid inputs are errors, not warnings.
    assert!(r.check_triangle(100e3, 0.1, 0.0, 25.0).is_err());
    assert!(r.check_triangle(100e3, 0.1, 1.0, 25.0).is_err());
    assert!(r.check_triangle(0.0, 0.1, 0.5, 25.0).is_err());
    assert!(r.check_triangle(100e3, -0.1, 0.5, 25.0).is_err());
    assert!(r.check_triangle(100e3, 0.1, 0.5, f64::NAN).is_err());
}

/// Piecewise-linear period T = 10 µs with a plateau and partial ramps:
/// corners (0, −0.10), (2 µs, +0.10), (5 µs, +0.10), (6 µs, +0.05), closing to (10 µs, −0.10) T.
/// ΔB = 0.2 T, B̂ = 0.1 T. Segments:
/// - 0 → 2 µs, ΔB_1 = 0.20 T: f_eq = 0.20/(2·0.2·2e-6) = 250 kHz
/// - 2 → 5 µs, flat: no loss, left out
/// - 5 → 6 µs, ΔB_3 = −0.05 T: f_eq = 0.05/(2·0.2·1e-6) = 125 kHz
/// - 6 → 10 µs, ΔB_4 = −0.15 T: f_eq = 0.15/(2·0.2·4e-6) = 93.75 kHz
#[test]
fn piecewise_linear_with_plateau() {
    let (t, b) = ([0.0, 2e-6, 5e-6, 6e-6], [-0.1, 0.1, 0.1, 0.05]);
    let f = piecewise_linear_equivalent_frequencies(10e-6, &t, &b).unwrap();
    let want = [250e3, 125e3, 93.75e3];
    assert_eq!(f.len(), 3);
    for (x, y) in f.iter().zip(want) {
        assert!(rel(*x, y) < 1e-12, "{x} vs {y}");
    }
    // 100 … 200 kHz: 250 kHz above, 93.75 kHz below, 125 kHz inside.
    let w = f_range(100e3, 200e3)
        .check_piecewise_linear(10e-6, &t, &b, 25.0)
        .unwrap();
    let got = freq_warnings(&w);
    assert_eq!(got.len(), 2);
    assert!(rel(got[0], 250e3) < 1e-12 && rel(got[1], 93.75e3) < 1e-12);
    // Same period given closed (closing point at 10 µs), shifted by 1 µs.
    let tc = [1e-6, 3e-6, 6e-6, 7e-6, 11e-6];
    let bc = [-0.1, 0.1, 0.1, 0.05, -0.1];
    let wc = f_range(100e3, 200e3)
        .check_closed_period(&tc, &bc, 25.0)
        .unwrap();
    assert_eq!(freq_warnings(&wc).len(), 2);
    assert!(f_range(100e3, 200e3)
        .check_closed_period(&tc[..4], &bc[..4], 25.0)
        .is_err());
    // B̂ = 0.1 T against b_peak_max = 0.08 T.
    let r = SteinmetzFitRange {
        b_peak_max: Some(0.08),
        ..Default::default()
    };
    let w = r.check_piecewise_linear(10e-6, &t, &b, 25.0).unwrap();
    assert!(matches!(
        w[..],
        [LossWarning::OutsideSteinmetzFitRange {
            quantity: FitQuantity::FluxDensityPeak,
            value,
            ..
        }] if rel(value, 0.1) < 1e-15
    ));
    // Constant flux: no segment frequency.
    assert!(
        piecewise_linear_equivalent_frequencies(10e-6, &[0.0, 5e-6], &[0.1, 0.1])
            .unwrap()
            .is_empty()
    );
}

/// The definition is the one the loss model uses: the iGSE loss density while on segment j,
/// k_i·ΔB^(β−α)·(|ΔB_j|/Δt_j)^α, equals the loss density of a symmetric triangle of swing ΔB
/// at f_eq,j, k_i·ΔB^β·f_eq^α·2·(1/2)^(1−α) = k_i·ΔB^β·(2·f_eq)^α (Venkatachalam 2002,
/// eq. (13) with D = 1/2). Checked for the 1 µs, −0.05 T segment of the plateau case:
/// (0.05/1e-6)^α·0.2^(β−α) = 0.2^β·(2·125e3)^α since 0.05/1e-6 = 5e4 = 0.2·2·125e3.
#[test]
fn segment_density_equals_symmetric_triangle_at_f_eq() {
    let s = SteinmetzParams {
        k: 1.5,
        alpha: 1.4,
        beta: 2.5,
    };
    let k_i = s.k_i().unwrap();
    let segment = k_i * 0.2_f64.powf(2.5 - 1.4) * (0.05_f64 / 1e-6).powf(1.4);
    let tri = s.p_v_triangle(125e3, 0.2, 0.5).unwrap();
    assert!(rel(tri, segment) < 1e-12, "{tri} vs {segment}");
}

/// Buck inductor at D ≠ 0.5 (`BuckOperatingPoint::inductor_fit_warnings`): 48 V → 12 V,
/// D = 12/48 = 0.25, f_sw = 100 kHz, L = 20 µH, N = 10 turns, A_e = 50 mm².
/// T = 10 µs, on-time D·T = 2.5 µs → f_rise = 1/(2·2.5 µs) = 200 kHz; off-time 7.5 µs →
/// f_fall = 1/(2·7.5 µs) = 66.67 kHz. ΔB = (V_in − V_out)·D/(f_sw·N·A_e)
/// = 36·0.25/(1e5·10·50e-6) = 0.18 T, B̂ = 0.09 T.
/// Fit range 50 … 150 kHz: f_sw = 100 kHz is inside, but the rise ramp at 200 kHz is above
/// f_max, so exactly one frequency warning with value 200 kHz.
#[test]
fn buck_rise_ramp_above_f_max_while_f_sw_inside() {
    use jouleon_core::topology::BuckOperatingPoint;
    let op = BuckOperatingPoint::from_inductance(48.0, 12.0, 10.0, 20e-6, 100e3).unwrap();
    let ind = example_inductor();
    let fit = SteinmetzFitRange {
        f_min: Some(50e3),
        f_max: Some(150e3),
        b_peak_max: Some(0.3),
        ..Default::default()
    };
    // The fundamental alone would pass.
    assert!(fit.check(100e3, 0.09, 25.0).unwrap().is_empty());
    let w = op.inductor_fit_warnings(&ind, &fit, 25.0).unwrap();
    assert_eq!(w.len(), 1, "{w:?}");
    match w[0] {
        LossWarning::OutsideSteinmetzFitRange {
            quantity: FitQuantity::Frequency,
            value,
            max,
            ..
        } => {
            assert!(rel(value, 200e3) < 1e-12, "{value}");
            assert_eq!(max, Some(150e3));
        }
        ref other => panic!("{other:?}"),
    }
    // f_max = 200 kHz (inclusive) and f_min = 66 kHz < 66.67 kHz: inside.
    let wide = SteinmetzFitRange {
        f_min: Some(66e3),
        f_max: Some(200e3),
        ..fit
    };
    assert!(op
        .inductor_fit_warnings(&ind, &wide, 25.0)
        .unwrap()
        .is_empty());
    // f_min = 67 kHz: the fall ramp at 66.67 kHz is below.
    let w = op
        .inductor_fit_warnings(
            &ind,
            &SteinmetzFitRange {
                f_min: Some(67e3),
                ..wide
            },
            25.0,
        )
        .unwrap();
    assert!(
        matches!(w[..], [LossWarning::OutsideSteinmetzFitRange { quantity: FitQuantity::Frequency, value, .. }] if rel(value, 1e5 / 1.5) < 1e-12),
        "{w:?}"
    );
}

/// Simulated DCM inductor current (mode 2/3 path, `losses_from_current_waveform`):
/// T = 10 µs (f_0 = 100 kHz), i rises 0 → 2 A in 2 µs, falls to 0 in 4 µs, stays 0 for 4 µs.
/// L = 10 µH, N = 10, A_e = 50 mm²: B = L·i/(N·A_e) = 0.02 T/A · i, so ΔB = 0.04 T, B̂ = 0.02 T.
/// Both ramps span the full swing: f_rise = 1/(2·2 µs) = 250 kHz, f_fall = 1/(2·4 µs) = 125 kHz;
/// the zero interval is flat and not checked.
/// - Fit 50 … 150 kHz: f_0 inside, rise above → one warning at 250 kHz.
/// - Fit 110 … 300 kHz: both ramps inside → none, although f_0 = 100 kHz is below f_min.
///
/// The rise split into two 1 µs segments has the same slope, so the same 250 kHz.
#[test]
fn dcm_waveform_checked_at_ramp_frequencies() {
    let ind = example_inductor();
    let run = |t: &[f64], i: &[f64], fit: SteinmetzFitRange| {
        ind.losses_from_current_waveform(10e-6, t, i, 25.0, 8, Some(&fit))
            .unwrap()
    };
    let t = [0.0, 2e-6, 6e-6, 10e-6];
    let i = [0.0, 2.0, 0.0, 0.0];
    let r = run(&t, &i, f_range(50e3, 150e3));
    assert!(rel(r.f_0, 100e3) < 1e-12);
    assert!(rel(r.b_peak, 0.02) < 1e-12);
    let got = freq_warnings(&r.warnings);
    assert_eq!(got.len(), 1, "{:?}", r.warnings);
    assert!(rel(got[0], 250e3) < 1e-12, "{got:?}");
    assert!(run(&t, &i, f_range(110e3, 300e3)).warnings.is_empty());
    // Split rise: (0, 0) → (1 µs, 1 A) → (2 µs, 2 A).
    let ts = [0.0, 1e-6, 2e-6, 6e-6, 10e-6];
    let is = [0.0, 1.0, 2.0, 0.0, 0.0];
    let got = freq_warnings(&run(&ts, &is, f_range(50e3, 150e3)).warnings);
    assert_eq!(got.len(), 1);
    assert!(rel(got[0], 250e3) < 1e-12, "{got:?}");
}
