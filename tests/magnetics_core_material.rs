//! Verification of the v2.10.0 core-material models (issue #283): permeability roll-off under
//! DC bias, the core-loss temperature factor c_T(T), the DC-bias loss factor and the DCM
//! triangle (iGSE) with its fit-range check. Every expected value is written out here from the
//! closed form (atan integral of the roll-off curve, the c_T polynomial, Venkatachalam 2002
//! eq. (13) per ramp), never taken from the code under test.

use std::f64::consts::PI;

use jouleon_core::losses::{
    propose_design, triangle_dcm_equivalent_frequencies, AirGap, BsatPoint, Conductor,
    CoreGeometry, DcBiasLossFactor, DesignMaterial, DesignTarget, DesignWarning, Excitation,
    FieldSolverOverrides, FitQuantity, LossWarning, MagneticDesign, PermeabilityBias,
    SteinmetzFitRange, SteinmetzParams, SteinmetzTemperature, WindingDesign, COPPER_RHO_20,
    COPPER_TC,
};

/// μ0 in H/m (CODATA 2018), written out here.
const MU0: f64 = 1.256_637_062_12e-6;

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

/// Toroid of the reference case `magnetics/mu-bias-toroid-powder`: A_e = 1 cm², l_e = 10 cm.
fn toroid() -> CoreGeometry {
    CoreGeometry {
        a_e: 1e-4,
        l_e: 0.1,
        v_e: 1e-5,
        a_w: 4e-4,
        h_w: 0.06,
        mlt: 0.05,
        a_surface: 0.01,
    }
}

fn powder(rolloff: Option<PermeabilityBias>) -> DesignMaterial {
    DesignMaterial {
        mu_bias: rolloff,
        ..DesignMaterial::linear(
            60.0,
            vec![BsatPoint {
                t: 25.0,
                b_sat: 1.0,
            }],
            SteinmetzParams {
                k: 50.0,
                alpha: 1.1,
                beta: 2.1,
            },
        )
    }
}

fn design(material: DesignMaterial, turns: u32, l_g: f64) -> MagneticDesign {
    MagneticDesign {
        core: toroid(),
        material,
        gap: AirGap {
            l_g,
            fringing: false,
        },
        winding: WindingDesign {
            turns,
            conductor: Conductor::Round {
                d: 1.5e-3,
                d_outer: 1.6e-3,
            },
            layers: None,
            porosity: None,
            rho_20: COPPER_RHO_20,
            alpha_t: COPPER_TC,
        },
        overrides: FieldSolverOverrides::default(),
    }
}

/// Ungapped powder toroid, N = 20, μ_i = 60, μ(H) = μ_i/(1 + (H/8000 A/m)²), I_dc = 40 A,
/// ΔI = 8 A, triangle D = 0.5. By hand (H = N·i/l_e = 200·i A/m):
/// - L_0 = μ0·μ_i·N²·A_e/l_e = μ0·60·400·1e-4/0.1 = 30.15929 µH;
/// - H_dc = 8000 A/m = h_half → μ_Δ = μ_i/2 → L_Δ = L_0/2 = 15.07964 µH;
/// - B(H) = μ0·μ_i·8000·atan(H/8000): B_dc = μ0·60·8000·π/4 = 0.4737410 T;
/// - ΔB = μ0·60·8000·(atan 1.1 − atan 0.9) = 0.6031858 · 0.1001662 = 0.0604188 T;
/// - L_sec = N·A_e·ΔB/ΔI = 20·1e-4·0.0604188/8 = 15.10470 µH.
#[test]
fn rolloff_toroid_hand_values() {
    let d = design(
        powder(Some(PermeabilityBias::Rolloff {
            h_half: 8000.0,
            exponent: 2.0,
        })),
        20,
        0.0,
    );
    let ex = Excitation::Triangle {
        f: 100e3,
        i_dc: 40.0,
        delta_i: 8.0,
        duty: 0.5,
    };
    let r = d.evaluate(&ex, 25.0).unwrap();
    let k = MU0 * 60.0 * 8000.0;
    let l0 = MU0 * 60.0 * 400.0 * 1e-4 / 0.1;
    assert!(rel(r.reluctance.l, l0) < 1e-12);
    assert!(rel(l0, 30.15929e-6) < 1e-6);
    assert!(rel(r.l_dc, l0 / 2.0) < 1e-9, "{}", r.l_dc);
    assert!(rel(r.h_dc, 8000.0) < 1e-12, "{}", r.h_dc);
    assert!(rel(r.b_dc, k * PI / 4.0) < 1e-12);
    assert!(rel(r.b_dc, 0.4737410) < 1e-6);
    let db = k * (1.1f64.atan() - 0.9f64.atan());
    assert!(rel(2.0 * r.b_ac, db) < 1e-12, "{}", r.b_ac);
    assert!(rel(db, 0.0604188) < 1e-5);
    assert!(rel(r.l_secant, 20.0 * 1e-4 * db / 8.0) < 1e-12);
    assert!(rel(r.l_secant, 15.10470e-6) < 1e-5);
    assert!(rel(r.b_peak, k * 1.1f64.atan()) < 1e-12);
    // μ ratio at the peak: 1/(1 + 1.1²) = 0.452… < 0.5 → warned.
    assert!(rel(r.mu_ratio_peak, 1.0 / (1.0 + 1.21)) < 1e-12);
    assert!(r
        .warnings
        .iter()
        .any(|w| matches!(w, DesignWarning::PermeabilityDrop { .. })));
    // The core loss uses the reduced swing: P_v = k_i·ΔB^β·f^α·(2·0.5^(1−α)) is the same
    // iGSE as a linear core with that ΔB, so the ratio to the linear core's loss is
    // (ΔB/ΔB_lin)^β with ΔB_lin = L_0·ΔI/(N·A_e).
    let lin = design(powder(None), 20, 0.0).evaluate(&ex, 25.0).unwrap();
    let db_lin = l0 * 8.0 / (20.0 * 1e-4);
    assert!(rel(2.0 * lin.b_ac, db_lin) < 1e-12);
    assert!(rel(r.p_v_core / lin.p_v_core, (db / db_lin).powf(2.1)) < 1e-9);
    assert_eq!(lin.l_dc, lin.reluctance.l);
    assert_eq!(lin.mu_ratio_peak, 1.0);
}

/// Exponent c = 1.5 (no closed form): B(H) against an independent midpoint rule with 2·10⁵
/// panels of μ0·μ_i/(1 + (h/h_half)^1.5); the designer's composite Simpson must agree to 1e-6.
#[test]
fn rolloff_general_exponent_quadrature() {
    let bias = PermeabilityBias::Rolloff {
        h_half: 5000.0,
        exponent: 1.5,
    };
    for h in [1000.0, 5000.0, 20000.0, -7000.0] {
        let n = 200_000;
        let dx = f64::abs(h) / n as f64;
        let mid: f64 = (0..n)
            .map(|k| {
                let x = (k as f64 + 0.5) * dx;
                1.0 / (1.0 + (x / 5000.0).powf(1.5))
            })
            .sum::<f64>()
            * dx;
        let expect = f64::signum(h) * MU0 * 60.0 * mid;
        assert!(rel(bias.b(60.0, h), expect) < 1e-6, "{h}");
    }
}

/// Gapped core with roll-off: the solved operating point satisfies Ampère's law
/// N·I = H·(l_e − l_g) + B·l_g/μ0, and the incremental inductance equals the central
/// difference of the flux linkage N·A_e·B(I) (step 1 mA, an independent route).
#[test]
fn gapped_rolloff_satisfies_amperes_law() {
    let bias = PermeabilityBias::Rolloff {
        h_half: 8000.0,
        exponent: 2.0,
    };
    let d = design(powder(Some(bias.clone())), 30, 0.5e-3);
    let at = |i: f64| {
        d.evaluate(
            &Excitation::Triangle {
                f: 100e3,
                i_dc: i,
                delta_i: 0.0,
                duty: 0.5,
            },
            25.0,
        )
        .unwrap()
    };
    let r = at(25.0);
    let lhs = 30.0 * 25.0;
    let rhs = r.h_dc * (0.1 - 0.5e-3) + r.b_dc * 0.5e-3 / MU0;
    assert!(rel(rhs, lhs) < 1e-9, "{rhs} vs {lhs}");
    // B(H) on the curve: μ0·μ_i·h_half·atan(H/h_half).
    assert!(rel(r.b_dc, MU0 * 60.0 * 8000.0 * (r.h_dc / 8000.0).atan()) < 1e-12);
    let h = 1e-3;
    let (bp, bm) = (at(25.0 + h).b_dc, at(25.0 - h).b_dc);
    let l_fd = 30.0 * 1e-4 * (bp - bm) / (2.0 * h);
    assert!(rel(r.l_dc, l_fd) < 1e-6, "{} vs {l_fd}", r.l_dc);
    assert!(r.l_dc < r.reluctance.l);
}

/// Tabulated roll-off: ratio 1 → 0.5 linear on 0…10 kA/m, held at 0.5 above. B by hand:
/// B(H) = μ0·μ_i·(H − H²/40000) for H ≤ 10 kA/m and μ0·μ_i·(7500 + 0.5·(H − 10000)) above.
#[test]
fn table_rolloff_integral() {
    let t = PermeabilityBias::Table {
        h: vec![0.0, 10_000.0],
        ratio: vec![1.0, 0.5],
    };
    t.validate().unwrap();
    let k = MU0 * 100.0;
    assert!(
        rel(
            t.b(100.0, 4000.0),
            k * (4000.0 - 4000.0f64.powi(2) / 40000.0)
        ) < 1e-12
    );
    assert!(rel(t.b(100.0, 16_000.0), k * (7500.0 + 3000.0)) < 1e-12);
    assert!(rel(t.ratio(2500.0), 0.875) < 1e-15);
    assert!(PermeabilityBias::Table {
        h: vec![0.0, 1.0],
        ratio: vec![1.0, 1.2],
    }
    .validate()
    .is_err());
    assert!(PermeabilityBias::Table {
        h: vec![5.0],
        ratio: vec![1.0],
    }
    .validate()
    .is_err());
}

/// c_T(T) = 2 − 0.02·T + 1e-4·T² (the `example-ferrite-thermal` values) at 25, 60, 100,
/// 120 °C: 2 − 0.5 + 0.0625 = 1.5625; 2 − 1.2 + 0.36 = 1.16; 2 − 2 + 1 = 1; 2 − 2.4 + 1.44 =
/// 1.04. A parabola that turns negative is rejected.
#[test]
fn steinmetz_temperature_factor() {
    let st = SteinmetzTemperature {
        ct0: 2.0,
        ct1: 0.02,
        ct2: 1e-4,
    };
    for (t, c) in [(25.0, 1.5625), (60.0, 1.16), (100.0, 1.0), (120.0, 1.04)] {
        assert!(rel(st.factor(t).unwrap(), c) < 1e-12, "{t}");
    }
    let neg = SteinmetzTemperature {
        ct0: 1.0,
        ct1: 0.02,
        ct2: 0.0,
    };
    assert!(neg.factor(60.0).is_err());
}

/// The designer evaluates c_T at the component temperature inside the fixed point and
/// multiplies the bias factor k_bias(H_dc) (linear interpolation of the table, by hand):
/// P_core = P_v,ref·k_bias·c_T(T)·V_e, where P_v,ref is the loss density of the same design
/// without the two factors.
#[test]
fn designer_applies_temperature_and_bias_factors() {
    let st = SteinmetzTemperature {
        ct0: 2.0,
        ct1: 0.02,
        ct2: 1e-4,
    };
    let k = DcBiasLossFactor {
        h_dc: vec![0.0, 100.0, 1000.0],
        factor: vec![1.0, 1.5, 3.0],
    };
    let ex = Excitation::Triangle {
        f: 100e3,
        i_dc: 1.0,
        delta_i: 0.4,
        duty: 0.3,
    };
    let plain = design(powder(None), 10, 0.0).evaluate(&ex, 40.0).unwrap();
    let mut m = powder(None);
    m.steinmetz_t = Some(st);
    m.bias_loss = Some(k);
    let r = design(m, 10, 0.0).evaluate(&ex, 40.0).unwrap();
    // H_dc = N·I/l_e = 10·1/0.1 = 100 A/m → k_bias = 1.5.
    assert!(rel(r.h_dc, 100.0) < 1e-12);
    assert!(rel(r.k_bias, 1.5) < 1e-12);
    let c_t = 2.0 - 0.02 * r.t + 1e-4 * r.t * r.t;
    assert!(rel(r.c_t, c_t) < 1e-12);
    assert!(rel(r.p_core, plain.p_v_core * 1.5 * c_t * 1e-5) < 1e-9);
    // Temperature balance of McLyman's model holds with the scaled core loss.
    let dt = 450.0 * 1e-4f64.powf(0.826) * (r.p_total / 0.01).powf(0.826);
    assert!((r.t - 40.0 - dt).abs() < 1e-6);
    // With a measured bias factor the "DC bias not modelled" warning is not raised.
    assert!(plain.warnings.iter().any(|w| matches!(
        w,
        DesignWarning::Loss {
            warning: LossWarning::DcBiasNotModelled { .. }
        }
    )));
    assert!(!r.warnings.iter().any(|w| matches!(
        w,
        DesignWarning::Loss {
            warning: LossWarning::DcBiasNotModelled { .. }
        }
    )));
}

/// DCM triangle: iGSE per ramp (Venkatachalam 2002 eq. (13)) gives
/// P_v,DCM / P_v,CCM = (D1^(1−α) + D2^(1−α)) / (D^(1−α) + (1 − D)^(1−α)) for the same ΔB and f;
/// with D1 + D2 = 1 it is the CCM triangle. Current: RMS² = I_pk²·(D1 + D2)/3, mean
/// I_pk·(D1 + D2)/2 (integrals of the two ramps).
#[test]
fn dcm_triangle_core_loss_and_current() {
    let s = SteinmetzParams {
        k: 50.0,
        alpha: 1.1,
        beta: 2.1,
    };
    let (f, db) = (100e3, 0.05);
    let (d1, d2) = (0.2, 0.3);
    let dcm = s.p_v_triangle_dcm(f, db, d1, d2).unwrap();
    let ccm = s.p_v_triangle(f, db, 0.5).unwrap();
    let a = 1.1f64;
    let ratio = (d1.powf(1.0 - a) + d2.powf(1.0 - a)) / (2.0 * 0.5f64.powf(1.0 - a));
    assert!(rel(dcm / ccm, ratio) < 1e-12, "{}", dcm / ccm);
    let full = s.p_v_triangle_dcm(f, db, 0.4, 0.6).unwrap();
    assert!(rel(full, s.p_v_triangle(f, db, 0.4).unwrap()) < 1e-15);
    assert!(s.p_v_triangle_dcm(f, db, 0.6, 0.6).is_err());
    assert!(s.p_v_triangle_dcm(f, db, 0.0, 0.6).is_err());

    // Equivalent frequencies f/(2·D1) = 250 kHz and f/(2·D2) = 166.67 kHz; with f_max =
    // 200 kHz the rise ramp is outside (a CCM check at f_0 would not warn).
    let [fr, ff] = triangle_dcm_equivalent_frequencies(f, d1, d2).unwrap();
    assert!(rel(fr, 250e3) < 1e-15 && rel(ff, f / 0.6) < 1e-15);
    let range = SteinmetzFitRange {
        f_max: Some(200e3),
        ..SteinmetzFitRange::default()
    };
    let w = range.check_triangle_dcm(f, db, d1, d2, 25.0).unwrap();
    assert!(matches!(
        w[..],
        [LossWarning::OutsideSteinmetzFitRange {
            quantity: FitQuantity::Frequency,
            ..
        }]
    ));
    assert!(range.check(f, 0.5 * db, 25.0).unwrap().is_empty());

    // Designer with a DCM current: linear core, B = L·i/(N·A_e) from 0 to the peak.
    let d = design(powder(None), 20, 0.0);
    let ex = Excitation::TriangleDcm {
        f,
        i_peak: 6.0,
        d_rise: d1,
        d_fall: d2,
    };
    let r = d.evaluate(&ex, 25.0).unwrap();
    assert!(
        rel(r.i_rms, (36.0f64 * 0.5 / 3.0).sqrt()) < 1e-9,
        "{}",
        r.i_rms
    );
    assert!(rel(ex.i_dc(), 1.5) < 1e-15);
    let l0 = MU0 * 60.0 * 400.0 * 1e-4 / 0.1;
    let b_pk = l0 * 6.0 / (20.0 * 1e-4);
    assert!(rel(r.b_peak, b_pk) < 1e-12);
    assert!(rel(r.p_v_core, s.p_v_triangle_dcm(f, b_pk, d1, d2).unwrap()) < 1e-12);
}

/// Gapped proposal with a roll-off material (review finding 1): the gap is re-solved until the
/// incremental inductance at I_dc reaches L_target. Each candidate is checked by hand: with
/// F = 1, Ampère's law N·I = H·(l_e − l_g) + B(H)·l_g/μ0 with B = μ0·μ_i·H_h·atan(H/H_h)
/// is solved by bisection here, and L_Δ = μ0·μ(H)·N²·A_e/((l_e − l_g) + μ(H)·l_g)
/// (differentiate the law: N·di = dH·(l_e − l_g) + μ(H)·l_g·dH).
#[test]
fn gapped_rolloff_proposal_reaches_l_target_at_i_dc() {
    let mat = powder(Some(PermeabilityBias::Rolloff {
        h_half: 8000.0,
        exponent: 2.0,
    }));
    let l_target = 20e-6;
    let i_dc = 20.0;
    let exc = Excitation::Triangle {
        f: 100e3,
        i_dc,
        delta_i: 2.0,
        duty: 0.5,
    };
    let target = DesignTarget {
        l_target,
        k_sat: 0.95,
        fill_limit: 0.9,
        n_max: 60,
        gapped: true,
        t_ambient: 25.0,
    };
    let w = design(mat.clone(), 1, 0.0).winding;
    let p = propose_design(&toroid(), &mat, &w, false, None, &exc, &target).unwrap();
    assert!(!p.candidates.is_empty());
    let (a_e, l_e, mu_i, hh) = (1e-4, 0.1, 60.0, 8000.0);
    let mut gapped = 0;
    for c in &p.candidates {
        let n = f64::from(c.turns);
        let lg = c.l_g;
        let f = |h: f64| h * (l_e - lg) + mu_i * hh * (h / hh).atan() * lg - n * i_dc;
        let (mut lo, mut hi) = (0.0, n * i_dc / (l_e - lg));
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if f(mid) > 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let h = 0.5 * (lo + hi);
        let mu = mu_i / (1.0 + (h / hh).powi(2));
        let l_dc = MU0 * mu * n * n * a_e / ((l_e - lg) + mu * lg);
        assert!(
            rel(c.result.l_dc, l_dc) < 1e-6,
            "N = {}: {} vs {l_dc}",
            c.turns,
            c.result.l_dc
        );
        assert!(
            l_dc >= l_target * (1.0 - 1e-4),
            "N = {}: L_dc {l_dc}",
            c.turns
        );
        if lg > 0.0 {
            gapped += 1;
        }
    }
    assert!(gapped > 0, "no gapped candidate");
}
