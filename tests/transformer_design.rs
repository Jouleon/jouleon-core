//! Verification of the transformer designer (v2.10.0, issue #282) against Dowell's closed
//! forms for (interleaved) foil windings and the closed-form leakage inductance of coaxial
//! cylindrical windings. Expected values are written out from the literature formulas
//! (Dowell 1966; Vandelac & Ziogas 1988; energy integral ½μ0∫H²dV), never from the code under
//! test.

use std::f64::consts::{PI, SQRT_2};

use jouleon_core::losses::{
    AcFactorTable, AirGap, BsatPoint, Conductor, CoreGeometry, DesignMaterial, SteinmetzParams,
    TransformerDesign, TransformerExcitation, TransformerOverrides, TransformerWinding,
    WindingSection,
};
use jouleon_core::Error;

const MU0: f64 = 1.256_637_062_12e-6;
const RHO: f64 = 1.0 / 58e6;

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

/// Dowell's φ1(1) and φ2(1), from φ1 = Δ(sinh2Δ + sin2Δ)/(cosh2Δ − cos2Δ),
/// φ2 = Δ(sinhΔ − sinΔ)/(coshΔ + cosΔ) at Δ = 1 (evaluated here with std functions).
fn phi(d: f64) -> (f64, f64) {
    (
        d * ((2.0 * d).sinh() + (2.0 * d).sin()) / ((2.0 * d).cosh() - (2.0 * d).cos()),
        d * (d.sinh() - d.sin()) / (d.cosh() + d.cos()),
    )
}

fn core(h_w: f64, mlt: f64) -> CoreGeometry {
    CoreGeometry {
        a_e: 1e-4,
        l_e: 0.1,
        v_e: 1e-5,
        a_w: 4e-4,
        h_w,
        mlt,
        a_surface: 0.02,
    }
}

fn material() -> DesignMaterial {
    DesignMaterial::linear(
        2000.0,
        vec![BsatPoint {
            t: 25.0,
            b_sat: 0.4,
        }],
        SteinmetzParams {
            k: 1.5,
            alpha: 1.4,
            beta: 2.5,
        },
    )
}

/// Foil winding of `turns` turns, thickness `t`, full window width, no layer insulation;
/// α_T = 0 so that ρ (and Δ) do not depend on the temperature.
fn foil(turns: u32, t: f64, h_w: f64, ratio: f64) -> TransformerWinding {
    TransformerWinding {
        turns,
        conductor: Conductor::Foil {
            thickness: t,
            width: h_w,
            insulation: 0.0,
        },
        rho_20: RHO,
        alpha_t: 0.0,
        current_ratio: ratio,
    }
}

fn sec(winding: usize, turns: u32, insulation: f64) -> WindingSection {
    WindingSection {
        winding,
        turns,
        layers: turns,
        insulation,
    }
}

fn design(windings: Vec<TransformerWinding>, sections: Vec<WindingSection>) -> TransformerDesign {
    TransformerDesign {
        core: core(0.02, 0.05),
        material: material(),
        gap: AirGap {
            l_g: 0.0,
            fringing: false,
        },
        windings,
        sections,
        overrides: TransformerOverrides::default(),
    }
}

/// Skin depth at 100 kHz in copper at 20 °C: the foil thickness for Δ = 1 (η = 1).
fn delta_1_thickness(f: f64) -> f64 {
    (RHO / (PI * f * MU0)).sqrt()
}

fn sine(i_rms: f64) -> TransformerExcitation {
    TransformerExcitation::Sine {
        f: 100e3,
        v_rms: 10.0,
        i_rms,
    }
}

/// P P | S S (2 + 2 foil layers, Δ = 1): each winding sees Dowell's m = 2,
/// F_R = φ1 + 2·φ2 = 1.4060090767. Interleaved P S P S: every layer has m = 1, F_R = φ1 =
/// 1.0856357048 (m = 1 for P, m = 0 for S).
#[test]
fn dowell_non_interleaved_and_interleaved() {
    let h = delta_1_thickness(100e3);
    let (p1, p2) = phi(1.0);
    assert!(rel(p1 + 2.0 * p2, 1.406_009_076_7) < 1e-9);
    assert!(rel(p1, 1.085_635_704_8) < 1e-9);
    let w = || vec![foil(2, h, 0.02, 1.0), foil(2, h, 0.02, -1.0)];
    let d = design(w(), vec![sec(0, 2, 0.0), sec(1, 2, 0.0)]);
    let r = d.evaluate(&sine(10.0), 25.0, None).unwrap();
    assert_eq!(r.windings.len(), 2);
    for (k, wr) in r.windings.iter().enumerate() {
        assert!(
            rel(wr.f_r_fundamental, p1 + 2.0 * p2) < 1e-9,
            "{k}: {}",
            wr.f_r_fundamental
        );
        // R_dc = ρ·N·MLT/(t·w) at α_T = 0, loss = R_dc·I²·F_R.
        let r_dc = RHO * 2.0 * 0.05 / (h * 0.02);
        assert!(rel(wr.r_dc, r_dc) < 1e-12);
        assert!(rel(wr.p, r_dc * 100.0 * (p1 + 2.0 * p2)) < 1e-9);
    }
    let d = design(
        w(),
        vec![
            sec(0, 1, 0.0),
            sec(1, 1, 0.0),
            sec(0, 1, 0.0),
            sec(1, 1, 0.0),
        ],
    );
    let r = d.evaluate(&sine(10.0), 25.0, None).unwrap();
    assert_eq!(r.windings.len(), 2);
    for wr in &r.windings {
        assert!(rel(wr.f_r_fundamental, p1) < 1e-9);
    }
    assert_eq!(r.layers.len(), 4);
    // MMF 0 → 1 → 0 → 1 → 0: P layers m = 1, S layers m = 0, both m(m − 1) = 0.
    let m: Vec<f64> = r.layers.iter().map(|l| l.m).collect();
    assert_eq!(m, [1.0, 0.0, 1.0, 0.0]);
}

/// P | S | P with S carrying twice the ampere turns of each P half (P: 2 turns in two
/// 1-layer sections, S: 1 turn at ratio −2). MMF per A: 0 → 1 → −1 → 0. P layers: m = 1 and
/// m = 0, both F_R = φ1 = 1.0856357048; S: m = ½, F_R = φ1 − φ2/2 = 1.0055423618
/// (Dowell's half layer).
#[test]
fn dowell_zero_crossing_layer() {
    let h = delta_1_thickness(100e3);
    let (p1, p2) = phi(1.0);
    assert!(rel(p1 - 0.5 * p2, 1.005_542_361_8) < 1e-9);
    let d = design(
        vec![foil(2, h, 0.02, 1.0), foil(1, h, 0.02, -2.0)],
        vec![sec(0, 1, 0.0), sec(1, 1, 0.0), sec(0, 1, 0.0)],
    );
    let r = d.evaluate(&sine(5.0), 25.0, None).unwrap();
    assert!(rel(r.windings[0].f_r_fundamental, p1) < 1e-9);
    assert!(rel(r.windings[1].f_r_fundamental, p1 - 0.5 * p2) < 1e-9);
    assert!(rel(r.layers[1].m, 0.5) < 1e-15);
    assert!(rel(r.windings[1].i_rms, 10.0) < 1e-12);
}

/// Coaxial cylinders, N = 20 : 20, h_w = 50 mm, P from r = 10 to 13 mm, 1 mm gap, S from 14 to
/// 18 mm, MLT = 2π·14 mm (middle of the build). ∫g²·2πr dr by hand:
/// P: 400·2π·(r0·a1/3 + a1²/4), gap: 400·2π·(r2² − r1²)/2, S: 400·2π·(r4·a2/3 − a2²/4), then
/// L_σ = μ0/h_w·∫ = 2.889820e-6 H.
#[test]
fn leakage_of_concentric_windings() {
    let (r0, a1, r1, r2, a2, r4) = (10e-3, 3e-3, 13e-3, 14e-3, 4e-3, 18e-3);
    let int = 400.0
        * 2.0
        * PI
        * (r0 * a1 / 3.0 + a1 * a1 / 4.0 + (r2 * r2 - r1 * r1) / 2.0 + r4 * a2 / 3.0
            - a2 * a2 / 4.0);
    let expect = MU0 / 0.05 * int;
    assert!(rel(expect, 2.889_820e-6) < 1e-6, "{expect}");
    let mut d = design(
        vec![foil(20, 0.15e-3, 0.05, 1.0), foil(20, 0.2e-3, 0.05, -1.0)],
        vec![sec(0, 20, 1e-3), sec(1, 20, 0.0)],
    );
    d.core = core(0.05, 2.0 * PI * 14e-3);
    let l = d.leakage_inductance().unwrap();
    assert!(rel(l, expect) < 1e-9, "{l} vs {expect}");
    let r = d.evaluate(&sine(1.0), 25.0, None).unwrap();
    assert!(rel(r.l_leak, expect) < 1e-9);
    assert!(rel(r.build, 8e-3) < 1e-12);
    // Override.
    d.overrides.l_leak = Some(1e-6);
    assert_eq!(d.evaluate(&sine(1.0), 25.0, None).unwrap().l_leak, 1e-6);
}

/// Interleaved P/2 (1.5 mm) – 1 mm – S (4 mm) – 1 mm – P/2 (1.5 mm) from r = 10 mm; MMF
/// 0 → 10 → 10 → −10 → −10 → 0 (A-turns per A). Exact integrals of g²·2πr per region:
/// rising/falling linear g over [a, b]: 2π·∫ g² r dr; the S region crosses zero linearly.
/// Expected 9.922242e-7 H (a quarter of the non-interleaved value would be 7.2e-7; the
/// interleaved field is lower but spreads over a longer build).
#[test]
fn leakage_of_interleaved_windings() {
    // Closed forms of ∫_a^b (g_a + (g_b − g_a)(r − a)/(b − a))²·2πr dr.
    let lin = |a: f64, b: f64, ga: f64, gb: f64| {
        let c = b - a;
        let s = (gb - ga) / c;
        // ∫0^c (ga + s u)² (a + u) du
        let i0 = ga * ga * c + ga * s * c * c + s * s * c.powi(3) / 3.0;
        let i1 = ga * ga * c * c / 2.0 + 2.0 * ga * s * c.powi(3) / 3.0 + s * s * c.powi(4) / 4.0;
        2.0 * PI * (a * i0 + i1)
    };
    let int = lin(10e-3, 11.5e-3, 0.0, 10.0)
        + lin(11.5e-3, 12.5e-3, 10.0, 10.0)
        + lin(12.5e-3, 16.5e-3, 10.0, -10.0)
        + lin(16.5e-3, 17.5e-3, -10.0, -10.0)
        + lin(17.5e-3, 19e-3, -10.0, 0.0);
    let expect = MU0 / 0.05 * int;
    assert!(rel(expect, 9.922_242e-7) < 1e-6, "{expect}");
    let mut d = design(
        vec![foil(20, 0.15e-3, 0.05, 1.0), foil(20, 0.2e-3, 0.05, -1.0)],
        vec![sec(0, 10, 1e-3), sec(1, 20, 1e-3), sec(0, 10, 0.0)],
    );
    d.core = core(0.05, 2.0 * PI * 14.5e-3);
    assert!(rel(d.leakage_inductance().unwrap(), expect) < 1e-9);
}

/// Core: sine B̂ = √2·V/(2π·f·N·A_e) and P_v = k·f^α·B̂^β; rectangular ±V for D·T/2 per half
/// period: ΔB = V·D/(2·f·N·A_e), current RMS² = I²·D, fundamental (4I/π)·sin(πD/2)/√2.
/// L_m = μ0·μ_r·N²·A_e/l_e.
#[test]
fn core_flux_and_current() {
    let h = delta_1_thickness(100e3);
    let d = design(
        vec![foil(4, h, 0.02, 1.0), foil(4, h, 0.02, -1.0)],
        vec![sec(0, 4, 0.0), sec(1, 4, 0.0)],
    );
    let r = d
        .evaluate(
            &TransformerExcitation::Sine {
                f: 100e3,
                v_rms: 20.0,
                i_rms: 2.0,
            },
            25.0,
            None,
        )
        .unwrap();
    let b = SQRT_2 * 20.0 / (2.0 * PI * 100e3 * 4.0 * 1e-4);
    assert!(rel(r.b_peak, b) < 1e-12);
    assert!(rel(r.p_v_core, 1.5 * 100e3f64.powf(1.4) * b.powf(2.5)) < 1e-12);
    assert!(rel(r.l_m, MU0 * 2000.0 * 16.0 * 1e-4 / 0.1) < 1e-12);

    let ex = TransformerExcitation::Rectangular {
        f: 100e3,
        v: 50.0,
        i: 3.0,
        duty: 0.8,
    };
    let s = ex.current_spectrum().unwrap();
    let rms_sq: f64 = s.i_rms.iter().map(|x| x * x).sum::<f64>() + s.tail_rms_sq;
    assert!(rel(rms_sq, 9.0 * 0.8) < 1e-9);
    assert!(rel(s.i_rms[0], 4.0 * 3.0 / PI * (PI * 0.4).sin() / SQRT_2) < 1e-9);
    assert!(s.i_rms[1].abs() < 1e-9);
    let r = d.evaluate(&ex, 25.0, None).unwrap();
    assert!(rel(r.b_peak, 0.5 * 50.0 * 0.8 / (2.0 * 100e3 * 4.0 * 1e-4)) < 1e-12);
    assert!(rel(r.windings[1].i_rms, (9.0f64 * 0.8).sqrt()) < 1e-9);
}

#[test]
fn invalid_designs_are_rejected() {
    let h = 0.2e-3;
    // Ampere turns do not balance.
    let d = design(
        vec![foil(2, h, 0.02, 1.0), foil(2, h, 0.02, -0.5)],
        vec![sec(0, 2, 0.0), sec(1, 2, 0.0)],
    );
    assert!(matches!(d.validate(), Err(Error::InvalidParameter(_))));
    // Section turns do not add up.
    let d = design(
        vec![foil(2, h, 0.02, 1.0), foil(2, h, 0.02, -1.0)],
        vec![sec(0, 2, 0.0), sec(1, 1, 0.0)],
    );
    assert!(d.validate().is_err());
    // Litz is not supported in the layer model.
    let mut w = foil(2, h, 0.02, 1.0);
    w.conductor = Conductor::Litz {
        strands: 50,
        d_strand: 0.1e-3,
        d_outer: 1e-3,
    };
    let d = design(
        vec![w, foil(2, h, 0.02, -1.0)],
        vec![sec(0, 2, 0.0), sec(1, 2, 0.0)],
    );
    assert!(matches!(d.validate(), Err(Error::Unsupported(_))));
}

/// A tabulated F_R replaces the layer model of its winding: P = R_dc·I²·F_R(f).
#[test]
fn ac_factor_override() {
    let h = delta_1_thickness(100e3);
    let mut d = design(
        vec![foil(2, h, 0.02, 1.0), foil(2, h, 0.02, -1.0)],
        vec![sec(0, 2, 0.0), sec(1, 2, 0.0)],
    );
    d.overrides.ac_factor = vec![Some(AcFactorTable {
        frequencies: vec![1e3, 1e6],
        factors: vec![3.0, 3.0],
    })];
    let r = d.evaluate(&sine(10.0), 25.0, None).unwrap();
    assert!(rel(r.windings[0].f_r_fundamental, 3.0) < 1e-12);
    assert!(rel(r.windings[0].p, r.windings[0].r_dc * 100.0 * 3.0) < 1e-12);
    let (p1, p2) = phi(1.0);
    assert!(rel(r.windings[1].f_r_fundamental, p1 + 2.0 * p2) < 1e-9);
}
