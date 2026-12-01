//! Verification of the magnetics designer (V20-CORE-02, issue #192) against independent closed
//! forms and hand calculations. Every expected value is written out here from the literature
//! formula (reluctance model, McLyman fringing and surface temperature rise, Dowell 1966 in its
//! complex form, Steinmetz / iGSE, IEC 60205 toroid constants), never taken from the code
//! under test.

use std::f64::consts::PI;

use jouleon_core::losses::{
    dowell_factor, dowell_factor_real, propose_design, propose_design_with_limits, AcFactorTable,
    AirGap, BsatPoint, Conductor, CoreGeometry, DesignLimits, DesignMaterial, DesignTarget,
    DesignWarning, Excitation, FieldSolverOverrides, FitQuantity, LossWarning, MagneticDesign,
    SteinmetzFitRange, SteinmetzParams, WindingDesign, COPPER_RHO_20, COPPER_TC,
};
use jouleon_core::Error;

/// μ0 in H/m (CODATA 2018), written out here.
const MU0: f64 = 1.256_637_062_12e-6;

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

fn material(mu_r: f64, k: f64, alpha: f64, beta: f64, b_sat: f64) -> DesignMaterial {
    DesignMaterial {
        mu_r,
        b_sat: vec![BsatPoint { t: 25.0, b_sat }],
        steinmetz: SteinmetzParams { k, alpha, beta },
    }
}

fn round_winding(turns: u32, alpha_t: f64) -> WindingDesign {
    WindingDesign {
        turns,
        conductor: Conductor::Round {
            d: 1e-3,
            d_outer: 1.1e-3,
        },
        layers: None,
        porosity: None,
        rho_20: COPPER_RHO_20,
        alpha_t,
    }
}

/// F_R ≡ 1 over the whole frequency range (no clamping flag).
fn unity_table() -> AcFactorTable {
    AcFactorTable {
        frequencies: vec![1.0, 1e12],
        factors: vec![1.0, 1.0],
    }
}

fn ee_core() -> CoreGeometry {
    CoreGeometry {
        a_e: 1e-4,
        l_e: 0.08,
        v_e: 8e-6,
        a_w: 1.5e-4,
        h_w: 0.02,
        mlt: 0.06,
        a_surface: 0.006,
    }
}

// ---------------------------------------------------------------------------------------------
// Acceptance 1: reluctance model of an ungapped and a gapped toroid.
// ---------------------------------------------------------------------------------------------

/// IEC 60205 toroid: l_e = 2π·ln(r2/r1)/(1/r1 − 1/r2), A_e = h·ln²(r2/r1)/(1/r1 − 1/r2).
#[test]
fn toroid_effective_parameters_match_iec_60205() {
    let (d_o, d_i, h) = (27e-3, 14e-3, 11e-3);
    let g = CoreGeometry::toroid(d_o, d_i, h).unwrap();
    let (r1, r2) = (d_i / 2.0, d_o / 2.0);
    let ln = (r2 / r1).ln();
    let l_e = 2.0 * PI * ln / (1.0 / r1 - 1.0 / r2);
    let a_e = h * ln * ln / (1.0 / r1 - 1.0 / r2);
    assert!(rel(g.l_e, l_e) < 1e-12, "{} vs {l_e}", g.l_e);
    assert!(rel(g.a_e, a_e) < 1e-12, "{} vs {a_e}", g.a_e);
    assert!(rel(g.v_e, l_e * a_e) < 1e-12);
    assert!(rel(g.a_w, PI * r1 * r1) < 1e-12);
}

fn toroid_design(turns: u32, l_g: f64, fringing: bool) -> MagneticDesign {
    MagneticDesign {
        core: CoreGeometry::toroid(40e-3, 24e-3, 15e-3).unwrap(),
        material: material(2300.0, 1.5, 1.4, 2.5, 0.4),
        gap: AirGap { l_g, fringing },
        winding: round_winding(turns, COPPER_TC),
        overrides: FieldSolverOverrides::default(),
    }
}

#[test]
fn ungapped_toroid_inductance_is_mu0_mur_n2_ae_over_le() {
    for n in [1u32, 7, 25] {
        let d = toroid_design(n, 0.0, true);
        let (a_e, l_e) = (d.core.a_e, d.core.l_e);
        let nf = f64::from(n);
        let expected = MU0 * 2300.0 * nf * nf * a_e / l_e;
        let r = d.reluctance().unwrap();
        assert!(rel(r.l, expected) < 1e-9, "N={n}: {} vs {expected}", r.l);
        assert!(rel(r.a_l, MU0 * 2300.0 * a_e / l_e) < 1e-9);
        assert_eq!(r.fringing_factor, 1.0);
    }
}

/// Gapped: L = μ0·N²·A_e / ((l_e − l_g)/μ_r + l_g/F), F = 1 or McLyman's
/// F = 1 + (l_g/√A_e)·ln(2G/l_g) with G = h_w.
#[test]
fn gapped_toroid_inductance_matches_gap_formula() {
    let n = 20u32;
    let nf = f64::from(n);
    for l_g in [0.2e-3, 1e-3, 3e-3] {
        for fringing in [false, true] {
            let d = toroid_design(n, l_g, fringing);
            let (a_e, l_e, g) = (d.core.a_e, d.core.l_e, d.core.h_w);
            let f = if fringing {
                1.0 + l_g / a_e.sqrt() * (2.0 * g / l_g).ln()
            } else {
                1.0
            };
            let expected = MU0 * nf * nf * a_e / ((l_e - l_g) / 2300.0 + l_g / f);
            let r = d.reluctance().unwrap();
            assert!(
                rel(r.l, expected) < 1e-9,
                "l_g={l_g} F={fringing}: {} vs {expected}",
                r.l
            );
            assert!(rel(r.fringing_factor, f) < 1e-12);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Acceptance 2: Dowell F_R of the designer's winding.
// ---------------------------------------------------------------------------------------------

/// Minimal complex arithmetic for the independent Dowell oracle.
#[derive(Clone, Copy)]
struct C(f64, f64);
impl C {
    fn mul(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn div(self, o: C) -> C {
        let d = o.0 * o.0 + o.1 * o.1;
        C(
            (self.0 * o.0 + self.1 * o.1) / d,
            (self.1 * o.0 - self.0 * o.1) / d,
        )
    }
    fn exp(self) -> C {
        let e = self.0.exp();
        C(e * self.1.cos(), e * self.1.sin())
    }
    /// tanh z = (1 − e^(−2z)) / (1 + e^(−2z)).
    fn tanh(self) -> C {
        let e = C(-2.0 * self.0, -2.0 * self.1).exp();
        C(1.0 - e.0, -e.1).div(C(1.0 + e.0, e.1))
    }
}

/// Dowell 1966, eq. (16) in its original complex form: with a = (1 + j)·Δ,
/// M = a·coth a, D = 2a·tanh(a/2), F_R = Re M + (m² − 1)/3 · Re D.
fn dowell_complex(m: f64, delta: f64) -> f64 {
    let a = C(delta, delta);
    let big_m = a.div(a.tanh());
    let big_d = C(2.0 * a.0, 2.0 * a.1).mul(C(a.0 / 2.0, a.1 / 2.0).tanh());
    big_m.0 + (m * m - 1.0) / 3.0 * big_d.0
}

/// F_R at Δ = 1 for m = 1 … 5, from an independent Python evaluation of the complex form
/// (standard library `cmath`, no Jouleon):
/// `a=(1+1j)*1.0; M=a/cmath.tanh(a); D=2*a*cmath.tanh(a/2); (M+(m*m-1)/3*D).real`.
const DOWELL_DELTA_1: [f64; 5] = [
    1.085_635_704_750_327_8,
    1.406_009_076_653_273_1,
    1.939_964_696_491_515_6,
    2.687_502_564_265_055,
    3.648_622_679_973_891_4,
];

/// Foil winding with porosity 1 (foil width = window height) and one turn per layer, so
/// m = N and Δ = h/δ with δ = √(ρ20/(π·f·μ0)) at 20 °C.
fn foil_design(turns: u32, thickness: f64) -> MagneticDesign {
    let core = ee_core();
    MagneticDesign {
        core,
        material: material(2000.0, 1.5, 1.4, 2.5, 0.4),
        gap: AirGap {
            l_g: 1e-3,
            fringing: true,
        },
        winding: WindingDesign {
            turns,
            conductor: Conductor::Foil {
                thickness,
                width: core.h_w,
                insulation: 50e-6,
            },
            layers: None,
            porosity: None,
            rho_20: COPPER_RHO_20,
            alpha_t: COPPER_TC,
        },
        overrides: FieldSolverOverrides::default(),
    }
}

fn skin_depth(f: f64) -> f64 {
    (COPPER_RHO_20 / (PI * f * MU0)).sqrt()
}

#[test]
fn dowell_at_delta_one_matches_oracle() {
    let f = 100e3;
    for m in 1..=5u32 {
        let d = foil_design(m, skin_depth(f));
        let (f_r, clamped) = d.winding_resistance().unwrap().f_r(f, 20.0).unwrap();
        assert!(!clamped);
        let oracle = DOWELL_DELTA_1[(m - 1) as usize];
        assert!(rel(f_r, oracle) < 1e-9, "m={m}: {f_r} vs {oracle}");
        // The Rust complex form reproduces the Python numbers (oracle self-check).
        assert!(rel(dowell_complex(f64::from(m), 1.0), oracle) < 1e-12);
    }
}

/// Low-Δ limit F_R ≈ 1 + (5m² − 1)/45 · Δ⁴ (Taylor series of φ1 = 1 + 4Δ⁴/45 + O(Δ⁸),
/// φ2 = Δ⁴/6 + O(Δ⁸)). At Δ = 0.05 the relative O(Δ⁴) correction of (F_R − 1) is below 1e-5;
/// tolerance 1e-4 on F_R − 1.
#[test]
fn dowell_low_delta_limit() {
    let f = 100e3;
    let delta = 0.05;
    for m in 1..=5u32 {
        let d = foil_design(m, delta * skin_depth(f));
        let (f_r, _) = d.winding_resistance().unwrap().f_r(f, 20.0).unwrap();
        let mf = f64::from(m);
        let expected = (5.0 * mf * mf - 1.0) / 45.0 * delta.powi(4);
        assert!(rel(f_r - 1.0, expected) < 1e-4, "m={m}: {f_r}");
    }
}

/// Round wire: Dowell's equivalent foil h = (√π/2)·d, η = n_l·h/h_w (Dowell 1966, sec. 5);
/// F_R from the complex form at Δ = √η·h/δ.
#[test]
fn round_wire_uses_dowell_equivalent_foil() {
    let d = MagneticDesign {
        winding: round_winding(30, COPPER_TC),
        ..foil_design(1, 1e-4)
    };
    let f = 200e3;
    // 20 mm / 1.1 mm → 18 per layer → 2 layers of 15 turns.
    let h = PI.sqrt() / 2.0 * 1e-3;
    let eta = 15.0 * h / 0.02;
    let delta = eta.sqrt() * h / skin_depth(f);
    let (f_r, _) = d.winding_resistance().unwrap().f_r(f, 20.0).unwrap();
    let expected = dowell_complex(2.0, delta);
    assert!(rel(f_r, expected) < 1e-9, "{f_r} vs {expected}");
}

/// Dowell's eq. (16) holds for a real layer count m (review #201 finding 6): the real-m factor
/// equals the complex form at non-integer m and the integer factor at integer m.
#[test]
fn dowell_real_layers_match_the_complex_form() {
    for (m, delta) in [(1.0, 0.3), (2.5, 1.0), (7.0711, 0.4), (14.142, 2.0)] {
        let f_r = dowell_factor_real(m, delta).unwrap();
        let oracle = dowell_complex(m, delta);
        assert!(
            rel(f_r, oracle) < 1e-9,
            "m={m} Δ={delta}: {f_r} vs {oracle}"
        );
    }
    for m in 1..=5u32 {
        assert_eq!(
            dowell_factor_real(f64::from(m), 1.0).unwrap(),
            dowell_factor(m, 1.0).unwrap()
        );
    }
    for m in [0.5, f64::NAN, f64::INFINITY] {
        assert!(dowell_factor_real(m, 1.0).is_err(), "{m}");
    }
}

/// Litz wire (Bartoli et al. 1996): m = layers·√n_s Dowell layers of h = (√π/2)·d_s with
/// η = n_l·√n_s·h/h_w, m not rounded. 20 turns of 1.4 mm bundles in a 20 mm window: 14 per
/// layer → 2 layers of 10 turns; n_s = 50 → m = 2·√50 = 14.142 (rounded: 14).
#[test]
fn litz_uses_the_real_bartoli_layer_count() {
    let d = MagneticDesign {
        winding: WindingDesign {
            conductor: Conductor::Litz {
                strands: 50,
                d_strand: 0.1e-3,
                d_outer: 1.4e-3,
            },
            ..round_winding(20, COPPER_TC)
        },
        ..foil_design(1, 1e-4)
    };
    let f = 500e3;
    let h = PI.sqrt() / 2.0 * 0.1e-3;
    let m = 2.0 * 50f64.sqrt();
    let eta = 10.0 * 50f64.sqrt() * h / 0.02;
    let delta = eta.sqrt() * h / skin_depth(f);
    let (f_r, _) = d.winding_resistance().unwrap().f_r(f, 20.0).unwrap();
    let expected = dowell_complex(m, delta);
    assert!(rel(f_r, expected) < 1e-9, "{f_r} vs {expected}");
    // The rounded count would differ noticeably (the test discriminates).
    assert!(rel(f_r, dowell_complex(14.0, delta)) > 1e-3);
    let layout = d.winding.layout(&d.core).unwrap();
    assert!(rel(layout.dowell_layers, m) < 1e-15);
}

// ---------------------------------------------------------------------------------------------
// Acceptance 3: core loss of the designer.
// ---------------------------------------------------------------------------------------------

fn gapped_ee(turns: u32, mat: DesignMaterial) -> MagneticDesign {
    MagneticDesign {
        core: ee_core(),
        material: mat,
        gap: AirGap {
            l_g: 0.5e-3,
            fringing: false,
        },
        winding: round_winding(turns, COPPER_TC),
        overrides: FieldSolverOverrides {
            ac_factor: Some(unity_table()),
            inductance: None,
        },
    }
}

/// L of [`gapped_ee`] without fringing, written out.
fn gapped_ee_l(n: f64, mu_r: f64) -> f64 {
    MU0 * n * n * 1e-4 / ((0.08 - 0.5e-3) / mu_r + 0.5e-3)
}

/// Sine current: B̂_ac = L·Î/(N·A_e), P_core = k·f^α·B̂^β·V_e (Steinmetz).
#[test]
fn sine_core_loss_equals_steinmetz() {
    let (k, a, b) = (1.5, 1.4, 2.5);
    let d = gapped_ee(12, material(2000.0, k, a, b, 0.4));
    let (f, i_hat) = (100e3, 3.0);
    let r = d
        .evaluate(
            &Excitation::Sine {
                f,
                i_dc: 2.0,
                i_peak_ac: i_hat,
            },
            25.0,
        )
        .unwrap();
    let b_hat = gapped_ee_l(12.0, 2000.0) * i_hat / (12.0 * 1e-4);
    let expected = k * f.powf(a) * b_hat.powf(b) * 8e-6;
    assert!(rel(r.b_ac, b_hat) < 1e-9);
    assert!(rel(r.p_core, expected) < 1e-9, "{} vs {expected}", r.p_core);
    assert!(rel(r.b_peak, gapped_ee_l(12.0, 2000.0) * 5.0 / 12e-4) < 1e-9);
}

/// Triangle current: ΔB = L·ΔI/(N·A_e) and the iGSE closed form
/// P_v = k_i·ΔB^β·f^α·(D^(1−α) + (1−D)^(1−α)), k_i = k/((2π)^(α−1)·2^(β−α)·∫₀^{2π}|cos θ|^α dθ)
/// (Venkatachalam 2002) with ∫|cos θ| dθ = 4 (α = 1) and ∫cos² θ dθ = π (α = 2).
#[test]
fn triangle_core_loss_equals_igse_closed_form() {
    let (f, delta_i, duty) = (150e3, 4.0, 0.3);
    for (alpha, cos_int) in [(1.0, 4.0), (2.0, PI)] {
        let (k, beta) = (0.02, 2.6);
        let d = gapped_ee(10, material(1800.0, k, alpha, beta, 0.4));
        let r = d
            .evaluate(
                &Excitation::Triangle {
                    f,
                    i_dc: 5.0,
                    delta_i,
                    duty,
                },
                40.0,
            )
            .unwrap();
        let delta_b = gapped_ee_l(10.0, 1800.0) * delta_i / (10.0 * 1e-4);
        let k_i = k / ((2.0 * PI).powf(alpha - 1.0) * 2f64.powf(beta - alpha) * cos_int);
        let p_v = k_i
            * delta_b.powf(beta)
            * f.powf(alpha)
            * (duty.powf(1.0 - alpha) + (1.0 - duty).powf(1.0 - alpha));
        assert!(
            rel(r.p_v_core, p_v) < 1e-9,
            "α={alpha}: {} vs {p_v}",
            r.p_v_core
        );
        assert!(rel(r.p_core, p_v * 8e-6) < 1e-9);
    }
}

/// Temperature: T = T_amb + 450·(P/A_t[cm²])^0.826 (McLyman, ψ in W/cm²) with the copper loss
/// at T: P_cu = ρ20·(1 + α_T·(T − 20 °C))·N·MLT/A_cu · (I_dc² + ΔI²/12) for F_R ≡ 1.
#[test]
fn temperature_is_the_mclyman_fixed_point() {
    let d = gapped_ee(12, material(2000.0, 1.5, 1.4, 2.5, 0.4));
    let (i_dc, delta_i) = (8.0, 3.0);
    let r = d
        .evaluate(
            &Excitation::Triangle {
                f: 100e3,
                i_dc,
                delta_i,
                duty: 0.4,
            },
            40.0,
        )
        .unwrap();
    let a_cu = PI * 0.25e-6;
    let i_sq = i_dc * i_dc + delta_i * delta_i / 12.0;
    let p_cu = |t: f64| COPPER_RHO_20 * (1.0 + COPPER_TC * (t - 20.0)) * 12.0 * 0.06 / a_cu * i_sq;
    let t = r.t;
    let psi_cm2 = (r.p_core + p_cu(t)) / (0.006 * 1e4);
    let t_expected = 40.0 + 450.0 * psi_cm2.powf(0.826);
    assert!((t - t_expected).abs() < 1e-6, "{t} vs {t_expected}");
    assert!(rel(r.p_winding, p_cu(t)) < 1e-9);
    assert!(rel(r.delta_t, t - 40.0) < 1e-12);
    assert!(rel(r.j_rms, i_sq.sqrt() / a_cu) < 1e-9);
}

/// Validity warnings (review #201 findings 2, 3): triangle at 150 kHz, D = 0.3, I_dc = 5 A,
/// ΔI = 4 A on [`gapped_ee`] (μ_r = 1800, B_sat table only at 25 °C).
///
/// - DC bias: B_dc/(ΔB/2) = 2·I_dc/ΔI = 2.5 > 1 → `DcBiasNotModelled` with
///   B_dc = L·I_dc/(N·A_e) and ΔB = L·ΔI/(N·A_e);
/// - fit range f ∈ [20 kHz, 200 kHz], B̂ ∈ [0, 0.03 T]: the iGSE ramp frequency
///   f/(2D) = 250 kHz is above 200 kHz, B̂ = ΔB/2 ≈ 0.046 T above 0.03 T;
/// - T > 25 °C → `BsatOutsideTable`; ΔT ≈ 6 K, no temperature-rise warning.
#[test]
fn validity_warnings_follow_the_hand_values() {
    let fit = SteinmetzFitRange {
        f_min: Some(20e3),
        f_max: Some(200e3),
        b_peak_min: Some(0.0),
        b_peak_max: Some(0.03),
        t_min: None,
        t_max: None,
    };
    let d = gapped_ee(10, material(1800.0, 1.5, 1.4, 2.5, 0.4));
    let (f, i_dc, delta_i, duty) = (150e3, 5.0, 4.0, 0.3);
    let exc = Excitation::Triangle {
        f,
        i_dc,
        delta_i,
        duty,
    };
    let r = d.evaluate_with_fit_range(&exc, 40.0, Some(&fit)).unwrap();
    // Without the fit range only the DC-bias and B_sat-table warnings remain.
    assert_eq!(d.evaluate(&exc, 40.0).unwrap().warnings.len(), 2);
    let l = gapped_ee_l(10.0, 1800.0);
    let (b_dc, delta_b) = (l * i_dc / 1e-3, l * delta_i / 1e-3);
    let w = &r.warnings;
    assert_eq!(w.len(), 4, "{w:?}");
    match w[0] {
        DesignWarning::Loss {
            warning:
                LossWarning::DcBiasNotModelled {
                    b_dc: x,
                    delta_b: y,
                },
        } => assert!(rel(x, b_dc) < 1e-9 && rel(y, delta_b) < 1e-9, "{x} {y}"),
        ref o => panic!("{o:?}"),
    }
    match w[1] {
        DesignWarning::Loss {
            warning:
                LossWarning::OutsideSteinmetzFitRange {
                    quantity: FitQuantity::Frequency,
                    value,
                    ..
                },
        } => assert!(rel(value, f / (2.0 * duty)) < 1e-12, "{value}"),
        ref o => panic!("{o:?}"),
    }
    match w[2] {
        DesignWarning::Loss {
            warning:
                LossWarning::OutsideSteinmetzFitRange {
                    quantity: FitQuantity::FluxDensityPeak,
                    value,
                    ..
                },
        } => assert!(rel(value, 0.5 * delta_b) < 1e-9, "{value}"),
        ref o => panic!("{o:?}"),
    }
    assert_eq!(
        w[3],
        DesignWarning::BsatOutsideTable {
            t: r.t,
            t_min: 25.0,
            t_max: 25.0
        }
    );
    assert!(r.t > 40.0 && r.t < 60.0, "{}", r.t);
}

/// McLyman's model is flagged above ΔT = 100 K. Lower bound of the rise from the copper loss at
/// 20 °C alone (ρ rises with T, the core loss is ≥ 0): I_dc = 35 A, F_R ≡ 1,
/// P ≥ ρ20·N·MLT/A_cu·(I_dc² + ΔI²/12) = 16.1 W → ΔT ≥ 450·(16.1 W/60 cm²)^0.826 ≈ 152 K.
/// I_dc = 2 A: R_dc,20 = 15.8 mΩ, P_cu < 0.1 W even at 140 °C, P_core < 0.01 W → ΔT < 5 K.
#[test]
fn temperature_rise_above_mclyman_range_is_flagged() {
    let d = gapped_ee(12, material(2000.0, 1.5, 1.4, 2.5, 0.4));
    let a_cu = PI * 0.25e-6;
    let exc = |i_dc: f64| Excitation::Triangle {
        f: 100e3,
        i_dc,
        delta_i: 3.0,
        duty: 0.4,
    };
    let rise = |w: &[DesignWarning]| {
        w.iter()
            .any(|w| matches!(w, DesignWarning::TemperatureRiseAboveModelRange { .. }))
    };
    let p20 = COPPER_RHO_20 * 12.0 * 0.06 / a_cu * (35.0 * 35.0 + 9.0 / 12.0);
    let dt_min = 450.0 * (p20 / 60.0).powf(0.826);
    assert!(dt_min > 100.0, "{dt_min}");
    let hot = d.evaluate(&exc(35.0), 40.0).unwrap();
    assert!(hot.delta_t >= dt_min && rise(&hot.warnings), "{hot:?}");
    let cool = d.evaluate(&exc(2.0), 40.0).unwrap();
    assert!(cool.delta_t < 5.0 && !rise(&cool.warnings));
}

/// Runaway is a designer-specific error (review #201 finding 4), not a device index.
#[test]
fn designer_runaway_names_the_magnetic_component() {
    let d = gapped_ee(12, material(2000.0, 1.5, 1.4, 2.5, 0.4));
    let e = d
        .evaluate(
            &Excitation::Sine {
                f: 100e3,
                i_dc: 3000.0,
                i_peak_ac: 1.0,
            },
            25.0,
        )
        .unwrap_err();
    assert!(
        matches!(&e, Error::InvalidParameter(m) if m.contains("thermal runaway")),
        "{e}"
    );
    assert!(!e.to_string().contains("device"), "{e}");
}

// ---------------------------------------------------------------------------------------------
// Acceptance 4: design proposal for a buck inductor against a hand calculation.
// ---------------------------------------------------------------------------------------------

/// Buck 48 V → 12 V, 100 kHz, I_out = 10 A, ΔI = 4 A: D = 0.25,
/// L = (V_in − V_out)·D/(f·ΔI) = 36·0.25/(1e5·4) = 22.5 µH, I_peak = 12 A.
///
/// Core A_e = 100 mm², B_sat = 0.4 T, k = 0.8 → B̂ < 0.32 T:
/// N > L·I_peak/(0.32 T·A_e) = 270e-6/32e-6 = 8.4375 → N_min = 9, B̂(9) = 0.3 T.
/// Fill: N·π·(1.1 mm)²/4 ≤ 0.5·150 mm² holds up to N = 78 > n_max = 30, and the largest gap
/// min(l_e, 2·h_w) = 40 mm leaves L(30) ≈ 2.8 µH < 22.5 µH, so every N = 9 … 30 is a candidate.
///
/// At N = 9: ΔB = L·ΔI/(N·A_e) = 0.1 T; α = 2: k_i = k/(2π·2^0.5·π),
/// P_v = k_i·ΔB^2.5·f²·(1/D + 1/(1 − D)), P_core = P_v·V_e;
/// R_dc = ρ20·N·MLT/A_cu (α_T = 0, F_R ≡ 1), P_cu = R_dc·(I_dc² + ΔI²/12).
#[test]
fn buck_inductor_proposal_matches_hand_calculation() {
    let (v_in, v_out, f, i_out, delta_i) = (48.0, 12.0, 100e3, 10.0, 4.0);
    let duty = v_out / v_in;
    let l_target = (v_in - v_out) * duty / (f * delta_i);
    assert!(rel(l_target, 22.5e-6) < 1e-12);
    let k = 1e-2;
    let mat = material(2000.0, k, 2.0, 2.5, 0.4);
    let winding = round_winding(1, 0.0);
    let exc = Excitation::Triangle {
        f,
        i_dc: i_out,
        delta_i,
        duty,
    };
    let target = DesignTarget {
        l_target,
        k_sat: 0.8,
        fill_limit: 0.5,
        n_max: 30,
        gapped: true,
        t_ambient: 40.0,
    };
    let p = propose_design(
        &ee_core(),
        &mat,
        &winding,
        true,
        Some(unity_table()),
        &exc,
        &target,
    )
    .unwrap();

    // Hand calculation per N.
    let a_cu = PI * 0.25e-6;
    let k_i = k / (2.0 * PI * 2f64.sqrt() * PI);
    let hand = |n: f64| {
        let b_peak = l_target * 12.0 / (n * 1e-4);
        let delta_b = l_target * delta_i / (n * 1e-4);
        let p_core = k_i * delta_b.powf(2.5) * f * f * (1.0 / duty + 1.0 / (1.0 - duty)) * 8e-6;
        let p_cu = COPPER_RHO_20 * n * 0.06 / a_cu * (i_out * i_out + delta_i * delta_i / 12.0);
        (b_peak, p_core, p_cu)
    };

    assert_eq!(p.smallest_turns, Some(9));
    let mut turns: Vec<u32> = p.candidates.iter().map(|c| c.turns).collect();
    turns.sort_unstable();
    assert_eq!(turns, (9..=30).collect::<Vec<_>>());

    let c9 = p.candidates.iter().find(|c| c.turns == 9).unwrap();
    let (b_peak, p_core, p_cu) = hand(9.0);
    assert!(rel(b_peak, 0.3) < 1e-12);
    let r = &c9.result;
    assert!(rel(r.reluctance.l, l_target) < 1e-9, "{}", r.reluctance.l);
    assert!(rel(r.b_peak, b_peak) < 1e-9, "{} vs {b_peak}", r.b_peak);
    assert!(rel(r.p_core, p_core) < 1e-9, "{} vs {p_core}", r.p_core);
    assert!(rel(r.p_winding, p_cu) < 1e-9, "{} vs {p_cu}", r.p_winding);
    // McLyman temperature rise of the total loss, ψ in W/cm².
    let t = 40.0 + 450.0 * ((p_core + p_cu) / 60.0).powf(0.826);
    assert!((r.t - t).abs() < 1e-6, "{} vs {t}", r.t);

    // The solved gap reproduces L_target in the gap formula with McLyman's fringing factor.
    let l_g = c9.l_g;
    let fr = 1.0 + l_g / 1e-4f64.sqrt() * (2.0 * 0.02 / l_g).ln();
    let l = MU0 * 81.0 * 1e-4 / ((0.08 - l_g) / 2000.0 + l_g / fr);
    assert!(rel(l, l_target) < 1e-9, "{l}");

    // Candidates are sorted by total loss; the first one is the hand-calculated optimum.
    let best = (9..=30u32)
        .min_by(|&a, &b| {
            let (_, ca, wa) = hand(f64::from(a));
            let (_, cb, wb) = hand(f64::from(b));
            (ca + wa).total_cmp(&(cb + wb))
        })
        .unwrap();
    assert_eq!(p.candidates[0].turns, best);
    assert!(p
        .candidates
        .windows(2)
        .all(|w| w[0].result.p_total <= w[1].result.p_total));

    // Temperature limit (review #201 finding 1): with t_max halfway between two hand
    // temperatures, exactly the N with T_hand(N) ≤ t_max remain.
    let t_hand = |n: u32| {
        let (_, c, w) = hand(f64::from(n));
        40.0 + 450.0 * ((c + w) / 60.0).powf(0.826)
    };
    let mut temps: Vec<f64> = (9..=30).map(t_hand).collect();
    temps.sort_by(f64::total_cmp);
    let t_max = 0.5 * (temps[10] + temps[11]);
    let limited = propose_design_with_limits(
        &ee_core(),
        &mat,
        &winding,
        true,
        Some(unity_table()),
        &exc,
        &target,
        &DesignLimits {
            t_max: Some(t_max),
            fit_range: None,
        },
    )
    .unwrap();
    let mut got: Vec<u32> = limited.candidates.iter().map(|c| c.turns).collect();
    got.sort_unstable();
    let want: Vec<u32> = (9..=30).filter(|&n| t_hand(n) <= t_max).collect();
    assert_eq!(want.len(), 11);
    assert_eq!(got, want);
    assert!(limited.candidates.iter().all(|c| c.result.t <= t_max));
    assert!(DesignLimits {
        t_max: Some(f64::NAN),
        fit_range: None,
    }
    .validate()
    .is_err());
}

/// Ungapped proposal: the smallest N with μ0·μ_r·N²·A_e/l_e ≥ L_target.
#[test]
fn ungapped_proposal_takes_smallest_n_reaching_l_target() {
    let core = CoreGeometry::toroid(27e-3, 14e-3, 11e-3).unwrap();
    // Powder-like material: μ_r = 60, B_sat = 1 T.
    let mat = material(60.0, 50.0, 1.1, 2.1, 1.0);
    let l_target = 50e-6;
    let n_min = (l_target * core.l_e / (MU0 * 60.0 * core.a_e))
        .sqrt()
        .ceil() as u32;
    let target = DesignTarget {
        l_target,
        k_sat: 0.8,
        fill_limit: 0.6,
        n_max: 80,
        gapped: false,
        t_ambient: 25.0,
    };
    let winding = WindingDesign {
        conductor: Conductor::Round {
            d: 0.5e-3,
            d_outer: 0.56e-3,
        },
        ..round_winding(1, COPPER_TC)
    };
    let exc = Excitation::Triangle {
        f: 50e3,
        i_dc: 2.0,
        delta_i: 0.5,
        duty: 0.5,
    };
    let p = propose_design(&core, &mat, &winding, false, None, &exc, &target).unwrap();
    assert_eq!(p.smallest_turns, Some(n_min));
    let c = p.candidates.iter().find(|c| c.turns == n_min).unwrap();
    assert_eq!(c.l_g, 0.0);
    let nf = f64::from(n_min);
    assert!(
        rel(
            c.result.reluctance.l,
            MU0 * 60.0 * nf * nf * core.a_e / core.l_e
        ) < 1e-9
    );
}
