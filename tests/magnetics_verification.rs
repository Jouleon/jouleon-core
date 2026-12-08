//! Verification of the magnetics loss models (P5-CORE-01) against independent closed forms.
//!
//! Rows of docs/agents/verification/physics-validation.md: `losses/steinmetz-ige-sine`,
//! `losses/dowell-foil`, `losses/copper-tc`. Expected values are written out here from the
//! literature formulas (Steinmetz; Venkatachalam et al. 2002 iGSE; Dowell 1966; IEC 60028
//! copper; Parseval for the triangle ripple), never taken from the code under test.

use std::f64::consts::PI;

use jouleon_core::losses::{
    dowell_factor, AcFactorTable, AcResistanceFactor, CurrentSpectrum, DowellWinding,
    InductorParams, SteinmetzParams, WindingResistance, COPPER_RHO_20, COPPER_TC,
};
use jouleon_core::topology::BuckOperatingPoint;

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

fn sp(k: f64, alpha: f64, beta: f64) -> SteinmetzParams {
    SteinmetzParams { k, alpha, beta }
}

/// iGSE with sinusoidal B equals the original Steinmetz equation k·f^α·B̂^β
/// (Venkatachalam 2002, sec. III).
#[test]
fn igse_sine_equals_steinmetz() {
    for (k, a, b) in [
        (3.0, 1.0, 2.0),
        (12.5, 1.37, 2.61),
        (0.8, 1.8, 2.9),
        (40.0, 2.0, 3.0),
    ] {
        let s = sp(k, a, b);
        for (f, bp) in [(1e3, 0.3), (100e3, 0.05), (1e6, 0.01)] {
            let expected = k * f64::powf(f, a) * f64::powf(bp, b);
            let got = s.p_v_sine(f, bp).unwrap();
            assert!(
                rel(got, expected) < 1e-9,
                "{a} {b} {f}: {got} vs {expected}"
            );
        }
    }
}

/// The piecewise-linear iGSE of a fine polygon through B̂·sin(2πft) converges to Steinmetz.
/// Tolerance 1e-6: the chord slopes are cos(θ_mid)·sinc(h/2), so the polygon itself differs
/// from the sine by about α·h²/24 ≈ 1e-8 for h = 2π/20000 (plus the midpoint error of |cos|^α
/// near its zeros, O(h^(α+1))).
#[test]
fn igse_fine_polygon_of_sine_converges_to_steinmetz() {
    let (k, a, b) = (7.0, 1.45, 2.7);
    let (f, bp) = (50e3, 0.1);
    let n = 20_000; // multiple of 4: the peaks are vertices, so ΔB = 2B̂ exactly.
    let period = 1.0 / f;
    let t: Vec<f64> = (0..n).map(|j| j as f64 * period / n as f64).collect();
    let bb: Vec<f64> = (0..n)
        .map(|j| bp * (2.0 * PI * j as f64 / n as f64).sin())
        .collect();
    let got = sp(k, a, b).p_v_piecewise_linear(period, &t, &bb).unwrap();
    let expected = k * f64::powf(f, a) * f64::powf(bp, b);
    assert!(rel(got, expected) < 1e-6, "{got} vs {expected}");
}

/// Triangular B with rise time D·T: closed-form iGSE
/// P_v = k_i·ΔB^β·f^α·(D^(1−α) + (1−D)^(1−α)), with k_i from Venkatachalam 2002 eq. (12)
/// and the elementary integrals ∫₀^{2π}|cos θ|^α dθ = 4 (α = 1), π (α = 2), 8/3 (α = 3).
#[test]
fn igse_triangle_matches_closed_form() {
    let (k, beta, f, db): (f64, f64, f64, f64) = (9.0, 2.6, 80e3, 0.15);
    for (alpha, cos_int) in [(1.0, 4.0), (2.0, PI), (3.0, 8.0 / 3.0)] {
        let k_i = k / ((2.0 * PI).powf(alpha - 1.0) * 2f64.powf(beta - alpha) * cos_int);
        for d in [0.1, 0.5, 0.73] {
            let period = 1.0 / f;
            let expected = k_i
                * db.powf(beta)
                * f.powf(alpha)
                * (f64::powf(d, 1.0 - alpha) + f64::powf(1.0 - d, 1.0 - alpha));
            let s = sp(k, alpha, beta);
            assert!(rel(s.k_i().unwrap(), k_i) < 1e-12);
            let got = s
                .p_v_piecewise_linear(period, &[0.0, d * period], &[-db / 2.0, db / 2.0])
                .unwrap();
            assert!(
                rel(got, expected) < 1e-12,
                "{alpha} {d}: {got} vs {expected}"
            );
        }
    }
    // Non-integer α: the ratio to D = 1/2 does not depend on k_i.
    let s = sp(k, 1.33, beta);
    let tri = |d: f64| {
        s.p_v_piecewise_linear(1.0 / f, &[0.0, d / f], &[0.0, db])
            .unwrap()
    };
    let g = |d: f64| f64::powf(d, 1.0 - 1.33) + f64::powf(1.0 - d, 1.0 - 1.33);
    assert!(rel(tri(0.2) / tri(0.5), g(0.2) / g(0.5)) < 1e-12);
}

/// Direct Dowell 1966 formula, written out independently of the implementation.
fn dowell_direct(m: f64, d: f64) -> f64 {
    let phi1 = d * ((2.0 * d).sinh() + (2.0 * d).sin()) / ((2.0 * d).cosh() - (2.0 * d).cos());
    let phi2 = d * (d.sinh() - d.sin()) / (d.cosh() + d.cos());
    phi1 + 2.0 / 3.0 * (m * m - 1.0) * phi2
}

#[test]
fn dowell_matches_phi1_phi2_formula() {
    for m in [1u32, 2, 5, 10] {
        for d in [0.3, 0.8, 1.0, 1.5, 2.0, 5.0, 12.0, 20.5, 25.0, 39.0] {
            let got = dowell_factor(m, d).unwrap();
            let expected = dowell_direct(f64::from(m), d);
            assert!(
                rel(got, expected) < 1e-12,
                "m={m} Δ={d}: {got} vs {expected}"
            );
        }
        // Low-frequency limit F_R → 1 (rel 1e-6 at Δ = 1e-3).
        assert!(rel(dowell_factor(m, 1e-3).unwrap(), 1.0) < 1e-6);
        // High-frequency asymptote φ1, φ2 → Δ: F_R → Δ·(2m² + 1)/3.
        let mf = f64::from(m);
        let d = 30.0;
        assert!(
            rel(
                dowell_factor(m, d).unwrap(),
                d * (2.0 * mf * mf + 1.0) / 3.0
            ) < 1e-12
        );
    }
}

/// Skin depth δ = √(ρ/(π·f·μ0)); copper at 100 kHz, 20 °C is about 0.21 mm.
#[test]
fn dowell_delta_uses_skin_depth() {
    let w = DowellWinding {
        layers: 3,
        thickness: 0.2e-3,
        porosity: 1.0,
        rho_20: COPPER_RHO_20,
    };
    let mu0 = 4e-7 * PI;
    let delta_skin = (COPPER_RHO_20 / (PI * 100e3 * mu0)).sqrt();
    assert!(rel(delta_skin, 0.209e-3) < 5e-3);
    assert!(rel(w.delta(100e3, COPPER_RHO_20), 0.2e-3 / delta_skin) < 1e-9);
}

/// Copper: ρ(T) = ρ20·(1 + 0.00393·(T − 20 °C)) (IEC 60028).
#[test]
fn copper_temperature_coefficient() {
    let w = WindingResistance {
        r_dc_20: 0.010,
        alpha_t: COPPER_TC,
        ac_factor: AcResistanceFactor::None,
    };
    assert!(rel(w.r_dc(20.0).unwrap(), 0.010) < 1e-15);
    // 1 + 0.00393·80 = 1.3144
    assert!(rel(w.r_dc(100.0).unwrap(), 0.013144) < 1e-12);
    // 1 − 0.00393·60 = 0.7642
    assert!(rel(w.r_dc(-40.0).unwrap(), 0.007642) < 1e-12);
}

/// Triangle ripple Fourier series: I_dc² + Σ_{k≤N} I_k,rms² equals the closed-form RMS²
/// I_dc² + ΔI²/12 within the stated remainder bound (and from below).
#[test]
fn triangle_fourier_series_parseval() {
    for (v_out, i_ripple) in [(2.4, 3.0), (12.0, 4.0), (24.0, 6.0), (43.2, 1.5)] {
        let op = BuckOperatingPoint {
            v_in: 48.0,
            v_out,
            i_out: 15.0,
            i_ripple,
            f_sw: 100e3,
        };
        for n in [1usize, 5, 50, 500] {
            let s = op.inductor_current_spectrum(n).unwrap();
            let partial = s.i_dc * s.i_dc + s.i_rms.iter().map(|i| i * i).sum::<f64>();
            let closed = 15.0f64.powi(2) + i_ripple * i_ripple / 12.0;
            let bound = op.inductor_ripple_remainder_bound(n).unwrap();
            let gap = closed - partial;
            assert!(gap > -1e-12 * closed, "partial sum above closed form");
            assert!(gap <= bound * (1.0 + 1e-9) + 1e-12 * closed, "{v_out} {n}");
            assert!(s.tail_rms_sq <= bound * (1.0 + 1e-9) + 1e-12 * closed);
        }
    }
}

fn inductor(ac_factor: AcResistanceFactor, alpha: f64) -> InductorParams {
    InductorParams {
        core: sp(4.0, alpha, 2.5),
        v_e: 3e-6,
        a_e: 40e-6,
        turns: 8,
        winding: WindingResistance {
            r_dc_20: 4e-3,
            alpha_t: COPPER_TC,
            ac_factor,
        },
        steinmetz_t: None,
    }
}

/// With F_R ≡ 1 the harmonic copper loss is I_rms²·R_dc(T) (rel 1e-9).
#[test]
fn winding_loss_without_ac_factor_is_i_rms_squared_r_dc() {
    let op = BuckOperatingPoint {
        v_in: 48.0,
        v_out: 12.0,
        i_out: 20.0,
        i_ripple: 6.0,
        f_sw: 200e3,
    };
    let ind = inductor(AcResistanceFactor::None, 1.5);
    let t = 85.0;
    let r_dc = 4e-3 * (1.0 + 0.00393 * (t - 20.0));
    let expected = (20.0f64.powi(2) + 36.0 / 12.0) * r_dc;
    let l = op.inductor_losses(&ind, t).unwrap();
    assert!(
        rel(l.p_winding, expected) < 1e-9,
        "{} vs {expected}",
        l.p_winding
    );

    // Same for a generic spectrum: two harmonics.
    let s = CurrentSpectrum {
        f_0: 1e3,
        i_dc: 2.0,
        i_rms: vec![3.0, 0.5],
        tail_rms_sq: 0.0,
    };
    let w = ind.winding.loss(&s, 20.0).unwrap();
    assert!(rel(w.p, (4.0 + 9.0 + 0.25) * 4e-3) < 1e-12);
}

/// Harmonics are weighted by F_R(k·f_0): constant table value 2 doubles the AC part.
#[test]
fn winding_loss_weights_harmonics_with_f_r() {
    let ind = inductor(
        AcResistanceFactor::Table(AcFactorTable {
            frequencies: vec![1e3, 1e9],
            factors: vec![2.0, 2.0],
        }),
        1.5,
    );
    let s = CurrentSpectrum {
        f_0: 10e3,
        i_dc: 5.0,
        i_rms: vec![1.0, 2.0],
        tail_rms_sq: 0.0,
    };
    let w = ind.winding.loss(&s, 20.0).unwrap();
    assert!(rel(w.p, 4e-3 * (25.0 + 2.0 * (1.0 + 4.0))) < 1e-12);
    assert!(!w.extrapolated);
}

/// Buck core loss: triangular flux ΔB = (V_in − V_out)·D/(f·N·A_e) with the closed-form iGSE
/// at α = 2 (∫|cos|² = π).
#[test]
fn buck_core_loss_closed_form() {
    let op = BuckOperatingPoint {
        v_in: 48.0,
        v_out: 12.0,
        i_out: 20.0,
        i_ripple: 6.0,
        f_sw: 200e3,
    };
    let ind = inductor(AcResistanceFactor::None, 2.0);
    let (k, alpha, beta, d, f): (f64, f64, f64, f64, f64) = (4.0, 2.0, 2.5, 0.25, 200e3);
    let db = 36.0 * d / (f * 8.0 * 40e-6);
    let k_i = k / ((2.0 * PI).powf(alpha - 1.0) * 2f64.powf(beta - alpha) * PI);
    let p_v = k_i * db.powf(beta) * f.powf(alpha) * (d.powf(-1.0) + (1.0 - d).powf(-1.0));
    let l = op.inductor_losses(&ind, 25.0).unwrap();
    assert!(
        rel(l.p_core, p_v * 3e-6) < 1e-12,
        "{} vs {}",
        l.p_core,
        p_v * 3e-6
    );
}

/// Inductor temperature fixed point with the copper TC, F_R ≡ 1: P_w(T) = A·(1 + α_T·(T − 20 °C))
/// with A = (I_out² + ΔI²/12)·R_dc,20 is affine in T, so T_L = T_ref + R_th·(P_core + P_w(T_L))
/// has the closed form T_L = (T_ref + R_th·(P_core + A·(1 − 20·α_T))) / (1 − R_th·A·α_T).
/// P_core from the closed-form triangle iGSE at α = 2 (as `buck_core_loss_closed_form`).
/// Tolerance abs 1e-5 K: the iteration stops at an increment below 1e-6 K and contracts with
/// q = R_th·A·α_T ≈ 0.063, so the remaining error is ≤ 1e-6·q/(1 − q) K, plus rounding.
#[test]
fn inductor_temperature_fixed_point_closed_form() {
    let op = BuckOperatingPoint {
        v_in: 48.0,
        v_out: 12.0,
        i_out: 20.0,
        i_ripple: 6.0,
        f_sw: 200e3,
    };
    // V_e = 3 mm³ keeps P_core ≈ 0.7 W (the shared helper's 3 cm³ would give 677 W).
    let ind = InductorParams {
        v_e: 3e-9,
        ..inductor(AcResistanceFactor::None, 2.0)
    };
    let (k, beta, d, f): (f64, f64, f64, f64) = (4.0, 2.5, 0.25, 200e3);
    let db = 36.0 * d / (f * 8.0 * 40e-6);
    let k_i = k / (2.0 * PI * 2f64.powf(beta - 2.0) * PI);
    let p_core = k_i * db.powf(beta) * f * f * (1.0 / d + 1.0 / (1.0 - d)) * 3e-9;
    let a = (400.0 + 36.0 / 12.0) * 4e-3;
    let (r_th, t_ref) = (10.0, 45.0);
    let t_l =
        (t_ref + r_th * (p_core + a * (1.0 - 20.0 * COPPER_TC))) / (1.0 - r_th * a * COPPER_TC);
    let r = op.inductor_losses_coupled(&ind, r_th, t_ref).unwrap();
    assert!((r.t_winding - t_l).abs() < 1e-5, "{} vs {t_l}", r.t_winding);
    let p_w = a * (1.0 + COPPER_TC * (t_l - 20.0));
    assert!(
        rel(r.losses.p_winding, p_w) < 1e-6,
        "{} vs {p_w}",
        r.losses.p_winding
    );
    assert!(rel(r.losses.p_core, p_core) < 1e-12);
}
