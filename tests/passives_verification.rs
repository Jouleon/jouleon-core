//! Verification of the inductances and capacitances computed from model parameters
//! (jouleon-core #4): `jouleon_core::passives` and the ripple-target methods of the topology
//! operating points (`jouleon_core::topology::filter`).
//!
//! Every expected value is independent of the code under test: an exact closed form of a
//! different derivation (toroid by Ampère's law, Rosa's formula against the GMD method, the
//! TEM identity L'·C' = μ·ε), a literature value (Pozar's microstrip design example, the CLL
//! tank of Hillers et al. 2012), a hand calculation written out in the comment, or a brute
//! force integration of the waveform.

mod common;

use std::f64::consts::PI;

use common::assert_close;
use jouleon_core::losses::{AirGap, CoreGeometry, PermeabilityBias};
use jouleon_core::passives::{
    coax_capacitance, coax_inductance, esr_from_dissipation_factor, fha_ac_resistance,
    inductance_from_al, magnetizing_inductance, round_wire_inductance, turns_from_al,
    wire_pair_inductance, CapacitanceInput, CapacitanceModel, CllcTank, CurrentDistribution,
    DcBiasDerating, InductanceInput, InductanceModel, LlcTank, MagneticPath, Microstrip,
    PlateCapacitor, SeriesTank, ValueSource, EPSILON_0, SPEED_OF_LIGHT,
};
use jouleon_core::topology::{
    BidirectionalCllOperatingPoint, BoostOperatingPoint, BuckOperatingPoint, CllcOperatingPoint,
    FlybackMode, FlybackOperatingPoint, FullBridgeOperatingPoint, PowerDirection,
    PushPullOperatingPoint,
};

/// μ0 in H/m, CODATA 2018 (the value of the core).
const MU_0: f64 = 1.256_637_062_12e-6;

/// Peak-to-peak charge in C of `i(t) − mean` over one period `t` by a cumulative midpoint sum
/// with `steps` samples: a brute-force integration, independent of the exact extremum search
/// of the code under test.
fn brute_force_charge(t: f64, steps: usize, i: impl Fn(f64) -> f64) -> f64 {
    let dt = t / steps as f64;
    let samples: Vec<f64> = (0..steps).map(|k| i((k as f64 + 0.5) * dt)).collect();
    let mean = samples.iter().sum::<f64>() / steps as f64;
    let (mut q, mut lo, mut hi) = (0.0_f64, 0.0_f64, 0.0_f64);
    for x in samples {
        q += (x - mean) * dt;
        lo = lo.min(q);
        hi = hi.max(q);
    }
    hi - lo
}

/// Linear interpolation through the corner points (t ascending) at `t`.
fn piecewise(points: &[(f64, f64)], t: f64) -> f64 {
    for w in points.windows(2) {
        if t >= w[0].0 && t <= w[1].0 && w[1].0 > w[0].0 {
            return w[0].1 + (w[1].1 - w[0].1) * (t - w[0].0) / (w[1].0 - w[0].0);
        }
    }
    points[points.len() - 1].1
}

// ---------------------------------------------------------------------------------------
// Part 1 and 2: inductor and transformer from core data
// ---------------------------------------------------------------------------------------

/// Ungapped toroid of rectangular cross-section, linear core: Ampère's law on a circle of
/// radius r gives H = N·i/(2π·r), the flux through the section h·dr integrates to
/// L = μ0·μ_r·N²·h·ln(r2/r1)/(2π) (Erickson & Maksimović, 3rd ed., ch. "Basic Magnetics
/// Theory"; independent of the IEC 60205 effective parameters the path is built from).
#[test]
fn toroid_matches_amperes_law() {
    let (d_o, d_i, h) = (27e-3, 14e-3, 11e-3);
    let core = CoreGeometry::toroid(d_o, d_i, h).unwrap();
    let gap = AirGap {
        l_g: 0.0,
        fringing: false,
    };
    let path = MagneticPath::from_core(&core, 2300.0, &gap);
    // ln(13.5/7) = 0.656 779 536 389 070 5 (by hand).
    let want = MU_0 * 2300.0 * 20.0_f64.powi(2) * h * 0.656_779_536_389_070_5 / (2.0 * PI);
    assert_close(path.inductance(20).unwrap(), want, 1e-12, 0.0);
    // The transformer magnetizing inductance is the same model with the primary turns.
    assert_close(magnetizing_inductance(&path, 20).unwrap(), want, 1e-12, 0.0);
}

/// Gapped core without fringing, hand calculation: A_e = 100 mm², l_e = 100 mm, μ_r = 2000,
/// l_g = 1 mm, N = 30: R = 0.099/(μ0·2000·1e-4) + 0.001/(μ0·1e-4) = 8.3517e6 1/H,
/// L = 900/R = 107.763 064 µH; and the limit μ_r → ∞, L = μ0·N²·A_e/l_g.
#[test]
fn gapped_core_hand_values_and_high_permeability_limit() {
    let p = MagneticPath {
        a_e: 100e-6,
        l_e: 0.1,
        mu_r: 2000.0,
        l_g: 1e-3,
        fringing_window: None,
    };
    assert_close(p.inductance(30).unwrap(), 107.763_063_926e-6, 1e-10, 0.0);
    assert_close(
        p.inductance_factor().unwrap(),
        107.763_063_926e-6 / 900.0,
        1e-10,
        0.0,
    );
    let ideal = MagneticPath { mu_r: 1e12, ..p };
    assert_close(
        ideal.inductance(30).unwrap(),
        MU_0 * 900.0 * 100e-6 / 1e-3,
        1e-9,
        0.0,
    );
}

/// Fringing widens the gap cross-section (F > 1), so the inductance rises; the gap for a
/// target L grows accordingly. Gap inverse without fringing against the linear closed form
/// l_g = (N²/L − l_e/(μ0·μ_r·A_e))·μ0·A_e/(1 − 1/μ_r), written out here.
#[test]
fn gap_for_target_inductance() {
    let p = MagneticPath {
        a_e: 100e-6,
        l_e: 0.1,
        mu_r: 2000.0,
        l_g: 0.0,
        fringing_window: None,
    };
    let (n, l) = (30, 150e-6);
    let want = (900.0 / l - 0.1 / (MU_0 * 2000.0 * 100e-6)) * MU_0 * 100e-6 / (1.0 - 1.0 / 2000.0);
    assert_close(p.gap_for_inductance(n, l).unwrap(), want, 1e-12, 0.0);
    let fr = MagneticPath {
        fringing_window: Some(20e-3),
        ..p
    };
    let l_g = fr.gap_for_inductance(n, l).unwrap();
    assert!(l_g > want, "fringing needs a larger gap: {l_g} ≤ {want}");
    let f = MagneticPath { l_g, ..fr }.fringing_factor().unwrap();
    // McLyman: F = 1 + l_g/√A_e·ln(2G/l_g), written out.
    assert_close(f, 1.0 + l_g / 0.01 * (0.04 / l_g).ln(), 1e-12, 0.0);
    assert_close(
        MagneticPath { l_g, ..fr }.inductance(n).unwrap(),
        l,
        1e-9,
        0.0,
    );
}

/// A_L route, hand values: A_L = 250 nH, N = 20 → L = 100 µH; L = 101 µH needs
/// √(101e-6/250e-9) = 20.0998 → 21 turns.
#[test]
fn inductance_factor_route() {
    assert_close(inductance_from_al(250e-9, 20).unwrap(), 100e-6, 1e-15, 0.0);
    let t = turns_from_al(250e-9, 101e-6).unwrap();
    assert_eq!(t.turns, 21);
    assert_close(t.exact, 20.099_751_242_241_78, 1e-12, 0.0);
    assert_close(t.inductance, 250e-9 * 441.0, 1e-15, 0.0);
    let p = MagneticPath {
        a_e: 100e-6,
        l_e: 0.1,
        mu_r: 2000.0,
        l_g: 1e-3,
        fringing_window: None,
    };
    let t = p.turns_for_inductance(200e-6).unwrap();
    // N = √(L·R) = √(200e-6·900/107.763064e-6) = 40.870 → 41.
    assert_eq!(t.turns, 41);
    assert_close(
        t.exact,
        (200e-6 * 900.0 / 107.763_063_926e-6_f64).sqrt(),
        1e-9,
        0.0,
    );
}

/// Current dependence without gap, roll-off exponent 2: H = N·i/l_e explicitly,
/// B = μ0·μ_r·h_half·atan(H/h_half), L_sec = N·A_e·B/i, L_Δ = N²·A_e·μ0·μ_r/(l_e·(1 +
/// (H/h_half)²)); at H = h_half μ drops to half.
#[test]
fn rolloff_inductance_closed_form() {
    let p = MagneticPath {
        a_e: 50e-6,
        l_e: 60e-3,
        mu_r: 100.0,
        l_g: 0.0,
        fringing_window: None,
    };
    let bias = PermeabilityBias::Rolloff {
        h_half: 4000.0,
        exponent: 2.0,
    };
    let (n, i) = (40_u32, 6.0);
    let h = 40.0 * i / 60e-3; // 4000 A/m = h_half
    let b = MU_0 * 100.0 * 4000.0 * (h / 4000.0_f64).atan();
    let r = p.inductance_at_current(n, &bias, i).unwrap();
    assert_close(r.h, h, 1e-9, 0.0);
    assert_close(r.mu_ratio, 0.5, 1e-9, 0.0);
    assert_close(r.l_secant, 40.0 * 50e-6 * b / i, 1e-9, 0.0);
    assert_close(
        r.l_incremental,
        1600.0 * 50e-6 * MU_0 * 100.0 / (60e-3 * 2.0),
        1e-9,
        0.0,
    );
    // Zero current: the linear inductance.
    let r0 = p.inductance_at_current(n, &bias, 0.0).unwrap();
    assert_close(r0.l_secant, p.inductance(n).unwrap(), 1e-12, 0.0);
    // Odd in i.
    let rn = p.inductance_at_current(n, &bias, -i).unwrap();
    assert_close(rn.l_secant, r.l_secant, 1e-12, 0.0);
    assert!(rn.b < 0.0 && rn.h < 0.0);
}

/// Current dependence with gap and fringing: pick the core field H, compute the current from
/// Ampère's law with the gap by hand, i = (H·(l_e − l_g) + B(H)·l_g/(μ0·F))/N, and check that
/// the solver returns H; L_Δ against a central difference of the flux linkage N·A_e·B(i).
#[test]
fn rolloff_inductance_with_gap_and_fringing() {
    let p = MagneticPath {
        a_e: 100e-6,
        l_e: 0.1,
        mu_r: 2000.0,
        l_g: 1e-3,
        fringing_window: Some(20e-3),
    };
    let bias = PermeabilityBias::Rolloff {
        h_half: 300.0,
        exponent: 2.0,
    };
    // McLyman: F = 1 + (1e-3/0.01)·ln(40e-3/1e-3) = 1 + 0.1·ln 40.
    let f = 1.0 + 0.1 * 40.0_f64.ln();
    for h in [50.0, 300.0, 1500.0] {
        let b = MU_0 * 2000.0 * 300.0 * (h / 300.0_f64).atan();
        let i = (h * 0.099 + b * 1e-3 / (MU_0 * f)) / 30.0;
        let r = p.inductance_at_current(30, &bias, i).unwrap();
        assert_close(r.h, h, 1e-9, 0.0);
        assert_close(r.b, b, 1e-9, 0.0);
        assert_close(r.l_secant, 30.0 * 100e-6 * b / i, 1e-9, 0.0);
        let mu = MU_0 * 2000.0 / (1.0 + (h / 300.0).powi(2));
        let l_inc = 900.0 * 100e-6 * mu / (0.099 + 1e-3 * mu / (MU_0 * f));
        assert_close(r.l_incremental, l_inc, 1e-9, 0.0);
        let di = 1e-4 * i;
        let psi = |x: f64| 30.0 * 100e-6 * p.inductance_at_current(30, &bias, x).unwrap().b;
        assert_close((psi(i + di) - psi(i - di)) / (2.0 * di), l_inc, 1e-6, 0.0);
    }
}

// ---------------------------------------------------------------------------------------
// Part 3: converter topologies
// ---------------------------------------------------------------------------------------

/// Buck: C = ΔI/(8·f·ΔV); 4 A, 200 kHz, 10 mV → 250 µF (by hand).
#[test]
fn buck_output_capacitance() {
    let op = BuckOperatingPoint {
        v_in: 48.0,
        v_out: 12.0,
        i_out: 20.0,
        i_ripple: 4.0,
        f_sw: 200e3,
    };
    assert_close(op.output_capacitance(0.01).unwrap(), 250e-6, 1e-12, 0.0);
    assert_close(op.output_voltage_ripple(250e-6).unwrap(), 0.01, 1e-12, 0.0);
    // No ripple: no capacitor current, an error for any operating point (not a round-off
    // capacitance of 1e-18 F).
    for (v_in, v_out, i_out, f_sw) in [
        (78.81, 54.11, 27.84, 192.46e3),
        (48.0, 12.0, 20.0, 200e3),
        (13.7, 3.3, 0.37, 1.13e6),
    ] {
        let flat = BuckOperatingPoint {
            v_in,
            v_out,
            i_out,
            i_ripple: 0.0,
            f_sw,
        };
        assert!(flat.output_capacitance(0.01).is_err());
    }
}

/// Buck from an inductance input: a given L wins over the core model; the core model alone
/// gives its L (A_L = 1 µH, N = 10 → 100 µH by hand) and ΔI = (V_in − V_out)·D/(L·f).
#[test]
fn buck_accepts_value_or_model() {
    let model = InductanceModel::InductanceFactor {
        a_l: 1e-6,
        turns: 10,
    };
    let (op, r) = BuckOperatingPoint::from_ripple_or_inductance_input(
        48.0,
        12.0,
        20.0,
        200e3,
        None,
        &InductanceInput::from_model(model.clone()),
    )
    .unwrap();
    let r = r.unwrap();
    assert_eq!(r.source, ValueSource::Computed);
    assert_close(r.value, 100e-6, 1e-15, 0.0);
    // ΔI = 36 V · 0.25 / (100 µH · 200 kHz) = 0.45 A.
    assert_close(op.i_ripple, 0.45, 1e-12, 0.0);
    let both = InductanceInput {
        value: Some(50e-6),
        model: Some(model),
    };
    let (op, r) =
        BuckOperatingPoint::from_ripple_or_inductance_input(48.0, 12.0, 20.0, 200e3, None, &both)
            .unwrap();
    assert_eq!(r.unwrap().source, ValueSource::Given);
    assert_close(op.i_ripple, 0.9, 1e-12, 0.0);
    // Empty input: the ripple alone.
    let (op, r) = BuckOperatingPoint::from_ripple_or_inductance_input(
        48.0,
        12.0,
        20.0,
        200e3,
        Some(4.0),
        &InductanceInput::default(),
    )
    .unwrap();
    assert!(r.is_none());
    assert_eq!(op.i_ripple, 4.0);
    // Boost, same rules: L = 100 µH, ΔI = V_in·D/(L·f) = 24·0.5/(1e-4·1e5) = 1.2 A.
    let (op, r) = BoostOperatingPoint::from_ripple_or_inductance_input(
        24.0,
        48.0,
        5.0,
        100e3,
        None,
        &InductanceInput::from_value(100e-6),
    )
    .unwrap();
    assert_eq!(r.unwrap().source, ValueSource::Given);
    assert_close(op.i_ripple, 1.2, 1e-12, 0.0);
}

/// Boost CCM with the valley above I_out: C = I_out·D/(f·ΔV); 24 → 48 V (D = 0.5), 5 A,
/// 100 kHz, 0.1 V → 250 µF. Boost DCM (diode): the rectifier triangle I_pk → 0 over D_2·T
/// charges the capacitor by the area above I_out, ΔQ = (I_pk − I_out)²·D_2·T/(2·I_pk).
#[test]
fn boost_output_capacitance() {
    let op = BoostOperatingPoint {
        v_in: 24.0,
        v_out: 48.0,
        i_out: 5.0,
        i_ripple: 1.0,
        f_sw: 100e3,
    };
    assert_close(
        op.output_capacitance(false, 0.1).unwrap(),
        250e-6,
        1e-12,
        0.0,
    );
    // DCM: I_L = 0.4 A, ΔI = 4 A → I_pk = √(2·0.4·4) = 1.788 854 A, D_2 = √(0.2)·0.5,
    // I_out = 0.2 A.
    let dcm = BoostOperatingPoint {
        i_out: 0.2,
        i_ripple: 4.0,
        ..op
    };
    let i_pk = (2.0_f64 * 0.4 * 4.0).sqrt();
    let d2 = 0.2_f64.sqrt() * 0.5;
    let dq = (i_pk - 0.2).powi(2) * d2 * 1e-5 / (2.0 * i_pk);
    assert_close(
        dcm.output_capacitance(false, 0.1).unwrap(),
        dq / 0.1,
        1e-12,
        0.0,
    );
    assert_close(
        dcm.output_voltage_ripple(false, dq / 0.1).unwrap(),
        0.1,
        1e-12,
        0.0,
    );
}

/// Push-pull: the output filter sees 2·f_sw, C = ΔI/(16·f·ΔV): 2 A, 100 kHz, 10 mV →
/// 125 µF; L_o → ΔI round trip with `output_inductance`.
#[test]
fn push_pull_output_filter() {
    let op = PushPullOperatingPoint {
        v_in: 48.0,
        v_out: 12.0,
        i_out: 10.0,
        n: 2.0,
        i_ripple: 2.0,
        f_sw: 100e3,
    };
    assert_close(op.output_capacitance(0.01).unwrap(), 125e-6, 1e-12, 0.0);
    // L_o = (24 − 12)·0.25/(2·1e5) = 15 µH (by hand).
    assert_close(op.output_inductance().unwrap(), 15e-6, 1e-12, 0.0);
    let with = op.with_output_inductance(15e-6).unwrap();
    assert_close(with.i_ripple, 2.0, 1e-12, 0.0);
    // Too small an inductance: DCM, rejected.
    assert!(op.with_output_inductance(1e-6).is_err());
}

/// Full bridge without leakage: buck at 2·f_sw. V_in 400 V, n = 10, V_out 30 V (D_eff =
/// 0.75), 100 kHz, T_h = 5 µs; L_o = 10 µH → ΔI = 30·0.25·5e-6/1e-5 = 3.75 A;
/// C = ΔI/(16·f·ΔV) for 50 mV = 46.875 µF.
#[test]
fn full_bridge_output_filter_without_leakage() {
    let op = FullBridgeOperatingPoint {
        v_in: 400.0,
        v_out: 30.0,
        i_out: 20.0,
        n: 10.0,
        l_lk: 0.0,
        i_ripple: 0.0,
        f_sw: 100e3,
        c_oss: 0.0,
    };
    let with = op.with_output_inductance(10e-6).unwrap();
    assert_close(with.i_ripple, 3.75, 1e-12, 0.0);
    assert_close(
        with.output_capacitance(0.05).unwrap(),
        46.875e-6,
        1e-12,
        0.0,
    );
}

/// Full bridge with leakage: the three-segment inductor current. L_o round trip through the
/// exact model, and ΔQ against a brute-force integration of the same corner points.
#[test]
fn full_bridge_output_filter_with_leakage() {
    let op = FullBridgeOperatingPoint {
        v_in: 400.0,
        v_out: 30.0,
        i_out: 20.0,
        n: 10.0,
        l_lk: 20e-6,
        i_ripple: 0.0,
        f_sw: 100e3,
        c_oss: 0.0,
    };
    let with = op.with_output_inductance(10e-6).unwrap();
    let w = with.waveforms().unwrap();
    assert_close(w.l_out.unwrap(), 10e-6, 1e-9, 0.0);
    let t_h = 5e-6;
    let t_c = w.t_commutation;
    let points = [
        (0.0, w.i_commutation),
        (t_c, w.i_valley),
        (t_c + w.duty_eff * t_h, w.i_peak),
        (t_h, w.i_commutation),
    ];
    let dq = brute_force_charge(t_h, 200_000, |t| piecewise(&points, t));
    assert_close(with.output_capacitance(0.05).unwrap(), dq / 0.05, 1e-6, 0.0);
    // L_o too small for CCM at this load.
    assert!(op.with_output_inductance(1e-7).is_err());
    // Large leakage (ΔD = 4·L_lk·f·I/(n·V_in) = 0.12): the model has no solution at
    // ΔI = 2·I_out, but a normal L_o still maps to its ripple.
    let big = FullBridgeOperatingPoint { l_lk: 60e-6, ..op };
    for l_o in [1e-6, 10e-6, 1e-3] {
        let w = big
            .with_output_inductance(l_o)
            .unwrap()
            .waveforms()
            .unwrap();
        assert_close(w.l_out.unwrap(), l_o, 1e-9, 0.0);
    }
    assert!(big.with_output_inductance(1e-8).is_err());
}

fn flyback(i_out: f64, l_m: f64, l_lk: f64) -> FlybackOperatingPoint {
    FlybackOperatingPoint {
        v_in: 48.0,
        v_out: 12.0,
        i_out,
        n: 2.0,
        l_m,
        l_lk,
        v_clamp: 60.0,
        f_sw: 100e3,
        c_oss: 0.0,
    }
}

/// Flyback without leakage: V_r = 24 V, D = 24/72 = 1/3, T = 10 µs; ΔI = 1 A needs
/// L_m = 48·(1/3)·1e-5/1 = 160 µH (by hand). The CCM/DCM boundary of Erickson &
/// Maksimović (K_crit = (1 − D)², L = L_m/n², R = V_out/I_out): L_m,crit =
/// 4·(4/9)·12·1e-5/(2·I_out) = 106.667 µH at 1 A; the exact model is CCM just above and DCM
/// just below.
#[test]
fn flyback_magnetizing_inductance_from_ripple_and_boundary() {
    let op = flyback(1.0, 1.0, 0.0);
    let l_m = op.magnetizing_inductance_for_ripple(1.0).unwrap();
    assert_close(l_m, 160e-6, 1e-12, 0.0);
    let crit = op.critical_magnetizing_inductance().unwrap();
    assert_close(crit, 4.0 * (4.0 / 9.0) * 12.0 * 1e-5 / 2.0, 1e-12, 0.0);
    let above = flyback(1.0, crit * (1.0 + 1e-6), 0.0).waveforms().unwrap();
    let below = flyback(1.0, crit * (1.0 - 1e-6), 0.0).waveforms().unwrap();
    assert_eq!(above.mode, FlybackMode::Continuous);
    assert_eq!(below.mode, FlybackMode::Discontinuous);
    // CCM with L_m = 160 µH at 4 A: the model's ripple is the target.
    let w = flyback(4.0, l_m, 0.0).waveforms().unwrap();
    assert_eq!(w.mode, FlybackMode::Continuous);
    assert_close(w.i_peak - w.i_valley, 1.0, 1e-12, 0.0);
}

/// Flyback with leakage: the forward model returns the target ripple (CCM), and the boundary
/// separates the modes of the exact model.
#[test]
fn flyback_with_leakage_inverse_and_boundary() {
    let op = flyback(4.0, 1.0, 2e-6);
    let l_m = op.magnetizing_inductance_for_ripple(1.0).unwrap();
    // By hand: S = (48·24·1e-5 + 48·2e-6)/72 = 161.333 µH, L_m = S − 2 µH = 159.333 µH.
    assert_close(
        l_m,
        (48.0 * 24.0 * 1e-5 + 48.0 * 2e-6) / 72.0 - 2e-6,
        1e-12,
        0.0,
    );
    let w = flyback(4.0, l_m, 2e-6).waveforms().unwrap();
    assert_eq!(w.mode, FlybackMode::Continuous);
    assert_close(w.i_peak - w.i_valley, 1.0, 1e-9, 0.0);
    let op = flyback(1.0, 1.0, 2e-6);
    let crit = op.critical_magnetizing_inductance().unwrap();
    let above = flyback(1.0, crit * (1.0 + 1e-6), 2e-6).waveforms().unwrap();
    let below = flyback(1.0, crit * (1.0 - 1e-6), 2e-6).waveforms().unwrap();
    assert_eq!(above.mode, FlybackMode::Continuous);
    assert_eq!(below.mode, FlybackMode::Discontinuous);
    assert!(above.i_valley < 1e-3, "valley {} A", above.i_valley);
    // The leakage (2 µH against ~100 µH) moves the boundary only a little away from the
    // closed form without leakage.
    let l_0 = flyback(1.0, 1.0, 0.0)
        .critical_magnetizing_inductance()
        .unwrap();
    assert!((crit / l_0 - 1.0).abs() < 0.2, "{crit} vs {l_0}");
    // Large leakage with a low clamp: below the CCM range the model has no solution (negative
    // discriminant), so there is no DCM side and no boundary; an error, not that edge.
    let edge = FlybackOperatingPoint {
        v_clamp: 30.0,
        ..flyback(1.0, 1.0, 10e-6)
    };
    assert!(edge.critical_magnetizing_inductance().is_err());
}

/// Flyback output capacitance: CCM without leakage, n·I_min = 5 A ≥ I_out = 4 A, so
/// C = I_out·D/(f·ΔV) = 4·(1/3)/(1e5·0.1) = 133.333 µF; DCM without leakage, triangle n·I_pk
/// → 0 over D_2·T: ΔQ = (n·I_pk − I_out)²·D_2·T/(2·n·I_pk); with leakage, brute force.
#[test]
fn flyback_output_capacitance() {
    let ccm = flyback(4.0, 160e-6, 0.0);
    assert_close(
        ccm.output_capacitance(0.1).unwrap(),
        4.0 / 3.0 / 1e4,
        1e-12,
        0.0,
    );
    // DCM: I_out = 0.5 A, L_m = 50 µH: I_pk = √(2·V_out·I_out·T/L_m) = √(2·12·0.5·1e-5/5e-5)
    // = 1.549 193 A, D_2 = L_m·I_pk/(n·V_out·T) = 5e-5·1.549193/(24·1e-5) = 0.322 749.
    let dcm = flyback(0.5, 50e-6, 0.0);
    let i_pk = (2.0_f64 * 12.0 * 0.5 * 1e-5 / 5e-5).sqrt();
    let d2 = 5e-5 * i_pk / (24.0 * 1e-5);
    let ni = 2.0 * i_pk;
    let dq = (ni - 0.5).powi(2) * d2 * 1e-5 / (2.0 * ni);
    assert_close(dcm.output_capacitance(0.1).unwrap(), dq / 0.1, 1e-12, 0.0);
    // CCM with leakage: rectifier 0 → I_s (t_r) → n·I_on → 0 (t_c), brute force.
    let lk = flyback(4.0, 160e-6, 2e-6);
    let w = lk.waveforms().unwrap();
    assert_eq!(w.mode, FlybackMode::Continuous);
    let t = 1e-5;
    let t_off = (1.0 - w.duty) * t;
    let points = [
        (0.0, 0.0),
        (w.t_reset, w.i_rectifier_peak),
        (t_off, 2.0 * w.i_m_turn_on),
        (t_off + w.t_commutation, 0.0),
        (t, 0.0),
    ];
    let dq = brute_force_charge(t, 200_000, |x| piecewise(&points, x));
    assert_close(lk.output_capacitance(0.1).unwrap(), dq / 0.1, 1e-5, 0.0);
}

/// Resonant tanks against the CLL of Hillers, Christen, Biela, EPE-PEMC 2012 (L_s = 172 µH,
/// C_s = 7.5 nF, f_r = 1/(2π·√(L_s·C_s)) = 140.128 114 kHz by hand,
/// Z_0 = √(172e-6/7.5e-9) = 151.437 Ω, L_p = L_s,
/// h = 1): the tank designed from f_r and Z_0 returns the paper's L and C.
#[test]
fn resonant_tank_reproduces_hillers_2012() {
    let z_0 = (172e-6_f64 / 7.5e-9).sqrt();
    let f_r = 1.0 / (2.0 * PI * (172e-6_f64 * 7.5e-9).sqrt());
    assert_close(f_r, 140_128.113_891_462, 1e-12, 0.0);
    let t = SeriesTank::from_impedance(f_r, z_0).unwrap();
    assert_close(t.l_r, 172e-6, 1e-12, 0.0);
    assert_close(t.c_r, 7.5e-9, 1e-12, 0.0);
    let llc = LlcTank::new(t, 1.0).unwrap();
    let op = BidirectionalCllOperatingPoint {
        v_in: 400.0,
        v_out: 36.0,
        n: 11.0,
        c_s: llc.c_r,
        l_s: llc.l_r,
        l_p: llc.l_m,
        f_sw: 150e3,
        direction: PowerDirection::Forward,
        c_oss: 0.0,
        t_dead: 0.0,
    };
    assert_close(op.f_r(), f_r, 1e-12, 0.0);
    // Q route: R_ac = 8·n²·R/π² (n = 1, 400 V / 5 A = 80 Ω → 64.845 558 Ω by hand), Q = 0.5.
    let r_ac = fha_ac_resistance(1.0, 400.0, 5.0).unwrap();
    assert_close(r_ac, 64.845_557_531_096_18, 1e-12, 0.0);
    let q = SeriesTank::from_quality_factor(100e3, 0.5, r_ac).unwrap();
    assert_close(q.z_0(), 0.5 * r_ac, 1e-12, 0.0);
    assert_close(q.f_r(), 100e3, 1e-12, 0.0);
    // Symmetric CLLC with n = 2: both tanks resonate at f_r, L_m = 5·L_r1.
    let c = CllcTank::symmetric(q, 5.0, 2.0).unwrap();
    let op = CllcOperatingPoint {
        v_in: 400.0,
        v_out: 200.0,
        n: 2.0,
        l_r1: c.l_r1,
        c_r1: c.c_r1,
        l_r2: c.l_r2,
        c_r2: c.c_r2,
        l_m: c.l_m,
        f_sw: 100e3,
        direction: PowerDirection::Forward,
        c_oss: 0.0,
        t_dead: 0.0,
    };
    assert_close(op.f_r1(), 100e3, 1e-12, 0.0);
    assert_close(op.f_r2(), 100e3, 1e-12, 0.0);
    assert_close(c.l_m, 5.0 * c.l_r1, 1e-15, 0.0);
}

// ---------------------------------------------------------------------------------------
// Part 4: capacitors
// ---------------------------------------------------------------------------------------

/// Plate capacitor 1 m² at 1 mm in vacuum: ε0/1e-3 = 8.854 187 812 8 nF; MLCC by hand: A =
/// 1 mm², d = 2 µm, ε_r = 3000, 100 layers → 1.328 128 µF.
#[test]
fn plate_and_multilayer_capacitor() {
    let p = PlateCapacitor {
        area: 1.0,
        gap: 1e-3,
        eps_r: 1.0,
        layers: 1,
    };
    assert_close(p.capacitance().unwrap(), 8.854_187_812_8e-9, 1e-12, 0.0);
    let mlcc = PlateCapacitor {
        area: 1e-6,
        gap: 2e-6,
        eps_r: 3000.0,
        layers: 100,
    };
    assert_close(mlcc.capacitance().unwrap(), 1.328_128_171_92e-6, 1e-10, 0.0);
    let input = CapacitanceInput::from_model(CapacitanceModel::Plate(mlcc));
    let r = input.resolve().unwrap();
    assert_eq!(r.source, ValueSource::Computed);
}

/// DC-bias derating, linear table 1 → 0.4 over 0…20 V: small signal at 10 V = 0.7·C_N, the
/// charge-equivalent over 0…20 V = (1/20)·∫(1 − 0.03·v) dv = 0.7·C_N, over 0…10 V = 0.85·C_N;
/// above the table the last ratio holds: Q(30 V) = (14 + 10·0.4)·C_N → 0.6·C_N.
#[test]
fn dc_bias_derating() {
    let t = DcBiasDerating {
        v: vec![0.0, 20.0],
        ratio: vec![1.0, 0.4],
    };
    let c_n = 10e-6;
    assert_close(t.capacitance(c_n, 10.0).unwrap(), 7e-6, 1e-12, 0.0);
    assert_close(t.charge_capacitance(c_n, 20.0).unwrap(), 7e-6, 1e-12, 0.0);
    assert_close(t.charge_capacitance(c_n, 10.0).unwrap(), 8.5e-6, 1e-12, 0.0);
    assert_close(t.charge_capacitance(c_n, -30.0).unwrap(), 6e-6, 1e-12, 0.0);
    assert_close(t.charge_capacitance(c_n, 0.0).unwrap(), c_n, 1e-15, 0.0);
    let m = CapacitanceModel::DcBias {
        c_nominal: c_n,
        derating: t,
        v_dc: 20.0,
    };
    assert_close(m.capacitance().unwrap(), 4e-6, 1e-12, 0.0);
}

/// ESR = tan δ/(2π·f·C): 0.05 at 1 kHz on 10 µF → 0.795 774 7 Ω (by hand).
#[test]
fn esr_from_tan_delta() {
    assert_close(
        esr_from_dissipation_factor(0.05, 1e3, 10e-6).unwrap(),
        0.795_774_715_459_476_6,
        1e-12,
        0.0,
    );
}

// ---------------------------------------------------------------------------------------
// Part 5: conductor parasitics
// ---------------------------------------------------------------------------------------

/// Round wire: the GMD form against Rosa's formula μ0·l/(2π)·(ln(2l/r) − 3/4) (Rosa 1908),
/// which drops terms of order r/l: 1 m, r = 0.5 mm → 1.508 810 µH (by hand). Surface current:
/// ln(2l/r) − 1 (no internal inductance μ0·l/(8π)).
#[test]
fn round_wire_against_rosa() {
    use CurrentDistribution::*;
    let l = round_wire_inductance(1.0, 0.5e-3, Uniform).unwrap();
    assert_close(l, 1.508_809_928_841_765e-6, 2e-4, 0.0);
    let ls = round_wire_inductance(1.0, 0.5e-3, Surface).unwrap();
    let rosa_s = MU_0 / (2.0 * PI) * ((4000.0_f64).ln() - 1.0);
    assert_close(ls, rosa_s, 2e-4, 0.0);
    // Internal inductance μ0·l/(8π) = 50 nH per metre, up to O(r/l).
    assert_close(l - ls, MU_0 / (8.0 * PI), 1e-2, 0.0);
}

/// Wire pair (2D, per metre ×1 m): D = 10 mm, r = 0.5 mm. Uniform: μ0/π·(ln 20 + 1/4) =
/// 1.298 255 µH; surface: μ0/π·acosh(10) = 1.197 151 µH (by hand). Coax: TEM identity
/// L'·C' = μ0·ε0·ε_r with the surface current, Z_0 = √(L'/C') = η0/(2π·√ε_r)·ln(b/a) (Pozar,
/// 4th ed., example 2.1, there rounded to 60/√ε_r·ln(b/a)) with η0 = μ0·c0 = 376.730 Ω:
/// a = 0.45 mm, b = 1.475 mm, ε_r = 2.25 → 47.453 778 Ω (by hand; 47.487 Ω with the
/// rounded 60 Ω).
#[test]
fn wire_pair_and_coax() {
    use CurrentDistribution::*;
    assert_close(
        wire_pair_inductance(1.0, 0.5e-3, 10e-3, Uniform).unwrap(),
        MU_0 / PI * ((20.0_f64).ln() + 0.25),
        1e-12,
        0.0,
    );
    assert_close(
        wire_pair_inductance(2.0, 0.5e-3, 10e-3, Surface).unwrap(),
        2.0 * MU_0 / PI * 2.993_222_846_126_381,
        1e-12,
        0.0,
    );
    let l = coax_inductance(1.0, 0.45e-3, 1.475e-3, Surface).unwrap();
    let c = coax_capacitance(1.0, 0.45e-3, 1.475e-3, 2.25).unwrap();
    assert_close(l * c, 2.25 / (SPEED_OF_LIGHT * SPEED_OF_LIGHT), 1e-9, 0.0);
    assert_close((l / c).sqrt(), 47.453_775_900_774_1, 1e-9, 0.0);
    let lu = coax_inductance(1.0, 0.45e-3, 1.475e-3, Uniform).unwrap();
    assert_close(lu - l, MU_0 / (8.0 * PI), 1e-9, 0.0);
    let input = InductanceInput::from_model(InductanceModel::Coax {
        length: 1.0,
        r_inner: 0.45e-3,
        r_outer: 1.475e-3,
        current: Surface,
    });
    assert_close(input.resolve().unwrap().value, l, 1e-15, 0.0);
}

/// Microstrip, Pozar, *Microwave Engineering*, 4th ed., example 3.7: 50 Ω on ε_r = 2.20,
/// d = 0.127 cm needs W/d = 3.081 with ε_e = 1.87. The analysis formulas give Z_0 within 1 %
/// of 50 Ω and ε_e = 1.87 (rounded); L'·C' = ε_e/c0² (quasi-TEM), and L' does not depend on
/// ε_r.
#[test]
fn microstrip_against_pozar_example() {
    let m = Microstrip {
        width: 3.081 * 1.27e-3,
        height: 1.27e-3,
        eps_r: 2.2,
    };
    assert_close(m.eps_eff().unwrap(), 1.87, 3e-3, 0.0);
    assert_close(m.z0().unwrap(), 50.0, 1e-2, 0.0);
    let (l, c) = (
        m.inductance_per_length().unwrap(),
        m.capacitance_per_length().unwrap(),
    );
    assert_close(
        l * c,
        m.eps_eff().unwrap() / (SPEED_OF_LIGHT * SPEED_OF_LIGHT),
        1e-12,
        0.0,
    );
    let air = Microstrip { eps_r: 1.0, ..m };
    assert_close(air.inductance_per_length().unwrap(), l, 1e-12, 0.0);
    // Narrow branch W/h ≤ 1 (W/h = 0.5, ε_r = 4.4): Z_0 = 60/√ε_e·ln(16 + 0.125) by hand.
    let n = Microstrip {
        width: 0.5e-3,
        height: 1e-3,
        eps_r: 4.4,
    };
    let e = 2.7 + 1.7 / (25.0_f64).sqrt();
    assert_close(n.eps_eff().unwrap(), e, 1e-12, 0.0);
    assert_close(
        n.z0().unwrap(),
        60.0 / e.sqrt() * 16.125_f64.ln(),
        1e-12,
        0.0,
    );
    assert_close(
        n.capacitance(0.1).unwrap(),
        0.1 * e.sqrt() / (n.z0().unwrap() * SPEED_OF_LIGHT),
        1e-12,
        0.0,
    );
    // ε0 consistency of the plate capacitor with c0 and μ0.
    assert_close(
        EPSILON_0 * MU_0 * SPEED_OF_LIGHT * SPEED_OF_LIGHT,
        1.0,
        1e-9,
        0.0,
    );
}
