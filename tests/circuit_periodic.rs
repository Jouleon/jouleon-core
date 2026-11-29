//! Verification of the periodic steady state (P4-CORE-04, issue #122): Newton shooting
//! against brute-force period integration, closed-form ripple (CCM and DCM), the exact
//! piecewise-linear steady states of `tests/reference/transient/*` (oracle.py, NumPy/SciPy,
//! independent of Jouleon) and the mode-1 closed forms of `tests/reference/topology/*`.

use std::f64::consts::PI;

use jouleon_core::circuit::templates::{
    simulate_periodic, B6Template, BuckLoad, BuckTemplate, HalfBridgeTemplate,
    JunctionTemperature, PeriodicResult, PeriodicTemplate, TemplateDevice, TemplateThermal,
};
use jouleon_core::circuit::{periodic_steady_state, PeriodicMode, PeriodicOptions};
use jouleon_core::coupling::FixedPointOptions;
use jouleon_core::losses::{DiodeParams, EnergyScaling, IgbtParams, MosfetParams};
use jouleon_core::topology::{B6OperatingPoint, BuckOperatingPoint, HalfBridgeOperatingPoint};
use jouleon_core::Error;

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

fn opts(mode: PeriodicMode, h_max: f64) -> PeriodicOptions {
    PeriodicOptions::new(mode, h_max)
}

fn fixed() -> JunctionTemperature {
    JunctionTemperature::Fixed(25.0)
}

fn ideal() -> TemplateDevice {
    TemplateDevice::Resistive { r_on: 0.0 }
}

/// `tests/reference/transient/buck-ideal-ss`: 48 V, D = 0.25, 100 kHz, L = 22 µH,
/// C = 470 µF, 1.2 Ω, ideal switches.
fn ideal_buck() -> PeriodicTemplate {
    PeriodicTemplate::Buck(BuckTemplate {
        v_in: 48.0,
        duty: 0.25,
        f_sw: 100e3,
        t_dead: 0.0,
        l: 22e-6,
        r_l: 0.0,
        c_out: 470e-6,
        esr: 0.0,
        load: BuckLoad::Resistor { r: 1.2 },
        high_side: ideal(),
        low_side: ideal(),
    })
}

/// Shooting equals the brute-force steady state, both reach the closed forms, and shooting
/// needs far fewer period integrations.
///
/// Closed forms (Erickson & Maksimović, 3rd ed., ch. 2): V_out = D·V_in = 12 V,
/// I_L = V_out/R = 10 A, ΔI = (V_in − V_out)·D/(L·f) = 4.0909 A, ΔV = ΔI/(8·f·C) = 10.880 mV.
/// Tolerance 1e-3 for the ripples (reason): the closed forms assume a constant output voltage
/// and straight current segments; the 10.9 mV output ripple and the L-C curvature change ΔI
/// and ΔV by about 2e-4 (the exact PWL solution of oracle.py differs by 1.5e-4 for ΔI and
/// 2.1e-4 for ΔV). The brute force needs about 1200 periods: the slowest mode decays with
/// R·C/… e^(−ζω₀t), ζω₀ = 1/(2RC) = 887 1/s, i.e. a factor 0.9912 per period.
#[test]
fn ideal_buck_shooting_equals_brute_force_and_closed_form() {
    let h = 1e-7; // T/100; TR is exact for the straight segments, the curvature is tiny.
    let shoot = simulate_periodic(&ideal_buck(), &fixed(), &opts(PeriodicMode::Shooting, h))
        .unwrap();
    let mut o = opts(PeriodicMode::BruteForce, h);
    o.max_periods = 3000;
    let brute = simulate_periodic(&ideal_buck(), &fixed(), &o).unwrap();

    let (xs, xb) = (&shoot.solution.x0, &brute.solution.x0);
    for (a, b) in xs.iter().zip(xb) {
        assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0), "{xs:?} vs {xb:?}");
    }
    assert!(shoot.solution.newton_iterations <= 10);
    let (ns, nb) = (
        shoot.solution.period_integrations,
        brute.solution.period_integrations,
    );
    assert!(20 * ns <= nb, "shooting {ns} vs brute force {nb} periods");
    assert!(nb >= 1000, "brute force converged in {nb} periods");

    for r in [&shoot, &brute] {
        let il = r.current_stats("L").unwrap();
        let vo = r.voltage_stats("out").unwrap();
        assert_rel("v_out avg", vo.avg, 12.0, 1e-6);
        assert_rel("i_l avg", il.avg, 10.0, 1e-6);
        let di = (48.0 - 12.0) * 0.25 / (22e-6 * 100e3);
        assert_rel("ΔI", il.pp(), di, 1e-3);
        assert_rel("ΔV", vo.pp(), di / (8.0 * 100e3 * 470e-6), 1e-3);
        // Average of the high-side current = D·I_L (charge balance).
        assert_rel("i_hs avg", r.current_stats("HS").unwrap().avg, 2.5, 1e-6);
    }
}

/// `tests/reference/transient/energy-balance`: buck with R_on 10/8 mΩ, R_L 5 mΩ, ESR 20 mΩ;
/// expected values from the exact PWL steady state of its oracle.py (matrix exponential), with
/// the case tolerances.
#[test]
fn energy_balance_case_matches_exact_pwl_steady_state() {
    let t = PeriodicTemplate::Buck(BuckTemplate {
        r_l: 0.005,
        esr: 0.02,
        high_side: TemplateDevice::Resistive { r_on: 0.01 },
        low_side: TemplateDevice::Resistive { r_on: 0.008 },
        ..match ideal_buck() {
            PeriodicTemplate::Buck(b) => b,
            _ => unreachable!(),
        }
    });
    let r = simulate_periodic(&t, &fixed(), &opts(PeriodicMode::Shooting, 1e-8)).unwrap();
    let p_in = -r.power("V_in").unwrap();
    let p_out = r.power("R_load").unwrap();
    let hs = r.losses.devices[0].losses;
    let ls = r.losses.devices[1].losses;
    let p_l = r.power("R_L").unwrap();
    let p_esr = r.power("ESR").unwrap();
    let total = hs.total() + ls.total() + p_l + p_esr;
    assert_rel("p_in", p_in, 118.71127418661257, 1e-5);
    assert_rel("p_out", p_out, 117.34531207243494, 1e-5);
    assert_rel("hs cond", hs.conduction, 0.2481439007836184, 1e-5);
    assert_rel("ls cond", ls.conduction, 0.594936439818574, 1e-5);
    assert_rel("R_L", p_l, 0.495907225278418, 1e-5);
    assert_rel("ESR", p_esr, 0.026974548296522884, 1e-4);
    assert_eq!(hs.switching, 0.0);
    assert_rel("total", total, 1.3659621141771334, 1e-5);
    assert!((p_in - p_out - total).abs() <= 1e-6 * p_in);
}

/// Generic example parts of `tests/reference/topology/buck_oracle.py` (no real datasheets).
fn example_si_100v() -> MosfetParams {
    MosfetParams {
        r_ds_on_25: 4.0e-3,
        r_ds_on_tc: 0.007,
        e_on_ref: 60e-6,
        e_off_ref: 40e-6,
        i_ref: 50.0,
        v_ref: 50.0,
    }
}

fn example_sic_1200v() -> MosfetParams {
    MosfetParams {
        r_ds_on_25: 25e-3,
        r_ds_on_tc: 0.004,
        e_on_ref: 500e-6,
        e_off_ref: 150e-6,
        i_ref: 40.0,
        v_ref: 800.0,
    }
}

fn coupled(r_th_ja: f64, t_ambient: f64) -> JunctionTemperature {
    JunctionTemperature::Coupled(TemplateThermal {
        t_ambient,
        r_th_ja: vec![r_th_ja; 2],
        options: FixedPointOptions {
            tol: 1e-7,
            ..FixedPointOptions::default()
        },
    })
}

/// `tests/reference/transient/buck-mode1-vs-mode3`: two example-si-100v, 48 V → 12 V,
/// 20 A sink, ΔI = 4 A, 200 kHz, R_th,ja = 0.5 + 2 K/W, 40 °C. Mode-3 losses and T_j with
/// the circuit re-simulated at R_DS(on)(T_j) equal the mode-1 `buck_losses` results of
/// `topology/buck-48v-12v-20a-si` within the case tolerances (rel 1e-3, abs 1e-3 K; reasons in
/// the case README: R_DS(on) drops and curvature move the exact mode-3 values by ≤ 5.4e-5).
#[test]
fn buck_mode3_losses_and_t_j_equal_mode1() {
    let op = BuckOperatingPoint {
        v_in: 48.0,
        v_out: 12.0,
        i_out: 20.0,
        i_ripple: 4.0,
        f_sw: 200e3,
    };
    let m = example_si_100v();
    let b = BuckTemplate::from_operating_point(&op, 100e-6, &m, &m).unwrap();
    assert_rel("L", b.l, 11.25e-6, 1e-12);
    let r = simulate_periodic(
        &PeriodicTemplate::Buck(b),
        &coupled(2.5, 40.0),
        &opts(PeriodicMode::Shooting, 5e-8),
    )
    .unwrap();
    let (hs, ls) = (r.losses.devices[0].losses, r.losses.devices[1].losses);
    assert_rel("hs cond", hs.conduction, 0.49984432262590933, 1e-3);
    assert_rel("hs sw", hs.switching, 7.5264, 1e-3);
    assert_rel("ls cond", ls.conduction, 1.3590552950670631, 1e-3);
    assert!(ls.switching.abs() <= 1e-12);
    assert_rel("total", r.losses.total(), 9.385299617692974, 1e-3);
    assert!((r.t_j[0] - 60.06561080656477).abs() <= 1e-3, "{:?}", r.t_j);
    assert!((r.t_j[1] - 43.39763823766766).abs() <= 1e-3, "{:?}", r.t_j);
    assert!(r.thermal_iterations >= 2);
}

/// `tests/reference/transient/half-bridge-ss`: 400 V split link, R-L load 0.5 Ω / 498.75 µH
/// to the midpoint, D = 0.525, 50 kHz, ideal switches; expected values from its README
/// (mode-1 triangle closed forms, rel 1e-3; I = (2D − 1)·V_dc/(2R) = 20 A exactly).
#[test]
fn half_bridge_case_matches_triangle_closed_forms() {
    let t = PeriodicTemplate::HalfBridge(HalfBridgeTemplate {
        v_dc: 400.0,
        duty: 0.525,
        f_sw: 50e3,
        t_dead: 0.0,
        r: 0.5,
        l: 498.75e-6,
        v_emf: 0.0,
        high_side: ideal(),
        low_side: ideal(),
    });
    let r = simulate_periodic(&t, &fixed(), &opts(PeriodicMode::Shooting, 2e-7)).unwrap();
    let il = r.current_stats("L").unwrap();
    assert_rel("i_l avg", il.avg, 20.0, 1e-6);
    assert_rel("i_l pp", il.pp(), 4.0, 1e-3);
    let hs = r.current_stats("HS").unwrap();
    assert_rel("i_hs avg", hs.avg, 10.5, 1e-3);
    assert_rel("i_hs rms", hs.rms, 14.515508947329405, 1e-3);
    // LS element current runs sw → n; the case convention is n → sw.
    let ls = r.current_stats("LS").unwrap();
    assert_rel("i_ls avg", -ls.avg, 9.5, 1e-3);
    assert_rel("i_ls rms", ls.rms, 13.807003054006083, 1e-3);
    assert!(r.solution.newton_iterations <= 10);
}

/// Mode 3 vs. mode 1 for the half bridge `topology/half-bridge-dcdc-d05`: 800 V, 400 V out,
/// +20 A, ΔI = 8 A, 50 kHz, two example-sic-1200v, R_th,ja = 0.35 + 1 K/W, 40 °C; expected
/// values from that case (its oracle.py).
///
/// Tolerance rel 1e-3 on the losses and abs 1e-2 K on T_j (reason): mode 1 assumes straight
/// segments and lossless volt-second balance. Mode 3 keeps the R_DS(on) drops (25 mΩ·20 A =
/// 0.5 V of 400 V, 1.3e-3 of the inductor voltage, which shifts the ripple by about that much
/// but the RMS by ΔI²/12/I_rms² ≈ 0.4 % of it, i.e. ≈ 5e-6) and the load time constant
/// τ = 1000·T of [`HalfBridgeTemplate::from_operating_point`] (curvature ≈ T/τ = 1e-3 of the
/// slope, second order in the RMS); the commutation currents differ from I ± ΔI/2 by the same
/// order, ≤ 1e-3 relative in the switching loss. T_j·R_th: 1.35 K/W·20 W·1e-3 ≈ 3e-2 K at
/// most, observed far less.
#[test]
fn half_bridge_mode3_losses_equal_mode1() {
    let op = HalfBridgeOperatingPoint {
        v_dc: 800.0,
        v_out: 400.0,
        i_l_avg: 20.0,
        i_ripple: 8.0,
        f_sw: 50e3,
    };
    let m = example_sic_1200v();
    let t = BuckTemplate::from_half_bridge_operating_point(&op, 100e-6, &m, &m).unwrap();
    let r = simulate_periodic(
        &PeriodicTemplate::Buck(t),
        &coupled(1.35, 40.0),
        &opts(PeriodicMode::Shooting, 2e-7),
    )
    .unwrap();
    let (hs, ls) = (r.losses.devices[0].losses, r.losses.devices[1].losses);
    assert_rel("hs sw", hs.switching, 14.5, 1e-3);
    assert_rel("hs cond", hs.conduction, 5.929621099961618, 1e-3);
    assert!(ls.switching.abs() <= 1e-12);
    assert_rel("ls cond", ls.conduction, 5.521741514503483, 1e-3);
    assert_rel("total", r.losses.total(), 25.9513626144651, 1e-3);
    assert!((r.t_j[0] - 67.57998848494819).abs() <= 1e-2, "{:?}", r.t_j);
    assert!((r.t_j[1] - 47.4543510445797).abs() <= 1e-2, "{:?}", r.t_j);
}

/// Ideal diode (V_F0 = 0, r_F = 0, no recovery): asynchronous buck.
fn ideal_diode() -> DiodeParams {
    DiodeParams {
        t_j_ref: 25.0,
        v_f0_ref: 0.0,
        v_f0_tc: 0.0,
        r_f_ref: 0.0,
        r_f_tc: 0.0,
        e_rec_ref: 0.0,
        e_scaling: EnergyScaling::linear(1.0, 1.0, 25.0),
    }
}

/// Light load: the asynchronous buck (diode low side) enters DCM and shooting converges.
///
/// DCM closed form (Erickson & Maksimović, 3rd ed., §5.3): K = 2L/(R·T) = 0.088 < 1 − D, so
/// DCM; M = V/V_in = 2/(1 + √(1 + 4K/D²)), peak (= peak-to-peak) inductor current
/// I_pk = (V_in − V)·D·T/L, diode conduction D₂ = D·(V_in − V)/V. Tolerance rel 1e-3
/// (reason): the closed form assumes a constant output voltage; the output ripple here is
/// about 3 mV of 26.9 V (1e-4).
#[test]
fn light_load_buck_enters_dcm_and_matches_closed_form() {
    let (v_in, d, f, l, r_load, c) = (48.0, 0.25, 100e3, 22e-6, 50.0, 1e-3);
    let t = PeriodicTemplate::Buck(BuckTemplate {
        v_in,
        duty: d,
        f_sw: f,
        t_dead: 0.0,
        l,
        r_l: 0.0,
        c_out: c,
        esr: 0.0,
        load: BuckLoad::Resistor { r: r_load },
        high_side: ideal(),
        low_side: TemplateDevice::Diode(ideal_diode()),
    });
    let r = simulate_periodic(&t, &fixed(), &opts(PeriodicMode::Shooting, 1e-7)).unwrap();
    let k = 2.0 * l * f / r_load;
    assert!(k < 1.0 - d);
    let m = 2.0 / (1.0 + (1.0 + 4.0 * k / (d * d)).sqrt());
    let v = m * v_in;
    let i_pk = (v_in - v) * d / (l * f);
    let il = r.current_stats("L").unwrap();
    let vo = r.voltage_stats("out").unwrap();
    assert_rel("V_out", vo.avg, v, 1e-3);
    assert_rel("I_pk", il.max, i_pk, 1e-3);
    assert_rel("ΔI", il.pp(), i_pk, 1e-3);
    assert!(il.min.abs() <= 1e-6 * i_pk, "valley {} A", il.min);
    // The diode turns off inside the period at (D + D₂)·T (DCM).
    let d2 = d * (v_in - v) / v;
    let w = &r.solution.waveforms;
    let diode = r
        .template
        .circuit
        .elements
        .iter()
        .position(|e| e.name == "LS")
        .unwrap();
    let off: Vec<f64> = w
        .events
        .iter()
        .filter(|e| e.element == diode && !e.on)
        .map(|e| e.t * f)
        .collect();
    assert_eq!(off.len(), 1, "{off:?}");
    assert_rel("D + D2", off[0], d + d2, 1e-3);
    assert!(r.solution.newton_iterations <= 10);
}

/// Generic example IGBT and diode of `tests/reference/topology/b6-spwm-igbt` (no real
/// datasheet; no temperature coefficients).
fn example_igbt() -> (IgbtParams, DiodeParams) {
    let s = EnergyScaling::linear(150.0, 600.0, 125.0);
    (
        IgbtParams {
            t_j_ref: 125.0,
            v_ce0_ref: 0.8,
            v_ce0_tc: 0.0,
            r_ce_ref: 0.008,
            r_ce_tc: 0.0,
            e_on_ref: 0.006,
            e_off_ref: 0.008,
            e_scaling: s.clone(),
        },
        DiodeParams {
            t_j_ref: 125.0,
            v_f0_ref: 0.9,
            v_f0_tc: 0.0,
            r_f_ref: 0.006,
            r_f_tc: 0.0,
            e_rec_ref: 0.004,
            e_scaling: s,
        },
    )
}

fn b6_result(mode: PeriodicMode) -> (B6OperatingPoint, PeriodicResult) {
    let op = B6OperatingPoint {
        v_dc: 600.0,
        i_peak: 100.0,
        m: 0.9,
        cos_phi: 0.85,
        f_sw: 10e3,
    };
    let (igbt, diode) = example_igbt();
    let t = B6Template::from_operating_point(&op, 50.0, &igbt, &diode).unwrap();
    let mut o = opts(mode, 5e-6);
    o.loss_tol = 1e-5;
    let r = simulate_periodic(
        &PeriodicTemplate::B6(t),
        &JunctionTemperature::Fixed(125.0),
        &o,
    )
    .unwrap();
    (op, r)
}

/// Mode 3 vs. mode 1 for the B6 inverter `topology/b6-spwm-igbt` (600 V, Î = 100 A, m = 0.9,
/// cos φ = 0.85, 10 kHz, T_j = 125 °C) at f_out = 50 Hz with the R-L load of
/// [`B6Template::from_operating_point`] (R = 2.295 Ω, L = 4.53 mH, τ = 2.0 ms).
///
/// Expected values: the mode-1 closed forms of `topology/b6-spwm-igbt` (case values,
/// Graovac/Pürschel averaging). Tolerances (reasons): the mode-1 model neglects the current
/// ripple (≈ V_dc/(4·L·f_sw) = 3.3 A pp at the zero crossings of the reference, 1.6 A at the
/// peak) and replaces the sum over 200 carrier periods by an integral. Conduction rel 1e-2:
/// the ripple adds ΔI²/12 to the mean square (≈ 1e-3) and the sampled duty differs from the
/// continuous d(θ) by the half-period sampling delay (π·f_out/f_sw ≈ 0.016 rad, cos φ shift
/// ≈ 1e-2 of m·cos φ/8 terms, ≈ 5e-3 of the losses). Switching rel 2e-2: each pulse turns on at
/// the ripple valley and off at the peak, E_on·(i − ΔI/2) + E_off·(i + ΔI/2) shifts the
/// linear energy sum by (E_off − E_on)/(E_on + E_off)·ΔI/(2·Ī) ≈ 0.14·0.8 A/64 A ≈ 2e-3, and
/// near the current zero crossings the ripple makes the current change sign within a carrier
/// period (soft switching of both devices there), ≈ 1e-2.
#[test]
fn b6_mode3_losses_agree_with_mode1() {
    let (op, r) = b6_result(PeriodicMode::Shooting);
    let (igbt, diode) = example_igbt();
    let m1 = op.losses(&igbt, &diode, 125.0, 125.0).unwrap();
    // Phase-current fundamental: amplitude Î (rel 1e-2, the ripple adds ≈ 3 % of the peak
    // to the waveform maximum, the fundamental itself is set by the load).
    let ia = r.current_stats("L_a").unwrap();
    assert_rel("I_a rms", ia.rms, op.i_peak / 2f64.sqrt(), 1e-2);
    for k in 0..6 {
        let t = r.losses.devices[k].losses;
        let d = r.losses.devices[6 + k].losses;
        assert_rel("igbt cond", t.conduction, m1.igbt.conduction, 1e-2);
        assert_rel("igbt sw", t.switching, m1.igbt.switching, 2e-2);
        assert_rel("diode cond", d.conduction, m1.diode.conduction, 1e-2);
        assert_rel("diode rec", d.switching, m1.diode.switching, 2e-2);
    }
    assert_rel("total", r.losses.total(), m1.total(), 1e-2);
    assert!(r.solution.newton_iterations <= 10);
    let _ = PI;
}

/// Brute force without enough periods reports NoConvergence with the period count.
#[test]
fn brute_force_budget_exhausted_is_no_convergence() {
    let mut o = opts(PeriodicMode::BruteForce, 1e-7);
    o.max_periods = 5;
    let e = simulate_periodic(&ideal_buck(), &fixed(), &o).unwrap_err();
    assert_eq!(e, Error::NoConvergence { iterations: 5 });
}

#[test]
fn invalid_inputs_are_errors() {
    let tc = ideal_buck().build(&[25.0, 25.0]).unwrap();
    let o = opts(PeriodicMode::Shooting, 1e-7);
    for p in [0.0, -1.0, f64::NAN] {
        assert!(matches!(
            periodic_steady_state(&tc.circuit, p, None, &o),
            Err(Error::InvalidParameter(_))
        ));
    }
    let bad = PeriodicOptions { ss_tol: 0.0, ..o };
    assert!(periodic_steady_state(&tc.circuit, tc.period, None, &bad).is_err());
    assert!(periodic_steady_state(&tc.circuit, tc.period, Some(&[1.0]), &o).is_err());
    assert!(ideal_buck().build(&[25.0]).is_err());
    // Dead time without diodes; a diode high side.
    let PeriodicTemplate::Buck(b) = ideal_buck() else {
        unreachable!()
    };
    let dead = BuckTemplate {
        t_dead: 1e-7,
        ..b.clone()
    };
    assert!(dead.validate().is_err());
    let diode_hs = BuckTemplate {
        high_side: TemplateDevice::Diode(ideal_diode()),
        ..b
    };
    assert!(diode_hs.validate().is_err());
    // B6 with f_sw not a multiple of f_out.
    let (igbt, diode) = example_igbt();
    let op = B6OperatingPoint {
        v_dc: 600.0,
        i_peak: 100.0,
        m: 0.9,
        cos_phi: 0.85,
        f_sw: 10e3,
    };
    assert!(B6Template::from_operating_point(&op, 47.0, &igbt, &diode).is_err());
    let gen = B6OperatingPoint {
        cos_phi: -0.5,
        ..op
    };
    assert!(B6Template::from_operating_point(&gen, 50.0, &igbt, &diode).is_err());
}


#[test]
fn zz_debug() {
    let op = BuckOperatingPoint { v_in: 48.0, v_out: 12.0, i_out: 20.0, i_ripple: 4.0, f_sw: 200e3 };
    let m = example_si_100v();
    let b = BuckTemplate::from_operating_point(&op, 100e-6, &m, &m).unwrap();
    let r = simulate_periodic(&PeriodicTemplate::Buck(b), &coupled(2.5, 40.0), &opts(PeriodicMode::Shooting, 5e-8)).unwrap();
    println!("{:?}", r.solution.waveforms.events);
    println!("{:?} {:?} {:?}", r.losses, r.current_stats("L"), r.t_j);
    let (_, r) = b6_result(PeriodicMode::Shooting);
    println!("{:?}", r.losses.devices);
    println!("n={} ints={}", r.solution.newton_iterations, r.solution.period_integrations);
}
