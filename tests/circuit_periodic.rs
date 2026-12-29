//! Verification of the periodic steady state (P4-CORE-04, issue #122): Newton shooting
//! against brute-force period integration, closed-form ripple (CCM and DCM), the exact
//! piecewise-linear steady states of `tests/reference/transient/*` (oracle.py, NumPy/SciPy,
//! independent of Jouleon) and the mode-1 closed forms of `tests/reference/topology/*`.

use std::f64::consts::PI;

use jouleon_core::circuit::templates::{
    simulate_periodic, B6Template, BuckLoad, BuckTemplate, HalfBridgeTemplate, JunctionTemperature,
    PeriodicResult, PeriodicTemplate, TemplateDevice, TemplateThermal,
};
use jouleon_core::circuit::{
    periodic_steady_state, Circuit, NodeId, PeriodicMode, PeriodicOptions, Waveform,
};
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
    let shoot =
        simulate_periodic(&ideal_buck(), &fixed(), &opts(PeriodicMode::Shooting, h)).unwrap();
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
        e_on_tc: 0.0,
        e_off_tc: 0.0,
        freewheel: Default::default(),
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
        e_on_tc: 0.0,
        e_off_tc: 0.0,
        freewheel: Default::default(),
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

/// The search for T_j uses long steps, the result does not: more than 100 points per period, the output
/// ripple of the closed form ΔI/(8·f_sw·C) (R. W. Erickson, D. Maksimović, "Fundamentals of Power
/// Electronics", 3rd ed., eq. (2.60); D = 0.25, no ESR; the ripple on the constant-current load is exact
/// to the straightness of the inductor current), and T_j = T_a + R_th·P within 5 mK for the losses that are
/// reported. A run at that fixed T_j, which has no search, gives the same losses.
#[test]
fn the_search_for_t_j_does_not_coarsen_the_result() {
    let op = BuckOperatingPoint {
        v_in: 48.0,
        v_out: 12.0,
        i_out: 20.0,
        i_ripple: 4.0,
        f_sw: 200e3,
    };
    let m = example_si_100v();
    let t =
        PeriodicTemplate::Buck(BuckTemplate::from_operating_point(&op, 100e-6, &m, &m).unwrap());
    let o = opts(PeriodicMode::Shooting, 5e-8);
    let r = simulate_periodic(&t, &coupled(2.5, 40.0), &o).unwrap();
    assert!(r.solution.waveforms.times.len() > 100);
    assert_rel(
        "ripple",
        r.capacitor("C", 0.0).unwrap().v_ripple,
        4.0 / (8.0 * 200e3 * 100e-6),
        2e-3,
    );
    for (d, t_j) in r.losses.devices.iter().zip(&r.t_j) {
        let target = 40.0 + 2.5 * d.losses.total();
        assert!((t_j - target).abs() <= 5e-3, "{t_j} vs {target}");
    }
    // Both devices close to one temperature do not exist here, so compare the first one only.
    let f = simulate_periodic(&t, &JunctionTemperature::Fixed(r.t_j[0]), &o).unwrap();
    let hs = |r: &PeriodicResult| r.losses.devices[0].losses.total();
    assert_rel("hs", hs(&r), hs(&f), 1e-5);
}

/// A loop gain above one is reported as thermal runaway also after a search with long steps.
#[test]
fn thermal_runaway_is_reported_after_the_search() {
    let op = BuckOperatingPoint {
        v_in: 48.0,
        v_out: 12.0,
        i_out: 50.0,
        i_ripple: 4.0,
        f_sw: 200e3,
    };
    let m = MosfetParams {
        r_ds_on_25: 20e-3,
        r_ds_on_tc: 0.01,
        ..example_si_100v()
    };
    let t =
        PeriodicTemplate::Buck(BuckTemplate::from_operating_point(&op, 100e-6, &m, &m).unwrap());
    // Low side alone: 0.75·50²·20 mΩ·0.01/K·10 K/W = 3.75 > 1.
    let r = simulate_periodic(
        &t,
        &coupled(10.0, 40.0),
        &opts(PeriodicMode::Shooting, 5e-8),
    );
    assert!(matches!(r, Err(Error::ThermalRunaway { .. })), "{r:?}");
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
        recovery: None,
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
            recovery: None,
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

/// ∫ max(±i, 0) dt and ∫ max(±i, 0)² dt of a linear ramp from `a` to `b` (A) over `tau` (s):
/// `[q+, s+, q−, s−]` (A·s, A²·s), split at the zero crossing (exact for a straight segment).
fn ramp_parts(a: f64, b: f64, tau: f64) -> [f64; 4] {
    // ∫₀^τ' i dt and ∫ i² dt of a ramp from x to y over τ'.
    let q = |x: f64, y: f64, t: f64| t * (x + y) / 2.0;
    let s = |x: f64, y: f64, t: f64| t * (x * x + x * y + y * y) / 3.0;
    if a >= 0.0 && b >= 0.0 {
        return [q(a, b, tau), s(a, b, tau), 0.0, 0.0];
    }
    if a <= 0.0 && b <= 0.0 {
        return [0.0, 0.0, -q(a, b, tau), s(a, b, tau)];
    }
    let tz = tau * a.abs() / (a.abs() + b.abs());
    let (pos, neg) = if a > 0.0 {
        ((a, 0.0, tz), (0.0, b, tau - tz))
    } else {
        ((0.0, b, tau - tz), (a, 0.0, tz))
    };
    [
        q(pos.0, pos.1, pos.2),
        s(pos.0, pos.1, pos.2),
        -q(neg.0, neg.1, neg.2),
        s(neg.0, neg.1, neg.2),
    ]
}

/// Ripple-resolved estimate of the leg-a losses (W) of `b6_result`, independent of the
/// circuit solver: an explicit recursion over the carrier periods of the current at the
/// period boundaries, with straight current segments inside each period.
///
/// In carrier period k (start t_k = k·T_s) the duty is d_k = (1 + m·sin(ω·(t_k + T_s/2)))/2
/// (regular sampling). With b_k = i(t_k) (valley, upper switch turns on), the mean current
/// m_k ≈ b_k + ΔI_k/2 (ΔI_k = d_k·(1 − d_k)·V_dc·T_s/L) setting the on-state drops, the
/// current rises over d_k·T_s by L·di/dt = V_dc/2 − u_up − R·i to the peak p_k and falls over
/// (1 − d_k)·T_s by L·di/dt = −V_dc/2 − u_lo − R·i to b_(k+1) (trapezoidal rule in the small
/// R·i term, R·T_s/(2L) = 0.025, error ≈ (R·τ/L)³/12 per segment). u_up = V_CE0 + r_CE·m (upper IGBT, m > 0) or −(V_F0 + r_F·|m|)
/// (upper diode), u_lo = V_F0 + r_F·m (lower diode) or −(V_CE0 + r_CE·|m|) (lower IGBT).
/// 30 fundamental periods from b = 0 settle the load (τ = L/R = 2 ms); the last one is
/// evaluated. Conduction: V₀·∫i + r·∫i² of each straight segment, split at a zero crossing
/// (rising segment: upper IGBT for i > 0, upper diode for i < 0; falling segment: lower diode
/// for i > 0, lower IGBT for i < 0). Events: at t_k a positive valley is an upper-IGBT E_on and
/// a lower-diode E_rec, a negative valley a lower-IGBT E_off; at t_k + d_k·T_s a positive peak
/// is an upper-IGBT E_off, a negative peak a lower-IGBT E_on and an upper-diode E_rec.
/// Energies linear in i and V_dc (EnergyScaling linear at its reference T_j). Returns
/// [IGBT+ cond, IGBT+ sw, IGBT− cond, IGBT− sw, diode+ cond, diode+ rec, diode− cond,
/// diode− rec].
fn b6_ripple_estimate(t: &B6Template) -> [f64; 8] {
    let (ig, di) = example_igbt();
    let n = (t.f_sw / t.f_out).round() as usize;
    let ts = 1.0 / t.f_sw;
    let w = 2.0 * PI * t.f_out;
    let e = |e_ref: f64, i: f64| e_ref * i / 150.0 * t.v_dc / 600.0;
    let igbt_v = |i: f64| ig.v_ce0_ref + ig.r_ce_ref * i;
    let diode_v = |i: f64| di.v_f0_ref + di.r_f_ref * i;
    let mut out = [0.0; 8];
    let mut b = 0.0;
    let periods = 30;
    for p in 0..periods {
        for k in 0..n {
            let t0 = k as f64 * ts;
            let d = (1.0 + t.m * (w * (t0 + 0.5 * ts)).sin()) / 2.0;
            let m = b + d * (1.0 - d) * t.v_dc * ts / t.l / 2.0;
            let (u_up, u_lo) = if m > 0.0 {
                (igbt_v(m), diode_v(m))
            } else {
                (-diode_v(-m), -igbt_v(-m))
            };
            // L·di/dt = v − R·i over a segment of length τ, trapezoidal in the R·i term:
            // i₁ = (i₀·(1 − a) + v·τ/L)/(1 + a), a = R·τ/(2L).
            let seg = |i0: f64, v: f64, tau: f64| {
                let a = t.r * tau / (2.0 * t.l);
                (i0 * (1.0 - a) + v * tau / t.l) / (1.0 + a)
            };
            let peak = seg(b, t.v_dc / 2.0 - u_up, d * ts);
            let next = seg(peak, -t.v_dc / 2.0 - u_lo, (1.0 - d) * ts);
            if p == periods - 1 {
                let up = ramp_parts(b, peak, d * ts);
                let lo = ramp_parts(peak, next, (1.0 - d) * ts);
                out[0] += ig.v_ce0_ref * up[0] + ig.r_ce_ref * up[1];
                out[4] += di.v_f0_ref * up[2] + di.r_f_ref * up[3];
                out[2] += ig.v_ce0_ref * lo[2] + ig.r_ce_ref * lo[3];
                out[6] += di.v_f0_ref * lo[0] + di.r_f_ref * lo[1];
                if b > 0.0 {
                    out[1] += e(ig.e_on_ref, b);
                    out[7] += e(di.e_rec_ref, b);
                } else {
                    out[3] += e(ig.e_off_ref, -b);
                }
                if peak > 0.0 {
                    out[1] += e(ig.e_off_ref, peak);
                } else {
                    out[3] += e(ig.e_on_ref, -peak);
                    out[5] += e(di.e_rec_ref, -peak);
                }
            }
            b = next;
        }
    }
    out.map(|x| x * t.f_out)
}

/// Mode 3 vs. mode 1 for the B6 inverter `topology/b6-spwm-igbt` (600 V, Î = 100 A, m = 0.9,
/// cos φ = 0.85, 10 kHz, T_j = 125 °C) at f_out = 50 Hz with the R-L load of
/// [`B6Template::from_operating_point`] (R = 2.295 Ω, L = 4.53 mH).
///
/// 1. Against the ripple-resolved estimate [`b6_ripple_estimate`] (independent recursion of
///    the boundary currents with straight segments, on-state drops included): rel 1e-3 per
///    device and loss type (reason: the estimate takes the drops at the period-mean current,
///    neglects the curvature R·ΔI·T_s/L of the segments and splits near the zero crossings by
///    the sign of the mean; observed ≤ 3e-4).
/// 2. Against the mode-1 closed forms (Graovac/Pürschel averaging, `topology/b6-spwm-igbt`,
///    ideal sinusoidal current Î = 100 A without ripple): rel 1e-2 for IGBT conduction and
///    switching and the total, 2e-2 for the diode conduction, 4e-2 for the diode recovery.
///    Reasons (observed: −0.7 %, −0.6 %, −0.7 %, −1.2 %, −2.7 %): the on-state drops act on
///    the load like a square wave of ≈ 0.85 V against the current (fundamental ≈ 4/π·0.85 V of
///    the 270 V phase voltage) plus r·i, which lowers Î by ≈ 0.4 % (≈ 0.8 % in I²); the diode
///    terms are differences of large numbers (1/8 − m·cos φ/(3π) = 0.044) and react about
///    twice as strongly. The diode recovers only at the ripple valley i − ΔI/2 (ΔI ≈ 1.4–3.3 A
///    pp), so its energy drops by ≈ ΔI/(2·Ī) ≈ 2 %; the IGBT turns on at the valley and off at
///    the peak, which nearly cancels for E_on ≈ E_off. The estimate of 1. contains all of these
///    effects.
#[test]
fn b6_mode3_losses_agree_with_mode1() {
    let (op, r) = b6_result(PeriodicMode::Shooting);
    let PeriodicTemplate::B6(t) =
        B6Template::from_operating_point(&op, 50.0, &example_igbt().0, &example_igbt().1)
            .map(PeriodicTemplate::B6)
            .unwrap()
    else {
        unreachable!()
    };
    let est = b6_ripple_estimate(&t);
    let dev = |k: usize| r.losses.devices[k].losses;
    // Leg a: devices 0 (T_a+), 1 (T_a−), 6 (T_a+.diode), 7 (T_a−.diode).
    let got = [
        dev(0).conduction,
        dev(0).switching,
        dev(1).conduction,
        dev(1).switching,
        dev(6).conduction,
        dev(6).switching,
        dev(7).conduction,
        dev(7).switching,
    ];
    let names = [
        "T+ cond", "T+ sw", "T- cond", "T- sw", "D+ cond", "D+ rec", "D- cond", "D- rec",
    ];
    for k in 0..8 {
        assert_rel(names[k], got[k], est[k], 1e-3);
    }
    // Mode-1 values of tests/reference/topology/b6-spwm-igbt/case.json (its oracle.py).
    let (m1_t_cond, m1_t_sw, m1_d_cond, m1_d_rec, m1_total) = (
        36.87591712550096,
        29.708922710487133,
        8.347553619658582,
        8.488263631567753,
        500.52394252328656,
    );
    for k in 0..6 {
        let t = dev(k);
        let d = dev(6 + k);
        assert_rel("igbt cond", t.conduction, m1_t_cond, 1e-2);
        assert_rel("igbt sw", t.switching, m1_t_sw, 1e-2);
        assert_rel("diode cond", d.conduction, m1_d_cond, 2e-2);
        assert_rel("diode rec", d.switching, m1_d_rec, 4e-2);
    }
    assert_rel("total", r.losses.total(), m1_total, 1e-2);
    assert!(r.solution.newton_iterations <= 10);
}

/// Gate phase 0.3: no gate edge falls on the period boundary t = T, so T must be a forced
/// step point (`SwitchingOptions::t_break`), else x0 and the residual would be read up to
/// h_max away from T. h_max = T/7.3 puts no natural grid point on T. Checks:
/// (a) x(T; x0) = x0 for an independent run of one period (scaled 1e-8);
/// (b) time-shift invariance: the PSS with phase 0.3 at t = 0 equals the phase-0 PSS at
///     t = 0.7·T, read by linear interpolation between steps h = T/7.3 of the phase-0 run:
///     rel 1e-5 for i_L, 5e-5 for v_C (reason: interpolation error h²/8·|x″| with
///     h = 1.37 µs; i_L″ = −i_C/(L·C) ≈ 2 A/(22 µH·470 µF) gives 4.5e-5 A = 5e-6 of 9.6 A,
///     v_C″ = v_L/(L·C) ≈ 12 V/(22 µH·470 µF) gives 2.7e-4 V = 2.3e-5 of 12 V; observed
///     1.3e-6 and 1.8e-5). Before the forced breakpoint the error was up to
///     h·di/dt ≈ 2 A, i.e. 20 %.
#[test]
fn gate_phase_off_the_period_boundary() {
    use jouleon_core::circuit::{Circuit, NodeId, Pwm, SwitchingOptions, Waveform};
    let f = 100e3;
    let t = 1.0 / f;
    let buck = |phase: f64| {
        let mut c = Circuit::new();
        let g = NodeId::GROUND;
        let (i, sw, o) = (c.add_node("in"), c.add_node("sw"), c.add_node("out"));
        let pwm = Pwm {
            phase,
            ..Pwm::new(f, 0.25)
        };
        c.voltage_source("V_in", i, g, Waveform::Dc { value: 48.0 })
            .switch("HS", i, sw, 0.0, 1e9, pwm.clone())
            .switch("LS", sw, g, 0.0, 1e9, pwm.complement())
            .inductor("L", sw, o, 22e-6, 8.0)
            .capacitor("C", o, g, 470e-6, 12.0)
            .resistor("R", o, g, 1.2);
        c
    };
    let o = opts(PeriodicMode::Shooting, t / 7.3);
    let c3 = buck(0.3);
    let s3 = periodic_steady_state(&c3, t, None, &o).unwrap();
    let one = c3
        .switching_transient(
            &SwitchingOptions {
                t_break: t,
                ..SwitchingOptions::new(t, t / 7.3)
            },
            Some(&s3.x0),
        )
        .unwrap();
    for (a, b) in s3.x0.iter().zip(&one.final_state) {
        assert!(
            (a - b).abs() <= 1e-8 * a.abs().max(1.0),
            "{:?} vs {:?}",
            s3.x0,
            one.final_state
        );
    }
    assert!(s3.residual <= 1e-9);
    let c0 = buck(0.0);
    let s0 = periodic_steady_state(&c0, t, None, &o).unwrap();
    let w = &s0.waveforms;
    let i_l = w.value_at(w.current(&c0, "L").unwrap(), 0.7 * t);
    let v_c = w.value_at(&w.voltage(c0.node("out").unwrap()), 0.7 * t);
    assert_rel("i_L(0.7 T)", s3.x0[0], i_l, 1e-5);
    assert_rel("v_C(0.7 T)", s3.x0[1], v_c, 5e-5);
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

/// A pulse source whose edges fall on the ends of the period (delay + width = period), in floating point
/// a hair before or after them: 60 V, then 6 V for half a period each at L and R with T/2 = 2·L/R. At the end
/// of the period the current is lowest: i = (6 + 60·q)/(1 + q)/R with q = e^(−2).
#[test]
fn a_pulse_edge_at_the_end_of_the_period() {
    for (delay, period) in [(5e-3, 1e-2), (3e-6, 6e-6), (0.7e-4, 1.4e-4)] {
        let (r, l) = (1.0, period / 4.0);
        let mut c = Circuit::new();
        let (a, b) = (c.add_node("a"), c.add_node("b"));
        let v = Waveform::Pulse {
            v_low: 60.0,
            v_high: 6.0,
            delay,
            width: period - delay,
            period,
        };
        c.voltage_source("V", a, NodeId::GROUND, v);
        c.inductor("L", a, b, l, 0.0);
        c.resistor("R", b, NodeId::GROUND, r);
        for mode in [PeriodicMode::Shooting, PeriodicMode::BruteForce] {
            let opts = PeriodicOptions::new(mode, period / 1e3);
            let s = periodic_steady_state(&c, period, None, &opts).unwrap();
            let q = (-2.0f64).exp();
            let min = (6.0 + 60.0 * q) / (1.0 + q);
            // The steps do not land on the edge of a source: up to 0.6 % at this step length.
            assert!((s.x0[0] - min).abs() < 1e-2 * min, "{} != {min}", s.x0[0]);
        }
    }
}
