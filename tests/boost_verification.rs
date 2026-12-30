//! Verification of the boost converter (V23-CORE-02, issue #234).
//!
//! Independent references:
//!
//! - **Erickson & Maksimović, *Fundamentals of Power Electronics*, 3rd ed.**, ch. 2 and 5:
//!   CCM conversion ratio M = 1/(1 − D); CCM/DCM boundary K_crit = D(1 − D)² with
//!   K = 2L/(R·T); DCM conversion ratio M = (1 + √(1 + 4D²/K))/2. The mode-3 template with
//!   ideal components and a resistive load must reproduce the output voltage of these closed
//!   forms on both sides of the boundary (`erickson_*`).
//! - **Mode 1 vs mode 3**: the closed-form losses of `topology::boost` against the losses
//!   from the simulated waveforms of `BoostTemplate`, for the synchronous boost (CCM and
//!   forced CCM) and the diode boost (CCM and DCM), within the documented mode-1 vs mode-3
//!   tolerance rel 1e-3 (see `circuit_props_converters.rs` for the error budget: each model
//!   deviation is kept at about 1e-4 of the inductor voltage).

use jouleon_core::circuit::templates::{
    simulate_periodic, BoostTemplate, BuckLoad, JunctionTemperature, PeriodicResult,
    PeriodicTemplate, TemplateDevice,
};
use jouleon_core::circuit::{PeriodicMode, PeriodicOptions};
use jouleon_core::losses::{DiodeParams, EnergyScaling, Losses, MosfetParams};
use jouleon_core::topology::{BoostMode, BoostOperatingPoint, BoostRectifier};

/// Documented mode-1 vs mode-3 tolerance (case `transient/buck-mode1-vs-mode3`), relative.
const REL_TOL: f64 = 1e-3;
/// Junction temperature of all devices in °C (fixed).
const T_J: f64 = 75.0;
/// Bound on each mode-1 assumption violation, relative to the inductor voltage.
const EPS_MODEL: f64 = 1e-4;

fn opts(f_sw: f64) -> PeriodicOptions {
    PeriodicOptions::new(PeriodicMode::Shooting, 1.0 / (200.0 * f_sw))
}

fn run(t: BoostTemplate) -> Result<PeriodicResult, String> {
    let f = t.f_sw;
    simulate_periodic(
        &PeriodicTemplate::Boost(t),
        &JunctionTemperature::Fixed(T_J),
        &opts(f),
    )
    .map_err(|e| format!("{e:?}"))
}

/// Generic `example-mosfet` (no real part): E_on/E_off of `example-si-100v` (60/40 µJ at
/// 50 A, 50 V), R_DS(on),25 = `r` Ω, TC 0.007 1/K.
fn example_mosfet(r: f64) -> MosfetParams {
    MosfetParams {
        r_ds_on_25: r,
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

/// Generic example diode: linear recovery energy 30 µJ at 10 A / 50 V, V_F0 = `v_f0`,
/// r_F = `r_f`, no temperature dependence.
fn example_diode(v_f0: f64, r_f: f64) -> DiodeParams {
    DiodeParams {
        t_j_ref: 25.0,
        v_f0_ref: v_f0,
        v_f0_tc: 0.0,
        r_f_ref: r_f,
        r_f_tc: 0.0,
        e_rec_ref: 30e-6,
        recovery: None,
        e_scaling: EnergyScaling::linear(10.0, 50.0, 25.0),
    }
}

/// Smaller of the two inductor voltages of a CCM period, V_in (on-time) and V_out − V_in
/// (off-time), in V.
fn v_inductor_min(op: &BoostOperatingPoint) -> f64 {
    op.v_in.min(op.v_out - op.v_in)
}

/// R_DS(on),25 (Ω) such that I_pk·R_DS(on)(T_J) = EPS_MODEL·min(V_in, V_out − V_in).
fn r_ds_on_for(op: &BoostOperatingPoint, i_pk: f64) -> f64 {
    EPS_MODEL * v_inductor_min(op) / i_pk / (1.0 + 0.007 * (T_J - 25.0))
}

fn mode3_losses(r: &PeriodicResult) -> Vec<Losses> {
    r.losses.devices.iter().map(|d| d.losses).collect()
}

fn compare(fails: &mut Vec<String>, case: &str, got: &[Losses], want: &[Losses], total: f64) {
    // Abs floor 1e-3 of the total: a component that is 0 in mode 1 may show the event
    // threshold residue of mode 3; same budget as circuit_props_converters.rs.
    let tol = |w: f64| (REL_TOL * w.abs()).max(REL_TOL * total);
    let names = ["rectifier", "low side"];
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        for (part, gv, wv) in [
            ("conduction", g.conduction, w.conduction),
            ("switching", g.switching, w.switching),
        ] {
            if (gv - wv).abs() > tol(wv) || !gv.is_finite() {
                fails.push(format!(
                    "{case}: {} {part}: mode 3 {gv:e} W, mode 1 {wv:e} W, rel {:e}",
                    names[k],
                    (gv - wv).abs() / wv.abs().max(total)
                ));
            }
        }
    }
}

/// Mean output voltage in V of the ideal boost (resistive switch r_on = 0, ideal diode) with
/// load `r_load` Ω, inductance `l` H and duty `d` at 100 kHz from 12 V; the output
/// capacitor is large so that ΔV/V ≤ 1e-4.
fn ideal_boost_v_out(d: f64, l: f64, r_load: f64) -> f64 {
    let f = 100e3;
    let t = BoostTemplate {
        v_in: 12.0,
        duty: d,
        f_sw: f,
        t_dead: 0.0,
        l,
        r_l: 0.0,
        c_out: 5e-3,
        esr: 0.0,
        load: BuckLoad::Resistor { r: r_load },
        high_side: TemplateDevice::Diode(example_diode(0.0, 0.0)),
        low_side: TemplateDevice::Resistive { r_on: 0.0 },
    };
    let r = run(t).unwrap();
    r.voltage_stats("out").unwrap().avg
}

#[test]
fn erickson_ccm_conversion_ratio_and_dcm_boundary() {
    // D = 0.5, R = 24 Ω, 100 kHz: K = 2·L·f/R, K_crit = D(1 − D)² = 0.125, so the boundary
    // is at L = K_crit·R/(2f) = 15 µH.
    let (d, r, f) = (0.5_f64, 24.0, 100e3);
    let k_crit = d * (1.0 - d).powi(2);
    let l_crit = k_crit * r / (2.0 * f);
    assert!((l_crit - 15e-6).abs() < 1e-18);
    for (l, label) in [(l_crit * 2.0, "CCM"), (l_crit * 4.0, "deep CCM")] {
        // K > K_crit: M = 1/(1 − D) = 2 independent of the load.
        let v = ideal_boost_v_out(d, l, r);
        assert!((v - 24.0).abs() < 24.0 * 2e-4, "{label}: {v}");
    }
    for k_over in [0.5, 0.25, 0.1] {
        // K = k_over·K_crit: M = (1 + √(1 + 4D²/K))/2.
        let k = k_over * k_crit;
        let l = k * r / (2.0 * f);
        let m = 0.5 * (1.0 + (1.0 + 4.0 * d * d / k).sqrt());
        let v = ideal_boost_v_out(d, l, r);
        assert!(
            (v - 12.0 * m).abs() < 12.0 * m * 2e-4,
            "K/K_crit = {k_over}: V_out {v} V vs closed form {} V",
            12.0 * m
        );
    }
    // Just below the boundary M is already above 1/(1 − D) and continuous at K_crit.
    let l = l_crit * 0.98;
    let k = 0.98 * k_crit;
    let m = 0.5 * (1.0 + (1.0 + 4.0 * d * d / k).sqrt());
    assert!(m > 2.0 && m < 2.02);
    let v = ideal_boost_v_out(d, l, r);
    assert!(
        (v - 12.0 * m).abs() < 12.0 * m * 2e-4,
        "{v} vs {}",
        12.0 * m
    );
}

#[test]
fn erickson_dcm_duty_of_mode_1_reproduces_the_requested_output_voltage() {
    // Mode-1 → mode-3 mapping in DCM: the duty of BoostOperatingPoint::waveform follows
    // D = √(K·M·(M − 1)); a current-sink load must then give V_out = 48 V in mode 3.
    let op = BoostOperatingPoint {
        v_in: 12.0,
        v_out: 48.0,
        i_out: 0.25,
        i_ripple: 4.0,
        f_sw: 200e3,
    };
    let w = op.waveform(false).unwrap();
    assert_eq!(w.mode, BoostMode::Dcm);
    let k = 2.0 * op.inductance().unwrap() * op.f_sw / (op.v_out / op.i_out);
    let m = 4.0;
    assert!((w.duty - (k * m * (m - 1.0)).sqrt()).abs() < 1e-12);
    let diode = BoostRectifier::Diode(example_diode(0.0, 0.0));
    let sw = MosfetParams {
        r_ds_on_25: 1e-6,
        ..example_mosfet(0.0)
    };
    let t = BoostTemplate::from_operating_point(&op, 20e-6, &diode, &sw).unwrap();
    let r = run(t).unwrap();
    let v = r.voltage_stats("out").unwrap().avg;
    assert!((v - 48.0).abs() < 48.0 * 2e-3, "{v}");
}

/// Mode 1 vs mode 3 of one boost point; `rectifier` selects the model.
fn point(fails: &mut Vec<String>, case: &str, op: &BoostOperatingPoint, rect: &BoostRectifier) {
    let i_pk = op
        .waveform(matches!(rect, BoostRectifier::Synchronous(_)))
        .unwrap()
        .i_peak;
    // Mode 3 needs the device drops small against the inductor voltage (module docs); the
    // diode's r_F gets the same budget (its V_F0 is tested separately).
    let r = r_ds_on_for(op, i_pk);
    let m = example_mosfet(r);
    let low = m.clone();
    let rect = match rect {
        BoostRectifier::Synchronous(_) => BoostRectifier::Synchronous(m),
        BoostRectifier::Diode(d) => BoostRectifier::Diode(DiodeParams {
            r_f_ref: r,
            ..d.clone()
        }),
    };
    let m1 = op.losses(&rect, &low, (T_J, T_J)).unwrap();
    // Output ripple: ΔV ≤ EPS_MODEL·V_out (charge I_pk·T per period).
    let c = i_pk / op.f_sw / (EPS_MODEL * op.v_out);
    let t = BoostTemplate::from_operating_point(op, c, &rect, &low).unwrap();
    match run(t) {
        Ok(r) => compare(
            fails,
            case,
            &mode3_losses(&r),
            &[m1.high_side, m1.low_side],
            m1.total(),
        ),
        Err(e) => fails.push(format!("{case}: mode 3 failed: {e}")),
    }
}

#[test]
fn synchronous_boost_mode_1_equals_mode_3_in_ccm_and_forced_ccm() {
    let mut fails = Vec::new();
    // V_out = V_in/(1 − D); ripple ratio ΔI/I_L from 0.1 to 4 (beyond 2 the valley is
    // negative: forced CCM, the rectifier turns off hard at |I_v|).
    for d in [0.2, 0.4, 0.6, 0.8] {
        for rr in [0.1, 0.5, 1.0, 1.9, 2.1, 3.0] {
            let v_in = 12.0;
            let i_l = 20.0;
            let op = BoostOperatingPoint {
                v_in,
                v_out: v_in / (1.0 - d),
                i_out: i_l * (1.0 - d),
                i_ripple: rr * i_l,
                f_sw: 100e3,
            };
            let case = format!("sync boost D = {d}, ΔI/I_L = {rr}");
            point(
                &mut fails,
                &case,
                &op,
                &BoostRectifier::Synchronous(example_mosfet(0.0)),
            );
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn diode_boost_mode_1_equals_mode_3_in_ccm_and_dcm() {
    let mut fails = Vec::new();
    // Ripple ratio ΔI/I_L from 0.1 to 4: above 2 the diode boost runs in DCM (the mode-1
    // DCM branch); the boundary rr = 2 itself is a kink of the waveform (valley exactly 0)
    // where the shooting Newton step does not converge, so 1.9 and 2.1 bracket it. V_F0 = 0:
    // the diode drop would disturb the volt-second balance of the mode-3 circuit.
    for d in [0.2, 0.5, 0.8] {
        for rr in [0.1, 1.0, 1.9, 2.1, 2.5, 4.0, 8.0] {
            let v_in = 12.0;
            let i_l = 20.0;
            let op = BoostOperatingPoint {
                v_in,
                v_out: v_in / (1.0 - d),
                i_out: i_l * (1.0 - d),
                i_ripple: rr * i_l,
                f_sw: 100e3,
            };
            let w = op.waveform(false).unwrap();
            assert_eq!(w.mode == BoostMode::Dcm, rr > 2.0, "D = {d}, rr = {rr}");
            let case = format!("diode boost D = {d}, ΔI/I_L = {rr}");
            point(
                &mut fails,
                &case,
                &op,
                &BoostRectifier::Diode(example_diode(0.0, 0.0)),
            );
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn diode_forward_voltage_adds_v_f0_times_the_load_current() {
    // CCM, V_F0 = 0.5 V: the diode average current is I_out exactly (charge balance), so
    // mode 1 and mode 3 both give V_F0·I_out + r_F·I_rms² (hand value for the V_F0 term:
    // 0.5 V · 5 A = 2.5 W).
    let op = BoostOperatingPoint {
        v_in: 12.0,
        v_out: 48.0,
        i_out: 5.0,
        i_ripple: 4.0,
        f_sw: 200e3,
    };
    let d = example_diode(0.5, 0.0);
    let low = example_mosfet(1e-4);
    let m1 = op
        .losses(&BoostRectifier::Diode(d.clone()), &low, (T_J, T_J))
        .unwrap();
    assert!((m1.high_side.conduction - 2.5).abs() < 1e-12);
    let t =
        BoostTemplate::from_operating_point(&op, 100e-6, &BoostRectifier::Diode(d), &low).unwrap();
    let r = run(t).unwrap();
    let p = r.losses.devices[0].losses.conduction;
    assert!((p - 2.5).abs() < 2.5 * REL_TOL, "{p}");
}

/// Ripple from the inductance (V23-AI-02): during the on-time D_c·T the inductor sees V_in,
/// so ΔI = V_in·D_c/(L·f_sw) (Erickson & Maksimović, 3rd ed., ch. 2, boost inductor
/// ripple). 12 V → 48 V at 200 kHz: D_c = 1 − 12/48 = 0.75; L = 11.25 µH gives
/// ΔI = 12·0.75/(11.25e-6·2e5) = 4 A, and L = 22.5 µH half of it.
#[test]
fn ripple_from_inductance_closed_form() {
    let di = BoostOperatingPoint::ripple_from_inductance(12.0, 48.0, 11.25e-6, 2e5).unwrap();
    assert!((di - 4.0).abs() < 1e-12, "{di}");
    let op = BoostOperatingPoint::from_inductance(12.0, 48.0, 5.0, 22.5e-6, 2e5).unwrap();
    assert!((op.i_ripple - 2.0).abs() < 1e-12, "{op:?}");
    // The inverse of `inductance`.
    assert!((op.inductance().unwrap() - 22.5e-6).abs() < 1e-18);
    let f = BoostOperatingPoint::from_ripple_or_inductance;
    // Both given and consistent (within the relative 1e-3): the ripple is used.
    let op = f(12.0, 48.0, 5.0, 2e5, Some(4.002), Some(11.25e-6)).unwrap();
    assert_eq!(op.i_ripple, 4.002);
    // Both given and inconsistent, neither given, bad inductance: errors.
    for r in [
        f(12.0, 48.0, 5.0, 2e5, Some(2.0), Some(11.25e-6)),
        f(12.0, 48.0, 5.0, 2e5, None, None),
        f(12.0, 48.0, 5.0, 2e5, None, Some(0.0)),
        f(12.0, 48.0, 5.0, 2e5, None, Some(f64::NAN)),
        f(48.0, 12.0, 5.0, 2e5, None, Some(1e-6)),
    ] {
        assert!(
            matches!(r, Err(jouleon_core::Error::InvalidParameter(_))),
            "{r:?}"
        );
    }
    let e = f(12.0, 48.0, 5.0, 2e5, Some(2.0), Some(11.25e-6)).unwrap_err();
    assert!(e.to_string().contains("disagree"), "{e}");
}
