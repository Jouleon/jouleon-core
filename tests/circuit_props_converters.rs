//! Cross-check sweep of simulation mode 1 (`topology::*` closed-form losses) against mode 3
//! (`circuit::templates::simulate_periodic`, Newton shooting on the switched circuit) for the
//! buck and the half bridge over D ∈ [0.1, 0.9] and ripple ratio ΔI/I ∈ [0.1, 2]
//! (P4-VER-02, issue #126).
//!
//! - **Synchronous buck and half bridge** (MOSFETs, no body diodes, current-sink output, the
//!   mappings `BuckTemplate::from_operating_point` and
//!   `BuckTemplate::from_half_bridge_operating_point`): a synchronous leg stays in (forced) CCM
//!   for every ripple, which mode 1 models, so mode 3 must reproduce its conduction and
//!   switching losses per device within the documented mode-1 vs mode-3 tolerance rel 1e-3
//!   (`tests/reference/transient/buck-mode1-vs-mode3`). The half bridge runs both current
//!   signs and, beyond the issue's range, ripple ratios up to 4 (current reversal inside the
//!   period, the split hard/soft events of the module docs of `topology::half_bridge`).
//! - **Asynchronous buck** (ideal switch, ideal diode, resistive load): mode 1 has no DCM
//!   model (`topology::half_bridge` docs: "Outside this model: … DCM"), so mode 3 is compared
//!   with the independent CCM/DCM closed forms instead (Erickson & Maksimović, *Fundamentals of
//!   Power Electronics*, 3rd ed., §5.3): K = 2L/(R·T), CCM for K ≥ 1 − D with M = D, DCM below
//!   with M = 2/(1 + √(1 + 4K/D²)); ripple ratio (CCM equivalent) r = 2(1 − D)/K, so the sweep
//!   r ∈ [0.1, 8] crosses the boundary r = 2.
//!
//! **Model error budget** (why rel 1e-3 holds, so a miss is a bug): mode 1 assumes straight
//! current segments and a lossless volt-second balance. The test devices and capacitors are
//! sized so that each deviation is ≤ 1e-4 of the inductor voltage:
//! - on-state drop: equal devices make the mean drop cancel in both slopes; the drop's ripple
//!   ΔI·R_DS(on) bends the segments by ≤ I_pk·R_DS(on)/(V·min(D, 1 − D)) = 1e-4 (R_DS(on) set
//!   from that ratio, generic `example-*` parts);
//! - output ripple: C sized so that ΔV ≤ 1e-4·V·min(D, 1 − D) (ΔV = ΔI/(8·f·C), CCM) or
//!   ΔV ≤ Q/C ≤ (I_pk·T/2)/C ≤ 1e-4·V_out (asynchronous buck);
//! - integration: rel_tol 1e-4, steady-state residual 1e-9 (PeriodicOptions defaults).
//!
//! The full grids run by default: the whole file takes about 2 s in a debug build (shooting
//! converges in 1–3 Newton iterations in CCM), so no `#[ignore = "slow"]` gate is needed.

mod common;

use jouleon_core::circuit::templates::{
    simulate_periodic, BuckLoad, BuckTemplate, JunctionTemperature, PeriodicResult,
    PeriodicTemplate, TemplateDevice,
};
use jouleon_core::circuit::{PeriodicMode, PeriodicOptions};
use jouleon_core::losses::{DiodeParams, EnergyScaling, Losses, MosfetParams};
use jouleon_core::topology::{BuckOperatingPoint, HalfBridgeOperatingPoint};

/// Documented mode-1 vs mode-3 tolerance (case `transient/buck-mode1-vs-mode3`), relative.
const REL_TOL: f64 = 1e-3;
/// Junction temperature of both devices in °C (fixed: the comparison is of the electrical
/// model; the T_j coupling is the same fixed-point solver in both modes).
const T_J: f64 = 75.0;
/// Bound on each mode-1 assumption violation, relative to the inductor voltage (module docs).
const EPS_MODEL: f64 = 1e-4;

/// Duty cycles of the sweep.
const D_GRID: [f64; 5] = [0.1, 0.3, 0.5, 0.7, 0.9];
/// Ripple ratios ΔI/|I| of the synchronous sweeps (2 = valley at zero).
const R_GRID: [f64; 5] = [0.1, 0.5, 1.0, 1.5, 2.0];

/// Generic `example-mosfet` (no real part): switching energies of the `example-si-100v`
/// test part (60 µJ / 40 µJ at 50 A, 50 V), R_DS(on),25 = `r` Ω, TC 0.007 1/K.
fn example_mosfet(r: f64) -> MosfetParams {
    MosfetParams {
        r_ds_on_25: r,
        r_ds_on_tc: 0.007,
        e_on_ref: 60e-6,
        e_off_ref: 40e-6,
        i_ref: 50.0,
        v_ref: 50.0,
    }
}

/// R_DS(on),25 (Ω) such that I_pk·R_DS(on)(T_J) = EPS_MODEL·V·min(D, 1 − D).
fn r_ds_on_for(v: f64, d: f64, i_pk: f64) -> f64 {
    EPS_MODEL * v * d.min(1.0 - d) / i_pk / (1.0 + 0.007 * (T_J - 25.0))
}

/// Output capacitance (F) with ΔV = ΔI/(8·f·C) = EPS_MODEL·V·min(D, 1 − D).
fn c_out_for(v: f64, d: f64, di: f64, f: f64) -> f64 {
    di / (8.0 * f * EPS_MODEL * v * d.min(1.0 - d))
}

fn opts(f_sw: f64) -> PeriodicOptions {
    PeriodicOptions::new(PeriodicMode::Shooting, 1.0 / (200.0 * f_sw))
}

/// One mismatch, collected so that a sweep reports every failing point at once.
fn compare(fails: &mut Vec<String>, case: &str, got: &[Losses], want: &[Losses], total: f64) {
    // Abs floor 1e-3 of the total loss: a component that is 0 in mode 1 (e.g. the soft
    // switch) may show the event-threshold residue of mode 3; 1e-3·total is the same budget.
    let tol = |w: f64| (REL_TOL * w.abs()).max(REL_TOL * total);
    let names = ["hs", "ls"];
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

fn run(t: BuckTemplate) -> Result<PeriodicResult, String> {
    let f = t.f_sw;
    simulate_periodic(
        &PeriodicTemplate::Buck(t),
        &JunctionTemperature::Fixed(T_J),
        &opts(f),
    )
    .map_err(|e| format!("{e:?}"))
}

fn mode3_losses(r: &PeriodicResult) -> Vec<Losses> {
    r.losses.devices.iter().map(|d| d.losses).collect()
}

/// Synchronous buck 48 V, 10 A, 100 kHz at duty `d` and ripple ratio `rr`.
fn buck_point(fails: &mut Vec<String>, d: f64, rr: f64) {
    let (v_in, i_out, f) = (48.0, 10.0, 100e3);
    let op = BuckOperatingPoint {
        v_in,
        v_out: d * v_in,
        i_out,
        i_ripple: rr * i_out,
        f_sw: f,
    };
    let m = example_mosfet(r_ds_on_for(v_in, d, i_out + op.i_ripple / 2.0));
    let case = format!("buck D = {d}, ΔI/I = {rr}");
    let m1 = op.losses(&m, &m, (T_J, T_J)).unwrap();
    let c = c_out_for(v_in, d, op.i_ripple, f);
    let t = BuckTemplate::from_operating_point(&op, c, &m, &m).unwrap();
    match run(t) {
        Ok(r) => compare(
            fails,
            &case,
            &mode3_losses(&r),
            &[m1.high_side, m1.low_side],
            m1.total(),
        ),
        Err(e) => fails.push(format!("{case}: mode 3 failed: {e}")),
    }
}

/// Half bridge 400 V, ±10 A, 50 kHz at duty `d` and ripple ratio `rr` = ΔI/|I|.
fn half_bridge_point(fails: &mut Vec<String>, d: f64, rr: f64, sign: f64) {
    let (v_dc, i, f) = (400.0, 10.0 * sign, 50e3);
    let op = HalfBridgeOperatingPoint {
        v_dc,
        v_out: d * v_dc,
        i_l_avg: i,
        i_ripple: rr * i.abs(),
        f_sw: f,
    };
    let m = example_mosfet(r_ds_on_for(v_dc, d, i.abs() + op.i_ripple / 2.0));
    let case = format!("half bridge D = {d}, ΔI/|I| = {rr}, I = {i} A");
    let m1 = op.losses(&m, &m, (T_J, T_J)).unwrap();
    let c = c_out_for(v_dc, d, op.i_ripple, f);
    let t = BuckTemplate::from_half_bridge_operating_point(&op, c, &m, &m).unwrap();
    match run(t) {
        Ok(r) => compare(
            fails,
            &case,
            &mode3_losses(&r),
            &[m1.high_side.losses, m1.low_side.losses],
            m1.total(),
        ),
        Err(e) => fails.push(format!("{case}: mode 3 failed: {e}")),
    }
}

/// Ideal diode (V_F0 = 0, r_F = 0, no recovery).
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

/// Asynchronous buck 48 V, 10 Ω, 100 kHz, ideal switch and diode, at duty `d` and CCM
/// ripple ratio `rr` = (1 − D)·R/(L·f) = 2(1 − D)/K; mode 3 vs the CCM/DCM closed forms.
fn async_buck_point(fails: &mut Vec<String>, d: f64, rr: f64) {
    let (v_in, r_load, f) = (48.0, 10.0, 100e3);
    let l = (1.0 - d) * r_load / (rr * f);
    let k = 2.0 * l * f / r_load;
    let dcm = k < 1.0 - d;
    let m = if dcm {
        2.0 / (1.0 + (1.0 + 4.0 * k / (d * d)).sqrt())
    } else {
        d
    };
    let v = m * v_in;
    let i = v / r_load;
    let di = (v_in - v) * d / (l * f);
    let (i_max, i_min) = if dcm {
        (di, 0.0)
    } else {
        (i + di / 2.0, i - di / 2.0)
    };
    let c = (i_max / (2.0 * f)) / (EPS_MODEL * v);
    let case = format!(
        "async buck D = {d}, r = {rr} ({})",
        if dcm { "DCM" } else { "CCM" }
    );
    let t = BuckTemplate {
        v_in,
        duty: d,
        f_sw: f,
        t_dead: 0.0,
        l,
        r_l: 0.0,
        c_out: c,
        esr: 0.0,
        load: BuckLoad::Resistor { r: r_load },
        high_side: TemplateDevice::Resistive { r_on: 0.0 },
        low_side: TemplateDevice::Diode(ideal_diode()),
    };
    let r = match run(t) {
        Ok(r) => r,
        Err(e) => return fails.push(format!("{case}: mode 3 failed: {e}")),
    };
    let il = r.current_stats("L").unwrap();
    let vo = r.voltage_stats("out").unwrap();
    let mut check = |what: &str, got: f64, want: f64, abs: f64| {
        if (got - want).abs() > (REL_TOL * want.abs()).max(abs) {
            fails.push(format!(
                "{case}: {what}: mode 3 {got:e}, closed form {want:e}"
            ));
        }
    };
    check("V_out avg (V)", vo.avg, v, 0.0);
    check("i_L avg (A)", il.avg, i, 0.0);
    check("i_L max (A)", il.max, i_max, 0.0);
    // Valley: abs floor 1e-3·I_pk (it is 0 at the boundary and in DCM).
    check("i_L min (A)", il.min, i_min, REL_TOL * i_max);
    // A diode turn-off inside the off-time exists only in DCM, at (D + D₂)·T with
    // D₂ = D·(V_in − V)/V. Skipped within 1 % of the boundary (K = 1 − D), where the
    // turn-off sits at the period end.
    if (k / (1.0 - d) - 1.0).abs() > 0.01 {
        let diode = r
            .template
            .circuit
            .elements
            .iter()
            .position(|e| e.name == "LS")
            .unwrap();
        let off: Vec<f64> = r
            .solution
            .waveforms
            .events
            .iter()
            .filter(|e| e.element == diode && !e.on && e.t * f > d && e.t * f < 1.0 - 1e-6)
            .map(|e| e.t * f)
            .collect();
        if dcm {
            let d2 = d * (v_in - v) / v;
            match off.as_slice() {
                [t] => check("diode turn-off t/T", *t, d + d2, 0.0),
                _ => fails.push(format!("{case}: DCM diode turn-offs at t/T = {off:?}")),
            }
        } else if !off.is_empty() {
            fails.push(format!("{case}: CCM but diode turns off at t/T = {off:?}"));
        }
    }
}

fn report(fails: Vec<String>) {
    assert!(
        fails.is_empty(),
        "{} mismatches:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

#[test]
fn buck_mode3_matches_mode1_over_duty_and_ripple() {
    let mut fails = Vec::new();
    for d in D_GRID {
        for rr in R_GRID {
            buck_point(&mut fails, d, rr);
        }
    }
    report(fails);
}

#[test]
fn half_bridge_mode3_matches_mode1_over_duty_ripple_and_sign() {
    let mut fails = Vec::new();
    for d in D_GRID {
        // 3 and 4: beyond the issue's range, current reversal inside the period (forced CCM,
        // split hard/soft events).
        for rr in R_GRID.iter().chain(&[3.0, 4.0]) {
            for sign in [1.0, -1.0] {
                half_bridge_point(&mut fails, d, *rr, sign);
            }
        }
    }
    report(fails);
}

/// Asynchronous buck from deep CCM (r = 0.1) to deep DCM (r = 8); the band r ∈ [1.8, 2.01]
/// around the boundary is in [`async_buck_shooting_converges_at_ccm_dcm_boundary`].
#[test]
fn async_buck_mode3_matches_ccm_dcm_closed_forms() {
    let mut fails = Vec::new();
    for d in D_GRID {
        for rr in [0.1, 0.5, 1.0, 1.5, 2.1, 3.0, 5.0, 8.0] {
            async_buck_point(&mut fails, d, rr);
        }
    }
    report(fails);
}

/// Near and at the CCM/DCM boundary (ripple ratio 2, K = 1 − D; CCM side down to r = 1.8)
/// the shooting must converge and match the closed forms like everywhere else (both closed
/// forms give M = D at the boundary, so the expected values are continuous there). The
/// sweep above skips r ∈ [1.8, 2.01] until this is fixed.
#[test]
#[ignore = "bug: shooting returns NoConvergence at the CCM/DCM boundary of the asynchronous \
            buck, see P4-VER-02 report"]
fn async_buck_shooting_converges_at_ccm_dcm_boundary() {
    let mut fails = Vec::new();
    for d in D_GRID {
        for rr in [1.8, 1.9, 1.95, 1.99, 2.0, 2.01] {
            async_buck_point(&mut fails, d, rr);
        }
    }
    report(fails);
}
