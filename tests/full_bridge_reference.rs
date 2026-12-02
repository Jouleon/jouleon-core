//! Verification of the phase-shifted full bridge (V23-CORE-04, issue #236): simulation mode 1
//! (`topology::full_bridge`, piecewise-linear closed forms) against mode 3
//! (`circuit::templates::FullBridgeTemplate`, Newton shooting on the switched circuit with a
//! two-winding transformer), plus closed forms checked on the mode-3 waveforms.
//!
//! Closed forms (Sabate et al., "Design considerations for high-voltage high-power
//! full-bridge zero-voltage-switched PWM converter", APEC 1990; Mohan, Undeland & Robbins,
//! *Power Electronics*, 3rd ed., ch. 10; Erickson & Maksimović, *Fundamentals of Power
//! Electronics*, 3rd ed., ch. 3 and 6):
//! - duty-cycle loss: the commutation of the secondary current through the leakage lasts
//!   t_c = 2·L_lk·I_v/(n·V_in − L_lk·m_f) with the falling slope m_f = ΔI/((1 − D_eff)·T_h)
//!   (the textbook ΔD = 4·L_lk·f_sw·I_out/(n·V_in) for ΔI → 0);
//! - output voltage V_o = D_eff·V_in/n (volt-second balance of L_out), less the averaged
//!   on-state drops of the conducting devices (Erickson & Maksimović ch. 3):
//!   2·R_SR·I_out on the secondary all period, 2·R_DS(on)·I_out/n on the primary during D_eff,
//!   referred to the secondary by 1/n;
//! - output inductor ripple: mode 1 takes the falling slope V_o/L_o over (1 − D_eff)·T_h. In
//!   the circuit the secondary leakage L_lk/n² is in series with L_o whenever only one diode
//!   pair conducts (power transfer and freewheeling: the primary is driven or shorted, so the
//!   winding current is the inductor current); only during the commutation (all four diodes
//!   on) does L_o alone see the rectifier voltage of 0. So
//!   ΔI = V_fw·(t_f/(L_o + L_lk/n²) + t_c/L_o) with t_f = (1 − D)·T_h and V_fw = V_o plus the
//!   rectifier drop 2·R_SR·I_out.
//!
//! **Model error budget** (why the tolerances hold, so a miss is a bug). Mode 1 assumes ideal
//! voltages, a magnetizing current of zero and straight current segments with the slopes
//! above. The test circuit keeps the small effects small:
//! - magnetizing current: L_m = 1e5·L_lk, peak V_in·D·T_h/(2·L_m) ≈ 1 mA, 2e-4 of I_out/n;
//! - output ripple: C_out for ΔV = 1e-4·V_o (ΔV = ΔI/(16·f_sw·C) at the ripple frequency
//!   2·f_sw);
//! - on-state drops (R_DS(on),25 = 20 mΩ primary, 2 mΩ synchronous rectifier, TC 0.007 1/K):
//!   in the output voltage (corrected above) and in the slopes (≤ 0.2 V of 50 V or more);
//! - leakage in series with L_o: mode 1 neglects it, which shifts its peak and valley
//!   currents by ε·ΔI/2 with ε = L_lk/(n²·L_o + L_lk) (1 % at the registry default point,
//!   3.7 % at the second point: 0.5 % of the peak current). This is the main mode-1 error,
//!   and it shows in the turn-off currents, so in the switching losses;
//! - rectifier snubber (R_sn–C_sn of `FULL_BRIDGE_SNUBBER_RING`, which the solver needs): at
//!   the leading-leg transition the voltage of its resistor drives the rectifier voltage a
//!   little below 0, so the idle diode pair conducts a few hundred mA for under a µs. The
//!   winding current, and so the primary current, falls that much below the inductor current
//!   (−0.2 % primary RMS at the default point);
//! - integration: rel_tol 1e-4; steady state ss_tol 1e-7 and loss_tol 1e-5. The ideal-diode
//!   events of the four rectifier diodes leave a period-to-period noise of about 1e-9 of the
//!   state, so the defaults 1e-9 and 1e-6 are not reached reliably; 1e-7 is still far below
//!   the tolerances here.
//!
//! Tolerances: losses rel 1e-2 (the series-leakage and snubber effects add up to 0.6 %),
//! waveforms rel 5e-3 (each closed form above includes its first-order effect).

mod common;

use std::sync::OnceLock;

use common::assert_close;
use jouleon_core::circuit::templates::{
    simulate_periodic, FullBridgeTemplate, JunctionTemperature, PeriodicResult, PeriodicTemplate,
    TemplateDevice,
};
use jouleon_core::circuit::{PeriodicMode, PeriodicOptions};
use jouleon_core::losses::MosfetParams;
use jouleon_core::topology::{synchronous_rectifier, FullBridgeLosses, FullBridgeOperatingPoint};

/// Mode-1 vs mode-3 tolerance on the device losses (module docs), relative.
const REL_LOSSES: f64 = 1e-2;
/// Tolerance of the mode-3 waveforms against the closed forms (module docs), relative.
const REL_WAVEFORMS: f64 = 5e-3;
/// Junction temperature of all devices in °C (fixed: the comparison is of the electrical
/// model).
const T_J: f64 = 75.0;
/// R_DS(on),25 of the primary switches and of the synchronous rectifiers in Ω.
const R_PRIMARY: f64 = 20e-3;
const R_RECTIFIER: f64 = 2e-3;

/// Generic `example-mosfet` (no real part): switching energies 60 µJ / 40 µJ at 15 A, 400 V,
/// R_DS(on),25 = `r` Ω, TC 0.007 1/K.
fn example_mosfet(r: f64) -> MosfetParams {
    MosfetParams {
        r_ds_on_25: r,
        r_ds_on_tc: 0.007,
        e_on_ref: 60e-6,
        e_off_ref: 40e-6,
        i_ref: 15.0,
        v_ref: 400.0,
    }
}

/// Operating points: the registry default (400 V → 48 V, 20 A, n = 4, L_lk = 5 µH,
/// ΔI = 4 A, 100 kHz) and one with a larger duty-cycle loss (ΔD = 5.5 %).
fn points() -> [FullBridgeOperatingPoint; 2] {
    [
        FullBridgeOperatingPoint {
            v_in: 400.0,
            v_out: 48.0,
            i_out: 20.0,
            n: 4.0,
            l_lk: 5e-6,
            i_ripple: 4.0,
            f_sw: 100e3,
            c_oss: 0.0,
        },
        FullBridgeOperatingPoint {
            v_in: 300.0,
            v_out: 24.0,
            i_out: 30.0,
            n: 6.0,
            l_lk: 12e-6,
            i_ripple: 9.0,
            f_sw: 80e3,
            c_oss: 0.0,
        },
    ]
}

struct Run {
    m1: FullBridgeLosses,
    m3: PeriodicResult,
}

fn run(op: &FullBridgeOperatingPoint) -> Run {
    let primary = example_mosfet(R_PRIMARY);
    let sr = synchronous_rectifier(&example_mosfet(R_RECTIFIER));
    let mut devices = Vec::new();
    for _ in 0..4 {
        devices.push(TemplateDevice::Mosfet {
            params: primary.clone(),
            body_diode: None,
        });
    }
    for _ in 0..4 {
        devices.push(TemplateDevice::Diode(sr.clone()));
    }
    // C_out for ΔV = 1e-4·V_o at the ripple frequency 2·f_sw.
    let c_out = op.i_ripple / (16.0 * op.f_sw * 1e-4 * op.v_out);
    let mut t = FullBridgeTemplate::from_operating_point(op, c_out, devices).unwrap();
    t.l_m = 1e5 * op.l_lk;
    let mut opts = PeriodicOptions::new(PeriodicMode::Shooting, 1.0 / (100.0 * op.f_sw));
    opts.ss_tol = 1e-7;
    opts.loss_tol = 1e-5;
    let m3 = simulate_periodic(
        &PeriodicTemplate::FullBridge(t),
        &JunctionTemperature::Fixed(T_J),
        &opts,
    )
    .unwrap();
    let m1 = op
        .losses(
            &[primary.clone(), primary.clone(), primary.clone(), primary],
            &[sr.clone(), sr.clone(), sr.clone(), sr],
            &[T_J; 8],
        )
        .unwrap();
    Run { m1, m3 }
}

/// Mode-1 and mode-3 results of [`points`], computed once for both tests (about 5 s in a
/// debug build).
fn runs() -> &'static [Run] {
    static RUNS: OnceLock<Vec<Run>> = OnceLock::new();
    RUNS.get_or_init(|| points().iter().map(run).collect())
}

/// Period average of v(a) − v(b) (V) over the steady-state waveforms (trapezoidal rule).
fn avg_voltage(r: &PeriodicResult, a: &str, b: &str) -> f64 {
    let c = &r.template.circuit;
    let w = &r.solution.waveforms;
    let va = w.voltage(c.node(a).unwrap());
    let vb = w.voltage(c.node(b).unwrap());
    let mut integral = 0.0;
    for k in 1..w.times.len() {
        let dt = w.times[k] - w.times[k - 1];
        integral += 0.5 * dt * ((va[k] - vb[k]) + (va[k - 1] - vb[k - 1]));
    }
    integral / r.solution.period
}

/// Per-device conduction and switching losses of both modes agree within [`REL_LOSSES`].
#[test]
fn mode1_matches_mode3_losses() {
    for (op, r) in points().iter().zip(runs()) {
        let devices = r.m1.devices();
        assert_eq!(r.m3.losses.devices.len(), 8);
        for (k, d) in r.m3.losses.devices.iter().enumerate() {
            let want = devices[k];
            assert_close(d.losses.conduction, want.conduction, REL_LOSSES, 0.0);
            // Rectifier switching loss: zero in both (no recovery of a synchronous rectifier).
            assert_close(d.losses.switching, want.switching, REL_LOSSES, 1e-12);
        }
        // The primary switching loss is the turn-off loss only (ZVS with C_oss = 0): the
        // leading leg turns off I_peak/n, the lagging leg I_commutation/n (E_off scaled
        // linearly in current and voltage).
        let w = &r.m1.waveforms;
        assert!(w.zvs_leading && w.zvs_lagging);
        let p_off = |i: f64| op.f_sw * 40e-6 * (i / 15.0) * (op.v_in / 400.0);
        let i_p = op.i_out + 0.5 * op.i_ripple;
        assert_close(devices[0].switching, p_off(i_p / op.n), 1e-12, 0.0);
        assert_close(
            devices[2].switching,
            p_off(w.i_commutation / op.n),
            1e-12,
            0.0,
        );
    }
}

/// Mode-3 waveforms against the closed forms of the module docs: commutation time t_c
/// (duty-cycle loss), output voltage, L_out average and ripple, primary RMS current.
#[test]
fn mode3_waveforms_match_closed_forms() {
    for (op, r) in points().iter().zip(runs()) {
        let w = &r.m1.waveforms;
        // Closed forms, evaluated here independently of the code under test.
        let t_h = 0.5 / op.f_sw;
        let d_eff = op.n * op.v_out / op.v_in;
        let m_f = op.i_ripple / ((1.0 - d_eff) * t_h);
        let i_v = op.i_out - 0.5 * op.i_ripple;
        let t_c = 2.0 * op.l_lk * i_v / (op.n * op.v_in - op.l_lk * m_f);
        assert_close(w.t_commutation, t_c, 1e-12, 0.0);
        let duty = d_eff + t_c / t_h;
        let l_o = op.v_out * (1.0 - d_eff) * t_h / op.i_ripple;
        let l_sec = op.l_lk / (op.n * op.n);
        let r_th = |r25: f64| r25 * (1.0 + 0.007 * (T_J - 25.0));
        let v_sr = 2.0 * r_th(R_RECTIFIER) * op.i_out;
        let v_pri = d_eff * 2.0 * r_th(R_PRIMARY) * op.i_out / (op.n * op.n);

        // Output voltage: V_o = D_eff·V_in/n less the averaged drops.
        let v_o = avg_voltage(&r.m3, "out", "m");
        assert_close(
            v_o,
            d_eff * op.v_in / op.n - v_sr - v_pri,
            REL_WAVEFORMS,
            0.0,
        );

        // Inductor current: average I_out (current sink), ripple with the series leakage.
        let il = r.m3.current_stats("L_out").unwrap();
        assert_close(il.avg, op.i_out, 1e-6, 0.0);
        let t_f = (1.0 - duty) * t_h;
        let ripple = (v_o + v_sr) * (t_f / (l_o + l_sec) + t_c / l_o);
        assert_close(il.pp(), ripple, REL_WAVEFORMS, 0.0);

        // Primary winding RMS against mode 1 (straight segments), zero average.
        let ip = r.m3.current_stats("T").unwrap();
        assert_close(ip.rms, w.i_primary_rms, REL_WAVEFORMS, 0.0);
        assert_close(ip.avg, 0.0, 0.0, 1e-4 * w.i_primary_rms);

        // Commutation time: from the lagging-leg edge at T/2 (Q_BU on) to the turn-off of the
        // rectifier pair that carried the current (D_AU, D_BL). The engine locates the
        // turn-off within abs_tol; the inductor current at the edge is the circuit's valley
        // (within the ripple tolerance of mode 1), so the same tolerance applies.
        let c = &r.m3.template.circuit;
        let d_au = c.elements.iter().position(|e| e.name == "D_AU").unwrap();
        let wf = &r.m3.solution.waveforms;
        let t_half = wf.times[0] + t_h;
        let t_off = wf
            .events
            .iter()
            .find(|e| e.element == d_au && !e.on && e.t > t_half)
            .unwrap()
            .t;
        assert_close(t_off - t_half, t_c, 1e-2, 0.0);
    }
}
