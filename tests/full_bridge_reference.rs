//! Verification of the phase-shifted full bridge (V23-CORE-04, issue #236): simulation mode 1
//! (`topology::full_bridge`, piecewise-linear closed forms) against mode 3
//! (`circuit::templates::FullBridgeTemplate`, Newton shooting on the switched circuit with a
//! two-winding transformer), plus closed forms checked on the mode-3 waveforms.
//!
//! Closed forms (Sabate et al., "Design considerations for high-voltage high-power
//! full-bridge zero-voltage-switched PWM converter", APEC 1990; Mohan, Undeland & Robbins,
//! *Power Electronics*, 3rd ed., ch. 10; Erickson & Maksimović, *Fundamentals of Power
//! Electronics*, 3rd ed., ch. 3 and 6), solved here by an own Newton iteration
//! ([`exact_intervals`], the route of `tests/oracle/v23_full_bridge.py`, independent of the
//! code under test):
//! - commutation (duty-cycle loss): all four rectifiers conduct, the primary current rises
//!   at V_in/L_lk from −I_0/n to I_v/n while L_o alone sees 0 V:
//!   (I_0 + I_v)/n = V_in·t_c/L_lk and I_0 − I_v = (V_o/L_o)·t_c;
//! - power transfer and freewheeling: one diode pair conducts and the secondary leakage
//!   L_lk/n² is in series with L_o (L′ = L_o + L_lk/n²): t_p = ΔI·L′/(V_in/n − V_o),
//!   t_f = (I_v + ΔI − I_0)·L′/V_o, t_c + t_p + t_f = T_h, mean of i_L = I_out;
//! - output voltage V_o = V_out (the template's duty and L_o are the exact mode-1 values),
//!   less the averaged on-state drops of the conducting devices (Erickson & Maksimović
//!   ch. 3): 2·R_SR·i_L on the secondary while one rectifier pair conducts and R_SR·i_L during
//!   the commutation (the two rectifiers of a leg together carry i_L), 2·R_DS(on)·I_out/n on
//!   the primary during t_p, referred to the secondary by 1/n;
//! - output inductor ripple ΔI = V_fw·(t_f/L′ + t_c/L_o) with V_fw = V_o plus the rectifier
//!   drop 2·R_SR·I_out.
//!
//! **Model error budget** (why the tolerances hold, so a miss is a bug). Mode 1 assumes ideal
//! voltages, a magnetizing current of zero and straight current segments with the slopes
//! above. The test circuit keeps the small effects small:
//! - magnetizing current: L_m = 1e5·L_lk, peak V_in·D·T_h/(2·L_m) ≈ 1 mA, 2e-4 of I_out/n;
//! - output ripple: C_out for ΔV = 1e-4·V_o (ΔV = ΔI/(16·f_sw·C) at the ripple frequency
//!   2·f_sw);
//! - on-state drops (R_DS(on),25 = 20 mΩ primary, 2 mΩ synchronous rectifier, TC 0.007 1/K):
//!   in the output voltage (corrected above) and in the slopes (≤ 0.2 V of 20 V or
//!   more). They also shorten the commutation by a relative 7e-4, which raises V_o by
//!   (V_in/n)·δt_c/T_h: negligible at the first two points, 0.03 V of 20 V at the third
//!   (ΔD = 47 %), where the output voltage uses about half of its tolerance;
//! - leakage in series with L_o: part of the exact mode-1 intervals (V23-CORE-08; the
//!   first-order model of V23-CORE-04 shifted the peak and valley by ε·ΔI/2, ε =
//!   L_lk/(n²·L_o + L_lk), up to 0.5 % of the peak current at the second point);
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
//! Tolerances: losses rel 1e-2 (snubber, magnetizing current and on-state drops),
//! waveforms rel 5e-3 (the closed forms above include the first-order effects, except the
//! shorter commutation named in the budget).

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
        e_on_tc: 0.0,
        e_off_tc: 0.0,
        freewheel: Default::default(),
    }
}

/// Operating points: the registry default (400 V → 48 V, 20 A, n = 4, L_lk = 5 µH,
/// ΔI = 4 A, 100 kHz), one with a larger duty-cycle loss (ΔD = 5.5 %) and one with a very large
/// one (ΔD = 47 %, L_lk/(n²·L_o) = 2.5; versions up to 3.6.0 refused it).
fn points() -> [FullBridgeOperatingPoint; 3] {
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
        FullBridgeOperatingPoint {
            v_in: 400.0,
            v_out: 20.0,
            i_out: 20.0,
            n: 4.0,
            l_lk: 100e-6,
            i_ripple: 20.0,
            f_sw: 100e3,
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

/// Exact intervals of the ideal circuit (module docs): (I_0, I_v, t_c, t_p, L_o) in A, A, s,
/// s, H, by Newton on the four equations (commutation, periodicity, mean, ripple) with a
/// central-difference Jacobian, from the first-order values, like
/// `tests/oracle/v23_full_bridge.py`.
// Index loops: the Newton step is written in matrix notation.
#[allow(clippy::needless_range_loop)]
fn exact_intervals(op: &FullBridgeOperatingPoint) -> (f64, f64, f64, f64, f64) {
    let (v_in, v_o, i_out, n, l_lk, d_i) =
        (op.v_in, op.v_out, op.i_out, op.n, op.l_lk, op.i_ripple);
    let t_h = 0.5 / op.f_sw;
    let d_eff = n * v_o / v_in;
    let l_o0 = v_o * (1.0 - d_eff) * t_h / d_i;
    let t_c0 = 2.0 * l_lk * i_out / (n * v_in);
    // x = [I_0, t_c, t_c + t_p, L_o].
    let mut x = [i_out - d_i / 2.0, t_c0, d_eff * t_h + t_c0, l_o0];
    let scale = [i_out, t_h, t_h, l_o0];
    let resid = |z: &[f64; 4]| -> [f64; 4] {
        let [i0, t_c, t_a, l_o] = *z;
        let l_eff = l_o + l_lk / (n * n);
        let i_v = i0 - v_o * t_c / l_o;
        let i_pk = i_v + (v_in / n - v_o) / l_eff * (t_a - t_c);
        let i_end = i_pk - v_o / l_eff * (t_h - t_a);
        let area = t_c * (i0 + i_v) + (t_a - t_c) * (i_v + i_pk) + (t_h - t_a) * (i_pk + i_end);
        [
            (t_c - l_lk * (i0 + i_v) / (n * v_in)) / t_h,
            (i_end - i0) / i_out,
            (0.5 * area / t_h - i_out) / i_out,
            (i_pk - i_v - d_i) / i_out,
        ]
    };
    for _ in 0..50 {
        let r = resid(&x);
        if r.iter().all(|v| v.abs() < 1e-14) {
            break;
        }
        let mut jac = [[0.0; 4]; 4];
        for j in 0..4 {
            let h = 1e-7 * scale[j];
            let (mut xp, mut xm) = (x, x);
            xp[j] += h;
            xm[j] -= h;
            let (rp, rm) = (resid(&xp), resid(&xm));
            for i in 0..4 {
                jac[i][j] = (rp[i] - rm[i]) / (2.0 * h);
            }
        }
        // Gauss elimination with partial pivoting: jac·dx = r.
        let mut a = jac;
        let mut b = r;
        for c in 0..4 {
            let p = (c..4)
                .max_by(|&i, &k| a[i][c].abs().total_cmp(&a[k][c].abs()))
                .unwrap();
            a.swap(c, p);
            b.swap(c, p);
            for i in c + 1..4 {
                let f = a[i][c] / a[c][c];
                for k in c..4 {
                    a[i][k] -= f * a[c][k];
                }
                b[i] -= f * b[c];
            }
        }
        let mut dx = [0.0; 4];
        for i in (0..4).rev() {
            let s: f64 = (i + 1..4).map(|k| a[i][k] * dx[k]).sum();
            dx[i] = (b[i] - s) / a[i][i];
        }
        for j in 0..4 {
            x[j] -= dx[j];
        }
    }
    let [i0, t_c, t_a, l_o] = x;
    assert!(resid(&x).iter().all(|v| v.abs() < 1e-12), "{x:?}");
    (i0, i0 - v_o * t_c / l_o, t_c, t_a - t_c, l_o)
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
        let (i_0, i_v, ..) = exact_intervals(op);
        let i_p = i_v + op.i_ripple;
        assert_close(devices[0].switching, p_off(i_p / op.n), 1e-9, 0.0);
        assert_close(devices[2].switching, p_off(i_0 / op.n), 1e-9, 0.0);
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
        let (i_0, i_v, t_c, t_p, l_o) = exact_intervals(op);
        assert_close(w.t_commutation, t_c, 1e-9, 0.0);
        assert_close(w.i_valley, i_v, 1e-9, 0.0);
        assert_close(w.l_out.unwrap(), l_o, 1e-9, 0.0);
        let d_eff = t_p / t_h;
        let duty = d_eff + t_c / t_h;
        assert_close(w.duty, duty, 1e-9, 0.0);
        let l_sec = op.l_lk / (op.n * op.n);
        let r_th = |r25: f64| r25 * (1.0 + 0.007 * (T_J - 25.0));
        // Charge of i_L during the commutation, where the drop is R_SR·i_L instead of 2·R_SR·i_L.
        let q_c = 0.5 * t_c * (i_0 + i_v);
        let v_sr = r_th(R_RECTIFIER) * (2.0 * op.i_out - q_c / t_h);
        let v_pri = d_eff * 2.0 * r_th(R_PRIMARY) * op.i_out / (op.n * op.n);

        // Output voltage: V_o = V_out less the averaged drops.
        let v_o = avg_voltage(&r.m3, "out", "m");
        assert_close(v_o, op.v_out - v_sr - v_pri, REL_WAVEFORMS, 0.0);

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
