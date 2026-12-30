//! Verification of the phase-4 core follow-ups (P4-CORE-05, issue #134): cancellation and
//! progress of mode-3 runs, the DC operating point as transient start, and the per-element
//! loss breakdown. Expected values are closed forms written down here, never runs of the code
//! under test.

mod common;

use common::assert_close;
use jouleon_core::circuit::losses::{
    circuit_element_losses, circuit_losses, DeviceSpec, SwitchModel,
};
use jouleon_core::circuit::templates::{
    simulate_periodic, simulate_periodic_observed, BuckLoad, BuckTemplate, JunctionTemperature,
    PeriodicTemplate, TemplateDevice,
};
use jouleon_core::circuit::{
    periodic_steady_state, periodic_steady_state_observed, Circuit, Control, NodeId, PeriodicMode,
    PeriodicOptions, Progress, Pwm, SwitchingOptions, Waveform,
};
use jouleon_core::losses::{DiodeParams, EnergyScaling, MosfetParams};
use jouleon_core::Error;

/// RC low-pass driven through a PWM switch: a small switched circuit with states.
fn rc_switched() -> Circuit {
    let mut c = Circuit::new();
    let (n_in, a, out) = (c.add_node("in"), c.add_node("a"), c.add_node("out"));
    let g = NodeId::GROUND;
    c.voltage_source("V", n_in, g, Waveform::Dc { value: 10.0 })
        .switch("S", n_in, a, 0.1, 1e6, Pwm::new(10e3, 0.5))
        .resistor("R", a, out, 100.0)
        .capacitor("C", out, g, 1e-6, 0.0)
        .resistor("Rload", out, g, 1e3);
    c
}

/// Ideal buck of `tests/reference/transient/buck-ideal-ss` (48 V, D = 0.25, 100 kHz).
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
        high_side: TemplateDevice::Resistive { r_on: 0.0 },
        low_side: TemplateDevice::Resistive { r_on: 0.0 },
    })
}

/// Acceptance 1: an observer that stops after N accepted steps gets exactly N calls with
/// strictly increasing t and the run returns `Error::Cancelled`.
#[test]
fn observer_stops_a_switching_run_after_n_steps() {
    let c = rc_switched();
    let opts = SwitchingOptions::new(1e-3, 1e-6);
    let n = 25;
    let mut seen: Vec<Progress> = Vec::new();
    let r = c.switching_transient_observed(&opts, None, &mut |p| {
        seen.push(p);
        if seen.len() >= n {
            Control::Stop
        } else {
            Control::Continue
        }
    });
    assert_eq!(r.unwrap_err(), Error::Cancelled);
    assert_eq!(seen.len(), n);
    assert!(seen.windows(2).all(|w| w[1].t > w[0].t), "t not increasing");
    for (k, p) in seen.iter().enumerate() {
        assert_eq!(p.steps_accepted, k + 1);
        assert_eq!((p.period, p.shooting_iteration), (0, 0));
        assert_eq!(p.t_simulated, p.t - opts.t_start);
    }
}

/// A run whose observer always continues equals the plain run, and its last progress is at
/// t_stop.
#[test]
fn continuing_observer_does_not_change_the_result() {
    let c = rc_switched();
    let opts = SwitchingOptions::new(3e-4, 2e-6);
    let mut last = None;
    let observed = c
        .switching_transient_observed(&opts, None, &mut |p| {
            last = Some(p);
            Control::Continue
        })
        .unwrap();
    let plain = c.switching_transient(&opts, None).unwrap();
    assert_eq!(observed, plain);
    let last = last.unwrap();
    assert_eq!(last.t, opts.t_stop);
    assert_eq!(last.steps_accepted, plain.steps_accepted);
}

/// Shooting progress: t_simulated is non-decreasing over all period integrations and ends at
/// (period integrations)·T; the period index never decreases; Newton iterations appear. A
/// stop request returns `Error::Cancelled` from the steady-state solve and from the template
/// simulation.
#[test]
fn periodic_progress_is_monotonic_and_cancellable() {
    let tc = ideal_buck().build(&[25.0, 25.0]).unwrap();
    let t = tc.period;
    let po = PeriodicOptions::new(PeriodicMode::Shooting, t / 50.0);
    let mut seen: Vec<Progress> = Vec::new();
    let sol = periodic_steady_state_observed(&tc.circuit, t, Some(&tc.x0), &po, &mut |p| {
        seen.push(p);
        Control::Continue
    })
    .unwrap();
    assert!(seen
        .windows(2)
        .all(|w| w[1].t_simulated >= w[0].t_simulated && w[1].period >= w[0].period));
    let last = seen.last().unwrap();
    assert_close(
        last.t_simulated,
        sol.period_integrations as f64 * t,
        1e-12,
        0.0,
    );
    assert_eq!(last.period + 1, sol.period_integrations);
    assert!(seen.iter().any(|p| p.shooting_iteration >= 1));
    assert!(seen.iter().all(|p| p.t >= 0.0 && p.t <= 2.0 * t));
    // Same result as without an observer.
    let plain = periodic_steady_state(&tc.circuit, t, Some(&tc.x0), &po).unwrap();
    assert_eq!(sol, plain);

    // Stop in the middle of the second period integration.
    let mut calls = 0;
    let r = periodic_steady_state_observed(&tc.circuit, t, Some(&tc.x0), &po, &mut |p| {
        calls += 1;
        if p.period >= 1 {
            Control::Stop
        } else {
            Control::Continue
        }
    });
    assert_eq!(r.unwrap_err(), Error::Cancelled);
    assert!(calls > 1);

    let r = simulate_periodic_observed(
        &ideal_buck(),
        &JunctionTemperature::Fixed(25.0),
        &po,
        &mut |_| Control::Stop,
    );
    assert_eq!(r.unwrap_err(), Error::Cancelled);
}

/// Acceptance 3: DC start of an RLC network with a source. V = 12 V → R1 = 2 Ω → L = 10 µH →
/// node b, C = 47 µF ∥ R2 = 4 Ω to ground, plus a closed switch (r_on = 0.5 Ω) in series with
/// R1 and a reverse-biased diode from ground to `in`. Closed form (C open, L short):
/// I_L = V/(r_on + R1 + R2) = 12/6.5 A, v_C = I_L·R2. Started there, nothing moves: every
/// sample of i_L and v_C equals the closed form (rel 1e-12), no start transient.
#[test]
fn dc_operating_point_start_has_no_transient() {
    let (v, r_on, r1, r2) = (12.0, 0.5, 2.0, 4.0);
    let mut c = Circuit::new();
    let (n_in, s, a, b) = (
        c.add_node("in"),
        c.add_node("s"),
        c.add_node("a"),
        c.add_node("b"),
    );
    let g = NodeId::GROUND;
    // Gate always on during the run: duty 0.999999 of a 1 Hz carrier, run 1 ms.
    let gate = Pwm::new(1.0, 0.999_999);
    c.voltage_source("V", n_in, g, Waveform::Dc { value: v })
        .switch("S", n_in, s, r_on, 1e9, gate)
        .resistor("R1", s, a, r1)
        .inductor("L", a, b, 10e-6, 0.0)
        .capacitor("C", b, g, 47e-6, 0.0)
        .resistor("R2", b, g, r2)
        .diode("D", g, n_in, 0.0, 1e12, 0.7);
    let i_l = v / (r_on + r1 + r2);
    let v_c = i_l * r2;
    let opts = SwitchingOptions::new(1e-3, 1e-5);
    let x0 = c.switching_dc_state(0.0, opts.abs_tol).unwrap();
    // State order: capacitors and inductors in element order (L, then C).
    // The leakage of the reverse-biased diode (12 V / 1e12 Ω) flows from the source, not
    // through L, so the closed form is exact.
    assert_close(x0[0], i_l, 1e-12, 0.0);
    assert_close(x0[1], v_c, 1e-12, 0.0);
    let res = c.switching_transient(&opts, Some(&x0)).unwrap();
    let il = res.current(&c, "L").unwrap();
    let vb = res.voltage(b);
    for k in 0..res.times.len() {
        assert_close(il[k], i_l, 1e-12, 0.0);
        assert_close(vb[k], v_c, 1e-12, 0.0);
    }
    assert!(res.events.is_empty());
    // Element initial values (v0 = i0 = 0) instead do start a transient.
    let uic = c.switching_transient(&opts, None).unwrap();
    assert!((uic.current(&c, "L").unwrap()[1] - i_l).abs() > 1e-3);
}

/// A node reached only through capacitors has no DC path: singular.
#[test]
fn dc_state_without_dc_path_is_singular() {
    let mut c = Circuit::new();
    let (a, b) = (c.add_node("a"), c.add_node("b"));
    let g = NodeId::GROUND;
    c.voltage_source("V", a, g, Waveform::Dc { value: 1.0 })
        .capacitor("C1", a, b, 1e-6, 0.0)
        .capacitor("C2", b, g, 1e-6, 0.0);
    assert_eq!(c.switching_dc_state(0.0, 1e-9), Err(Error::SingularMatrix));
    assert!(c.switching_dc_state(f64::NAN, 1e-9).is_err());
    assert!(c.switching_dc_state(0.0, 0.0).is_err());
}

/// Acceptance 4, closed form: a constant current I is pushed into node n; switch S (n → 0,
/// R = r_on) with duty D, diode D (n → p) to a DC rail V_dc. No reactive states, so every
/// segment is algebraic and its current follows from KCL with the off-state leakage:
///
/// - S on: i_S = (I + V_dc/R_off)/(1 + R/R_off);
/// - S off, diode on: i_D = (I − (V_dc + V_F0)/R_off)/(1 + r_F/R_off).
///
/// Over the second period [T, 2T) (events at t = T are inside):
/// S: conduction R·i_S²·D, switching f·V_dc/V_ref·(E_on + E_off)·i_S/I_ref;
/// D: conduction (V_F0·i_D + r_F·i_D²)(1 − D), recovery f·E_rec·(i_D/I_ref)(V_dc/V_ref) (linear
/// scaling at T_j = T_j,ref). Energies at V_dc (`v_commutation`).
#[test]
fn element_loss_breakdown_matches_closed_form() {
    let (i, v_dc, d, f) = (10.0, 48.0, 0.3, 100e3);
    let (r, r_f, v_f0, r_off) = (8e-3, 4e-3, 0.7, 1e6);
    let t = 1.0 / f;
    let m = MosfetParams {
        r_ds_on_25: r,
        r_ds_on_tc: 0.007,
        e_on_ref: 60e-6,
        e_off_ref: 40e-6,
        i_ref: 50.0,
        v_ref: 50.0,
        e_on_tc: 0.0,
        e_off_tc: 0.0,
        freewheel: Default::default(),
    };
    let dm = DiodeParams {
        t_j_ref: 25.0,
        v_f0_ref: v_f0,
        v_f0_tc: -2e-3,
        r_f_ref: r_f,
        r_f_tc: 0.004,
        e_rec_ref: 20e-6,
        recovery: None,
        e_scaling: EnergyScaling::linear(25.0, 40.0, 25.0),
    };
    let mut c = Circuit::new();
    let (n, p) = (c.add_node("n"), c.add_node("p"));
    let g = NodeId::GROUND;
    c.current_source("I", g, n, Waveform::Dc { value: i })
        .voltage_source("Vdc", p, g, Waveform::Dc { value: v_dc })
        .switch("S", n, g, r, r_off, Pwm::new(f, d))
        .diode("D", n, p, r_f, r_off, v_f0);
    let opts = SwitchingOptions::new(2.0 * t, t / 20.0);
    let res = c.switching_transient(&opts, None).unwrap();
    let devices = vec![
        DeviceSpec {
            name: "Q".into(),
            switch: Some(("S".into(), SwitchModel::Mosfet(m.clone()))),
            diode: None,
            v_commutation: Some(v_dc),
            c_oss: 0.0,
        },
        DeviceSpec {
            name: "F".into(),
            switch: None,
            diode: Some(("D".into(), dm.clone())),
            v_commutation: Some(v_dc),
            c_oss: 0.0,
        },
    ];
    let w = (t, 2.0 * t);
    let el = circuit_element_losses(&c, &res, w, &devices, &[25.0, 25.0]).unwrap();
    let i_s = (i + v_dc / r_off) / (1.0 + r / r_off);
    let i_d = (i - (v_dc + v_f0) / r_off) / (1.0 + r_f / r_off);
    assert_eq!(el.len(), 2);
    assert_eq!((el[0].element.as_str(), el[0].device.as_str()), ("S", "Q"));
    assert_eq!((el[1].element.as_str(), el[1].device.as_str()), ("D", "F"));
    assert_close(el[0].conduction, r * i_s * i_s * d, 1e-12, 0.0);
    let e_sw = (m.e_on_ref + m.e_off_ref) * (i_s / m.i_ref) * (v_dc / m.v_ref);
    assert_close(el[0].switching, e_sw * f, 1e-12, 0.0);
    assert_eq!(el[0].reverse_recovery, 0.0);
    assert_close(
        el[1].conduction,
        (v_f0 * i_d + r_f * i_d * i_d) * (1.0 - d),
        1e-12,
        0.0,
    );
    assert_eq!(el[1].switching, 0.0);
    assert_close(
        el[1].reverse_recovery,
        dm.e_rec_ref * (i_d / 25.0) * (v_dc / 40.0) * f,
        1e-12,
        0.0,
    );
    // The split sums to the device totals.
    let l = circuit_losses(&c, &res, w, &devices, &[25.0, 25.0]).unwrap();
    let sum: f64 = el.iter().map(|e| e.total()).sum();
    assert_close(sum, l.total(), 1e-12, 0.0);
}

/// Acceptance 4 on a template: synchronous buck with MOSFETs, body diodes and dead time (all
/// three loss kinds present). The element split of `PeriodicResult` sums to the total device
/// loss (rel 1e-12), per device to its conduction and switching loss, and the energy balance
/// of the steady-state period still closes (`transient/energy-balance` bound 1e-6·P_in).
#[test]
fn periodic_result_breakdown_sums_to_device_losses() {
    let m = MosfetParams {
        r_ds_on_25: 4e-3,
        r_ds_on_tc: 0.007,
        e_on_ref: 60e-6,
        e_off_ref: 40e-6,
        i_ref: 50.0,
        v_ref: 50.0,
        e_on_tc: 0.0,
        e_off_tc: 0.0,
        freewheel: Default::default(),
    };
    let body = DiodeParams {
        t_j_ref: 25.0,
        v_f0_ref: 0.7,
        v_f0_tc: -2e-3,
        r_f_ref: 5e-3,
        r_f_tc: 0.004,
        e_rec_ref: 20e-6,
        recovery: None,
        e_scaling: EnergyScaling::linear(50.0, 50.0, 25.0),
    };
    let dev = TemplateDevice::Mosfet {
        params: m,
        body_diode: Some(body),
    };
    let tpl = PeriodicTemplate::Buck(BuckTemplate {
        v_in: 48.0,
        duty: 0.25,
        f_sw: 200e3,
        t_dead: 50e-9,
        l: 11.25e-6,
        r_l: 0.0,
        c_out: 100e-6,
        esr: 0.0,
        load: BuckLoad::Resistor { r: 0.6 },
        high_side: dev.clone(),
        low_side: dev,
    });
    let po = PeriodicOptions::new(PeriodicMode::Shooting, 5e-6 / 50.0);
    let r = simulate_periodic(&tpl, &JunctionTemperature::Fixed(60.0), &po).unwrap();
    let el = &r.element_losses;
    assert_eq!(
        el.iter().map(|e| e.element.as_str()).collect::<Vec<_>>(),
        ["HS", "HS.body", "LS", "LS.body"]
    );
    let sum: f64 = el.iter().map(|e| e.total()).sum();
    assert_close(sum, r.losses.total(), 1e-12, 0.0);
    for d in &r.losses.devices {
        let mine = el.iter().filter(|e| e.device == d.name);
        let (cond, sw) = mine.fold((0.0, 0.0), |(c, s), e| {
            (c + e.conduction, s + e.switching + e.reverse_recovery)
        });
        assert_close(cond, d.losses.conduction, 1e-12, 0.0);
        assert_close(sw, d.losses.switching, 1e-12, 1e-300);
    }
    // Recovery of the low-side body diode at the high-side turn-on (hard commutation).
    let ls_body = el.iter().find(|e| e.element == "LS.body").unwrap();
    assert!(ls_body.reverse_recovery > 0.0, "{ls_body:?}");
    let p = r.losses.power;
    assert_close(p.residual, 0.0, 0.0, 1e-6 * p.p_sources);
}
