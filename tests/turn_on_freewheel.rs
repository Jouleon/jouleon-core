//! Turn-on energy that fits the freewheeling device of the converter (issue jouleon/jouleon#466): expected values
//! by hand, mode 1 against mode 3, circuits of their own with and without thermal run, and simulated switching
//! edges with and without recovery.

use jouleon_core::circuit::detailed::{
    transfer_from_points, CapacitanceCurve, DiodeModel, DoublePulse, DoublePulseResult, Freewheel,
    GateDrive, MosfetModel, Package, Recovery,
};
use jouleon_core::circuit::electro_thermal::CircuitThermal;
use jouleon_core::circuit::losses::{circuit_losses, DeviceSpec, SwitchModel};
use jouleon_core::circuit::templates::{
    simulate_periodic, BoostTemplate, BuckTemplate, DabTemplate, FlybackTemplate,
    HalfBridgeTemplate, JunctionTemperature, PeriodicTemplate, PushPullTemplate, TemplateDevice,
};
use jouleon_core::circuit::thermal_run::{
    switching_transient_thermal, ThermalRunOptions, ThermalStart,
};
use jouleon_core::circuit::{
    Circuit, Control, NodeId, PeriodicMode, PeriodicOptions, Pwm, SwitchingOptions, Waveform,
};
use jouleon_core::coupling::FixedPointOptions;
use jouleon_core::losses::FreewheelKind::{WithRecovery, WithoutRecovery};
use jouleon_core::losses::{
    DiodeParams, EnergyScaling, FreewheelData, FreewheelKind, MosfetParams, TurnOnBasis,
    TurnOnEnergy,
};
use jouleon_core::thermal::ThermalNetwork;
use jouleon_core::topology::{
    BoostOperatingPoint, BoostRectifier, BuckOperatingPoint, DabOperatingPoint,
    FlybackOperatingPoint, HalfBridgeOperatingPoint, PushPullOperatingPoint,
};

#[track_caller]
fn close(got: f64, want: f64, rel: f64) {
    assert!(
        (got - want).abs() <= rel * want.abs(),
        "{got} instead of {want}"
    );
}

/// Generic example MOSFET (not a real part), both turn-on energies stated: 400 µJ and +0.4 %/K with the body
/// diode, 200 µJ without recovery; E_off 100 µJ, at 40 A and 800 V.
fn sic() -> MosfetParams {
    MosfetParams {
        r_ds_on_25: 0.04,
        r_ds_on_tc: 0.0,
        e_on_ref: 400e-6,
        e_off_ref: 100e-6,
        i_ref: 40.0,
        v_ref: 800.0,
        e_on_tc: 0.004,
        e_off_tc: 0.0,
        freewheel: FreewheelData {
            e_on_diode: Some(WithRecovery),
            e_on_other: Some(TurnOnEnergy {
                e_ref: 200e-6,
                tc: 0.0,
            }),
            recovery_free: false,
        },
    }
}

/// The same part with `e_on_ref` alone and the statement `diode`.
fn plain(diode: Option<FreewheelKind>) -> MosfetParams {
    MosfetParams {
        freewheel: FreewheelData {
            e_on_diode: diode,
            ..Default::default()
        },
        ..sic()
    }
}

/// Generic example HEMT (not a real part): measured without recovery, conducts in reverse without charge.
fn gan() -> MosfetParams {
    MosfetParams {
        e_on_ref: 60e-6,
        e_off_ref: 20e-6,
        e_on_tc: 0.0,
        freewheel: FreewheelData {
            e_on_diode: Some(WithoutRecovery),
            e_on_other: None,
            recovery_free: true,
        },
        ..sic()
    }
}

fn diode(e_rec_ref: f64, recovery: Option<FreewheelKind>) -> DiodeParams {
    DiodeParams {
        t_j_ref: 25.0,
        v_f0_ref: 0.8,
        v_f0_tc: 0.0,
        r_f_ref: 0.02,
        r_f_tc: 0.0,
        e_rec_ref,
        recovery,
        e_scaling: EnergyScaling::linear(40.0, 800.0, 25.0),
    }
}

fn schottky() -> DiodeParams {
    diode(0.0, Some(WithoutRecovery))
}

/// Mode 3 at the fixed junction temperature 125 °C: per device the switching loss (W) and the fit of E_on.
fn mode3(t: PeriodicTemplate, f_sw: f64) -> Vec<(f64, Option<TurnOnBasis>)> {
    let opts = PeriodicOptions {
        ss_tol: 1e-7,
        loss_tol: 1e-5,
        ..PeriodicOptions::new(PeriodicMode::Shooting, 1.0 / (100.0 * f_sw))
    };
    let r = simulate_periodic(&t, &JunctionTemperature::Fixed(125.0), &opts).unwrap();
    let devices = r.losses.devices.iter();
    devices.map(|d| (d.losses.switching, d.turn_on)).collect()
}

const T: (f64, f64) = (125.0, 125.0);

/// Boost 400 → 800 V, 10 A, 100 kHz, ripple 8 A: the inductor carries 20 A, the switch turns on at 16 A and off
/// at 24 A against 800 V. By hand at 125 °C: E_off gives 1e5·100e-6·24/40 = 6 W, E_on 1e5·560e-6·16/40 =
/// 22.4 W with the recovery of a body diode and 1e5·200e-6·16/40 = 8 W without.
#[test]
fn boost_follows_its_rectifier() {
    let op = BoostOperatingPoint {
        v_in: 400.0,
        v_out: 800.0,
        i_out: 10.0,
        i_ripple: 8.0,
        f_sw: 1e5,
    };
    let (with, without) = (Some(WithRecovery), Some(WithoutRecovery));
    use BoostRectifier::{Diode, Synchronous};
    use TurnOnBasis::*;
    for (rect, q, p, basis) in [
        (Diode(schottky()), sic(), 14.0, NoRecovery),
        (Diode(diode(60e-6, None)), sic(), 28.4, IncludesRecovery),
        (Synchronous(sic()), sic(), 28.4, IncludesRecovery),
        (Synchronous(gan()), sic(), 14.0, NoRecovery),
        // One energy only: it counts unchanged, and the result names the direction.
        (Diode(schottky()), plain(with), 28.4, TooHigh),
        (Diode(schottky()), plain(None), 28.4, MaybeTooHigh),
        (Diode(diode(0.0, None)), plain(with), 28.4, MaybeTooHigh),
        (Synchronous(sic()), plain(without), 28.4, TooLow),
        (Synchronous(sic()), plain(None), 28.4, NotStated),
    ] {
        let l = op.losses(&rect, &q, T).unwrap();
        close(l.low_side.switching, p, 1e-12);
        assert_eq!(op.turn_on_basis(&rect, &q).unwrap(), (None, Some(basis)));
        let t = BoostTemplate::from_operating_point(&op, 50e-6, &rect, &q).unwrap();
        let m3 = mode3(PeriodicTemplate::Boost(t), 1e5);
        close(m3[1].0, p, 1e-3);
        assert_eq!((m3[0].1, m3[1].1), (None, Some(basis)));
        // The heat of the recovery in the diode is an energy of its own: 1e5·60 µJ·16/40 = 2.4 W.
        let e_rec = if matches!(&rect, Diode(d) if d.e_rec_ref > 0.0) {
            2.4
        } else {
            0.0
        };
        close(l.high_side.switching, e_rec, 1e-12);
        assert!((m3[0].0 - e_rec).abs() < 1e-2);
    }
}

/// In DCM the switch turns on without current: no turn-on energy, nothing to state.
#[test]
fn discontinuous_boost_has_no_turn_on() {
    let op = BoostOperatingPoint {
        v_in: 400.0,
        v_out: 800.0,
        i_out: 0.5,
        i_ripple: 8.0,
        f_sw: 1e5,
    };
    let rect = BoostRectifier::Diode(schottky());
    assert_eq!(op.turn_on_basis(&rect, &sic()).unwrap(), (None, None));
    let t = BoostTemplate::from_operating_point(&op, 50e-6, &rect, &sic()).unwrap();
    assert_eq!(mode3(PeriodicTemplate::Boost(t), 1e5)[1].1, None);
}

/// Buck and half bridge with different parts: the high side (SiC) freewheels into a HEMT and the other way
/// round. 800 → 400 V, 20 A, ripple 8 A: turn-on at 16 A, turn-off at 24 A, as above.
#[test]
fn legs_with_different_switches() {
    let buck = BuckOperatingPoint {
        v_in: 800.0,
        v_out: 400.0,
        i_out: 20.0,
        i_ripple: 8.0,
        f_sw: 1e5,
    };
    let half = HalfBridgeOperatingPoint {
        v_dc: 800.0,
        v_out: 400.0,
        i_l_avg: 20.0,
        i_ripple: 8.0,
        f_sw: 1e5,
    };
    for (hs, ls, p, basis) in [
        (sic(), gan(), 14.0, TurnOnBasis::NoRecovery),
        (sic(), sic(), 28.4, TurnOnBasis::IncludesRecovery),
        // HEMT against a body diode: 1e5·(60e-6·16 + 20e-6·24)/40 = 3.6 W, which lacks the recovery.
        (gan(), sic(), 3.6, TurnOnBasis::TooLow),
        (gan(), gan(), 3.6, TurnOnBasis::NoRecovery),
    ] {
        close(
            buck.losses(&hs, &ls, T).unwrap().high_side.switching,
            p,
            1e-12,
        );
        let l = half.losses(&hs, &ls, T).unwrap();
        close(l.high_side.losses.switching, p, 1e-12);
        let want = (Some(basis), None);
        assert_eq!(buck.turn_on_basis(&hs, &ls).unwrap(), want);
        assert_eq!(half.turn_on_basis(&hs, &ls).unwrap(), want);
        let t = BuckTemplate::from_operating_point(&buck, 50e-6, &hs, &ls).unwrap();
        // The dead time hands the current to the body diode, which is that of its MOSFET.
        let with_body = |m: &MosfetParams| TemplateDevice::Mosfet {
            params: m.clone(),
            body_diode: Some(diode(0.0, None)),
        };
        let dead = BuckTemplate {
            t_dead: 2e-7,
            high_side: with_body(&hs),
            low_side: with_body(&ls),
            ..t.clone()
        };
        // The same ripple from the inductance of the buck; 0.4 V at 20 A drive the mean current.
        let channel = |m: &MosfetParams| TemplateDevice::Mosfet {
            params: m.clone(),
            body_diode: None,
        };
        let h = HalfBridgeTemplate {
            v_dc: 800.0,
            duty: 0.5,
            f_sw: 1e5,
            t_dead: 0.0,
            r: 1e-3,
            l: t.l,
            v_emf: -20.0 * (1e-3 + 0.04),
            high_side: channel(&hs),
            low_side: channel(&ls),
        };
        for (t, tol) in [
            (PeriodicTemplate::Buck(t), 1e-3),
            (PeriodicTemplate::HalfBridge(h), 1e-3),
            // The dead time shifts the instants of the edges and with them the currents.
            (PeriodicTemplate::Buck(dead), 2e-2),
        ] {
            let m3 = mode3(t, 1e5);
            close(m3[0].0, p, tol);
            assert_eq!((m3[0].1, m3[1].1), want);
        }
    }
}

/// Flyback in CCM and push-pull, where the turn-on commutates through a leakage inductance.
#[test]
fn isolated_converters_follow_their_rectifiers() {
    let flyback = |l_lk| FlybackOperatingPoint {
        v_in: 400.0,
        v_out: 24.0,
        i_out: 10.0,
        n: 8.0,
        l_m: 1.2e-3,
        l_lk,
        v_clamp: 300.0,
        f_sw: 1e5,
        c_oss: 0.0,
    };
    let (rec, sch) = (diode(60e-6, None), schottky());
    // Without leakage by hand: E_on(125 °C) falls from 560 to 200 µJ, at I_v against 400 + 8·24 = 592 V.
    let op = flyback(0.0);
    let on = |d: &DiodeParams| op.losses(&sic(), d, T).unwrap().switch.switching;
    let i_v = op.waveforms().unwrap().i_valley;
    assert!(i_v > 0.1);
    let less = 1e5 * 360e-6 * (i_v / 40.0) * (592.0 / 800.0);
    close(on(&rec) - on(&sch), less, 1e-9);

    let op = flyback(3e-6);
    for (d, basis) in [
        (&rec, TurnOnBasis::IncludesRecovery),
        (&sch, TurnOnBasis::NoRecovery),
    ] {
        let l = op.losses(&sic(), d, T).unwrap();
        assert_eq!(op.turn_on_basis(&sic(), d).unwrap(), Some(basis));
        let t = FlybackTemplate::from_operating_point(&op, 1e-3, &sic(), d).unwrap();
        let m3 = mode3(PeriodicTemplate::Flyback(t), 1e5);
        close(m3[0].0, l.switch.switching, 1e-2);
        assert_eq!(m3[0].1, Some(basis));
    }

    let op = PushPullOperatingPoint {
        v_in: 48.0,
        v_out: 24.0,
        i_out: 10.0,
        i_ripple: 3.0,
        n: 1.5,
        f_sw: 1e5,
    };
    // Each switch takes the current over from the rectifier of the other half: different rectifiers show it.
    let (q, rects) = (sic(), [&rec, &sch]);
    let l = op.losses([&q, &q], rects, [125.0; 4]).unwrap();
    let want = [
        Some(TurnOnBasis::NoRecovery),
        Some(TurnOnBasis::IncludesRecovery),
    ];
    assert_eq!(op.turn_on_basis([&q, &q], rects).unwrap(), want);
    let i_on = op.waveforms().unwrap().i_switch_on;
    let less = 1e5 * 360e-6 * (i_on / 40.0) * (48.0 / 800.0);
    close(
        l.switches[1].switching - l.switches[0].switching,
        less,
        1e-9,
    );
    let mosfet = |m: MosfetParams| TemplateDevice::Mosfet {
        params: m,
        body_diode: None,
    };
    let devices = vec![
        mosfet(sic()),
        mosfet(sic()),
        TemplateDevice::Diode(rec.clone()),
        TemplateDevice::Diode(sch.clone()),
    ];
    let c = PushPullTemplate::nominal_c_out(&op).unwrap();
    let t = PushPullTemplate::from_operating_point(&op, c, devices).unwrap();
    let m3 = mode3(PeriodicTemplate::PushPull(t), 1e5);
    assert_eq!([m3[0].1, m3[1].1], want);
    assert!(m3[0].0 < m3[1].0, "{m3:?}");
}

/// Dual active bridge whose secondary bridge switches hard (d = 0.75, φ = 0.2 below the limit π/8): each switch
/// takes the current over from the other one of its leg. Upper switches SiC, lower ones HEMTs.
#[test]
fn hard_switched_bridge_legs_follow_the_other_switch() {
    let op = DabOperatingPoint {
        v_in: 400.0,
        v_out: 300.0,
        n: 1.0,
        l_s: 1e-4,
        phase_shift: 0.2,
        f_sw: 1e5,
    };
    let fets: Vec<_> = (0..8).map(|k| [sic(), gan()][k % 2].clone()).collect();
    let l = op.losses(&fets, &[125.0; 8]).unwrap();
    let basis: Vec<_> = l.switches.iter().map(|s| s.turn_on).collect();
    let hard = [Some(TurnOnBasis::NoRecovery), Some(TurnOnBasis::TooLow)];
    let want = [[None; 2], [None; 2], hard, hard].concat();
    assert_eq!(basis, want);
    // By hand: 200 µJ at 40 A and 800 V for the SiC switch, the energy without recovery.
    let s = &l.switches[4];
    let p = 1e5 * 200e-6 * (s.i_turn_on / 40.0) * (300.0 / 800.0);
    close(s.losses.switching, p, 1e-12);
    let devices = fets.into_iter().map(|params| TemplateDevice::Mosfet {
        params,
        body_diode: None,
    });
    let t = DabTemplate::from_operating_point(&op, devices.collect()).unwrap();
    let m3 = mode3(PeriodicTemplate::Dab(t), 1e5);
    assert_eq!(m3.iter().map(|d| d.1).collect::<Vec<_>>(), want);
    for (a, b) in m3.iter().zip(&l.switches) {
        close(a.0, b.losses.switching, 1e-2);
    }
}

/// A drawn boost (400 → 800 V, 20 A in the inductor, no ripple to speak of): switch and diode are separate
/// devices, and the loss calculation finds the freewheeling diode at the switching instant. By hand at 25 °C:
/// f·(E_on + E_off)·20/40 = 1e5·(200 + 100)·1e-6/2 = 15 W with a Schottky diode, 25 W with recovery. The thermal
/// run counts the same energies.
#[test]
fn drawn_circuit_finds_the_freewheeling_diode() {
    let mut c = Circuit::new();
    let (inp, sw, out) = (c.add_node("in"), c.add_node("sw"), c.add_node("out"));
    let gnd = NodeId::GROUND;
    c.voltage_source("Vin", inp, gnd, Waveform::Dc { value: 400.0 });
    c.inductor("L", inp, sw, 0.1, 20.0);
    c.switch("Q", sw, gnd, 1e-6, 1e8, Pwm::new(1e5, 0.5));
    c.diode("D", sw, out, 1e-6, 1e8, 0.0);
    c.voltage_source("Vout", out, gnd, Waveform::Dc { value: 800.0 });
    let opts = SwitchingOptions::new(1e-4, 1e-7);
    let res = c.switching_transient(&opts, None).unwrap();
    // Two devices with a thermal resistance so small that they stay at 25 °C.
    let mut network = ThermalNetwork::new(2);
    network.add_resistance(Some(0), None, 1e-6).unwrap();
    network.add_resistance(Some(1), None, 1e-6).unwrap();
    let th = CircuitThermal {
        network,
        device_nodes: vec![0, 1],
        t_ambient: 25.0,
        options: FixedPointOptions::default(),
    };
    for (d, m, p, basis) in [
        (Some(schottky()), sic(), 15.0, TurnOnBasis::NoRecovery),
        (
            Some(diode(60e-6, None)),
            sic(),
            25.0,
            TurnOnBasis::IncludesRecovery,
        ),
        (
            Some(schottky()),
            plain(Some(WithRecovery)),
            25.0,
            TurnOnBasis::TooHigh,
        ),
        // A drawn diode without a part: unknown.
        (None, sic(), 25.0, TurnOnBasis::MaybeTooHigh),
    ] {
        let known = d.is_some();
        let devices = [
            spec("Q", Some(m), None),
            spec("D", None, d.or(Some(schottky()))),
        ];
        let devices = &devices[..if known { 2 } else { 1 }];
        let t = vec![25.0; devices.len()];
        let l = circuit_losses(&c, &res, (5e-5, 1e-4), devices, &t).unwrap();
        close(l.devices[0].losses.switching, p, 2e-3);
        assert_eq!(l.devices[0].turn_on, Some(basis));
        if !known {
            continue;
        }
        let o = ThermalRunOptions {
            update_interval: 1e-5,
            start: ThermalStart::Ambient,
            average_from: 5e-5,
            record_nodes: Vec::new(),
        };
        let mut go = |_| Control::Continue;
        let r = switching_transient_thermal(&c, devices, &th, &o, &opts, None, None, &mut go);
        let r = r.unwrap().losses;
        close(r.devices[0].losses.switching, p, 2e-3);
        assert_eq!(r.devices[0].turn_on, Some(basis));
    }
}

/// The turn-on of Q1 in the circuit `c` with `devices`: switching loss (W) and fit of E_on at 25 °C.
fn q1(c: &Circuit, devices: &[DeviceSpec]) -> (f64, Option<TurnOnBasis>) {
    let res = c.switching_transient(&SwitchingOptions::new(1e-4, 1e-7), None);
    let t = vec![25.0; devices.len()];
    let l = circuit_losses(c, &res.unwrap(), (5e-5, 1e-4), devices, &t).unwrap();
    (l.devices[0].losses.switching, l.devices[0].turn_on)
}

fn spec(name: &str, switch: Option<MosfetParams>, diode: Option<DiodeParams>) -> DeviceSpec {
    DeviceSpec {
        name: name.into(),
        switch: switch.map(|m| (name.into(), SwitchModel::Mosfet(m))),
        diode: diode.map(|d| (name.into(), d)),
        v_commutation: None,
        c_oss: 0.0,
    }
}

/// Two phases on the same rails, half a period apart. At a duty cycle of 0.5 the switch of one phase turns off at the
/// instant at which that of the other turns on; the freewheeling device is still the diode of the own phase. By hand,
/// boost 400 → 800 V and buck 800 → 400 V with 20 A per phase: 15 W as in the drawn boost above, at every duty cycle.
/// Resistors of 2 mΩ (0.04 V at 20 A) at the switch, at the diode or as a common shunt of both phases change nothing.
#[test]
fn interleaved_phases_find_their_own_diode() {
    let gnd = NodeId::GROUND;
    let variants = [true, false].map(|boost| {
        let at = [None, Some("switch"), Some("diode"), Some("shunt")];
        at.map(|r| [0.48, 0.5].map(|duty| (boost, r, duty)))
    });
    for (boost, r_at, duty) in variants.into_iter().flatten().flatten() {
        let mut c = Circuit::new();
        let via = |c: &mut Circuit, place: &str, node: NodeId| {
            if r_at != Some(place) {
                return node;
            }
            let k = c.elements.len();
            let n = c.add_node(&format!("n{k}"));
            c.resistor(&format!("R{k}"), node, n, 2e-3);
            n
        };
        let (low, high) = (c.add_node("low"), c.add_node("high"));
        c.voltage_source("Vlow", low, gnd, Waveform::Dc { value: 400.0 });
        c.voltage_source("Vhigh", high, gnd, Waveform::Dc { value: 800.0 });
        // The rail of both switches.
        let rail = via(&mut c, "shunt", if boost { gnd } else { high });
        for (k, phase) in [(1, 0.0), (2, 0.5)] {
            let sw = c.add_node(&format!("sw{k}"));
            let gate = Pwm {
                phase,
                ..Pwm::new(1e5, duty)
            };
            let (l, q, d) = (format!("L{k}"), format!("Q{k}"), format!("D{k}"));
            let at_q = via(&mut c, "switch", sw);
            let at_d = via(&mut c, "diode", sw);
            if boost {
                c.inductor(&l, low, sw, 0.1, 20.0);
                c.switch(&q, at_q, rail, 1e-6, 1e8, gate);
                c.diode(&d, at_d, high, 1e-6, 1e8, 0.0);
            } else {
                c.inductor(&l, sw, low, 0.1, 20.0);
                c.switch(&q, rail, at_q, 1e-6, 1e8, gate);
                c.diode(&d, gnd, at_d, 1e-6, 1e8, 0.0);
            }
        }
        for (m, p, basis) in [
            (sic(), 15.0, TurnOnBasis::NoRecovery),
            (plain(Some(WithRecovery)), 25.0, TurnOnBasis::TooHigh),
        ] {
            let (got, fit) = q1(
                &c,
                &[
                    spec("Q1", Some(m.clone()), None),
                    spec("Q2", Some(m), None),
                    spec("D1", None, Some(schottky())),
                    spec("D2", None, Some(schottky())),
                ],
            );
            close(got, p, 2e-3);
            assert_eq!(fit, Some(basis), "boost {boost}, {r_at:?}, duty {duty}");
        }
    }
}

/// A resistor of 40 Ω at 800 V: 20 A at both edges, and no device turns off that could recover. 15 W as above.
#[test]
fn resistive_load_has_no_recovery() {
    let gnd = NodeId::GROUND;
    let mut c = Circuit::new();
    let (inp, d) = (c.add_node("in"), c.add_node("d"));
    c.voltage_source("V", inp, gnd, Waveform::Dc { value: 800.0 });
    c.resistor("R", inp, d, 40.0);
    c.switch("Q1", d, gnd, 1e-6, 1e8, Pwm::new(1e5, 0.5));
    let (p, fit) = q1(&c, &[spec("Q1", Some(sic()), None)]);
    close(p, 15.0, 2e-3);
    assert_eq!(fit, Some(TurnOnBasis::NoRecovery));
}

/// Simulated edges of an invented 1200 V SiC MOSFET at 800 V and 33 A, with the body diode of the same part as
/// freewheeling device; `recovery` is its charge storage.
fn edges(recovery: Option<Recovery>) -> DoublePulseResult {
    let (v_th, k) = transfer_from_points(1.8, (7.0, 17.0), (10.0, 63.0)).unwrap();
    let model = |recovery| MosfetModel {
        v_th,
        v_th_tc: 0.0,
        k,
        alpha: 1.8,
        mobility_exp: 0.0,
        lambda: 0.0,
        dibl: 0.0,
        v_smooth: 0.1,
        v_gs_on: 15.0,
        r_ds_on_25: 0.04,
        r_ds_on_tc: 0.0,
        c_gs: 2.8e-9,
        c_gd: CapacitanceCurve::constant(10e-12),
        c_ds: CapacitanceCurve::constant(120e-12),
        r_g_int: 1.0,
        body: Some(DiodeModel {
            v_f0: 3.0,
            v_f0_tc: 0.0,
            r_f: 0.03,
            r_f_tc: 0.0,
            v_smooth: 0.05,
            c_j: None,
            recovery,
        }),
    };
    let package = Package {
        l_d: 4e-9,
        l_s: 4e-9,
        l_g: 5e-9,
        kelvin_source: true,
    };
    let drive = GateDrive {
        v_on: 15.0,
        v_off: -4.0,
        r_g_on: 5.0,
        r_g_off: 5.0,
        t_edge: 5e-9,
    };
    DoublePulse {
        v_bus: 800.0,
        i_load: 33.0,
        t_j: 25.0,
        dut: model(None),
        package,
        drive,
        freewheel: Freewheel::Mosfet {
            model: Box::new(model(recovery)),
            package,
            drive,
        },
        l_loop: 15e-9,
        r_loop: 0.05,
        c_load: 0.0,
        t_window: 400e-9,
        rel_tol: 1e-4,
    }
    .run_to_end()
    .unwrap()
}

/// Why E_on depends on the freewheeling device, why E_rec is a loss of its own and why V·Q_rr is no measure of the
/// difference in E_on. The recovery charge Q flows from the supply through both devices, so the loss of the
/// whole leg rises by about V·Q plus the energy of the longer current rise. The switch and the diode share it.
#[test]
fn recovery_heats_the_switch_and_the_diode() {
    let without = edges(None);
    assert!(without.e_rec < 0.05 * without.on.energy);
    for tau in [15e-9, 30e-9] {
        let with = edges(Some(Recovery { tau, t_m: 10e-9 }));
        let in_switch = with.on.energy - without.on.energy;
        let in_diode = with.e_rec - without.e_rec;
        let leg = with.loss() - without.loss();
        // The switch sees a clear increase, and the diode has heat that E_on of the switch does not contain.
        assert!(in_switch > 0.2 * without.on.energy);
        assert!(in_diode > 0.05 * in_switch);
        // Nothing is counted twice: E_on and E_rec together do not exceed the loss of the leg.
        assert!(
            in_switch + in_diode < 1.05 * leg,
            "{in_switch} + {in_diode} > {leg}"
        );
    }
}
