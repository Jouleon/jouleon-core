//! Switching energies that depend on the junction temperature, and the turn-on and recovery losses of the
//! flyback and the full bridge, which commutate through a leakage inductance.

use jouleon_core::circuit::detailed::{
    transfer_from_points, CapacitanceCurve, DiodeModel, DoublePulse, Freewheel, GateDrive,
    MosfetModel, Package,
};
use jouleon_core::circuit::templates::{
    simulate_periodic, BoostTemplate, BuckTemplate, DabTemplate, FlybackTemplate,
    FullBridgeTemplate, JunctionTemperature, PeriodicTemplate, PushPullTemplate, TemplateDevice,
};
use jouleon_core::circuit::{PeriodicMode, PeriodicOptions};
use jouleon_core::losses::{DiodeParams, EnergyScaling, MosfetParams};
use jouleon_core::topology::{
    BoostOperatingPoint, BoostRectifier, BuckOperatingPoint, DabOperatingPoint, FlybackMode,
    FlybackOperatingPoint, FullBridgeOperatingPoint, PushPullOperatingPoint,
};

#[track_caller]
fn close(got: f64, want: f64, rel: f64) {
    assert!(
        (got - want).abs() <= rel * want.abs(),
        "{got} instead of {want}"
    );
}

/// Generic example MOSFET (not a real part): E_on +0.4 %/K, E_off +0.1 %/K, so ×1.4 and ×1.1 at 125 °C.
fn fet() -> MosfetParams {
    MosfetParams {
        r_ds_on_25: 0.04,
        r_ds_on_tc: 0.0,
        e_on_ref: 240e-6,
        e_off_ref: 80e-6,
        i_ref: 40.0,
        v_ref: 800.0,
        e_on_tc: 0.004,
        e_off_tc: 0.001,
        freewheel: Default::default(),
    }
}

/// [`fet`] with the energies of 125 °C written down as constants.
fn fet_125() -> MosfetParams {
    MosfetParams {
        e_on_ref: 336e-6,
        e_off_ref: 88e-6,
        e_on_tc: 0.0,
        e_off_tc: 0.0,
        freewheel: Default::default(),
        ..fet()
    }
}

/// Generic example diode (not a real part), temperature independent.
fn diode() -> DiodeParams {
    DiodeParams {
        t_j_ref: 25.0,
        v_f0_ref: 0.8,
        v_f0_tc: 0.0,
        r_f_ref: 0.02,
        r_f_tc: 0.0,
        e_rec_ref: 60e-6,
        recovery: None,
        e_scaling: EnergyScaling::linear(40.0, 800.0, 25.0),
    }
}

/// Switching loss in W of every device in mode 3 at the fixed junction temperature `t_j` in °C.
fn mode3(t: PeriodicTemplate, f_sw: f64, t_j: f64) -> Vec<f64> {
    let opts = PeriodicOptions {
        ss_tol: 1e-7,
        loss_tol: 1e-5,
        ..PeriodicOptions::new(PeriodicMode::Shooting, 1.0 / (100.0 * f_sw))
    };
    let r = simulate_periodic(&t, &JunctionTemperature::Fixed(t_j), &opts).unwrap();
    let parts = |k: usize| {
        let name = &r.losses.devices[k].name;
        r.element_losses
            .iter()
            .filter(|e| &e.device == name)
            .map(|e| e.switching + e.reverse_recovery)
            .sum::<f64>()
    };
    let devices = &r.losses.devices;
    // The split per element adds up to the loss of the device.
    (0..devices.len()).for_each(|k| close(parts(k), devices[k].losses.switching, 1e-12));
    devices.iter().map(|d| d.losses.switching).collect()
}

fn buck() -> BuckOperatingPoint {
    BuckOperatingPoint {
        v_in: 800.0,
        v_out: 400.0,
        i_out: 20.0,
        i_ripple: 8.0,
        f_sw: 1e5,
    }
}

fn flyback(i_out: f64, l_lk: f64, c_oss: f64) -> FlybackOperatingPoint {
    FlybackOperatingPoint {
        v_in: 400.0,
        v_out: 24.0,
        i_out,
        n: 8.0,
        l_m: 1.2e-3,
        l_lk,
        v_clamp: 300.0,
        f_sw: 1e5,
        c_oss,
    }
}

/// E(T_j) = E_ref·(1 + TC·(T_j − 25 °C)) and its range checks.
#[test]
fn energies_follow_the_temperature() {
    let (on, off) = fet().switching_energies(125.0).unwrap();
    close(on, 336e-6, 1e-14);
    close(off, 88e-6, 1e-14);
    assert_eq!(fet().switching_energies(25.0).unwrap(), (240e-6, 80e-6));
    // Below 25 − 1/0.004 = −225 °C the turn-on energy would be negative.
    assert!(fet().switching_energies(-230.0).is_err());
    assert!(fet().switching_energies(f64::NAN).is_err());
    let bad = MosfetParams {
        e_on_tc: f64::INFINITY,
        ..fet()
    };
    assert!(bad.validate().is_err());
}

/// Buck, by hand: the high side turns on at 16 A and off at 24 A against 800 V, so at 125 °C it loses
/// 1e5·(336e-6·16 + 88e-6·24)/40 = 13.44 + 5.28 = 18.72 W, at 25 °C 9.6 + 4.8 = 14.4 W.
#[test]
fn buck_switching_loss_at_temperature() {
    let run = |t: f64| {
        let m1 = buck().losses(&fet(), &fet(), (t, 60.0)).unwrap();
        let tpl = BuckTemplate::from_operating_point(&buck(), 50e-6, &fet(), &fet()).unwrap();
        (
            m1.high_side.switching,
            mode3(PeriodicTemplate::Buck(tpl), 1e5, t)[0],
        )
    };
    for (t, want) in [(25.0, 14.4), (125.0, 18.72)] {
        let (m1, m3) = run(t);
        close(m1, want, 1e-12);
        close(m3, want, 1e-3);
    }
    // The coupled temperature uses the same energies: T_j = T_a + R·P(T_j).
    let r = buck()
        .losses_coupled(&fet(), &fet(), (2.0, 2.0), 40.0)
        .unwrap();
    let p = buck()
        .losses(&fet(), &fet(), (r.t_j_high_side, r.t_j_low_side))
        .unwrap();
    close(r.t_j_high_side, 40.0 + 2.0 * p.high_side.total(), 1e-6);
}

/// A converter without leakage gives at 125 °C what it gives with the energies of 125 °C as constants, in
/// both modes.
#[test]
fn hard_switched_converters_use_the_energies_of_their_temperature() {
    let same = |a: Vec<f64>, b: Vec<f64>| {
        assert!(a.iter().any(|x| *x > 0.0));
        a.iter().zip(&b).for_each(|(a, b)| close(*a, *b, 1e-9));
    };
    let (t, hot) = (125.0, [fet(), fet_125()]);

    let op = BoostOperatingPoint {
        v_in: 400.0,
        v_out: 800.0,
        i_out: 10.0,
        i_ripple: 6.0,
        f_sw: 1e5,
    };
    for diode_rectifier in [false, true] {
        let [a, b] = hot.clone().map(|m| {
            let rect = if diode_rectifier {
                BoostRectifier::Diode(diode())
            } else {
                BoostRectifier::Synchronous(m.clone())
            };
            let l = op.losses(&rect, &m, (t, t)).unwrap();
            let tpl = BoostTemplate::from_operating_point(&op, 50e-6, &rect, &m).unwrap();
            let mut v = mode3(PeriodicTemplate::Boost(tpl), 1e5, t);
            v.extend([l.high_side.switching, l.low_side.switching]);
            v
        });
        same(a, b);
    }

    // Small phase shift and v_out far from v_in/n: the secondary bridge switches hard.
    let op = DabOperatingPoint {
        v_in: 800.0,
        v_out: 300.0,
        n: 2.0,
        l_s: 40e-6,
        phase_shift: 0.2,
        f_sw: 1e5,
    };
    let [a, b] = hot.map(|m| {
        let l = op.losses(&vec![m.clone(); 8], &[t; 8]).unwrap();
        let device = TemplateDevice::Mosfet {
            params: m,
            body_diode: None,
        };
        let tpl = DabTemplate::from_operating_point(&op, vec![device; 8]).unwrap();
        let mut v = mode3(PeriodicTemplate::Dab(tpl), 1e5, t);
        v.extend(l.switches.iter().map(|s| s.losses.switching));
        v
    });
    assert!(a[4] > 1.0 && a[12] > 1.0, "{a:?}");
    same(a, b);
}

/// Converters whose current commutates through a leakage: the temperature scales the energies, 1.4 for E_on and
/// 1.1 for E_off at 125 °C, but not the part of E_on that the leakage leaves, because the current rise time is
/// that of 25 °C (`losses/leakage.rs`). In both modes; the resistance is constant, so the currents are the same.
#[test]
fn temperature_does_not_change_the_part_that_the_leakage_leaves() {
    let ratio = |what: &str, factor: f64, run: &dyn Fn(&MosfetParams, f64) -> Vec<f64>| {
        let mut m = MosfetParams {
            r_ds_on_tc: 0.0,
            ..fet()
        };
        match what {
            "on" => m.e_off_ref = 0.0,
            _ => m.e_on_ref = 0.0,
        }
        for (hot, cold) in run(&m, 125.0).iter().zip(run(&m, 25.0)) {
            assert!(cold > 1e-3, "{what}: {cold}");
            close(*hot, factor * cold, 1e-6);
        }
    };

    let op = flyback(10.0, 3e-6, 0.0);
    let run = |m: &MosfetParams, t: f64| {
        let l = op.losses(m, &diode(), (t, t)).unwrap();
        let tpl = FlybackTemplate::from_operating_point(&op, 1e-3, m, &diode()).unwrap();
        let v = mode3(PeriodicTemplate::Flyback(tpl), 1e5, t);
        vec![v[0], l.switch.switching]
    };
    ratio("on", 1.4, &run);
    ratio("off", 1.1, &run);

    let op = PushPullOperatingPoint {
        v_in: 24.0,
        v_out: 8.0,
        i_out: 10.0,
        n: 2.0,
        i_ripple: 2.0,
        f_sw: 1e5,
    };
    let run = |m: &MosfetParams, t: f64| {
        let l = op
            .losses_with_leakage([m, m], [&diode(), &diode()], [t; 4], 20e-9)
            .unwrap();
        let sw = TemplateDevice::Mosfet {
            params: m.clone(),
            body_diode: None,
        };
        let d = TemplateDevice::Diode(diode());
        let tpl =
            PushPullTemplate::from_operating_point(&op, 100e-6, vec![sw.clone(), sw, d.clone(), d]);
        let tpl = tpl.unwrap().with_leakage(20e-9).unwrap();
        let v = mode3(PeriodicTemplate::PushPull(tpl), 1e5, t);
        vec![v[0], v[1], l.switches[0].switching]
    };
    ratio("on", 1.4, &run);
    ratio("off", 1.1, &run);
}

/// Phase-shifted full bridge with rectifier diodes: turn-off of the primary at the temperature of the switch,
/// and in both modes the recovery of every diode, 1e5·60e-6·(I_0/40)·(500/800) W with the
/// output-inductor current I_0 at the commutation.
#[test]
fn full_bridge_recovery_in_both_modes() {
    let op = FullBridgeOperatingPoint {
        v_in: 800.0,
        v_out: 400.0,
        i_out: 25.0,
        n: 1.6,
        l_lk: 5e-6,
        i_ripple: 5.0,
        f_sw: 1e5,
        c_oss: 0.0,
    };
    let t = 125.0;
    let l = op
        .losses(
            &std::array::from_fn(|_| fet()),
            &std::array::from_fn(|_| diode()),
            &[t; 8],
        )
        .unwrap();
    let w = op.waveforms().unwrap();
    let dev = |k: usize| {
        if k < 4 {
            TemplateDevice::Mosfet {
                params: fet(),
                body_diode: None,
            }
        } else {
            TemplateDevice::Diode(diode())
        }
    };
    let tpl =
        FullBridgeTemplate::from_operating_point(&op, 50e-6, (0..8).map(dev).collect()).unwrap();
    let m3 = mode3(PeriodicTemplate::FullBridge(tpl), 1e5, t);
    let rec = 1e5 * 60e-6 * (w.i_commutation / 40.0) * (500.0 / 800.0);
    assert!(rec > 1.5, "{rec}");
    for k in 0..4 {
        close(l.rectifier[k].switching, rec, 1e-12);
        // The on-state drops of the circuit lower the inductor ripple a little.
        close(m3[4 + k], rec, 2e-2);
        let i_off = if k < 2 { w.i_leading } else { w.i_lagging };
        close(l.primary[k].switching, 1e5 * 88e-6 * i_off / 40.0, 1e-12);
        close(m3[k], l.primary[k].switching, 3e-2);
    }
}

/// Flyback: the energy ½·C_oss·V² of the output capacitance counts only as far as it is larger than the
/// turn-off energy, in CCM at V_in + n·V_out = 592 V and in DCM at V_in = 400 V.
#[test]
fn flyback_output_capacitance() {
    let c = 120e-12;
    for (i_out, mode, v) in [
        (10.0, FlybackMode::Continuous, 592.0),
        (2.0, FlybackMode::Discontinuous, 400.0),
    ] {
        let run = |c_oss: f64| {
            let op = flyback(i_out, 3e-6, c_oss);
            assert_eq!(op.waveforms().unwrap().mode, mode);
            let l = op.losses(&fet(), &diode(), (25.0, 25.0)).unwrap();
            let tpl = FlybackTemplate::from_operating_point(&op, 1e-3, &fet(), &diode()).unwrap();
            let m3 = mode3(PeriodicTemplate::Flyback(tpl), 1e5, 25.0);
            (l, m3, op.waveforms().unwrap())
        };
        let ((l0, a0, w), (l, a, _)) = (run(0.0), run(c));
        let e_off = 80e-6 * (w.i_switch_off / 40.0) * (700.0 / 800.0);
        let more = 1e5 * (0.5 * c * v * v - e_off);
        assert!(more > 0.5, "{more}");
        close(l.switch.switching - l0.switch.switching, more, 1e-9);
        close(a[0] - a0[0], more, 1e-2);
        close(a[0], l.switch.switching, 1e-2);
        assert_eq!(l.rectifier, l0.rectifier);
        // A capacitance whose energy is smaller than E_off changes nothing.
        assert_eq!(run(1e-12).0, l0);
        let dcm = mode == FlybackMode::Discontinuous;
        assert_eq!(l.rectifier.switching == 0.0, dcm);
        assert_eq!(a[1].abs() < 1e-9, dcm, "{a:?}");
    }
    let bad = flyback(10.0, 3e-6, -1e-12);
    assert!(bad.waveforms().is_err());
}

/// Without leakage the flyback turns on hard: the model for L_lk → 0 goes to that value.
#[test]
fn flyback_is_continuous_at_zero_leakage() {
    let l = |l_lk: f64| {
        flyback(10.0, l_lk, 0.0)
            .losses(&fet(), &diode(), (25.0, 25.0))
            .unwrap()
    };
    // E_off is scaled at V_in + V_cl with leakage and at V_in + n·V_out without: compare E_on alone.
    let w = |l_lk: f64| flyback(10.0, l_lk, 0.0).waveforms().unwrap();
    let on = |l_lk: f64| {
        let w = w(l_lk);
        l(l_lk).switch.switching - 1e5 * 80e-6 * (w.i_switch_off / 40.0) * (w.v_switch_off / 800.0)
    };
    close(on(1e-12), on(0.0), 1e-3);
    close(
        l(1e-12).rectifier.switching,
        l(0.0).rectifier.switching,
        1e-6,
    );
    assert!(on(3e-6) < 0.3 * on(0.0) && on(3e-6) > 0.0);
}

/// Why only the part above E_off counts: with simulated edges the terminal energy of the turn-off holds the
/// energy of the output capacitance, and the turn-on heats the channel by that energy on top of its own
/// terminal energy. So E_on + E_off of a datasheet has it once.
#[test]
fn terminal_turn_off_energy_holds_the_capacitive_energy() {
    let (v_th, k) = transfer_from_points(1.8, (4.5, 20.0), (5.5, 100.0)).unwrap();
    // Linear capacitances: C_oss = 1 nF, ½·C·V² = 1.25 µJ at 50 V.
    let mosfet = MosfetModel {
        v_th,
        v_th_tc: 0.0,
        k,
        alpha: 1.8,
        mobility_exp: 0.0,
        lambda: 0.0,
        dibl: 0.0,
        v_smooth: 0.1,
        v_gs_on: 10.0,
        r_ds_on_25: 0.004,
        r_ds_on_tc: 0.007,
        c_gs: 5.3e-9,
        c_gd: CapacitanceCurve::constant(50e-12),
        c_ds: CapacitanceCurve::constant(950e-12),
        r_g_int: 1.0,
        body: Some(DiodeModel {
            v_f0: 0.7,
            v_f0_tc: 0.0,
            r_f: 0.003,
            r_f_tc: 0.0,
            v_smooth: 0.05,
            c_j: None,
            recovery: None,
        }),
    };
    let package = Package {
        l_d: 0.0,
        l_s: 0.0,
        l_g: 1e-9,
        kelvin_source: true,
    };
    let drive = GateDrive {
        v_on: 10.0,
        v_off: 0.0,
        r_g_on: 10.0,
        r_g_off: 10.0,
        t_edge: 5e-9,
    };
    let r = DoublePulse {
        v_bus: 50.0,
        i_load: 3.0,
        t_j: 25.0,
        dut: mosfet.clone(),
        package,
        drive,
        freewheel: Freewheel::Mosfet {
            model: Box::new(mosfet),
            package,
            drive,
        },
        l_loop: 2e-9,
        r_loop: 0.02,
        c_load: 0.0,
        t_window: 1e-6,
        rel_tol: 1e-4,
    }
    .run_to_end()
    .unwrap();
    let e_oss = 0.5 * 1e-9 * 50.0 * 50.0;
    println!("{:?}\n{:?}", r.on, r.off);
    // 10 %: the device blocks the bus voltage plus the forward voltage of the other body diode (3 % more energy),
    // and the charge of C_gd also passes the gate voltage (up to 2 %); the integrals end at 2 % of the edge.
    close(r.on.heat - r.on.energy, e_oss, 0.1);
    close(r.off.energy - r.off.heat, e_oss, 0.1);
    assert!(r.off.energy > 0.9 * e_oss, "{}", r.off.energy);
}
