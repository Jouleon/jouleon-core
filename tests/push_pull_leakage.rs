//! Turn-on energy through a leakage inductance ([`jouleon_core::losses::leakage_turn_on_factor`]) against
//! simulated switching edges, and the push-pull converter with it in mode 1 and mode 3.

use jouleon_core::circuit::detailed::{
    transfer_from_points, CapacitanceCurve, DiodeModel, DoublePulse, Freewheel, GateDrive,
    MosfetModel, Package,
};
use jouleon_core::circuit::templates::{
    simulate_periodic, JunctionTemperature, PeriodicResult, PeriodicTemplate, PushPullTemplate,
    TemplateDevice, TemplateThermal,
};
use jouleon_core::circuit::{PeriodicMode, PeriodicOptions};
use jouleon_core::coupling::FixedPointOptions;
use jouleon_core::losses::{leakage_turn_on_factor, DiodeParams, EnergyScaling, MosfetParams};
use jouleon_core::topology::PushPullOperatingPoint;

/// Invented round values of a 100 V silicon MOSFET with 4 mΩ.
fn silicon_100v() -> MosfetModel {
    let (v_th, k) = transfer_from_points(1.8, (4.5, 20.0), (5.5, 100.0)).unwrap();
    let curve = |points: [f64; 5]| CapacitanceCurve {
        points: [0.0, 10.0, 25.0, 50.0, 80.0]
            .into_iter()
            .zip(points.map(|c| c * 1e-12))
            .collect(),
    };
    MosfetModel {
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
        c_gd: curve([1200.0, 150.0, 60.0, 35.0, 30.0]),
        c_ds: curve([4800.0, 2050.0, 1240.0, 815.0, 670.0]),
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
    }
}

/// Turn-on energy in J of the detailed model: bus voltage (V), current (A), loop inductance (H), gate
/// resistance (Ω).
fn e_on(v: f64, i: f64, l: f64, r_g: f64) -> f64 {
    let package = Package {
        l_d: 0.0,
        l_s: 0.0,
        l_g: 1e-9,
        kelvin_source: true,
    };
    let drive = GateDrive {
        v_on: 10.0,
        v_off: 0.0,
        r_g_on: r_g,
        r_g_off: r_g,
        t_edge: 5e-9,
    };
    let m = silicon_100v();
    DoublePulse {
        v_bus: v,
        i_load: i,
        t_j: 25.0,
        dut: m.clone(),
        package,
        drive,
        freewheel: Freewheel::Mosfet {
            model: Box::new(m),
            package,
            drive,
        },
        l_loop: l,
        r_loop: 0.02,
        c_load: 0.0,
        t_window: 1e-6,
        rel_tol: 1e-4,
    }
    .run_to_end()
    .unwrap()
    .on
    .energy
}

/// The factor at 24 V, 6 A from the energy at 50 V, 50 A alone, against the edges of the detailed model
/// (relative to its energy at 1 nH). Tolerance 0.12 of the full energy: the model is an estimate, the split
/// of the edge into current rise and voltage fall is an assumption.
#[test]
fn factor_matches_simulated_edges() {
    let e_ref = e_on(50.0, 50.0, 1e-9, 20.0);
    let e_0 = e_on(24.0, 6.0, 1e-9, 20.0);
    let mut last = 1.0;
    for l in [3e-9, 10e-9, 17e-9, 30e-9, 60e-9, 100e-9] {
        let simulated = e_on(24.0, 6.0, l, 20.0) / e_0;
        let k = leakage_turn_on_factor(e_ref, 50.0, 50.0, 6.0, 24.0, l).unwrap();
        println!("{:5.0} nH: edges {simulated:.3}, model {k:.3}", l * 1e9);
        assert!((k - simulated).abs() < 0.12, "{l} H: {k} vs {simulated}");
        assert!(k < last && simulated < last + 0.02);
        last = k;
    }
}

/// A faster gate (5 Ω) or a higher voltage (48 V): the estimate is on the safe side (too high), by less
/// than 0.3 of the full energy. With the fast gate the voltage collapses before the current is there.
#[test]
fn estimate_is_conservative_for_a_fast_gate_or_a_higher_voltage() {
    for (r_g, v) in [(5.0, 24.0), (20.0, 48.0), (5.0, 48.0)] {
        let e_ref = e_on(50.0, 50.0, 1e-9, r_g);
        let e_0 = e_on(v, 6.0, 1e-9, r_g);
        for l in [6e-9, 17e-9, 60e-9] {
            let simulated = e_on(v, 6.0, l, r_g) / e_0;
            let k = leakage_turn_on_factor(e_ref, 50.0, 50.0, 6.0, v, l).unwrap();
            println!(
                "{r_g} Ω, {v} V, {:2.0} nH: edges {simulated:.3}, model {k:.3}",
                l * 1e9
            );
            assert!(
                k > simulated && k - simulated < 0.3,
                "{r_g} Ω, {v} V, {l} H: {k} vs {simulated}"
            );
        }
    }
}

fn op() -> PushPullOperatingPoint {
    PushPullOperatingPoint {
        v_in: 24.0,
        v_out: 12.0,
        i_out: 10.0,
        n: 1.5,
        i_ripple: 2.0,
        f_sw: 100e3,
    }
}

/// `example-si-100v` of the library (generic example part).
fn fet() -> MosfetParams {
    MosfetParams {
        r_ds_on_25: 4e-3,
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

fn diode() -> DiodeParams {
    DiodeParams {
        t_j_ref: 25.0,
        v_f0_ref: 0.4,
        v_f0_tc: 0.0,
        r_f_ref: 0.01,
        r_f_tc: 0.0,
        e_rec_ref: 5e-6,
        recovery: None,
        e_scaling: EnergyScaling::linear(10.0, 100.0, 25.0),
    }
}

fn mode3(l_lk: f64) -> PeriodicResult {
    let o = op();
    let c_out = PushPullTemplate::nominal_c_out(&o).unwrap();
    simulate(&o, l_lk, c_out, &JunctionTemperature::Fixed(25.0))
}

fn simulate(
    o: &PushPullOperatingPoint,
    l_lk: f64,
    c_out: f64,
    t_j: &JunctionTemperature,
) -> PeriodicResult {
    let switch = TemplateDevice::Mosfet {
        params: fet(),
        body_diode: None,
    };
    let rectifier = TemplateDevice::Diode(diode());
    let t = PushPullTemplate::from_operating_point(
        o,
        c_out,
        vec![switch.clone(), switch, rectifier.clone(), rectifier],
    )
    .unwrap()
    .with_leakage(l_lk)
    .unwrap();
    simulate_periodic(
        &PeriodicTemplate::PushPull(t),
        t_j,
        &PeriodicOptions {
            ss_tol: 1e-7,
            loss_tol: 1e-4,
            ..PeriodicOptions::new(PeriodicMode::Shooting, 1.0 / (100.0 * o.f_sw))
        },
    )
    .unwrap()
}

/// Hand numbers at 24 V, 6 A (I_v/n) and the assumed leakage 1e-3·n²·L_out = 16.875 nH: di/dt =
/// 50 A/24 ns·√0.12 = 0.721688 A/ns, loop 0.75·16.875 = 12.65625 nH, factor
/// 1/(1 + 12.65625·0.721688/24) = 0.724336; E_on = 60 µJ·0.12·0.48·0.724336 = 2.503304 µJ, E_off =
/// 40 µJ·(7.3333/50)·0.96 = 5.632 µJ: 0.813530 W per switch at 100 kHz.
/// Clamp: 2·f·½·12.65625 nH·(7.3333 A)²·72/48 = 0.102094 W.
#[test]
fn mode_1_hand_numbers() {
    let o = op();
    let l = o.assumed_leakage().unwrap();
    assert!((l - 16.875e-9).abs() < 1e-20);
    let (f, d) = (fet(), diode());
    let r = o
        .losses_with_leakage([&f, &f], [&d, &d], [25.0; 4], l)
        .unwrap();
    assert!((r.switches[0].switching - 0.813_530_4).abs() < 2e-6);
    let hard = o.losses([&f, &f], [&d, &d], [25.0; 4]).unwrap();
    assert!((hard.switches[0].switching - 0.9088).abs() < 1e-9);
    assert_eq!(hard.switches[1].conduction, r.switches[1].conduction);
    assert_eq!(hard.rectifiers, r.rectifiers);
    for l in [-1e-9, f64::NAN] {
        assert!(o
            .losses_with_leakage([&f, &f], [&d, &d], [25.0; 4], l)
            .is_err());
    }
    assert!((o.clamp_loss(l).unwrap() - 0.102_093_75).abs() < 1e-9);
    assert!(o.clamp_loss(f64::NAN).is_err() && o.clamp_loss(-1e-9).is_err());
    // A small ripple does not let the assumed leakage grow: at most 1e-3·24 V·1.5/(10 A·100 kHz) = 36 nH.
    for i_ripple in [0.5, 0.01, 0.0] {
        let flat = PushPullOperatingPoint { i_ripple, ..o };
        assert!((flat.assumed_leakage().unwrap() - 36e-9).abs() < 1e-20);
    }
    let idle = PushPullOperatingPoint {
        i_ripple: 0.0,
        i_out: 0.0,
        ..o
    };
    assert_eq!(idle.assumed_leakage().unwrap(), 0.0);
}

/// A small ripple of the output inductor has a steady state with the assumed leakage, and mode 3 agrees with mode 1
/// within 3 % on the losses of the switches. With half the limit of the leakage there was no convergence at the
/// first four points.
#[test]
fn small_ripple_converges_with_the_assumed_leakage() {
    for (i_out, i_ripple, f_sw, v_in) in [
        (20.0, 0.5, 50e3, 24.0),
        (20.0, 0.5, 100e3, 24.0),
        (20.0, 0.5, 300e3, 30.0),
        (10.0, 0.5, 100e3, 30.0),
        (20.0, 1.0, 100e3, 24.0),
    ] {
        let o = PushPullOperatingPoint {
            v_in,
            i_out,
            i_ripple,
            f_sw,
            ..op()
        };
        let l = o.assumed_leakage().unwrap();
        let c_out = PushPullTemplate::nominal_c_out(&o).unwrap();
        let r = simulate(&o, l, c_out, &JunctionTemperature::Fixed(25.0));
        let (f, d) = (fet(), diode());
        let m = o
            .losses_with_leakage([&f, &f], [&d, &d], [25.0; 4], l)
            .unwrap();
        let (a, s) = (m.switches[0].total(), r.losses.devices[0].losses.total());
        assert!(
            (s - a).abs() < 0.03 * a,
            "{i_out} {i_ripple} {f_sw} {v_in}: {a} {s}"
        );
    }
}

/// Mode 1 and mode 3 give the same losses at the same leakage: 2 % for the magnetizing current and the
/// commutation time (0.75·L·I_v/(n·V_in) = 19 ns of 10 µs at 100 nH), and the same clamp loss. The element
/// losses add up to the device.
#[test]
fn both_modes_agree_over_the_leakage() {
    let o = op();
    for l in [5e-9, o.assumed_leakage().unwrap(), 100e-9] {
        let r = mode3(l);
        let (f, d) = (fet(), diode());
        let m = o
            .losses_with_leakage([&f, &f], [&d, &d], [25.0; 4], l)
            .unwrap();
        let expected = [
            m.switches[0],
            m.switches[1],
            m.rectifiers[0],
            m.rectifiers[1],
        ];
        let clamp = r.power("V_cl").unwrap();
        let want = o.clamp_loss(l).unwrap();
        assert!(
            (clamp - want).abs() < 0.03 * want,
            "{l} H: {clamp} vs {want}"
        );
        for (a, b) in r.losses.devices.iter().zip(expected) {
            for (what, x, y) in [
                ("conduction", a.losses.conduction, b.conduction),
                ("switching", a.losses.switching, b.switching),
            ] {
                assert!(
                    (x - y).abs() < 0.02 * y,
                    "{l} H {} {what}: {x} vs {y}",
                    a.name
                );
            }
            let sum: f64 = r
                .element_losses
                .iter()
                .filter(|e| e.device == a.name)
                .map(|e| e.total())
                .sum();
            assert!((sum - a.losses.total()).abs() < 1e-12);
        }
    }
}

/// The losses of one device differ by about 1e-3 between two steady states, because the rectifier snubbers
/// ring. The junction temperatures settle all the same, at every operating point and within a few passes, and
/// follow T_a + R_th·P within that noise. With the thermal tolerance of 1e-6 K alone it was luck: the third point
/// took 44 passes here, and all 500 without success in a project with slightly different parts.
#[test]
fn junction_temperatures_settle_above_the_noise_of_the_losses() {
    for (f_sw, v_in, i_out) in [
        (100e3, 24.0, 10.0),
        (80e3, 23.0, 7.0),
        (
            66_060.511_123_747_11,
            22.004_206_672_503_006,
            10.503_334_357_820_961,
        ),
        (140e3, 26.0, 12.0),
    ] {
        let o = PushPullOperatingPoint {
            f_sw,
            v_in,
            i_out,
            ..op()
        };
        let l_lk = o.assumed_leakage().unwrap();
        let th = TemplateThermal {
            t_ambient: 40.0,
            r_th_ja: vec![2.5; 4],
            options: FixedPointOptions::default(),
        };
        let r = simulate(&o, l_lk, 100e-6, &JunctionTemperature::Coupled(th));
        assert!(r.thermal_iterations <= 10, "{}", r.thermal_iterations);
        let rise = r.t_j.iter().fold(0.0_f64, |m, t| m.max(t - 40.0));
        for (d, t_j) in r.losses.devices.iter().zip(&r.t_j) {
            let target = 40.0 + 2.5 * d.losses.total();
            assert!((t_j - target).abs() <= 1e-3 * rise, "{t_j} vs {target}");
        }
    }
}
