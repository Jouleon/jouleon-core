//! Turn-on energy through a leakage inductance ([`jouleon_core::losses::leakage_turn_on_factor`]) against
//! simulated switching edges, and the push-pull converter with it in mode 1 and mode 3.

use jouleon_core::circuit::detailed::{
    transfer_from_points, CapacitanceCurve, DiodeModel, DoublePulse, Freewheel, GateDrive,
    MosfetModel, Package,
};
use jouleon_core::circuit::templates::{
    simulate_periodic, JunctionTemperature, PeriodicResult, PeriodicTemplate, PushPullTemplate,
    TemplateDevice,
};
use jouleon_core::circuit::{PeriodicMode, PeriodicOptions};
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

/// A faster gate (5 Ω): the voltage collapses before the current is there, and the estimate is on the
/// safe side (too high), by less than 0.25 of the full energy.
#[test]
fn estimate_is_conservative_for_a_fast_gate() {
    let e_ref = e_on(50.0, 50.0, 1e-9, 5.0);
    let e_0 = e_on(24.0, 6.0, 1e-9, 5.0);
    for l in [6e-9, 17e-9, 60e-9] {
        let simulated = e_on(24.0, 6.0, l, 5.0) / e_0;
        let k = leakage_turn_on_factor(e_ref, 50.0, 50.0, 6.0, 24.0, l).unwrap();
        println!("{:5.0} nH: edges {simulated:.3}, model {k:.3}", l * 1e9);
        assert!(
            k > simulated && k - simulated < 0.25,
            "{l} H: {k} vs {simulated}"
        );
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
        e_scaling: EnergyScaling::linear(10.0, 100.0, 25.0),
    }
}

fn mode3(l_lk: f64) -> PeriodicResult {
    let switch = TemplateDevice::Mosfet {
        params: fet(),
        body_diode: None,
    };
    let rectifier = TemplateDevice::Diode(diode());
    let o = op();
    let t = PushPullTemplate::from_operating_point(
        &o,
        PushPullTemplate::nominal_c_out(&o).unwrap(),
        vec![switch.clone(), switch, rectifier.clone(), rectifier],
    )
    .unwrap()
    .with_leakage(l_lk)
    .unwrap();
    simulate_periodic(
        &PeriodicTemplate::PushPull(t),
        &JunctionTemperature::Fixed(25.0),
        &PeriodicOptions {
            ss_tol: 1e-7,
            loss_tol: 1e-4,
            ..PeriodicOptions::new(PeriodicMode::Shooting, 1e-7)
        },
    )
    .unwrap()
}

/// Hand numbers at 24 V, 6 A (I_v/n) and the assumed leakage 1e-3·n²·L_out = 16.875 nH: di/dt =
/// 50 A/24 ns·√0.12 = 0.721688 A/ns, factor 1/(1 + 16.875·0.721688/24) = 0.663378; E_on =
/// 60 µJ·0.12·0.48·0.663378 = 2.292634 µJ, E_off = 40 µJ·(7.3333/50)·0.96 = 5.632 µJ: 0.792463 W per
/// switch at 100 kHz.
#[test]
fn mode_1_hand_numbers() {
    let o = op();
    let l = o.assumed_leakage().unwrap();
    assert!((l - 16.875e-9).abs() < 1e-20);
    let (f, d) = (fet(), diode());
    let r = o
        .losses_with_leakage([&f, &f], [&d, &d], [25.0; 4], l)
        .unwrap();
    assert!((r.switches[0].switching - 0.792_463_4).abs() < 2e-6);
    let hard = o.losses([&f, &f], [&d, &d], [25.0; 4]).unwrap();
    assert!((hard.switches[0].switching - 0.9088).abs() < 1e-9);
    assert_eq!(hard.switches[1].conduction, r.switches[1].conduction);
    assert_eq!(hard.rectifiers, r.rectifiers);
    for l in [-1e-9, f64::NAN] {
        assert!(o
            .losses_with_leakage([&f, &f], [&d, &d], [25.0; 4], l)
            .is_err());
    }
    let flat = PushPullOperatingPoint { i_ripple: 0.0, ..o };
    assert_eq!(flat.assumed_leakage().unwrap(), 0.0);
}

/// Mode 1 and mode 3 give the same losses at the same leakage: 2 % for the magnetizing current and the
/// commutation time (L·I_v/(n·V_in) = 25 ns of 10 µs at 100 nH). The element losses add up to the device.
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
