//! Verification of the currents that radiate, calculated from the circuit (jouleon/jouleon#453): the
//! common-mode current of a supply cable and the current of a commutation loop from 30 MHz to 300 MHz against
//! ngspice (`tests/ngspice/cable_current.py`).

use jouleon_core::circuit::detailed::{
    CapacitanceCurve, DiodeModel, GateDrive, MosfetModel, Package, Recovery, WindowDevice,
    WindowDeviceKind,
};
use jouleon_core::circuit::{Circuit, Control, NodeId, Pwm, Waveform};
use jouleon_core::emc::{
    source_currents, ArtificialNetwork, CableGeometry, NetworkPort, RealEdges,
    SourceCurrentOptions, StrayInductance, SupplyCable,
};
use jouleon_core::Error;

const GND: NodeId = NodeId::GROUND;

fn dc(value: f64) -> Waveform {
    Waveform::Dc { value }
}

fn device(element: &str) -> WindowDevice {
    let curve = |c0, c1, v1| CapacitanceCurve {
        points: vec![(0.0, c0), (v1, c1)],
    };
    WindowDevice {
        element: element.into(),
        t_j: 25.0,
        kind: WindowDeviceKind::Mosfet {
            body: Some(format!("{element}.body")),
            model: Box::new(MosfetModel {
                v_th: 5.0,
                v_th_tc: -0.008,
                k: 6.0,
                alpha: 1.6,
                mobility_exp: 0.5,
                lambda: 0.003,
                dibl: 0.0,
                v_smooth: 0.2,
                v_gs_on: 15.0,
                r_ds_on_25: 0.040,
                r_ds_on_tc: 0.005,
                c_gs: 2e-9,
                c_gd: curve(0.4e-9, 0.02e-9, 60.0),
                c_ds: curve(1.5e-9, 0.15e-9, 100.0),
                r_g_int: 2.0,
                body: Some(DiodeModel {
                    v_f0: 2.5,
                    v_f0_tc: -0.002,
                    r_f: 0.02,
                    r_f_tc: 0.0,
                    v_smooth: 0.05,
                    c_j: None,
                    recovery: Some(Recovery {
                        tau: 20e-9,
                        t_m: 12e-9,
                    }),
                }),
            }),
            package: Package {
                l_d: 3e-9,
                l_s: 5e-9,
                l_g: 4e-9,
                kelvin_source: true,
            },
            drive: GateDrive {
                v_on: 15.0,
                v_off: -4.0,
                r_g_on: 10.0,
                r_g_off: 10.0,
                t_edge: 5e-9,
            },
        },
    }
}

/// The half bridge of `tests/ngspice/cable_current.py`: 400 V, 15 A, 100 kHz, 5 µH networks,
/// two capacitors with ESR and ESL, 4.7 nF from each line to the reference, 100 pF at the
/// switching node.
///
/// A supply cable of `length` in m lies between the networks and the bridge; `bare` leaves out the
/// capacitors to the reference.
fn half_bridge(bare: bool, length: f64) -> (Circuit, SupplyCable, RealEdges) {
    let mut c = Circuit::new();
    let names = [
        "q", "p0", "n0", "f1", "f2", "p1", "n1", "x1", "x2", "y1", "y2", "sw",
    ];
    let [q, p0, n0, f1, f2, p1, n1, x1, x2, y1, y2, sw] = names.map(|n| c.add_node(n));
    c.voltage_source("Vs", q, n0, dc(400.0))
        .resistor("Rs", q, p0, 1.0);
    for (name, supply, equipment) in [("AN1", p0, f1), ("AN2", n0, f2)] {
        let port = NetworkPort {
            supply,
            equipment,
            reference: GND,
        };
        ArtificialNetwork::LINE_5_UH
            .add_to(&mut c, name, port)
            .unwrap();
    }
    let mut g = Pwm::new(100e3, 0.5);
    g.t_dead = 200e-9;
    c.voltage_source("W1", f1, p1, dc(0.0))
        .voltage_source("W2", f2, n1, dc(0.0))
        .capacitor("Cx", p1, x1, 10e-6, 392.0)
        .resistor("Rx", x1, x2, 5e-3)
        .voltage_source("Lx", x2, n1, dc(0.0))
        .capacitor("Cd", p1, y1, 1e-6, 392.0)
        .resistor("Rd", y1, y2, 20e-3)
        .voltage_source("Ld", y2, n1, dc(0.0))
        .mosfet("Q1", p1, sw, 0.04, 1e8, g.clone(), 0.02, 2.5)
        .mosfet("Q2", sw, n1, 0.04, 1e8, g.complement(), 0.02, 2.5)
        .capacitor("Cpar", sw, GND, 100e-12, -196.0)
        .current_source("Iload", sw, n1, dc(15.0));
    if !bare {
        c.capacitor("Cyp", p1, GND, 4.7e-9, 196.0)
            .capacitor("Cyn", n1, GND, 4.7e-9, -196.0);
    }
    let stray = |element: &str, l| StrayInductance {
        element: element.into(),
        l,
    };
    let real = RealEdges {
        devices: vec![device("Q1"), device("Q2")],
        t_dead: 0.0,
        stray: vec![stray("Lx", 20e-9), stray("Ld", 10e-9)],
        rel_tol: 1e-4,
    };
    let cable = SupplyCable {
        sources: ["W1".into(), "W2".into()],
        reference: GND,
        geometry: CableGeometry::new(length, 0.05),
    };
    (c, cable, real)
}

/// Readings of the peak detector from the script with TMAX = 0.05 ns for a cable of 0.5 m: tuned frequency
/// in Hz, common-mode current of the cable and current of the capacitor in the commutation loop in dBµA.
#[rustfmt::skip]
const NGSPICE: [(f64, f64, f64); 13] = [
    (30e6, 35.38, 99.95),
    (40e6, 33.23, 111.19),
    (50e6, 19.85, 91.71),
    (60e6, 15.61, 83.99),
    (70e6, 13.32, 78.56),
    (85e6, 11.75, 75.77),
    (100e6, 20.42, 68.79),
    (120e6, 8.48, 55.08),
    (150e6, 3.82, 43.70),
    (180e6, 0.31, 33.58),
    (200e6, 0.20, 28.55),
    (250e6, 6.91, 19.22),
    (300e6, 13.74, 15.36),
];

/// The same for 1 m without the capacitors from the lines to the reference ("bare").
#[rustfmt::skip]
const NGSPICE_BARE: [(f64, f64, f64); 13] = [
    (30e6, 70.70, 92.33),
    (40e6, 64.31, 90.54),
    (50e6, 60.02, 89.24),
    (60e6, 57.54, 88.53),
    (70e6, 57.21, 89.50),
    (85e6, 63.41, 91.68),
    (100e6, 51.76, 73.31),
    (120e6, 47.06, 69.34),
    (150e6, 61.11, 65.68),
    (180e6, 42.92, 61.21),
    (200e6, 38.09, 59.03),
    (250e6, 34.01, 53.83),
    (300e6, 47.54, 47.67),
];

fn matches_ngspice(
    bare: bool,
    length: f64,
    settle_periods: usize,
    want: &[(f64, f64, f64)],
    tolerance: impl Fn(f64) -> f64,
) {
    let (c, cable, real) = half_bridge(bare, length);
    let mut o = SourceCurrentOptions::new(10e-6, real);
    o.settle_periods = settle_periods;
    let r = source_currents(&c, Some(&cable), &["Ld".into()], &o, &mut |_| {
        Control::Continue
    })
    .unwrap();
    let common = r.cable.as_ref().unwrap();
    for &(f, cable, element) in want {
        let k = r.f.iter().position(|x| (x - f).abs() < 1.0).unwrap();
        let got = [common.peak[k], r.elements[0].peak[k]];
        println!("{f}: {got:.2?} [{cable}, {element}]");
        for (got, want) in got.into_iter().zip([cable, element]) {
            assert!(
                (got - want).abs() < tolerance(f),
                "{f} Hz: {got} instead of {want}"
            );
        }
        // The networks have less than Z_cm: the largest current flows there, and where the
        // cable is half a wavelength at the converter as well.
        assert!(r.place[k] == 0.0 || (r.place[k] - length).abs() < 1e-9);
        assert!(common.peak[k] >= common.quasi_peak[k]);
        assert!(common.quasi_peak[k] >= common.average[k]);
    }
    // The first period still settles from the ideal switches.
    assert!(
        settle_periods == 1 || r.repeat_change < 0.1,
        "{}",
        r.repeat_change
    );
    assert_eq!((r.f[0], r.f[r.f.len() - 1]), (30e6, 300e6));
}

#[test]
fn half_bridge_with_a_cable_matches_ngspice() {
    matches_ngspice(false, 0.5, 2, &NGSPICE, |_| 0.15);
}

/// Without capacitors to the reference the common-mode current is 40 dB higher, and the cable reaches the
/// switching node. In the time domain it is a chain of sections of λ/16 at 300 MHz, whose resonance there
/// lies x²/6 = 0.6 % too low (x = π/16), and the devices see that: at the resonance of the cable of 1 m at
/// 300 MHz, where the current changes by many dB within some MHz, it is allowed to be 1.5 dB off.
#[test]
fn half_bridge_without_y_capacitors_matches_ngspice() {
    matches_ngspice(true, 1.0, 1, &NGSPICE_BARE, |f| {
        if f == 300e6 {
            1.5
        } else {
            0.15
        }
    });
}

#[test]
fn bad_cases_are_errors() {
    let (c, cable, real) = half_bridge(false, 1.5);
    let o = SourceCurrentOptions::new(10e-6, real);
    let run = |c: &Circuit, cable: &SupplyCable, elements: &[String], o: &SourceCurrentOptions| {
        source_currents(c, Some(cable), elements, o, &mut |_| Control::Continue).unwrap_err()
    };
    let invalid = |e: Error| assert!(matches!(e, Error::InvalidParameter(_)), "{e}");
    let unsupported = |e: Error| assert!(matches!(e, Error::Unsupported(_)), "{e}");
    let with = |change: &dyn Fn(&mut SourceCurrentOptions)| {
        let mut o = o.clone();
        change(&mut o);
        run(&c, &cable, &[], &o)
    };
    for period in [0.0, -1e-5, f64::NAN] {
        invalid(with(&|o| o.period = period));
    }
    unsupported(with(&|o| o.period = 1e-3));
    invalid(with(&|o| o.settle_periods = 0));
    // More than 3 million time steps.
    invalid(with(&|o| o.settle_periods = 60));
    // A device with real edges has no element current.
    for name in ["Q1", "nothing"] {
        invalid(run(&c, &cable, &[name.into()], &o));
    }
    for (a, b) in [("W1", "W1"), ("W1", "Rs"), ("Vs", "W2"), ("nothing", "W2")] {
        let sources = [a.into(), b.into()];
        invalid(run(
            &c,
            &SupplyCable {
                sources,
                ..cable.clone()
            },
            &[],
            &o,
        ));
    }
    let reference = NodeId(99);
    invalid(run(
        &c,
        &SupplyCable {
            reference,
            ..cable.clone()
        },
        &[],
        &o,
    ));
    let new = CableGeometry::new;
    for geometry in [
        new(0.0, 0.05),
        new(18.1, 0.05),
        new(1.5, 0.004),
        new(1.5, f64::NAN),
        CableGeometry {
            spacing: 1e-3,
            ..new(1.5, 0.05)
        },
        CableGeometry {
            radius: 0.0,
            ..new(1.5, 0.05)
        },
    ] {
        invalid(run(
            &c,
            &SupplyCable {
                geometry,
                ..cable.clone()
            },
            &[],
            &o,
        ));
    }
    // A source that is not constant, and a circuit that does not switch.
    let mut pulsed = c.clone();
    let wave = Waveform::Sine {
        offset: 0.0,
        amplitude: 1.0,
        f: 100e3,
        phase: 0.0,
    };
    pulsed.current_source("I2", NodeId(1), GND, wave);
    unsupported(run(&pulsed, &cable, &[], &o));
    let mut still = c.clone();
    still.elements.retain(|e| !e.is_switched());
    unsupported(run(&still, &cable, &[], &o));
    // The user stops.
    let stopped = source_currents(&c, Some(&cable), &[], &o, &mut |_| Control::Stop);
    assert!(matches!(stopped, Err(Error::Cancelled)));
}
