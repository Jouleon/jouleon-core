//! Verification of the conducted emission (`emc`): a linear circuit against its closed form, and
//! a half bridge with real switching edges against ngspice
//! (`tests/ngspice/conducted_emission.py`).

use std::f64::consts::PI;

use jouleon_core::circuit::detailed::{
    CapacitanceCurve, DiodeModel, GateDrive, MosfetModel, Package, Recovery, WindowDevice,
    WindowDeviceKind,
};
use jouleon_core::circuit::{Circuit, Control, NodeId, Pwm, Waveform};
use jouleon_core::emc::{
    conducted_emission, conducted_emission_with, dbuv, harmonics, ArtificialNetwork, DetectorKind,
    EdgeModel, EmissionExtras, EmissionOptions, EmissionRun, MeasuringPorts, NetworkPort,
    RealEdges, StrayInductance, Trace,
};
use jouleon_core::Error;

const GND: NodeId = NodeId::GROUND;

fn dc(value: f64) -> Waveform {
    Waveform::Dc { value }
}

fn line(k: usize, d: &EmissionRun) -> usize {
    let f = k as f64 * d.disturbance.f_0;
    d.disturbance
        .f
        .iter()
        .position(|x| (x - f).abs() < 1.0)
        .unwrap()
}

/// Two networks between a supply of 100 V and the converter nodes `p`, `n`.
fn networks(c: &mut Circuit, an: ArtificialNetwork, p: NodeId, n: NodeId) -> MeasuringPorts {
    let (sp, sn) = (c.add_node("sp"), c.add_node("sn"));
    c.voltage_source("V", sp, sn, dc(100.0));
    let mut add = |name: &str, supply, equipment| {
        an.add_to(
            c,
            name,
            NetworkPort {
                supply,
                equipment,
                reference: GND,
            },
        )
        .unwrap()
    };
    MeasuringPorts {
        line_1: add("AN1", sp, p),
        line_2: add("AN2", sn, n),
        reference: GND,
    }
}

/// A switching node that jumps between the two lines feeds a common-mode current through C_p.
///
/// The bridge is ideal in effect (1 µΩ switches, 100 µF between the lines), so the node carries a
/// square wave of ±V/2 against the middle of the lines. For the common mode the two lines are in
/// parallel: V_k = (V/2)·4/(π k)/√2 (RMS, odd k) drives the loop of C_p and Z_AN/2, so the lines
/// carry |V_x| = V_k·|Z_AN/2| / |Z_AN/2 + 1/(jωC_p)|. The measuring port gets
/// |V_x|·R_m/|R_m + 1/(jωC_c)|. The supply between the networks does not matter for the common
/// mode.
///
/// Tolerance 0.15 dB: 0.07 dB from the straight lines between the time steps at the highest
/// frequency, the rest for the on-state resistance and the finite capacitor between the lines.
#[test]
fn common_mode_current_of_a_square_wave() {
    let an = ArtificialNetwork::LINE_50_UH;
    let (f_0, c_p) = (100e3, 200e-12);
    let mut c = Circuit::new();
    let (p, n, sw) = (c.add_node("p"), c.add_node("n"), c.add_node("sw"));
    let ports = networks(&mut c, an, p, n);
    let g = Pwm::new(f_0, 0.5);
    c.capacitor("Cx", p, n, 100e-6, 100.0)
        .switch("S1", p, sw, 1e-3, 1e9, g.clone())
        .switch("S2", sw, n, 1e-3, 1e9, g.complement())
        .capacitor("Cp", sw, GND, c_p, 0.0);
    let run = conducted_emission(&c, ports, &EmissionOptions::new(1.0 / f_0), &mut |_| {
        Control::Continue
    })
    .unwrap();
    for k in [3usize, 5, 11, 51, 101, 201, 299] {
        let w = 2.0 * PI * f_0 * k as f64;
        let v_k = 50.0 * 4.0 / (PI * k as f64) / 2f64.sqrt();
        let (r, x) = an.impedance(f_0 * k as f64).unwrap();
        let (r, x) = (r / 2.0, x / 2.0);
        let v_x = v_k * r.hypot(x) / r.hypot(x - 1.0 / (w * c_p));
        let port = an.r_measure / an.r_measure.hypot(1.0 / (w * an.c_couple));
        let want = dbuv(v_x * port);
        let at = line(k, &run);
        for trace in [Trace::Common, Trace::Line1, Trace::Line2] {
            let got = run.disturbance.levels(trace)[at];
            assert!(
                (got - want).abs() < 0.15,
                "{trace:?} k = {k}: {got} / {want}"
            );
        }
    }
    assert!(run.repeat_change < 0.1, "{}", run.repeat_change);
}

/// The same with a filter that brings the levels to and below the limits: 1 mH in each line and
/// 4.7 nF from each line to the reference.
///
/// Closed form with the symbols above: the node "lines" has the admittance
/// Y = jω·2·C_y + 2/(jωL_f + Z_AN) to the reference, V_x = V_k/(1 + Y/(jωC_p)), and a network gets
/// V_x·Z_AN/(jωL_f + Z_AN). Z_AN = (jωL + (C_s ‖ R_b)) ‖ (R_m + 1/(jωC_c)). The numbers were
/// calculated outside this crate. Tolerance: 0.07 dB from the straight lines between the time
/// steps at the highest frequency, 0.05 dB of reserve below.
#[test]
fn filtered_common_mode_of_a_square_wave() {
    let (f_0, c_p) = (100e3, 200e-12);
    let mut c = Circuit::new();
    let [p, n, sw, fp, fn_] = ["p", "n", "sw", "fp", "fn"].map(|x| c.add_node(x));
    let ports = networks(&mut c, ArtificialNetwork::LINE_50_UH, fp, fn_);
    let g = Pwm::new(f_0, 0.5);
    c.inductor("Lf1", fp, p, 1e-3, 0.0)
        .inductor("Lf2", fn_, n, 1e-3, 0.0)
        .capacitor("Cy1", p, GND, 4.7e-9, 50.0)
        .capacitor("Cy2", n, GND, 4.7e-9, -50.0)
        .capacitor("Cx", p, n, 100e-6, 100.0)
        .switch("S1", p, sw, 1e-3, 1e9, g.clone())
        .switch("S2", sw, n, 1e-3, 1e9, g.complement())
        .capacitor("Cp", sw, GND, c_p, 0.0);
    let run = conducted_emission(&c, ports, &EmissionOptions::new(1.0 / f_0), &mut |_| {
        Control::Continue
    })
    .unwrap();
    for (k, want) in [
        (3, 78.11),
        (5, 69.39),
        (11, 55.78),
        (21, 44.56),
        (51, 29.15),
        (101, 17.29),
        (201, 5.33),
    ] {
        let got = run.disturbance.common[line(k, &run)];
        assert!((got - want).abs() < 0.12, "k = {k}: {got} / {want}");
    }
}

/// The 40 mΩ device of `tests/ngspice/double_pulse.py` (invented round values).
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

/// The half bridge of `tests/ngspice/conducted_emission.py`: 400 V, 15 A, 100 kHz, 5 µH networks,
/// two capacitors with ESR and ESL, 4.7 nF from each line to the reference, 100 pF at the
/// switching node.
///
/// `filtered` puts the line filter of the script between the networks and the bridge.
fn half_bridge(filtered: bool) -> (Circuit, MeasuringPorts, RealEdges) {
    let mut c = Circuit::new();
    let names = ["q", "p0", "n0", "p1", "n1", "x1", "x2", "y1", "y2", "sw"];
    let [q, p0, n0, p1, n1, x1, x2, y1, y2, sw] = names.map(|n| c.add_node(n));
    let (e1, e2) = match filtered {
        true => (c.add_node("f1"), c.add_node("f2")),
        false => (p1, n1),
    };
    c.voltage_source("Vs", q, n0, dc(400.0))
        .resistor("Rs", q, p0, 1.0);
    let mut add = |name: &str, supply, equipment| {
        ArtificialNetwork::LINE_5_UH
            .add_to(
                &mut c,
                name,
                NetworkPort {
                    supply,
                    equipment,
                    reference: GND,
                },
            )
            .unwrap()
    };
    let ports = MeasuringPorts {
        line_1: add("AN1", p0, e1),
        line_2: add("AN2", n0, e2),
        reference: GND,
    };
    let mut g = Pwm::new(100e3, 0.5);
    g.t_dead = 200e-9;
    c.capacitor("Cx", p1, x1, 10e-6, 392.0)
        .resistor("Rx", x1, x2, 5e-3)
        .voltage_source("Lx", x2, n1, dc(0.0))
        .capacitor("Cd", p1, y1, 1e-6, 392.0)
        .resistor("Rd", y1, y2, 20e-3)
        .voltage_source("Ld", y2, n1, dc(0.0))
        .capacitor("Cyp", p1, GND, 4.7e-9, 196.0)
        .capacitor("Cyn", n1, GND, 4.7e-9, -196.0)
        .mosfet("Q1", p1, sw, 0.04, 1e8, g.clone(), 0.02, 2.5)
        .mosfet("Q2", sw, n1, 0.04, 1e8, g.complement(), 0.02, 2.5)
        .capacitor("Cpar", sw, GND, 100e-12, -196.0)
        .current_source("Iload", sw, n1, dc(15.0));
    let stray = |element: &str, l| StrayInductance {
        element: element.into(),
        l,
    };
    let mut strays = vec![stray("Lx", 20e-9), stray("Ld", 10e-9)];
    if filtered {
        for (k, outside, inside, v) in [("p", e1, p1, 196.0), ("n", e2, n1, -196.0)] {
            let name = |part: &str| format!("{part}{k}");
            let (y1, y2) = (c.add_node(&name("g1")), c.add_node(&name("g2")));
            c.inductor(&name("Lf"), outside, inside, 50e-6, 7.5)
                .capacitor(&name("Cf"), outside, inside, 10e-12, 0.0)
                .resistor(&name("Rf"), outside, inside, 300.0)
                .capacitor(&name("Cg"), outside, y1, 100e-9, v)
                .voltage_source(&name("Lg"), y1, y2, dc(0.0))
                .resistor(&name("Rg"), y2, GND, 0.5);
            strays.push(stray(&name("Lg"), 8e-9));
        }
    }
    let real = RealEdges {
        devices: vec![device("Q1"), device("Q2")],
        t_dead: 0.0,
        stray: strays,
        rel_tol: 1e-4,
    };
    (c, ports, real)
}

/// Levels of `tests/ngspice/conducted_emission.py` with TMAX = 0.1 ns: harmonic of 100 kHz, then
/// line 1, line 2, common mode and differential mode in dBµV.
#[rustfmt::skip]
const NGSPICE: [(usize, [f64; 4]); 19] = [
    (2, [78.64, 79.85, 71.56, 78.48]),
    (3, [93.32, 96.01, 94.42, 84.80]),
    (5, [100.71, 99.78, 100.05, 87.23]),
    (10, [103.56, 105.29, 103.89, 95.72]),
    (11, [105.80, 107.76, 106.69, 93.49]),
    (20, [100.88, 100.35, 100.61, 75.77]),
    (21, [91.24, 90.17, 90.68, 72.27]),
    (50, [81.01, 80.79, 76.37, 79.01]),
    (51, [90.95, 92.61, 91.30, 82.69]),
    (100, [85.21, 86.34, 75.80, 85.36]),
    (101, [80.43, 89.48, 84.37, 83.52]),
    (150, [88.23, 89.67, 75.18, 88.83]),
    (151, [78.20, 88.57, 79.45, 84.84]),
    (200, [90.70, 92.16, 74.37, 91.41]),
    (201, [85.66, 89.27, 74.90, 87.60]),
    (250, [93.30, 94.59, 73.49, 93.95]),
    (251, [91.04, 92.05, 70.17, 91.55]),
    (299, [96.52, 96.78, 63.20, 96.65]),
    (300, [96.98, 97.92, 72.84, 97.46]),
];

/// The same with "filter".
#[rustfmt::skip]
const NGSPICE_FILTER: [(usize, [f64; 4]); 19] = [
    (2, [85.58, 86.12, 85.81, 66.31]),
    (3, [103.23, 103.50, 103.37, 67.37]),
    (5, [84.58, 84.24, 84.41, 56.35]),
    (10, [62.64, 53.76, 59.11, 53.47]),
    (11, [61.63, 58.30, 59.85, 49.97]),
    (20, [49.06, 48.82, 48.92, 25.67]),
    (21, [39.05, 38.55, 38.72, 21.64]),
    (50, [24.83, 25.78, 20.69, 23.50]),
    (51, [34.80, 37.15, 35.55, 27.09]),
    (100, [31.12, 32.55, 21.84, 31.44]),
    (101, [25.65, 35.65, 30.43, 29.62]),
    (150, [37.00, 38.57, 24.10, 37.67]),
    (151, [27.10, 37.45, 28.29, 33.73]),
    (200, [41.90, 43.48, 25.85, 42.67]),
    (201, [37.02, 40.60, 26.25, 38.94]),
    (250, [46.62, 47.98, 26.95, 47.31]),
    (251, [44.49, 45.50, 23.89, 44.99]),
    (299, [51.77, 52.00, 18.46, 51.89]),
    (300, [52.22, 53.17, 27.98, 52.71]),
];

#[test]
fn half_bridge_with_real_edges_matches_ngspice() {
    let run = matches_ngspice(false, &NGSPICE);
    assert!((run.times[run.times.len() - 1] - 10e-6).abs() < 1e-15);
}

/// The same behind a line filter, 40 dB to 60 dB lower: the filter keeps ringing for far longer than
/// the two settling periods of the calculation, while the script waits 40 periods.
///
/// Tolerance 0.2 dB of the voltage of the lines: the levels of the script itself move by up to 0.3 dB
/// between TMAX = 0.4 ns and 0.2 ns, and a common mode 25 dB below the differential mode is the small
/// difference of two large voltages.
#[test]
fn filtered_half_bridge_with_real_edges_matches_ngspice() {
    matches_ngspice(true, &NGSPICE_FILTER);
}

fn matches_ngspice(filtered: bool, reference: &[(usize, [f64; 4])]) -> EmissionRun {
    let (c, ports, real) = half_bridge(filtered);
    let mut o = EmissionOptions::new(10e-6);
    o.edges = EdgeModel::Real(Box::new(real));
    let run = conducted_emission(&c, ports, &o, &mut |_| Control::Continue).unwrap();
    let tolerance = if filtered { 0.2 } else { 0.15 };
    let traces = [
        Trace::Line1,
        Trace::Line2,
        Trace::Common,
        Trace::Differential,
    ];
    for &(k, want) in reference {
        let at = line(k, &run);
        let on_the_lines = want[0].max(want[1]);
        for (trace, want) in traces.into_iter().zip(want) {
            let got = run.disturbance.levels(trace)[at];
            let error = if filtered {
                // As a part of the voltage of the lines, in dB.
                let volt = |level: f64| 10f64.powf(level / 20.0);
                dbuv(1e-6 * (1.0 + (volt(got) - volt(want)).abs() / volt(on_the_lines)))
            } else {
                (got - want).abs()
            };
            assert!(
                error < tolerance,
                "{trace:?} k = {k}: {got} instead of {want}"
            );
        }
    }
    assert!(run.repeat_change < 0.5, "{}", run.repeat_change);
    run
}

/// The unfiltered half bridge over 12 cycles, as if its waveforms repeated only with 8.3 kHz: the run in
/// pieces and the detectors of the receiver against the line spectrum of one cycle, which
/// `half_bridge_with_real_edges_matches_ngspice` checks. The losses and a current are the same, too.
#[test]
fn real_edges_over_many_cycles_give_the_line_spectrum() {
    let (c, ports, real) = half_bridge(false);
    let mut extras = EmissionExtras::default();
    extras.currents = vec!["Iload".into()];
    let run = |cycles: f64| {
        let mut o = EmissionOptions::new(cycles * 10e-6);
        o.edges = EdgeModel::Real(Box::new(real.clone()));
        o.f_max = 10e6;
        conducted_emission_with(&c, ports, &o, &extras, &mut |_| Control::Continue).unwrap()
    };
    let (one, many) = (run(1.0), run(12.0));
    let r = many.receiver.as_ref().unwrap();
    for trace in [
        Trace::Line1,
        Trace::Line2,
        Trace::Common,
        Trace::Differential,
    ] {
        let want = &one.run.disturbance;
        for (f, want) in want.f.iter().zip(want.levels(trace)) {
            if *want < 30.0 {
                continue;
            }
            for kind in [
                DetectorKind::Peak,
                DetectorKind::QuasiPeak,
                DetectorKind::Average,
            ] {
                let read = r.disturbance(kind);
                let at = read.f.iter().position(|x| (x - f).abs() < 1.0).unwrap();
                let got = read.levels(trace)[at];
                assert!(
                    (got - want).abs() < 0.15,
                    "{trace:?} {kind:?} {f}: {got} {want}"
                );
            }
        }
    }
    for (a, b) in one.losses.iter().zip(&many.losses) {
        assert_eq!(a.element, b.element);
        assert!((a.p / b.p - 1.0).abs() < 5e-3, "{a:?} {b:?}");
    }
    assert_eq!(many.losses.len(), 2);
    assert!(many.currents[0].i.iter().all(|i| (i - 15.0).abs() < 1e-9));
    assert_eq!(many.currents[0].i.len(), many.run.times.len());
}

#[test]
fn bad_cases_are_errors() {
    let (c, ports, real) = half_bridge(false);
    let run = |ports, o: &EmissionOptions| {
        conducted_emission(&c, ports, o, &mut |_| Control::Continue).unwrap_err()
    };
    let o = EmissionOptions::new(10e-6);
    let invalid = |e| matches!(e, Error::InvalidParameter(_));
    // Too many harmonics up to 30 MHz.
    assert!(matches!(
        run(ports, &EmissionOptions::new(1.0 / 5.0)),
        Error::Unsupported(_)
    ));
    for period in [0.0, -1e-5, f64::NAN] {
        assert!(invalid(run(ports, &EmissionOptions::new(period))));
    }
    for f_max in [1e5, 1e8, f64::NAN] {
        assert!(invalid(run(ports, &EmissionOptions { f_max, ..o.clone() })));
    }
    let settle_periods = 0;
    assert!(invalid(run(
        ports,
        &EmissionOptions {
            settle_periods,
            ..o.clone()
        }
    )));
    let nowhere = MeasuringPorts {
        line_2: NodeId(99),
        ..ports
    };
    assert!(invalid(run(nowhere, &o)));
    // A stray inductance in place of something else than a 0 V source.
    for (element, l) in [("Vs", 1e-9), ("nothing", 1e-9), ("Lx", 0.0)] {
        let mut real = real.clone();
        real.stray = vec![StrayInductance {
            element: element.into(),
            l,
        }];
        let edges = EdgeModel::Real(Box::new(real));
        assert!(invalid(run(ports, &EmissionOptions { edges, ..o.clone() })));
    }
    // 51 periods of 10 kHz need more than 3 million steps; found before the run.
    for edges in [EdgeModel::Ideal, EdgeModel::Real(Box::new(real.clone()))] {
        let long = EmissionOptions {
            settle_periods: 50,
            edges,
            ..EmissionOptions::new(1e-4)
        };
        let e = run(ports, &long);
        assert!(
            matches!(&e, Error::InvalidParameter(m) if m.contains("fewer settling periods")),
            "{e}"
        );
    }
    let mut negative = real;
    negative.t_dead = -1e-9;
    let edges = EdgeModel::Real(Box::new(negative));
    assert!(invalid(run(ports, &EmissionOptions { edges, ..o.clone() })));
    let stopped = conducted_emission(&c, ports, &o, &mut |_| Control::Stop);
    assert_eq!(stopped.unwrap_err(), Error::Cancelled);
}

/// 12 MHz: the pause between two edges is 42 ns, too short for a quiet start of real devices.
#[test]
fn edges_without_a_pause_are_an_error() {
    let mut c = Circuit::new();
    let (p, n, sw) = (c.add_node("p"), c.add_node("n"), c.add_node("sw"));
    let ports = networks(&mut c, ArtificialNetwork::LINE_50_UH, p, n);
    let g = Pwm::new(12e6, 0.5);
    c.capacitor("Cx", p, n, 1e-6, 100.0)
        .switch("S1", p, sw, 1e-3, 1e9, g.clone())
        .switch("S2", sw, n, 1e-3, 1e9, g.complement())
        .capacitor("Cp", sw, GND, 1e-10, 0.0);
    let mut o = EmissionOptions::new(1.0 / 12e6);
    assert!(conducted_emission(&c, ports, &o, &mut |_| Control::Continue).is_ok());
    o.edges = EdgeModel::Real(Box::new(RealEdges {
        devices: vec![device("S1"), device("S2")],
        t_dead: 0.0,
        stray: Vec::new(),
        rel_tol: 1e-4,
    }));
    let e = conducted_emission(&c, ports, &o, &mut |_| Control::Continue).unwrap_err();
    assert!(
        matches!(&e, Error::InvalidParameter(m) if m.contains("no pause")),
        "{e}"
    );
}

/// Capacitors in series and ideal inductors in parallel have no unique DC state. The spectrum does
/// not need one, and the direct currents come from the integration.
#[test]
fn a_circuit_without_a_unique_dc_state() {
    let run = |parts: &dyn Fn(&mut Circuit, NodeId, NodeId, NodeId)| {
        let mut c = Circuit::new();
        let (p, n, sw) = (c.add_node("p"), c.add_node("n"), c.add_node("sw"));
        let ports = networks(&mut c, ArtificialNetwork::LINE_50_UH, p, n);
        let g = Pwm::new(100e3, 0.5);
        c.capacitor("Cx", p, n, 10e-6, 98.0)
            .switch("S1", p, sw, 0.01, 1e8, g.clone())
            .switch("S2", sw, n, 0.01, 1e8, g.complement())
            .capacitor("Cp", sw, GND, 200e-12, 0.0);
        parts(&mut c, p, n, sw);
        let mut x = EmissionExtras::default();
        x.currents = vec!["La".into()];
        conducted_emission_with(&c, ports, &EmissionOptions::new(10e-6), &x, &mut |_| {
            Control::Continue
        })
        .unwrap()
    };
    // Split DC link: as with a bleed resistor that makes the DC state unique.
    let split = |bleed: bool| {
        run(&|c, p, n, sw| {
            let m = c.add_node("m");
            c.capacitor("Ca", p, m, 1e-6, 49.0)
                .capacitor("Cb", m, n, 1e-6, 49.0);
            if bleed {
                c.resistor("Rm", m, n, 1e6);
            }
            let o = c.add_node("o");
            c.inductor("La", sw, o, 50e-6, 5.0)
                .resistor("Ro", o, n, 10.0);
        })
    };
    let (a, b) = (split(false), split(true));
    let parallel = run(&|c, _, n, sw| {
        let o = c.add_node("o");
        c.inductor("La", sw, o, 100e-6, 2.5)
            .inductor("Lb", sw, o, 100e-6, 2.5)
            .resistor("Ro", o, n, 10.0);
    });
    for t in [Trace::Line1, Trace::Differential] {
        let (a, b) = (a.run.disturbance.levels(t), b.run.disturbance.levels(t));
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() < 0.01 || a.max(*b) < 0.0, "{a} {b}");
        }
    }
    // Direct current of each inductor: half of 100 V·D/R_o, D = 0.5.
    let i = &parallel.currents[0].i;
    let mean = harmonics(&parallel.run.times, i, 1).unwrap().mean;
    assert!((mean / 2.5 - 1.0).abs() < 1e-3, "{mean}");
}

/// A pulsed load on the lines of the half bridge, 5 A with 10 kHz: the circuit repeats with 10 kHz, and
/// the lines between the multiples of 100 kHz come from the load alone, with ideal and with real
/// edges.
#[test]
fn a_pulsed_current_source_counts_with_real_edges() {
    let (mut c, ports, mut real) = half_bridge(false);
    let node = |name: &str| NodeId(c.nodes.iter().position(|n| n == name).unwrap() + 1);
    let (p1, n1) = (node("p1"), node("n1"));
    // Edges of 100 ns, for more periods than the calculation needs.
    let edges = (0..10).flat_map(|k| {
        let t = k as f64 * 100e-6;
        [(10e-6, 0.0), (10.1e-6, 5.0), (43e-6, 5.0), (43.1e-6, 0.0)].map(|(x, i)| (t + x, i))
    });
    let pulse = Waveform::Pwl {
        points: edges.collect(),
    };
    c.current_source("Ipulse", p1, n1, pulse);
    // The same circuit for both: without the inductance of the capacitors.
    real.stray.clear();
    let mut o = EmissionOptions::new(100e-6);
    o.f_max = 1e6;
    let ideal = conducted_emission(&c, ports, &o, &mut |_| Control::Continue).unwrap();
    o.edges = EdgeModel::Real(Box::new(real));
    let real = conducted_emission(&c, ports, &o, &mut |_| Control::Continue).unwrap();
    for f in [170e3, 250e3, 340e3] {
        let at = |r: &EmissionRun| {
            let k = r.disturbance.f.iter().position(|x| (x - f).abs() < 1.0);
            r.disturbance.differential[k.unwrap()]
        };
        let (a, b) = (at(&ideal), at(&real));
        println!("{f}: {a:.2} {b:.2}");
        assert!((a - b).abs() < 0.5, "{f}: {a} {b}");
    }
}
