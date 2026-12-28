//! Verification of the detailed transient with transformers and IGBTs (jouleon/jouleon#447): the
//! disturbance voltage of a phase-shifted full bridge with a transformer and of a half bridge with
//! IGBTs, and the losses of the IGBTs, against ngspice (`tests/ngspice/transformer_igbt_emission.py`).

use jouleon_core::circuit::detailed::{
    CapacitanceCurve, DetailedCircuit, DetailedOptions, DeviceStart, DiodeModel, GateDrive,
    GateSignal, IgbtModel, MosfetModel, Package, Recovery, WindowDevice, WindowDeviceKind,
    WindowIgbt,
};
use jouleon_core::circuit::{Circuit, Control, NodeId, Pwm, TransformerWinding, Waveform};
use jouleon_core::emc::{
    conducted_emission, conducted_emission_with, ArtificialNetwork, EdgeModel, EmissionDetail,
    EmissionExtras, EmissionOptions, MeasuringPorts, NetworkPort, RealEdges, StrayInductance,
    Trace,
};
use jouleon_core::Error;

const GND: NodeId = NodeId::GROUND;

fn dc(value: f64) -> Waveform {
    Waveform::Dc { value }
}

fn curve(c0: f64, c1: f64, v1: f64) -> CapacitanceCurve {
    CapacitanceCurve {
        points: vec![(0.0, c0), (v1, c1)],
    }
}

/// The 40 mΩ device of `tests/ngspice/double_pulse.py` (invented round values).
fn mosfet() -> MosfetModel {
    MosfetModel {
        v_th: 5.0,
        v_th_tc: 0.0,
        k: 6.0,
        alpha: 1.6,
        mobility_exp: 0.0,
        lambda: 0.003,
        dibl: 0.0,
        v_smooth: 0.2,
        v_gs_on: 15.0,
        r_ds_on_25: 0.040,
        r_ds_on_tc: 0.0,
        c_gs: 2e-9,
        c_gd: curve(0.4e-9, 0.02e-9, 60.0),
        c_ds: curve(1.5e-9, 0.15e-9, 100.0),
        r_g_int: 0.0,
        body: Some(diode(2.5, 0.02, 20e-9, 12e-9)),
    }
}

fn diode(v_f0: f64, r_f: f64, tau: f64, t_m: f64) -> DiodeModel {
    DiodeModel {
        v_f0,
        v_f0_tc: 0.0,
        r_f,
        r_f_tc: 0.0,
        v_smooth: 0.05,
        c_j: None,
        recovery: Some(Recovery { tau, t_m }),
    }
}

/// The IGBT of the script (invented round values).
fn igbt() -> IgbtModel {
    let mos = MosfetModel {
        v_th: 6.0,
        k: 1.2,
        alpha: 1.8,
        lambda: 0.001,
        r_ds_on_25: 0.030,
        c_gs: 3e-9,
        c_gd: curve(1.0e-9, 0.04e-9, 60.0),
        c_ds: curve(1.0e-9, 0.1e-9, 100.0),
        body: None,
        ..mosfet()
    };
    let mut m = IgbtModel::new(mos, 0.9, 0.25, 250e-9);
    m.diode = Some(diode(1.3, 0.02, 100e-9, 60e-9));
    m
}

fn package() -> Package {
    Package {
        l_d: 3e-9,
        l_s: 5e-9,
        l_g: 4e-9,
        kelvin_source: true,
    }
}

fn drive(v_off: f64, r_g: f64) -> GateDrive {
    GateDrive {
        v_on: 15.0,
        v_off,
        r_g_on: r_g,
        r_g_off: r_g,
        t_edge: 5e-9,
    }
}

/// Supply of 400 V, 5 µH networks, two capacitors with ESR and ESL and 4.7 nF from each line to the
/// reference. Returns the nodes of the DC link.
fn input_side(c: &mut Circuit) -> (NodeId, NodeId, MeasuringPorts, Vec<StrayInductance>) {
    let names = ["q", "p0", "n0", "p1", "n1", "x1", "x2", "y1", "y2"];
    let [q, p0, n0, p1, n1, x1, x2, y1, y2] = names.map(|n| c.add_node(n));
    c.voltage_source("Vs", q, n0, dc(400.0))
        .resistor("Rs", q, p0, 1.0);
    let mut add = |name: &str, supply, equipment| {
        let port = NetworkPort {
            supply,
            equipment,
            reference: GND,
        };
        ArtificialNetwork::LINE_5_UH.add_to(c, name, port).unwrap()
    };
    let ports = MeasuringPorts {
        line_1: add("AN1", p0, p1),
        line_2: add("AN2", n0, n1),
        reference: GND,
    };
    c.capacitor("Cx", p1, x1, 10e-6, 396.0)
        .resistor("Rx", x1, x2, 5e-3)
        .voltage_source("Lx", x2, n1, dc(0.0))
        .capacitor("Cd", p1, y1, 1e-6, 396.0)
        .resistor("Rd", y1, y2, 20e-3)
        .voltage_source("Ld", y2, n1, dc(0.0))
        .capacitor("Cyp", p1, GND, 4.7e-9, 198.0)
        .capacitor("Cyn", n1, GND, 4.7e-9, -198.0);
    let stray = |element: &str, l| StrayInductance {
        element: element.into(),
        l,
    };
    (p1, n1, ports, vec![stray("Lx", 20e-9), stray("Ld", 10e-9)])
}

/// Compares the spectra with `want`, every trace whose level is at most `range` dB below the
/// strongest one of the harmonic.
fn compare(d: &EmissionDetail, want: &[(usize, [f64; 4])], traces: &[usize], range: f64) {
    let s = &d.run.disturbance;
    let all = [
        Trace::Line1,
        Trace::Line2,
        Trace::Common,
        Trace::Differential,
    ];
    for (k, want) in want {
        let f = *k as f64 * s.f_0;
        let at = s.f.iter().position(|x| (x - f).abs() < 1.0).unwrap();
        let top = want.iter().fold(f64::MIN, |a, b| a.max(*b));
        for &j in traces.iter().filter(|j| want[**j] >= top - range) {
            let got = s.levels(all[j])[at];
            assert!(
                (got - want[j]).abs() < 0.15,
                "{:?} k = {k}: {got} instead of {}",
                all[j],
                want[j]
            );
        }
    }
}

/// 100 kHz, power intervals of 0.3 periods in each direction, 10:5 turns with 3 µH and 0.5 µH of
/// leakage, 40 pF between the windings at each end, rectifier and 8 Ω at the reference.
fn full_bridge() -> (Circuit, MeasuringPorts, RealEdges) {
    let mut c = Circuit::new();
    let (p1, n1, ports, stray) = input_side(&mut c);
    let [a, b, e, f, o, sn, r] = ["a", "b", "e", "f", "o", "sn", "r"].map(|n| c.add_node(n));
    let gate = |phase: f64| {
        let mut g = Pwm::new(100e3, 0.5);
        g.t_dead = 200e-9;
        g.phase = phase;
        g
    };
    let (g1, g3) = (gate(0.85), gate(0.15));
    for (name, d, s, g) in [
        ("Q1", p1, a, g1.clone()),
        ("Q2", a, n1, g1.complement()),
        ("Q3", p1, b, g3.clone()),
        ("Q4", b, n1, g3.complement()),
    ] {
        c.mosfet(name, d, s, 0.04, 1e8, g, 0.02, 2.5);
    }
    let windings = [
        TransformerWinding::new(a, b, 10.0, 0.1, 3e-6),
        TransformerWinding::new(e, f, 5.0, 0.03, 0.5e-6),
    ];
    c.transformer("T", 300e-6, &windings, None)
        .capacitor("Cw1", a, e, 40e-12, 100.0)
        .capacitor("Cw2", b, f, 40e-12, -198.0)
        .resistor("Rsn", o, sn, 47.0)
        .capacitor("Csn", sn, GND, 470e-12, 190.0)
        .inductor("Lo", o, r, 30e-6, 14.0)
        .resistor("Ro", r, GND, 8.0);
    let mut devices: Vec<WindowDevice> = ["Q1", "Q2", "Q3", "Q4"]
        .iter()
        .map(|q| WindowDevice {
            element: q.to_string(),
            t_j: 25.0,
            kind: WindowDeviceKind::Mosfet {
                body: Some(format!("{q}.body")),
                model: Box::new(mosfet()),
                package: package(),
                drive: drive(-4.0, 12.0),
            },
        })
        .collect();
    for (name, an, ca) in [("D5", e, o), ("D6", f, o), ("D7", GND, e), ("D8", GND, f)] {
        c.diode(name, an, ca, 0.03, 1e7, 1.2);
        devices.push(WindowDevice {
            element: name.into(),
            t_j: 25.0,
            kind: WindowDeviceKind::Diode(DiodeModel {
                c_j: Some(curve(400e-12, 80e-12, 100.0)),
                ..diode(1.2, 0.03, 15e-9, 10e-9)
            }),
        });
    }
    let real = RealEdges {
        devices,
        t_dead: 0.0,
        stray,
        rel_tol: 1e-4,
    };
    (c, ports, real)
}

/// Levels of the script with TMAX = 0.1 ns: harmonic of 100 kHz, then line 1, line 2, common mode
/// and differential mode in dBµV.
#[rustfmt::skip]
const BRIDGE: [(usize, [f64; 4]); 21] = [
    (2, [98.41, 98.85, 81.51, 98.55]),
    (3, [92.16, 92.15, 92.16, 27.00]),
    (4, [81.13, 84.68, 82.69, 74.15]),
    (5, [69.87, 69.63, 69.75, 32.62]),
    (8, [91.74, 101.26, 96.72, 94.37]),
    (9, [100.79, 100.80, 100.80, 39.00]),
    (11, [102.33, 102.32, 102.32, 42.14]),
    (20, [89.58, 91.65, 90.61, 75.39]),
    (21, [92.90, 92.91, 92.90, 29.13]),
    (50, [91.08, 69.53, 84.87, 85.30]),
    (51, [88.48, 88.42, 88.45, 40.74]),
    (100, [86.56, 81.89, 73.35, 84.51]),
    (101, [79.39, 79.06, 79.23, 45.07]),
    (150, [85.39, 84.68, 60.35, 85.04]),
    (151, [60.17, 56.34, 58.41, 46.18]),
    (200, [83.74, 83.92, 53.66, 83.83]),
    (201, [70.52, 70.84, 70.68, 38.76]),
    (250, [81.42, 81.41, 44.56, 81.42]),
    (251, [72.69, 72.26, 72.47, 42.87]),
    (299, [62.77, 64.19, 63.19, 52.40]),
    (300, [86.37, 86.29, 47.61, 86.33]),
];

#[test]
fn full_bridge_with_transformer_matches_ngspice() {
    let (c, ports, real) = full_bridge();
    let mut o = EmissionOptions::new(10e-6);
    o.edges = EdgeModel::Real(Box::new(real));
    let mut x = EmissionExtras::default();
    x.currents = vec!["T".into(), "T.2".into(), "Lo".into()];
    let d = conducted_emission_with(&c, ports, &o, &x, &mut |_| Control::Continue).unwrap();
    // The bridge is symmetrical: the odd harmonics are common mode, and what is left of their
    // differential mode is the small direct part of the magnetizing current, which settles over
    // hundreds of periods.
    compare(&d, &BRIDGE, &[2, 3], 10.0);
    // Winding currents and ampere-turns: 10·i_1 + 5·i_2 = 10·i_m, |i_m| ≤ 400 V·0.5·T/(2·L_m).
    let [i_1, i_2] = [0, 1].map(|k| &d.currents[k].i);
    assert_eq!(i_1.len(), d.run.times.len());
    for (i_1, i_2) in i_1.iter().zip(i_2) {
        assert!((i_1 + 0.5 * i_2).abs() < 400.0 * 5e-6 / (2.0 * 300e-6) * 1.05);
    }
    let i_o = d.currents[2].i.iter().fold(f64::MIN, |a, b| a.max(*b));
    assert!((14.0..18.0).contains(&i_o), "{i_o}");
    assert_eq!(d.losses.len(), 8);
    // An element that a real device replaces has no current.
    x.currents = vec!["Q1".into()];
    let e = conducted_emission_with(&c, ports, &o, &x, &mut |_| Control::Continue).unwrap_err();
    assert!(matches!(e, Error::InvalidParameter(_)), "{e}");
}

/// 50 kHz, 400 V, 15 A.
fn half_bridge() -> (
    Circuit,
    MeasuringPorts,
    Vec<StrayInductance>,
    Vec<WindowIgbt>,
) {
    let mut c = Circuit::new();
    let (p1, n1, ports, stray) = input_side(&mut c);
    let sw = c.add_node("sw");
    let mut g = Pwm::new(50e3, 0.5);
    g.t_dead = 200e-9;
    c.igbt("Q1", p1, sw, 0.9, 0.03, 1e8, g.clone(), 1.3, 0.02)
        .igbt("Q2", sw, n1, 0.9, 0.03, 1e8, g.complement(), 1.3, 0.02)
        .capacitor("Cpar", sw, GND, 100e-12, -198.0)
        .current_source("Iload", sw, n1, dc(15.0));
    let igbts = ["Q1", "Q2"]
        .iter()
        .map(|q| {
            let mut w = WindowIgbt::new(q, igbt(), drive(-8.0, 17.0), 25.0);
            w.package = package();
            w
        })
        .collect();
    (c, ports, stray, igbts)
}

/// The same for the IGBTs, harmonics of 50 kHz.
#[rustfmt::skip]
const IGBT: [(usize, [f64; 4]); 13] = [
    (8, [82.56, 82.33, 82.44, 56.13]),
    (9, [92.90, 92.27, 92.42, 78.56]),
    (11, [95.65, 93.86, 94.55, 83.03]),
    (20, [101.20, 100.04, 100.36, 88.90]),
    (21, [97.64, 100.39, 98.41, 91.58]),
    (51, [86.20, 87.77, 87.00, 68.22]),
    (101, [79.28, 83.18, 77.08, 79.79]),
    (151, [76.31, 82.87, 79.40, 74.93]),
    (201, [81.90, 75.15, 70.53, 79.17]),
    (301, [78.27, 67.26, 69.38, 74.40]),
    (401, [66.21, 65.02, 64.56, 59.15]),
    (499, [70.18, 74.45, 60.96, 72.53]),
    (599, [76.31, 75.95, 50.51, 76.12]),
];

#[test]
fn half_bridge_with_igbts_matches_ngspice() {
    let (c, ports, stray, igbts) = half_bridge();
    let mut o = EmissionOptions::new(20e-6);
    o.edges = EdgeModel::Real(Box::new(RealEdges {
        devices: Vec::new(),
        t_dead: 0.0,
        stray,
        rel_tol: 1e-4,
    }));
    // Without the models it is refused.
    let e = conducted_emission(&c, ports, &o, &mut |_| Control::Continue).unwrap_err();
    assert!(matches!(e, Error::Unsupported(_)), "{e}");
    // A model without a diode cannot replace the drawn one.
    let mut x = EmissionExtras::default();
    x.igbts = igbts.clone();
    x.igbts[1].model.diode = None;
    let e = conducted_emission_with(&c, ports, &o, &x, &mut |_| Control::Continue).unwrap_err();
    assert!(e.to_string().contains("Q2 has no diode"), "{e}");
    x.igbts = igbts;
    let d = conducted_emission_with(&c, ports, &o, &x, &mut |_| Control::Continue).unwrap();
    compare(&d, &IGBT, &[0, 1, 2, 3], f64::INFINITY);
    // Heat in the chips over the period from the script: channel, tail and diode.
    for (loss, want) in d.losses.iter().zip([63.905, 17.044]) {
        assert!((loss.p / want - 1.0).abs() < 3e-3, "{loss:?} {want}");
    }
}

/// In saturation the IGBT is V_CE0 + r_CE·I at the gate voltage of the data sheet, and the tail does
/// not change the static current. Bad models are errors.
#[test]
fn static_characteristic_of_the_igbt() {
    let mut m = igbt();
    m.v_ce0_tc = -1e-3;
    m.mos.r_ds_on_tc = 0.004;
    // 125 °C: V_CE0 = 0.8 V, r_CE = 42 mΩ. By hand: I_sat = 1.2·9^1.8 = 62.65 A,
    // V_sat = 2·I_sat·r_CE = 5.263 V, x = 0.5/5.263: I = I_sat·x·(2 − x)·1.0005 = 11.346 A.
    let i = m.collector_current(15.0, 1.3, 125.0).unwrap();
    let k = m.mos.channel_current(15.0, 0.5, 125.0).unwrap();
    assert!((i / k - 1.0).abs() < 1e-3, "{i} {k}");
    assert!((k / 11.346 - 1.0).abs() < 1e-3, "{k}");
    // Blocking in both directions.
    assert!(m.collector_current(-8.0, 600.0, 125.0).unwrap() < 1e-9);
    assert!(m.collector_current(15.0, -600.0, 125.0).unwrap().abs() < 1e-4);
    for f in [1.0, -0.1, f64::NAN] {
        let bad = IgbtModel::new(m.mos.clone(), 0.9, f, 1e-7);
        assert!(bad.validate().is_err());
    }
    assert!(IgbtModel::new(m.mos.clone(), 0.9, 0.2, 0.0)
        .validate()
        .is_err());
    assert!(IgbtModel::new(mosfet(), 0.9, 0.2, 1e-7).validate().is_err());
}

/// Tail in a clamped inductive turn-off of 40 A at 600 V. When the channel is off, i = Q/τ decays with
/// e^(−t/τ). The tail adds V·κ·I·τ to the turn-off energy and takes κ times the energy of the
/// falling current away: 1.2 mJ less a part of 0.2·E_off(κ = 0).
#[test]
fn tail_energy_and_decay_in_closed_form() {
    let (v, i_0, kappa) = (600.0, 40.0, 0.2);
    let run = |kappa: f64| {
        let mut m = igbt();
        m.tail_fraction = kappa;
        m.diode = None;
        let mut c = Circuit::new();
        let (p, sw) = (c.add_node("p"), c.add_node("sw"));
        c.voltage_source("V", p, GND, dc(v))
            .current_source("I", p, sw, dc(i_0));
        let mut c = DetailedCircuit::new(c);
        let signal = GateSignal {
            start_on: true,
            edges: vec![(1e-6, false)],
        };
        let start = |v_ds, i_d| DeviceStart {
            v_ds,
            i_d,
            i_body: 0.0,
        };
        c.igbt(
            "Q",
            sw,
            GND,
            &m,
            &Package::default(),
            &drive(-8.0, 10.0),
            &signal,
            25.0,
            start(2.1, i_0),
        )
        .unwrap();
        let mut d = diode(0.8, 0.01, 0.0, 0.0);
        d.c_j = Some(CapacitanceCurve::constant(100e-12));
        d.recovery = None;
        c.diode("D", sw, p, &d, 25.0, start(v - 2.1, 0.0)).unwrap();
        let mut o = DetailedOptions::new(0.0, 6e-6);
        (o.rel_tol, o.h_max) = (1e-5, 5e-9);
        let r = c.run(&o).unwrap();
        let i = &r.device("Q").unwrap().i_channel;
        let at = |t: f64| {
            let k = r.times.partition_point(|x| *x <= t);
            let w = (t - r.times[k - 1]) / (r.times[k] - r.times[k - 1]);
            i[k - 1] * (1.0 - w) + i[k] * w
        };
        let heat = r.heat_between("Q", 0.95e-6, 6e-6).unwrap();
        (heat, at(2.25e-6) / at(2.0e-6))
    };
    let (e_0, _) = run(0.0);
    let (e, ratio) = run(kappa);
    assert!((ratio / (-1.0f64).exp() - 1.0).abs() < 1e-3, "{ratio}");
    let tail = v * kappa * i_0 * 250e-9;
    assert!(e - e_0 < tail && e - e_0 > tail - kappa * e_0, "{e} {e_0}");
}
