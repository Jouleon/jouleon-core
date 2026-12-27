//! Disturbance voltage behind an EMC filter for both modes, down to −35 dBµV, against the exact
//! periodic steady state of the piecewise linear circuit (`tests/oracle/filter_spectrum.py`:
//! matrix exponentials, Fourier integrals in closed form).

use jouleon_core::circuit::{Circuit, Control, NodeId, Pwm, Waveform};
use jouleon_core::emc::{
    conducted_emission, ArtificialNetwork, CommonModeChoke, EmissionOptions, MeasuringPorts,
    NetworkPort, PermeabilityPoint,
};

const GND: NodeId = NodeId::GROUND;

/// Harmonic of 100 kHz, levels of line 1, line 2, common and differential mode in dBµV.
#[rustfmt::skip]
const WANT: [(usize, [f64; 4]); 16] = [
    (2, [59.42, 59.33, 40.88, 59.31]),
    (3, [51.20, 50.57, 41.93, 50.31]),
    (5, [34.02, 26.41, 29.52, 27.68]),
    (7, [10.33, 7.07, 8.85, -5.78]),
    (10, [42.06, 41.69, 41.87, 8.79]),
    (20, [48.60, 48.59, 48.60, -13.13]),
    (30, [40.58, 40.58, 40.58, -36.61]),
    (45, [51.59, 51.59, 51.59, -39.38]),
    (50, [53.31, 53.31, 53.31, -41.92]),
    (81, [57.39, 57.39, 57.39, -66.46]),
    (100, [-3.66, -3.66, -3.66, -95.19]),
    (103, [37.84, 37.84, 37.84, -79.26]),
    (161, [38.39, 38.39, 38.39, -70.17]),
    (199, [43.32, 43.32, 43.32, -66.94]),
    (250, [44.34, 44.34, 44.34, -65.81]),
    (300, [-1.86, -1.86, -1.86, -77.81]),
];

/// Tolerance 0.1 dB: the network of the choke follows the permeability curve within 0.4 %
/// (0.03 dB, more next to a resonance). Below −35 dBµV the exact solution itself loses digits.
#[test]
fn levels_behind_a_filter_match_the_exact_solution() {
    compare(false);
}

/// MOSFETs with body diodes and a dead time next to the same start currents, 7.5 A in the inductors
/// and none in the choke in series with them: they would have to jump at the start.
#[test]
fn start_currents_that_do_not_fit_together() {
    compare(true);
}

fn compare(dead_time: bool) {
    let mut c = Circuit::new();
    let names = [
        "q", "p0", "n0", "p1", "n1", "x1", "a1", "a2", "k1", "k2", "y1", "y2", "d1", "sw",
    ];
    let [q, p0, n0, p1, n1, x1, a1, a2, k1, k2, y1, y2, d1, sw] = names.map(|n| c.add_node(n));
    let dc = |value| Waveform::Dc { value };
    c.voltage_source("Vs", q, n0, dc(400.0))
        .resistor("Rs", q, p0, 1.0);
    let mut add = |name: &str, supply, equipment| {
        let port = NetworkPort {
            supply,
            equipment,
            reference: GND,
        };
        ArtificialNetwork::LINE_5_UH
            .add_to(&mut c, name, port)
            .unwrap()
    };
    let ports = MeasuringPorts {
        line_1: add("AN1", p0, p1),
        line_2: add("AN2", n0, n1),
        reference: GND,
    };
    c.capacitor("Cx", p1, x1, 1e-6, 390.0)
        .resistor("Rx", x1, n1, 10e-3);
    for (k, a, b, i) in [(1, p1, a1, 7.5), (2, n1, a2, -7.5)] {
        c.inductor(&format!("Ld{k}"), a, b, 10e-6, i)
            .capacitor(&format!("Cp{k}"), a, b, 20e-12, 0.0)
            .resistor(&format!("Rp{k}"), a, b, 7e3);
    }
    let mut choke = CommonModeChoke::from_data_sheet(2.2e-3, 22e-6, 5e-3).unwrap();
    choke.c_par = 20e-12;
    // µ = 5000/(1 + jf/1 MHz), 20 points per decade from 10 kHz to 100 MHz.
    choke.permeability = (0..=80)
        .map(|k| {
            let f = 1e4 * 10f64.powf(k as f64 / 20.0);
            let x = f / 1e6;
            PermeabilityPoint {
                f,
                mu_re: 5000.0 / (1.0 + x * x),
                mu_im: 5000.0 * x / (1.0 + x * x),
            }
        })
        .collect();
    let network = choke.network().unwrap();
    choke
        .add_to(&mut c, "Lcm", [(a1, k1), (a2, k2)], &network)
        .unwrap();
    let mut g = Pwm::new(100e3, 0.43);
    c.capacitor("Cy1", k1, y1, 15e-9, 195.0)
        .resistor("Ry1", y1, GND, 50e-3)
        .capacitor("Cy2", k2, y2, 15e-9, -195.0)
        .resistor("Ry2", y2, GND, 50e-3)
        .capacitor("Cdc", k1, d1, 10e-6, 390.0)
        .resistor("Rdc", d1, k2, 5e-3)
        .capacitor("Ccase", sw, GND, 100e-12, -195.0)
        .current_source("I", sw, k2, dc(15.0));
    if dead_time {
        g.t_dead = 200e-9;
        c.mosfet("S1", k1, sw, 0.04, 1e8, g.clone(), 0.02, 2.5)
            .mosfet("S2", sw, k2, 0.04, 1e8, g.complement(), 0.02, 2.5);
    } else {
        c.switch("S1", k1, sw, 0.04, 1e8, g.clone()).switch(
            "S2",
            sw,
            k2,
            0.04,
            1e8,
            g.complement(),
        );
    }
    let run = conducted_emission(&c, ports, &EmissionOptions::new(10e-6), &mut |_| {
        Control::Continue
    })
    .unwrap();
    if dead_time {
        assert!(run.repeat_change < 0.1, "{}", run.repeat_change);
        return;
    }
    let s = &run.disturbance;
    for (k, want) in WANT {
        let at = s.f.iter().position(|f| (f - k as f64 * 1e5).abs() < 1.0);
        let i = at.unwrap();
        let got = [s.line_1[i], s.line_2[i], s.common[i], s.differential[i]];
        for (got, want) in got.iter().zip(want) {
            assert!(
                want < -35.0 || (got - want).abs() < 0.1,
                "k = {k}: {got} dBµV instead of {want}"
            );
        }
    }
}
