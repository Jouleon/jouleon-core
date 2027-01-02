//! Junction temperature over time of a switched circuit (jouleon/jouleon#421), against closed forms and
//! a pulse-by-pulse calculation written here that uses neither the circuit solver nor the thermal
//! network of the crate.

use std::f64::consts::PI;

use jouleon_core::circuit::electro_thermal::{apply_junction_temperatures, CircuitThermal};
use jouleon_core::circuit::losses::{circuit_losses, DeviceSpec, SwitchModel};
use jouleon_core::circuit::operating_points::OperatingPointLosses;
use jouleon_core::circuit::thermal_run::{
    heating_curve, heating_times, periodic_junction_temperature, switching_transient_thermal,
    ThermalRun, ThermalRunOptions, ThermalStart, ThermalTrace,
};
use jouleon_core::circuit::{Circuit, Control, NodeId, Pwm, SwitchingOptions, Waveform};
use jouleon_core::coupling::FixedPointOptions;
use jouleon_core::losses::{DiodeParams, EnergyScaling, IgbtParams, MosfetParams};
use jouleon_core::mission::{simulate_mission, Interpolation, LoadProfile, MissionOptions};
use jouleon_core::thermal::{
    Foster, FosterElement, ThermalNetwork, ThermalScheme, ThermalTransient,
};
use jouleon_core::{Error, Result};

const GND: NodeId = NodeId::GROUND;
const T_A: f64 = 40.0;

fn diode(v_f0: f64, r_f: f64, r_f_tc: f64, e_rec: f64) -> DiodeParams {
    DiodeParams {
        t_j_ref: 25.0,
        v_f0_ref: v_f0,
        v_f0_tc: 0.0,
        r_f_ref: r_f,
        r_f_tc,
        e_rec_ref: e_rec,
        recovery: None,
        e_scaling: EnergyScaling {
            k_i: 0.6,
            ..EnergyScaling::linear(100.0, 600.0, 25.0)
        },
    }
}

fn device(
    name: &str,
    switch: Option<(&str, SwitchModel)>,
    diode: Option<(&str, DiodeParams)>,
) -> DeviceSpec {
    DeviceSpec {
        name: name.into(),
        switch: switch.map(|(n, m)| (n.into(), m)),
        diode: diode.map(|(n, m)| (n.into(), m)),
        v_commutation: None,
        c_oss: 0.0,
    }
}

/// Every device on its own path with the impedance `z` to ambient, as Cauer ladders.
fn own_paths(z: &Foster, devices: usize) -> CircuitThermal {
    let ladder = z.to_cauer().unwrap().elements;
    let n = ladder.len();
    let mut network = ThermalNetwork::new(devices * n);
    for d in 0..devices {
        for (k, e) in ladder.iter().enumerate() {
            let next = (k + 1 < n).then_some(d * n + k + 1);
            network.add_resistance(Some(d * n + k), next, e.r).unwrap();
            network.add_capacitance(d * n + k, e.c).unwrap();
        }
    }
    CircuitThermal {
        network,
        device_nodes: (0..devices).map(|d| d * n).collect(),
        t_ambient: T_A,
        options: FixedPointOptions::default(),
    }
}

fn two_stages() -> Foster {
    Foster::new(vec![
        FosterElement { r: 0.08, tau: 4e-3 },
        FosterElement { r: 0.17, tau: 0.06 },
    ])
    .unwrap()
}

/// A current source into a diode: it conducts all the time.
fn conducting_diode(i: f64) -> Circuit {
    let mut c = Circuit::new();
    let a = c.add_node("a");
    c.current_source("I1", GND, a, Waveform::Dc { value: i });
    c.diode("D1", a, GND, 1e-3, 1e8, 0.5);
    c
}

fn run(
    c: &Circuit,
    devices: &[DeviceSpec],
    th: &CircuitThermal,
    interval: f64,
    opts: &SwitchingOptions,
    average_from: f64,
) -> Result<ThermalRun> {
    let options = ThermalRunOptions {
        update_interval: interval,
        start: ThermalStart::Ambient,
        average_from,
        record_nodes: vec![0],
    };
    switching_transient_thermal(c, devices, th, &options, opts, None, None, &mut |_| {
        Control::Continue
    })
}

/// A constant loss P heats the junction by P·Z_th(t).
#[test]
fn constant_loss_follows_the_step_response() {
    let (i, z) = (50.0, two_stages());
    let c = conducting_diode(i);
    let devices = [device("D1", None, Some(("D1", diode(0.8, 4e-3, 0.0, 0.0))))];
    let th = own_paths(&z, 1);
    let r = run(
        &c,
        &devices,
        &th,
        1e-3,
        &SwitchingOptions::new(0.2, 1e-3),
        0.1,
    )
    .unwrap();
    let p = 0.8 * i + 4e-3 * i * i;
    let d = &r.thermal.devices[0];
    for (t, t_j) in r.thermal.times.iter().zip(&d.t_j) {
        let want = T_A + p * z.z_th(*t);
        assert!((t_j - want).abs() < 1e-8, "{t}: {t_j} != {want}");
    }
    assert!(d.loss.iter().all(|x| (x - p).abs() < 1e-8));
    assert!((r.losses.devices[0].losses.conduction - p).abs() < 1e-9);
    assert!((r.element_losses[0].conduction - p).abs() < 1e-9);
    assert_eq!((d.t_j_min, d.t_j_max), (T_A, *d.t_j.last().unwrap()));
    // Node 0 is the junction itself.
    assert_eq!(
        (r.thermal.nodes[0].node, &r.thermal.nodes[0].t),
        (0, &d.t_j)
    );
    // Over a window that starts between two points: ∫Z_th dt in closed form.
    let (t_a, t_b) = (0.0504, 0.0716);
    let area = |t: f64| -> f64 {
        let e = &z.elements;
        e.iter()
            .map(|e| e.r * (t - e.tau * (1.0 - (-t / e.tau).exp())))
            .sum()
    };
    let w = r.thermal.over(0, t_a, t_b).unwrap();
    let mean = T_A + p * (area(t_b) - area(t_a)) / (t_b - t_a);
    assert!((w.mean - mean).abs() < 1e-3, "{} != {mean}", w.mean);
    assert!((w.min - (T_A + p * z.z_th(t_a))).abs() < 1e-3);
    assert!((w.max - (T_A + p * z.z_th(t_b))).abs() < 1e-3);
    for (k, a, b) in [(1, t_a, t_b), (0, t_b, t_a), (0, -1.0, t_a), (0, t_a, 1.0)] {
        assert!(r.thermal.over(k, a, b).is_err());
    }
}

/// r_F(T) = r·(1 + α(T − 25)) with one heat capacity: C·dT/dt = V₀I + r(T)·I² − (T − T_a)/R is linear,
/// T = T_∞ + (T_a − T_∞)·e^(−λt), λ = 1/(RC) − rαI²/C. The updates are first order in their interval.
#[test]
fn feedback_of_the_junction_temperature() {
    let (i, r_f, alpha) = (100.0, 5e-3, 8e-3);
    let (r_th, tau) = (1.2, 0.05);
    let cap = tau / r_th;
    let c = conducting_diode(i);
    let devices = [device(
        "D1",
        None,
        Some(("D1", diode(0.7, r_f, alpha, 0.0))),
    )];
    let th = own_paths(
        &Foster::new(vec![FosterElement { r: r_th, tau }]).unwrap(),
        1,
    );
    let slope = r_f * alpha * i * i;
    let lambda = (1.0 / r_th - slope) / cap;
    let p0 = 0.7 * i + r_f * i * i - slope * 25.0;
    let t_inf = (p0 + T_A / r_th) / (1.0 / r_th - slope);
    let exact = |t: f64| t_inf + (T_A - t_inf) * (-lambda * t).exp();
    let error = |interval: f64| {
        let opts = SwitchingOptions::new(0.05, 1e-3);
        let r = run(&c, &devices, &th, interval, &opts, 0.0).unwrap();
        let d = &r.thermal.devices[0];
        let e = r.thermal.times.iter().zip(&d.t_j);
        // The element itself has the voltage of the hot diode.
        let v = r.waveforms.element_voltage(&c, 1);
        let last = v.len() - 1;
        let want = 0.7 + r_f * (1.0 + alpha * (exact(0.05) - 25.0)) * i;
        assert!(
            (v[last] - want).abs() < 0.03 * interval / 1e-3,
            "{}",
            v[last]
        );
        e.map(|(t, x)| (x - exact(*t)).abs()).fold(0.0, f64::max)
    };
    let (coarse, fine) = (error(1e-3), error(2.5e-4));
    // T rises by more than 100 K here.
    assert!(exact(0.05) - T_A > 100.0 && coarse < 2.0, "{coarse}");
    assert!((coarse / fine - 4.0).abs() < 0.3, "{coarse} {fine}");
}

/// Phase leg of a B6 inverter at V_DC with sine PWM and a sinusoidal load current.
struct Leg {
    v_dc: f64,
    i_peak: f64,
    phi: f64,
    m: f64,
    f_out: f64,
    f_sw: f64,
}

const LEG: Leg = Leg {
    v_dc: 600.0,
    i_peak: 120.0,
    phi: 0.5,
    m: 0.85,
    f_out: 50.0,
    f_sw: 4e3,
};

fn leg_igbt() -> IgbtParams {
    IgbtParams {
        t_j_ref: 25.0,
        v_ce0_ref: 0.9,
        v_ce0_tc: 0.0,
        r_ce_ref: 9e-3,
        r_ce_tc: 0.0,
        e_on_ref: 9e-3,
        e_off_ref: 7e-3,
        e_scaling: EnergyScaling::linear(100.0, 600.0, 25.0),
    }
}

fn leg_diode() -> DiodeParams {
    diode(1.0, 6e-3, 0.0, 5e-3)
}

impl Leg {
    fn omega(&self) -> f64 {
        2.0 * PI * self.f_out
    }

    fn circuit(&self) -> (Circuit, Vec<DeviceSpec>) {
        let mut c = Circuit::new();
        let (dc, out) = (c.add_node("dc"), c.add_node("out"));
        c.voltage_source("Vdc", dc, GND, Waveform::Dc { value: self.v_dc });
        let load = Waveform::Sine {
            offset: 0.0,
            amplitude: self.i_peak,
            f: self.f_out,
            phase: -self.phi,
        };
        c.current_source("Iload", out, GND, load);
        let gate = Pwm::sine(self.f_sw, self.m, self.f_out, 0.0);
        c.igbt("T1", dc, out, 0.9, 9e-3, 1e8, gate.clone(), 1.0, 6e-3);
        c.igbt("T2", out, GND, 0.9, 9e-3, 1e8, gate.complement(), 1.0, 6e-3);
        let igbt = |n| device(n, Some((n, SwitchModel::Igbt(leg_igbt()))), None);
        let diode = |n| device(n, None, Some((n, leg_diode())));
        let mut devices = vec![igbt("T1"), diode("T1.diode"), igbt("T2"), diode("T2.diode")];
        // The energies at the DC-link voltage, without the drop of the other device.
        for d in &mut devices {
            d.v_commutation = Some(self.v_dc);
        }
        (c, devices)
    }

    /// Pulse-by-pulse calculation of the four junctions (T1, D1, T2, D2) with the impedance `z`: returns
    /// (t, T_j before the edge, T_j after it) at the falling edge of every carrier period. `periodic`
    /// starts in the state that repeats after 1/f_out, else at ambient.
    fn reference(&self, z: &Foster, periodic: bool) -> Vec<(f64, [f64; 4], [f64; 4])> {
        let n = z.elements.len();
        let mut theta = vec![vec![0.0; n]; 4];
        if periodic {
            // θ(T) = θ(0)·e^(−T/τ) + c, from a pass that starts at 0.
            self.pass(z, &mut theta);
            for th in &mut theta {
                for (x, e) in th.iter_mut().zip(&z.elements) {
                    *x /= -(-1.0 / (self.f_out * e.tau)).exp_m1();
                }
            }
        }
        self.pass(z, &mut theta)
    }

    fn pass(&self, z: &Foster, theta: &mut [Vec<f64>]) -> Vec<(f64, [f64; 4], [f64; 4])> {
        let i = |t: f64| self.i_peak * (self.omega() * t - self.phi).sin();
        let hot = |theta: &[Vec<f64>]| {
            let mut t = [0.0; 4];
            for (t, th) in t.iter_mut().zip(theta) {
                *t = T_A + th.iter().sum::<f64>();
            }
            t
        };
        let pulse = |theta: &mut [Vec<f64>], k: usize, e: f64| {
            for (x, el) in theta[k].iter_mut().zip(&z.elements) {
                *x += e * el.r / el.tau;
            }
        };
        // Energies at the edge where the current changes over (current from the leg > 0: T1 and D2).
        let edge = |theta: &mut [Vec<f64>], t: f64, to_high: bool| {
            let i = i(t);
            let (igbt, diode) = if i > 0.0 { (0, 3) } else { (2, 1) };
            let x = i.abs() / 100.0;
            if to_high == (i > 0.0) {
                pulse(theta, igbt, 9e-3 * x);
                pulse(theta, diode, 5e-3 * x.powf(0.6));
            } else {
                pulse(theta, igbt, 7e-3 * x);
            }
        };
        // Conduction with the exact sine in N parts, each with the exact step of the Foster elements.
        let conduct = |theta: &mut [Vec<f64>], a: f64, b: f64, high: bool| {
            const N: usize = 60;
            let h = (b - a) / N as f64;
            for q in 0..N {
                let i = i(a + (q as f64 + 0.5) * h);
                let x = i.abs();
                let mut p = [0.0; 4];
                match (high, i > 0.0) {
                    (true, true) => p[0] = 0.9 * x + 9e-3 * x * x,
                    (true, false) => p[1] = x + 6e-3 * x * x,
                    (false, false) => p[2] = 0.9 * x + 9e-3 * x * x,
                    (false, true) => p[3] = x + 6e-3 * x * x,
                }
                for (th, p) in theta.iter_mut().zip(p) {
                    for (x, e) in th.iter_mut().zip(&z.elements) {
                        let d = (-h / e.tau).exp();
                        *x = *x * d + p * e.r * (1.0 - d);
                    }
                }
            }
        };
        let t_sw = 1.0 / self.f_sw;
        let mut out = Vec::new();
        for k in 0..(self.f_sw / self.f_out).round() as usize {
            let t0 = k as f64 * t_sw;
            let d = 0.5 * (1.0 + self.m * (self.omega() * (t0 + 0.5 * t_sw)).sin());
            let t1 = t0 + d * t_sw;
            // The low side was on before: the circuit starts with the high side on, without an edge.
            if k > 0 {
                edge(theta, t0, true);
            }
            conduct(theta, t0, t1, true);
            let before = hot(theta);
            edge(theta, t1, false);
            out.push((t1, before, hot(theta)));
            conduct(theta, t1, t0 + t_sw, false);
        }
        out
    }

    fn compare(&self, trace: &ThermalTrace, z: &Foster, periodic: bool) -> f64 {
        let mut worst: f64 = 0.0;
        for (t, before, after) in self.reference(z, periodic) {
            let first = trace.times.partition_point(|&x| x < t - 1e-12);
            let last = trace.times.partition_point(|&x| x <= t + 1e-12) - 1;
            assert!((trace.times[first] - t).abs() < 1e-12, "no point at {t}");
            for (d, (a, b)) in trace.devices.iter().zip(before.iter().zip(&after)) {
                worst = worst
                    .max((d.t_j[first] - a).abs())
                    .max((d.t_j[last] - b).abs());
            }
        }
        worst
    }
}

/// The ripple of T_j in a phase leg of a B6 inverter equals the pulse-by-pulse calculation, from ambient
/// and in the steady state, and its mean is the steady-state temperature of the mean losses.
#[test]
fn phase_leg_of_a_b6_inverter() {
    let (c, devices) = LEG.circuit();
    let z = two_stages();
    let th = own_paths(&z, 4);
    let period = 1.0 / LEG.f_out;
    let opts = SwitchingOptions::new(period, 1.0 / LEG.f_sw / 25.0);
    let t_sw = 1.0 / LEG.f_sw;
    let r = run(&c, &devices, &th, t_sw, &opts, 0.0).unwrap();
    let worst = LEG.compare(&r.thermal, &z, false);
    assert!(worst < 1e-3, "from ambient: {worst} K");

    // The losses are those of the loss calculation on the same waveforms.
    let window = (0.0, period);
    let l = circuit_losses(&c, &r.waveforms, window, &devices, &[25.0; 4]).unwrap();
    for (a, b) in r.losses.devices.iter().zip(&l.devices) {
        assert!((a.losses.conduction - b.losses.conduction).abs() < 1e-9 * b.losses.total());
        assert!((a.losses.switching - b.losses.switching).abs() < 1e-9 * b.losses.total());
    }
    assert!((r.losses.power.residual - l.power.residual).abs() < 1e-6);

    let w = c.switching_transient(&opts, None).unwrap();
    let p = periodic_junction_temperature(&c, &w, &devices, &[25.0; 4], &th, t_sw, &[0]).unwrap();
    let worst = LEG.compare(&p, &z, true);
    assert!(worst < 1e-3, "steady state: {worst} K");
    for (d, l) in p.devices.iter().zip(&l.devices) {
        let last = d.t_j.len() - 1;
        assert!((d.t_j[0] - d.t_j[last]).abs() < 1e-9, "does not repeat");
        // The exact mean differs from the trapezoidal rule on the points by h²/12·T''.
        let mean = T_A + 0.25 * l.losses.total();
        assert!((d.t_j_mean - mean).abs() < 2e-3, "{} != {mean}", d.t_j_mean);
        assert!(d.t_j_max - d.t_j_min > 4.0, "{} K", d.t_j_max - d.t_j_min);
        // The averaged loss has the energy of the period.
        let e: f64 = (1..=last)
            .map(|k| d.loss[k] * (p.times[k] - p.times[k - 1]))
            .sum();
        assert!((e - l.losses.total() * period).abs() < 1e-9 * e);
    }
}

fn fet(r_25: f64, tc: f64, e: f64) -> MosfetParams {
    MosfetParams {
        r_ds_on_25: r_25,
        r_ds_on_tc: tc,
        e_on_ref: e,
        e_off_ref: e,
        i_ref: 20.0,
        v_ref: 400.0,
        e_on_tc: 0.0,
        e_off_tc: 0.0,
        freewheel: Default::default(),
    }
}

/// Half bridge with dead time and a large ripple current: soft and partly soft edges. The run finds the
/// same C_oss losses as the loss calculation, a device without heat capacity gets the mean loss, and a
/// second run from the end of the first goes on where it ended.
#[test]
fn partly_soft_edges_and_a_node_without_capacity() {
    let mut c = Circuit::new();
    let (dc, sw, out) = (c.add_node("dc"), c.add_node("sw"), c.add_node("out"));
    c.voltage_source("Vdc", dc, GND, Waveform::Dc { value: 400.0 });
    let gate = Pwm {
        t_dead: 2e-7,
        ..Pwm::new(1e5, 0.5)
    };
    c.mosfet("Q1", dc, sw, 0.05, 1e7, gate.clone(), 0.02, 1.0);
    c.mosfet("Q2", sw, GND, 0.05, 1e7, gate.complement(), 0.02, 1.0);
    c.inductor("L1", sw, out, 1e-4, -5.0);
    c.voltage_source("Vout", out, GND, Waveform::Dc { value: 200.0 });
    let q = |n: &str, body: &str| DeviceSpec {
        c_oss: 5e-9,
        v_commutation: Some(400.0),
        ..device(
            n,
            Some((n, SwitchModel::Mosfet(fet(0.05, 0.0, 1e-4)))),
            Some((body, diode(1.0, 0.02, 0.0, 0.0))),
        )
    };
    let devices = [q("Q1", "Q1.body"), q("Q2", "Q2.body")];
    let mut network = ThermalNetwork::new(2);
    network.add_resistance(Some(0), None, 2.0).unwrap();
    network.add_resistance(Some(1), None, 2.0).unwrap();
    network.add_capacitance(0, 1e-3).unwrap();
    let mut th = own_paths(&two_stages(), 2);
    (th.network, th.device_nodes) = (network, vec![0, 1]);
    let opts = SwitchingOptions::new(1e-4, 2e-7);
    let r = run(&c, &devices, &th, 1e-5, &opts, 5e-5).unwrap();
    let l = circuit_losses(&c, &r.waveforms, (5e-5, 1e-4), &devices, &[25.0; 2]).unwrap();
    for (a, b) in r.losses.devices.iter().zip(&l.devices) {
        assert!(b.losses.switching > 1.0, "{b:?}");
        assert!((a.losses.switching - b.losses.switching).abs() < 1e-6 * b.losses.switching);
        assert!((a.losses.conduction - b.losses.conduction).abs() < 1e-6 * b.losses.conduction);
    }
    // Q2: T_a + R·(mean loss of the update interval), constant over the interval.
    let d = &r.thermal.devices[1];
    let at = r.thermal.times.partition_point(|&t| t < 4.3e-5);
    assert!((d.t_j[at] - (T_A + 2.0 * d.loss[at])).abs() < 1e-6);

    let part = |t0: f64, t1: f64, start: ThermalStart, x0: Option<&[f64]>| {
        let opts = SwitchingOptions {
            t_start: t0,
            record_from: t0,
            ..SwitchingOptions::new(t1, 2e-7)
        };
        let o = ThermalRunOptions {
            update_interval: 1e-5,
            start,
            average_from: t0,
            record_nodes: Vec::new(),
        };
        let mut go = |_| Control::Continue;
        switching_transient_thermal(&c, &devices, &th, &o, &opts, x0, None, &mut go).unwrap()
    };
    let a = part(0.0, 4.75e-5, ThermalStart::Ambient, None);
    let start = ThermalStart::Nodes(a.node_temperatures.clone());
    let b = part(4.75e-5, 1e-4, start, Some(&a.waveforms.final_state));
    let (x, y) = (b.node_temperatures[0], r.node_temperatures[0]);
    assert!((x - y).abs() < 1e-3 * (y - T_A), "{x} != {y}");
}

/// Leg with a triangular current around zero: at every zero crossing the current changes from the diode of
/// a position to its IGBT, whose current until then is the leakage of the off state. The channel conducts
/// for a quarter of the period from 0 to Î = V·T/(8·L): mean Î/8, mean square Î²/12.
#[test]
fn igbt_takes_over_from_its_diode() {
    let (v_dc, f_sw, l) = (600.0, 1e4, 1e-3);
    let i_peak = v_dc / (8.0 * f_sw * l);
    let mut c = Circuit::new();
    let (dc, sw, out) = (c.add_node("dc"), c.add_node("sw"), c.add_node("out"));
    c.voltage_source("Vdc", dc, GND, Waveform::Dc { value: v_dc });
    let gate = Pwm::new(f_sw, 0.5);
    c.igbt("T1", dc, sw, 0.9, 9e-3, 1e8, gate.clone(), 1.0, 6e-3);
    c.igbt("T2", sw, GND, 0.9, 9e-3, 1e8, gate.complement(), 1.0, 6e-3);
    c.inductor("L1", sw, out, l, -i_peak);
    c.voltage_source("Vout", out, GND, Waveform::Dc { value: v_dc / 2.0 });
    let devices = ["T1", "T2"].map(|n| device(n, Some((n, SwitchModel::Igbt(leg_igbt()))), None));
    let th = own_paths(&two_stages(), 2);
    let opts = SwitchingOptions::new(4.0 / f_sw, 0.02 / f_sw);
    let r = run(&c, &devices, &th, 1.0 / f_sw, &opts, 0.0).unwrap();
    let window = (0.0, 4.0 / f_sw);
    let steady = circuit_losses(&c, &r.waveforms, window, &devices, &[25.0; 2]).unwrap();
    // The forward drops of about 1 V change the slopes by 0.3 %.
    let p = 0.9 * i_peak / 8.0 + 9e-3 * i_peak * i_peak / 12.0;
    for d in r.losses.devices.iter().chain(&steady.devices) {
        let got = d.losses.conduction;
        assert!((got - p).abs() < 0.02 * p, "{got} W, expected {p} W");
    }
    // The parameters do not depend on T_j, so the update interval changes nothing, also where a multiple
    // of it and a gate edge differ by rounding only (a skipped edge would short the DC link).
    for periods in [0.02, 0.5, 1.5, 3.0, 0.3] {
        let u = run(&c, &devices, &th, periods / f_sw, &opts, 0.0).unwrap();
        assert_eq!(u.waveforms.events.len(), r.waveforms.events.len());
        for (a, b) in u.losses.devices.iter().zip(&r.losses.devices) {
            let (got, want) = (a.losses.total(), b.losses.total());
            assert!(
                (got - want).abs() < 1e-3 * want,
                "{periods}: {got} W, {want} W"
            );
        }
    }
}

/// Junctions without heat capacity in a periodic steady state: a diode with a half-sine current of 100 A
/// at 50 Hz behind R_th. T_j is a staircase, T_a + R_th times the mean loss of each interval, from the
/// integrals of V_0·i + r·i² over it.
#[test]
fn periodic_run_without_heat_capacity() {
    let (i_peak, v_0, r_f, r_th, w) = (100.0, 0.7, 5e-3, 0.5, 100.0 * PI);
    let mut c = Circuit::new();
    let a = c.add_node("a");
    let sine = Waveform::Sine {
        offset: 0.0,
        amplitude: i_peak,
        f: 50.0,
        phase: 0.0,
    };
    c.current_source("I1", GND, a, sine);
    c.diode("D1", a, GND, r_f, 1e7, v_0);
    c.diode("D2", GND, a, r_f, 1e7, v_0);
    let devices = [device("D1", None, Some(("D1", diode(v_0, r_f, 0.0, 0.0))))];
    let mut network = ThermalNetwork::new(1);
    network.add_resistance(Some(0), None, r_th).unwrap();
    let mut th = own_paths(&two_stages(), 1);
    (th.network, th.device_nodes) = (network, vec![0]);
    let res = c
        .switching_transient(&SwitchingOptions::new(0.02, 2e-5), None)
        .unwrap();
    let trace = periodic_junction_temperature(&c, &res, &devices, &[50.0], &th, 1e-3, &[]).unwrap();
    let d = &trace.devices[0];
    for k in 0..10 {
        let (t0, t1) = (1e-3 * f64::from(k), 1e-3 * f64::from(k + 1));
        let charge = i_peak * ((w * t0).cos() - (w * t1).cos()) / w;
        let square = |t: f64| i_peak * i_peak * (t / 2.0 - (2.0 * w * t).sin() / (4.0 * w));
        let p = (v_0 * charge + r_f * (square(t1) - square(t0))) / 1e-3;
        let at = trace.times.partition_point(|&t| t < 0.5 * (t0 + t1));
        let want = T_A + r_th * p;
        assert!((d.t_j[at] - want).abs() < 0.05, "{} != {want}", d.t_j[at]);
    }
    let at = trace.times.partition_point(|&t| t < 0.0155);
    assert!((d.t_j[at] - T_A).abs() < 1e-3);
}

#[test]
fn refused_thermal_runs() {
    let c = conducting_diode(100.0);
    let devices = [device(
        "D1",
        None,
        Some(("D1", diode(0.7, 5e-3, 0.03, 0.0))),
    )];
    let th = own_paths(
        &Foster::new(vec![FosterElement { r: 3.0, tau: 0.01 }]).unwrap(),
        1,
    );
    let opts = SwitchingOptions::new(0.2, 1e-3);
    // Loop gain r·α·I²·R_th = 4.5: runaway.
    let hot = run(&c, &devices, &th, 1e-3, &opts, 0.0);
    assert!(
        matches!(hot, Err(Error::ThermalRunaway { device: 0, .. })),
        "{hot:?}"
    );
    let refused = |r: Result<ThermalRun>| assert!(matches!(r, Err(Error::InvalidParameter(_))));
    refused(run(&c, &devices, &th, 0.0, &opts, 0.0));
    refused(run(&c, &devices, &th, 1e-12, &opts, 0.0));
    refused(run(&c, &devices, &th, 1e-3, &opts, 0.3));
    refused(run(&c, &[], &th, 1e-3, &opts, 0.0));
    let late = SwitchingOptions {
        record_from: 0.1,
        ..opts
    };
    refused(run(&c, &devices, &th, 1e-3, &late, 0.0));
}

/// Load profile of an own circuit: a diode with a current in steps, whose r_F depends on T_j. Per step
/// the temperature follows the linear differential equation of `feedback_of_the_junction_temperature`.
#[test]
fn load_profile_of_a_circuit() {
    let (r_f, alpha, r_th, tau) = (5e-3, 4e-3, 0.8, 5.0);
    let devices = [device(
        "D1",
        None,
        Some(("D1", diode(0.7, r_f, alpha, 0.0))),
    )];
    let mut losses = OperatingPointLosses::new(&devices, 20.0, 40, |op, t_j| {
        let mut c = conducting_diode(op[0]);
        apply_junction_temperatures(&mut c, &devices, t_j)?;
        let w = c.switching_transient(&SwitchingOptions::new(1e-3, 1e-4), None)?;
        Ok((c, w, (0.0, 1e-3)))
    })
    .unwrap();
    let profile = LoadProfile::new(
        vec!["i".into()],
        vec![0.0, 10.0, 20.0],
        vec![vec![100.0], vec![40.0], vec![40.0]],
        Interpolation::Step,
        3,
    )
    .unwrap();
    let z = Foster::new(vec![FosterElement { r: r_th, tau }]).unwrap();
    let mut thermal = ThermalTransient::cauer(&z.to_cauer().unwrap(), ThermalScheme::Exponential);
    let options = MissionOptions {
        h_max: 5e-3,
        t_ambient: jouleon_core::mission::Ambient::Constant(T_A),
        ..MissionOptions::default()
    };
    let r = simulate_mission(
        &profile,
        thermal.as_mut().unwrap(),
        |_, op, t_j| Ok(vec![losses.losses(op, t_j)?.total()]),
        &options,
    )
    .unwrap();
    let mut t_j = T_A;
    for k in 0..6 {
        let i: f64 = if k % 2 == 0 { 100.0 } else { 40.0 };
        let slope = r_f * alpha * i * i;
        let g = 1.0 / r_th - slope;
        let t_inf = (0.7 * i + r_f * i * i - 25.0 * slope + T_A / r_th) / g;
        t_j = t_inf + (t_j - t_inf) * (-10.0 * g * r_th / tau).exp();
        let end = 10.0 * (k + 1) as f64;
        let at = r.time.iter().position(|t| (t - end).abs() < 1e-9).unwrap();
        // First order in the step: about ΔT·h/(2τ) = 0.06 K.
        assert!(
            (r.t_j[0][at] - t_j).abs() < 0.06,
            "{end}: {} != {t_j}",
            r.t_j[0][at]
        );
    }
    // 12 000 steps, but only a few simulations: per current one every 20 K.
    let n = losses.simulations();
    assert!((4..=16).contains(&n), "{n}");
    assert!(losses.losses(&[f64::NAN], &[25.0]).is_err());
    let many = (0..60).try_for_each(|k| losses.losses(&[k as f64 + 1.5], &[25.0]).map(|_| ()));
    assert!(matches!(many, Err(Error::InvalidParameter(m)) if m.contains("steps")));
}

// --- Without devices ---------------------------------------------------------------------------

/// P = 10 W on C = 100 J/K over R = 2 K/W: T(t) = T_a + P·R·(1 − e^(−t/(R·C))), τ = 200 s; from another
/// start temperature the difference decays with the same τ.
#[test]
fn heat_source_on_one_capacity() {
    let mut net = ThermalNetwork::new(1);
    net.add_resistance(Some(0), None, 2.0).unwrap();
    net.add_capacitance(0, 100.0).unwrap();
    net.add_heat_source(0, 10.0).unwrap();
    let times = heating_times(1000.0).unwrap();
    assert_eq!((times[0], times[times.len() - 1]), (0.0, 1000.0));
    assert!(times
        .windows(2)
        .all(|w| w[1] > w[0] && w[1] - w[0] <= 1.0 + 1e-9));
    for (start, t_0) in [
        (ThermalStart::Ambient, T_A),
        (ThermalStart::Uniform(90.0), 90.0),
    ] {
        let r = heating_curve(&net, T_A, &start, &times, &[0]).unwrap();
        assert!(r.devices.is_empty() && r.times == times);
        for (t, got) in times.iter().zip(&r.nodes[0].t) {
            let want = T_A + 20.0 + (t_0 - T_A - 20.0) * (-t / 200.0).exp();
            assert!(
                (got - want).abs() < 1e-9,
                "{got} instead of {want} at {t} s"
            );
        }
    }
}

/// Chip and heat sink: C₁ = 0.1 J/K –(0.5 K/W)– C₂ = 200 J/K –(1 K/W)– 60 °C, with a node without heat
/// capacity in the middle of the first resistance, 20 W taken from there and 50 W into C₁. The state
/// x = (T₁ − T₁∞, T₂ − T₂∞) follows the matrix exponential of the 2 × 2 system, here by its eigenvalues.
#[test]
fn two_capacities_a_massless_node_and_a_fixed_temperature() {
    let (c1, c2, r1, r2) = (0.1, 200.0, 0.5, 1.0);
    let mut net = ThermalNetwork::new(3);
    net.add_resistance(Some(0), Some(1), 0.5 * r1).unwrap();
    net.add_resistance(Some(1), Some(2), 0.5 * r1).unwrap();
    net.add_resistance_to_temperature(2, r2, 60.0).unwrap();
    net.add_capacitance(0, c1).unwrap();
    net.add_capacitance(2, c2).unwrap();
    net.add_heat_source(0, 50.0).unwrap();
    net.add_heat_source(1, -20.0).unwrap();
    let times = heating_times(600.0).unwrap();
    let r = heating_curve(&net, T_A, &ThermalStart::Ambient, &times, &[0, 1, 2]).unwrap();
    // Steady state: 30 W reach the sink, 50 W leave the chip.
    let sink = 60.0 + 30.0 * r2;
    let end = [sink + 0.5 * r1 * 30.0 + 0.5 * r1 * 50.0, sink];
    // dx/dt = A·x.
    let a = [
        [-1.0 / (r1 * c1), 1.0 / (r1 * c1)],
        [1.0 / (r1 * c2), -(1.0 / r1 + 1.0 / r2) / c2],
    ];
    let (tr, det) = (a[0][0] + a[1][1], a[0][0] * a[1][1] - a[0][1] * a[1][0]);
    let root = (0.25 * tr * tr - det).sqrt();
    let l1 = 0.5 * tr - root;
    let l2 = det / l1;
    let sum = net.time_constant_sum().unwrap();
    assert!((sum / (-1.0 / l1 - 1.0 / l2) - 1.0).abs() < 1e-9, "{sum} s");
    let x0 = [T_A - end[0], T_A - end[1]];
    for (p, t) in times.iter().enumerate().skip(1) {
        // e^(A·t) = (e^(l1·t)·(A − l2) − e^(l2·t)·(A − l1))/(l1 − l2).
        let (e1, e2) = ((l1 * t).exp() / (l1 - l2), (l2 * t).exp() / (l1 - l2));
        let x = [0, 1].map(|i| {
            let ax = a[i][0] * x0[0] + a[i][1] * x0[1];
            e1 * (ax - l2 * x0[i]) - e2 * (ax - l1 * x0[i])
        });
        let (t1, t2) = (end[0] + x[0], end[1] + x[1]);
        // Nodal equation of the massless node: the mean of its neighbours less 20 W over r1/4.
        let want = [t1, 0.5 * (t1 + t2) - 20.0 * 0.25 * r1, t2];
        for (n, want) in r.nodes.iter().zip(want) {
            assert!(
                (n.t[p] - want).abs() < 1e-7,
                "{} instead of {want} at {t} s",
                n.t[p]
            );
        }
    }
    // The chip has settled on the sink long before the sink moves, and the early points show that.
    assert!(times.iter().filter(|t| **t > 0.0 && **t < 0.05).count() > 30);
}

/// Nodes without heat capacity may come before the others. One capacity C = 2.5 J/K at a node with 6 K/W to
/// ambient and a second path over 12 K/W and 1 K/W has the time constant C·(6 ∥ 13 K/W); a second capacity of
/// 4 J/K behind 5 K/W of its own adds 20 s.
#[test]
fn time_constants_behind_massless_nodes() {
    let mut net = ThermalNetwork::new(4);
    net.add_resistance(Some(0), None, 1.0).unwrap();
    net.add_resistance(Some(0), Some(1), 12.0).unwrap();
    net.add_resistance(Some(1), None, 6.0).unwrap();
    net.add_resistance(Some(2), None, 3.0).unwrap();
    net.add_resistance(Some(3), None, 5.0).unwrap();
    net.add_capacitance(1, 2.5).unwrap();
    let one = 2.5 * 6.0 * 13.0 / 19.0;
    assert!((net.time_constant_sum().unwrap() - one).abs() < 1e-12);
    net.add_capacitance(3, 4.0).unwrap();
    assert!((net.time_constant_sum().unwrap() - one - 20.0).abs() < 1e-12);
}

#[test]
fn wrong_heating_curves() {
    let mut net = ThermalNetwork::new(1);
    net.add_resistance(Some(0), None, 1.0).unwrap();
    assert_eq!(net.time_constant_sum().unwrap(), 0.0);
    let bad = |times: &[f64], nodes: &[usize]| {
        let r = heating_curve(&net, T_A, &ThermalStart::Ambient, times, nodes);
        assert!(matches!(r, Err(Error::InvalidParameter(_))), "{r:?}");
    };
    bad(&[], &[]);
    bad(&[0.0], &[]);
    bad(&[0.0, 0.0], &[]);
    bad(&[0.0, 2.0, 1.0, 3.0], &[]);
    bad(&[0.0, f64::NAN, 1.0], &[]);
    bad(&[0.0, 1.0], &[1]);
    let start = ThermalStart::Nodes(vec![20.0; 2]);
    assert!(heating_curve(&net, T_A, &start, &[0.0, 1.0], &[0]).is_err());
    for t in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e-323] {
        assert!(heating_times(t).is_err(), "{t}");
    }
    // 0, 79 early points up to 7.9 equal steps, one of them equal to the first step, and 1000 steps.
    for t in [1e-9, 0.7, 900.0, 3600.0, 1e9] {
        assert_eq!(heating_times(t).unwrap().len(), 1079, "{t} s");
    }
    // 200 W out of a node with 2 K/W to ambient: 400 K below it.
    let mut cold = ThermalNetwork::new(1);
    cold.add_resistance(Some(0), None, 2.0).unwrap();
    cold.add_heat_source(0, -200.0).unwrap();
    let r = heating_curve(&cold, T_A, &ThermalStart::Ambient, &[0.0, 1.0], &[0]);
    assert!(matches!(r, Err(Error::InvalidParameter(_))), "{r:?}");
    // Nothing holds the temperature of a node without resistance and capacity.
    let alone = ThermalNetwork::new(1);
    let r = heating_curve(&alone, T_A, &ThermalStart::Ambient, &[0.0, 1.0], &[0]);
    assert!(matches!(r, Err(Error::SingularMatrix)), "{r:?}");
}
