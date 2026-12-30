//! Verification of the controller outputs frequency, phase shift, state and level and of the comparators
//! (jouleon/jouleon#425) against closed forms that are written out in each test. The converters feed a
//! stiff output voltage V_o through an inductor, so that the current is made of straight lines.

mod common;

use common::assert_close;
use jouleon_core::circuit::electro_thermal::CircuitThermal;
use jouleon_core::circuit::losses::DeviceSpec;
use jouleon_core::circuit::thermal_run::{
    switching_transient_thermal, ThermalRunOptions, ThermalStart,
};
use jouleon_core::circuit::{
    Circuit, Comparator, ComparatorEdge, ComparatorLevel, Control, ControlLoop, ControlSample,
    ControlSignal, ControlledResult, DriveKind, DriveOutput, DutyOutput, NodeId, Pwm,
    SwitchingOptions, SwitchingResult, Waveform,
};
use jouleon_core::coupling::FixedPointOptions;
use jouleon_core::losses::{DiodeParams, EnergyScaling};
use jouleon_core::thermal::ThermalNetwork;
use jouleon_core::{Error, Result};

const G: NodeId = NodeId::GROUND;
const R_OFF: f64 = 1e9;
const V_IN: f64 = 48.0;
const V_O: f64 = 12.0;
const L: f64 = 22e-6;

fn go(_: jouleon_core::circuit::Progress) -> Control {
    Control::Continue
}

fn dc(value: f64) -> Waveform {
    Waveform::Dc { value }
}

/// Phase leg HS/LS with the inductor L into the stiff voltage `v_o` (V).
fn leg(v_o: f64, pwm: &Pwm) -> Circuit {
    let mut c = Circuit::new();
    let (n_in, sw, out) = (c.add_node("in"), c.add_node("sw"), c.add_node("out"));
    c.voltage_source("Vin", n_in, G, dc(V_IN))
        .switch("HS", n_in, sw, 0.0, R_OFF, pwm.clone())
        .switch("LS", sw, G, 0.0, R_OFF, pwm.complement())
        .inductor("L", sw, out, L, 0.0)
        .voltage_source("Vo", out, G, dc(v_o));
    c
}

fn i_l() -> ControlSignal {
    ControlSignal::Current {
        element: "L".into(),
    }
}

fn names(gates: &[&str]) -> Vec<String> {
    gates.iter().map(|g| g.to_string()).collect()
}

fn drive(kind: DriveKind, gates: &[&str], initial: f64) -> DriveOutput {
    let mut d = DriveOutput::new(kind, names(gates));
    d.initial = Some(initial);
    d
}

fn compare(level: f64, edge: ComparatorEdge) -> Comparator {
    Comparator::new(i_l(), ComparatorLevel::Value(level), edge)
}

fn closed(
    c: &Circuit,
    spec: &ControlLoop,
    t_stop: f64,
    ctl: &mut dyn FnMut(&ControlSample, &mut [f64]) -> Result<()>,
) -> ControlledResult {
    let mut law = |s: &ControlSample<'_>, d: &mut [f64]| ctl(s, d);
    let opts = SwitchingOptions::new(t_stop, 2e-7);
    c.switching_transient_controlled(&opts, None, spec, &mut law, &mut go)
        .unwrap()
}

/// Times and currents (s, A) of the turn-ons (`on`) or turn-offs of the element `name`.
fn edges(c: &Circuit, r: &SwitchingResult, name: &str, on: bool) -> Vec<(f64, f64)> {
    let j = c.elements.iter().position(|e| e.name == name).unwrap();
    (r.events.iter().filter(|e| e.element == j && e.on == on))
        .map(|e| (e.t, e.current))
        .collect()
}

/// Two-point control of the inductor current between I_lo and I_hi. The current rises with
/// (V_in − V_o)/L and falls with V_o/L, so f = V_o·(V_in − V_o)/(L·ΔI·V_in). A delay t_d of the
/// comparators lets the current run on: ΔI grows by t_d·(V_in − V_o)/L + t_d·V_o/L = t_d·V_in/L.
#[test]
fn hysteresis_buck_reaches_the_closed_form_frequency() {
    let c = leg(V_O, &Pwm::new(200e3, 0.5));
    let (lo, hi) = (4.0, 6.0);
    for t_d in [0.0, 120e-9] {
        let mut spec = ControlLoop::new(1e-3);
        spec.t_comparator = t_d;
        spec.drives = vec![drive(DriveKind::State, &["HS", "LS"], 1.0)];
        spec.comparators = vec![
            compare(hi, ComparatorEdge::Rising),
            compare(lo, ComparatorEdge::Falling),
        ];
        let r = closed(&c, &spec, 200e-6, &mut |s, d| {
            match s.event {
                Some(0) => d[0] = 0.0,
                Some(_) => d[0] = 1.0,
                None => {}
            }
            Ok(())
        });
        let ripple = hi - lo + t_d * V_IN / L;
        let f = V_O * (V_IN - V_O) / (L * ripple * V_IN);
        let on = edges(&c, &r.waveforms, "HS", true);
        let off = edges(&c, &r.waveforms, "HS", false);
        assert!(on.len() > 25, "{} periods", on.len());
        for w in on.windows(2) {
            assert_close(1.0 / (w[1].0 - w[0].0), f, 1e-6, 0.0);
        }
        // The first turn-on is that of the start.
        for &(_, i) in &off {
            assert_close(i, hi + t_d * (V_IN - V_O) / L, 1e-6, 0.0);
        }
        let i = r.waveforms.current(&c, "L").unwrap();
        let low = (r.waveforms.times.iter().zip(i))
            .filter(|(t, _)| **t > 20e-6)
            .map(|(_, i)| *i)
            .fold(f64::INFINITY, f64::min);
        assert_close(low, lo - t_d * V_O / L, 1e-6, 0.0);
    }
}

/// Peak current control: a sample per period turns the switch on, a comparator with the threshold
/// I_c − m_c·t turns it off. A deviation of the current at the start of a period goes on with the factor
/// −(m_2 − m_c)/(m_1 + m_c), m_1 and m_2 the slopes of the rising and falling current (R. Erickson,
/// D. Maksimovic, *Fundamentals of Power Electronics*, 3rd ed., section 18.1). With V_o/V_in = 0.6 and
/// without m_c it grows (subharmonic oscillation), with m_c = m_2/2 it decays, with m_c = m_2 it is
/// gone after one period.
#[test]
fn peak_current_control_follows_the_slope_compensation() {
    let v_o = 0.6 * V_IN;
    let c = leg(v_o, &Pwm::new(200e3, 0.5));
    let t = 5e-6;
    let (m1, m2) = ((V_IN - v_o) / L, v_o / L);
    for part in [0.0, 0.5, 1.0] {
        let mc = part * m2;
        let mut spec = ControlLoop::new(t);
        spec.t_delay = 0.0;
        let mut peak = compare(0.0, ComparatorEdge::Rising);
        peak.level = ComparatorLevel::Output(1);
        peak.slope = -mc;
        spec.comparators = vec![peak];
        // Steady state from i_0 = 5 A: the peak after D·T is on the threshold.
        let level = 5.0 + (m1 + mc) * 0.6 * t;
        spec.drives = vec![
            drive(DriveKind::State, &["HS", "LS"], 1.0),
            drive(DriveKind::Level, &[], level),
        ];
        spec.inputs = vec![i_l()];
        let mut l = c.clone();
        let j = l.elements.iter().position(|e| e.name == "L").unwrap();
        let start = 5.01;
        l.elements[j].kind = jouleon_core::circuit::ElementKind::Inductor { l: L, i0: start };
        let r = closed(&l, &spec, 8.5 * t, &mut |s, d| {
            d[0] = if s.event.is_some() { 0.0 } else { 1.0 };
            Ok(())
        });
        // The inputs at the samples, without the calls of the comparator.
        let at: Vec<f64> = (r.trace.times.iter().zip(&r.trace.inputs[0]))
            .filter(|(x, _)| ((*x / t).round() - *x / t).abs() < 1e-6)
            .map(|(_, i)| *i)
            .collect();
        assert_eq!(at.len(), 9);
        let factor = -(m2 - mc) / (m1 + mc);
        let mut e = start - 5.0;
        for i in at {
            assert_close(i - 5.0, e, 0.0, 1e-5);
            e *= factor;
        }
    }
}

/// Critical conduction: the switch turns off at the peak current and on again when the current of the
/// diode ends. T = L·Î·(1/(V_in − V_o) + 1/V_o).
#[test]
fn turn_on_at_the_current_zero_gives_critical_conduction() {
    let mut c = Circuit::new();
    let (n_in, sw, out) = (c.add_node("in"), c.add_node("sw"), c.add_node("out"));
    c.voltage_source("Vin", n_in, G, dc(V_IN))
        .switch("HS", n_in, sw, 0.0, R_OFF, Pwm::new(100e3, 0.5))
        .diode("D", G, sw, 0.0, R_OFF, 0.0)
        .inductor("L", sw, out, L, 0.0)
        .voltage_source("Vo", out, G, dc(V_O));
    let (peak, zero) = (8.0, 1e-3);
    let mut spec = ControlLoop::new(1e-3);
    spec.drives = vec![drive(DriveKind::State, &["HS"], 1.0)];
    spec.comparators = vec![
        compare(peak, ComparatorEdge::Rising),
        compare(zero, ComparatorEdge::Falling),
    ];
    let r = closed(&c, &spec, 300e-6, &mut |s, d| {
        if let Some(k) = s.event {
            d[0] = k as f64;
        }
        Ok(())
    });
    let period = L * (peak - zero) * (1.0 / (V_IN - V_O) + 1.0 / V_O);
    let on = edges(&c, &r.waveforms, "HS", true);
    assert!(on.len() > 10);
    for w in on.windows(2) {
        assert_close(w[1].0 - w[0].0, period, 1e-6, 0.0);
    }
}

/// A controller that keeps the frequency and the phase shift of the gate signals gives the open-loop
/// run: the same points, bit for bit.
#[test]
fn constant_frequency_and_phase_are_the_open_loop_run() {
    let pwm = Pwm {
        phase: 0.3,
        t_dead: 50e-9,
        ..Pwm::new(200e3, 0.3)
    };
    let c = leg(V_O, &pwm);
    let opts = SwitchingOptions::new(60e-6, 2e-7);
    let open = c.switching_transient(&opts, None).unwrap();
    let kinds = [
        DriveKind::Frequency {
            min: 1e3,
            max: 200e3,
        },
        DriveKind::Phase {
            min: -0.5,
            max: 0.5,
        },
    ];
    for kind in kinds {
        let mut spec = ControlLoop::new(60e-6 + 1.0);
        spec.drives = vec![DriveOutput::new(kind, names(&["HS", "LS"]))];
        let mut law = |_: &ControlSample<'_>, _: &mut [f64]| Ok(());
        let r = c
            .switching_transient_controlled(&opts, None, &spec, &mut law, &mut go)
            .unwrap();
        assert_eq!(r.waveforms.events.len(), open.events.len());
        for (a, b) in r.waveforms.events.iter().zip(&open.events) {
            assert_eq!((a.element, a.on), (b.element, b.on));
            assert_close(a.t, b.t, 0.0, 1e-12);
        }
        let last = open.times.len() - 1;
        let (a, b) = (r.waveforms.final_state[0], open.final_state[0]);
        assert_close(a, b, 1e-6, 1e-9);
        assert_close(open.times[last], 60e-6, 0.0, 1e-15);
    }
}

/// A new frequency starts at the end of the period under way, for both gates of a leg, and the phase of
/// a second leg stays the same part of the period.
#[test]
fn a_new_frequency_starts_with_the_next_period() {
    let mut c = leg(V_O, &Pwm::new(100e3, 0.4));
    let (n_in, sw2) = (NodeId(1), c.add_node("sw2"));
    let second = Pwm {
        phase: 0.25,
        ..Pwm::new(100e3, 0.4)
    };
    c.switch("HS2", n_in, sw2, 0.0, R_OFF, second)
        .resistor("R2", sw2, G, 10.0);
    let mut spec = ControlLoop::new(1e-6);
    spec.t_delay = 0.0;
    spec.drives = vec![DriveOutput::new(
        DriveKind::Frequency {
            min: 50e3,
            max: 250e3,
        },
        names(&["HS", "LS", "HS2"]),
    )];
    // 100 kHz, from 33 µs on 200 kHz: the period from 30 to 40 µs ends as it began.
    let r = closed(&c, &spec, 62e-6, &mut |s, d| {
        if s.t > 32.5e-6 {
            d[0] = 200e3;
        }
        Ok(())
    });
    let check = |name: &str, on: bool, want: &[f64]| {
        let got = edges(&c, &r.waveforms, name, on);
        assert_eq!(got.len(), want.len(), "{name} {on}: {got:?}");
        for ((t, _), w) in got.iter().zip(want) {
            assert_close(*t, w * 1e-6, 0.0, 1e-12);
        }
    };
    check(
        "HS",
        true,
        &[10.0, 20.0, 30.0, 40.0, 45.0, 50.0, 55.0, 60.0],
    );
    check(
        "HS",
        false,
        &[4.0, 14.0, 24.0, 34.0, 42.0, 47.0, 52.0, 57.0],
    );
    // Phase 1/4: 2.5 µs after the period start of the first leg, 1.25 µs at 200 kHz.
    check(
        "HS2",
        true,
        &[2.5, 12.5, 22.5, 32.5, 41.25, 46.25, 51.25, 56.25, 61.25],
    );
    check(
        "HS2",
        false,
        &[6.5, 16.5, 26.5, 36.5, 43.25, 48.25, 53.25, 58.25],
    );
}

/// Two legs with D = 1/2 into a resistor: the second leg lags by φ, the bridge voltage is ±V_in for the
/// part 2·φ of the period, P = 2·φ·V_in²/R. The controller moves φ in operation, forwards and
/// backwards.
#[test]
fn phase_shift_sets_the_power_of_a_full_bridge() {
    let (f, r_load) = (100e3, 10.0);
    let pwm = Pwm::new(f, 0.5);
    let mut c = Circuit::new();
    let (n_in, a, b) = (c.add_node("in"), c.add_node("a"), c.add_node("b"));
    c.voltage_source("Vin", n_in, G, dc(V_IN))
        .switch("S1", n_in, a, 0.0, R_OFF, pwm.clone())
        .switch("S2", a, G, 0.0, R_OFF, pwm.complement())
        .switch("S3", n_in, b, 0.0, R_OFF, pwm.clone())
        .switch("S4", b, G, 0.0, R_OFF, pwm.complement())
        .resistor("R", a, b, r_load);
    let mut spec = ControlLoop::new(10e-6);
    spec.t_delay = 0.0;
    spec.drives = vec![DriveOutput::new(
        DriveKind::Phase { min: 0.0, max: 0.5 },
        names(&["S3", "S4"]),
    )];
    let steps = [0.1, 0.35, 0.2, 0.7, 0.05];
    let r = closed(&c, &spec, 50.0 * 10e-6, &mut |s, d| {
        d[0] = steps[((s.t * f + 0.5) as usize / 10).min(4)];
        Ok(())
    });
    let j = c.elements.iter().position(|e| e.name == "R").unwrap();
    for (n, phi) in steps.iter().enumerate() {
        let from = n as f64 * 100e-6 + 30e-6;
        let p = r
            .waveforms
            .average_power(&c, j, from, from + 50e-6)
            .unwrap();
        let phi = phi.min(0.5);
        assert_close(p, 2.0 * phi * V_IN * V_IN / r_load, 1e-6, 0.0);
    }
}

/// The controller reads the junction temperature of the running thermal simulation: with one RC stage
/// and the constant loss P it is T_a + P·R·(1 − e^{−t/RC}) at the start of the update interval.
#[test]
fn the_controller_reads_the_junction_temperature() {
    let mut c = leg(V_O, &Pwm::new(100e3, 0.25));
    let a = c.add_node("a");
    c.current_source("I1", G, a, dc(50.0));
    c.diode("D1", a, G, 1e-3, 1e8, 0.5);
    let params = DiodeParams {
        t_j_ref: 25.0,
        v_f0_ref: 0.8,
        v_f0_tc: 0.0,
        r_f_ref: 4e-3,
        r_f_tc: 0.0,
        e_rec_ref: 0.0,
        recovery: None,
        e_scaling: EnergyScaling::linear(100.0, 600.0, 25.0),
    };
    let devices = [DeviceSpec {
        name: "heater".into(),
        switch: None,
        diode: Some(("D1".into(), params)),
        v_commutation: None,
        c_oss: 0.0,
    }];
    let (r_th, c_th, t_a) = (0.5, 1e-3, 40.0);
    let mut network = ThermalNetwork::new(1);
    network.add_resistance(Some(0), None, r_th).unwrap();
    network.add_capacitance(0, c_th).unwrap();
    let thermal = CircuitThermal {
        network,
        device_nodes: vec![0],
        t_ambient: t_a,
        options: FixedPointOptions::default(),
    };
    let interval = 20e-6;
    let run = ThermalRunOptions {
        update_interval: interval,
        start: ThermalStart::Ambient,
        average_from: 0.0,
        record_nodes: vec![],
    };
    let mut spec = ControlLoop::new(10e-6);
    spec.inputs = vec![ControlSignal::JunctionTemperature {
        device: "heater".into(),
    }];
    spec.outputs = vec![DutyOutput {
        gates: names(&["HS", "LS"]),
        initial: None,
    }];
    let p = 50.0 * (0.8 + 50.0 * 4e-3);
    let want = |t: f64| {
        let start = ((t + 1e-9) / interval).floor() * interval;
        t_a + p * r_th * (1.0 - (-start / (r_th * c_th)).exp())
    };
    let mut seen = 0;
    let mut law = |s: &ControlSample<'_>, _: &mut [f64]| {
        assert_close(s.inputs[0], want(s.t), 1e-6, 0.0);
        seen += 1;
        Ok(())
    };
    let opts = SwitchingOptions::new(1.005e-3, 1e-6);
    let loop_ = Some((
        &spec,
        &mut law as &mut dyn jouleon_core::circuit::Controller,
    ));
    switching_transient_thermal(&c, &devices, &thermal, &run, &opts, None, loop_, &mut go).unwrap();
    assert_eq!(seen, 101);

    // Without a thermal simulation there is no temperature, and an unknown device is an error.
    let mut law = |_: &ControlSample<'_>, _: &mut [f64]| Ok(());
    let e = c.switching_transient_controlled(&opts, None, &spec, &mut law, &mut go);
    assert!(matches!(e, Err(Error::InvalidParameter(m)) if m.contains("junction temperatures")));
    spec.inputs = vec![ControlSignal::JunctionTemperature {
        device: "other".into(),
    }];
    let loop_ = Some((
        &spec,
        &mut law as &mut dyn jouleon_core::circuit::Controller,
    ));
    let e = switching_transient_thermal(&c, &devices, &thermal, &run, &opts, None, loop_, &mut go);
    assert!(matches!(e, Err(Error::InvalidParameter(m)) if m.contains("unknown device")));
}

/// Two comparators without a band switch at one instant again and again: an error, not a hang. With a
/// delay the same loop runs.
#[test]
fn comparators_without_a_band_are_an_error() {
    let c = leg(V_O, &Pwm::new(200e3, 0.5));
    let sw = ControlSignal::Voltage { a: NodeId(2), b: G };
    let mut spec = ControlLoop::new(1e-5);
    spec.t_delay = 0.0;
    spec.drives = vec![drive(DriveKind::State, &["HS", "LS"], 1.0)];
    spec.comparators = vec![Comparator::new(
        sw,
        ComparatorLevel::Value(24.0),
        ComparatorEdge::Both,
    )];
    let mut law = |s: &ControlSample<'_>, d: &mut [f64]| {
        if s.event.is_some() || s.index == 1 {
            d[0] = 1.0 - d[0];
        }
        Ok(())
    };
    let opts = SwitchingOptions::new(50e-6, 2e-7);
    let e = c.switching_transient_controlled(&opts, None, &spec, &mut law, &mut go);
    let e = e.map(|r| r.trace.times.len());
    assert!(
        matches!(&e, Err(Error::InvalidParameter(m)) if m.contains("without end")),
        "{e:?}"
    );
    spec.t_comparator = 1e-6;
    let r = c
        .switching_transient_controlled(&opts, None, &spec, &mut law, &mut go)
        .unwrap();
    assert!(edges(&c, &r.waveforms, "HS", true).len() > 10);
}

#[test]
fn invalid_outputs_and_comparators_are_errors() {
    let c = leg(V_O, &Pwm::new(200e3, 0.5));
    let base = || {
        let mut s = ControlLoop::new(1e-5);
        s.drives = vec![drive(DriveKind::State, &["HS", "LS"], 1.0)];
        s
    };
    assert!(base().validate(&c).is_ok());
    let frequency = |min, max| DriveKind::Frequency { min, max };
    let mut cases: Vec<(ControlLoop, &str)> = Vec::new();
    for (kind, gates, text) in [
        (frequency(0.0, 1e5), &["HS"][..], "limits"),
        (frequency(2e5, 1e5), &["HS"], "limits"),
        // 1e20 periods per sample: the run would never end.
        (frequency(1e3, 1e25), &["HS"], "limits"),
        (DriveKind::Phase { min: 0.0, max: 1.5 }, &["HS"], "limits"),
        (DriveKind::State, &[], "gate"),
        (DriveKind::Level, &["HS"], "gate"),
        (DriveKind::State, &["L"], "no gate signal"),
        (DriveKind::State, &["X"], "unknown gate"),
    ] {
        let mut s = base();
        s.drives = vec![DriveOutput::new(kind, names(gates))];
        cases.push((s, text));
    }
    let mut s = base();
    s.outputs = vec![DutyOutput {
        gates: names(&["HS"]),
        initial: None,
    }];
    cases.push((s, "state output"));
    let mut s = base();
    s.drives.push(drive(DriveKind::State, &["LS"], 0.0));
    cases.push((s, "set twice"));
    let mut s = base();
    s.comparators = vec![Comparator::new(
        i_l(),
        ComparatorLevel::Output(0),
        ComparatorEdge::Both,
    )];
    cases.push((s, "kind level"));
    let mut s = base();
    s.comparators = vec![compare(f64::NAN, ComparatorEdge::Both)];
    cases.push((s, "finite threshold"));
    let mut s = base();
    s.t_comparator = -1.0;
    cases.push((s, "t_comparator"));
    let mut s = base();
    s.drives.push(drive(DriveKind::Level, &[], f64::INFINITY));
    cases.push((s, "initial value"));
    for (s, text) in cases {
        match s.validate(&c) {
            Err(Error::InvalidParameter(m)) => assert!(m.contains(text), "{text}: {m}"),
            other => panic!("{text}: {other:?}"),
        }
    }
}
