//! Verification of the thyristor (jouleon/jouleon#426) in line-commutated bridges against the closed
//! forms of N. Mohan, T. Undeland, W. Robbins, *Power Electronics*, 3rd ed., Wiley 2003, chapter 6,
//! which are written out in each test.

mod common;

use std::f64::consts::{FRAC_PI_3, FRAC_PI_6, PI, TAU};

use common::assert_close;
use jouleon_core::circuit::losses::{circuit_losses, DeviceSpec};
use jouleon_core::circuit::thyristor::turn_offs;
use jouleon_core::circuit::{
    periodic_steady_state, Circuit, Control, ControlLoop, ControlSample, DriveKind, DriveOutput,
    ElementKind, NodeId, PeriodicMode, PeriodicOptions, PeriodicSolution, Pwm, SwitchingOptions,
    Waveform,
};
use jouleon_core::losses::{DiodeParams, EnergyScaling};
use jouleon_core::{Error, Result};

const G: NodeId = NodeId::GROUND;
const F: f64 = 50.0;
const OMEGA: f64 = TAU * F;
const R_OFF: f64 = 1e8;

fn sine(v_peak: f64, phase: f64) -> Waveform {
    Waveform::Sine {
        offset: 0.0,
        amplitude: v_peak,
        f: F,
        phase,
    }
}

/// Load of a bridge: resistor, smoothing inductor and a back EMF (V, positive against the current).
struct Load {
    r: f64,
    l: f64,
    e: f64,
    i0: f64,
}

/// Values of a thyristor: V_T0 (V), r_T (Ω), t_q (s).
type Scr = (f64, f64, f64);
const IDEAL: Scr = (0.0, 0.0, 0.0);

fn load(c: &mut Circuit, p: NodeId, n: NodeId, load: &Load) {
    let (x, y) = (c.add_node("x"), c.add_node("y"));
    c.inductor("Ld", p, x, load.l, load.i0)
        .resistor("Rd", x, y, load.r)
        .voltage_source("Ed", y, n, Waveform::Dc { value: load.e });
}

/// Single-phase bridge at V̂·sin(ω·t) with the line inductance `l_s` (H); T1 and T4 at 0, T2 and T3 at π.
fn bridge_1ph(v_peak: f64, l_s: f64, alpha: f64, scr: Scr, l: &Load) -> Circuit {
    let mut c = Circuit::new();
    let (s, a, p, n) = (
        c.add_node("s"),
        c.add_node("a"),
        c.add_node("p"),
        c.add_node("n"),
    );
    c.voltage_source("Vs", s, G, sine(v_peak, 0.0));
    if l_s > 0.0 {
        c.inductor("Ls", s, a, l_s, 0.0);
    } else {
        c.resistor("Rs", s, a, 1e-6);
    }
    let gate = |natural: f64| Pwm::firing(F, natural, alpha, 0.5);
    let (v, r, t_q) = scr;
    c.thyristor("T1", a, p, v, r, R_OFF, t_q, gate(0.0))
        .thyristor("T4", n, G, v, r, R_OFF, t_q, gate(0.0))
        .thyristor("T3", G, p, v, r, R_OFF, t_q, gate(PI))
        .thyristor("T2", n, a, v, r, R_OFF, t_q, gate(PI));
    load(&mut c, p, n, l);
    c
}

/// Three-phase bridge with the phase voltages V̂·sin(ω·t − k·2π/3) and the line inductance `l_s` (H)
/// per phase; the thyristor k (1 to 6) has its natural commutation point at π/6 + (k − 1)·π/3.
fn bridge_3ph(v_peak: f64, l_s: f64, alpha: f64, scr: Scr, l: &Load) -> Circuit {
    let mut c = Circuit::new();
    let (p, n) = (c.add_node("p"), c.add_node("n"));
    let mut phases = Vec::new();
    for k in 0..3 {
        let (s, a) = (c.add_node(&format!("s{k}")), c.add_node(&format!("a{k}")));
        c.voltage_source(&format!("V{k}"), s, G, sine(v_peak, -TAU / 3.0 * k as f64));
        if l_s > 0.0 {
            c.inductor(&format!("Ls{k}"), s, a, l_s, 0.0);
        } else {
            c.resistor(&format!("Rs{k}"), s, a, 1e-6);
        }
        phases.push(a);
    }
    let (v, r, t_q) = scr;
    for k in 0..6 {
        // Upper: 1, 3, 5 at phases 0, 1, 2; lower: 4, 6, 2.
        let gate = Pwm::firing(F, FRAC_PI_6 + k as f64 * FRAC_PI_3, alpha, 1.4);
        let phase = phases[[0, 2, 1, 0, 2, 1][k]];
        let (a, b) = if k % 2 == 0 { (phase, p) } else { (n, phase) };
        c.thyristor(&format!("T{}", k + 1), a, b, v, r, R_OFF, t_q, gate);
    }
    load(&mut c, p, n, l);
    c
}

fn steady(c: &Circuit) -> PeriodicSolution {
    let mut o = PeriodicOptions::new(PeriodicMode::Shooting, 0.02 / 720.0);
    o.rel_tol = 1e-6;
    periodic_steady_state(c, 0.02, None, &o).unwrap()
}

fn index(c: &Circuit, name: &str) -> usize {
    c.elements.iter().position(|e| e.name == name).unwrap()
}

/// Mean voltage p to n (V) and mean load current (A).
fn dc_side(c: &Circuit, s: &PeriodicSolution) -> (f64, f64) {
    let w = &s.waveforms;
    let node = |name: &str| {
        let e = &c.elements[index(c, name)];
        (e.a, e.b)
    };
    let (vp, vn) = (w.voltage(node("Ld").0), w.voltage(node("Ed").1));
    let v: Vec<f64> = vp.iter().zip(&vn).map(|(a, b)| a - b).collect();
    let i = w.current(c, "Ld").unwrap();
    let mean = |x: &[f64]| w.integrate(x, None, 0.0, 0.02) / 0.02;
    (mean(&v), mean(i))
}

/// V_d = (3·V̂_LL/π)·cos α, positive and with a negative EMF in the load also negative.
#[test]
fn three_phase_bridge_follows_the_cosine_of_the_firing_angle() {
    let v_peak = 230.0 * 2f64.sqrt();
    let v_d0 = 3.0 * 3f64.sqrt() * v_peak / PI;
    for deg in [0.0f64, 20.0, 45.0, 75.0, 120.0, 150.0] {
        let alpha = deg.to_radians();
        let v_d = v_d0 * alpha.cos();
        let (r, i) = (2.0, 40.0);
        let l = Load {
            r,
            l: 0.5,
            e: v_d - r * i,
            i0: i,
        };
        let c = bridge_3ph(v_peak, 0.0, alpha, IDEAL, &l);
        let s = steady(&c);
        let (v, i_d) = dc_side(&c, &s);
        assert_close(v, v_d, 0.0, 1e-4 * v_d0);
        assert_close(i_d, i, 2e-3, 0.0);
    }
}

/// V_d = (2·V̂/π)·cos α in the single-phase bridge.
#[test]
fn single_phase_bridge_follows_the_cosine_of_the_firing_angle() {
    let v_peak = 230.0 * 2f64.sqrt();
    let v_d0 = 2.0 * v_peak / PI;
    for deg in [0.0f64, 30.0, 60.0, 135.0] {
        let alpha = deg.to_radians();
        let v_d = v_d0 * alpha.cos();
        let l = Load {
            r: 1.0,
            l: 1.0,
            e: v_d - 20.0,
            i0: 20.0,
        };
        let c = bridge_1ph(v_peak, 0.0, alpha, IDEAL, &l);
        let (v, _) = dc_side(&c, &steady(&c));
        assert_close(v, v_d, 0.0, 1e-4 * v_d0);
    }
}

/// A resistor alone: the current ends with the voltage, V_d = (V̂/π)·(1 + cos α).
#[test]
fn single_phase_bridge_with_a_resistor_blocks_at_the_zero_crossing() {
    let v_peak = 100.0;
    let alpha = 1.0f64;
    let l = Load {
        r: 10.0,
        l: 1e-6,
        e: 0.0,
        i0: 0.0,
    };
    let c = bridge_1ph(v_peak, 0.0, alpha, IDEAL, &l);
    let s = steady(&c);
    let (v, _) = dc_side(&c, &s);
    assert_close(v, v_peak / PI * (1.0 + alpha.cos()), 1e-4, 0.0);
    let j = index(&c, "T1");
    let events: Vec<_> = (s.waveforms.events.iter().filter(|e| e.element == j)).collect();
    assert_eq!(events.len(), 2, "{events:?}");
    assert!(events[0].on);
    assert_close(events[0].t, alpha / OMEGA, 0.0, 1e-9);
    assert_close(events[1].t, PI / OMEGA, 0.0, 1e-6);
}

/// Line inductance: V_d = V_d0·cos α − (3/π)·ω·L_s·I_d, and the current changes over during the angle u
/// with cos(α + u) = cos α − 2·ω·L_s·I_d/V̂_LL. The thyristor that turned off (phase a) gets forward
/// voltage again when v_a exceeds the phase that conducts then: phase b, π after the natural
/// commutation point, or for α < π/3 the next phase c, another π/3 later. The hold-off time is
/// (π − α − u)/ω or (4·π/3 − α − u)/ω.
#[test]
fn three_phase_bridge_with_line_inductance_has_the_commutation_notch() {
    let v_peak = 230.0 * 2f64.sqrt();
    let v_ll = 3f64.sqrt() * v_peak;
    let v_d0 = 3.0 * v_ll / PI;
    let (l_s, i) = (1e-3, 40.0);
    let x = OMEGA * l_s;
    for deg in [15.0f64, 75.0, 145.0] {
        let alpha = deg.to_radians();
        let v_d = v_d0 * alpha.cos() - 3.0 / PI * x * i;
        let l = Load {
            r: 2.0,
            l: 1.0,
            e: v_d - 2.0 * i,
            i0: i,
        };
        let u = (alpha.cos() - 2.0 * x * i / v_ll).acos() - alpha;
        let gamma = PI - alpha - u + if deg < 60.0 { FRAC_PI_3 } else { 0.0 };
        // t_q shorter and longer than the hold-off time.
        for (t_q, violated) in [(0.95 * gamma / OMEGA, false), (1.05 * gamma / OMEGA, true)] {
            let c = bridge_3ph(v_peak, l_s, alpha, (0.0, 0.0, t_q), &l);
            let s = steady(&c);
            let (v, i_d) = dc_side(&c, &s);
            assert_close(i_d, i, 5e-3, 0.0);
            assert_close(v, v_d0 * alpha.cos() - 3.0 / PI * x * i_d, 0.0, 3e-4 * v_d0);
            let w = &s.waveforms;
            let at = |name: &str, on: bool| {
                let j = index(&c, name);
                let t: Vec<f64> = (w.events.iter())
                    .filter(|e| e.element == j && e.on == on)
                    .map(|e| e.t)
                    .collect();
                assert_eq!(t.len(), 1, "{name} {on}: {t:?}");
                t[0]
            };
            // T3 takes over from T1.
            let overlap = (at("T1", false) - at("T3", true)).rem_euclid(0.02);
            assert_close(overlap * OMEGA, u, 5e-3, 0.0);
            let off = turn_offs(&c, w, true).unwrap();
            assert_eq!(off.len(), 6);
            for o in off {
                let hold = o.hold_off.unwrap();
                assert_close(hold * OMEGA, gamma, 5e-3, 0.0);
                assert_eq!(o.violated, violated, "{deg}°: {o:?}");
            }
        }
    }
}

/// Half-wave rectifier with V_T0 on a resistor, also with an RC snubber: the current ends at V̂·sin(ω·t) = V_T0,
/// the thyristor keeps this voltage and loses it until the zero crossing. The hold-off time ends at the
/// next one, (π + asin(V_T0/V̂))/ω later; the snubber (time constant 0.2 µs) moves it by less than 1 µs. The phase of
/// the source puts the end of the current into the period, just before its end, or across it.
#[test]
fn the_rest_of_the_on_state_voltage_is_no_forward_voltage() {
    let (v_peak, v_t0) = (20.0f64, 1.0f64);
    let alpha = 1.0;
    let gamma = PI + (v_t0 / v_peak).asin();
    for (snubber, phase, t_q, violated) in [
        (false, 0.0, 0.95 * gamma / OMEGA, false),
        (true, 0.0, 0.95 * gamma / OMEGA, false),
        (true, 0.0, 1.05 * gamma / OMEGA, true),
        (false, PI, 0.95 * gamma / OMEGA, false),
        (true, PI - 0.03, 0.95 * gamma / OMEGA, false),
        (true, PI, 1.05 * gamma / OMEGA, true),
    ] {
        let mut c = Circuit::new();
        let (s, a) = (c.add_node("s"), c.add_node("a"));
        c.voltage_source("Vs", s, G, sine(v_peak, phase));
        c.thyristor(
            "T",
            s,
            a,
            v_t0,
            1e-3,
            R_OFF,
            t_q,
            Pwm::firing(F, -phase, alpha, 0.5),
        );
        c.resistor("R", a, G, 1.0);
        if snubber {
            let b = c.add_node("b");
            c.resistor("Rs", s, b, 1.0).capacitor("Cs", b, a, 1e-7, 0.0);
        }
        let off = turn_offs(&c, &steady(&c).waveforms, true).unwrap();
        assert_eq!(off.len(), 1);
        let end = (PI - phase - (v_t0 / v_peak).asin()).rem_euclid(TAU);
        assert_close(off[0].t * OMEGA, end, 0.0, 4e-4);
        assert_close(off[0].hold_off.unwrap() * OMEGA, gamma, 0.0, 4e-4);
        assert_eq!(off[0].violated, violated);
    }
}

/// `c` with an RC snubber at every thyristor.
fn with_snubbers(mut c: Circuit, r: f64, cap: f64) -> Circuit {
    let thyristors: Vec<_> = (c.elements.iter())
        .filter(|e| matches!(e.kind, ElementKind::Thyristor { .. }))
        .map(|e| (e.name.clone(), e.a, e.b))
        .collect();
    for (name, a, b) in thyristors {
        let x = c.add_node(&format!("x{name}"));
        c.resistor(&format!("R{name}"), a, x, r)
            .capacitor(&format!("C{name}"), x, b, cap, 0.0);
    }
    c
}

/// The snubber takes the last of the current, whose voltage at the snubber resistor is no forward voltage either,
/// with or without V_T0. Hold-off times as without the snubber (smooth current I): (π − α − u)/ω with
/// cos(α + u) = cos α − 2·ω·L_s·I/V̂ in the single-phase bridge, (4·π/3 − α − u)/ω with V̂_LL in the three-phase one.
#[test]
fn a_snubber_does_not_shorten_the_hold_off_time() {
    let (v_peak, l_s, i, alpha) = (325.0f64, 5e-5, 100.0, FRAC_PI_6);
    let l = Load {
        r: 1.0,
        l: 1.0,
        e: 0.0,
        i0: i,
    };
    let x = 2.0 * OMEGA * l_s * i;
    for v_t0 in [0.0, 1.0] {
        let scr = (v_t0, 1e-3, 1.5e-4);
        for (three, v, half) in [
            (false, v_peak, PI),
            (true, 3f64.sqrt() * v_peak, 4.0 * FRAC_PI_3),
        ] {
            // The EMF keeps the mean current at I.
            let v_d = if three { 3.0 } else { 2.0 } / PI * (v * alpha.cos() - 0.5 * x);
            let l = Load {
                e: v_d - 2.0 * (v_t0 + 1e-3 * i) - i * l.r,
                ..l
            };
            let c = if three {
                bridge_3ph(v_peak, l_s, alpha, scr, &l)
            } else {
                bridge_1ph(v_peak, l_s, alpha, scr, &l)
            };
            let u = (alpha.cos() - x / v).acos() - alpha;
            let c = with_snubbers(c, 33.0, 1e-7);
            let off = turn_offs(&c, &steady(&c).waveforms, true).unwrap();
            assert_eq!(off.len(), if three { 6 } else { 4 });
            for o in off {
                assert!(!o.violated, "{v_t0} V, {three}: {o:?}");
                assert_close(o.hold_off.unwrap() * OMEGA, half - alpha - u, 0.0, 0.01);
            }
        }
    }
}

/// Source 10 V + 2 V·sin(ω·t) on L = 1 mH and a back EMF of 9 V: when the current ends, the source has just begun to
/// rise again, so the thyristor (V_T0 = 1 V) never has a reverse voltage. That is a violation of every t_q, for
/// every step length.
#[test]
fn a_remainder_that_rises_is_a_forward_voltage() {
    for (deg, steps) in [(1.0f64, 200.0), (2.0, 200.0), (2.0, 5000.0)] {
        let mut c = Circuit::new();
        let nodes = ["s", "a", "b"].map(|n| c.add_node(n));
        let source = Waveform::Sine {
            offset: 10.0,
            amplitude: 2.0,
            f: F,
            phase: 0.0,
        };
        let gate = Pwm::firing(F, 0.0, deg.to_radians(), 0.02);
        c.voltage_source("V", nodes[0], G, source)
            .thyristor("T", nodes[0], nodes[1], 1.0, 1e-6, R_OFF, 1.5e-4, gate)
            .inductor("L", nodes[1], nodes[2], 1e-3, 0.0)
            .voltage_source("E", nodes[2], G, Waveform::Dc { value: 9.0 });
        let o = SwitchingOptions::new(0.03, 0.02 / steps);
        let w = c.switching_transient(&o, None).unwrap();
        let off = turn_offs(&c, &w, false).unwrap();
        assert!(!off.is_empty());
        assert!(off[0].violated && off[0].hold_off == Some(0.0), "{off:?}");
    }
}

/// The snubbers ring with the line inductance at the firing and end the current for a moment while the gate pulse is
/// still there. The thyristor conducts again, a real one as well: no violation. The turn-off at the end of
/// the conduction has its hold-off time.
#[test]
fn a_thyristor_with_its_gate_pulse_may_conduct_again() {
    let l = Load {
        r: 10.0,
        l: 0.03,
        e: 0.0,
        i0: 0.0,
    };
    let c = with_snubbers(
        bridge_1ph(325.0, 1e-4, 1.0, (1.0, 1e-3, 1.5e-4), &l),
        33.0,
        1e-7,
    );
    let s = steady(&c);
    let off = turn_offs(&c, &s.waveforms, true).unwrap();
    assert!(
        off.len() > 4,
        "the ringing does not end the current: {off:?}"
    );
    assert!(off.iter().all(|o| !o.violated), "{off:?}");
    assert_eq!(off.iter().filter(|o| o.hold_off.is_some()).count(), 4);
}

/// The same bridge with diodes (α = 0): V_d = V_d0 − (3/π)·ω·L_s·I_d, for off-state resistances whose
/// time constant with the inductances is far below the step length.
#[test]
fn diode_bridge_with_line_inductance() {
    let v_peak = 230.0 * 2f64.sqrt();
    let v_d0 = 3.0 * 3f64.sqrt() * v_peak / PI;
    for r_off in [1e6, 1e8] {
        let l = Load {
            r: 10.0,
            l: 0.5,
            e: 0.0,
            i0: 0.0,
        };
        let mut c = bridge_3ph(v_peak, 0.5e-3, 0.0, IDEAL, &l);
        for e in &mut c.elements {
            if matches!(e.kind, ElementKind::Thyristor { .. }) {
                e.kind = ElementKind::Diode {
                    r_on: 0.0,
                    r_off,
                    v_f0: 0.0,
                };
            }
        }
        let (v, i_d) = dc_side(&c, &steady(&c));
        assert_close(v, v_d0 - 3.0 * OMEGA * 0.5e-3 / PI * i_d, 0.0, 1e-4 * v_d0);
    }
}

/// Every thyristor of the bridge carries I_d for a third of the period:
/// P = (V_T0·I_d + r_T·I_d²)/3, and the power balance closes.
#[test]
fn conduction_loss_of_the_three_phase_bridge() {
    let v_peak = 230.0 * 2f64.sqrt();
    let (v_t0, r_t, i) = (0.95, 4e-3, 80.0);
    let l = Load {
        r: 3.0,
        l: 2.0,
        e: 0.0,
        i0: i,
    };
    let c = bridge_3ph(v_peak, 0.0, 1.0, (v_t0, r_t, 0.0), &l);
    let s = steady(&c);
    let (v, i_d) = dc_side(&c, &s);
    let v_d = 3.0 * 3f64.sqrt() * v_peak / PI * 1f64.cos();
    assert_close(v, v_d - 2.0 * (v_t0 + r_t * i_d), 1e-4, 0.0);
    let params = DiodeParams {
        t_j_ref: 125.0,
        v_f0_ref: v_t0,
        v_f0_tc: 0.0,
        r_f_ref: r_t,
        r_f_tc: 0.0,
        e_rec_ref: 0.0,
        recovery: None,
        e_scaling: EnergyScaling::linear(100.0, 600.0, 125.0),
    };
    let devices: Vec<DeviceSpec> = (1..=6)
        .map(|k| DeviceSpec {
            name: format!("T{k}"),
            switch: None,
            diode: Some((format!("T{k}"), params.clone())),
            v_commutation: None,
            c_oss: 0.0,
        })
        .collect();
    let losses = circuit_losses(&c, &s.waveforms, (0.0, 0.02), &devices, &[125.0; 6]).unwrap();
    for d in &losses.devices {
        let p = d.losses.total();
        assert_close(p, (v_t0 * i_d + r_t * i_d * i_d) / 3.0, 1e-3, 0.0);
    }
}

/// The phase output of a control loop is the firing angle: the mean voltage follows its steps, and a
/// constant one gives the open-loop run.
#[test]
fn a_controller_sets_the_firing_angle() {
    let v_peak = 230.0 * 2f64.sqrt();
    let v_d0 = 3.0 * 3f64.sqrt() * v_peak / PI;
    let l = Load {
        r: 10.0,
        l: 0.2,
        e: 0.0,
        i0: 40.0,
    };
    let c = bridge_3ph(v_peak, 0.0, 0.0, IDEAL, &l);
    let gates: Vec<String> = (1..=6).map(|k| format!("T{k}")).collect();
    let mut spec = ControlLoop::new(1e-3);
    spec.t_delay = 0.0;
    spec.drives = vec![DriveOutput::new(
        DriveKind::Phase { min: 0.0, max: 0.5 },
        gates,
    )];
    let angles = [0.5f64, 1.1, 0.8];
    let mut law = |s: &ControlSample<'_>, d: &mut [f64]| -> Result<()> {
        d[0] = angles[((s.t + 1e-6) / 0.06) as usize % 3] / TAU;
        Ok(())
    };
    let opts = SwitchingOptions::new(0.18 - 1e-6, 0.02 / 720.0);
    let r = c
        .switching_transient_controlled(&opts, None, &spec, &mut law, &mut |_| Control::Continue)
        .unwrap();
    let w = &r.waveforms;
    let (p, n) = (c.elements[index(&c, "Ld")].a, c.elements[index(&c, "Ed")].b);
    let v: Vec<f64> = (w.voltage(p).iter().zip(&w.voltage(n)))
        .map(|(a, b)| a - b)
        .collect();
    for (k, a) in angles.iter().enumerate() {
        let from = k as f64 * 0.06 + 0.035;
        let mean = w.integrate(&v, None, from, from + 0.02) / 0.02;
        assert_close(mean, v_d0 * a.cos(), 0.0, 1e-4 * v_d0);
    }
}

/// Physics: no current through an inductor jumps. While the line commutates, two thyristors of a bridge
/// come close to their switching point together, and none of them may block before its own current ends.
#[test]
fn no_inductor_current_jumps_when_a_thyristor_blocks() {
    for degrees in (6..=126).step_by(4) {
        let alpha = f64::from(degrees).to_radians();
        let l = Load {
            r: 5.76,
            l: 1.3e-2,
            e: -134.0,
            i0: 0.0,
        };
        let c = bridge_1ph(325.0, 4.7e-5, alpha, (0.0, 1e-3, 1.5e-4), &l);
        let w = steady(&c).waveforms;
        for name in ["Ls", "Ld"] {
            let i = &w.element_currents[index(&c, name)];
            let peak = i.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            for k in 1..i.len() {
                let jump = (i[k] - i[k - 1]).abs();
                assert!(
                    w.times[k] > w.times[k - 1] || jump < 1e-3 * peak,
                    "{name} at α = {degrees}°: {jump} A of {peak} A at {} s",
                    w.times[k]
                );
            }
        }
    }
}

/// A run that goes on from the end of another one starts with blocked thyristors, and values out of
/// range are errors.
#[test]
fn invalid_thyristors_are_errors() {
    let make = |v: f64, r_on: f64, r_off: f64, t_q: f64, width: f64| {
        let mut c = Circuit::new();
        let a = c.add_node("a");
        c.voltage_source("V", a, G, sine(10.0, 0.0));
        let k = c.add_node("k");
        c.thyristor(
            "T",
            a,
            k,
            v,
            r_on,
            r_off,
            t_q,
            Pwm::firing(F, 0.0, -0.1, width),
        )
        .resistor("R", k, G, 1.0);
        c.switching_transient(&SwitchingOptions::new(0.02, 1e-4), None)
    };
    assert!(make(0.8, 1e-3, 1e6, 1e-4, 0.5).is_ok());
    for bad in [
        make(-0.1, 1e-3, 1e6, 0.0, 0.5),
        make(0.8, 1e-3, 1e-3, 0.0, 0.5),
        make(0.8, 1e-3, 1e6, -1.0, 0.5),
        make(0.8, 1e-3, 1e6, f64::NAN, 0.5),
        make(0.8, 1e-3, 1e6, 0.0, 7.0),
        make(0.8, 1e-3, 1e6, 0.0, 0.0),
    ] {
        assert!(matches!(bad, Err(Error::InvalidParameter(_))));
    }
}
