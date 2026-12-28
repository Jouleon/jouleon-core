//! Saturable inductors and voltage-dependent capacitors in the switching transient, against
//! references that do not use the solver: closed forms in flux and charge, quadrature of the separated
//! differential equation, and a Runge-Kutta integration written here (jouleon/jouleon#423, #424).

use jouleon_core::circuit::losses::circuit_losses;
use jouleon_core::circuit::{
    periodic_steady_state, Circuit, NodeId, PeriodicMode, PeriodicOptions, Pwm, ReactiveCurve,
    SwitchingOptions, SwitchingResult, Waveform,
};
use jouleon_core::passives::DcBiasDerating;
use jouleon_core::Error;

const GND: NodeId = NodeId::GROUND;

fn dc(value: f64) -> Waveform {
    Waveform::Dc { value }
}

fn close(what: &str, a: f64, b: f64, rel: f64) {
    assert!((a - b).abs() <= rel * b.abs(), "{what}: {a} != {b}");
}

/// ψ(i) = L_s·i + Ψ·tanh(i/I) of the tests.
const L_S: f64 = 5e-6;
const PSI: f64 = 1.5e-3;
const I_K: f64 = 15.0;

fn psi(i: f64) -> f64 {
    L_S * i + PSI * (i / I_K).tanh()
}

fn l_inc(i: f64) -> f64 {
    L_S + PSI / I_K / (i / I_K).cosh().powi(2)
}

/// Table of ψ with `n` points to 90 A.
fn tanh_curve(n: usize) -> ReactiveCurve {
    let x: Vec<f64> = (1..=n).map(|k| 90.0 * k as f64 / n as f64).collect();
    let y: Vec<f64> = x.iter().map(|&i| psi(i)).collect();
    ReactiveCurve::symmetric(&x, &y).unwrap()
}

/// ∫ f from a to b, composite Simpson.
fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    let h = (b - a) / (2 * n) as f64;
    let mut s = f(a) + f(b);
    for k in 1..2 * n {
        s += f(a + k as f64 * h) * if k % 2 == 1 { 4.0 } else { 2.0 };
    }
    s * h / 3.0
}

fn bisect(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    let up = f(hi) > 0.0;
    for _ in 0..200 {
        let m = 0.5 * (lo + hi);
        if (f(m) > 0.0) == up {
            hi = m;
        } else {
            lo = m;
        }
    }
    0.5 * (lo + hi)
}

fn run(c: &Circuit, t: f64, steps: f64, rel_tol: f64) -> SwitchingResult {
    let mut o = SwitchingOptions::new(t, t / steps);
    o.rel_tol = rel_tol;
    c.switching_transient(&o, None).unwrap()
}

/// A voltage step on R and the coil: V − R·i = L(i)·di/dt, so t(i) = ∫ L(i′)/(V − R·i′) di′.
#[test]
fn step_on_a_resistor_and_a_saturating_coil() {
    let (v, r) = (50.0, 1.0);
    let mut c = Circuit::new();
    let [a, b] = ["a", "b"].map(|n| c.add_node(n));
    c.voltage_source("V", a, GND, dc(v))
        .resistor("R", a, b, r)
        .saturable_inductor("L", b, GND, tanh_curve(300), 0.0);
    let res = run(&c, 150e-6, 100.0, 1e-6);
    let i = res.current(&c, "L").unwrap();
    for want in [2.0, 10.0, 20.0, 30.0, 40.0, 48.0] {
        let t = simpson(|i| l_inc(i) / (v - r * i), 0.0, want, 2000);
        close(&format!("i at {t} s"), res.value_at(i, t), want, 2e-3);
    }
    // A linear coil with the inductance at 0 A is far away behind the knee.
    let t = simpson(|i| l_inc(i) / (v - r * i), 0.0, 40.0, 2000);
    let linear = v / r * (1.0 - (-t * r / l_inc(0.0)).exp());
    assert!(linear < 32.0, "{linear}");
}

/// Constant voltage without resistance: the flux is V·t whatever the characteristic, so the current is
/// ψ⁻¹(V·t), exactly in the table and with the peak behind the knee.
#[test]
fn the_flux_is_the_volt_seconds() {
    let curve = ReactiveCurve::symmetric(&[10.0, 60.0], &[1e-3, 1.25e-3]).unwrap();
    let mut c = Circuit::new();
    let a = c.add_node("a");
    c.voltage_source("V", a, GND, dc(100.0))
        .saturable_inductor("L", a, GND, curve, 0.0);
    // Few steps: the knee lies inside one of them, and the current is still resolved.
    let res = run(&c, 12e-6, 4.0, 1e-4);
    let i = res.current(&c, "L").unwrap();
    for (t, want) in [(5e-6, 5.0), (10e-6, 10.0), (11e-6, 30.0), (12e-6, 50.0)] {
        assert!((res.value_at(i, t) - want).abs() < 0.06, "{t}");
    }
    close("peak", *i.last().unwrap(), 50.0, 1e-10);
    // Energy from the source: ∫ i dψ = ½·10 A·1 mWb + ½·(10 + 50) A·0.2 mWb = 11 mJ.
    let p = circuit_losses(&c, &res, (0.0, 12e-6), &[], &[])
        .unwrap()
        .power;
    close("stored", p.p_stored * 12e-6, 11e-3, 1e-9);
    assert!((p.p_sources - p.p_stored).abs() < 2e-3 * p.p_stored);
}

/// A constant current into a derated ceramic capacitor: after a full swing the charge I·t is the
/// integral of the table.
#[test]
fn the_charge_over_a_full_swing_is_the_integral_of_the_table() {
    // C/C_nom over the voltage; trapezoids: 10·(1+0.8)/2 + 15·(0.8+0.35)/2 + 25·(0.35+0.15)/2 V.
    let table = DcBiasDerating {
        v: vec![0.0, 10.0, 25.0, 50.0],
        ratio: vec![1.0, 0.8, 0.35, 0.15],
    };
    let c_nom = 10e-6;
    let q = c_nom * (9.0 + 8.625 + 6.25);
    let mut c = Circuit::new();
    let a = c.add_node("a");
    let curve = ReactiveCurve::from_derating(c_nom, &table).unwrap();
    c.current_source("I", GND, a, dc(2.0))
        .nonlinear_capacitor("C", a, GND, curve, 0.0);
    let t = q / 2.0;
    for (steps, tol) in [(3.0, 1e-3), (50.0, 1e-6)] {
        let res = run(&c, t, steps, tol);
        close("50 V", res.final_state[0], 50.0, 1e-9);
        // In between, 9 V·C_nom at 10 V: between two points the waveform may leave the curve by
        // 10·rel_tol of the largest voltage.
        let v = res.voltage(a);
        let at_10 = res.value_at(&v, 9.0 * c_nom / 2.0);
        assert!((at_10 - 10.0).abs() < 10.0 * tol * 50.0, "{at_10} V");
    }
    // Back to 0 with the reversed current: the charge is a function of the voltage.
    c.elements[0].kind = jouleon_core::circuit::ElementKind::CurrentSource(dc(-2.0));
    let back = c
        .switching_transient(&SwitchingOptions::new(t, t / 50.0), Some(&[50.0]))
        .unwrap();
    assert!(back.final_state[0].abs() < 1e-8);
}

/// A lossless loop of a coil and a non-linear capacitor keeps its energy ½·L·i² + ∫ v dq.
#[test]
fn a_loop_of_coil_and_capacitor_keeps_its_energy() {
    let table = DcBiasDerating {
        v: vec![0.0, 20.0, 60.0],
        ratio: vec![1.0, 0.7, 0.2],
    };
    let curve = ReactiveCurve::from_derating(1e-6, &table).unwrap();
    let e_0 = curve.energy(60.0);
    let mut c = Circuit::new();
    let a = c.add_node("a");
    c.nonlinear_capacitor("C", a, GND, curve, 60.0)
        .saturable_inductor("L", a, GND, tanh_curve(300), 0.0);
    let mut o = SwitchingOptions::new(300e-6, 0.5e-6);
    o.rel_tol = 1e-7;
    let res = c.switching_transient(&o, None).unwrap();
    let e = |k: usize| {
        let x = |j: usize| -> f64 {
            if j == 0 {
                res.node_voltages[0][k]
            } else {
                res.element_currents[1][k]
            }
        };
        (0..2)
            .map(|j| c.elements[j].kind.stored_energy(x(j)).unwrap())
            .sum::<f64>()
    };
    let n = res.times.len();
    for k in (0..n).step_by(n / 50) {
        close("energy", e(k), e_0, 2e-3);
    }
    // It swings: the voltage reaches the start value with the opposite sign.
    let v_min = res.voltage(a).into_iter().fold(0.0, f64::min);
    close("swing", v_min, -60.0, 5e-3);
}

fn boost(flux: ReactiveCurve, r: f64) -> Circuit {
    let mut c = Circuit::new();
    let [a, sw, o] = ["in", "sw", "out"].map(|n| c.add_node(n));
    c.voltage_source("V", a, GND, dc(100.0))
        .saturable_inductor("L", a, sw, flux, 12.0)
        .switch("S", sw, GND, 0.0, 1e7, Pwm::new(50e3, 0.5))
        .diode("D", sw, o, 0.0, 1e7, 0.0)
        .capacitor("C", o, GND, 200e-6, 200.0)
        .resistor("R", o, GND, r);
    c
}

/// A lossless boost converter with the current peak behind the knee. While the switch is on the flux
/// rises by V_in·D·T; the flux is a straight line in both intervals, so the mean current is the mean over
/// the flux. Both give the valley and the peak without the solver.
#[test]
fn boost_coil_beyond_the_knee_has_the_expected_peak() {
    let r = 25.0;
    let c = boost(tanh_curve(300), r);
    let mut o = PeriodicOptions::new(PeriodicMode::Shooting, 20e-6 / 200.0);
    o.ss_tol = 1e-6;
    let s = periodic_steady_state(&c, 20e-6, None, &o).unwrap();
    let i = s.waveforms.current(&c, "L").unwrap();
    let (valley, peak) = i
        .iter()
        .fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));

    let d_psi = 100.0 * 0.5 * 20e-6;
    let i_in = 200.0 * 200.0 / r / 100.0;
    let top = |low: f64| bisect(|i| psi(i) - psi(low) - d_psi, low, 1e3);
    let mean = |low: f64| simpson(|i| i * l_inc(i), low, top(low), 400) / d_psi;
    let low = bisect(|x| mean(x) - i_in, 0.0, i_in);
    let high = top(low);
    close("valley", valley, low, 5e-3);
    close("peak", peak, high, 5e-3);
    // A coil with the inductance at 0 A would have a peak of 16 A + ½·ΔΨ/L(0) = 20.8 A.
    let linear = i_in + 0.5 * d_psi / l_inc(0.0);
    assert!(high > 1.25 * linear, "{high} A, linear {linear} A");
    close("output", s.x0[1], 200.0, 5e-3);
}

/// Output filter of a buck converter with derated ceramic capacitors: the ripple and the mean voltage
/// against a Runge-Kutta integration of dψ/dt and dq/dt in this test.
#[test]
fn output_ripple_with_derated_ceramics() {
    let (v_in, d, t_p, l, r) = (48.0, 0.25, 2e-6, 2.2e-6, 1.2);
    let table = DcBiasDerating {
        v: vec![0.0, 6.0, 12.0, 25.0],
        ratio: vec![1.0, 0.72, 0.45, 0.2],
    };
    let c_nom = 40e-6;
    let mut c = Circuit::new();
    let [p, sw, o] = ["p", "sw", "out"].map(|n| c.add_node(n));
    let g = Pwm::new(1.0 / t_p, d);
    c.voltage_source("V", p, GND, dc(v_in))
        .switch("S1", p, sw, 1e-6, 1e8, g.clone())
        .switch("S2", sw, GND, 1e-6, 1e8, g.complement())
        .inductor("L", sw, o, l, 10.0)
        .nonlinear_capacitor(
            "C",
            o,
            GND,
            ReactiveCurve::from_derating(c_nom, &table).unwrap(),
            12.0,
        )
        .resistor("R", o, GND, r);
    let mut opts = PeriodicOptions::new(PeriodicMode::Shooting, t_p / 400.0);
    opts.rel_tol = 1e-6;
    let s = periodic_steady_state(&c, t_p, None, &opts).unwrap();
    let v = s.waveforms.voltage(o);
    let range = |v: &[f64]| {
        let r = v
            .iter()
            .fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        r.1 - r.0
    };

    // C(v) by linear interpolation of the table, x = (i, v), 4000 steps per period.
    let cap = |v: f64| {
        let k = table.v.iter().rposition(|&x| x <= v).unwrap().min(2);
        let u = (v - table.v[k]) / (table.v[k + 1] - table.v[k]);
        c_nom * (table.ratio[k] + u * (table.ratio[k + 1] - table.ratio[k]))
    };
    let f = |x: [f64; 2], u: f64| [(u - x[1]) / l, (x[0] - x[1] / r) / cap(x[1])];
    let n = 4000;
    let h = t_p / f64::from(n);
    let mut x = [s.x0[0], s.x0[1]];
    let mut wave = Vec::new();
    for period in 0..400 {
        for k in 0..n {
            let u = if k < n / 4 { v_in } else { 0.0 };
            let add = |a: [f64; 2], b: [f64; 2], s: f64| [a[0] + s * b[0], a[1] + s * b[1]];
            let k1 = f(x, u);
            let k2 = f(add(x, k1, h / 2.0), u);
            let k3 = f(add(x, k2, h / 2.0), u);
            let k4 = f(add(x, k3, h), u);
            for j in 0..2 {
                x[j] += h / 6.0 * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
            }
            if period == 399 {
                wave.push(x[1]);
            }
        }
    }
    let want = range(&wave);
    close("ripple", range(&v), want, 5e-3);
    close("start current", s.x0[0], x[0], 2e-3);
    close("start voltage", s.x0[1], x[1], 1e-3);
    // The nominal capacitance promises less than half of it.
    let nominal = (v_in - 12.0) * d * t_p / l * t_p / (8.0 * c_nom);
    assert!(want > 2.0 * nominal, "{want} V, nominal {nominal} V");
}

/// Capacitors directly in parallel and at a source, coils directly in series: the laws between the
/// states use the incremental values.
#[test]
fn loops_of_capacitors_and_cut_sets_of_coils() {
    // q = C·v below 10 V, C/4 above; in parallel with C: 2 A charge both to 20 V in
    // (2·10 + (1/4 + 1)·10)·C/2 s.
    let farad = 1e-6;
    let knee = ReactiveCurve::symmetric(&[10.0, 30.0], &[10.0 * farad, 15.0 * farad]).unwrap();
    let mut c = Circuit::new();
    let a = c.add_node("a");
    c.current_source("I", GND, a, dc(2.0))
        .capacitor("C1", a, GND, farad, 0.0)
        .nonlinear_capacitor("C2", a, GND, knee.clone(), 0.0);
    let t = 32.5 * farad / 2.0;
    let res = run(&c, t, 40.0, 1e-5);
    close("20 V", res.final_state[0], 20.0, 1e-9);
    close("equal", res.final_state[1], res.final_state[0], 1e-9);
    let i = res.current(&c, "C2").unwrap();
    close("share", res.value_at(i, 0.5 * t), 1.0, 1e-6);
    close(
        "share above 10 V",
        *i.last().unwrap(),
        2.0 * 0.25 / 1.25,
        1e-6,
    );

    // At a source with the ramp 1 V/µs: i = C(v)·1 V/µs.
    let mut c = Circuit::new();
    let a = c.add_node("a");
    let ramp = Waveform::Pwl {
        points: vec![(0.0, 0.0), (20e-6, 20.0)],
    };
    c.voltage_source("V", a, GND, ramp)
        .nonlinear_capacitor("C", a, GND, knee, 0.0);
    let res = run(&c, 20e-6, 100.0, 1e-5);
    let i = res.current(&c, "C").unwrap();
    close("below", res.value_at(i, 5e-6), 1.0, 1e-6);
    close("above", res.value_at(i, 15e-6), 0.25, 1e-6);

    // Two coils in series: ψ₁(i) + ψ₂(i) = V·t.
    let curve = ReactiveCurve::symmetric(&[10.0, 60.0], &[1e-3, 1.25e-3]).unwrap();
    let mut c = Circuit::new();
    let [a, m] = ["a", "m"].map(|n| c.add_node(n));
    c.voltage_source("V", a, GND, dc(100.0))
        .saturable_inductor("L1", a, m, curve, 0.0)
        .inductor("L2", m, GND, 20e-6, 0.0);
    // To 30 A: 1.1 mWb + 0.6 mWb.
    let res = run(&c, 17e-6, 100.0, 1e-5);
    close("30 A", res.final_state[0], 30.0, 1e-6);
    close("same", res.final_state[1], res.final_state[0], 1e-9);
    let v = res.voltage(m);
    close("divider", res.value_at(&v, 6e-6), 100.0 / 6.0, 1e-4);
    close("divider behind", *v.last().unwrap(), 80.0, 1e-4);
}

/// Capacitors of different voltages connected at t = 0 share the charge.
#[test]
fn unequal_capacitors_share_the_charge() {
    // q₂ = v below 10 V, then a slope of 1/4 (µC, V); 20 V on 1 µF and 0 V on it: 20 µC at v with
    // v + 10 + (v − 10)/4 = 20 → v = 10.
    let knee = ReactiveCurve::symmetric(&[8.0, 40.0], &[8e-6, 16e-6]).unwrap();
    let mut c = Circuit::new();
    let a = c.add_node("a");
    c.capacitor("C1", a, GND, 1e-6, 20.0)
        .nonlinear_capacitor("C2", a, GND, knee, 0.0)
        .resistor("R", a, GND, 1e6);
    let res = run(&c, 1e-6, 100.0, 1e-5);
    assert!(res.start_redistributed);
    // v + 8 + (v − 8)/4 = 20 → v = 11.2 V.
    close("shared", res.voltage(a)[0], 11.2, 1e-6);
}

/// Shooting with the matrices of the switching states and segments (more than 8 states) and brute force
/// find the same steady state.
#[test]
fn the_period_map_of_many_states_agrees_with_brute_force() {
    let mut c = boost(tanh_curve(40), 25.0);
    // Input filter and a ladder at the output: 10 states.
    let a = c.node("in").unwrap();
    let mut from = c.node("out").unwrap();
    let s = c.add_node("s");
    c.elements[0].a = s;
    c.resistor("Rs", s, a, 0.02)
        .capacitor("Ci", a, GND, 40e-6, 100.0);
    for k in 0..6 {
        let n = c.add_node(&format!("n{k}"));
        c.resistor(&format!("Rl{k}"), from, n, 0.05).capacitor(
            &format!("Cl{k}"),
            n,
            GND,
            2e-6,
            200.0,
        );
        from = n;
    }
    c.elements[4].kind = jouleon_core::circuit::ElementKind::Capacitor { c: 5e-6, v0: 200.0 };
    let find = |mode: PeriodicMode| {
        let mut o = PeriodicOptions::new(mode, 20e-6 / 200.0);
        o.ss_tol = 1e-7;
        periodic_steady_state(&c, 20e-6, None, &o).unwrap()
    };
    let (fast, slow) = (find(PeriodicMode::Shooting), find(PeriodicMode::BruteForce));
    for (a, b) in fast.x0.iter().zip(&slow.x0) {
        assert!((a - b).abs() < 1e-3 * b.abs().max(1.0), "{a} {b}");
    }
    assert!(
        fast.period_integrations < 30,
        "{} periods",
        fast.period_integrations
    );
    // Its linear circuit has the inductance at the mean current of about 16 A.
    let mut o = PeriodicOptions::new(PeriodicMode::Shooting, 20e-6 / 200.0);
    o.ss_tol = 1e-7;
    let lin = c
        .linearized_in_steady_state(20e-6, &o, &mut |_| jouleon_core::circuit::Control::Continue)
        .unwrap();
    let l = lin.elements[1].kind.incremental(0.0).unwrap();
    close("L at 16 A", l, l_inc(16.0), 0.1);
}

#[test]
fn analyses_for_linear_circuits_refuse_and_linearized_helps() {
    let mut c = Circuit::new();
    let [a, b] = ["a", "b"].map(|n| c.add_node(n));
    c.voltage_source("V", a, GND, dc(1.0))
        .resistor("R", a, b, 1.0)
        .saturable_inductor("L", b, GND, tanh_curve(300), 30.0);
    let refused = c.dc_operating_point().unwrap_err();
    assert!(matches!(&refused, Error::InvalidParameter(m) if m.contains("L: ")));
    assert!(c.ac_analysis(&[], &[1e3]).is_err());
    let lin = c.linearized(None).unwrap();
    assert!(lin.dc_operating_point().is_ok());
    close(
        "L at 30 A",
        lin.elements[2].kind.incremental(0.0).unwrap(),
        l_inc(30.0),
        0.02,
    );
    assert!(c.linearized(Some(&[1.0, 2.0])).is_err());
    // A bad table is reported with the name of the element.
    let bad = ReactiveCurve {
        x: vec![0.0, 1.0],
        y: vec![1.0, 1.0],
    };
    c.saturable_inductor("L2", b, GND, bad, 0.0);
    let e = c.validate().unwrap_err();
    assert!(matches!(&e, Error::InvalidParameter(m) if m.starts_with("L2")));
}
