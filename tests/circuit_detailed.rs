//! Verification of the detailed transient (`circuit::detailed`): closed forms for the device
//! models and the integration, charge and energy balances, and the double-pulse edges of the
//! same bridge in ngspice (`tests/ngspice/double_pulse.py`).

use jouleon_core::circuit::detailed::{
    transfer_from_points, CapacitanceCurve, CapacitancePoint, DetailWindow, DetailedCircuit,
    DetailedOptions, DeviceStart, DiodeModel, DoublePulse, Freewheel, GateDrive, GateSignal,
    MosfetModel, Package, Recovery, RecoveryPoint, WindowDevice, WindowDeviceKind,
};
use jouleon_core::circuit::{
    Circuit, Control, ElementKind, NodeId, Pwm, SwitchingOptions, SwitchingResult, Waveform,
};
use jouleon_core::Error;

const GND: NodeId = NodeId::GROUND;

fn close(got: f64, want: f64, rel: f64, what: &str) {
    assert!(
        (got - want).abs() <= rel * want.abs(),
        "{what}: got {got:e}, want {want:e} (rel {rel:e})"
    );
}

fn dc(value: f64) -> Waveform {
    Waveform::Dc { value }
}

fn curve(c0: f64, c1: f64, v1: f64) -> CapacitanceCurve {
    CapacitanceCurve {
        points: vec![(0.0, c0), (v1, c1)],
    }
}

/// The 40 mΩ device of `tests/ngspice/double_pulse.py` (invented round values).
fn reference_mosfet() -> MosfetModel {
    MosfetModel {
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
    }
}

fn reference_bridge() -> DoublePulse {
    let package = Package {
        l_d: 3e-9,
        l_s: 5e-9,
        l_g: 4e-9,
        kelvin_source: true,
    };
    let drive = GateDrive {
        v_on: 15.0,
        v_off: -4.0,
        r_g_on: 10.0,
        r_g_off: 10.0,
        t_edge: 5e-9,
    };
    let m = reference_mosfet();
    DoublePulse {
        v_bus: 400.0,
        i_load: 30.0,
        t_j: 25.0,
        dut: m.clone(),
        package,
        drive,
        freewheel: Freewheel::Mosfet {
            model: Box::new(m),
            package,
            drive,
        },
        l_loop: 12e-9,
        r_loop: 0.1,
        c_load: 0.0,
        t_window: 400e-9,
        rel_tol: 1e-5,
    }
}

/// The HEMT case of `tests/ngspice/double_pulse.py` (invented round values).
fn hemt_bridge() -> DoublePulse {
    let m = MosfetModel {
        v_th: 1.8,
        v_th_tc: 0.0,
        k: 12.0,
        alpha: 1.4,
        mobility_exp: 0.0,
        lambda: 0.002,
        dibl: 0.0,
        v_smooth: 0.1,
        v_gs_on: 6.0,
        r_ds_on_25: 0.050,
        r_ds_on_tc: 0.0,
        c_gs: 0.25e-9,
        c_gd: curve(0.04e-9, 0.002e-9, 50.0),
        c_ds: curve(0.3e-9, 0.06e-9, 150.0),
        r_g_int: 1.0,
        body: None,
    };
    let package = Package {
        l_d: 1e-9,
        l_s: 0.2e-9,
        l_g: 1e-9,
        kelvin_source: false,
    };
    let drive = GateDrive {
        v_on: 6.0,
        v_off: -3.0,
        r_g_on: 10.0,
        r_g_off: 4.0,
        t_edge: 5e-9,
    };
    DoublePulse {
        i_load: 15.0,
        dut: m.clone(),
        package,
        drive,
        freewheel: Freewheel::Mosfet {
            model: Box::new(m),
            package,
            drive,
        },
        l_loop: 4e-9,
        ..reference_bridge()
    }
}

// --- device models ---

#[test]
fn channel_has_the_datasheet_on_resistance_and_saturation_current() {
    let m = reference_mosfet();
    for t_j in [-40.0, 25.0, 150.0] {
        let r = 0.040 * (1.0 + 0.005 * (t_j - 25.0));
        for v in [1e-6, -1e-6] {
            let i = m.channel_current(15.0, v, t_j).unwrap();
            // Terms of order λ·v and v/V_DSsat: far below 1e-6 at 1 µV.
            close(v / i, r, 1e-6, "R_DS(on)");
        }
    }
    // Saturation: I = k·(V_GS − V_th)^α·(1 + λ·V_DS); the soft-plus adds e^(−25)·0.2 V at 5 V
    // overdrive, i.e. nothing.
    let i = m.channel_current(10.0, 100.0, 25.0).unwrap();
    close(i, 6.0 * 5f64.powf(1.6) * 1.3, 1e-9, "saturation current");
    // DIBL: the threshold is 100 V · 4 mV/V lower, the slope at V_DS → 0 stays 1/R_DS(on).
    let d = MosfetModel {
        dibl: 0.004,
        ..m.clone()
    };
    let i = d.channel_current(10.0, 100.0, 25.0).unwrap();
    close(i, 6.0 * 5.4f64.powf(1.6) * 1.3, 1e-9, "current with DIBL");
    let i = d.channel_current(15.0, 1e-6, 25.0).unwrap();
    close(1e-6 / i, 0.040, 1e-6, "R_DS(on) with DIBL");
    // Third quadrant: drain and source change roles, I(V_GS, V_DS) = −I(V_GD, V_SD).
    let a = m.channel_current(6.0, -3.0, 25.0).unwrap();
    let b = m.channel_current(9.0, 3.0, 25.0).unwrap();
    close(-a, b, 1e-12, "role change");
}

#[test]
fn transfer_points_are_met() {
    // Square law: √I is linear in V_GS; (6 V, 9 A), (8 V, 25 A) → √I = 3, 5: V_th = 3 V, k = 1.
    let (v_th, k) = transfer_from_points(2.0, (6.0, 9.0), (8.0, 25.0)).unwrap();
    close(v_th, 3.0, 1e-12, "V_th");
    close(k, 1.0, 1e-12, "k");
    assert!(transfer_from_points(2.0, (8.0, 25.0), (6.0, 9.0)).is_err());
    assert!(transfer_from_points(2.5, (6.0, 9.0), (8.0, 25.0)).is_err());
}

/// Below the threshold voltage the channel is off, above it conducts, hot and with DIBL too.
#[test]
fn threshold_voltage_is_where_the_channel_opens() {
    let mut m = reference_mosfet();
    m.dibl = 2e-3;
    for (v_ds, t_j) in [(10.0, 25.0), (800.0, 25.0), (800.0, 150.0)] {
        let v_th = m.threshold_voltage(v_ds, t_j);
        let i = |v_gs: f64| m.channel_current(v_gs, v_ds, t_j).unwrap();
        // Five widths (0.2 V) of the rounded corner below it: (0.2·e⁻⁵)^1.6 = 3e-5.
        assert!(i(v_th - 1.0) < 1e-4 * i(v_th + 1.0), "{v_ds} V, {t_j} °C");
        assert!(i(v_th + 0.3) > 1e-2 * i(v_th + 1.0), "{v_ds} V, {t_j} °C");
    }
    let shift = m.threshold_voltage(10.0, 25.0) - m.threshold_voltage(810.0, 25.0);
    close(shift, 1.6, 1e-12, "DIBL");
}

#[test]
fn capacitance_curve_integrals() {
    // C falls linearly from 1 nF at 0 V to 0.2 nF at 10 V, then constant.
    let c = curve(1e-9, 0.2e-9, 10.0);
    close(c.c(5.0).unwrap(), 0.6e-9, 1e-12, "C");
    // Trapezoid 0…10 V plus a rectangle 10…50 V; below 0 V the first value holds.
    close(c.charge(50.0).unwrap(), 6e-9 + 8e-9, 1e-12, "Q");
    close(c.charge(-5.0).unwrap(), -5e-9, 1e-12, "Q < 0");
    // ∫ v·(1 − 0.08·v) dv nF over 0…10 = 50 − 80/3; + 0.1·(2500 − 100).
    close(
        c.energy(50.0).unwrap(),
        (50.0 - 80.0 / 3.0 + 240.0) * 1e-9,
        1e-12,
        "E",
    );
    close(c.energy(-5.0).unwrap(), 12.5e-9, 1e-12, "E < 0");
    let empty = CapacitanceCurve { points: vec![] };
    assert!(empty.validate("c").is_err());
    // No panic and no NaN on bad input.
    assert!(empty.c(1.0).is_err() && empty.charge(1.0).is_err() && empty.energy(1.0).is_err());
    assert!(c.c(f64::NAN).is_err() && c.charge(f64::INFINITY).is_err());
    assert!(c.energy(1e200).is_err());
    let mut m = reference_mosfet();
    assert!(m.channel_current(1e200, 1e200, 25.0).is_err());
    assert!(m.e_oss(f64::NAN).is_err());
    m.c_ds = empty;
    assert!(m.q_oss(1.0).is_err() && m.e_oss(1.0).is_err());
}

#[test]
fn datasheet_capacitances_are_split() {
    let mut m = reference_mosfet();
    let row = |v_ds, c_iss, c_oss, c_rss| CapacitancePoint {
        v_ds,
        c_iss,
        c_oss,
        c_rss,
    };
    m.set_datasheet_capacitances(&[row(0.0, 3e-9, 2e-9, 1e-9), row(100.0, 2.5e-9, 3e-10, 1e-10)])
        .unwrap();
    close(m.c_gs, 2.4e-9, 1e-12, "C_GS");
    close(m.c_gd.c(0.0).unwrap(), 1e-9, 1e-12, "C_GD");
    close(m.c_ds.c(100.0).unwrap(), 2e-10, 1e-12, "C_DS");
    // Q_oss = ∫ C_oss of the linear curve = (2 + 0.3)/2 nF·100 V.
    close(m.q_oss(100.0).unwrap(), 1.15e-7, 1e-12, "Q_oss");
    assert!(m
        .set_datasheet_capacitances(&[row(0.0, 3e-9, 1e-9, 2e-9)])
        .is_err());
    assert!(m.set_datasheet_capacitances(&[]).is_err());
    assert!(m
        .set_datasheet_capacitances(&[row(-5.0, 3e-9, 2e-9, 1e-9)])
        .is_err());
}

#[test]
fn static_voltage_inverts_the_characteristics() {
    let m = reference_mosfet();
    let (v, i_b) = m.static_v_ds(30.0, 15.0, 100.0).unwrap();
    close(
        m.channel_current(15.0, v, 100.0).unwrap(),
        30.0,
        1e-9,
        "forward",
    );
    assert!(i_b < 1e-12, "{i_b}");
    // Gate off: the body diode carries everything, v = V_F0 + r_F·i (corner far below).
    let (v, i_b) = m.static_v_ds(-30.0, -4.0, 25.0).unwrap();
    close(-v, 2.5 + 0.02 * 30.0, 1e-6, "body diode");
    close(i_b, 30.0, 1e-9, "body diode current");
    // Gate on in reverse: the channel takes the current.
    let (v, i_b) = m.static_v_ds(-10.0, 15.0, 25.0).unwrap();
    assert!(-v < 0.41 && i_b < 1e-9, "{v} {i_b}");
    let mut hemt = reference_mosfet();
    (hemt.body, hemt.lambda) = (None, 0.0);
    assert!(hemt.static_v_ds(1000.0, 7.0, 25.0).is_err());
    // Without a body diode the off device conducts in reverse once V_GD passes the threshold:
    // −v ≈ V_th − V_GS plus the overdrive.
    let (v, i_b) = hemt.static_v_ds(-10.0, -4.0, 25.0).unwrap();
    assert!(-v > 9.0 && -v < 11.0 && i_b == 0.0, "{v}");
}

// --- integration ---

/// Series RLC discharge: closed form of the damped oscillation, and the order of the method.
#[test]
fn rlc_ringdown_matches_the_closed_form() {
    let (r, l, c, v0) = (0.5f64, 20e-9f64, 200e-12f64, 100.0f64);
    let mut ckt = Circuit::new();
    let a = ckt.add_node("a");
    let b = ckt.add_node("b");
    ckt.capacitor("C", a, GND, c, v0)
        .inductor("L", a, b, l, 0.0)
        .resistor("R", b, GND, r);
    let t_stop = 100e-9;
    let (alpha, w0) = (r / (2.0 * l), 1.0 / (l * c).sqrt());
    let wd = (w0 * w0 - alpha * alpha).sqrt();
    let exact = |t: f64| v0 * (-alpha * t).exp() * ((wd * t).cos() + alpha / wd * (wd * t).sin());
    let error = |rel_tol: f64| {
        let mut o = DetailedOptions::new(0.0, t_stop);
        (o.rel_tol, o.abs_tol_v, o.abs_tol_i) = (rel_tol, 1e-9, 1e-9);
        let res = DetailedCircuit::new(ckt.clone()).run(&o).unwrap();
        let e = res
            .times
            .iter()
            .zip(&res.node_voltages[0])
            .skip(1)
            .map(|(t, v)| (v - exact(*t)).abs())
            .fold(0.0, f64::max);
        (e, res.steps_accepted as f64)
    };
    let (e1, n1) = error(1e-5);
    let (e2, n2) = error(1e-7);
    assert!(e2 < 2e-2, "error {e2} V of 100 V at rel_tol 1e-7");
    // Order 2 of TR-BDF2: the error falls with the square of the step count.
    let order = (e1 / e2).ln() / (n2 / n1).ln();
    assert!((1.8..2.2).contains(&order), "order {order}");
}

/// The driver: resistances per state, a command inside a ramp, an edge before the start.
#[test]
fn gate_driver_follows_its_commands() {
    let mut m = reference_mosfet();
    m.c_gd = CapacitanceCurve::constant(0.0);
    let drive = GateDrive {
        v_on: 10.0,
        v_off: 0.0,
        r_g_on: 8.0,
        r_g_off: 3.0,
        t_edge: 1e-9,
    };
    let run = |edges: Vec<(f64, bool)>, t_stop: f64| {
        let mut c = Circuit::new();
        let d = c.add_node("d");
        c.resistor("R", d, GND, 1.0);
        let mut dc = DetailedCircuit::new(c);
        let signal = GateSignal {
            start_on: false,
            edges,
        };
        let p = Package::default();
        dc.mosfet(
            "Q",
            d,
            GND,
            &m,
            &p,
            &drive,
            &signal,
            25.0,
            DeviceStart::default(),
        )
        .unwrap();
        let mut o = DetailedOptions::new(0.0, t_stop);
        (o.rel_tol, o.abs_tol_v) = (1e-6, 1e-6);
        dc.run(&o)
    };
    // RC of the gate: τ = (8 + 2) Ω·2 nF = 20 ns on, (3 + 2) Ω·2 nF = 10 ns off. After a ramp of
    // length T the time t since its start gives v = V·(1 − (τ/T)·(e^(T/τ) − 1)·e^(−t/τ)).
    let r = run(vec![(10e-9, true), (150e-9, false)], 200e-9).unwrap();
    let v = &r.devices[0].v_gs;
    let lag = |t: f64, tau: f64| tau / 1e-9 * (1e-9 / tau).exp_m1() * (-t / tau).exp();
    close(
        r.value_at(v, 40e-9),
        10.0 * (1.0 - lag(30e-9, 20e-9)),
        1e-3,
        "v_gs on",
    );
    let v1 = 10.0 * (1.0 - lag(140e-9, 20e-9));
    // The rest v1 − 10 decays with the new time constant from the command on.
    let want = 10.0 * lag(20e-9, 10e-9) + (v1 - 10.0) * (-2.0f64).exp();
    close(r.value_at(v, 170e-9), want, 1e-3, "v_gs off");
    // A 0.5 ns command: the ramp turns round at half the voltage; the triangle of 5 V·0.5 ns
    // charges the gate by about ∫v dt/τ < 0.3 V and the gate goes back to 0.
    let r = run(vec![(10e-9, true), (10.5e-9, false)], 200e-9).unwrap();
    let v = &r.devices[0].v_gs;
    let peak = v.iter().copied().fold(0.0, f64::max);
    assert!(peak > 0.1 && peak < 0.5, "{peak}");
    assert!(v[v.len() - 1].abs() < 1e-3);
    assert!(matches!(
        run(vec![(-1e-9, true)], 200e-9),
        Err(Error::InvalidParameter(_))
    ));
}

/// A constant current into the output capacitance: t(v) = Q_oss(v)/I exactly, for any C(v).
#[test]
fn constant_current_charges_the_output_capacitance() {
    let mut m = reference_mosfet();
    m.c_gs = 1e-6; // holds the gate at 0 V, so C_GD sees V_DS (C_GD/C_GS < 4e-4)
    let mut c = Circuit::new();
    let d = c.add_node("d");
    c.current_source("I", GND, d, dc(2.0));
    let mut dut = DetailedCircuit::new(c);
    let drive = GateDrive {
        v_on: 15.0,
        v_off: 0.0,
        r_g_on: 1.0,
        r_g_off: 1.0,
        t_edge: 1e-9,
    };
    dut.mosfet(
        "Q",
        d,
        GND,
        &m,
        &Package::default(),
        &drive,
        &GateSignal::constant(false),
        25.0,
        DeviceStart::default(),
    )
    .unwrap();
    let res = dut.run(&DetailedOptions::new(0.0, 100e-9)).unwrap();
    let v = &res.devices[0].v_ds;
    for t in [10e-9, 30e-9, 60e-9, 100e-9] {
        let v_t = res.value_at(v, t);
        // 1e-3: the gate moves by up to 20 mV through C_GD, plus linear interpolation.
        close(m.q_oss(v_t).unwrap(), 2.0 * t, 1e-3, "Q_oss(v(t)) = I·t");
    }
    // The charging current is no heat; all energy is in the capacitance.
    let last = |y: &[f64]| y[y.len() - 1];
    assert!(last(&res.devices[0].e_heat).abs() < 1e-12);
    close(
        last(&res.devices[0].e_terminal),
        m.e_oss(last(v)).unwrap(),
        1e-3,
        "E_oss",
    );
}

/// Miller plateau of the turn-on with a constant load current and a constant C_GD. While v_ds
/// falls in saturation the gate stays at V_pl = V_th + (I/k)^(1/α), and the whole gate current
/// (V_drive − V_pl)/R_G flows through C_GD: dv_ds/dt = −(V_drive − V_pl)/(R_G·C_GD).
#[test]
fn miller_plateau_slope() {
    let mut m = reference_mosfet();
    (m.lambda, m.body) = (0.0, None);
    m.c_gd = CapacitanceCurve::constant(50e-12);
    m.c_ds = CapacitanceCurve::constant(1e-15);
    let (i, r_g) = (20.0, 100.0);
    let mut c = Circuit::new();
    let d = c.add_node("d");
    c.current_source("I", GND, d, dc(i));
    // Holds v_ds at 400 V like an ideal freewheeling diode until the channel takes the current.
    let bus = c.add_node("bus");
    c.voltage_source("V", bus, GND, dc(400.0));
    let clamp = DiodeModel {
        v_f0: 0.0,
        v_f0_tc: 0.0,
        r_f: 1e-3,
        r_f_tc: 0.0,
        v_smooth: 0.01,
        c_j: None,
        recovery: None,
    };
    let mut dc = DetailedCircuit::new(c);
    let on = DeviceStart {
        v_ds: -0.02,
        i_d: -i,
        i_body: i,
    };
    dc.diode("D", d, bus, &clamp, 25.0, on).unwrap();
    let drive = GateDrive {
        v_on: 15.0,
        v_off: 0.0,
        r_g_on: r_g - m.r_g_int,
        r_g_off: r_g - m.r_g_int,
        t_edge: 1e-9,
    };
    let signal = GateSignal {
        start_on: false,
        edges: vec![(5e-9, true)],
    };
    let start = DeviceStart {
        v_ds: 400.02,
        ..DeviceStart::default()
    };
    dc.mosfet(
        "Q",
        d,
        GND,
        &m,
        &Package::default(),
        &drive,
        &signal,
        25.0,
        start,
    )
    .unwrap();
    let res = dc.run(&DetailedOptions::new(0.0, 800e-9)).unwrap();
    let q = res.device("Q").unwrap();
    let at = |y: &[f64], level: f64| {
        let k = y.iter().position(|v| *v <= level).unwrap();
        res.times[k - 1]
            + (res.times[k] - res.times[k - 1]) * (y[k - 1] - level) / (y[k - 1] - y[k])
    };
    // The discharge current of C_GD itself (0.09 A of 20 A) adds to the channel current.
    let v_pl = 5.0 + (i / 6.0f64).powf(1.0 / 1.6);
    let slope = (15.0 - v_pl) / (r_g * 50e-12);
    let (t1, t2) = (at(&q.v_ds, 300.0), at(&q.v_ds, 100.0));
    close(res.value_at(&q.v_gs, 0.5 * (t1 + t2)), v_pl, 2e-3, "V_pl");
    close(200.0 / (t2 - t1), slope, 2e-3, "dv/dt");
}

/// The fitted recovery parameters give back the datasheet's I_RM and Q_rr when the diode is
/// commutated with the datasheet's di/dt.
#[test]
fn recovery_reproduces_its_test_point() {
    let p = RecoveryPoint {
        i_f: 50.0,
        di_dt: 1e9,
        q_rr: 400e-9,
        i_rm: 14.0,
    };
    let rec = Recovery::from_datasheet(&p).unwrap();
    let d = DiodeModel {
        v_f0: 1.0,
        v_f0_tc: 0.0,
        r_f: 0.005,
        r_f_tc: 0.0,
        v_smooth: 0.02,
        c_j: None,
        recovery: Some(rec),
    };
    // A stiff reverse voltage behind an inductance forces di/dt = V/L until the diode blocks.
    let (v_r, l) = (1000.0, 1000.0 / 1e9);
    let mut c = Circuit::new();
    let bus = c.add_node("bus");
    let k = c.add_node("k");
    c.voltage_source("V", bus, GND, dc(v_r))
        .inductor("L", bus, k, l, -p.i_f)
        // Takes the inductor current when the diode blocks (2 V while the diode conducts).
        .resistor("R", k, GND, 1e4);
    let mut ckt = DetailedCircuit::new(c);
    let start = DeviceStart {
        v_ds: -1.25,
        i_d: -p.i_f,
        i_body: p.i_f,
    };
    ckt.diode("D", GND, k, &d, 25.0, start).unwrap();
    let o = DetailedOptions::new(0.0, 0.3e-6);
    let res = ckt.run(&o).unwrap();
    let i = &res.device("D").unwrap().i_body;
    // The peak: the diode starts to block when i reaches −I_RM. di/dt falls by the diode drop
    // (1 V of 1000 V).
    let i_min = i.iter().copied().fold(f64::INFINITY, f64::min);
    close(-i_min, p.i_rm, 1e-2, "I_RM");
    let k0 = i.iter().position(|x| *x <= 0.0).unwrap();
    let k_min = i.iter().position(|x| *x == i_min).unwrap();
    // Triangle up to the peak; the tail is exponential with τ_rr only for a diode that is
    // clamped, here the inductance and the 10 kΩ keep part of the current: check the triangle
    // and τ_rr·I_RM separately.
    let q1: f64 = (k0 + 1..=k_min)
        .map(|k| -0.5 * (i[k] + i[k - 1]) * (res.times[k] - res.times[k - 1]))
        .sum();
    let tau_rr = rec.tau * rec.t_m / (rec.tau + rec.t_m);
    close(q1 + tau_rr * p.i_rm, p.q_rr, 1e-2, "Q_rr");
    // The four values must belong together.
    assert!(Recovery::from_datasheet(&RecoveryPoint { q_rr: 90e-9, ..p }).is_err());
}

/// A diode with recovery on a sine source: nothing but its stored charge limits the step. The
/// reference is a fixed-step solution of the diode equations with i·R + v = u(t): implicit
/// midpoint rule for q_M, bisection for v.
#[test]
fn stored_charge_controls_the_step() {
    let (tau, t_m, v_f0, r_f, s, r, u0, f) = (50e-9, 20e-9, 0.7, 0.01, 0.02, 10.0, 100.0, 1e6f64);
    let diode = DiodeModel {
        v_f0,
        v_f0_tc: 0.0,
        r_f,
        r_f_tc: 0.0,
        v_smooth: s,
        c_j: None,
        recovery: Some(Recovery { tau, t_m }),
    };
    let u = |t: f64| u0 * (2.0 * std::f64::consts::PI * f * t).sin();
    // i at charge q: (q_E(v) − q)/T_M = (u − v)/R.
    let current = |q: f64, t: f64| {
        let i = |v: f64| {
            let x: f64 = (v - v_f0) / s;
            let y = if x > 30.0 { x } else { x.exp().ln_1p() };
            ((tau + t_m) * s / r_f * y - q) / t_m
        };
        let (mut lo, mut hi) = (-200.0, 5.0);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if i(mid) < (u(t) - mid) / r {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (u(t) - 0.5 * (lo + hi)) / r
    };
    let (n, mut q, mut i_min, mut q_rr) = (20_000, 0.0, 0.0f64, 0.0);
    let h = 1.0 / f / n as f64;
    for k in 0..n {
        let t = (k as f64 + 0.5) * h;
        let q_mid = q + 0.5 * h * (current(q, t) - q / tau);
        let i = current(q_mid, t);
        q += h * (i - q_mid / tau);
        (i_min, q_rr) = (i_min.min(i), q_rr - h * i.min(0.0));
    }
    let mut c = Circuit::new();
    let a = c.add_node("a");
    let k = c.add_node("k");
    let sine = Waveform::Sine {
        offset: 0.0,
        amplitude: u0,
        f,
        phase: 0.0,
    };
    c.voltage_source("V", a, GND, sine).resistor("R", k, GND, r);
    let mut ckt = DetailedCircuit::new(c);
    ckt.diode("D", a, k, &diode, 25.0, DeviceStart::default())
        .unwrap();
    // Default options, then tight ones: about 60 and 700 points. The trapezoidal sum of the
    // output points has the larger part of the error.
    for (rel_tol, abs_tol_i, limit) in [(1e-4, 1e-3, 1e-2), (1e-8, 1e-7, 1e-3)] {
        let o = DetailedOptions {
            rel_tol,
            abs_tol_i,
            ..DetailedOptions::new(0.0, 1.0 / f)
        };
        let res = ckt.run(&o).unwrap();
        let i = &res.devices[0].i_body;
        let got: f64 = (1..i.len())
            .map(|k| -0.5 * (i[k].min(0.0) + i[k - 1].min(0.0)) * (res.times[k] - res.times[k - 1]))
            .sum();
        close(got, q_rr, limit, "Q_rr");
        let peak = i.iter().copied().fold(0.0, f64::min);
        // The current turns back in a sharp corner that lies between two time points.
        close(peak, i_min, 3.0 * limit, "I_RM");
    }
}

// --- double pulse ---

/// Figures of `tests/ngspice/double_pulse.py`, in the order of its output.
struct Spice {
    on: [f64; 6],
    freewheel: [f64; 3],
    off: [f64; 6],
}

fn agrees(bridge: &DoublePulse, want: &Spice, tol: f64) {
    let r = bridge.run().unwrap();
    let edge = |f: &jouleon_core::circuit::detailed::EdgeFigures, peak: f64| {
        [f.energy, f.heat, f.t_start, f.t_end, f.dv_dt, peak]
    };
    let names = ["energy", "heat", "t_start", "t_end", "dv/dt", "peak"];
    for (k, name) in names.iter().enumerate() {
        close(
            edge(&r.on, r.on.i_d_peak)[k],
            want.on[k],
            tol,
            &format!("on: {name}"),
        );
        close(
            edge(&r.off, r.off.v_ds_peak)[k],
            want.off[k],
            tol,
            &format!("off: {name}"),
        );
    }
    let [v, v_gs, e_rec] = want.freewheel;
    close(r.freewheel_v_peak, v, tol, "freewheel peak");
    close(r.freewheel_v_gs_peak.unwrap(), v_gs, tol, "Miller bump");
    // Without recovery only a rest is left (some 1e-10 J).
    assert!((r.e_rec - e_rec).abs() < tol * e_rec + 2e-12, "E_rec");
}

/// Same bridge, same equations, other program: ngspice 42 (`tests/ngspice/double_pulse.py`).
/// ngspice moves by < 2e-5 when its largest step is halved. The tolerance covers the local
/// error control here (rel_tol 1e-5) and the linear interpolation of the limits.
#[test]
fn double_pulse_agrees_with_ngspice() {
    let want = Spice {
        on: [
            1.97255e-4, 2.13863e-4, 5.39253e-9, 5.74327e-8, 1.42456e10, 88.0756,
        ],
        freewheel: [636.739, 6.1979, 9.15904e-5],
        off: [
            9.06041e-5, 6.44672e-5, 5.93270e-9, 4.97268e-8, 2.59959e10, 526.334,
        ],
    };
    agrees(&reference_bridge(), &want, 5e-4);
}

/// The same at 150 °C: the temperature laws of threshold, transfer coefficient, R_DS(on) and
/// diode voltage, which the script writes out.
#[test]
fn hot_double_pulse_agrees_with_ngspice() {
    let want = Spice {
        on: [
            1.95291e-4, 2.11858e-4, 5.39253e-9, 5.44658e-8, 1.42211e10, 88.3298,
        ],
        freewheel: [578.675, 5.5584, 1.05975e-4],
        off: [
            1.03474e-4, 7.80157e-5, 5.95695e-9, 5.34905e-8, 2.44450e10, 518.834,
        ],
    };
    let mut bridge = reference_bridge();
    bridge.t_j = 150.0;
    agrees(&bridge, &want, 5e-4);
}

/// Threshold voltage that falls with V_DS by 4 mV/V, and a bus voltage at which the devices no
/// longer block with it.
#[test]
fn dibl_double_pulse_agrees_with_ngspice() {
    let want = Spice {
        on: [
            2.11510e-4, 2.28112e-4, 5.39255e-9, 5.69446e-8, 1.27855e10, 88.1739,
        ],
        freewheel: [516.457, 4.9088, 1.23718e-4],
        off: [
            1.37440e-4, 1.13140e-4, 5.93261e-9, 5.62271e-8, 2.08679e10, 505.497,
        ],
    };
    let mut bridge = reference_bridge();
    bridge.dut.dibl = 0.004;
    let Freewheel::Mosfet { model, .. } = &mut bridge.freewheel else {
        unreachable!()
    };
    model.dibl = 0.004;
    agrees(&bridge, &want, 5e-4);
    // V_th at 1000 V is 5 V − 10 V, below v_off = −4 V.
    (bridge.v_bus, bridge.dut.dibl) = (1000.0, 0.01);
    let Err(Error::InvalidParameter(m)) = bridge.run() else {
        panic!("a device that conducts at v_off must be an error");
    };
    assert!(m.contains("does not block"), "{m}");
}

/// GaN-like HEMT without body diode (reverse conduction of the channel), driver return over the
/// common source inductance, different gate resistances. ngspice moves by up to 9e-5 when its
/// largest step is halved.
#[test]
fn hemt_double_pulse_agrees_with_ngspice() {
    let want = Spice {
        on: [
            3.17724e-5, 3.78291e-5, 1.92693e-9, 1.28514e-8, 6.02526e10, 32.9098,
        ],
        freewheel: [423.991, -0.2333, 9.72437e-11],
        off: [
            6.58513e-6, 2.19096e-7, 1.56103e-9, 1.10655e-8, 8.67055e10, 419.586,
        ],
    };
    let mut bridge = hemt_bridge();
    bridge.rel_tol = 1e-6;
    agrees(&bridge, &want, 5e-4);
}

/// With 3 Ω at the gate the same HEMT oscillates for ever in reverse conduction once something
/// disturbs it (common source inductance). ngspice gives a steady oscillation with v_ds of the
/// blocking device between 231.66 V and 582.25 V, the current of the conducting one between
/// −32.27 A and 2.34 A and its v_gs between −7.22 V and 1.26 V (turn-on netlist of the script
/// with R_G_OFF = 3 Ω before the edge, 11 Ω at the blocking device; it starts far from the
/// static state).
#[test]
fn hemt_bridge_oscillates_with_a_small_gate_resistance() {
    let b = hemt_bridge();
    let mut c = Circuit::new();
    let bus = c.add_node("bus");
    let sw = c.add_node("sw");
    let m = c.add_node("m");
    let p = c.add_node("p");
    c.voltage_source("V", bus, GND, dc(400.0))
        .current_source("I", bus, sw, dc(15.0))
        .resistor("R", bus, m, 0.1)
        .inductor("L", m, p, 4e-9, -15.0);
    let mut d = DetailedCircuit::new(c);
    let (v, _) = b.dut.static_v_ds(-15.0, -3.0, 25.0).unwrap();
    // The blocking device starts 150 V below its static voltage.
    let off = GateSignal::constant(false);
    for (name, drain, source, r_g_off, v_ds, i_d) in [
        ("low", sw, GND, 10.0, 401.5 - v - 150.0, 0.0),
        ("high", p, sw, 2.0, v, -15.0),
    ] {
        let drive = GateDrive { r_g_off, ..b.drive };
        let start = DeviceStart {
            v_ds,
            i_d,
            i_body: 0.0,
        };
        d.mosfet(
            name, drain, source, &b.dut, &b.package, &drive, &off, 25.0, start,
        )
        .unwrap();
    }
    let mut o = DetailedOptions::new(0.0, 600e-9);
    o.rel_tol = 1e-5;
    let r = d.run(&o).unwrap();
    let from = r.times.partition_point(|t| *t < 500e-9);
    let range = |y: &[f64]| {
        y[from..]
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |a, v| {
                (a.0.min(*v), a.1.max(*v))
            })
    };
    let (low, high) = (&r.devices[0], &r.devices[1]);
    // Extremes of the output points: 0.3 % of the swing.
    for (y, want, tol) in [
        (&low.v_ds, (231.66, 582.25), 1.0),
        (&high.i_d, (-32.27, 2.34), 0.1),
        (&high.v_gs, (-7.22, 1.26), 0.025),
    ] {
        let got = range(y);
        assert!(
            (got.0 - want.0).abs() < tol && (got.1 - want.1).abs() < tol,
            "{got:?} vs {want:?}"
        );
    }
}

/// The heat of a turn-on exceeds the measured E_on by the energy that was stored in the output
/// capacitance (closed-form integral of the C(v) curves).
#[test]
fn turn_on_heat_contains_the_stored_energy() {
    let bridge = reference_bridge();
    let r = bridge.run().unwrap();
    let m = &bridge.dut;
    // v_ds before the edge: bus + diode drop + loop resistance; C_GD sees v_ds − v_gs, which
    // changes from v_ds + 4 V to v_on − 15 V.
    let v0 = 400.0 + 2.5 + 0.02 * 30.0 + 0.1 * 30.0;
    let want = m.c_ds.energy(v0).unwrap();
    let diff = r.on.heat - r.on.energy;
    let gd = 0.02e-9 * 0.5 * v0 * v0; // C_GD at its high-voltage value: a lower bound
    assert!(
        diff > want + gd - 2e-7 && diff < want + m.c_gd.energy(v0 + 4.0).unwrap() + 2e-7,
        "{diff:e} vs {want:e} + {gd:e}"
    );
}

/// Loss of both edges (turn-on, turn-off) in J without the static loss, integrated by
/// `tests/ngspice/double_pulse.py` ("total") until the ringing has died out: heat of both devices
/// and of the loop resistance. The static loss of the freewheeling device counts from the time at
/// which it conducts.
fn agrees_in_total(name: &str, b: &DoublePulse, want: [f64; 2], tol: f64) {
    let r = b.run().unwrap();
    let on = r.on.heat + r.on.loop_loss + r.e_rec;
    let off = r.off.heat + r.off.loop_loss;
    // Every edge within `tol` of the loss of both.
    let limit = tol * (want[0] + want[1]);
    for (edge, got, want) in [("turn-on", on, want[0]), ("turn-off", off, want[1])] {
        assert!(
            (got - want).abs() < limit,
            "{name}, {edge}: got {got:e} J, want {want:e} J"
        );
    }
    close(r.loss(), want[0] + want[1], tol, &format!("{name}, loss"));
    // The tables add up to the same.
    let t = b
        .tables(&[b.i_load], &[b.v_bus], &[b.t_j], &mut |_, _| {
            Control::Continue
        })
        .unwrap();
    let sum: f64 = [&t.e_on, &t.e_off, &t.e_rec, &t.e_loop]
        .iter()
        .map(|t| t.energies[0])
        .sum();
    close(sum, want[0] + want[1], tol, &format!("{name}, tables"));
}

/// With recovery and a parasitic turn-on, at 400 V and at 48 V with 1 Ω, where 0.5 Ω in the loop
/// (15 V at the load current) is far from the constant voltages that the formula assumes: 4 %.
#[test]
fn total_loss_agrees_with_ngspice() {
    let slow = reference_bridge();
    let mut fast = slow.clone();
    (fast.r_loop, fast.t_window) = (0.5, 1.5e-6);
    (fast.drive.r_g_on, fast.drive.r_g_off) = (1.0, 1.0);
    if let Freewheel::Mosfet { drive, .. } = &mut fast.freewheel {
        *drive = fast.drive;
    }
    let mut fast_48 = fast.clone();
    fast_48.v_bus = 48.0;
    agrees_in_total("reference", &slow, [3.12579e-4, 6.55209e-5], 0.01);
    agrees_in_total("fast", &fast, [2.23858e-4, 2.65661e-6], 0.01);
    agrees_in_total("fast at 48 V", &fast_48, [1.39415e-5, 9.58977e-6], 0.04);
}

/// With 10 nF at the switching node the current of the turn-off ends long before the load current
/// has charged the node; that charging has no loss (ngspice, case "node"). Before, the formula
/// counted ½·C·Δv² there: 51 µJ instead of 7 µJ for the turn-off.
#[test]
fn a_capacitance_at_the_node_is_charged_without_loss() {
    let mut b = reference_bridge();
    (b.c_load, b.r_loop, b.t_window) = (10e-9, 0.5, 1.5e-6);
    agrees_in_total("node", &b, [1.21362e-3, 7.37803e-6], 0.01);
    let r = b.run().unwrap();
    // 10 %: the formula takes the freewheeling voltage as constant from its first conduction on;
    // here that is 0.6 µJ, below 0.1 % of the loss of both edges.
    close(r.off.heat + r.off.loop_loss, 7.37803e-6, 0.1, "turn-off");
    // The current of the turn-off ends at 0.14 µs, the node arrives at 0.17 µs: a window that
    // ends in between grows.
    b.t_window = 0.15e-6;
    close(b.run_to_end().unwrap().loss(), r.loss(), 2e-3, "loss");
}

/// The window grows until a long reverse recovery is over (ngspice, cases "slow" and "slower").
#[test]
fn a_long_recovery_is_not_cut_off() {
    for (tau, t_m, e_rec, turn_on) in [
        (100e-9, 60e-9, 6.07587e-4, 9.15093e-4),
        (1e-6, 0.6e-6, 7.21915e-3, 7.69124e-3),
    ] {
        let mut b = reference_bridge();
        let slow = Some(Recovery { tau, t_m });
        b.dut.body.as_mut().unwrap().recovery = slow;
        if let Freewheel::Mosfet { model, .. } = &mut b.freewheel {
            model.body.as_mut().unwrap().recovery = slow;
        }
        for t_window in [30e-9, 100e-9, 400e-9] {
            b.t_window = t_window;
            let r = b.run_to_end().unwrap();
            close(r.e_rec, e_rec, 5e-3, "E_rec");
            close(
                r.on.heat + r.on.loop_loss + r.e_rec,
                turn_on,
                0.01,
                "turn-on",
            );
        }
    }
}

/// Energy balance of a whole run: sources = heat + resistor + change of the stored energies.
#[test]
fn energy_is_conserved() {
    // Common source inductance and a parallel load capacitance, to have every element in.
    let mut bridge = reference_bridge();
    bridge.package.kelvin_source = false;
    bridge.package.l_s = 1e-9;
    bridge.c_load = 50e-12;
    bridge.rel_tol = 1e-6;
    let r = bridge.run().unwrap();
    let m = &bridge.dut;
    for res in [&r.turn_on, &r.turn_off] {
        // ∫ over the accepted points by the trapezoidal rule.
        let int = |f: &dyn Fn(usize) -> f64| -> f64 {
            (1..res.times.len())
                .map(|k| 0.5 * (f(k) + f(k - 1)) * (res.times[k] - res.times[k - 1]))
                .sum()
        };
        let n = res.times.len() - 1;
        let v_sw = res.voltage("sw").unwrap();
        let (i_bus, i_r, i_l) = (
            res.current("V_bus").unwrap(),
            res.current("R_loop").unwrap(),
            res.current("L_loop").unwrap(),
        );
        // The load current, and the gate current that returns through the source inductance of
        // the tested device (its power at the chip is taken off the heat below).
        let v_ls = res.voltage("dut.s").unwrap();
        let i_g = &res.devices[0].i_g;
        let supplied = int(&|k| -400.0 * i_bus[k] - (400.0 - v_sw[k]) * 30.0 + v_ls[k] * i_g[k]);
        let r_loop = int(&|k| 0.1 * i_r[k] * i_r[k]);
        let i_load_cap = |k: usize| 0.5 * 50e-12 * (400.0 - v_sw[k]).powi(2);
        let mut stored = i_load_cap(n) - i_load_cap(0);
        stored += 0.5 * 12e-9 * (i_l[n].powi(2) - i_l[0].powi(2));
        for (j, l) in [
            ("dut.l_d", 3e-9),
            ("dut.l_s", 1e-9),
            ("dut.l_g", 4e-9),
            ("freewheel.l_d", 3e-9),
            ("freewheel.l_s", 5e-9),
            ("freewheel.l_g", 4e-9),
        ] {
            let i = res.current(j).unwrap();
            stored += 0.5 * l * (i[n].powi(2) - i[0].powi(2));
        }
        let mut heat = 0.0;
        for d in &res.devices {
            heat += d.e_heat[n];
            let e = |k: usize| {
                m.c_ds.energy(d.v_ds[k]).unwrap()
                    + m.c_gd.energy(d.v_ds[k] - d.v_gs[k]).unwrap()
                    + 0.5 * m.c_gs * d.v_gs[k].powi(2)
            };
            stored += e(n) - e(0);
            // The gate terminal absorbs v_gs·i_g (from the driver).
            heat -= int(&|k| d.v_gs[k] * d.i_g[k]);
        }
        let residual = supplied - r_loop - stored - heat;
        // 2e-5 of the turned-over energy: the quadrature over the accepted points.
        assert!(
            residual.abs() < 2e-5 * (supplied.abs() + stored.abs() + heat.abs()),
            "residual {residual:e}: supplied {supplied:e}, stored {stored:e}, heat {heat:e}, loop {r_loop:e}"
        );
    }
}

/// Ringing after the turn-off: the loop inductance with the output capacitance of the device
/// that has turned off (the other one conducts), f = 1/(2π·√(L·C)).
#[test]
fn turn_off_rings_at_the_loop_resonance() {
    let mut bridge = reference_bridge();
    bridge.dut.c_ds = CapacitanceCurve::constant(180e-12);
    bridge.dut.c_gd = CapacitanceCurve::constant(20e-12);
    // Gate held stiffly, so that C_GD lies parallel to C_DS.
    (bridge.drive.r_g_off, bridge.dut.r_g_int, bridge.package.l_g) = (0.1, 0.0, 0.0);
    (bridge.r_loop, bridge.t_window) = (0.02, 200e-9);
    let r = bridge.run().unwrap();
    let v = &r.turn_off.device("dut").unwrap().v_ds;
    // Rising crossings of the final value, late in the run.
    let t = &r.turn_off.times;
    let mean = 400.0 + 2.5 + 0.02 * 30.0 + 0.02 * 30.0;
    let up: Vec<f64> = (1..t.len())
        .filter(|&k| t[k] > 60e-9 && v[k - 1] < mean && v[k] >= mean)
        .map(|k| t[k - 1] + (mean - v[k - 1]) / (v[k] - v[k - 1]) * (t[k] - t[k - 1]))
        .collect();
    let f = (up.len() - 1) as f64 / (up[up.len() - 1] - up[0]);
    // L = loop + drain and source inductance of both devices, C = C_DS + C_GD.
    let l = 12e-9 + 2.0 * (3e-9 + 5e-9);
    let want = 1.0 / (2.0 * std::f64::consts::PI * (l * 200e-12f64).sqrt());
    assert!(up.len() > 4, "{} periods", up.len());
    close(f, want, 1e-2, "ringing frequency");
}

/// A common source inductance slows the current rise, a larger gate resistor the whole edge.
#[test]
fn gate_drive_and_package_act_in_the_right_direction() {
    let base = reference_bridge();
    let e = |b: &DoublePulse| {
        let r = b.run().unwrap();
        (r.on.energy + r.off.energy, r.on.di_dt)
    };
    let (e0, di0) = e(&base);
    let mut slow = base.clone();
    (slow.drive.r_g_on, slow.drive.r_g_off) = (20.0, 20.0);
    assert!(e(&slow).0 > 1.3 * e0);
    let mut common = base.clone();
    common.package.kelvin_source = false;
    let (e1, di1) = e(&common);
    assert!(e1 > e0 && di1 < 0.8 * di0, "{e1:e} {e0:e} {di1:e} {di0:e}");
}

/// The recovery heat converges with order 2 in the step length down to tight tolerances.
#[test]
fn double_pulse_converges() {
    let mut bridge = reference_bridge();
    let mut run = |rel_tol: f64| {
        bridge.rel_tol = rel_tol;
        let r = bridge.run().unwrap();
        (r.e_rec, r.turn_on.steps_accepted as f64)
    };
    let (e, _) = run(1e-7);
    let ((e1, n1), (e2, n2)) = (run(1e-4), run(1e-6));
    let (d1, d2) = ((e1 - e).abs() / e, (e2 - e).abs() / e);
    let order = (d1 / d2).ln() / (n2 / n1).ln();
    assert!(d1 < 5e-4 && d2 < 2e-5, "{d1:e} {d2:e}");
    assert!((1.7..2.4).contains(&order), "order {order}");
}

#[test]
fn schottky_diode_has_no_recovery_loss() {
    let mut bridge = reference_bridge();
    bridge.freewheel = Freewheel::Diode(DiodeModel {
        v_f0: 0.9,
        v_f0_tc: 0.0,
        r_f: 0.03,
        r_f_tc: 0.0,
        v_smooth: 0.05,
        c_j: Some(curve(1e-9, 0.1e-9, 100.0)),
        recovery: None,
    });
    let r = bridge.run().unwrap();
    let with_recovery = reference_bridge().run().unwrap();
    assert!(r.e_rec.abs() < 1e-7, "{:e}", r.e_rec);
    assert!(r.on.energy < with_recovery.on.energy);
    assert!(r.freewheel_v_gs_peak.is_none());
}

#[test]
fn tables_hold_the_single_runs() {
    let mut bridge = reference_bridge();
    bridge.rel_tol = 1e-3;
    let mut calls = 0;
    let t = bridge
        .tables(
            &[10.0, 30.0],
            &[300.0, 400.0],
            &[25.0, 125.0],
            &mut |k, n| {
                calls += 1;
                assert_eq!((k, n), (calls, 8));
                Control::Continue
            },
        )
        .unwrap();
    (bridge.v_bus, bridge.t_j) = (300.0, 125.0);
    let r = bridge.run().unwrap();
    assert_eq!(
        t.e_on.energy(30.0, 300.0, 125.0).unwrap().value,
        r.on.energy
    );
    assert_eq!(
        t.e_off.energy(30.0, 300.0, 125.0).unwrap().value,
        r.off.energy
    );
    assert_eq!(t.e_rec.energy(30.0, 300.0, 125.0).unwrap().value, r.e_rec);
    let heat = t.e_off_heat.energy(30.0, 300.0, 125.0).unwrap().value;
    assert_eq!(heat, r.off.heat + r.off.loop_loss);
    let stop = bridge.tables(&[10.0], &[400.0], &[25.0], &mut |_, _| Control::Stop);
    assert_eq!(stop.unwrap_err(), Error::Cancelled);
}

/// A window that is too short for the edges grows until they finish; the figures are those of a
/// run with a long window.
#[test]
fn window_of_a_double_pulse_grows() {
    let mut b = reference_bridge();
    b.t_window = 10e-9;
    assert!(b.run().is_err());
    let r = b.run_to_end().unwrap();
    let want = reference_bridge().run().unwrap();
    close(r.on.energy, want.on.energy, 1e-3, "E_on");
    close(r.off.energy, want.off.energy, 1e-3, "E_off");
    close(r.e_rec, want.e_rec, 2e-3, "E_rec");
    close(r.loss(), want.loss(), 2e-3, "loss");
    // 10 ns doubled k times.
    let end = r.turn_on.times.last().unwrap() / 10e-9;
    close(end.log2().round().exp2(), end, 1e-9, "window");
    // A drive that never reaches the load current stays an error.
    b.drive.v_on = 5.5;
    assert!(b.run_to_end().is_err());
}

/// A large capacitance at the switching node takes the current before the voltage has risen: the
/// slope of the current stays finite.
#[test]
fn turn_off_into_a_large_capacitance_has_a_finite_slope() {
    let mut b = reference_bridge();
    b.c_load = 100e-9;
    let r = b.run_to_end().unwrap();
    // The current falls while the voltage is still low; read from the waveform on a fine grid.
    let d = &r.turn_off.devices[0];
    let at = |y: &[f64], t: f64| r.turn_off.value_at(y, t);
    let grid = |k: usize| k as f64 * 1e-12;
    let above = |k: &usize, level: f64| at(&d.i_d, grid(*k)) > level * b.i_load;
    let k10 = (0..200_000).find(|k| !above(k, 0.1)).unwrap();
    let k90 = (0..k10).rfind(|k| above(k, 0.9)).unwrap();
    let (t90, t10) = (grid(k90), grid(k10));
    assert!(at(&d.v_ds, t10) < 0.1 * b.v_bus);
    close(r.off.di_dt, 0.8 * b.i_load / (t10 - t90), 1e-3, "di/dt");
}

/// Small currents need a longer window, low voltages give a negative terminal energy at the
/// turn-on; neither ends the table, and errors name the grid point.
#[test]
fn tables_cover_small_currents_and_low_voltages() {
    let mut bridge = reference_bridge();
    bridge.rel_tol = 1e-3;
    let go = |b: &DoublePulse, i: &[f64], v: &[f64]| {
        b.tables(i, v, &[25.0], &mut |_, _| Control::Continue)
    };
    bridge.i_load = 0.2;
    assert!(matches!(bridge.run(), Err(Error::InvalidParameter(_))));
    let t = go(&bridge, &[0.2, 30.0], &[400.0]).unwrap();
    // Nearly no heat at the turn-off of a small current: E_off is the energy that goes into the
    // output capacitances of the tested device, C_DS(v_ds) and C_GD(v_ds − v_gs) (closed form).
    let m = &bridge.dut;
    let v = 402.5;
    let stored = m.c_ds.energy(v).unwrap() + m.c_gd.energy(v).unwrap();
    let e_off = t.e_off.energy(0.2, 400.0, 25.0).unwrap().value;
    close(e_off, stored, 0.05, "E_off at 0.2 A");
    assert!(t.e_off_heat.energy(0.2, 400.0, 25.0).unwrap().value < 1e-3 * e_off);

    // At 12 V and 0.5 A the output capacitance returns more energy at the terminals than the edge
    // takes. The heat stays positive.
    (bridge.v_bus, bridge.i_load, bridge.t_window) = (12.0, 0.5, 1e-6);
    let r = bridge.run().unwrap();
    assert!(r.on.energy < 0.0 && r.on.heat > 0.0, "{:?}", r.on);
    let t = go(&bridge, &[0.5], &[12.0]).unwrap();
    assert_eq!(t.e_on.energy(0.5, 12.0, 25.0).unwrap().value, 0.0);
    let e_off = t.e_off.energy(0.5, 12.0, 25.0).unwrap().value;
    close(
        e_off,
        r.on.energy + r.off.energy,
        1e-12,
        "sum of both edges",
    );

    // The axes are checked before the first run, a failing point is named.
    let mut calls = 0;
    let r = bridge.tables(&[30.0, 10.0], &[400.0], &[25.0], &mut |_, _| {
        calls += 1;
        Control::Continue
    });
    assert!(r.is_err() && calls == 0);
    let Err(Error::InvalidParameter(m)) = go(&bridge, &[30.0, 260.0], &[400.0]) else {
        panic!("260 A is beyond the saturation current");
    };
    assert!(
        m.contains("(at 260 A, 400 V, 25 °C)") && m.contains("saturation"),
        "{m}"
    );
}

// --- window into an ideal run ---

/// Boost half bridge 200 V → 400 V, 100 kHz, with dead time.
fn ideal_boost(t_dead: f64) -> (Circuit, SwitchingResult) {
    let mut gate = Pwm::new(100e3, 0.5);
    gate.t_dead = t_dead;
    let mut c = Circuit::new();
    let vin = c.add_node("in");
    let sw = c.add_node("sw");
    let bus = c.add_node("bus");
    c.voltage_source("V_in", vin, GND, dc(200.0))
        .inductor("L", vin, sw, 200e-6, 27.5)
        .capacitor("C_bus", bus, GND, 50e-6, 400.0)
        .resistor("R_load", bus, GND, 400.0 / 15.0)
        .mosfet("Q1", sw, GND, 0.04, 1e8, gate.clone(), 0.02, 2.5)
        .mosfet("Q2", bus, sw, 0.04, 1e8, gate.complement(), 0.02, 2.5);
    let run = c
        .switching_transient(&SwitchingOptions::new(40e-6, 0.1e-6), None)
        .unwrap();
    (c, run)
}

fn window(t_start: f64, t_stop: f64) -> DetailWindow {
    let device = |element: &str| WindowDevice {
        element: element.into(),
        t_j: 25.0,
        kind: WindowDeviceKind::Mosfet {
            body: Some(format!("{element}.body")),
            model: Box::new(reference_mosfet()),
            package: reference_bridge().package,
            drive: reference_bridge().drive,
        },
    };
    DetailWindow {
        t_start,
        t_stop,
        t_dead: 0.0,
        devices: vec![device("Q1"), device("Q2")],
    }
}

/// The window around a turn-on of the low-side switch shows the edge of the double-pulse test
/// at the same current and voltage, between the states of the ideal run.
#[test]
fn window_shows_the_real_edge_of_an_ideal_run() {
    let (c, run) = ideal_boost(200e-9);
    // Second turn-on of Q1: period start 10 µs plus the dead time.
    let t_on = 10.2e-6;
    let res = window(t_on - 150e-9, t_on + 400e-9).run(&c, &run).unwrap();
    let q1 = res.device("Q1").unwrap();
    let at = |y: &[f64], t: f64| res.value_at(y, t);
    // Before the edge Q1 blocks the bus plus a diode drop, after it it conducts like in the
    // ideal run.
    assert!(at(&q1.v_ds, t_on) > 400.0 && at(&q1.v_gs, t_on) < -3.9);
    // Nothing damps the ringing of the package inductances with C_oss but the devices: compare
    // the mean over many periods (about 10 ns each) with the ideal run at the middle.
    let (a, b) = (t_on + 200e-9, t_on + 400e-9);
    assert!(res.current("L").is_some() && res.current("Q1").is_none());
    let mean = |y: &[f64]| {
        let n = 4000;
        (0..n)
            .map(|k| at(y, a + (b - a) * (k as f64 + 0.5) / n as f64))
            .sum::<f64>()
            / n as f64
    };
    let j = c.elements.iter().position(|e| e.name == "Q1").unwrap();
    let i_ideal = run.value_at(&run.element_currents[j], 0.5 * (a + b));
    close(mean(&q1.i_d), i_ideal, 0.02, "current after the edge");
    close(mean(&q1.v_ds), 0.04 * i_ideal, 0.03, "on-state voltage");
    // E_on of the double pulse at this current, bus voltage and without the loop inductance and
    // resistance (the bus capacitor sits right at the bridge here).
    let i_l = run.value_at(run.current(&c, "L").unwrap(), t_on);
    let v_bus = run.value_at(&run.node_voltages[2], t_on);
    let mut dp = reference_bridge();
    (dp.i_load, dp.v_bus, dp.l_loop, dp.r_loop) = (i_l, v_bus, 1e-12, 0.0);
    let r = dp.run().unwrap();
    let e = at(&q1.e_terminal, t_on + r.on.t_end) - at(&q1.e_terminal, t_on + r.on.t_start);
    close(e, r.on.energy, 5e-3, "E_on in the window");
}

/// The gates follow the recorded edges; `t_dead` delays turn-on edges only, and an on-pulse
/// that it swallows disappears.
#[test]
fn window_gates_follow_the_run() {
    let (c, run) = ideal_boost(0.0);
    // Edge pair at 15 µs: Q1 off, Q2 on at the same instant.
    let mut w = window(14.8e-6, 15.4e-6);
    let shoot = w.run(&c, &run).unwrap();
    w.t_dead = 100e-9;
    let safe = w.run(&c, &run).unwrap();
    let peak = |r: &jouleon_core::circuit::detailed::DetailedResult| {
        r.device("Q2")
            .unwrap()
            .i_d
            .iter()
            .copied()
            .fold(0.0, f64::max)
    };
    assert!(
        peak(&shoot) > peak(&safe) + 1.0,
        "{} {}",
        peak(&shoot),
        peak(&safe)
    );
    let q2 = safe.device("Q2").unwrap();
    assert!(safe.value_at(&q2.v_gs, 15.09e-6) < 0.0);
    assert!(safe.value_at(&q2.v_gs, 15.35e-6) > 14.0);
    // A start inside the delay would begin with a commutation that the bridge has not made yet.
    let mut late = window(15.05e-6, 15.4e-6);
    late.t_dead = 100e-9;
    assert!(matches!(
        late.run(&c, &run),
        Err(Error::InvalidParameter(_))
    ));
}

/// Boost with a freewheeling diode and a low-side switch without body diode: the diode's current
/// and stored charge go into the window, and the energies are those of the double pulse.
#[test]
fn window_takes_a_diode_and_a_switch_without_body_diode() {
    let mut c = Circuit::new();
    let vin = c.add_node("in");
    let sw = c.add_node("sw");
    let bus = c.add_node("bus");
    let body = reference_mosfet().body.unwrap();
    c.voltage_source("V_in", vin, GND, dc(200.0))
        .inductor("L", vin, sw, 200e-6, 27.5)
        .capacitor("C_bus", bus, GND, 50e-6, 400.0)
        .resistor("R_load", bus, GND, 400.0 / 15.0)
        .switch("S", sw, GND, 0.04, 1e8, Pwm::new(100e3, 0.5))
        .diode("D", sw, bus, 0.02, 1e8, 2.5);
    let run = c
        .switching_transient(&SwitchingOptions::new(20e-6, 0.1e-6), None)
        .unwrap();
    let t_on = 10e-6;
    let mut diode = body.clone();
    diode.c_j = Some(curve(1e-9, 0.1e-9, 100.0));
    let mut hemt = reference_mosfet();
    hemt.body = None;
    let bridge = reference_bridge();
    let w = DetailWindow {
        t_start: t_on - 100e-9,
        t_stop: t_on + 300e-9,
        t_dead: 0.0,
        devices: vec![
            WindowDevice {
                element: "S".into(),
                t_j: 25.0,
                kind: WindowDeviceKind::Mosfet {
                    body: None,
                    model: Box::new(hemt.clone()),
                    package: bridge.package,
                    drive: bridge.drive,
                },
            },
            WindowDevice {
                element: "D".into(),
                t_j: 25.0,
                kind: WindowDeviceKind::Diode(diode.clone()),
            },
        ],
    };
    let res = w.run(&c, &run).unwrap();
    let (s, d) = (res.device("S").unwrap(), res.device("D").unwrap());
    let i_l = run.value_at(run.current(&c, "L").unwrap(), w.t_start);
    close(d.i_body[0], i_l, 1e-3, "diode current at the start");
    close(
        res.current("S.l_d").unwrap()[0] + i_l,
        i_l,
        1e-6,
        "S is off",
    );
    let mut dp = DoublePulse {
        dut: hemt,
        freewheel: Freewheel::Diode(diode),
        i_load: run.value_at(run.current(&c, "L").unwrap(), t_on),
        v_bus: run.value_at(&run.voltage(bus), t_on),
        l_loop: 1e-12,
        r_loop: 0.0,
        ..bridge
    };
    dp.rel_tol = 1e-4;
    let r = dp.run().unwrap();
    let e = |t: f64| res.value_at(&s.e_terminal, t_on + t);
    close(e(r.on.t_end) - e(r.on.t_start), r.on.energy, 5e-3, "E_on");
    let i_rm = d.i_d.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let want = r.turn_on.device("freewheel").unwrap();
    let want = want.i_d.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    close(i_rm, want, 5e-3, "I_RM with the junction charge");
}

// --- bad input ---

#[test]
fn step_limit_and_cancel_end_a_run() {
    let (c, run) = ideal_boost(200e-9);
    let w = window(10e-6, 11e-6);
    let mut o = DetailedOptions::new(10e-6, 11e-6);
    o.max_steps = 100;
    let Err(Error::InvalidParameter(m)) = w.circuit(&c, &run).unwrap().run(&o) else {
        panic!("no step limit");
    };
    assert!(m.contains("100 steps reach only t = 0.00001023"), "{m}");
    let mut calls = 0;
    let r = w.run_observed(&c, &run, &mut |p| {
        calls += 1;
        assert!(p.t > 10e-6 && p.steps_accepted == calls);
        if calls == 5 {
            Control::Stop
        } else {
            Control::Continue
        }
    });
    assert_eq!(r.unwrap_err(), Error::Cancelled);
    assert_eq!(calls, 5);
}

#[test]
fn bad_input_is_an_error() {
    let (c, run) = ideal_boost(200e-9);
    let is_invalid = |r: Result<_, Error>| match r {
        Err(Error::InvalidParameter(m)) => m,
        Err(e) => panic!("{e:?}"),
        Ok(_) => panic!("accepted"),
    };
    // Outside the run, unknown name, missing model, wrong kind.
    is_invalid(window(39e-6, 41e-6).circuit(&c, &run));
    let mut w = window(10e-6, 11e-6);
    w.devices[0].element = "Q9".into();
    is_invalid(w.circuit(&c, &run));
    let mut w = window(10e-6, 11e-6);
    w.devices.pop();
    assert!(is_invalid(w.circuit(&c, &run)).contains("Q2"));
    let mut w = window(10e-6, 11e-6);
    w.devices[0].element = "Q1.body".into();
    is_invalid(w.circuit(&c, &run));
    let mut w = window(10e-6, 11e-6);
    w.t_dead = f64::NAN;
    is_invalid(w.circuit(&c, &run));
    // An ideal switch in the linear part, a jumping source.
    let o = DetailedOptions::new(0.0, 1e-6);
    assert!(matches!(
        DetailedCircuit::new(c).run(&o),
        Err(Error::Unsupported(_))
    ));
    let mut jump = Circuit::new();
    let a = jump.add_node("a");
    let step = Waveform::Step {
        v0: 0.0,
        v1: 1.0,
        t0: 0.5e-6,
    };
    jump.add("V", a, GND, ElementKind::VoltageSource(step));
    let jump = DetailedCircuit::new(jump);
    assert!(matches!(jump.run(&o), Err(Error::InvalidParameter(_))));
    // Double pulse: window too short, load current beyond the saturation current, bad values.
    let mut short = reference_bridge();
    short.t_window = 20e-9;
    assert!(matches!(short.run(), Err(Error::InvalidParameter(_))));
    let mut weak = reference_bridge();
    (weak.dut.lambda, weak.i_load) = (0.0, 1e4);
    assert!(matches!(weak.run(), Err(Error::InvalidParameter(_))));
    for v in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut b = reference_bridge();
        b.v_bus = v;
        assert!(matches!(b.run(), Err(Error::InvalidParameter(_))));
        let mut b = reference_bridge();
        b.dut.r_ds_on_25 = v;
        assert!(matches!(b.run(), Err(Error::InvalidParameter(_))));
    }
    // No output capacitance; one of the two is enough.
    let mut b = reference_bridge();
    b.dut.c_ds = CapacitanceCurve::constant(0.0);
    assert!(b.run().is_ok());
    b.dut.c_gd = CapacitanceCurve::constant(0.0);
    assert!(matches!(b.run(), Err(Error::InvalidParameter(_))));
    // No gate resistance at all.
    let mut b = reference_bridge();
    (b.drive.r_g_on, b.dut.r_g_int) = (0.0, 0.0);
    assert!(matches!(b.run(), Err(Error::InvalidParameter(_))));
}

#[test]
fn parallel_diodes_without_capacitance_that_block_are_a_singular_circuit() {
    // Diode bridge behind an inductor. When all diodes at the node p block, nothing defines its
    // voltage, unless they have a junction capacitance. The run has to name that and not blame the
    // step length.
    let run = |c_j: Option<f64>, t_stop: f64| {
        let mut c = Circuit::new();
        let (s, p, n, o) = (
            c.add_node("s"),
            c.add_node("p"),
            c.add_node("n"),
            c.add_node("o"),
        );
        let mains = Waveform::Sine {
            offset: 0.0,
            amplitude: 325.0,
            f: 50.0,
            phase: 0.0,
        };
        c.voltage_source("v", s, n, mains);
        c.inductor("l", s, p, 2e-3, 0.0);
        c.capacitor("c", o, GND, 100e-6, 0.0);
        c.resistor("r", o, GND, 50.0);
        let mut dc = DetailedCircuit::new(c);
        let diode = DiodeModel {
            v_f0: 0.8,
            v_f0_tc: 0.0,
            r_f: 0.01,
            r_f_tc: 0.0,
            v_smooth: 0.05,
            c_j: c_j.map(CapacitanceCurve::constant),
            recovery: None,
        };
        for (name, a, k) in [
            ("d1", p, o),
            ("d1b", p, o),
            ("d2", n, o),
            ("d3", GND, p),
            ("d4", GND, n),
        ] {
            dc.diode(name, a, k, &diode, 25.0, DeviceStart::default())
                .unwrap();
        }
        let mut opts = DetailedOptions::new(0.0, t_stop);
        opts.rel_tol = 1e-5;
        dc.run(&opts)
    };
    assert_eq!(run(None, 40e-3).err(), Some(Error::SingularMatrix));
    let r = run(Some(50e-12), 10e-3).unwrap();
    let v = r.voltage("o").unwrap();
    // The output follows the mains less two diode drops, plus the overshoot of l and c.
    let top = v.iter().fold(0.0, |m: f64, v| m.max(*v));
    assert!(top > 300.0 && top < 500.0, "{top}");
}
