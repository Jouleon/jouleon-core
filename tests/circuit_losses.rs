//! Verification of the mode-3 loss evaluation (P4-CORE-03, issue #121): energy balance,
//! agreement with the mode-1 buck (reference case `topology/buck-48v-12v-20a-si`) and the
//! symmetry of a half bridge at m = 0.

mod common;

use common::assert_close;
use jouleon_core::circuit::losses::{
    circuit_losses, circuit_losses_coupled, DeviceSpec, SwitchModel,
};
use jouleon_core::circuit::{Circuit, NodeId, Pwm, SwitchingOptions, SwitchingResult, Waveform};
use jouleon_core::coupling::FixedPointOptions;
use jouleon_core::losses::{DiodeParams, EnergyScaling, IgbtParams, MosfetParams};
use jouleon_core::thermal::ThermalNetwork;
use jouleon_core::topology::BuckOperatingPoint;
use jouleon_core::Error;

const R_OFF: f64 = 1e6;

/// `example-si-100v` (generic example part of jouleon-library, no real datasheet).
fn example_si_100v() -> MosfetParams {
    MosfetParams {
        r_ds_on_25: 4.0e-3,
        r_ds_on_tc: 0.007,
        e_on_ref: 60e-6,
        e_off_ref: 40e-6,
        i_ref: 50.0,
        v_ref: 50.0,
        e_on_tc: 0.0,
        e_off_tc: 0.0,
        freewheel: Default::default(),
    }
}

/// Generic example body diode (not a real part).
fn example_diode() -> DiodeParams {
    DiodeParams {
        t_j_ref: 25.0,
        v_f0_ref: 0.7,
        v_f0_tc: -2e-3,
        r_f_ref: 5e-3,
        r_f_tc: 0.004,
        e_rec_ref: 20e-6,
        recovery: None,
        e_scaling: EnergyScaling::linear(50.0, 50.0, 25.0),
    }
}

/// Synchronous buck with MOSFETs `HS`/`LS` (switch r_on in Ω), inductor with series
/// resistance `r_l` (Ω), capacitor with ESR `esr` (Ω), load `r` (Ω), started at
/// (i_L, v_C) = `x0`.
#[allow(clippy::too_many_arguments)]
fn buck(
    v_in: f64,
    d: f64,
    f: f64,
    l: f64,
    c: f64,
    r: f64,
    r_on: f64,
    r_l: f64,
    esr: f64,
    x0: (f64, f64),
) -> Circuit {
    let mut ck = Circuit::new();
    let (n_in, sw, m, out, cn) = (
        ck.add_node("in"),
        ck.add_node("sw"),
        ck.add_node("m"),
        ck.add_node("out"),
        ck.add_node("cn"),
    );
    let g = NodeId::GROUND;
    let pwm = Pwm::new(f, d);
    ck.voltage_source("Vin", n_in, g, Waveform::Dc { value: v_in })
        .mosfet("HS", n_in, sw, r_on, R_OFF, pwm.clone(), 0.0, 0.7)
        .mosfet("LS", sw, g, r_on, R_OFF, pwm.complement(), 0.0, 0.7)
        .inductor("L", sw, m, l, x0.0)
        .resistor("RL", m, out, r_l.max(1e-9))
        .resistor("ESR", out, cn, esr.max(1e-9))
        .capacitor("C", cn, g, c, x0.1)
        .resistor("R", out, g, r);
    ck
}

fn run(ck: &Circuit, t: f64, periods: f64, h_max: f64) -> SwitchingResult {
    let t_stop = periods * t;
    let opts = SwitchingOptions {
        record_from: t_stop - t,
        rel_tol: 1e-5,
        ..SwitchingOptions::new(t_stop, h_max)
    };
    ck.switching_transient(&opts, None).unwrap()
}

fn mosfet_spec(name: &str, m: &MosfetParams, diode: Option<DiodeParams>) -> DeviceSpec {
    DeviceSpec {
        name: name.into(),
        switch: Some((name.into(), SwitchModel::Mosfet(m.clone()))),
        diode: diode.map(|d| (format!("{name}.body"), d)),
        v_commutation: None,
        c_oss: 0.0,
    }
}

/// Energy balance over one steady-state period: P_sources = P_dissipated + ΔE/T, abs 1e-6·P_in
/// (README `transient/energy-balance`). Buck 48 V → 12 V with R_on = 10 mΩ, R_L = 20 mΩ,
/// ESR = 5 mΩ. The balance does not need exact steady state: the stored-energy change is
/// part of it.
///
/// Why 1e-6 holds: by Tellegen's theorem the PWL power quadrature sums to zero over all
/// elements, so the residual is only the mismatch of the reactive elements' quadrature and
/// their exact energy change. For one trapezoidal step the integrator gives
/// ΔE = (h/4)·(v₀ + v₁)·(i₀ + i₁) exactly (from i₀ + i₁ = 2C·(v₁ − v₀)/h, likewise for L),
/// the PWL quadrature (h/6)·(2v₀i₀ + v₀i₁ + v₁i₀ + 2v₁i₁): they differ by (h/12)·Δv·Δi.
/// Inductor: |Δi| ≤ (36 V/L)·h = 0.32 A at h = T/50 = 100 ns, Σ|Δv_L| over a period ≈ 2·ΔV_out
/// ≈ 2·(ΔI·ESR + ΔI/(8fC)) = 0.09 V, so ≤ (100 ns/12)·0.09·0.32 = 2.4e-10 J per period,
/// 4.8e-5 W; the capacitor term is of the same order. Bound ≈ 1e-4 W = 4e-7·P_in; measured
/// 9.7e-5 W.
#[test]
fn energy_balance_per_period() {
    let (f, d) = (200e3, 0.25);
    let t = 1.0 / f;
    let ck = buck(
        48.0,
        d,
        f,
        11.25e-6,
        100e-6,
        0.6,
        10e-3,
        20e-3,
        5e-3,
        (18.0, 12.0),
    );
    let res = run(&ck, t, 200.0, t / 50.0);
    let w = (res.times[0], *res.times.last().unwrap());
    let l = circuit_losses(&ck, &res, w, &[], &[]).unwrap();
    let p = l.power;
    assert!(p.p_sources > 200.0, "{p:?}");
    assert_close(p.residual, 0.0, 0.0, 1e-6 * p.p_sources);
}

/// Mode 3 vs mode 1 for the reference operating point `topology/buck-48v-12v-20a-si`:
/// 48 V → 12 V, 20 A, ΔI = 4 A, 200 kHz, example-si-100v on both sides.
///
/// Circuit: ideal switches (r_on = 0, so V_out = D·V_in = 12 V exactly), L =
/// (V_in − V_out)·D/(ΔI·f) = 11.25 µH, R = 0.6 Ω, C = 1 mF. Start at the closed-form steady
/// state: i_L(0) = I − ΔI/2 = 18 A (valley at the high-side turn-on) and
/// v_C(0) = V_out − ΔI·T·(1 − 2D)/(12·C) (mean of the integral of the triangular capacitor
/// current, constant-output approximation).
///
/// Tolerance rel 1e-3 (reason): mode 1 assumes a constant output voltage; the 2.5 mV output
/// ripple ΔI/(8fC) changes ΔI by ≈ 7e-5 relative, and the R_off = 1 MΩ leakage changes the
/// switch current by ≈ 5e-6 relative; both are well below 1e-3.
fn reference_buck() -> (Circuit, SwitchingResult) {
    let (v_in, d, f, i, di, c) = (48.0, 0.25, 200e3, 20.0, 4.0, 1e-3);
    let t = 1.0 / f;
    let l = (v_in - d * v_in) * d / (di * f);
    let v0 = d * v_in - di * t * (1.0 - 2.0 * d) / (12.0 * c);
    let ck = buck(
        v_in,
        d,
        f,
        l,
        c,
        d * v_in / i,
        0.0,
        0.0,
        0.0,
        (i - di / 2.0, v0),
    );
    let res = run(&ck, t, 50.0, t / 50.0);
    (ck, res)
}

fn buck_op() -> BuckOperatingPoint {
    BuckOperatingPoint {
        v_in: 48.0,
        v_out: 12.0,
        i_out: 20.0,
        i_ripple: 4.0,
        f_sw: 200e3,
    }
}

#[test]
fn buck_losses_equal_mode_1() {
    let (ck, res) = reference_buck();
    let m = example_si_100v();
    let specs = [mosfet_spec("HS", &m, None), mosfet_spec("LS", &m, None)];
    let t_j = [60.0, 43.0];
    let w = (res.times[0], *res.times.last().unwrap());
    let got = circuit_losses(&ck, &res, w, &specs, &t_j).unwrap();
    let want = buck_op().losses(&m, &m, (t_j[0], t_j[1])).unwrap();
    let (hs, ls) = (&got.devices[0].losses, &got.devices[1].losses);
    assert_close(hs.conduction, want.high_side.conduction, 1e-3, 0.0);
    assert_close(hs.switching, want.high_side.switching, 1e-3, 0.0);
    assert_close(ls.conduction, want.low_side.conduction, 1e-3, 0.0);
    // Low side switches at zero voltage in both modes (mode 1: exactly 0 W).
    assert_close(ls.switching, 0.0, 0.0, 1e-12);
}

/// Coupled T_j vs mode-1 `losses_coupled` with R_th,ja = 0.5 + 2 = 2.5 K/W per switch and
/// 40 °C ambient (case values: 60.0656 °C and 43.3976 °C), abs 1e-3 K. ΔT_j = R_th·ΔP: the
/// mode-3 loss deviation of ≈ 1e-4 relative of 8 W (see above) gives ≈ 2e-3·… no more than
/// 2.5 K/W · 8e-4 W = 2e-3 K in the worst case; the fixed-point stop adds ≤ 1e-6 K.
#[test]
fn coupled_junction_temperatures_equal_mode_1() {
    let (ck, res) = reference_buck();
    let m = example_si_100v();
    let specs = [mosfet_spec("HS", &m, None), mosfet_spec("LS", &m, None)];
    let mut net = ThermalNetwork::new(2);
    net.add_resistance(Some(0), None, 2.5).unwrap();
    net.add_resistance(Some(1), None, 2.5).unwrap();
    let w = (res.times[0], *res.times.last().unwrap());
    let got = circuit_losses_coupled(
        &ck,
        &res,
        w,
        &specs,
        &net,
        &[0, 1],
        40.0,
        &FixedPointOptions::default(),
    )
    .unwrap();
    let want = buck_op().losses_coupled(&m, &m, (2.5, 2.5), 40.0).unwrap();
    assert_close(got.t_j[0], want.t_j_high_side, 0.0, 1e-3);
    assert_close(got.t_j[1], want.t_j_low_side, 0.0, 1e-3);
    // Case values of topology/buck-48v-12v-20a-si (closed form in its README).
    assert_close(got.t_j[0], 60.06561080656477, 0.0, 1e-3);
    assert_close(got.t_j[1], 43.39763823766766, 0.0, 1e-3);
}

/// Half bridge at m = 0 (D = 0.5) on a split DC link (±50 V), R-L load from the switch node
/// to the midpoint, dead time 2 % of T, MOSFETs with body diodes. The circuit maps onto itself
/// under (high side ↔ low side, i → −i, t → t + T/2), so both devices have equal losses.
/// Started at the closed-form symmetric steady state of the dead-time-free circuit,
/// i(0) = −(V/2R)·tanh(R·T/(4L)); with L/R = T the remaining offset decays as e^(−t/T) and is
/// below 1e-13 after 30 periods. Tolerance rel 1e-9: what is left are round-off differences
/// between the two half periods (step times are not bit-identical).
#[test]
fn half_bridge_m0_has_equal_device_losses() {
    let (v, f, r): (f64, f64, f64) = (100.0, 50e3, 2.0);
    let t = 1.0 / f;
    let l = r * t;
    let i0 = -(v / (2.0 * r)) * (r * t / (4.0 * l)).tanh();
    let mut ck = Circuit::new();
    let (p, n, sw, m) = (
        ck.add_node("p"),
        ck.add_node("n"),
        ck.add_node("sw"),
        ck.add_node("m"),
    );
    let g = NodeId::GROUND;
    let pwm = Pwm {
        t_dead: 0.02 * t,
        ..Pwm::new(f, 0.5)
    };
    ck.voltage_source("V1", p, g, Waveform::Dc { value: v / 2.0 })
        .voltage_source("V2", g, n, Waveform::Dc { value: v / 2.0 })
        .mosfet("HS", p, sw, 0.0, R_OFF, pwm.clone(), 0.0, 0.7)
        .mosfet("LS", sw, n, 0.0, R_OFF, pwm.complement(), 0.0, 0.7)
        .inductor("L", sw, m, l, i0)
        .resistor("R", m, g, r);
    let res = run(&ck, t, 30.0, t / 50.0);
    let mo = example_si_100v();
    let specs = [
        mosfet_spec("HS", &mo, Some(example_diode())),
        mosfet_spec("LS", &mo, Some(example_diode())),
    ];
    let w = (res.times[0], *res.times.last().unwrap());
    let got = circuit_losses(&ck, &res, w, &specs, &[80.0, 80.0]).unwrap();
    let (hs, ls) = (&got.devices[0].losses, &got.devices[1].losses);
    assert!(hs.conduction > 0.0 && hs.switching > 0.0, "{hs:?}");
    assert_close(ls.conduction, hs.conduction, 1e-9, 0.0);
    assert_close(ls.switching, hs.switching, 1e-9, 0.0);
}

/// An IGBT carrying reverse current on its on-segments is rejected: V_CE0·∫i would count it as
/// a negative loss. Circuit: 10 V through the switch into 1 Ω while a 20 A source feeds the
/// same node, so the switch current is 10 A − 20 A = −10 A while on.
#[test]
fn igbt_reverse_current_is_an_error() {
    let f = 100e3;
    let mut ck = Circuit::new();
    let (p, x) = (ck.add_node("p"), ck.add_node("x"));
    let g = NodeId::GROUND;
    ck.voltage_source("V", p, g, Waveform::Dc { value: 10.0 })
        .switch("S", p, x, 0.0, R_OFF, Pwm::new(f, 0.5))
        .resistor("R", x, g, 1.0)
        .current_source("I", g, x, Waveform::Dc { value: 20.0 });
    let t = 1.0 / f;
    let res = ck
        .switching_transient(&SwitchingOptions::new(t, t / 20.0), None)
        .unwrap();
    // Generic example IGBT (not a real part).
    let igbt = IgbtParams {
        t_j_ref: 25.0,
        v_ce0_ref: 0.8,
        v_ce0_tc: -1e-3,
        r_ce_ref: 10e-3,
        r_ce_tc: 0.004,
        e_on_ref: 1e-3,
        e_off_ref: 1e-3,
        e_scaling: EnergyScaling::linear(100.0, 600.0, 25.0),
    };
    let spec = DeviceSpec {
        name: "S".into(),
        switch: Some(("S".into(), SwitchModel::Igbt(igbt))),
        diode: None,
        v_commutation: None,
        c_oss: 0.0,
    };
    let w = (0.0, *res.times.last().unwrap());
    let e = circuit_losses(&ck, &res, w, &[spec], &[25.0]).unwrap_err();
    assert!(
        matches!(e, Error::InvalidParameter(ref m) if m.contains("reverse current")),
        "{e:?}"
    );
}
