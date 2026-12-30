//! Verification of the shared-heat-sink solve of buck and half bridge, output power and
//! efficiency (P2-CORE-10) against independent expected values:
//!
//! - reference case `tests/reference/topology/buck-shared-heatsink` (inputs and expected
//!   numbers copied from its `case.json`; hand-derived closed form in its README, cross-checked
//!   by `oracle.py` with quadrature and a nodal solve);
//! - a half-bridge boost-mode case derived by hand below (mirror of the buck case);
//! - the R_th,sa → 0 limit, which must reproduce the per-device solve with
//!   R_th,ja = R_th,jc + R_th,cs;
//! - P_out and η by hand for every topology.
//!
//! All device parameters are generic example values (`example-si-100v`, `example-igbt-1200v`
//! data restated here), not real parts.

mod common;

use common::assert_close;
use jouleon_core::coupling::FixedPointOptions;
use jouleon_core::losses::MosfetParams;
use jouleon_core::thermal::{Foster, FosterElement, HeatsinkDevice, SharedHeatsink};
use jouleon_core::topology::{
    efficiency, B6OperatingPoint, BuckOperatingPoint, HalfBridgeOperatingPoint,
};
use jouleon_core::Error;

/// `example-si-100v` with temperature coefficient `tc` in 1/K.
fn fet(tc: f64) -> MosfetParams {
    MosfetParams {
        r_ds_on_25: 0.004,
        r_ds_on_tc: tc,
        e_on_ref: 60e-6,
        e_off_ref: 40e-6,
        i_ref: 50.0,
        v_ref: 50.0,
        e_on_tc: 0.0,
        e_off_tc: 0.0,
        freewheel: Default::default(),
    }
}

fn device(r_jc: f64, r_cs: f64) -> HeatsinkDevice {
    HeatsinkDevice {
        junction_case: Foster {
            elements: vec![FosterElement { r: r_jc, tau: 1e-3 }],
        },
        r_case_sink: r_cs,
    }
}

/// Thermal input of the case: HS R_jc = 0.4, LS R_jc = 0.5, R_cs = 0.2 K/W each.
fn sink(r_sa: f64) -> SharedHeatsink {
    SharedHeatsink {
        devices: vec![device(0.4, 0.2), device(0.5, 0.2)],
        r_sink_ambient: r_sa,
    }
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

fn hb_op(i_l_avg: f64) -> HalfBridgeOperatingPoint {
    HalfBridgeOperatingPoint {
        v_dc: 48.0,
        v_out: 12.0,
        i_l_avg,
        i_ripple: 4.0,
        f_sw: 200e3,
    }
}

/// Reference case topology/buck-shared-heatsink: every `expected` entry of case.json, rel 1e-9.
#[test]
fn buck_shared_heatsink_reference_case() {
    let r = buck_op()
        .losses_coupled_shared_heatsink(
            &fet(0.0),
            &fet(0.0),
            &sink(0.5),
            40.0,
            &FixedPointOptions::default(),
        )
        .unwrap();
    let t = &r.temperatures;
    for (got, want) in [
        (r.losses.high_side.conduction, 0.4013333333333333),
        (r.losses.high_side.switching, 7.5264),
        (t.t_j[0], 49.32250666666667),
        (t.t_case[0], 46.15141333333333),
        (r.losses.low_side.conduction, 1.204),
        (t.t_j[1], 45.40866666666667),
        (t.t_case[1], 44.80666666666667),
        (r.losses.total(), 9.131733333333333),
        (t.t_sink, 44.56586666666667),
    ] {
        assert_close(got, want, 1e-9, 0.0);
    }
    assert_close(r.losses.low_side.switching, 0.0, 0.0, 1e-12);
    let p_out = buck_op().p_out().unwrap();
    assert_close(p_out, 240.0, 1e-12, 0.0);
    assert_close(
        efficiency(p_out, r.losses.total()).unwrap(),
        0.963345764061637,
        1e-9,
        0.0,
    );
}

/// Half bridge in boost mode (I = −20 A) on the same sink. Hand derivation: D = 0.25,
/// mean square 400 + 16/12 A², P_c,HS = 0.004·0.25·401.333 = 0.401333 W,
/// P_c,LS = 0.004·0.75·401.333 = 1.204 W. Valley −22 A, peak −18 A: only the LS switches hard,
/// E_on at 18 A and E_off at 22 A, P_sw,LS = 200e3·(60e-6·18 + 40e-6·22)/50·48/50 = 7.5264 W.
/// ΣP = 9.131733 W, T_s = 40 + 0.5·ΣP = 44.565867 °C, T_j,HS = T_s + 0.6·0.401333 =
/// 44.806667 °C, T_j,LS = T_s + 0.7·8.7304 = 50.677147 °C. P_out = 12·(−20) = −240 W (power
/// flows into V_dc), η = (240 − 9.131733)/240 = 0.961951111.
#[test]
fn half_bridge_boost_mode_on_shared_heatsink_by_hand() {
    let op = hb_op(-20.0);
    let r = op
        .losses_coupled_shared_heatsink(
            &fet(0.0),
            &fet(0.0),
            &sink(0.5),
            40.0,
            &FixedPointOptions::default(),
        )
        .unwrap();
    let t_s = 40.0 + 0.5 * 9.131733333333333;
    assert_close(r.losses.high_side.losses.switching, 0.0, 0.0, 1e-12);
    assert_close(r.losses.low_side.losses.switching, 7.5264, 1e-9, 0.0);
    assert_close(r.losses.total(), 9.131733333333333, 1e-9, 0.0);
    assert_close(r.temperatures.t_sink, t_s, 1e-9, 0.0);
    assert_close(
        r.temperatures.t_j[0],
        t_s + 0.6 * 0.4013333333333333,
        1e-9,
        0.0,
    );
    assert_close(r.temperatures.t_j[1], t_s + 0.7 * 8.7304, 1e-9, 0.0);
    assert_close(r.temperatures.t_j[1], 50.67714666666667, 1e-9, 0.0);
    let p_out = op.p_out().unwrap();
    assert_close(p_out, -240.0, 1e-12, 0.0);
    assert_close(
        efficiency(p_out, r.losses.total()).unwrap(),
        0.9619511111111111,
        1e-9,
        0.0,
    );
}

/// R_th,sa → 0: the sink sits at ambient, so the shared solve must equal the per-device solve
/// with R_th,ja = R_th,jc + R_th,cs (temperature-dependent R_DS(on), α = 0.007 1/K).
/// [`SharedHeatsink`] requires R_th,sa > 0 (an ideal sink is an infinite conductance), so the
/// limit uses 1e-9 K/W: the sink then rises by 1e-9·ΣP ≈ 1e-8 K. Tolerance 1e-5 K on T_j: both
/// solvers stop at a residual of 1e-6 K and the loop gain is about 0.7·1.2·0.007 ≈ 0.006, so
/// the remaining difference is far below it.
#[test]
fn zero_sink_resistance_equals_per_device_solve() {
    let opts = FixedPointOptions::default();
    let (hs, ls) = (fet(0.007), fet(0.007));
    let r_ja = (0.4 + 0.2, 0.5 + 0.2);
    let shared = buck_op()
        .losses_coupled_shared_heatsink(&hs, &ls, &sink(1e-9), 40.0, &opts)
        .unwrap();
    let single = buck_op().losses_coupled(&hs, &ls, r_ja, 40.0).unwrap();
    assert_close(shared.temperatures.t_j[0], single.t_j_high_side, 0.0, 1e-5);
    assert_close(shared.temperatures.t_j[1], single.t_j_low_side, 0.0, 1e-5);
    assert_close(shared.losses.total(), single.losses.total(), 1e-6, 0.0);
    assert_close(shared.temperatures.t_sink, 40.0, 0.0, 1e-7);
    for i in [20.0, -20.0, 1.0] {
        let shared = hb_op(i)
            .losses_coupled_shared_heatsink(&hs, &ls, &sink(1e-9), 40.0, &opts)
            .unwrap();
        let single = hb_op(i).losses_coupled(&hs, &ls, r_ja, 40.0).unwrap();
        assert_close(shared.temperatures.t_j[0], single.t_j_high_side, 0.0, 1e-5);
        assert_close(shared.temperatures.t_j[1], single.t_j_low_side, 0.0, 1e-5);
        assert_close(shared.losses.total(), single.losses.total(), 1e-6, 0.0);
    }
}

/// Energy balance with temperature-dependent losses: the sink carries ΣP and each branch its
/// own loss (closed form of the network, evaluated on the solver's own losses).
#[test]
fn temperature_dependent_case_satisfies_network_closed_form() {
    let r = buck_op()
        .losses_coupled_shared_heatsink(
            &fet(0.007),
            &fet(0.007),
            &sink(0.5),
            40.0,
            &FixedPointOptions::default(),
        )
        .unwrap();
    let (p_hs, p_ls) = (r.losses.high_side.total(), r.losses.low_side.total());
    let t = &r.temperatures;
    // Tolerance 1e-5 K: fixed-point residual 1e-6 K (FixedPointOptions::default).
    assert_close(t.t_sink, 40.0 + 0.5 * (p_hs + p_ls), 0.0, 1e-5);
    assert_close(t.t_j[0], t.t_sink + 0.6 * p_hs, 0.0, 1e-5);
    assert_close(t.t_j[1], t.t_sink + 0.7 * p_ls, 0.0, 1e-5);
    // Hotter than the tc = 0 case: R_DS(on) rises above 25 °C.
    assert!(r.losses.total() > 9.131733333333333);
}

#[test]
fn shared_heatsink_rejects_wrong_device_count() {
    let mut s = sink(0.5);
    s.devices.push(device(0.4, 0.2));
    let opts = FixedPointOptions::default();
    let e = buck_op().losses_coupled_shared_heatsink(&fet(0.0), &fet(0.0), &s, 40.0, &opts);
    assert!(matches!(e, Err(Error::InvalidParameter(_))));
    let e = hb_op(5.0).losses_coupled_shared_heatsink(&fet(0.0), &fet(0.0), &s, 40.0, &opts);
    assert!(matches!(e, Err(Error::InvalidParameter(_))));
    let e =
        buck_op().losses_coupled_shared_heatsink(&fet(0.0), &fet(0.0), &sink(0.5), f64::NAN, &opts);
    assert!(e.is_err());
}

/// B6: P_out = 3/2·(m·V_dc/2)·Î·cos φ. 600 V, m = 0.9, Î = 100 A, cos φ = 0.85:
/// V̂_ph = 270 V, P_out = 1.5·270·100·0.85 = 34 425 W; generator mode (cos φ = −0.85) −34 425 W.
/// With the loss of reference case topology/b6-shared-heatsink (500.5239425232866 W, its
/// case.json): η = 34425/(34425 + 500.5239425232866) = 0.98566882.
#[test]
fn b6_output_power_and_efficiency_by_hand() {
    let mut op = B6OperatingPoint {
        v_dc: 600.0,
        i_peak: 100.0,
        m: 0.9,
        cos_phi: 0.85,
        f_sw: 10e3,
    };
    assert_close(op.p_out().unwrap(), 34425.0, 1e-12, 0.0);
    let p_loss = 500.5239425232866;
    assert_close(
        efficiency(op.p_out().unwrap(), p_loss).unwrap(),
        34425.0 / (34425.0 + p_loss),
        1e-12,
        0.0,
    );
    // Lossless power balance of the switch currents: per leg the DC rail delivers
    // I_avg,T − I_avg,D = Î·m·cos φ/4 (module docs), so 3·V_dc·Î·m·cos φ/4 = P_out.
    let (a_t, _) = op.igbt_currents().unwrap();
    let (a_d, _) = op.diode_currents().unwrap();
    assert_close(3.0 * 600.0 * (a_t - a_d), 34425.0, 1e-12, 0.0);
    op.cos_phi = -0.85;
    assert_close(op.p_out().unwrap(), -34425.0, 1e-12, 0.0);
    op.m = 0.0;
    assert_eq!(op.p_out().unwrap(), 0.0);
    op.m = 1.5;
    assert!(op.p_out().is_err());
}

#[test]
fn buck_and_half_bridge_output_power_by_hand() {
    assert_close(buck_op().p_out().unwrap(), 240.0, 1e-12, 0.0);
    assert_close(hb_op(20.0).p_out().unwrap(), 240.0, 1e-12, 0.0);
    assert_close(hb_op(-5.0).p_out().unwrap(), -60.0, 1e-12, 0.0);
    // 240 W out, 9.131733 W loss: η = 240/249.131733.
    assert_close(
        efficiency(240.0, 9.131733333333333).unwrap(),
        0.963345764061637,
        1e-9,
        0.0,
    );
    let mut bad = buck_op();
    bad.v_out = 50.0;
    assert!(bad.p_out().is_err());
}
