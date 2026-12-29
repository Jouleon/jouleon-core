//! Verification of the DC-DC half bridge (P1-CORE-02) against the reference cases
//! `tests/reference/topology/half-bridge-dcdc-d05` and `half-bridge-dcdc-reverse`.
//!
//! The expected values and tolerances are copied from the cases' `case.json`. They were derived
//! by hand in the cases' READMEs and recomputed by `half_bridge_oracle.py` (numerical
//! integration of the waveform and a root finder, independent of this crate). The cases
//! themselves run through the `half_bridge_losses` tool once it exists (P1-AI-02); this test
//! runs the same numbers on the core API now. The part data are the generic `example-*` parts
//! of `jouleon-library` (no real datasheet values); R_th,ja = R_th,jc (sum of the Foster
//! elements) + R_th,ca.

mod common;

use common::assert_close;
use jouleon_core::losses::MosfetParams;
use jouleon_core::topology::{HalfBridgeOperatingPoint, HalfBridgeThermalResult};

/// `example-sic-1200v`: R_th,jc = 0.10 + 0.25 = 0.35 K/W.
fn example_sic_1200v() -> (MosfetParams, f64) {
    (
        MosfetParams {
            r_ds_on_25: 25e-3,
            r_ds_on_tc: 0.004,
            e_on_ref: 500e-6,
            e_off_ref: 150e-6,
            i_ref: 40.0,
            v_ref: 800.0,
            e_on_tc: 0.0,
            e_off_tc: 0.0,
            freewheel: Default::default(),
        },
        0.35,
    )
}

/// `example-si-100v`: R_th,jc = 0.15 + 0.35 = 0.5 K/W.
fn example_si_100v() -> (MosfetParams, f64) {
    (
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
        },
        0.5,
    )
}

/// Expected values of one switch: (i_rms A, switching W, conduction W, t_j °C).
struct Side {
    i_rms: f64,
    switching: f64,
    conduction: f64,
    t_j: f64,
}

fn check(r: &HalfBridgeThermalResult, duty: f64, hs: Side, ls: Side, total: f64) {
    let l = &r.losses;
    // Tolerances from case.json: closed-form values rel 1e-12, non-zero switching rel 1e-9,
    // zero switching abs 1e-12 W, coupled values rel 1e-6 (fixed-point stop 1e-6 K).
    assert_close(l.duty, duty, 1e-12, 0.0);
    for (got, want, t_j) in [
        (&l.high_side, &hs, r.t_j_high_side),
        (&l.low_side, &ls, r.t_j_low_side),
    ] {
        assert_close(got.i_rms, want.i_rms, 1e-12, 0.0);
        assert_close(got.losses.switching, want.switching, 1e-9, 1e-12);
        assert_close(got.losses.conduction, want.conduction, 1e-6, 0.0);
        assert_close(t_j, want.t_j, 1e-6, 0.0);
    }
    assert_close(l.total(), total, 1e-6, 0.0);
}

#[test]
fn half_bridge_dcdc_d05() {
    let (sic, r_jc) = example_sic_1200v();
    let op = HalfBridgeOperatingPoint {
        v_dc: 800.0,
        v_out: 400.0,
        i_l_avg: 20.0,
        i_ripple: 8.0,
        f_sw: 50_000.0,
    };
    let r_ja = r_jc + 1.0;
    let r = op.losses_coupled(&sic, &sic, (r_ja, r_ja), 40.0).unwrap();
    check(
        &r,
        0.5,
        Side {
            i_rms: 14.236104336041748,
            switching: 14.5,
            conduction: 5.929621099961618,
            t_j: 67.57998848494819,
        },
        Side {
            i_rms: 14.236104336041748,
            switching: 0.0,
            conduction: 5.521741514503483,
            t_j: 47.4543510445797,
        },
        25.9513626144651,
    );
}

#[test]
fn half_bridge_dcdc_reverse() {
    let (si, r_jc) = example_si_100v();
    let op = HalfBridgeOperatingPoint {
        v_dc: 48.0,
        v_out: 12.0,
        i_l_avg: -20.0,
        i_ripple: 4.0,
        f_sw: 200_000.0,
    };
    let r_ja = r_jc + 2.0;
    let r = op.losses_coupled(&si, &si, (r_ja, r_ja), 40.0).unwrap();
    check(
        &r,
        0.25,
        Side {
            i_rms: 10.016652800877813,
            switching: 0.0,
            conduction: 0.44661002440473596,
            t_j: 41.11652506101184,
        },
        Side {
            i_rms: 17.349351572897472,
            switching: 7.526400000000001,
            conduction: 1.52104976658188,
            t_j: 62.6186244164547,
        },
        9.494059790986617,
    );
}
