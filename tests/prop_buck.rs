//! Property tests for the synchronous buck converter (P1-VER-03).
//!
//! Invariants are taken from the model statement in `topology` and from circuit theory, not
//! from the implementation:
//! - the inductor current flows either through the high-side switch (fraction D of the period)
//!   or through the low-side switch (fraction 1 − D), so Σ I_rms,k² = I_L,rms² with
//!   I_L,rms² = I_out² + ΔI²/12 (DC plus triangular ripple, Erickson & Maksimović,
//!   *Fundamentals of Power Electronics*, 3rd ed., app. A);
//! - conduction loss I²·R_DS(on) and the linearly scaled switching loss
//!   f_sw · E · (I/I_ref) · (V/V_ref) rise with current, frequency, R_DS(on) and energies;
//! - invalid input returns `Err`, never a panic or NaN; results are deterministic.

mod common;

use common::assert_close;
use jouleon_core::losses::{Losses, MosfetParams};
use jouleon_core::topology::{BuckLosses, BuckOperatingPoint};
use proptest::prelude::*;

/// A valid CCM operating point: 0 < V_out < V_in, f_sw > 0, I_out ≥ 0, ΔI ≥ 0.
fn op_strategy() -> impl Strategy<Value = BuckOperatingPoint> {
    (
        1.0f64..1000.0,
        0.01f64..0.99,
        0.0f64..200.0,
        0.0f64..100.0,
        1e3f64..2e6,
    )
        .prop_map(|(v_in, d, i_out, i_ripple, f_sw)| BuckOperatingPoint {
            v_in,
            v_out: d * v_in,
            i_out,
            i_ripple,
            f_sw,
        })
}

/// Plausible MOSFET parameters with a non-negative temperature coefficient.
fn fet_strategy() -> impl Strategy<Value = MosfetParams> {
    (
        1e-4f64..1.0,
        0.0f64..0.01,
        0.0f64..1e-3,
        0.0f64..1e-3,
        1.0f64..500.0,
        10.0f64..1500.0,
    )
        .prop_map(
            |(r_ds_on_25, r_ds_on_tc, e_on_ref, e_off_ref, i_ref, v_ref)| MosfetParams {
                r_ds_on_25,
                r_ds_on_tc,
                e_on_ref,
                e_off_ref,
                i_ref,
                v_ref,
            },
        )
}

/// Junction temperature in °C inside the usual datasheet range (−40 … 175 °C). With
/// r_ds_on_tc < 0.01 1/K, R_DS(on) stays positive here (1 − 0.01 · 65 > 0).
fn t_j_strategy() -> impl Strategy<Value = f64> {
    -40.0f64..175.0
}

fn i_l_rms_sq(op: &BuckOperatingPoint) -> f64 {
    // DC plus triangular ripple of peak-to-peak ΔI: I² + ΔI²/12.
    op.i_out * op.i_out + op.i_ripple * op.i_ripple / 12.0
}

fn losses_bits(l: &Losses) -> [u64; 2] {
    [l.conduction.to_bits(), l.switching.to_bits()]
}

fn buck_bits(l: &BuckLosses) -> [u64; 4] {
    let [a, b] = losses_bits(&l.high_side);
    let [c, d] = losses_bits(&l.low_side);
    [a, b, c, d]
}

fn total(op: &BuckOperatingPoint, hs: &MosfetParams, ls: &MosfetParams, t_j: (f64, f64)) -> f64 {
    op.losses(hs, ls, t_j).unwrap().total()
}

proptest! {
    #![proptest_config(common::proptest_config())]

    // ---- RMS split -------------------------------------------------------------------------

    #[test]
    fn rms_split_conserves_i2r(op in op_strategy()) {
        let (i_hs, i_ls) = op.switch_rms_currents();
        assert_close(i_hs * i_hs + i_ls * i_ls, i_l_rms_sq(&op), 1e-12, 1e-12);
    }

    #[test]
    fn rms_split_follows_duty(op in op_strategy()) {
        // High side conducts for D·T, low side for (1 − D)·T, D = V_out / V_in.
        let d = op.v_out / op.v_in;
        let (i_hs, i_ls) = op.switch_rms_currents();
        assert_close(op.duty(), d, 1e-14, 0.0);
        assert_close(i_hs * i_hs, d * i_l_rms_sq(&op), 1e-12, 1e-12);
        assert_close(i_ls * i_ls, (1.0 - d) * i_l_rms_sq(&op), 1e-12, 1e-12);
    }

    #[test]
    fn conduction_loss_of_equal_switches_equals_inductor_i2r(
        op in op_strategy(), fet in fet_strategy(), t_j in t_j_strategy()
    ) {
        // Two identical switches at the same T_j act like one resistor R_DS(on)(T_j) that
        // carries the inductor current all the time: P_cond = I_L,rms² · R_DS(on)(T_j).
        let l = op.losses(&fet, &fet, (t_j, t_j)).unwrap();
        let r = fet.r_ds_on_25 * (1.0 + fet.r_ds_on_tc * (t_j - 25.0));
        assert_close(
            l.high_side.conduction + l.low_side.conduction,
            i_l_rms_sq(&op) * r,
            1e-12,
            1e-15,
        );
    }

    #[test]
    fn total_is_sum_of_parts(
        op in op_strategy(), hs in fet_strategy(), ls in fet_strategy(),
        t_hs in t_j_strategy(), t_ls in t_j_strategy()
    ) {
        let l = op.losses(&hs, &ls, (t_hs, t_ls)).unwrap();
        let sum = l.high_side.conduction + l.high_side.switching
            + l.low_side.conduction + l.low_side.switching;
        assert_close(l.total(), sum, 1e-14, 0.0);
        let added = l.high_side + l.low_side;
        assert_close(added.total(), l.total(), 1e-14, 0.0);
    }

    // ---- Physical range of the result -------------------------------------------------------

    #[test]
    fn losses_are_finite_and_non_negative(
        op in op_strategy(), hs in fet_strategy(), ls in fet_strategy(),
        t_hs in t_j_strategy(), t_ls in t_j_strategy()
    ) {
        let l = op.losses(&hs, &ls, (t_hs, t_ls)).unwrap();
        for p in [l.high_side.conduction, l.high_side.switching, l.low_side.conduction, l.low_side.switching] {
            prop_assert!(p.is_finite() && p >= 0.0, "loss {p} in {l:?}");
        }
    }

    // ---- Monotonicity -----------------------------------------------------------------------

    #[test]
    fn losses_rise_with_output_current(
        op in op_strategy(), hs in fet_strategy(), ls in fet_strategy(),
        t_j in t_j_strategy(), di in 0.0f64..100.0
    ) {
        let higher = BuckOperatingPoint { i_out: op.i_out + di, ..op.clone() };
        let a = op.losses(&hs, &ls, (t_j, t_j)).unwrap();
        let b = higher.losses(&hs, &ls, (t_j, t_j)).unwrap();
        prop_assert!(a.high_side.conduction <= b.high_side.conduction);
        prop_assert!(a.low_side.conduction <= b.low_side.conduction);
        prop_assert!(a.high_side.switching <= b.high_side.switching);
        // Symmetric switching rule (#42): in forced CCM (valley I_out − ΔI/2 < 0) the low side
        // turns off hard at |I_out − ΔI/2|, which falls as I_out rises. So the low-side
        // switching loss is non-increasing in I_out, and the total is monotone only while the
        // valley is ≥ 0 (low side fully soft), not in general for two different parts.
        prop_assert!(b.low_side.switching <= a.low_side.switching, "{a:?} vs {b:?}");
        if op.i_out >= op.i_ripple / 2.0 {
            prop_assert!(a.total() <= b.total(), "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn conduction_loss_rises_with_ripple(
        op in op_strategy(), hs in fet_strategy(), ls in fet_strategy(),
        t_j in t_j_strategy(), dr in 0.0f64..100.0
    ) {
        // I_rms² = I² + ΔI²/12 rises with ΔI. (Switching loss need not: the turn-on current
        // falls while the turn-off current rises.)
        let higher = BuckOperatingPoint { i_ripple: op.i_ripple + dr, ..op.clone() };
        let a = op.losses(&hs, &ls, (t_j, t_j)).unwrap();
        let b = higher.losses(&hs, &ls, (t_j, t_j)).unwrap();
        prop_assert!(a.high_side.conduction <= b.high_side.conduction);
        prop_assert!(a.low_side.conduction <= b.low_side.conduction);
    }

    #[test]
    fn losses_rise_with_switching_frequency(
        op in op_strategy(), hs in fet_strategy(), ls in fet_strategy(),
        t_j in t_j_strategy(), k in 1.0f64..10.0
    ) {
        let higher = BuckOperatingPoint { f_sw: op.f_sw * k, ..op.clone() };
        prop_assert!(total(&op, &hs, &ls, (t_j, t_j)) <= total(&higher, &hs, &ls, (t_j, t_j)));
    }

    #[test]
    fn losses_rise_with_r_ds_on(
        op in op_strategy(), fet in fet_strategy(), t_j in t_j_strategy(), k in 1.0f64..10.0
    ) {
        let worse = MosfetParams { r_ds_on_25: fet.r_ds_on_25 * k, ..fet.clone() };
        let a = op.losses(&fet, &fet, (t_j, t_j)).unwrap();
        let b = op.losses(&worse, &worse, (t_j, t_j)).unwrap();
        prop_assert!(a.high_side.conduction <= b.high_side.conduction);
        prop_assert!(a.low_side.conduction <= b.low_side.conduction);
        prop_assert!(a.total() <= b.total());
    }

    #[test]
    fn losses_rise_with_switching_energies(
        op in op_strategy(), fet in fet_strategy(), t_j in t_j_strategy(),
        de_on in 0.0f64..1e-3, de_off in 0.0f64..1e-3
    ) {
        let worse = MosfetParams {
            e_on_ref: fet.e_on_ref + de_on,
            e_off_ref: fet.e_off_ref + de_off,
            ..fet.clone()
        };
        let a = op.losses(&fet, &fet, (t_j, t_j)).unwrap();
        let b = op.losses(&worse, &fet, (t_j, t_j)).unwrap();
        prop_assert!(a.high_side.switching <= b.high_side.switching);
    }

    #[test]
    fn losses_rise_with_junction_temperature_for_positive_tc(
        op in op_strategy(), fet in fet_strategy(), t_j in t_j_strategy(), dt in 0.0f64..100.0
    ) {
        // R_DS(on) has a positive temperature coefficient for Si/SiC MOSFETs.
        let a = op.losses(&fet, &fet, (t_j, t_j)).unwrap();
        let b = op.losses(&fet, &fet, (t_j + dt, t_j + dt)).unwrap();
        prop_assert!(a.high_side.conduction <= b.high_side.conduction);
        prop_assert!(a.low_side.conduction <= b.low_side.conduction);
    }

    // ---- Scaling ----------------------------------------------------------------------------

    #[test]
    fn switching_loss_is_proportional_to_frequency(
        op in op_strategy(), fet in fet_strategy(), k in 0.1f64..10.0
    ) {
        // P_sw = f_sw · E_sw: switching energies per cycle do not depend on f_sw.
        let scaled = BuckOperatingPoint { f_sw: op.f_sw * k, ..op.clone() };
        let a = op.losses(&fet, &fet, (25.0, 25.0)).unwrap();
        let b = scaled.losses(&fet, &fet, (25.0, 25.0)).unwrap();
        assert_close(b.high_side.switching, k * a.high_side.switching, 1e-12, 1e-300);
        // Conduction loss does not depend on f_sw.
        assert_close(b.high_side.conduction, a.high_side.conduction, 1e-14, 0.0);
        assert_close(b.low_side.conduction, a.low_side.conduction, 1e-14, 0.0);
    }

    #[test]
    fn switching_loss_without_ripple_matches_closed_form(
        op in op_strategy(), fet in fet_strategy()
    ) {
        // ΔI = 0: the high side turns on and off at I_out and blocks V_in:
        // P_sw = f_sw · (E_on + E_off) · (I_out / I_ref) · (V_in / V_ref).
        let op = BuckOperatingPoint { i_ripple: 0.0, ..op };
        let l = op.losses(&fet, &fet, (25.0, 25.0)).unwrap();
        let want = op.f_sw * (fet.e_on_ref + fet.e_off_ref) * (op.i_out / fet.i_ref)
            * (op.v_in / fet.v_ref);
        assert_close(l.high_side.switching, want, 1e-12, 1e-300);
    }

    // ---- Determinism ------------------------------------------------------------------------

    #[test]
    fn losses_are_deterministic(
        op in op_strategy(), hs in fet_strategy(), ls in fet_strategy(),
        t_hs in t_j_strategy(), t_ls in t_j_strategy()
    ) {
        let a = op.losses(&hs, &ls, (t_hs, t_ls)).unwrap();
        let b = op.losses(&hs, &ls, (t_hs, t_ls)).unwrap();
        prop_assert_eq!(buck_bits(&a), buck_bits(&b));
        let (a0, a1) = op.switch_rms_currents();
        let (b0, b1) = op.switch_rms_currents();
        prop_assert_eq!([a0.to_bits(), a1.to_bits()], [b0.to_bits(), b1.to_bits()]);
    }

    // ---- Invalid input ----------------------------------------------------------------------

    #[test]
    fn v_out_not_below_v_in_is_rejected(
        op in op_strategy(), fet in fet_strategy(), k in 1.0f64..10.0
    ) {
        // A buck converter can only step down: V_out ≥ V_in is outside the model.
        let bad = BuckOperatingPoint { v_out: op.v_in * k, ..op };
        prop_assert!(bad.validate().is_err());
        prop_assert!(bad.losses(&fet, &fet, (25.0, 25.0)).is_err());
    }

    #[test]
    fn non_positive_or_negative_fields_are_rejected(
        op in op_strategy(), fet in fet_strategy(), field in 0usize..5, x in -1e3f64..0.0
    ) {
        // v_in, v_out, f_sw must be > 0; i_out and i_ripple must be ≥ 0. `x` is ≤ 0 for the
        // first three and is made strictly negative for the last two.
        let mut bad = op;
        match field {
            0 => bad.v_in = x,
            1 => bad.v_out = x,
            2 => bad.f_sw = x,
            3 => bad.i_out = x - 1e-3,
            _ => bad.i_ripple = x - 1e-3,
        }
        prop_assert!(bad.validate().is_err(), "{bad:?}");
        prop_assert!(bad.losses(&fet, &fet, (25.0, 25.0)).is_err(), "{bad:?}");
    }

    #[test]
    fn nan_field_is_rejected(op in op_strategy(), fet in fet_strategy(), field in 0usize..5) {
        let mut bad = op;
        match field {
            0 => bad.v_in = f64::NAN,
            1 => bad.v_out = f64::NAN,
            2 => bad.f_sw = f64::NAN,
            3 => bad.i_out = f64::NAN,
            _ => bad.i_ripple = f64::NAN,
        }
        prop_assert!(bad.losses(&fet, &fet, (25.0, 25.0)).is_err(), "{bad:?}");
    }

    #[test]
    #[ignore = "bug: #37 P1-CORE-08 B1 – buck operating point accepts ±inf fields and returns inf/NaN losses"]
    fn infinite_field_is_rejected(
        op in op_strategy(), fet in fet_strategy(), field in 0usize..5, neg in any::<bool>()
    ) {
        let inf = if neg { f64::NEG_INFINITY } else { f64::INFINITY };
        let mut bad = op;
        match field {
            0 => bad.v_in = inf,
            1 => bad.v_out = inf,
            2 => bad.f_sw = inf,
            3 => bad.i_out = inf,
            _ => bad.i_ripple = inf,
        }
        let res = bad.losses(&fet, &fet, (25.0, 25.0));
        prop_assert!(res.is_err(), "{bad:?} gave {res:?}");
    }

    #[test]
    #[ignore = "bug: #37 P1-CORE-08 B2 – BuckOperatingPoint::losses does not validate MosfetParams and returns NaN/inf/negative losses"]
    fn invalid_mosfet_params_are_rejected(
        op in op_strategy(), fet in fet_strategy(), field in 0usize..6, which in 0usize..3
    ) {
        // R_DS(on) and energies must be finite and ≥ 0, I_ref and V_ref finite and > 0,
        // the temperature coefficient finite.
        let bad_value = [f64::NAN, f64::INFINITY, -1.0][which];
        let mut bad = fet.clone();
        match field {
            0 => bad.r_ds_on_25 = bad_value,
            1 => bad.r_ds_on_tc = if which == 2 { f64::NEG_INFINITY } else { bad_value },
            2 => bad.e_on_ref = bad_value,
            3 => bad.e_off_ref = bad_value,
            4 => bad.i_ref = if which == 2 { 0.0 } else { bad_value },
            _ => bad.v_ref = if which == 2 { 0.0 } else { bad_value },
        }
        let res_hs = op.losses(&bad, &fet, (25.0, 25.0));
        let res_ls = op.losses(&fet, &bad, (25.0, 25.0));
        prop_assert!(res_hs.is_err(), "high side {bad:?} gave {res_hs:?}");
        prop_assert!(res_ls.is_err(), "low side {bad:?} gave {res_ls:?}");
    }

    #[test]
    #[ignore = "bug: #37 P1-CORE-08 B3 – BuckOperatingPoint::losses accepts a non-finite junction temperature and returns NaN/inf"]
    fn non_finite_junction_temperature_is_rejected(
        op in op_strategy(), fet in fet_strategy(), which in 0usize..3, side in any::<bool>()
    ) {
        let t = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY][which];
        let t_j = if side { (t, 25.0) } else { (25.0, t) };
        let res = op.losses(&fet, &fet, t_j);
        prop_assert!(res.is_err(), "t_j = {t_j:?} gave {res:?}");
    }
}
