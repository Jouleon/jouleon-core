//! Property tests for MOSFET loss models and electro-thermal coupling (P1-VER-03).
//!
//! Expected behaviour from the model statements:
//! - `R_DS(on)(T) = R_25 · (1 + α (T − 25 °C))`, `P_cond = I² R`,
//!   `P_sw = f · (E_on + E_off) · (I/I_ref) · (V/V_ref)` (module doc of `losses`);
//! - the coupled fixed point satisfies `T_j = T_a + R_th · P(T_j)`; for a linear
//!   `P(T) = P0 (1 + α (T − 25))` it has the closed form
//!   `T_j = (T_a + R P0 (1 − 25 α)) / (1 − R P0 α)` and exists only for `R P0 α < 1`
//!   (otherwise thermal runaway).

mod common;

use common::assert_close;
use jouleon_core::coupling::solve_junction_temperature;
use jouleon_core::losses::MosfetParams;
use jouleon_core::topology::BuckOperatingPoint;
use jouleon_core::Error;
use proptest::prelude::*;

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

/// Operating point and switch for the coupled buck. The ranges keep the loop gain
/// R_th · dP/dT = R_th · I_rms² · R_25 · α ≤ 5 K/W · 900 A² · 0.02 Ω · 0.008 1/K = 0.72 < 1,
/// so the fixed point exists and the iteration converges.
fn coupled_case() -> impl Strategy<Value = (BuckOperatingPoint, MosfetParams)> {
    (
        (
            5.0f64..100.0,
            0.05f64..0.95,
            0.0f64..25.0,
            0.0f64..10.0,
            1e4f64..5e5,
        ),
        (
            1e-3f64..0.02,
            0.0f64..0.008,
            0.0f64..50e-6,
            0.0f64..50e-6,
            10.0f64..100.0,
            24.0f64..600.0,
        ),
    )
        .prop_map(
            |((v_in, d, i_out, i_ripple, f_sw), (r, tc, e_on, e_off, i_ref, v_ref))| {
                (
                    BuckOperatingPoint {
                        v_in,
                        v_out: d * v_in,
                        i_out,
                        i_ripple,
                        f_sw,
                    },
                    MosfetParams {
                        r_ds_on_25: r,
                        r_ds_on_tc: tc,
                        e_on_ref: e_on,
                        e_off_ref: e_off,
                        i_ref,
                        v_ref,
                    },
                )
            },
        )
}

fn r_th_strategy() -> impl Strategy<Value = f64> {
    0.1f64..5.0
}

fn t_a_strategy() -> impl Strategy<Value = f64> {
    -40.0f64..85.0
}

proptest! {
    #![proptest_config(common::proptest_config())]

    // ---- MOSFET model -----------------------------------------------------------------------

    #[test]
    fn r_ds_on_equals_r25_at_25_c(fet in fet_strategy()) {
        assert_close(fet.r_ds_on(25.0), fet.r_ds_on_25, 1e-15, 0.0);
    }

    #[test]
    fn r_ds_on_rises_with_temperature_for_positive_tc(
        fet in fet_strategy(), t in -40.0f64..175.0, dt in 0.0f64..100.0
    ) {
        prop_assert!(fet.r_ds_on(t) <= fet.r_ds_on(t + dt));
    }

    #[test]
    fn conduction_loss_scales_with_current_squared(
        fet in fet_strategy(), i in 0.0f64..500.0, k in 0.0f64..10.0, t in -40.0f64..175.0
    ) {
        assert_close(fet.conduction_loss(k * i, t), k * k * fet.conduction_loss(i, t), 1e-12, 1e-300);
        assert_close(fet.conduction_loss(i, t), i * i * fet.r_ds_on(t), 1e-14, 1e-300);
    }

    #[test]
    fn switching_loss_is_bilinear_in_current_and_voltage(
        fet in fet_strategy(), i in 0.0f64..500.0, v in 0.0f64..1500.0, f in 1e3f64..2e6,
        ki in 0.0f64..10.0, kv in 0.0f64..10.0, kf in 0.0f64..10.0
    ) {
        // E_sw ∝ I · V (linear scaling from the datasheet test point), P_sw ∝ f_sw.
        let base = fet.switching_loss(i, v, f);
        assert_close(fet.switching_loss(ki * i, kv * v, kf * f), ki * kv * kf * base, 1e-12, 1e-300);
    }

    #[test]
    fn switching_loss_at_reference_point(fet in fet_strategy(), f in 1e3f64..2e6) {
        assert_close(
            fet.switching_loss(fet.i_ref, fet.v_ref, f),
            f * (fet.e_on_ref + fet.e_off_ref),
            1e-12,
            1e-300,
        );
    }

    // ---- Fixed-point solver -----------------------------------------------------------------

    #[test]
    fn fixed_point_matches_closed_form_for_linear_loss(
        p0 in 0.0f64..100.0, alpha in 0.0f64..0.01, t_a in t_a_strategy(), gain in 0.0f64..0.8
    ) {
        // Pick R_th so that the loop gain R · P0 · α is `gain` < 1 (fixed point exists).
        let r = if p0 * alpha > 0.0 { gain / (p0 * alpha) } else { 1.0 };
        let r = r.min(10.0);
        let res = solve_junction_temperature(|t| p0 * (1.0 + alpha * (t - 25.0)), r, t_a, 1e-9, 1000)
            .unwrap();
        let exact = (t_a + r * p0 * (1.0 - 25.0 * alpha)) / (1.0 - r * p0 * alpha);
        // Iteration error ≤ tol · g/(1 − g) ≤ 4e-9 K for g ≤ 0.8.
        assert_close(res.t_j, exact, 1e-9, 1e-6);
        assert_close(res.loss, p0 * (1.0 + alpha * (res.t_j - 25.0)), 1e-12, 1e-12);
    }

    #[test]
    fn fixed_point_reports_runaway(
        p0 in 1.0f64..100.0, alpha in 1e-3f64..0.01, t_a in 25.0f64..85.0, gain in 1.5f64..10.0
    ) {
        // Loop gain > 1: the iteration diverges from T_a, no stable fixed point.
        let r = gain / (p0 * alpha);
        let res = solve_junction_temperature(|t| p0 * (1.0 + alpha * (t - 25.0)), r, t_a, 1e-6, 200);
        prop_assert!(matches!(res, Err(Error::NoConvergence { .. })), "{res:?}");
    }

    #[test]
    fn fixed_point_with_nan_loss_is_an_error(t_a in t_a_strategy(), r in r_th_strategy()) {
        let res = solve_junction_temperature(|_| f64::NAN, r, t_a, 1e-6, 100);
        prop_assert!(res.is_err(), "{res:?}");
    }

    // ---- Coupled buck -----------------------------------------------------------------------

    #[test]
    fn coupled_junction_temperature_is_consistent_with_losses(
        (op, fet) in coupled_case(), r_hs in r_th_strategy(), r_ls in r_th_strategy(),
        t_a in t_a_strategy()
    ) {
        let r = op.losses_coupled(&fet, &fet, (r_hs, r_ls), t_a).unwrap();
        // T_j = T_a + R_th · P(T_j); the solver stops at |ΔT| < 1e-6 K and the loop gain is
        // < 1, so the residual is below 1e-6 K. 1e-5 K leaves margin for rounding.
        assert_close(r.t_j_high_side, t_a + r_hs * r.losses.high_side.total(), 1e-12, 1e-5);
        assert_close(r.t_j_low_side, t_a + r_ls * r.losses.low_side.total(), 1e-12, 1e-5);
        // Losses are ≥ 0, so the junction is never cooler than ambient.
        prop_assert!(r.t_j_high_side >= t_a - 1e-9);
        prop_assert!(r.t_j_low_side >= t_a - 1e-9);
        // The reported losses are the uncoupled losses at the reported junction temperatures.
        let l = op.losses(&fet, &fet, (r.t_j_high_side, r.t_j_low_side)).unwrap();
        assert_close(r.losses.total(), l.total(), 1e-14, 0.0);
    }

    #[test]
    fn coupled_without_temperature_coefficient_equals_uncoupled(
        (op, fet) in coupled_case(), r_hs in r_th_strategy(), r_ls in r_th_strategy(),
        t_a in t_a_strategy()
    ) {
        let fet = MosfetParams { r_ds_on_tc: 0.0, ..fet };
        let r = op.losses_coupled(&fet, &fet, (r_hs, r_ls), t_a).unwrap();
        let l = op.losses(&fet, &fet, (25.0, 25.0)).unwrap();
        assert_close(r.losses.total(), l.total(), 1e-12, 1e-300);
    }

    #[test]
    fn junction_temperature_rises_with_r_th(
        (op, fet) in coupled_case(), r in r_th_strategy(), dr in 0.0f64..5.0, t_a in t_a_strategy()
    ) {
        // Cap R_th at 5 K/W so the loop gain stays ≤ 0.72 (see `coupled_case`).
        let r2 = (r + dr).min(5.0);
        let a = op.losses_coupled(&fet, &fet, (r, r), t_a).unwrap();
        let b = op.losses_coupled(&fet, &fet, (r2, r2), t_a).unwrap();
        // 2e-6 K: both results carry the solver tolerance of 1e-6 K.
        prop_assert!(a.t_j_high_side <= b.t_j_high_side + 2e-6, "{a:?} vs {b:?}");
        // Low side only while the valley I_out − ΔI/2 ≥ 0: in forced CCM its hard turn-off
        // at |I_out − ΔI/2| (symmetric switching rule, #42) shrinks as I_out rises, so its
        // loss and T_j may fall.
        if op.i_out >= op.i_ripple / 2.0 {
            prop_assert!(a.t_j_low_side <= b.t_j_low_side + 2e-6, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn junction_temperature_rises_with_ambient(
        (op, fet) in coupled_case(), r in r_th_strategy(), t_a in t_a_strategy(), dt in 0.0f64..50.0
    ) {
        let a = op.losses_coupled(&fet, &fet, (r, r), t_a).unwrap();
        let b = op.losses_coupled(&fet, &fet, (r, r), t_a + dt).unwrap();
        prop_assert!(a.t_j_high_side <= b.t_j_high_side + 2e-6, "{a:?} vs {b:?}");
        // Low side only while the valley I_out − ΔI/2 ≥ 0: in forced CCM its hard turn-off
        // at |I_out − ΔI/2| (symmetric switching rule, #42) shrinks as I_out rises, so its
        // loss and T_j may fall.
        if op.i_out >= op.i_ripple / 2.0 {
            prop_assert!(a.t_j_low_side <= b.t_j_low_side + 2e-6, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn junction_temperature_rises_with_output_current(
        (op, fet) in coupled_case(), r in r_th_strategy(), t_a in t_a_strategy(), di in 0.0f64..5.0
    ) {
        // i_out + di ≤ 30 A keeps the loop gain ≤ 5 · (30² + 10²/12) · 0.02 · 0.008 < 1.
        let higher = BuckOperatingPoint { i_out: op.i_out + di, ..op.clone() };
        let a = op.losses_coupled(&fet, &fet, (r, r), t_a).unwrap();
        let b = higher.losses_coupled(&fet, &fet, (r, r), t_a).unwrap();
        prop_assert!(a.t_j_high_side <= b.t_j_high_side + 2e-6, "{a:?} vs {b:?}");
        // Low side only while the valley I_out − ΔI/2 ≥ 0: in forced CCM its hard turn-off
        // at |I_out − ΔI/2| (symmetric switching rule, #42) shrinks as I_out rises, so its
        // loss and T_j may fall.
        if op.i_out >= op.i_ripple / 2.0 {
            prop_assert!(a.t_j_low_side <= b.t_j_low_side + 2e-6, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn coupled_reports_thermal_runaway(
        (op, fet) in coupled_case(), gain in 2.0f64..10.0, t_a in 25.0f64..85.0
    ) {
        // Force a loop gain R_th · I_hs,rms² · R_25 · α ≥ 2 on the high side.
        let (i_hs, _) = op.switch_rms_currents();
        let fet = MosfetParams { r_ds_on_tc: 0.006, ..fet };
        let slope = i_hs * i_hs * fet.r_ds_on_25 * fet.r_ds_on_tc;
        prop_assume!(slope > 1e-6);
        let r_hs = gain / slope;
        let res = op.losses_coupled(&fet, &fet, (r_hs, 1.0), t_a);
        prop_assert!(matches!(res, Err(Error::NoConvergence { .. })), "{res:?}");
    }

    #[test]
    fn coupled_rejects_nan_thermal_input(
        (op, fet) in coupled_case(), r in r_th_strategy(), t_a in t_a_strategy(), which in 0usize..3
    ) {
        let (r_th, t) = match which {
            0 => ((f64::NAN, r), t_a),
            1 => ((r, f64::NAN), t_a),
            _ => ((r, r), f64::NAN),
        };
        let res = op.losses_coupled(&fet, &fet, r_th, t);
        prop_assert!(res.is_err(), "{res:?}");
    }

    #[test]
    fn coupled_rejects_invalid_operating_point(
        (op, fet) in coupled_case(), r in r_th_strategy(), t_a in t_a_strategy()
    ) {
        let bad = BuckOperatingPoint { v_out: op.v_in, ..op };
        prop_assert!(bad.losses_coupled(&fet, &fet, (r, r), t_a).is_err());
    }

    #[test]
    fn coupled_is_deterministic(
        (op, fet) in coupled_case(), r in r_th_strategy(), t_a in t_a_strategy()
    ) {
        let a = op.losses_coupled(&fet, &fet, (r, r), t_a).unwrap();
        let b = op.losses_coupled(&fet, &fet, (r, r), t_a).unwrap();
        prop_assert_eq!(a.t_j_high_side.to_bits(), b.t_j_high_side.to_bits());
        prop_assert_eq!(a.t_j_low_side.to_bits(), b.t_j_low_side.to_bits());
        prop_assert_eq!(a.losses.total().to_bits(), b.losses.total().to_bits());
    }

    #[test]
    #[ignore = "bug: #37 P1-CORE-08 B4 – losses_coupled accepts a negative thermal resistance"]
    fn coupled_rejects_negative_r_th(
        (op, fet) in coupled_case(), r in 0.1f64..5.0, t_a in t_a_strategy()
    ) {
        // R_th < 0 would let the junction run colder than ambient while dissipating power.
        let res = op.losses_coupled(&fet, &fet, (-r, 1.0), t_a);
        prop_assert!(res.is_err(), "{res:?}");
    }
}
