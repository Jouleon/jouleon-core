//! Verification of the thermal network (P1-CORE-06) and the Foster ↔ Cauer conversion
//! (P1-CORE-07) against hand-derived closed forms. No expected value here comes from running
//! the code under test; each derivation is written next to the test.

use jouleon_core::coupling::{solve_network_coupled, FixedPointOptions};
use jouleon_core::thermal::{
    Cauer, CauerElement, Foster, FosterElement, HeatsinkDevice, SharedHeatsink, ThermalNetwork,
};
use jouleon_core::Error;

// Tolerances: closed-form checks use rel/abs 1e-12 (1e-14 where only a few flops are involved).
// The reason is floating point only: the expected values are exact closed forms, and the
// Lanczos/Jacobi/nodal solves have a backward error of about 1e-15 (measured deviations in the
// review of PR #39: <= 7e-15). The fixed-point tests state their own tolerance.

fn rel(got: f64, want: f64) -> f64 {
    (got - want).abs() / want.abs()
}

fn foster(pairs: &[(f64, f64)]) -> Foster {
    Foster::new(
        pairs
            .iter()
            .map(|&(r, tau)| FosterElement { r, tau })
            .collect(),
    )
    .unwrap()
}

// ---------------------------------------------------------------------------------------------
// Foster → Cauer, hand-derived continued fractions
// ---------------------------------------------------------------------------------------------

/// Foster {R=1 K/W, τ=1 s} + {R=1 K/W, τ=2 s}:
/// Z(s) = 1/(1+s) + 1/(1+2s) = (3s + 2)/(2s² + 3s + 1).
/// Continued fraction at s → ∞ (Cauer I, as in Infineon AN2008-03):
///   Y = (2s² + 3s + 1)/(3s + 2)              → C_1 = 2/3,  rest ((5/3)s + 1)/(3s + 2)
///   Z' = (3s + 2)/((5/3)s + 1)               → R_1 = 9/5,  rest (1/5)/((5/3)s + 1)
///   Y'' = 5·((5/3)s + 1) = (25/3)s + 5       → C_2 = 25/3, R_2 = 1/5.
/// Check: R_1 + R_2 = 2 = Σ R_i.
#[test]
fn foster_to_cauer_two_stage_by_hand() {
    let c = foster(&[(1.0, 1.0), (1.0, 2.0)]).to_cauer().unwrap();
    let want = [(9.0 / 5.0, 2.0 / 3.0), (1.0 / 5.0, 25.0 / 3.0)];
    assert_eq!(c.elements.len(), 2);
    for (e, (r, cap)) in c.elements.iter().zip(want) {
        assert!(rel(e.r, r) < 1e-12, "R {} vs {r}", e.r);
        assert!(rel(e.c, cap) < 1e-12, "C {} vs {cap}", e.c);
    }
    assert!(rel(c.r_th(), 2.0) < 1e-12);
}

/// Cauer C_1 = R_1 = C_2 = R_2 = 1:
/// Z(s) = 1/(s + 1/(1 + 1/(s + 1))) = (s + 2)/(s² + 3s + 1).
/// Poles s = (−3 ± √5)/2, so τ = (3 ± √5)/2 (τ = −1/s).
/// Residues (s_i + 2)/(s_i − s_j) times τ_i give R = 1 + 2/√5 for τ = (3 + √5)/2 and
/// R = 1 − 2/√5 for τ = (3 − √5)/2; Σ R = 2 = R_1 + R_2.
#[test]
fn cauer_to_foster_two_stage_by_hand() {
    let s5 = 5f64.sqrt();
    let cauer = Cauer::new(vec![
        CauerElement { r: 1.0, c: 1.0 },
        CauerElement { r: 1.0, c: 1.0 },
    ])
    .unwrap();
    let f = cauer.to_foster().unwrap();
    // sorted by ascending τ
    let want = [
        ((3.0 - s5) / 2.0, 1.0 - 2.0 / s5),
        ((3.0 + s5) / 2.0, 1.0 + 2.0 / s5),
    ];
    assert_eq!(f.elements.len(), 2);
    for (e, (tau, r)) in f.elements.iter().zip(want) {
        assert!(rel(e.tau, tau) < 1e-12, "tau {} vs {tau}", e.tau);
        assert!(rel(e.r, r) < 1e-12, "R {} vs {r}", e.r);
    }
    // Same Foster back to Cauer must give the unit ladder.
    let back = foster(&[want[0].swap(), want[1].swap()])
        .to_cauer()
        .unwrap();
    for e in &back.elements {
        assert!(rel(e.r, 1.0) < 1e-12 && rel(e.c, 1.0) < 1e-12, "{e:?}");
    }
    // Step response from the closed-form Foster terms.
    for t in [0.1, 1.0, 10.0] {
        let want_z: f64 = want
            .iter()
            .map(|(tau, r)| r * (1.0 - (-t / tau).exp()))
            .sum();
        assert!(rel(cauer.z_th(t).unwrap(), want_z) < 1e-12);
    }
}

trait Swap {
    fn swap(self) -> (f64, f64);
}
impl Swap for (f64, f64) {
    fn swap(self) -> (f64, f64) {
        (self.1, self.0)
    }
}

/// Chaining a Cauer stage {1, 1} with another {1, 1} is the unit ladder of the test above,
/// so its Z(s) at s = 1 is (1 + 2)/(1 + 3 + 1) = 3/5 (closed form).
#[test]
fn cauer_chain_matches_closed_form() {
    let one = Cauer::new(vec![CauerElement { r: 1.0, c: 1.0 }]).unwrap();
    let ladder = one.chain(&one);
    assert!(rel(ladder.impedance(1.0).unwrap(), 0.6) < 1e-14);
    assert!(rel(ladder.impedance(0.0).unwrap(), 2.0) < 1e-14);
}

// ---------------------------------------------------------------------------------------------
// Foster → Cauer, Z_th(t) agreement (identity, rel 1e-9)
// ---------------------------------------------------------------------------------------------

fn check_identity(f: &Foster) {
    let c = f.to_cauer().unwrap();
    assert_eq!(c.elements.len(), f.elements.len());
    // R_th preserved (DC limit of both networks).
    assert!(
        rel(c.r_th(), f.r_th()) < 1e-9,
        "{} vs {}",
        c.r_th(),
        f.r_th()
    );
    // Z(s) on the real axis: Cauer continued fraction (no eigen solve) vs. Foster partial
    // fractions; equal rational functions agree everywhere.
    for k in -8..=8 {
        let s = 10f64.powi(k);
        let (zc, zf) = (c.impedance(s).unwrap(), f.impedance(s).unwrap());
        assert!(rel(zc, zf) < 1e-9, "Z({s}): {zc} vs {zf}");
    }
    // Step response Z_th(t), log grid from 1 µs to 1000 s.
    let fc = c.to_foster().unwrap();
    for k in 0..=90 {
        let t = 1e-6 * 10f64.powf(k as f64 / 10.0);
        let (zc, zf) = (fc.z_th(t), f.z_th(t));
        assert!(rel(zc, zf) < 1e-9, "Z_th({t}): {zc} vs {zf}");
    }
}

/// Generic four-element junction–case network in the range of TO-247 datasheets
/// (example values, not a real part).
#[test]
fn foster_cauer_identity_example_to247() {
    let f = foster(&[(0.02, 5e-5), (0.08, 6e-4), (0.15, 4e-3), (0.10, 3e-2)]);
    check_identity(&f);
    // Exact Cauer values from the physics-verifier's independent oracle (review of PR #39,
    // continued fraction of Z(s) in exact rational arithmetic with Python `fractions`,
    // rounded to f64). Rel 1e-12: floating point only (measured 7e-15).
    let want = [
        (0.040048474479612205, 0.0017416545718432512),
        (0.11456637205996, 0.004852714153562013),
        (0.12462898876123502, 0.02740388288215289),
        (0.07075616469919278, 0.3841644469886454),
    ];
    let c = f.to_cauer().unwrap();
    assert_eq!(c.elements.len(), want.len());
    for (e, (r, cap)) in c.elements.iter().zip(want) {
        assert!(rel(e.r, r) < 1e-12, "R {} vs {r}", e.r);
        assert!(rel(e.c, cap) < 1e-12, "C {} vs {cap}", e.c);
    }
    assert!(rel(c.r_th(), 0.35) < 1e-12);
}

/// Wide spread of time constants (1 µs … 10 s, seven decades), six elements.
#[test]
fn foster_cauer_identity_wide_spread() {
    check_identity(&foster(&[
        (0.01, 1e-6),
        (0.03, 2e-5),
        (0.05, 4e-4),
        (0.10, 5e-3),
        (0.20, 1e-1),
        (0.40, 10.0),
    ]));
}

// ---------------------------------------------------------------------------------------------
// Shared heat sink and multi-device coupling
// ---------------------------------------------------------------------------------------------

fn device(r_jc: f64, r_cs: f64) -> HeatsinkDevice {
    HeatsinkDevice {
        junction_case: foster(&[(0.4 * r_jc, 1e-3), (0.6 * r_jc, 2e-2)]),
        r_case_sink: r_cs,
    }
}

/// Three devices on one sink, hand calculation:
/// R_jc = [0.5, 0.4, 0.8] K/W, R_cs = [0.2, 0.1, 0.2] K/W, R_sa = 0.25 K/W, T_a = 30 °C,
/// P = [10, 20, 6] W ⇒ ΣP = 36 W, T_s = 30 + 0.25·36 = 39 °C,
/// T_c = [41, 41, 40.2] °C, T_j = [46, 49, 45] °C.
#[test]
fn shared_heatsink_three_devices_by_hand() {
    let hs = SharedHeatsink {
        devices: vec![device(0.5, 0.2), device(0.4, 0.1), device(0.8, 0.2)],
        r_sink_ambient: 0.25,
    };
    let t = hs.temperatures(&[10.0, 20.0, 6.0], 30.0).unwrap();
    assert!((t.t_sink - 39.0).abs() < 1e-12);
    for (got, want) in t.t_case.iter().zip([41.0, 41.0, 40.2]) {
        assert!((got - want).abs() < 1e-12, "{got} vs {want}"); // floating point only
    }
    for (got, want) in t.t_j.iter().zip([46.0, 49.0, 45.0]) {
        assert!((got - want).abs() < 1e-12, "{got} vs {want}");
    }
}

/// Two devices, linear temperature coefficient P_k = P0_k·(1 + α_k·(T_k − 25 °C)).
/// Z = [[R_1 + R_sa, R_sa], [R_sa, R_2 + R_sa]] with R_1 = 0.7, R_2 = 0.5, R_sa = 0.5 K/W.
/// T = T_a·1 + Z·(b + A·T) with A = diag(P0·α), b = P0·(1 − 25α)
/// ⇒ (I − Z·A)·T = T_a·1 + Z·b, a 2×2 system solved by Cramer's rule below.
#[test]
fn two_devices_coupled_closed_form() {
    let hs = SharedHeatsink {
        devices: vec![device(0.5, 0.2), device(0.4, 0.1)],
        r_sink_ambient: 0.5,
    };
    let (p0, alpha, ta) = ([10.0, 20.0], [0.005, 0.004], 40.0);
    let z = [[1.2, 0.5], [0.5, 1.0]];

    let a = [p0[0] * alpha[0], p0[1] * alpha[1]];
    let b = [
        p0[0] * (1.0 - 25.0 * alpha[0]),
        p0[1] * (1.0 - 25.0 * alpha[1]),
    ];
    let m = [
        [1.0 - z[0][0] * a[0], -z[0][1] * a[1]],
        [-z[1][0] * a[0], 1.0 - z[1][1] * a[1]],
    ];
    let rhs = [
        ta + z[0][0] * b[0] + z[0][1] * b[1],
        ta + z[1][0] * b[0] + z[1][1] * b[1],
    ];
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let want = [
        (rhs[0] * m[1][1] - m[0][1] * rhs[1]) / det,
        (m[0][0] * rhs[1] - m[1][0] * rhs[0]) / det,
    ];

    let opts = FixedPointOptions {
        tol: 1e-10,
        ..Default::default()
    };
    let (temps, res) = hs
        .solve_coupled(
            |t| {
                Ok((0..2)
                    .map(|k| p0[k] * (1.0 + alpha[k] * (t[k] - 25.0)))
                    .collect())
            },
            ta,
            &opts,
        )
        .unwrap();
    // Tolerance 1e-8 K = 100 × the stop criterion (loop gain here ≈ 0.1).
    for k in 0..2 {
        assert!(
            (temps.t_j[k] - want[k]).abs() < 1e-8,
            "{} vs {}",
            temps.t_j[k],
            want[k]
        );
        assert!((res.t_j[k] - want[k]).abs() < 1e-8);
        let p = p0[k] * (1.0 + alpha[k] * (want[k] - 25.0));
        assert!((res.losses[k] - p).abs() < 1e-8);
    }
    // Sink temperature consistent with the losses: T_s = T_a + R_sa·ΣP.
    let p_sum: f64 = res.losses.iter().sum();
    assert!((temps.t_sink - (ta + 0.5 * p_sum)).abs() < 1e-12);
}

/// Single device in a general network equals the classic closed form
/// T = (T_a + R·P0·(1 − 25α)) / (1 − R·P0·α).
#[test]
fn single_device_network_closed_form() {
    let (p0, alpha, ta) = (10.0, 0.005, 40.0);
    let mut net = ThermalNetwork::new(2);
    net.add_resistance(Some(0), Some(1), 1.5)
        .unwrap()
        .add_resistance(Some(1), None, 0.5)
        .unwrap();
    let r = 2.0;
    let want = (ta + r * p0 * (1.0 - 25.0 * alpha)) / (1.0 - r * p0 * alpha);
    let res = solve_network_coupled(
        &net,
        &[0],
        |t| Ok(vec![p0 * (1.0 + alpha * (t[0] - 25.0))]),
        ta,
        &FixedPointOptions {
            tol: 1e-10,
            ..Default::default()
        },
    )
    .unwrap();
    assert!((res.t_j[0] - want).abs() < 1e-8, "{} vs {want}", res.t_j[0]);
}

/// Negative feedback with loop gain −2 (R·P0·α = −2): the plain iteration oscillates and
/// diverges, damping λ = 0.3 (gain 1 − λ + λ·(−2) = 0.1) converges to the same closed form.
#[test]
fn damping_converges_where_plain_iteration_oscillates() {
    let (p0, alpha, ta, r) = (100.0, -0.01, 25.0, 2.0);
    let mut net = ThermalNetwork::new(1);
    net.add_resistance(Some(0), None, r).unwrap();
    let want = (ta + r * p0 * (1.0 - 25.0 * alpha)) / (1.0 - r * p0 * alpha);
    let loss = |t: &[f64]| Ok(vec![p0 * (1.0 + alpha * (t[0] - 25.0))]);
    let plain = solve_network_coupled(&net, &[0], loss, ta, &FixedPointOptions::default());
    // Oscillating divergence is not thermal runaway.
    assert!(
        matches!(plain, Err(Error::NoConvergence { .. })),
        "{plain:?}"
    );
    let res = solve_network_coupled(
        &net,
        &[0],
        loss,
        ta,
        &FixedPointOptions {
            damping: 0.3,
            tol: 1e-10,
            ..Default::default()
        },
    )
    .unwrap();
    assert!((res.t_j[0] - want).abs() < 1e-8, "{} vs {want}", res.t_j[0]);
}

/// Runaway: device 1 has R·P0·α > 1 on its own (0.9·20·0.1 ≥ 1), so no stable steady state
/// exists. The solver must return a ThermalRunaway error, never NaN, also with damping:
/// at λ = 0.001 the iterate needs far more than max_iter = 500 iterations to reach t_j_max,
/// so the growth test (Collatz–Wielandt bound) must catch it.
#[test]
fn shared_heatsink_runaway_is_an_error() {
    let hs = SharedHeatsink {
        devices: vec![device(0.5, 0.2), device(0.4, 0.1)],
        r_sink_ambient: 0.5,
    };
    for damping in [1.0, 0.5, 0.01, 0.001] {
        let res = hs.solve_coupled(
            |t| {
                Ok(vec![
                    10.0 * (1.0 + 0.005 * (t[0] - 25.0)),
                    20.0 * (1.0 + 0.1 * (t[1] - 25.0)),
                ])
            },
            25.0,
            &FixedPointOptions {
                damping,
                ..Default::default()
            },
        );
        assert!(
            matches!(res, Err(Error::ThermalRunaway { .. })),
            "damping {damping}: {res:?}"
        );
    }
}

/// A loss model that returns NaN or the wrong length is an error, not a NaN temperature.
#[test]
fn bad_loss_model_is_an_error() {
    let mut net = ThermalNetwork::new(1);
    net.add_resistance(Some(0), None, 1.0).unwrap();
    let o = FixedPointOptions::default();
    assert!(solve_network_coupled(&net, &[0], |_| Ok(vec![f64::NAN]), 25.0, &o).is_err());
    assert!(solve_network_coupled(&net, &[0], |_| Ok(vec![1.0, 2.0]), 25.0, &o).is_err());
    let bad = FixedPointOptions {
        damping: 0.0,
        ..Default::default()
    };
    assert!(solve_network_coupled(&net, &[0], |_| Ok(vec![1.0]), 25.0, &bad).is_err());
}

/// Review case of PR #39: single device, loop gain R·P0·α = 2·10·0.0525 = 1.05 (just
/// unstable) with damping 0.01. Must be ThermalRunaway, not NoConvergence.
#[test]
fn weak_runaway_with_strong_damping_is_detected() {
    let mut net = ThermalNetwork::new(1);
    net.add_resistance(Some(0), None, 2.0).unwrap();
    let res = solve_network_coupled(
        &net,
        &[0],
        |t| Ok(vec![10.0 * (1.0 + 0.0525 * (t[0] - 25.0))]),
        25.0,
        &FixedPointOptions {
            damping: 0.01,
            ..Default::default()
        },
    );
    assert!(matches!(res, Err(Error::ThermalRunaway { .. })), "{res:?}");
}

/// A stable problem with strong damping must not be mistaken for runaway: the two-device
/// case of `two_devices_coupled_closed_form` (loop gain 0.10) with λ = 0.01 converges to the
/// same Cramer solution. Iteration gain 1 − 0.01·(1 − 0.10) ≈ 0.991, so about 3000
/// iterations reach the 1e-10 K stop criterion; max_iter = 20000.
/// Tolerance 1e-8 K: the stop test uses the undamped residual r = (B − I)·(T − T*), so the
/// error is at most tol/(1 − ρ) ≈ 1.1e-10 K independent of λ; 1e-8 K is about 100 × that.
#[test]
fn stable_problem_with_strong_damping_converges() {
    let hs = SharedHeatsink {
        devices: vec![device(0.5, 0.2), device(0.4, 0.1)],
        r_sink_ambient: 0.5,
    };
    let (p0, alpha, ta) = ([10.0, 20.0], [0.005, 0.004], 40.0);
    // Cramer solution of (I − Z·A)·T = T_a + Z·b, see two_devices_coupled_closed_form.
    let z = [[1.2, 0.5], [0.5, 1.0]];
    let a = [p0[0] * alpha[0], p0[1] * alpha[1]];
    let b = [
        p0[0] * (1.0 - 25.0 * alpha[0]),
        p0[1] * (1.0 - 25.0 * alpha[1]),
    ];
    let m = [
        [1.0 - z[0][0] * a[0], -z[0][1] * a[1]],
        [-z[1][0] * a[0], 1.0 - z[1][1] * a[1]],
    ];
    let rhs = [
        ta + z[0][0] * b[0] + z[0][1] * b[1],
        ta + z[1][0] * b[0] + z[1][1] * b[1],
    ];
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let want = [
        (rhs[0] * m[1][1] - m[0][1] * rhs[1]) / det,
        (m[0][0] * rhs[1] - m[1][0] * rhs[0]) / det,
    ];
    let (temps, _) = hs
        .solve_coupled(
            |t| {
                Ok((0..2)
                    .map(|k| p0[k] * (1.0 + alpha[k] * (t[k] - 25.0)))
                    .collect())
            },
            ta,
            &FixedPointOptions {
                damping: 0.01,
                tol: 1e-10,
                max_iter: 20_000,
                ..Default::default()
            },
        )
        .unwrap();
    for (got, want) in temps.t_j.iter().zip(want) {
        assert!((got - want).abs() < 1e-8, "{got} vs {want}");
    }
}

/// Stable (loop gain 0.99) but the steady state T = 25 + 2·10/(1 − 0.99) = 2025 °C lies above
/// t_j_max = 1000 °C: reported as ThermalRunaway (documented: runaway or a steady state above
/// the limit). An iterate below −273.15 °C is never accepted either (oscillation case above).
#[test]
fn steady_state_above_limit_is_runaway() {
    let mut net = ThermalNetwork::new(1);
    net.add_resistance(Some(0), None, 2.0).unwrap();
    let res = solve_network_coupled(
        &net,
        &[0],
        |t| Ok(vec![10.0 * (1.0 + 0.0495 * (t[0] - 25.0))]),
        25.0,
        &FixedPointOptions::default(),
    );
    assert!(matches!(res, Err(Error::ThermalRunaway { .. })), "{res:?}");
}
