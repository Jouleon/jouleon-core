//! Verification of switching-energy tables (P1-CORE-05).
//!
//! Independent property: trilinear interpolation reproduces any function that is affine in each
//! variable separately (Press et al., Numerical Recipes, 3rd ed., section 3.6), on any grid.
//! The grid is filled from such a function written out here, and off-grid values are compared
//! with the function itself and with hand-computed numbers.

use jouleon_core::losses::{Extrapolation, SwitchingEnergyTable};

/// E(i, v, t) = 1 µJ · (1 + 0.02·i)·(1 + 0.001·v)·(1 + 0.004·(t − 25)), i in A, v in V, t in °C.
fn e_ref(i: f64, v: f64, t: f64) -> f64 {
    1e-6 * (1.0 + 0.02 * i) * (1.0 + 0.001 * v) * (1.0 + 0.004 * (t - 25.0))
}

fn grid_table(currents: &[f64], voltages: &[f64], temps: &[f64]) -> SwitchingEnergyTable {
    let mut e = Vec::new();
    for &t in temps {
        for &v in voltages {
            for &i in currents {
                e.push(e_ref(i, v, t));
            }
        }
    }
    SwitchingEnergyTable::new(currents.to_vec(), voltages.to_vec(), temps.to_vec(), e).unwrap()
}

fn assert_rel(got: f64, want: f64, tol: f64) {
    let err = (got - want).abs() / want.abs();
    assert!(
        err <= tol,
        "got {got}, want {want}, rel err {err:e} > {tol:e}"
    );
}

/// Non-uniform 4 × 3 × 2 grid; hand value at (30 A, 450 V, 100 °C):
/// (1 + 0.6)·(1 + 0.45)·(1 + 0.3) = 1.6·1.45·1.3 = 3.016 → 3.016 µJ.
#[test]
fn trilinear_reproduces_multilinear_function() {
    let t = grid_table(
        &[0.0, 20.0, 50.0, 100.0],
        &[300.0, 600.0, 800.0],
        &[25.0, 150.0],
    );
    let r = t.energy(30.0, 450.0, 100.0).unwrap();
    assert_rel(r.value, 3.016e-6, 1e-12);
    assert!(!r.extrapolated.any());
    // Sweep of interior points; tolerance: a few ulps of rounding over 7 lerps.
    for &i in &[0.5, 7.0, 33.3, 77.7, 99.9] {
        for &v in &[301.0, 512.5, 799.0] {
            for &tj in &[26.0, 88.8, 149.0] {
                assert_rel(t.energy(i, v, tj).unwrap().value, e_ref(i, v, tj), 1e-12);
            }
        }
    }
}

/// One temperature: bilinear over (I, V), independent of T_j, and T_j ≠ grid flags extrapolation.
/// Hand value at (10 A, 450 V): (1 + 0.2)·(1 + 0.45)·1 = 1.74 µJ.
#[test]
fn single_temperature_is_bilinear() {
    let t = grid_table(&[0.0, 20.0, 50.0], &[300.0, 600.0], &[25.0]);
    let r = t.energy(10.0, 450.0, 25.0).unwrap();
    assert_rel(r.value, 1.74e-6, 1e-12);
    assert!(!r.extrapolated.any());
    let r = t.energy(10.0, 450.0, 125.0).unwrap();
    assert_rel(r.value, 1.74e-6, 1e-12);
    assert_eq!(
        r.extrapolated,
        Extrapolation {
            current: false,
            voltage: false,
            t_j: true
        }
    );
}

/// Grid points come back bit-exact (acceptance criterion of P1-CORE-05).
#[test]
fn grid_points_bit_exact() {
    let currents = [0.0, 20.0, 50.0, 100.0];
    let voltages = [300.0, 600.0, 800.0];
    let temps = [25.0, 150.0];
    let t = grid_table(&currents, &voltages, &temps);
    for &tj in &temps {
        for &v in &voltages {
            for &i in &currents {
                assert_eq!(t.energy(i, v, tj).unwrap().value, e_ref(i, v, tj));
            }
        }
    }
}

/// Clamped extrapolation: outside the grid the boundary value is used and flagged.
/// (200 A, 1000 V, 0 °C) clamps to (100 A, 800 V, 25 °C): 3·1.8·1 = 5.4 µJ;
/// loss at 20 kHz = 5.4 µJ · 2e4 Hz = 0.108 W.
#[test]
fn clamped_extrapolation_with_flags() {
    let t = grid_table(
        &[0.0, 20.0, 50.0, 100.0],
        &[300.0, 600.0, 800.0],
        &[25.0, 150.0],
    );
    let r = t.switching_loss(200.0, 1000.0, 20e3, 0.0).unwrap();
    assert_rel(r.value, 0.108, 1e-12);
    assert_eq!(
        r.extrapolated,
        Extrapolation {
            current: true,
            voltage: true,
            t_j: true
        }
    );
}
