//! Turn-on energy of a switch whose load current commutates through a leakage inductance.
//!
//! In a double-pulse test the current rises against almost no inductance: the switch carries the full
//! supply voltage V during the rise. With an inductance L in the commutation loop the voltage L·di/dt
//! drops across L instead of the switch, so the turn-on energy falls with L. An ideal switch has no
//! rise time and turns on at zero current for every L > 0, so a circuit simulation with ideal switches
//! gives no turn-on energy at all; a converter with some nanohenry still has most of it.
//!
//! # Model
//!
//! - The gate drive sets the current rise. The channel is a square-law device and the gate voltage
//!   rises at a constant rate near the threshold, so the time to the current I grows with √I and
//!   di/dt = (I_ref/t_ri)·√(I/I_ref) with t_ri the rise time to I_ref (B. J. Baliga, *Fundamentals of Power
//!   Semiconductor Devices*, 2nd ed., ch. 6, power MOSFET turn-on with an inductive load).
//! - t_ri from the datasheet energy: with linear edges E_on,ref = ½·V_ref·I_ref·(t_ri + t_fv); the
//!   current rise takes half of the time, t_ri = E_on,ref/(V_ref·I_ref).
//!   The energy at 25 °C sets t_ri at every junction temperature ([`T_J_RISE`]): E_on of a SiC MOSFET grows
//!   with the temperature through the recovery charge of the freewheeling diode, not through a slower current rise.
//!   A part with two turn-on energies ([`crate::losses::turn_on`]) sets t_ri from the one that counts at the position. With
//!   the larger energy, measured with recovery, the rise time is an upper estimate and the remaining part a little
//!   too large.
//! - Inductive divider: L and the switch share the voltage V like L·di/dt and the voltage that the
//!   switch needs to carry the rise. With L_c = V/(di/dt), the inductance that takes the whole voltage at
//!   the undisturbed di/dt, the remaining part is E_on(L)/E_on = 1/(1 + L/L_c).
//!
//! The factor is 1 for L = 0 and goes to 0 for a large L. It is an estimate: the split of the edge is an
//! assumption. Against a switching-edge simulation of a 100 V silicon MOSFET ([`crate::circuit::detailed`],
//! 24 V, 6 A, 3 to 100 nH) it is within 0.12 of the ratio at a gate resistance that gives the datasheet
//! energy (`tests/push_pull_leakage.rs`). With a quarter of that gate resistance the simulated edges keep
//! less energy than the model (0.21 instead of 0.39 at 17 nH), and at 48 V and the first gate resistance 0.60
//! instead of 0.80: the estimate is then too high, by up to 0.3 of the hard energy. The stray inductance of the
//! datasheet's test circuit is not subtracted. `l` is the inductance of the whole commutation loop.

use crate::{Error, Result};

/// Junction temperature in °C whose turn-on energy gives the current rise time (module docs).
pub(crate) const T_J_RISE: f64 = 25.0;

/// Part of the hard turn-on energy that is left when the current `i` in A (≥ 0) commutates from the
/// voltage `v` in V (> 0) through the inductance `l` in H (≥ 0), dimensionless in 0…1 (module docs).
/// `e_on_ref` in J (≥ 0) is the turn-on energy at 25 °C, `i_ref` in A and `v_ref` in V (both > 0).
///
/// # Errors
///
/// [`Error::InvalidParameter`] for a value outside its range or not finite.
pub fn leakage_turn_on_factor(
    e_on_ref: f64,
    i_ref: f64,
    v_ref: f64,
    i: f64,
    v: f64,
    l: f64,
) -> Result<f64> {
    for (name, x, positive) in [
        ("e_on_ref (J)", e_on_ref, false),
        ("i_ref (A)", i_ref, true),
        ("v_ref (V)", v_ref, true),
        ("i (A)", i, false),
        ("v (V)", v, true),
        ("leakage inductance (H)", l, false),
    ] {
        if !(x.is_finite() && if positive { x > 0.0 } else { x >= 0.0 }) {
            let range = if positive { "> 0" } else { ">= 0" };
            return Err(Error::InvalidParameter(format!(
                "turn-on through a leakage: {name} = {x} must be finite and {range}"
            )));
        }
    }
    if e_on_ref == 0.0 || i == 0.0 || l == 0.0 {
        // No energy to reduce, or no inductance.
        return Ok(1.0);
    }
    let di_dt = i_ref * (v_ref * i_ref / e_on_ref) * (i / i_ref).sqrt();
    Ok(1.0 / (1.0 + l * di_dt / v))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hand numbers: 60 µJ at 50 A, 50 V: t_ri = 60e-6/2500 = 24 ns, di/dt at 6 A = 50/24 ns·√0.12 =
    /// 0.721688 A/ns; at 24 V L_c = 33.2554 nH.
    #[test]
    fn hand_numbers_and_limits() {
        let f = |i, l| leakage_turn_on_factor(60e-6, 50.0, 50.0, i, 24.0, l).unwrap();
        assert!((f(6.0, 33.255_376e-9) - 0.5).abs() < 1e-6);
        assert_eq!((f(6.0, 0.0), f(0.0, 1e-9)), (1.0, 1.0));
        assert!(f(6.0, 1e-3) < 1e-4 && f(6.0, 20e-9) > f(6.0, 21e-9));
        assert_eq!(
            leakage_turn_on_factor(0.0, 50.0, 50.0, 6.0, 24.0, 1e-9).unwrap(),
            1.0
        );
    }

    #[test]
    fn invalid_values_are_errors() {
        for k in 0..6 {
            for bad in [-1.0, f64::NAN, f64::INFINITY] {
                let mut x = [60e-6, 50.0, 50.0, 6.0, 24.0, 1e-9];
                x[k] = bad;
                assert!(leakage_turn_on_factor(x[0], x[1], x[2], x[3], x[4], x[5]).is_err());
            }
        }
    }
}
