//! Hard/soft switching rule of a two-switch phase leg (synchronous buck, DC-DC half bridge).
//!
//! A phase leg has a high-side switch (from the DC rail V_dc to the switch node) and a low-side
//! switch (from the switch node to 0). The inductor current `i` is counted positive when it
//! flows out of the switch node towards the load. Per switching period there are two
//! commutations:
//!
//! - **end of the high-side on-time** (high side off, low side on) at the current `i_peak`,
//! - **end of the low-side on-time** (low side off, high side on) at the current `i_valley`.
//!
//! The sign of the current at the commutation decides which switch commutates against V_dc
//! (hard) and which one switches at zero voltage because its own body diode already conducts
//! (soft). The rule is symmetric under swapping the two switches together with `i → −i`:
//!
//! | Event | `i > 0` | `i < 0` |
//! |-------|---------|---------|
//! | HS off, LS on at `i_peak` | HS hard turn-off at `i_peak`; LS ZVS turn-on | HS turns off into its body diode (soft); LS hard turn-on at `|i_peak|` |
//! | LS off, HS on at `i_valley` | LS turns off into its body diode (soft); HS hard turn-on at `i_valley` | LS hard turn-off at `|i_valley|`; HS ZVS turn-on |
//!
//! At exactly `i = 0` no switch carries current at the event, so no energy is counted.
//!
//! Source: the inductive clamped-switching picture of a phase leg (Erickson & Maksimović,
//! *Fundamentals of Power Electronics*, 3rd ed., chapter "Switch Realization", section on
//! switching loss with a clamped inductive load; zero-voltage switching by a reversed inductor
//! current in the chapter "Soft Switching"). The rule and its
//! derivation for this project are written down in
//! `tests/reference/topology/half-bridge-dcdc-d05/README.md` (event table) and
//! `tests/reference/topology/buck-forced-ccm-zvs/README.md`; decided for the buck in issue #42.
//! Commutation energies of the output capacitances and dead-time conduction are outside this
//! model.

use serde::{Deserialize, Serialize};

use crate::losses::turn_on::is_hard_turn_on;
use crate::losses::{FreewheelKind, MosfetParams, TurnOnBasis};
use crate::{Error, Result};

/// Current magnitudes in A at which each switch of a phase leg switches hard during one
/// switching period. A value of 0 A means that the event is soft (zero-voltage switched or
/// into the switch's own body diode) and contributes no switching energy.
///
/// Built by [`HardSwitchedCurrents::from_commutation_currents`]; see the module documentation
/// for the rule.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct HardSwitchedCurrents {
    /// High-side hard turn-on current in A (≥ 0): `max(i_valley, 0)`.
    pub hs_turn_on: f64,
    /// High-side hard turn-off current in A (≥ 0): `max(i_peak, 0)`.
    pub hs_turn_off: f64,
    /// Low-side hard turn-on current in A (≥ 0): `max(−i_peak, 0)`.
    pub ls_turn_on: f64,
    /// Low-side hard turn-off current in A (≥ 0): `max(−i_valley, 0)`.
    pub ls_turn_off: f64,
}

impl HardSwitchedCurrents {
    /// Applies the symmetric hard/soft switching rule (module documentation) to the two
    /// commutation currents of one switching period.
    ///
    /// - `i_valley`: inductor current in A at the end of the low-side on-time (low side off,
    ///   high side on), positive out of the switch node. In a buck in CCM this is the valley
    ///   current I_out − ΔI/2.
    /// - `i_peak`: inductor current in A at the end of the high-side on-time (high side off,
    ///   low side on), same sign convention. In a buck in CCM this is the peak current
    ///   I_out + ΔI/2.
    ///
    /// Both values may have any sign. Returns `Error::InvalidParameter` if one is not finite.
    pub fn from_commutation_currents(i_valley: f64, i_peak: f64) -> Result<Self> {
        for (name, x) in [("i_valley", i_valley), ("i_peak", i_peak)] {
            if !x.is_finite() {
                return Err(Error::InvalidParameter(format!(
                    "{name} must be finite, got {x}"
                )));
            }
        }
        Ok(Self {
            hs_turn_on: i_valley.max(0.0),
            hs_turn_off: i_peak.max(0.0),
            ls_turn_on: (-i_peak).max(0.0),
            ls_turn_off: (-i_valley).max(0.0),
        })
    }

    /// Switching losses in W of (high side, low side) for MOSFETs whose datasheet energies
    /// scale linearly with current and voltage. Each switch is the freewheeling device of the other
    /// ([`MosfetParams::turn_on_energy`]):
    ///
    /// P_sw = f_sw · (E_on,ref · I_on + E_off,ref · I_off) / I_ref · V_dc / V_ref
    ///
    /// with the hard-switched currents I_on, I_off of each switch (same scaling as
    /// [`MosfetParams::switching_loss`]).
    ///
    /// - `v_dc`: commutated DC-rail voltage in V (the buck input voltage V_in), ≥ 0.
    /// - `f_sw`: switching frequency in Hz, ≥ 0.
    ///
    /// - `t_j`: junction temperatures of the high side and the low side in °C, for the temperature
    ///   dependence of the energies ([`MosfetParams::switching_energies`]).
    ///
    /// Both parts are checked with [`MosfetParams::validate`] first. Returns
    /// `Error::InvalidParameter` if a part is invalid, if `v_dc` or `f_sw` is negative or not
    /// finite, or if a result is not finite.
    pub fn mosfet_switching_losses(
        &self,
        hs: &MosfetParams,
        ls: &MosfetParams,
        v_dc: f64,
        f_sw: f64,
        t_j: (f64, f64),
    ) -> Result<(f64, f64)> {
        let kinds = (hs.freewheel_kind(), ls.freewheel_kind());
        self.switching_losses(hs, ls, (Some(kinds.0), Some(kinds.1)), v_dc, f_sw, t_j)
    }

    /// [`Self::mosfet_switching_losses`] with the kinds `freewheel` of the freewheeling devices at the
    /// positions of (high side, low side), `None`: unknown. The turn-on of a switch commutates with the
    /// device at the other position.
    pub(crate) fn switching_losses(
        &self,
        hs: &MosfetParams,
        ls: &MosfetParams,
        freewheel: (Option<FreewheelKind>, Option<FreewheelKind>),
        v_dc: f64,
        f_sw: f64,
        t_j: (f64, f64),
    ) -> Result<(f64, f64)> {
        hs.validate()?;
        ls.validate()?;
        for (name, x) in [("v_dc", v_dc), ("f_sw", f_sw)] {
            if !(x.is_finite() && x >= 0.0) {
                return Err(Error::InvalidParameter(format!(
                    "{name} must be finite and ≥ 0, got {x}"
                )));
            }
        }
        let p = |fet: &MosfetParams, other, i_on: f64, i_off: f64, t_j: f64| -> Result<f64> {
            let e_on = fet.turn_on_energy(t_j, other)?;
            let (_, e_off) = fet.switching_energies(t_j)?;
            Ok(f_sw * (e_on * i_on / fet.i_ref + e_off * i_off / fet.i_ref) * (v_dc / fet.v_ref))
        };
        let p_hs = p(hs, freewheel.1, self.hs_turn_on, self.hs_turn_off, t_j.0)?;
        let p_ls = p(ls, freewheel.0, self.ls_turn_on, self.ls_turn_off, t_j.1)?;
        if !(p_hs.is_finite() && p_ls.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "switching loss is not finite (high side {p_hs} W, low side {p_ls} W); \
                 check i_ref and v_ref of the parts"
            )));
        }
        Ok((p_hs, p_ls))
    }

    /// How the turn-on energies of (high side, low side) fit their freewheeling device, the switch at the
    /// other position; `None` for a switch without a hard turn-on.
    pub fn turn_on_basis(
        &self,
        hs: &MosfetParams,
        ls: &MosfetParams,
    ) -> (Option<TurnOnBasis>, Option<TurnOnBasis>) {
        let basis = |fet: &MosfetParams, other: &MosfetParams, i_on: f64, i_off: f64| {
            is_hard_turn_on(i_on, i_off).then(|| fet.turn_on_basis(Some(other.freewheel_kind())))
        };
        (
            basis(hs, ls, self.hs_turn_on, self.hs_turn_off),
            basis(ls, hs, self.ls_turn_on, self.ls_turn_off),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn currents(i_valley: f64, i_peak: f64) -> HardSwitchedCurrents {
        HardSwitchedCurrents::from_commutation_currents(i_valley, i_peak).unwrap()
    }

    /// Example part with E_on = 60 µJ, E_off = 40 µJ at 50 A / 50 V (`example-si-100v`).
    fn si() -> MosfetParams {
        MosfetParams {
            r_ds_on_25: 4e-3,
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

    #[test]
    fn both_events_positive_only_high_side_is_hard() {
        // Classic buck CCM: valley 16 A, peak 24 A.
        let c = currents(16.0, 24.0);
        assert_eq!(
            c,
            HardSwitchedCurrents {
                hs_turn_on: 16.0,
                hs_turn_off: 24.0,
                ls_turn_on: 0.0,
                ls_turn_off: 0.0,
            }
        );
    }

    #[test]
    fn negative_valley_moves_turn_off_loss_to_low_side() {
        // Forced CCM: valley −2 A, peak 6 A. HS turn-on is ZVS, LS turns off hard at 2 A.
        let c = currents(-2.0, 6.0);
        assert_eq!(
            c,
            HardSwitchedCurrents {
                hs_turn_on: 0.0,
                hs_turn_off: 6.0,
                ls_turn_on: 0.0,
                ls_turn_off: 2.0,
            }
        );
    }

    #[test]
    fn both_events_negative_only_low_side_is_hard() {
        // Boost-mode half bridge: valley −24 A, peak −16 A.
        let c = currents(-24.0, -16.0);
        assert_eq!(
            c,
            HardSwitchedCurrents {
                hs_turn_on: 0.0,
                hs_turn_off: 0.0,
                ls_turn_on: 16.0,
                ls_turn_off: 24.0,
            }
        );
    }

    #[test]
    fn rule_is_symmetric_under_swap_and_current_reversal() {
        // Mirroring the leg (HS ↔ LS) with i → −i: the new high-side on-time is the old
        // low-side on-time, so (valley, peak) maps to (−peak, −valley), and each turn-on
        // (turn-off) of one switch maps to the turn-on (turn-off) of the other.
        for (v, p) in [
            (16.0, 24.0),
            (-2.0, 6.0),
            (-24.0, -16.0),
            (0.0, 3.0),
            (-5.0, 0.0),
        ] {
            let a = currents(v, p);
            let b = currents(-p, -v);
            assert_eq!(a.hs_turn_on, b.ls_turn_on);
            assert_eq!(a.hs_turn_off, b.ls_turn_off);
            assert_eq!(a.ls_turn_on, b.hs_turn_on);
            assert_eq!(a.ls_turn_off, b.hs_turn_off);
        }
    }

    #[test]
    fn zero_current_event_counts_no_energy() {
        let c = currents(0.0, 0.0);
        assert_eq!(c, HardSwitchedCurrents::default());
    }

    #[test]
    fn non_finite_current_is_rejected() {
        assert!(HardSwitchedCurrents::from_commutation_currents(f64::NAN, 1.0).is_err());
        assert!(HardSwitchedCurrents::from_commutation_currents(0.0, f64::INFINITY).is_err());
    }

    #[test]
    fn mosfet_losses_negative_valley_by_hand() {
        // buck-forced-ccm-zvs: V_in = 48 V, f_sw = 200 kHz, valley −2 A, peak 6 A.
        // HS: 200e3 · 40 µJ · 6/50 · 48/50 = 200e3 · 4.608e-6 = 0.9216 W.
        // LS: 200e3 · 40 µJ · 2/50 · 48/50 = 200e3 · 1.536e-6 = 0.3072 W.
        let (p_hs, p_ls) = currents(-2.0, 6.0)
            .mosfet_switching_losses(&si(), &si(), 48.0, 200e3, (25.0, 25.0))
            .unwrap();
        assert!((p_hs - 0.9216).abs() < 1e-12, "{p_hs}");
        assert!((p_ls - 0.3072).abs() < 1e-12, "{p_ls}");
    }

    #[test]
    fn mosfet_losses_low_side_hard_turn_on() {
        // Both events negative (valley −24 A, peak −16 A) at 50 V, 100 kHz:
        // LS: 100e3 · (60 µJ · 16/50 + 40 µJ · 24/50) · 50/50 = 100e3 · 38.4 µJ = 3.84 W.
        let (p_hs, p_ls) = currents(-24.0, -16.0)
            .mosfet_switching_losses(&si(), &si(), 50.0, 100e3, (25.0, 25.0))
            .unwrap();
        assert_eq!(p_hs, 0.0);
        assert!((p_ls - 3.84).abs() < 1e-12, "{p_ls}");
    }

    #[test]
    fn mosfet_losses_reject_bad_input() {
        let c = currents(1.0, 2.0);
        assert!(c
            .mosfet_switching_losses(&si(), &si(), -1.0, 1e3, (25.0, 25.0))
            .is_err());
        assert!(c
            .mosfet_switching_losses(&si(), &si(), 48.0, f64::NAN, (25.0, 25.0))
            .is_err());
        let bad = MosfetParams { i_ref: 0.0, ..si() };
        assert!(c
            .mosfet_switching_losses(&bad, &si(), 48.0, 1e3, (25.0, 25.0))
            .is_err());
        // A negative energy would give a finite negative loss; validation must reject it.
        let neg = MosfetParams {
            e_off_ref: -1e-6,
            ..si()
        };
        assert!(c
            .mosfet_switching_losses(&si(), &neg, 48.0, 1e3, (25.0, 25.0))
            .is_err());
        assert!(c
            .mosfet_switching_losses(&neg, &si(), 48.0, 1e3, (25.0, 25.0))
            .is_err());
    }
}
