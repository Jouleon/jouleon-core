//! Turn-on energy of a MOSFET and the freewheeling device it was measured with.
//!
//! At a hard turn-on the switch takes over the load current and, on top of it, the recovery current of the
//! device that carried the load current before. A datasheet measures E_on in a double-pulse test with a
//! freewheeling diode, usually the body diode of the same part. E_on then contains the loss of that recovery
//! current in the switch. With a SiC Schottky diode or a GaN HEMT as freewheeling device there is no stored
//! charge, and E_on is smaller: a datasheet that gives both values (e.g. C3M0040120K, Rev. 3, p. 3) shows a
//! factor of more than two at 175 °C.
//!
//! # Model
//!
//! Each position has a freewheeling device of one kind ([`FreewheelKind`]), and the energy that was measured with
//! this kind counts: `e_on_ref` or [`FreewheelData::e_on_other`]. If only the value for the other kind is known,
//! that value counts unchanged and [`TurnOnBasis`] says in which direction the result is off.
//!
//! The difference is **not** calculated from the recovery charge Q_rr. The supply delivers V·Q_rr for the charge
//! itself and, while the diode recovers, the load current for longer at the full voltage. A part of it becomes heat
//! in the diode, the tests for Q_rr and for E_on have different slopes di/dt, and Q_rr of a SiC MOSFET contains the
//! charge of its output capacitance. For datasheets that state all
//! values the measured difference is between half and one and a half times V·Q_rr.
//!
//! The recovery energy E_rec of a diode ([`super::DiodeParams::e_rec_ref`]) is the heat in the diode. It is not
//! part of E_on, which is measured at the switch: a rectifier with its own E_rec is a device with recovery, and
//! both energies count (Wintrich et al., *Application Manual Power Semiconductors*, 2nd ed., 2015, section 3.3).

use serde::{Deserialize, Serialize};

use super::igbt::{check_finite, check_non_negative, linear_in_temperature};
use super::{DiodeParams, MosfetParams};
use crate::{Error, Result};

/// Whether a freewheeling device has a reverse recovery, i.e. stores charge while it conducts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FreewheelKind {
    /// Body diode of a MOSFET or another pn diode.
    WithRecovery,
    /// SiC Schottky diode or GaN HEMT: only the charge of the capacitance.
    WithoutRecovery,
}

/// Second turn-on energy of a MOSFET, at the test current and voltage of [`MosfetParams`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TurnOnEnergy {
    /// Turn-on energy at 25 °C in J. Range: finite, ≥ 0.
    pub e_ref: f64,
    /// Linear temperature coefficient in 1/K relative to 25 °C, as [`MosfetParams::e_on_tc`]. Range: finite.
    /// It is a value of its own, because the recovery charge rises with the temperature. 0 (default, omitted in
    /// files): not stated.
    #[serde(default, skip_serializing_if = "super::is_zero")]
    pub tc: f64,
}

/// What a datasheet says about freewheeling and recovery of a MOSFET. The default states nothing.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct FreewheelData {
    /// Freewheeling device of the test that gave [`MosfetParams::e_on_ref`]; `None`: not stated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub e_on_diode: Option<FreewheelKind>,
    /// Turn-on energy measured with the other kind of freewheeling device; needs `e_on_diode`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub e_on_other: Option<TurnOnEnergy>,
    /// The part conducts in reverse without a stored charge (GaN HEMT). False (default, omitted in files): it
    /// has a body diode.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub recovery_free: bool,
}

impl FreewheelData {
    /// True if nothing is stated.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    pub(super) fn validate(&self) -> Result<()> {
        if let Some(e) = &self.e_on_other {
            check_non_negative("freewheel.e_on_other.e_ref (J)", e.e_ref)?;
            check_finite("freewheel.e_on_other.tc (1/K)", e.tc)?;
            if self.e_on_diode.is_none() {
                return Err(Error::InvalidParameter(
                    "freewheel.e_on_other needs freewheel.e_on_diode, the freewheeling device of e_on_ref"
                        .into(),
                ));
            }
        }
        Ok(())
    }
}

/// How the turn-on energy of a position fits its freewheeling device (module docs), from the best to the worst
/// case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnOnBasis {
    /// The freewheeling device has no recovery and the energy contains none.
    NoRecovery,
    /// The freewheeling device has a recovery and the energy contains one.
    IncludesRecovery,
    /// The datasheet's freewheeling device is not stated. The energy counts as if it were the usual body diode.
    NotStated,
    /// The energy may be too low: it contains no recovery, and it is unknown whether the freewheeling device
    /// has one.
    MaybeTooLow,
    /// The energy may be too high: it may contain a recovery that the freewheeling device does not have.
    MaybeTooHigh,
    /// The energy is too low: it lacks the recovery of the freewheeling device.
    TooLow,
    /// The energy is too high: it contains a recovery that the freewheeling device does not have.
    TooHigh,
}

/// Whether a turn-on at the current `i_on` in A is worth a statement about its energy, next to a turn-off at
/// `i_off` in A. At the limit to soft or discontinuous operation rounding leaves a current that costs nothing.
pub(crate) fn is_hard_turn_on(i_on: f64, i_off: f64) -> bool {
    i_on > 1e-3 * i_off.abs()
}

impl MosfetParams {
    /// Kind of this part when it is the freewheeling device of another switch.
    pub fn freewheel_kind(&self) -> FreewheelKind {
        if self.freewheel.recovery_free {
            FreewheelKind::WithoutRecovery
        } else {
            FreewheelKind::WithRecovery
        }
    }

    /// Turn-on energy in J at the reference current and voltage and the junction temperature `t_j` in °C, for a
    /// position with a freewheeling device of the kind `freewheel` (`None`: unknown). `e_on_ref` unless
    /// [`FreewheelData::e_on_other`] holds the value for this kind (module docs of
    /// [`crate::losses::turn_on`]).
    ///
    /// # Errors
    ///
    /// Those of [`MosfetParams::switching_energies`].
    pub fn turn_on_energy(&self, t_j: f64, freewheel: Option<FreewheelKind>) -> Result<f64> {
        let (e_ref, tc) = match (
            self.freewheel.e_on_diode,
            freewheel,
            self.freewheel.e_on_other,
        ) {
            (Some(measured), Some(kind), Some(other)) if measured != kind => {
                (other.e_ref, other.tc)
            }
            _ => (self.e_on_ref, self.e_on_tc),
        };
        linear_in_temperature("E_on", "J", e_ref, tc, 25.0, t_j)
    }

    /// How the energy of [`MosfetParams::turn_on_energy`] fits the freewheeling device `freewheel` (`None`:
    /// unknown).
    pub fn turn_on_basis(&self, freewheel: Option<FreewheelKind>) -> TurnOnBasis {
        use FreewheelKind::{WithRecovery, WithoutRecovery};
        let data = &self.freewheel;
        match (data.e_on_diode, freewheel) {
            (Some(m), Some(k)) if m == k || data.e_on_other.is_some() => match k {
                WithRecovery => TurnOnBasis::IncludesRecovery,
                WithoutRecovery => TurnOnBasis::NoRecovery,
            },
            (Some(WithRecovery), Some(_)) => TurnOnBasis::TooHigh,
            (Some(WithoutRecovery), Some(_)) => TurnOnBasis::TooLow,
            (Some(WithRecovery), None) | (None, Some(WithoutRecovery)) => TurnOnBasis::MaybeTooHigh,
            (Some(WithoutRecovery), None) => TurnOnBasis::MaybeTooLow,
            (None, _) => TurnOnBasis::NotStated,
        }
    }
}

impl DiodeParams {
    /// Kind of this diode as freewheeling device: [`DiodeParams::recovery`], or a device with recovery if it has a
    /// recovery energy. `None`: not known.
    pub fn freewheel_kind(&self) -> Option<FreewheelKind> {
        let by_energy = (self.e_rec_ref > 0.0).then_some(FreewheelKind::WithRecovery);
        self.recovery.or(by_energy)
    }
}

#[cfg(test)]
mod tests {
    use super::FreewheelKind::{WithRecovery, WithoutRecovery};
    use super::*;

    fn fet(e_on_diode: Option<FreewheelKind>, other: Option<(f64, f64)>) -> MosfetParams {
        MosfetParams {
            r_ds_on_25: 40e-3,
            r_ds_on_tc: 0.0,
            e_on_ref: 400e-6,
            e_off_ref: 100e-6,
            e_on_tc: 4e-3,
            e_off_tc: 0.0,
            i_ref: 33.0,
            v_ref: 800.0,
            freewheel: FreewheelData {
                e_on_diode,
                e_on_other: other.map(|(e_ref, tc)| TurnOnEnergy { e_ref, tc }),
                recovery_free: false,
            },
        }
    }

    /// 400 µJ·(1 + 4e-3·100) = 560 µJ with, 250 µJ·(1 − 1e-3·100) = 225 µJ without recovery.
    #[test]
    fn energy_follows_the_freewheeling_device() {
        let m = fet(Some(WithRecovery), Some((250e-6, -1e-3)));
        let e = |k| m.turn_on_energy(125.0, k).unwrap();
        assert!((e(Some(WithRecovery)) - 560e-6).abs() < 1e-15);
        assert!((e(Some(WithoutRecovery)) - 225e-6).abs() < 1e-15);
        assert!((e(None) - 560e-6).abs() < 1e-15);
    }

    /// Without the second energy, or without a statement, every position uses `e_on_ref`.
    #[test]
    fn missing_data_changes_nothing() {
        for diode in [None, Some(WithRecovery), Some(WithoutRecovery)] {
            let m = fet(diode, None);
            for k in [None, Some(WithRecovery), Some(WithoutRecovery)] {
                let e = m.turn_on_energy(125.0, k).unwrap();
                assert_eq!(e, m.switching_energies(125.0).unwrap().0);
            }
        }
    }

    #[test]
    fn basis_names_the_direction() {
        use TurnOnBasis::*;
        let other = Some((250e-6, 0.0));
        let (with, without) = (Some(WithRecovery), Some(WithoutRecovery));
        for (measured, other, [w, wo, unknown]) in [
            (with, None, [IncludesRecovery, TooHigh, MaybeTooHigh]),
            (without, None, [TooLow, NoRecovery, MaybeTooLow]),
            (None, None, [NotStated, MaybeTooHigh, NotStated]),
            (with, other, [IncludesRecovery, NoRecovery, MaybeTooHigh]),
            (without, other, [IncludesRecovery, NoRecovery, MaybeTooLow]),
        ] {
            let m = fet(measured, other);
            assert_eq!(m.turn_on_basis(with), w);
            assert_eq!(m.turn_on_basis(without), wo);
            assert_eq!(m.turn_on_basis(None), unknown);
        }
        assert!(TooHigh > MaybeTooHigh && MaybeTooLow > NotStated);
        // Only an energy that does not fit, or may not fit, gives a warning.
        let warned = [
            NoRecovery,
            IncludesRecovery,
            NotStated,
            MaybeTooLow,
            MaybeTooHigh,
            TooLow,
            TooHigh,
        ]
        .map(|b| crate::losses::turn_on_warning(b).is_some());
        assert_eq!(warned, [false, false, false, true, true, true, true]);
    }

    #[test]
    fn a_rounding_current_is_no_turn_on() {
        assert!(is_hard_turn_on(1.0, 10.0) && is_hard_turn_on(1.0, 0.0));
        for (i_on, i_off) in [(0.0, 0.0), (0.0, 10.0), (2e-11, 10.0), (-1.0, 10.0)] {
            assert!(!is_hard_turn_on(i_on, i_off));
        }
    }

    #[test]
    fn invalid_data_are_errors() {
        assert!(fet(None, Some((1e-6, 0.0))).validate().is_err());
        for bad in [(-1e-6, 0.0), (f64::NAN, 0.0), (1e-6, f64::INFINITY)] {
            assert!(fet(Some(WithRecovery), Some(bad)).validate().is_err());
        }
        let too_cold = fet(Some(WithRecovery), Some((250e-6, -0.02)));
        assert!(too_cold
            .turn_on_energy(125.0, Some(WithoutRecovery))
            .is_err());
    }
}
