//! Loss models for power semiconductors.
//!
//! Phase 0 model for a MOSFET:
//! - conduction loss `P_cond = I_rms² · R_DS(on)(T_j)` with a linear temperature coefficient,
//! - switching loss `P_sw = f_sw · (E_on + E_off) · (I / I_ref) · (V / V_ref)`, i.e. the
//!   datasheet energies scaled linearly from their test conditions.
//!
//! Further models:
//! - [`igbt`]: IGBT and freewheeling diode (threshold voltage + slope resistance, scaled
//!   E_on/E_off/E_rec),
//! - [`turn_on`]: turn-on energy for the freewheeling device of a converter,
//! - [`table`]: switching-energy lookup tables E(I, V, T_j) with trilinear interpolation,
//! - [`magnetics`]: inductor core loss (Steinmetz / iGSE) and winding loss (R_dc(T), F_R(f)
//!   from a table or Dowell, harmonic copper loss),
//! - [`magnetics_design`]: magnetics designer (core geometry, reluctance model with fringing,
//!   winding layout, losses, temperature rise, turns / gap proposal),
//! - [`waveform`]: inductor losses from a simulated periodic current (modes 2/3),
//! - [`validity`]: Steinmetz fit-range warnings and the summed converter loss [`LossTotal`].

use serde::{Deserialize, Serialize};

pub mod igbt;
pub mod leakage;
pub mod magnetics;
pub mod magnetics_design;
pub mod table;
pub mod transformer_design;
pub mod turn_on;
pub mod validity;
pub mod waveform;

pub use igbt::{DiodeParams, EnergyScaling, IgbtParams, SwitchOperatingPoint};
pub use leakage::leakage_turn_on_factor;
pub(crate) use leakage::T_J_RISE;
pub use magnetics::{
    closed_period_equivalent_frequencies, dowell_factor, dowell_factor_real, dowell_layer_factor,
    dowell_layer_loss, piecewise_linear_equivalent_frequencies, resistivity,
    triangle_current_spectrum, triangle_dcm_equivalent_frequencies,
    triangle_equivalent_frequencies, triangle_remainder_bound, AcFactorTable, AcResistanceFactor,
    CoreLoss, CurrentSpectrum, DowellWinding, HarmonicLoss, InductorLosses, InductorParams,
    SteinmetzParams, SteinmetzTemperature, WindingLoss, WindingLossBreakdown, WindingResistance,
    COPPER_RHO_20, COPPER_TC,
};
pub use magnetics_design::{
    b_sat_at, fringing_factor, mclyman_surface_coefficient, propose_design,
    propose_design_with_limits, AirGap, BsatPoint, Conductor, CoreGeometry, DcBiasLossFactor,
    DesignCandidate, DesignLimits, DesignMaterial, DesignProposal, DesignTarget, DesignWarning,
    Excitation, FieldSolverOverrides, MagneticDesign, MagneticDesignResult, PermeabilityBias,
    Reluctance, WindingDesign, WindingLayout, DESIGN_HARMONICS, MCLYMAN_DELTA_T_MAX,
    MCLYMAN_EXPONENT, PERMEABILITY_DROP_WARNING,
};

use crate::Result;
use igbt::{
    check_finite, check_non_negative, check_positive, linear_in_temperature, slope_resistance,
};
pub use table::{Extrapolation, SwitchingEnergyTable, TableValue};
pub use transformer_design::{
    LayerMmf, TransformerDesign, TransformerDesignResult, TransformerExcitation,
    TransformerOverrides, TransformerWinding, TransformerWindingResult, WindingSection,
};
pub use turn_on::{FreewheelData, FreewheelKind, TurnOnBasis, TurnOnEnergy};
pub use validity::{
    dc_bias_warnings, junction_temperature_warning, saturation_warning, turn_on_warning,
    FitQuantity, LossBalance, LossTotal, LossWarning, SteinmetzFitRange, DC_BIAS_RATIO_THRESHOLD,
};
pub(crate) use waveform::fourier;
pub use waveform::{
    periodic_current_spectrum, InductorWaveformLosses, InductorWaveformThermalResult,
};

fn is_zero(x: &f64) -> bool {
    *x == 0.0
}

/// MOSFET parameters taken from a datasheet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MosfetParams {
    /// On-state resistance at 25 °C in Ω. Range: finite, ≥ 0.
    pub r_ds_on_25: f64,
    /// Linear temperature coefficient of R_DS(on) in 1/K (e.g. 0.006 for +0.6 %/K).
    /// Range: finite.
    pub r_ds_on_tc: f64,
    /// Turn-on energy at the reference point and 25 °C in J. Range: finite, ≥ 0. A datasheet measures it with a
    /// freewheeling diode, usually the body diode of the same part: the recovery of that diode is then
    /// part of this energy and must not be added again.
    pub e_on_ref: f64,
    /// Turn-off energy at the reference point and 25 °C in J. Range: finite, ≥ 0.
    pub e_off_ref: f64,
    /// Linear temperature coefficient of the turn-on energy in 1/K, relative to 25 °C (e.g. 0.004 for
    /// +0.4 %/K): E_on(T_j) = E_on,ref·(1 + TC·(T_j − 25 °C)). It rises mostly through the recovery charge of the
    /// freewheeling body diode. Range: finite. 0 (default, omitted in files): not stated, no temperature
    /// dependence.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub e_on_tc: f64,
    /// Linear temperature coefficient of the turn-off energy in 1/K, relative to 25 °C, as `e_on_tc`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub e_off_tc: f64,
    /// Freewheeling device of the E_on test and a second E_on for the other kind of device ([`turn_on`]). Default
    /// (omitted in files): nothing stated.
    #[serde(default, skip_serializing_if = "FreewheelData::is_empty")]
    pub freewheel: FreewheelData,
    /// Reference current of the switching energies in A. Range: finite, > 0.
    pub i_ref: f64,
    /// Reference voltage of the switching energies in V. Range: finite, > 0.
    pub v_ref: f64,
}

/// Loss breakdown in W.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Losses {
    /// Conduction loss in W.
    pub conduction: f64,
    /// Switching loss in W (for a diode: reverse-recovery loss).
    pub switching: f64,
}

impl Losses {
    /// Sum of conduction and switching loss in W.
    pub fn total(&self) -> f64 {
        self.conduction + self.switching
    }
}

impl std::ops::Add for Losses {
    type Output = Losses;
    fn add(self, o: Losses) -> Losses {
        Losses {
            conduction: self.conduction + o.conduction,
            switching: self.switching + o.switching,
        }
    }
}

impl MosfetParams {
    /// Checks the parameter ranges given in the field docs: `r_ds_on_25` (Ω), `e_on_ref` and
    /// `e_off_ref` (J) finite and ≥ 0, `r_ds_on_tc` (1/K) finite, `i_ref` (A) and `v_ref` (V)
    /// finite and > 0. Returns [`crate::Error::InvalidParameter`] naming the first bad field.
    pub fn validate(&self) -> Result<()> {
        check_non_negative("r_ds_on_25 (Ω)", self.r_ds_on_25)?;
        check_finite("r_ds_on_tc (1/K)", self.r_ds_on_tc)?;
        check_non_negative("e_on_ref (J)", self.e_on_ref)?;
        check_non_negative("e_off_ref (J)", self.e_off_ref)?;
        check_finite("e_on_tc (1/K)", self.e_on_tc)?;
        check_finite("e_off_tc (1/K)", self.e_off_tc)?;
        check_positive("i_ref (A)", self.i_ref)?;
        check_positive("v_ref (V)", self.v_ref)?;
        self.freewheel.validate()
    }

    /// Turn-on and turn-off energy (E_on, E_off) in J at the reference current and voltage and the junction
    /// temperature `t_j` in °C: E_ref·(1 + TC·(T_j − 25 °C)) with `e_on_tc` and `e_off_tc`. The datasheet
    /// heats both devices of the test circuit to T_j, so the freewheeling device is taken to be as hot as
    /// the switch. E_on belongs to the freewheeling device of the datasheet; the energy for the device of a
    /// converter is [`MosfetParams::turn_on_energy`].
    ///
    /// # Errors
    ///
    /// [`crate::Error::InvalidParameter`] for a temperature that is not finite or not above −273.15 °C, and
    /// for a negative energy there (a coefficient extrapolated too far).
    pub fn switching_energies(&self, t_j: f64) -> Result<(f64, f64)> {
        Ok((
            linear_in_temperature("E_on", "J", self.e_on_ref, self.e_on_tc, 25.0, t_j)?,
            linear_in_temperature("E_off", "J", self.e_off_ref, self.e_off_tc, 25.0, t_j)?,
        ))
    }

    /// R_DS(on) in Ω at junction temperature `t_j` in °C, like [`MosfetParams::r_ds_on`] but
    /// checked: `t_j` must be finite and above −273.15 °C, and the linear model
    /// `R_25·(1 + TC·(T_j − 25 °C))` must not be negative there (a temperature coefficient
    /// extrapolated too far). Errors are [`crate::Error::InvalidParameter`].
    pub fn r_ds_on_checked(&self, t_j: f64) -> Result<f64> {
        slope_resistance("R_DS(on)", self.r_ds_on_25, self.r_ds_on_tc, 25.0, t_j)
    }

    /// R_DS(on) in Ω at junction temperature `t_j` in °C.
    pub fn r_ds_on(&self, t_j: f64) -> f64 {
        self.r_ds_on_25 * (1.0 + self.r_ds_on_tc * (t_j - 25.0))
    }

    /// Conduction loss for an RMS current `i_rms` at junction temperature `t_j`.
    pub fn conduction_loss(&self, i_rms: f64, t_j: f64) -> f64 {
        i_rms * i_rms * self.r_ds_on(t_j)
    }

    /// Switching loss in W for hard switching of the current `i` in A at the voltage `v` in V with the
    /// frequency `f_sw` in Hz at the junction temperature `t_j` in °C. Errors as
    /// [`Self::switching_energies`].
    pub fn switching_loss(&self, i: f64, v: f64, f_sw: f64, t_j: f64) -> Result<f64> {
        let (e_on, e_off) = self.switching_energies(t_j)?;
        Ok(f_sw * (e_on + e_off) * (i / self.i_ref) * (v / self.v_ref))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fet() -> MosfetParams {
        MosfetParams {
            r_ds_on_25: 0.010,
            r_ds_on_tc: 0.005,
            e_on_ref: 100e-6,
            e_off_ref: 50e-6,
            i_ref: 20.0,
            v_ref: 400.0,
            e_on_tc: 0.0,
            e_off_tc: 0.0,
            freewheel: Default::default(),
        }
    }

    #[test]
    fn r_ds_on_temperature() {
        assert!((fet().r_ds_on(125.0) - 0.015).abs() < 1e-12);
    }

    #[test]
    fn conduction_and_switching() {
        let f = fet();
        assert!((f.conduction_loss(10.0, 25.0) - 1.0).abs() < 1e-12);
        // At the reference point: 150 µJ · 10 kHz = 1.5 W.
        assert!((f.switching_loss(20.0, 400.0, 10e3, 25.0).unwrap() - 1.5).abs() < 1e-12);
        // Half current, half voltage → a quarter.
        assert!((f.switching_loss(10.0, 200.0, 10e3, 25.0).unwrap() - 0.375).abs() < 1e-12);
    }

    #[test]
    fn validate_ranges() {
        assert!(fet().validate().is_ok());
        let ideal = MosfetParams {
            r_ds_on_25: 0.0,
            r_ds_on_tc: -0.001,
            e_on_ref: 0.0,
            e_off_ref: 0.0,
            ..fet()
        };
        assert!(ideal.validate().is_ok());
        let bad = [
            MosfetParams {
                r_ds_on_25: -1e-3,
                ..fet()
            },
            MosfetParams {
                r_ds_on_25: f64::NAN,
                ..fet()
            },
            MosfetParams {
                r_ds_on_tc: f64::INFINITY,
                ..fet()
            },
            MosfetParams {
                e_on_ref: -1e-6,
                ..fet()
            },
            MosfetParams {
                e_off_ref: f64::INFINITY,
                ..fet()
            },
            MosfetParams {
                i_ref: 0.0,
                ..fet()
            },
            MosfetParams {
                v_ref: f64::NAN,
                ..fet()
            },
        ];
        for b in bad {
            assert!(b.validate().is_err(), "{b:?}");
        }
    }

    #[test]
    fn r_ds_on_checked_range() {
        // 10 mΩ · (1 + 0.005 · 100) = 15 mΩ, same as the unchecked model.
        assert!((fet().r_ds_on_checked(125.0).unwrap() - 0.015).abs() < 1e-12);
        // 1 + 0.005 · (−225 − 25) = −0.25 < 0: extrapolated too far.
        assert!(fet().r_ds_on_checked(-225.0).is_err());
        for t in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -273.15, -300.0] {
            assert!(fet().r_ds_on_checked(t).is_err(), "{t}");
        }
    }
}
