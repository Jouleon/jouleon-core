//! Inductances and capacitances from model parameters (jouleon-core #4).
//!
//! Most models of the core take L and C as given numbers. This module computes them from the
//! input parameters a user usually knows instead, all in SI units:
//!
//! - [`inductor`]: inductance of a core with an air gap from its magnetic path (reluctance
//!   model with the fringing factor of [`crate::losses::fringing_factor`]), from the inductance
//!   factor A_L, and its current dependence through the permeability roll-off
//!   ([`crate::losses::PermeabilityBias`]); inverses for the turns and the gap of a target L.
//!   The magnetizing inductance of a transformer is the same function with the primary turns
//!   ([`inductor::magnetizing_inductance`]).
//! - [`capacitor`]: plate and multilayer (MLCC) capacitors, the DC-bias derating of class-2
//!   ceramics from a table, and the ESR from the dissipation factor tan δ.
//! - [`conductor`]: closed-form inductances of a round wire, a wire pair, a coaxial line and a
//!   PCB trace above a plane (microstrip), and the capacitances of the coaxial line and the
//!   microstrip, each with its range of validity.
//! - [`tank`]: series resonant tanks (LLC, CLLC, CLL) from the resonant frequency and the
//!   characteristic impedance or the quality factor, and L_m from the inductance ratio.
//!
//! The converter-specific values that follow from ripple targets (output capacitance from the
//! voltage ripple, flyback magnetizing inductance from the current ripple or the CCM/DCM
//! boundary, output inductance of push-pull and full bridge) are methods of the operating
//! points in [`crate::topology`].
//!
//! # Given value or input parameters
//!
//! [`InductanceInput`] and [`CapacitanceInput`] hold an explicit value, a model
//! ([`InductanceModel`], [`CapacitanceModel`]) or both. [`InductanceInput::resolve`] returns
//! the value with its [`ValueSource`]: a given value always wins (the model is then not
//! evaluated), otherwise the model computes it. The numeric L and C fields of the operating
//! points take the resolved value; the buck and boost converters also accept the input
//! directly ([`crate::topology::BuckOperatingPoint::from_ripple_or_inductance_input`]).

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

pub mod capacitor;
pub mod conductor;
pub mod inductor;
pub(crate) mod ripple;
pub mod tank;

pub use capacitor::{esr_from_dissipation_factor, DcBiasDerating, PlateCapacitor, EPSILON_0};
pub use conductor::{
    coax_capacitance, coax_inductance, round_wire_inductance, wire_pair_inductance,
    CurrentDistribution, Microstrip, SPEED_OF_LIGHT,
};
pub use inductor::{
    inductance_from_al, magnetizing_inductance, turns_from_al, BiasedInductance, MagneticPath,
    TurnsForInductance,
};
pub use ripple::{esr_loss, CapacitorCurrent};
pub use tank::{fha_ac_resistance, CllcTank, LlcTank, SeriesTank};

/// Where a resolved inductance or capacitance came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValueSource {
    /// The caller gave the value explicitly.
    Given,
    /// The value was computed from the model parameters.
    Computed,
}

/// A resolved inductance (H) or capacitance (F) and where it came from.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Resolved {
    /// The value in H (inductance) or F (capacitance); finite and > 0.
    pub value: f64,
    /// Given or computed.
    pub source: ValueSource,
}

/// Model parameters an inductance can be computed from (all SI).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case")]
pub enum InductanceModel {
    /// Winding of `turns` turns on a core: [`MagneticPath::inductance`].
    Core {
        /// Magnetic path of the core with its air gap.
        path: MagneticPath,
        /// Number of turns (≥ 1).
        turns: u32,
    },
    /// Winding of `turns` turns on a core with the inductance factor `a_l` in H (per turn
    /// squared): [`inductance_from_al`].
    InductanceFactor {
        /// Inductance factor A_L in H. Range: finite, > 0.
        a_l: f64,
        /// Number of turns (≥ 1).
        turns: u32,
    },
    /// Straight round wire: [`round_wire_inductance`].
    RoundWire {
        /// Wire length in m. Range: finite, > 0.
        length: f64,
        /// Wire radius in m. Range: finite, > 0.
        radius: f64,
        /// Current distribution in the conductor.
        current: CurrentDistribution,
    },
    /// Loop of two parallel round wires (go and return): [`wire_pair_inductance`].
    WirePair {
        /// Length of the pair in m. Range: finite, > 0.
        length: f64,
        /// Radius of each wire in m. Range: finite, > 0.
        radius: f64,
        /// Centre-to-centre spacing in m. Range: finite, > 2·radius.
        spacing: f64,
        /// Current distribution in the conductors.
        current: CurrentDistribution,
    },
    /// Coaxial line, inner conductor and return through the shield: [`coax_inductance`].
    Coax {
        /// Line length in m. Range: finite, > 0.
        length: f64,
        /// Radius of the inner conductor in m. Range: finite, > 0.
        r_inner: f64,
        /// Inner radius of the shield in m. Range: finite, > r_inner.
        r_outer: f64,
        /// Current distribution in the inner conductor.
        current: CurrentDistribution,
    },
    /// PCB trace above a ground plane: [`Microstrip::inductance`].
    Microstrip {
        /// Cross-section of the trace.
        strip: Microstrip,
        /// Trace length in m. Range: finite, > 0.
        length: f64,
    },
}

impl InductanceModel {
    /// Inductance in H of the model.
    ///
    /// # Errors
    ///
    /// The errors of the function the variant names ([`Error::InvalidParameter`] for inputs
    /// outside the stated ranges, [`Error::NonFinite`] on overflow).
    pub fn inductance(&self) -> Result<f64> {
        match self {
            InductanceModel::Core { path, turns } => path.inductance(*turns),
            InductanceModel::InductanceFactor { a_l, turns } => inductance_from_al(*a_l, *turns),
            InductanceModel::RoundWire {
                length,
                radius,
                current,
            } => round_wire_inductance(*length, *radius, *current),
            InductanceModel::WirePair {
                length,
                radius,
                spacing,
                current,
            } => wire_pair_inductance(*length, *radius, *spacing, *current),
            InductanceModel::Coax {
                length,
                r_inner,
                r_outer,
                current,
            } => coax_inductance(*length, *r_inner, *r_outer, *current),
            InductanceModel::Microstrip { strip, length } => strip.inductance(*length),
        }
    }
}

/// Model parameters a capacitance can be computed from (all SI).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case")]
pub enum CapacitanceModel {
    /// Plate or multilayer capacitor: [`PlateCapacitor::capacitance`].
    Plate(PlateCapacitor),
    /// Class-2 ceramic capacitor at a DC bias: the nominal capacitance `c_nominal` in F
    /// derated with [`DcBiasDerating::capacitance`] at `v_dc` in V.
    DcBias {
        /// Nominal (zero-bias) capacitance in F. Range: finite, > 0.
        c_nominal: f64,
        /// Derating table C(V)/C_nominal.
        derating: DcBiasDerating,
        /// DC voltage across the capacitor in V. Range: finite.
        v_dc: f64,
    },
    /// Coaxial line: [`coax_capacitance`].
    Coax {
        /// Line length in m. Range: finite, > 0.
        length: f64,
        /// Radius of the inner conductor in m. Range: finite, > 0.
        r_inner: f64,
        /// Inner radius of the shield in m. Range: finite, > r_inner.
        r_outer: f64,
        /// Relative permittivity of the dielectric (dimensionless). Range: finite, ≥ 1.
        eps_r: f64,
    },
    /// PCB trace above a ground plane: [`Microstrip::capacitance`].
    Microstrip {
        /// Cross-section of the trace.
        strip: Microstrip,
        /// Trace length in m. Range: finite, > 0.
        length: f64,
    },
}

impl CapacitanceModel {
    /// Capacitance in F of the model.
    ///
    /// # Errors
    ///
    /// The errors of the function the variant names.
    pub fn capacitance(&self) -> Result<f64> {
        match self {
            CapacitanceModel::Plate(p) => p.capacitance(),
            CapacitanceModel::DcBias {
                c_nominal,
                derating,
                v_dc,
            } => derating.capacitance(*c_nominal, *v_dc),
            CapacitanceModel::Coax {
                length,
                r_inner,
                r_outer,
                eps_r,
            } => coax_capacitance(*length, *r_inner, *r_outer, *eps_r),
            CapacitanceModel::Microstrip { strip, length } => strip.capacitance(*length),
        }
    }
}

/// An inductance given as a value, as model parameters, or both (module documentation,
/// "Given value or input parameters").
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct InductanceInput {
    /// Explicit inductance in H (finite, > 0); wins over `model` when both are set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// Model parameters the inductance is computed from when `value` is `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<InductanceModel>,
}

impl InductanceInput {
    /// Input with an explicit value in H.
    pub fn from_value(l: f64) -> Self {
        Self {
            value: Some(l),
            model: None,
        }
    }

    /// Input with model parameters only.
    pub fn from_model(model: InductanceModel) -> Self {
        Self {
            value: None,
            model: Some(model),
        }
    }

    /// `true` when neither a value nor a model is set.
    pub fn is_empty(&self) -> bool {
        self.value.is_none() && self.model.is_none()
    }

    /// The inductance in H and its source: the given value if set, else the model's.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] when neither is set or the given value is not finite
    /// and > 0; the model's errors otherwise.
    pub fn resolve(&self) -> Result<Resolved> {
        resolve("inductance (H)", self.value, || {
            self.model.as_ref().map(InductanceModel::inductance)
        })
    }
}

/// A capacitance given as a value, as model parameters, or both (module documentation,
/// "Given value or input parameters").
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CapacitanceInput {
    /// Explicit capacitance in F (finite, > 0); wins over `model` when both are set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// Model parameters the capacitance is computed from when `value` is `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<CapacitanceModel>,
}

impl CapacitanceInput {
    /// Input with an explicit value in F.
    pub fn from_value(c: f64) -> Self {
        Self {
            value: Some(c),
            model: None,
        }
    }

    /// Input with model parameters only.
    pub fn from_model(model: CapacitanceModel) -> Self {
        Self {
            value: None,
            model: Some(model),
        }
    }

    /// `true` when neither a value nor a model is set.
    pub fn is_empty(&self) -> bool {
        self.value.is_none() && self.model.is_none()
    }

    /// The capacitance in F and its source: the given value if set, else the model's.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] when neither is set or the given value is not finite
    /// and > 0; the model's errors otherwise.
    pub fn resolve(&self) -> Result<Resolved> {
        resolve("capacitance (F)", self.value, || {
            self.model.as_ref().map(CapacitanceModel::capacitance)
        })
    }
}

fn resolve(
    name: &str,
    value: Option<f64>,
    model: impl FnOnce() -> Option<Result<f64>>,
) -> Result<Resolved> {
    if let Some(v) = value {
        check_positive(name, v)?;
        return Ok(Resolved {
            value: v,
            source: ValueSource::Given,
        });
    }
    match model() {
        Some(v) => {
            let v = v?;
            check_positive(name, v)?;
            Ok(Resolved {
                value: v,
                source: ValueSource::Computed,
            })
        }
        None => Err(Error::InvalidParameter(format!(
            "{name}: neither a value nor model parameters given"
        ))),
    }
}

pub(crate) fn check_positive(name: &str, x: f64) -> Result<()> {
    if x.is_finite() && x > 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "{name} must be finite and > 0, got {x}"
        )))
    }
}

pub(crate) fn check_non_negative(name: &str, x: f64) -> Result<()> {
    if x.is_finite() && x >= 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "{name} must be finite and ≥ 0, got {x}"
        )))
    }
}

pub(crate) fn finite(name: &str, x: f64) -> Result<f64> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(Error::NonFinite(name.into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn given_value_wins_over_the_model() {
        let both = InductanceInput {
            value: Some(10e-6),
            model: Some(InductanceModel::InductanceFactor {
                a_l: 1e-6,
                turns: 10,
            }),
        };
        let r = both.resolve().unwrap();
        assert_eq!(r.value, 10e-6);
        assert_eq!(r.source, ValueSource::Given);
        let model = InductanceInput {
            value: None,
            ..both
        };
        let r = model.resolve().unwrap();
        // A_L·N² = 1 µH · 100, by hand.
        assert!((r.value - 100e-6).abs() < 1e-18);
        assert_eq!(r.source, ValueSource::Computed);
    }

    #[test]
    fn empty_or_invalid_inputs_are_errors() {
        assert!(InductanceInput::default().resolve().is_err());
        assert!(CapacitanceInput::default().resolve().is_err());
        assert!(InductanceInput::from_value(f64::NAN).resolve().is_err());
        assert!(InductanceInput::from_value(-1e-6).resolve().is_err());
        assert!(CapacitanceInput::from_value(0.0).resolve().is_err());
        let bad = CapacitanceInput::from_model(CapacitanceModel::Plate(PlateCapacitor {
            area: 1e-4,
            gap: 0.0,
            eps_r: 1.0,
            layers: 1,
        }));
        assert!(bad.resolve().is_err());
    }
}
