//! Validity warnings of loss models and the summed loss of a converter.
//!
//! A Steinmetz fit is only trustworthy inside the range of the measurements it was fitted to
//! (frequency, peak flux density, temperature). [`SteinmetzFitRange`] states that range;
//! [`SteinmetzFitRange::check`] returns a [`LossWarning`] for every quantity outside it. The
//! loss value is still computed and returned; the warning tells the caller it is extrapolated.

use serde::{Deserialize, Serialize};

use super::igbt::check_finite;
use super::InductorLosses;
use crate::{Error, Result};

/// Fit range of a set of Steinmetz parameters ([`super::SteinmetzParams`]): the measured
/// operating points they were fitted to, e.g. from the material datasheet's loss curves.
///
/// Every bound is optional (`None` = not stated, never warned); bounds are inclusive. A bound
/// that is given must be finite, and `min ≤ max` when both are given.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct SteinmetzFitRange {
    /// Lowest fitted frequency in Hz (> 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f_min: Option<f64>,
    /// Highest fitted frequency in Hz (> 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f_max: Option<f64>,
    /// Lowest fitted peak flux density B̂ in T (≥ 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b_peak_min: Option<f64>,
    /// Highest fitted peak flux density B̂ in T (≥ 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b_peak_max: Option<f64>,
    /// Lowest fitted core temperature in °C (> −273.15); compared with the winding
    /// temperature of the lumped inductor node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_min: Option<f64>,
    /// Highest fitted core temperature in °C (> −273.15); compared with the winding
    /// temperature of the lumped inductor node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_max: Option<f64>,
}

/// Quantity of a [`SteinmetzFitRange`] bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FitQuantity {
    /// Frequency in Hz.
    Frequency,
    /// Peak flux density B̂ in T (half the peak-to-peak swing; DC bias not modelled).
    FluxDensityPeak,
    /// Core temperature in °C. The inductor is one lumped thermal node, so this is the
    /// winding temperature of the loss model (`t_winding`).
    Temperature,
}

/// A warning attached to a loss result: the value was computed, but a model was used outside
/// its stated validity range.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LossWarning {
    /// The operating point is outside the Steinmetz fit range in `quantity`: `value` (unit of
    /// the quantity, see [`FitQuantity`]) is below `min` or above `max` (same unit; `None` =
    /// bound not stated).
    OutsideSteinmetzFitRange {
        quantity: FitQuantity,
        value: f64,
        min: Option<f64>,
        max: Option<f64>,
    },
    /// The analytic CCM buck model ([`crate::topology::BuckOperatingPoint`]) was used at a
    /// point with `half_ripple = ΔI/2 > i_out` (both in A): the triangular current reaches
    /// below zero. A synchronous buck then runs in forced CCM (negative valley), which the
    /// model covers; an asynchronous (diode) buck enters DCM, which it does not (use the
    /// simulated current of mode 2/3 instead).
    BuckDiscontinuousConduction { i_out: f64, half_ripple: f64 },
}

impl SteinmetzFitRange {
    /// Checks the ranges stated on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        let pairs = [
            ("f", self.f_min, self.f_max, 0.0, false),
            ("b_peak", self.b_peak_min, self.b_peak_max, 0.0, true),
            ("t", self.t_min, self.t_max, -273.15, false),
        ];
        for (name, lo, hi, floor, floor_ok) in pairs {
            for x in [lo, hi].into_iter().flatten() {
                check_finite(&format!("Steinmetz fit range {name} bound"), x)?;
                if x < floor || (!floor_ok && x == floor) {
                    return Err(Error::InvalidParameter(format!(
                        "Steinmetz fit range {name} bound {x} must be {} {floor}",
                        if floor_ok { "≥" } else { ">" }
                    )));
                }
            }
            if let (Some(lo), Some(hi)) = (lo, hi) {
                if lo > hi {
                    return Err(Error::InvalidParameter(format!(
                        "Steinmetz fit range {name}: min {lo} > max {hi}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Warnings for the operating point frequency `f` in Hz, peak flux density `b_peak` in T
    /// and core temperature `t` in °C (all finite; the winding temperature of the lumped
    /// inductor node): one [`LossWarning`] per quantity below its
    /// `min` or above its `max` (bounds inclusive); empty inside the range.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid range ([`Self::validate`]) or a non-finite
    /// operating point.
    pub fn check(&self, f: f64, b_peak: f64, t: f64) -> Result<Vec<LossWarning>> {
        self.validate()?;
        let items = [
            (FitQuantity::Frequency, f, self.f_min, self.f_max),
            (
                FitQuantity::FluxDensityPeak,
                b_peak,
                self.b_peak_min,
                self.b_peak_max,
            ),
            (FitQuantity::Temperature, t, self.t_min, self.t_max),
        ];
        let mut out = Vec::new();
        for (quantity, value, min, max) in items {
            check_finite("fit-range operating point", value)?;
            let below = min.is_some_and(|m| value < m);
            let above = max.is_some_and(|m| value > m);
            if below || above {
                out.push(LossWarning::OutsideSteinmetzFitRange {
                    quantity,
                    value,
                    min,
                    max,
                });
            }
        }
        Ok(out)
    }
}

/// Summed losses of a converter in W: semiconductors plus inductor, with the warnings of the
/// models used. This is the one place where the parts are added up.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct LossTotal {
    /// All semiconductor losses (conduction + switching + recovery) in W.
    pub p_devices: f64,
    /// Inductor core loss in W (0 without an inductor).
    pub p_core: f64,
    /// Inductor winding loss in W (0 without an inductor).
    pub p_winding: f64,
    /// Total `p_devices + p_core + p_winding` in W.
    pub total: f64,
    /// Validity warnings of the models (empty when every model was inside its range).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<LossWarning>,
}

impl LossTotal {
    /// Sums `p_devices` in W (finite, ≥ 0) and the inductor losses (if any) into a
    /// [`LossTotal`] carrying `warnings`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for a negative or non-finite part, [`Error::NonFinite`] when
    /// the sum overflows.
    pub fn new(
        p_devices: f64,
        inductor: Option<&InductorLosses>,
        warnings: Vec<LossWarning>,
    ) -> Result<Self> {
        let (p_core, p_winding) = inductor.map_or((0.0, 0.0), |l| (l.p_core, l.p_winding));
        for (name, x) in [
            ("p_devices (W)", p_devices),
            ("p_core (W)", p_core),
            ("p_winding (W)", p_winding),
        ] {
            if !(x.is_finite() && x >= 0.0) {
                return Err(Error::InvalidParameter(format!(
                    "loss total: {name} = {x} must be finite and ≥ 0"
                )));
            }
        }
        let total = p_devices + p_core + p_winding;
        if !total.is_finite() {
            return Err(Error::NonFinite("total loss (W)".into()));
        }
        Ok(Self {
            p_devices,
            p_core,
            p_winding,
            total,
            warnings,
        })
    }

    /// Total inductor loss `p_core + p_winding` in W.
    pub fn p_inductor(&self) -> f64 {
        self.p_core + self.p_winding
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_range_bounds_inclusive() {
        let r = SteinmetzFitRange {
            f_min: Some(25e3),
            f_max: Some(500e3),
            b_peak_max: Some(0.2),
            ..Default::default()
        };
        assert!(r.check(25e3, 0.2, 200.0).unwrap().is_empty());
        let w = r.check(24.9e3, 0.2001, 25.0).unwrap();
        assert_eq!(w.len(), 2);
        assert!(r.check(f64::NAN, 0.1, 25.0).is_err());
        let bad = SteinmetzFitRange {
            f_min: Some(2e3),
            f_max: Some(1e3),
            ..Default::default()
        };
        assert!(bad.validate().is_err());
        let bad = SteinmetzFitRange {
            f_min: Some(0.0),
            ..Default::default()
        };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn loss_total_sums_and_rejects_bad_parts() {
        let l = InductorLosses {
            p_core: 0.5,
            p_winding: 0.25,
            ..Default::default()
        };
        let t = LossTotal::new(2.0, Some(&l), vec![]).unwrap();
        assert_eq!((t.total, t.p_inductor()), (2.75, 0.75));
        assert_eq!(LossTotal::new(2.0, None, vec![]).unwrap().total, 2.0);
        assert!(LossTotal::new(f64::NAN, None, vec![]).is_err());
        assert!(LossTotal::new(-1.0, None, vec![]).is_err());
        assert!(LossTotal::new(
            f64::MAX,
            Some(&InductorLosses {
                p_core: f64::MAX,
                ..l
            }),
            vec![]
        )
        .is_err());
    }
}
