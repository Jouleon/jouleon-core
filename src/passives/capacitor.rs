//! Capacitors from geometry and datasheet tables (jouleon-core #4, part 4).
//!
//! # Plate and multilayer capacitor
//!
//! Parallel plates of overlap area A at the distance d with a dielectric ε_r (Griffiths,
//! *Introduction to Electrodynamics*, 4th ed., §2.5.4, example 2.11), and a stack of k such
//! layers connected in parallel, the build of a multilayer ceramic capacitor (MLCC) with
//! k + 1 interleaved electrodes:
//!
//! ```text
//! C = ε0 · ε_r · A · k / d
//! ```
//!
//! Valid for d ≪ √A: the fringing field at the plate edges is neglected (the relative error is
//! of the order d/√A). This range is not checked (see the conductor module, "Validity ranges
//! are not enforced").
//!
//! # DC-bias derating of class-2 ceramics
//!
//! The permittivity of ferroelectric (class-2, X7R/X5R) dielectrics falls with the DC field;
//! manufacturers publish C(V_dc)/C_nominal as a curve measured with a small AC signal at the
//! DC bias. [`DcBiasDerating`] holds that curve as a table (linear between the points, the
//! last value held above it). The table gives the small-signal capacitance C(V) = dQ/dV, the
//! one that sets the ripple at an operating point; the charge-equivalent (large-signal)
//! capacitance for a swing from 0 to V is `C_Q = Q(V)/V = (1/V)·∫₀^V C(v) dv`.
//!
//! # ESR from the dissipation factor
//!
//! The dissipation factor of the series equivalent circuit is tan δ = ESR/|X_C| = ESR·ω·C
//! (IEC 60384-1, definition of the tangent of the loss angle), so
//!
//! ```text
//! ESR = tan δ / (2π · f · C)
//! ```
//!
//! at the frequency where tan δ was measured (it is frequency dependent).

use serde::{Deserialize, Serialize};

use super::{check_non_negative, check_positive, finite};
use crate::{Error, Result};

/// Vacuum permittivity ε0 in F/m, CODATA 2018 (8.8541878128(13) × 10⁻¹² F/m), consistent
/// with the vacuum permeability of the core (`ε0 = 1/(μ0·c²)` with the same CODATA set).
pub const EPSILON_0: f64 = 8.854_187_812_8e-12;

/// Plate capacitor or multilayer ceramic capacitor (module documentation).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlateCapacitor {
    /// Overlap area A of two neighbouring electrodes in m². Range: finite, > 0.
    pub area: f64,
    /// Dielectric thickness d of one layer in m. Range: finite, > 0, ≪ √area.
    pub gap: f64,
    /// Relative permittivity ε_r of the dielectric (dimensionless). Range: finite, ≥ 1.
    pub eps_r: f64,
    /// Number k of dielectric layers in parallel (dimensionless): 1 for a plate capacitor,
    /// electrodes − 1 for an MLCC. Range: ≥ 1.
    #[serde(default = "one")]
    pub layers: u32,
}

fn one() -> u32 {
    1
}

impl PlateCapacitor {
    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        check_positive("plate area (m²)", self.area)?;
        check_positive("dielectric thickness (m)", self.gap)?;
        check_eps_r(self.eps_r)?;
        if self.layers == 0 {
            return Err(Error::InvalidParameter(
                "number of dielectric layers must be ≥ 1".into(),
            ));
        }
        Ok(())
    }

    /// Capacitance `ε0·ε_r·A·k/d` in F (module documentation).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for fields outside their ranges; [`Error::NonFinite`] on
    /// overflow.
    pub fn capacitance(&self) -> Result<f64> {
        self.validate()?;
        finite(
            "plate capacitance (F)",
            EPSILON_0 * self.eps_r * self.area * f64::from(self.layers) / self.gap,
        )
    }
}

/// DC-bias derating C(V)/C_nominal of a class-2 ceramic capacitor (module documentation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DcBiasDerating {
    /// DC voltages in V: finite, starting at 0, strictly increasing.
    pub v: Vec<f64>,
    /// C(V)/C_nominal at `v` (dimensionless): finite, > 0.
    pub ratio: Vec<f64>,
}

impl DcBiasDerating {
    /// Checks the table: equal, non-zero lengths, `v[0] = 0`, `v` strictly increasing,
    /// ratios finite and > 0.
    pub fn validate(&self) -> Result<()> {
        if self.v.is_empty() || self.v.len() != self.ratio.len() {
            return Err(Error::InvalidParameter(format!(
                "DC-bias table needs equal, non-zero lengths, got {} and {}",
                self.v.len(),
                self.ratio.len()
            )));
        }
        if self.v[0] != 0.0 {
            return Err(Error::InvalidParameter(format!(
                "DC-bias table must start at 0 V, got {} V",
                self.v[0]
            )));
        }
        for (&v, &r) in self.v.iter().zip(&self.ratio) {
            check_non_negative("DC-bias table voltage (V)", v)?;
            check_positive("DC-bias table ratio C/C_nominal", r)?;
        }
        if self.v.windows(2).any(|w| w[1] <= w[0]) {
            return Err(Error::InvalidParameter(
                "DC-bias table voltages must be strictly increasing".into(),
            ));
        }
        Ok(())
    }

    /// C(V)/C_nominal at the DC voltage `v_dc` in V (finite; the sign is ignored), linear
    /// between the points, the last ratio held above the table.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid table or voltage.
    pub fn ratio_at(&self, v_dc: f64) -> Result<f64> {
        self.validate()?;
        if !v_dc.is_finite() {
            return Err(Error::InvalidParameter(format!(
                "DC voltage must be finite, got {v_dc} V"
            )));
        }
        Ok(self.ratio_unchecked(v_dc.abs()))
    }

    fn ratio_unchecked(&self, v: f64) -> f64 {
        let n = self.v.len();
        if v >= self.v[n - 1] {
            return self.ratio[n - 1];
        }
        let k = self.v.partition_point(|&x| x <= v) - 1;
        let w = (v - self.v[k]) / (self.v[k + 1] - self.v[k]);
        self.ratio[k] * (1.0 - w) + self.ratio[k + 1] * w
    }

    /// Small-signal capacitance `C_nominal·ratio(|V_dc|)` in F at the DC voltage `v_dc` in V
    /// for the nominal capacitance `c_nominal` in F (finite, > 0).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for invalid inputs; [`Error::NonFinite`] on overflow.
    pub fn capacitance(&self, c_nominal: f64, v_dc: f64) -> Result<f64> {
        check_positive("nominal capacitance (F)", c_nominal)?;
        finite("DC-bias capacitance (F)", c_nominal * self.ratio_at(v_dc)?)
    }

    /// Charge-equivalent capacitance `Q(V)/V = (C_nominal/V)·∫₀^|V| ratio dv` in F for a swing
    /// from 0 to `v` in V (exact trapezoids of the linear table; `C_nominal·ratio(0)` at
    /// V = 0), nominal capacitance `c_nominal` in F (finite, > 0).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for invalid inputs; [`Error::NonFinite`] on overflow.
    pub fn charge_capacitance(&self, c_nominal: f64, v: f64) -> Result<f64> {
        check_positive("nominal capacitance (F)", c_nominal)?;
        let r0 = self.ratio_at(v)?;
        let x = v.abs();
        if x == 0.0 {
            return finite("charge capacitance (F)", c_nominal * r0);
        }
        let mut acc = 0.0;
        let mut prev = (0.0, self.ratio[0]);
        for (&vk, &rk) in self.v.iter().zip(&self.ratio).skip(1) {
            if vk >= x {
                break;
            }
            acc += 0.5 * (prev.1 + rk) * (vk - prev.0);
            prev = (vk, rk);
        }
        acc += 0.5 * (prev.1 + self.ratio_unchecked(x)) * (x - prev.0);
        finite("charge capacitance (F)", c_nominal * acc / x)
    }
}

/// Equivalent series resistance `ESR = tan δ/(2π·f·C)` in Ω from the dissipation factor
/// `tan_delta` (dimensionless, finite, ≥ 0) measured at the frequency `f` in Hz (finite, > 0)
/// on the capacitance `c` in F (finite, > 0) (module documentation).
///
/// # Errors
///
/// [`Error::InvalidParameter`] for inputs outside the ranges; [`Error::NonFinite`] on
/// overflow.
pub fn esr_from_dissipation_factor(tan_delta: f64, f: f64, c: f64) -> Result<f64> {
    check_non_negative("dissipation factor tan δ", tan_delta)?;
    check_positive("frequency (Hz)", f)?;
    check_positive("capacitance (F)", c)?;
    finite("ESR (Ω)", tan_delta / (2.0 * std::f64::consts::PI * f * c))
}

pub(crate) fn check_eps_r(eps_r: f64) -> Result<()> {
    if eps_r.is_finite() && eps_r >= 1.0 {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "relative permittivity eps_r must be finite and ≥ 1, got {eps_r}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> DcBiasDerating {
        DcBiasDerating {
            v: vec![0.0, 10.0, 20.0],
            ratio: vec![1.0, 0.8, 0.4],
        }
    }

    #[test]
    fn derating_interpolates_and_holds() {
        let t = table();
        assert!((t.ratio_at(5.0).unwrap() - 0.9).abs() < 1e-15);
        assert!((t.ratio_at(-15.0).unwrap() - 0.6).abs() < 1e-15);
        assert_eq!(t.ratio_at(50.0).unwrap(), 0.4);
    }

    #[test]
    fn invalid_tables_are_errors() {
        let bad = [
            DcBiasDerating {
                v: vec![],
                ratio: vec![],
            },
            DcBiasDerating {
                v: vec![1.0, 2.0],
                ratio: vec![1.0, 0.5],
            },
            DcBiasDerating {
                v: vec![0.0, 0.0],
                ratio: vec![1.0, 0.5],
            },
            DcBiasDerating {
                v: vec![0.0, 1.0],
                ratio: vec![1.0, 0.0],
            },
            DcBiasDerating {
                v: vec![0.0, 1.0],
                ratio: vec![1.0],
            },
        ];
        for t in bad {
            assert!(t.capacitance(1e-6, 0.5).is_err(), "{t:?}");
        }
        assert!(table().capacitance(1e-6, f64::NAN).is_err());
        assert!(esr_from_dissipation_factor(0.01, 0.0, 1e-6).is_err());
        assert!(esr_from_dissipation_factor(-0.01, 1e3, 1e-6).is_err());
        let p = PlateCapacitor {
            area: 1e-4,
            gap: 1e-5,
            eps_r: 0.5,
            layers: 1,
        };
        assert!(p.capacitance().is_err());
        assert!(PlateCapacitor {
            eps_r: 2.0,
            layers: 0,
            ..p
        }
        .capacitance()
        .is_err());
    }
}
