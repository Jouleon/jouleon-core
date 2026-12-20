//! Closed-form parasitics of conductors (jouleon-core #4, part 5).
//!
//! # Current distribution
//!
//! [`CurrentDistribution::Uniform`] is the low-frequency case (radius ≪ skin depth δ =
//! √(ρ/(π·f·μ0))): the current fills the cross-section and the internal inductance μ0/(8π)
//! per metre of a round conductor counts. [`CurrentDistribution::Surface`] is the
//! high-frequency limit (radius ≫ δ): the current flows on the surface, no internal
//! inductance, and in a wire pair the proximity effect moves it to the facing sides.
//! In between the inductance lies between the two values.
//!
//! # Round wire (partial self-inductance)
//!
//! Geometric-mean-distance method (Grover, *Inductance Calculations*, 1946, ch. 3 and the
//! mutual inductance of two parallel filaments of length l at the distance g, ch. 4):
//!
//! ```text
//! M(l, g) = μ0·l/(2π) · [asinh(l/g) − √(1 + (g/l)²) + g/l]
//! L = M(l, g),  g = r·e^(−1/4) (uniform current, solid round wire),  g = r (surface current)
//! ```
//!
//! For l ≫ r this is Rosa's formula L = μ0·l/(2π)·(ln(2l/r) − 3/4) (Rosa, "The self and
//! mutual inductances of linear conductors", Bull. Bureau of Standards 4(2), 1908). Valid for
//! a straight wire with l ≥ 10·r (the GMD substitution assumes a slender conductor). A partial
//! inductance: the inductance of a circuit is the sum over its segments including their mutual
//! inductances.
//!
//! # Wire pair, coaxial line (transmission-line forms)
//!
//! Per unit length, exact for infinitely long lines (Ramo, Whinnery, Van Duzer, *Fields and
//! Waves in Communication Electronics*, 3rd ed., table 5.11; Pozar, *Microwave Engineering*,
//! 4th ed., table 2.1), radius r (a) of the wires (inner conductor), spacing D centre to
//! centre, shield inner radius b:
//!
//! ```text
//! wire pair (loop):  L' = μ0/π · acosh(D/(2r))              (surface, proximity included)
//!                    L' = μ0/π · (ln(D/r) + 1/4)            (uniform: line currents + 2·μ0/(8π))
//! coax:              L' = μ0/(2π) · ln(b/a)    (+ μ0/(8π): uniform current, inner conductor)
//!                    C' = 2π·ε0·ε_r / ln(b/a)
//! ```
//!
//! The total is L'·length; valid for length ≫ D (wire pair, end effects neglected) and a thin
//! shield (its internal inductance is neglected).
//!
//! # PCB trace above a plane (microstrip)
//!
//! Quasi-static closed forms of Hammerstad ("Equations for microstrip circuit design", Proc.
//! 5th European Microwave Conference, 1975) as given by Pozar, *Microwave Engineering*,
//! 4th ed., §3.8, eqs. (3.195)–(3.196), for a strip of width W on a substrate of thickness h:
//!
//! ```text
//! ε_e = (ε_r + 1)/2 + (ε_r − 1)/2 · 1/√(1 + 12·h/W)
//! Z_0 = 60/√ε_e · ln(8h/W + W/(4h))                                    W/h ≤ 1
//! Z_0 = 120π / (√ε_e · (W/h + 1.393 + 0.667·ln(W/h + 1.444)))           W/h ≥ 1
//! L' = Z_0·√ε_e / c0,   C' = √ε_e / (Z_0·c0)
//! ```
//!
//! L' does not depend on ε_r (Z_0·√ε_e is the impedance of the same strip in air). Valid for a
//! thin strip (thickness ≪ W), a wide ground plane and frequencies where the line is quasi-TEM,
//! for about 0.05 ≤ W/h ≤ 20. Pozar's ε_e drops Hammerstad's term 0.04·(1 − W/h)² for
//! W/h < 1, so for narrow strips ε_e and C' can be up to about 2 % low (W/h = 0.05) and Z_0
//! about 1 % high; L' is unaffected. The two Z_0 branches differ by 0.5 % at W/h = 1.
//!
//! # Validity ranges are not enforced
//!
//! The functions here reject only geometry that is impossible (non-positive sizes, wires that
//! overlap, a shield inside the conductor); a geometry outside the stated validity range
//! (e.g. a wire shorter than 10 radii, W/h outside 0.05–20, a plate gap not small against
//! √A) still returns the formula's value. The caller checks the range where it matters.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use super::capacitor::{check_eps_r, EPSILON_0};
use super::{check_positive, finite};
use crate::losses::magnetics::MU_0;
use crate::{Error, Result};

/// Speed of light in vacuum c0 in m/s (exact, SI definition).
pub const SPEED_OF_LIGHT: f64 = 299_792_458.0;

/// Current distribution in a conductor (module documentation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CurrentDistribution {
    /// Low frequency: uniform current, internal inductance included.
    #[default]
    Uniform,
    /// High frequency: surface current (skin depth ≪ radius), no internal inductance.
    Surface,
}

/// Partial self-inductance in H of a straight round wire of length `length` in m
/// (finite, > 0) and radius `radius` in m (finite, > 0) by the GMD method (module documentation);
/// valid for length ≥ 10·radius.
///
/// # Errors
///
/// [`Error::InvalidParameter`] for inputs outside the ranges; [`Error::NonFinite`] on
/// overflow.
pub fn round_wire_inductance(
    length: f64,
    radius: f64,
    current: CurrentDistribution,
) -> Result<f64> {
    check_positive("wire length (m)", length)?;
    check_positive("wire radius (m)", radius)?;
    let g = match current {
        CurrentDistribution::Uniform => radius * (-0.25_f64).exp(),
        CurrentDistribution::Surface => radius,
    };
    let x = g / length;
    finite(
        "round wire inductance (H)",
        MU_0 * length / (2.0 * PI) * ((1.0 / x).asinh() - (1.0 + x * x).sqrt() + x),
    )
}

/// Loop inductance in H of two parallel round wires (go and return) of length `length` in m
/// (finite, > 0), radius `radius` in m (finite, > 0) and centre-to-centre spacing `spacing`
/// in m (finite, > 2·radius) (module documentation); valid for length ≫ spacing.
///
/// # Errors
///
/// [`Error::InvalidParameter`] for inputs outside the ranges; [`Error::NonFinite`] on
/// overflow.
pub fn wire_pair_inductance(
    length: f64,
    radius: f64,
    spacing: f64,
    current: CurrentDistribution,
) -> Result<f64> {
    check_positive("wire pair length (m)", length)?;
    check_positive("wire radius (m)", radius)?;
    check_positive("wire spacing (m)", spacing)?;
    if spacing <= 2.0 * radius {
        return Err(Error::InvalidParameter(format!(
            "wire spacing {spacing} m must be > 2·radius = {} m (the wires overlap)",
            2.0 * radius
        )));
    }
    let per_m = match current {
        CurrentDistribution::Uniform => MU_0 / PI * ((spacing / radius).ln() + 0.25),
        CurrentDistribution::Surface => MU_0 / PI * (spacing / (2.0 * radius)).acosh(),
    };
    finite("wire pair inductance (H)", per_m * length)
}

/// Inductance in H of a coaxial line of length `length` in m (finite, > 0), inner conductor
/// radius `r_inner` in m (finite, > 0) and shield inner radius `r_outer` in m
/// (finite, > r_inner) (module documentation).
///
/// # Errors
///
/// [`Error::InvalidParameter`] for inputs outside the ranges; [`Error::NonFinite`] on
/// overflow.
pub fn coax_inductance(
    length: f64,
    r_inner: f64,
    r_outer: f64,
    current: CurrentDistribution,
) -> Result<f64> {
    let ln = coax_ln(length, r_inner, r_outer)?;
    let internal = match current {
        CurrentDistribution::Uniform => MU_0 / (8.0 * PI),
        CurrentDistribution::Surface => 0.0,
    };
    finite(
        "coax inductance (H)",
        (MU_0 / (2.0 * PI) * ln + internal) * length,
    )
}

/// Capacitance `2π·ε0·ε_r·length/ln(b/a)` in F of a coaxial line of length `length` in m
/// (finite, > 0), inner radius `r_inner` = a in m (finite, > 0), shield inner radius
/// `r_outer` = b in m (finite, > a) and dielectric `eps_r` (finite, ≥ 1).
///
/// # Errors
///
/// [`Error::InvalidParameter`] for inputs outside the ranges; [`Error::NonFinite`] on
/// overflow.
pub fn coax_capacitance(length: f64, r_inner: f64, r_outer: f64, eps_r: f64) -> Result<f64> {
    check_eps_r(eps_r)?;
    let ln = coax_ln(length, r_inner, r_outer)?;
    finite(
        "coax capacitance (F)",
        2.0 * PI * EPSILON_0 * eps_r / ln * length,
    )
}

fn coax_ln(length: f64, r_inner: f64, r_outer: f64) -> Result<f64> {
    check_positive("coax length (m)", length)?;
    check_positive("coax inner radius (m)", r_inner)?;
    check_positive("coax outer radius (m)", r_outer)?;
    if r_outer <= r_inner {
        return Err(Error::InvalidParameter(format!(
            "coax outer radius {r_outer} m must be > inner radius {r_inner} m"
        )));
    }
    Ok((r_outer / r_inner).ln())
}

/// Cross-section of a PCB trace above a ground plane (microstrip, module documentation).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Microstrip {
    /// Trace width W in m. Range: finite, > 0 (fits valid for 0.05 ≤ W/h ≤ 20).
    pub width: f64,
    /// Substrate thickness h between trace and plane in m. Range: finite, > 0.
    pub height: f64,
    /// Relative permittivity ε_r of the substrate (dimensionless). Range: finite, ≥ 1.
    pub eps_r: f64,
}

impl Microstrip {
    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        check_positive("trace width (m)", self.width)?;
        check_positive("substrate thickness (m)", self.height)?;
        check_eps_r(self.eps_r)
    }

    /// Effective permittivity ε_e (dimensionless), Pozar eq. (3.195).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid cross-section.
    pub fn eps_eff(&self) -> Result<f64> {
        self.validate()?;
        let e = self.eps_r;
        Ok(0.5 * (e + 1.0) + 0.5 * (e - 1.0) / (1.0 + 12.0 * self.height / self.width).sqrt())
    }

    /// Characteristic impedance Z_0 in Ω, Pozar eq. (3.196).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid cross-section; [`Error::NonFinite`] on
    /// overflow.
    pub fn z0(&self) -> Result<f64> {
        let sqrt_e = self.eps_eff()?.sqrt();
        let u = self.width / self.height;
        let z = if u <= 1.0 {
            60.0 / sqrt_e * (8.0 / u + u / 4.0).ln()
        } else {
            120.0 * PI / (sqrt_e * (u + 1.393 + 0.667 * (u + 1.444).ln()))
        };
        finite("microstrip impedance (Ω)", z)
    }

    /// Inductance per unit length `L' = Z_0·√ε_e/c0` in H/m.
    ///
    /// # Errors
    ///
    /// As [`Self::z0`].
    pub fn inductance_per_length(&self) -> Result<f64> {
        let z = self.z0()?;
        finite(
            "microstrip inductance per length (H/m)",
            z * self.eps_eff()?.sqrt() / SPEED_OF_LIGHT,
        )
    }

    /// Capacitance per unit length `C' = √ε_e/(Z_0·c0)` in F/m.
    ///
    /// # Errors
    ///
    /// As [`Self::z0`].
    pub fn capacitance_per_length(&self) -> Result<f64> {
        let z = self.z0()?;
        finite(
            "microstrip capacitance per length (F/m)",
            self.eps_eff()?.sqrt() / (z * SPEED_OF_LIGHT),
        )
    }

    /// Inductance in H of a trace of length `length` in m (finite, > 0).
    ///
    /// # Errors
    ///
    /// As [`Self::z0`], and for an invalid length.
    pub fn inductance(&self, length: f64) -> Result<f64> {
        check_positive("trace length (m)", length)?;
        finite(
            "microstrip inductance (H)",
            self.inductance_per_length()? * length,
        )
    }

    /// Capacitance to the plane in F of a trace of length `length` in m (finite, > 0).
    ///
    /// # Errors
    ///
    /// As [`Self::z0`], and for an invalid length.
    pub fn capacitance(&self, length: f64) -> Result<f64> {
        check_positive("trace length (m)", length)?;
        finite(
            "microstrip capacitance (F)",
            self.capacitance_per_length()? * length,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_geometry_is_an_error() {
        use CurrentDistribution::*;
        assert!(round_wire_inductance(0.0, 1e-3, Uniform).is_err());
        assert!(wire_pair_inductance(1.0, 1e-3, 2e-3, Surface).is_err());
        assert!(coax_inductance(1.0, 2e-3, 1e-3, Uniform).is_err());
        assert!(coax_capacitance(1.0, 1e-3, 2e-3, 0.9).is_err());
        let m = Microstrip {
            width: 1e-3,
            height: 0.0,
            eps_r: 4.0,
        };
        assert!(m.z0().is_err());
        assert!(Microstrip { height: 1e-3, ..m }.inductance(-1.0).is_err());
    }

    #[test]
    fn constants_are_consistent() {
        // ε0·μ0·c0² = 1 within the CODATA 2018 rounding of both constants.
        let x = EPSILON_0 * MU_0 * SPEED_OF_LIGHT * SPEED_OF_LIGHT;
        assert!((x - 1.0).abs() < 1e-10, "{x}");
    }
}
