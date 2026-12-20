//! Inductance of a winding on a core with an air gap (jouleon-core #4, parts 1 and 2).
//!
//! # Reluctance model
//!
//! The model of the magnetics designer ([`crate::losses::magnetics_design`], module
//! documentation "Reluctance model"; Erickson & Maksimović, *Fundamentals of Power
//! Electronics*, 3rd ed., chapter "Basic Magnetics Theory", magnetic circuits), without the
//! winding, material losses and thermal model that the designer needs:
//!
//! ```text
//! R_core = (l_e − l_g) / (μ0 · μ_r · A_e)        (gap cut out of the core path)
//! R_gap  = l_g / (μ0 · F · A_e)                  (F: fringing factor, 1 when switched off)
//! L      = N² / (R_core + R_gap),   A_L = 1 / (R_core + R_gap)
//! ```
//!
//! F is McLyman's fringing factor ([`crate::losses::fringing_factor`], *Transformer and
//! Inductor Design Handbook*, 3rd ed., chapter 8) with the window length G of the gapped leg;
//! leave it off for a toroid (see there). The issue's form `R_core = l_e/(μ0·μ_r·A_e)` counts
//! the gap length twice; the difference l_g/(μ0·μ_r·A_e) is below 1/μ_r of R_gap.
//!
//! Inverse problems: the turns for a target L are `N = √(L·R)` (rounded up, so the integer
//! winding reaches at least the target), the gap for a target L with given turns solves
//! `R_core(l_g) + R_gap(l_g) = N²/L`; without fringing this is linear in l_g,
//! `l_g = (N²/L − l_e/(μ0·μ_r·A_e)) · μ0·A_e / (1 − 1/μ_r)`. With fringing,
//! dR/dl_g = [(1 + l_g/√A_e)/F² − 1/μ_r]/(μ0·A_e): l_g/F(l_g) rises, the core path shrinks.
//! R rises with l_g while (1 + l_g/√A_e)/F² > 1/μ_r, which holds for ferrite and powder cores
//! at practical gaps; bisection then finds the root. For a low μ_r with a very long window
//! (large F) L(l_g) can stop falling; the bisection still ends, and when L at the largest gap
//! is above the target it returns an error, but in that corner the reluctance model with
//! McLyman's F is outside its range anyway.
//!
//! # Inductance factor
//!
//! `L = A_L · N²` (A_L in H, the catalogue value of a gapped or ungapped core, e.g. IEC
//! 60205 / IEC 62317 core data); inverse `N = √(L/A_L)`.
//!
//! # Current dependence
//!
//! With a permeability roll-off μ_Δ(H) = μ_r·ratio(|H|) ([`crate::losses::PermeabilityBias`])
//! the core field at the current i follows from Ampère's law with the gap,
//! `N·i = H·(l_e − l_g) + B(H)·l_g/(μ0·F)`, as in the designer. The incremental inductance is
//! `L_Δ = N·A_e·dB/di = N²·A_e·μ_Δ / ((l_e − l_g) + l_g·μ_Δ/(μ0·F))` and the secant (large
//! signal) inductance `L_sec = N·A_e·B(i)/i`.
//!
//! # Transformer
//!
//! The magnetizing inductance seen from the primary is the same model with the primary turns
//! ([`magnetizing_inductance`]; [`crate::losses::TransformerDesign`] uses it). The leakage
//! inductance stays with the designer ([`crate::losses::TransformerDesignResult::l_leak`]),
//! as it needs the winding build.

use serde::{Deserialize, Serialize};

use super::{check_non_negative, check_positive, finite};
use crate::losses::magnetics::MU_0;
use crate::losses::magnetics_design::core_field_strength;
use crate::losses::{fringing_factor, AirGap, CoreGeometry, PermeabilityBias};
use crate::{Error, Result};

/// Magnetic path of a core with an air gap (effective parameters after IEC 60205).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MagneticPath {
    /// Effective cross-section A_e in m². Range: finite, > 0.
    pub a_e: f64,
    /// Effective magnetic path length l_e in m. Range: finite, > 0.
    pub l_e: f64,
    /// Initial relative permeability μ_r of the core material (dimensionless). Range:
    /// finite, > 0.
    pub mu_r: f64,
    /// Total air gap l_g in m along the path (e.g. 2× the spacer of an E core with a spacer
    /// in all legs). Range: finite, ≥ 0 and < l_e.
    #[serde(default)]
    pub l_g: f64,
    /// Window length G in m of the gapped leg for McLyman's fringing factor
    /// ([`crate::losses::fringing_factor`]); `None`: no fringing (F = 1, e.g. a toroid).
    /// Range: finite, > 0, and l_g ≤ 2·G.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fringing_window: Option<f64>,
}

/// Turns for a target inductance.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TurnsForInductance {
    /// Real number of turns that gives the target exactly (dimensionless).
    pub exact: f64,
    /// Integer turns: `exact` rounded up (≥ 1).
    pub turns: u32,
    /// Inductance in H with the integer `turns` (≥ the target).
    pub inductance: f64,
}

/// Inductance of a core with permeability roll-off at a winding current (module
/// documentation, "Current dependence").
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BiasedInductance {
    /// Incremental (small-signal) inductance N·A_e·dB/di in H at the current.
    pub l_incremental: f64,
    /// Secant inductance N·A_e·B/i in H (the incremental one at i = 0).
    pub l_secant: f64,
    /// Core field strength in A/m (signed like the current).
    pub h: f64,
    /// Core flux density in T (signed like the current).
    pub b: f64,
    /// μ_Δ/μ_r at the current (dimensionless, in (0, 1]).
    pub mu_ratio: f64,
}

impl MagneticPath {
    /// Path of a designer core: A_e and l_e of `core`, the material's μ_r and the gap; the
    /// fringing window is `core.h_w` when `gap.fringing` is set (as in
    /// [`crate::losses::MagneticDesign::reluctance`]).
    pub fn from_core(core: &CoreGeometry, mu_r: f64, gap: &AirGap) -> Self {
        Self {
            a_e: core.a_e,
            l_e: core.l_e,
            mu_r,
            l_g: gap.l_g,
            fringing_window: gap.fringing.then_some(core.h_w),
        }
    }

    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        check_positive("core a_e (m²)", self.a_e)?;
        check_positive("core l_e (m)", self.l_e)?;
        check_positive("core mu_r", self.mu_r)?;
        check_non_negative("air gap l_g (m)", self.l_g)?;
        if self.l_g >= self.l_e {
            return Err(Error::InvalidParameter(format!(
                "air gap l_g = {} m must be < l_e = {} m",
                self.l_g, self.l_e
            )));
        }
        if let Some(g) = self.fringing_window {
            check_positive("fringing window length G (m)", g)?;
        }
        Ok(())
    }

    /// Fringing factor F (dimensionless): McLyman's F for a gap with a fringing window, else 1.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid path or l_g > 2·G.
    pub fn fringing_factor(&self) -> Result<f64> {
        self.validate()?;
        match self.fringing_window {
            Some(g) if self.l_g > 0.0 => fringing_factor(self.l_g, self.a_e, g),
            _ => Ok(1.0),
        }
    }

    /// Total reluctance R_core + R_gap in 1/H (module documentation).
    ///
    /// # Errors
    ///
    /// As [`Self::fringing_factor`]; [`Error::NonFinite`] on overflow.
    pub fn reluctance(&self) -> Result<f64> {
        let f = self.fringing_factor()?;
        let r_core = (self.l_e - self.l_g) / (MU_0 * self.mu_r * self.a_e);
        let r_gap = self.l_g / (MU_0 * f * self.a_e);
        finite("reluctance (1/H)", r_core + r_gap)
    }

    /// Inductance factor A_L = 1/(R_core + R_gap) in H (per turn squared).
    ///
    /// # Errors
    ///
    /// As [`Self::reluctance`].
    pub fn inductance_factor(&self) -> Result<f64> {
        finite("inductance factor A_L (H)", 1.0 / self.reluctance()?)
    }

    /// Inductance N²/(R_core + R_gap) in H of `turns` turns (≥ 1).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for `turns = 0` or an invalid path; [`Error::NonFinite`]
    /// on overflow.
    pub fn inductance(&self, turns: u32) -> Result<f64> {
        check_turns(turns)?;
        let n2 = f64::from(turns).powi(2);
        finite("inductance (H)", n2 / self.reluctance()?)
    }

    /// Turns for the target inductance `l` in H (finite, > 0): `N = √(L·R)`, rounded up.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid path or target, or more than `u32::MAX`
    /// turns.
    pub fn turns_for_inductance(&self, l: f64) -> Result<TurnsForInductance> {
        check_positive("target inductance (H)", l)?;
        let r = self.reluctance()?;
        turns_for(l * r, |n| self.inductance(n))
    }

    /// Air gap l_g in m that gives the inductance `l` in H (finite, > 0) with `turns` turns
    /// (≥ 1); the other fields of the path are kept (the field `l_g` is ignored). Closed form
    /// without fringing, bisection with fringing (module documentation).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] when the ungapped core already stays below the target
    /// (more turns needed), when μ_r ≤ 1 (a gap does not change the reluctance), or when no
    /// gap below l_e (and 2·G with fringing) reaches the target.
    pub fn gap_for_inductance(&self, turns: u32, l: f64) -> Result<f64> {
        check_turns(turns)?;
        check_positive("target inductance (H)", l)?;
        let path = Self { l_g: 0.0, ..*self };
        let l_0 = path.inductance(turns)?;
        if l_0 < l {
            return Err(Error::InvalidParameter(format!(
                "the ungapped core gives only L = {l_0} H < target {l} H with {turns} turns: \
                 more turns are needed"
            )));
        }
        if l_0 == l {
            return Ok(0.0);
        }
        if self.mu_r <= 1.0 {
            return Err(Error::InvalidParameter(format!(
                "mu_r = {} ≤ 1: an air gap does not lower the inductance",
                self.mu_r
            )));
        }
        let n2 = f64::from(turns).powi(2);
        let too_large = |l_max: f64| {
            Error::InvalidParameter(format!(
                "no air gap below {l_max} m lowers L to {l} H with {turns} turns: fewer turns \
                 are needed"
            ))
        };
        let Some(window) = self.fringing_window else {
            let r_0 = self.l_e / (MU_0 * self.mu_r * self.a_e);
            let l_g = (n2 / l - r_0) * MU_0 * self.a_e / (1.0 - 1.0 / self.mu_r);
            let l_g = finite("air gap (m)", l_g)?;
            if l_g >= self.l_e {
                return Err(too_large(self.l_e));
            }
            return Ok(l_g);
        };
        let l_max = self.l_e.min(2.0 * window) * (1.0 - 1e-9);
        let at = |l_g: f64| Self { l_g, ..*self }.inductance(turns);
        if at(l_max)? > l {
            return Err(too_large(l_max));
        }
        let (mut lo, mut hi) = (0.0, l_max);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                break;
            }
            if at(mid)? > l {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(0.5 * (lo + hi))
    }

    /// Inductance of `turns` turns (≥ 1) at the winding current `i` in A (finite) with the
    /// permeability roll-off `bias` (module documentation, "Current dependence").
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid path, bias or current; [`Error::NonFinite`]
    /// on overflow.
    pub fn inductance_at_current(
        &self,
        turns: u32,
        bias: &PermeabilityBias,
        i: f64,
    ) -> Result<BiasedInductance> {
        check_turns(turns)?;
        bias.validate()?;
        if !i.is_finite() {
            return Err(Error::InvalidParameter(format!(
                "winding current must be finite, got {i} A"
            )));
        }
        let f = self.fringing_factor()?;
        let n = f64::from(turns);
        let l_core = self.l_e - self.l_g;
        let gap = self.l_g / (MU_0 * f);
        let h = core_field_strength(bias, self.mu_r, l_core, gap, n * i.abs()) * i.signum();
        let b = bias.b(self.mu_r, h);
        let ratio = bias.ratio(h);
        let mu = MU_0 * self.mu_r * ratio;
        let l_inc = n * n * self.a_e * mu / (l_core + self.l_g * mu / (MU_0 * f));
        let l_sec = if i == 0.0 {
            l_inc
        } else {
            n * self.a_e * b / i
        };
        Ok(BiasedInductance {
            l_incremental: finite("incremental inductance (H)", l_inc)?,
            l_secant: finite("secant inductance (H)", l_sec)?,
            h: finite("core field strength (A/m)", h)?,
            b: finite("flux density (T)", b)?,
            mu_ratio: ratio,
        })
    }
}

/// Magnetizing inductance in H of a transformer seen from the primary with `n_primary` turns
/// (≥ 1) on the core `path`: [`MagneticPath::inductance`] (module documentation,
/// "Transformer").
///
/// # Errors
///
/// As [`MagneticPath::inductance`].
pub fn magnetizing_inductance(path: &MagneticPath, n_primary: u32) -> Result<f64> {
    path.inductance(n_primary)
}

/// Inductance `L = A_L·N²` in H from the inductance factor `a_l` in H (finite, > 0) and
/// `turns` (≥ 1).
///
/// # Errors
///
/// [`Error::InvalidParameter`] for inputs outside the ranges; [`Error::NonFinite`] on
/// overflow.
pub fn inductance_from_al(a_l: f64, turns: u32) -> Result<f64> {
    check_positive("inductance factor A_L (H)", a_l)?;
    check_turns(turns)?;
    finite("inductance (H)", a_l * f64::from(turns).powi(2))
}

/// Turns for the inductance `l` in H (finite, > 0) on a core with the inductance factor
/// `a_l` in H (finite, > 0): `N = √(L/A_L)`, rounded up.
///
/// # Errors
///
/// [`Error::InvalidParameter`] for inputs outside the ranges or more than `u32::MAX` turns.
pub fn turns_from_al(a_l: f64, l: f64) -> Result<TurnsForInductance> {
    check_positive("inductance factor A_L (H)", a_l)?;
    check_positive("target inductance (H)", l)?;
    turns_for(l / a_l, |n| inductance_from_al(a_l, n))
}

/// Turns from N² = `n2`, rounded up past round-off (a product that should be an exact square
/// may come out a few ulp high).
fn turns_for(n2: f64, l_of: impl Fn(u32) -> Result<f64>) -> Result<TurnsForInductance> {
    let exact = finite("turns", n2.sqrt())?;
    let up = (exact * (1.0 - 4.0 * f64::EPSILON)).ceil().max(1.0);
    if up > f64::from(u32::MAX) {
        return Err(Error::InvalidParameter(format!(
            "the target needs {exact} turns, more than {}",
            u32::MAX
        )));
    }
    let turns = up as u32;
    Ok(TurnsForInductance {
        exact,
        turns,
        inductance: l_of(turns)?,
    })
}

fn check_turns(turns: u32) -> Result<()> {
    if turns == 0 {
        Err(Error::InvalidParameter("turns must be ≥ 1".into()))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path(l_g: f64, fringing: Option<f64>) -> MagneticPath {
        MagneticPath {
            a_e: 100e-6,
            l_e: 0.1,
            mu_r: 2000.0,
            l_g,
            fringing_window: fringing,
        }
    }

    #[test]
    fn turns_round_up_and_reach_the_target() {
        let p = path(1e-3, None);
        let t = p.turns_for_inductance(100e-6).unwrap();
        assert!(t.inductance >= 100e-6);
        assert!(f64::from(t.turns) - t.exact < 1.0);
        assert!(p.inductance(t.turns - 1).unwrap() < 100e-6);
        // An exact square: A_L = 1 µH, 100 µH → 10 turns, not 11.
        let t = turns_from_al(1e-6, 100e-6).unwrap();
        assert_eq!(t.turns, 10);
    }

    #[test]
    fn gap_inverse_round_trips_with_and_without_fringing() {
        for fringing in [None, Some(20e-3)] {
            let p = path(0.0, fringing);
            let l_g = p.gap_for_inductance(30, 150e-6).unwrap();
            let l = MagneticPath { l_g, ..p }.inductance(30).unwrap();
            assert!((l - 150e-6).abs() < 1e-9 * 150e-6, "{fringing:?}: {l}");
        }
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let p = path(0.0, None);
        assert!(p.inductance(0).is_err());
        assert!(MagneticPath { l_g: 0.1, ..p }.inductance(10).is_err());
        assert!(MagneticPath { a_e: f64::NAN, ..p }.inductance(10).is_err());
        assert!(MagneticPath { mu_r: 0.0, ..p }.inductance(10).is_err());
        // Target above the ungapped core: more turns needed.
        assert!(p.gap_for_inductance(1, 1.0).is_err());
        // Air core: a gap changes nothing.
        assert!(MagneticPath { mu_r: 1.0, ..p }
            .gap_for_inductance(10, 1e-9)
            .is_err());
        assert!(inductance_from_al(-1e-6, 10).is_err());
        assert!(turns_from_al(1e-6, 0.0).is_err());
        let bias = PermeabilityBias::Rolloff {
            h_half: 1e3,
            exponent: 2.0,
        };
        assert!(p.inductance_at_current(10, &bias, f64::INFINITY).is_err());
    }
}
