//! Resonant tanks from design targets (jouleon-core #4, part 3, resonant converters).
//!
//! A series tank L_r–C_r has the resonant frequency and characteristic impedance
//!
//! ```text
//! f_r = 1/(2π·√(L_r·C_r)),   Z_0 = √(L_r/C_r)
//! ⇒  L_r = Z_0/(2π·f_r),     C_r = 1/(2π·f_r·Z_0)
//! ```
//!
//! and the quality factor Q = Z_0/R_ac with the first-harmonic AC resistance of the rectifier
//! and its load referred to the primary, R_ac = 8·n²·R/π² with R = V_out/I_out (Steigerwald,
//! "A comparison of half-bridge resonant converter topologies", IEEE TPEL 3(2), 1988; Hillers,
//! Christen, Biela, EPE-PEMC 2012, eq. 2 and the definitions Q = Z_0/R_ac, h = L_p/L_s, the
//! same as in [`crate::topology::resonant`]). The magnetizing (parallel) inductance follows
//! from the inductance ratio h: L_m = h·L_r.
//!
//! The tanks map to the operating points: [`LlcTank`] is the CLL tank of
//! [`crate::topology::BidirectionalCllOperatingPoint`] (c_s = C_r, l_s = L_r, l_p = L_m), and
//! [`CllcTank`] the symmetric tank of [`crate::topology::CllcOperatingPoint`], whose secondary
//! tank is the primary one referred through n = N_p/N_s (L_r2 = L_r1/n², C_r2 = n²·C_r1, so
//! both resonate at f_r and n²·Z_0,2 = Z_0,1).

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use super::{check_positive, finite};
use crate::Result;

/// Series resonant tank (module documentation).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SeriesTank {
    /// Resonant inductance L_r in H.
    pub l_r: f64,
    /// Resonant capacitance C_r in F.
    pub c_r: f64,
}

impl SeriesTank {
    /// Tank with the resonant frequency `f_r` in Hz and the characteristic impedance `z_0` in
    /// Ω (both finite, > 0): L_r = Z_0/(2π·f_r), C_r = 1/(2π·f_r·Z_0).
    ///
    /// # Errors
    ///
    /// [`crate::Error::InvalidParameter`] for inputs outside the ranges;
    /// [`crate::Error::NonFinite`] on overflow.
    pub fn from_impedance(f_r: f64, z_0: f64) -> Result<Self> {
        check_positive("resonant frequency f_r (Hz)", f_r)?;
        check_positive("characteristic impedance Z_0 (Ω)", z_0)?;
        let w = 2.0 * PI * f_r;
        Ok(Self {
            l_r: finite("resonant inductance (H)", z_0 / w)?,
            c_r: finite("resonant capacitance (F)", 1.0 / (w * z_0))?,
        })
    }

    /// Tank with the resonant frequency `f_r` in Hz and the quality factor `q`
    /// (dimensionless) at the AC resistance `r_ac` in Ω (all finite, > 0): Z_0 = Q·R_ac.
    ///
    /// # Errors
    ///
    /// As [`Self::from_impedance`].
    pub fn from_quality_factor(f_r: f64, q: f64, r_ac: f64) -> Result<Self> {
        check_positive("quality factor Q", q)?;
        check_positive("AC resistance R_ac (Ω)", r_ac)?;
        Self::from_impedance(f_r, finite("characteristic impedance (Ω)", q * r_ac)?)
    }

    /// Resonant frequency 1/(2π·√(L_r·C_r)) in Hz.
    pub fn f_r(&self) -> f64 {
        1.0 / (2.0 * PI * (self.l_r * self.c_r).sqrt())
    }

    /// Characteristic impedance √(L_r/C_r) in Ω.
    pub fn z_0(&self) -> f64 {
        (self.l_r / self.c_r).sqrt()
    }
}

/// LLC (CLL) tank: series L_r–C_r and magnetizing inductance L_m.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LlcTank {
    /// Resonant inductance L_r in H (CLL: l_s).
    pub l_r: f64,
    /// Resonant capacitance C_r in F (CLL: c_s).
    pub c_r: f64,
    /// Magnetizing inductance L_m = h·L_r in H (CLL: l_p).
    pub l_m: f64,
}

impl LlcTank {
    /// Tank from the series tank `tank` and the inductance ratio `h` = L_m/L_r
    /// (dimensionless, finite, > 0).
    ///
    /// # Errors
    ///
    /// [`crate::Error::InvalidParameter`] for an invalid ratio; [`crate::Error::NonFinite`]
    /// on overflow.
    pub fn new(tank: SeriesTank, h: f64) -> Result<Self> {
        check_positive("inductance ratio h = L_m/L_r", h)?;
        Ok(Self {
            l_r: tank.l_r,
            c_r: tank.c_r,
            l_m: finite("magnetizing inductance (H)", h * tank.l_r)?,
        })
    }
}

/// Symmetric CLLC tank: primary L_r1–C_r1, magnetizing L_m, secondary L_r2–C_r2 on the
/// secondary side (module documentation).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CllcTank {
    /// Primary resonant inductance L_r1 in H.
    pub l_r1: f64,
    /// Primary resonant capacitance C_r1 in F.
    pub c_r1: f64,
    /// Secondary resonant inductance L_r2 = L_r1/n² in H.
    pub l_r2: f64,
    /// Secondary resonant capacitance C_r2 = n²·C_r1 in F.
    pub c_r2: f64,
    /// Magnetizing inductance L_m = h·L_r1 in H, referred to the primary.
    pub l_m: f64,
}

impl CllcTank {
    /// Symmetric tank from the primary series tank `primary`, the inductance ratio `h` =
    /// L_m/L_r1 and the turns ratio `n` = N_p/N_s (both dimensionless, finite, > 0).
    ///
    /// # Errors
    ///
    /// [`crate::Error::InvalidParameter`] for invalid ratios; [`crate::Error::NonFinite`] on
    /// overflow.
    pub fn symmetric(primary: SeriesTank, h: f64, n: f64) -> Result<Self> {
        check_positive("turns ratio n", n)?;
        let llc = LlcTank::new(primary, h)?;
        Ok(Self {
            l_r1: llc.l_r,
            c_r1: llc.c_r,
            l_r2: finite("secondary resonant inductance (H)", llc.l_r / (n * n))?,
            c_r2: finite("secondary resonant capacitance (F)", llc.c_r * n * n)?,
            l_m: llc.l_m,
        })
    }
}

/// First-harmonic AC resistance `R_ac = 8·n²·R/π²` in Ω referred to the primary, with
/// R = `v_out`/`i_out` the DC load (V and A, finite, > 0) and the turns ratio `n` = N_p/N_s
/// (finite, > 0) (module documentation).
///
/// # Errors
///
/// [`crate::Error::InvalidParameter`] for inputs outside the ranges;
/// [`crate::Error::NonFinite`] on overflow.
pub fn fha_ac_resistance(n: f64, v_out: f64, i_out: f64) -> Result<f64> {
    check_positive("turns ratio n", n)?;
    check_positive("output voltage (V)", v_out)?;
    check_positive("output current (A)", i_out)?;
    finite(
        "AC resistance (Ω)",
        8.0 * n * n * (v_out / i_out) / (PI * PI),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_targets_are_errors() {
        assert!(SeriesTank::from_impedance(0.0, 100.0).is_err());
        assert!(SeriesTank::from_impedance(1e5, f64::NAN).is_err());
        assert!(SeriesTank::from_quality_factor(1e5, -1.0, 10.0).is_err());
        let t = SeriesTank::from_impedance(1e5, 100.0).unwrap();
        assert!(LlcTank::new(t, 0.0).is_err());
        assert!(CllcTank::symmetric(t, 5.0, 0.0).is_err());
        assert!(fha_ac_resistance(1.0, 48.0, 0.0).is_err());
    }
}
