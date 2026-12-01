//! Thermal models.
//!
//! A Foster network is the usual datasheet form of the transient thermal impedance:
//! `Z_th(t) = Σ R_i · (1 − exp(−t / τ_i))`.
//!
//! - [`cauer`]: Cauer ladder networks, Foster ↔ Cauer conversion and transient Z_th.
//! - [`network`]: steady-state thermal networks on the nodal solver (shared heat sink), with
//!   optional heat capacities for transient solves.
//! - [`transient`]: time-domain integration of Foster chains, Cauer ladders and RC networks
//!   for a piecewise-constant heat input (mission profiles, [`crate::mission`]).

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

pub mod cauer;
pub mod network;
pub mod transient;

pub use cauer::{Cauer, CauerElement};
pub use network::{HeatsinkDevice, SharedHeatsink, SharedHeatsinkTemperatures, ThermalNetwork};
pub use transient::{ThermalScheme, ThermalTransient};

/// One RC element of a Foster network.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FosterElement {
    /// Thermal resistance in K/W.
    pub r: f64,
    /// Time constant in s.
    pub tau: f64,
}

/// A Foster thermal network (e.g. junction to case from a datasheet).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Foster {
    /// RC elements; each needs finite `r ≥ 0` (K/W) and finite `tau > 0` (s).
    pub elements: Vec<FosterElement>,
}

impl Foster {
    /// Creates a Foster network; every element needs finite `r ≥ 0` in K/W and finite
    /// `tau > 0` in s.
    pub fn new(elements: Vec<FosterElement>) -> Result<Self> {
        let foster = Self { elements };
        foster.validate()?;
        Ok(foster)
    }

    /// Checks that every element has finite `r ≥ 0` (K/W) and finite `tau > 0` (s). An
    /// infinite `r` or `tau` has no physical meaning (and makes `Z_th(t)` NaN for `r = ∞`).
    pub fn validate(&self) -> Result<()> {
        for (k, e) in self.elements.iter().enumerate() {
            if !(e.r.is_finite() && e.r >= 0.0 && e.tau.is_finite() && e.tau > 0.0) {
                return Err(Error::InvalidParameter(format!(
                    "Foster element {k}: r = {} K/W must be finite and >= 0, tau = {} s finite and > 0",
                    e.r, e.tau
                )));
            }
        }
        Ok(())
    }

    /// Steady-state thermal resistance R_th = Σ R_i in K/W.
    pub fn r_th(&self) -> f64 {
        self.elements.iter().map(|e| e.r).sum()
    }

    /// Transient thermal impedance Z_th(t) in K/W.
    pub fn z_th(&self, t: f64) -> f64 {
        self.elements
            .iter()
            .map(|e| e.r * (1.0 - (-t / e.tau).exp()))
            .sum()
    }
}

/// A thermal path from junction to ambient: device (junction→case), interface and heatsink.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermalPath {
    /// Junction to case model.
    pub junction_case: Foster,
    /// Case to heatsink (thermal interface material) in K/W.
    pub r_case_sink: f64,
    /// Heatsink to ambient in K/W.
    pub r_sink_ambient: f64,
}

impl ThermalPath {
    /// Total steady-state resistance junction to ambient in K/W.
    pub fn r_th_ja(&self) -> f64 {
        self.junction_case.r_th() + self.r_case_sink + self.r_sink_ambient
    }

    /// Steady-state junction temperature in °C for a loss `p` in W.
    pub fn junction_temperature(&self, p: f64, t_ambient: f64) -> f64 {
        t_ambient + p * self.r_th_ja()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn foster() -> Foster {
        Foster::new(vec![
            FosterElement { r: 0.1, tau: 1e-3 },
            FosterElement { r: 0.3, tau: 1e-1 },
        ])
        .unwrap()
    }

    #[test]
    fn z_th_limits() {
        let f = foster();
        assert_eq!(f.z_th(0.0), 0.0);
        assert!((f.z_th(1e3) - 0.4).abs() < 1e-12);
        assert!((f.r_th() - 0.4).abs() < 1e-12);
    }

    #[test]
    fn z_th_single_time_constant() {
        let f = Foster::new(vec![FosterElement { r: 1.0, tau: 1.0 }]).unwrap();
        assert!((f.z_th(1.0) - (1.0 - (-1.0f64).exp())).abs() < 1e-12);
    }

    #[test]
    fn foster_rejects_non_finite_elements() {
        for e in [
            FosterElement {
                r: f64::INFINITY,
                tau: 1.0,
            },
            FosterElement {
                r: 1.0,
                tau: f64::INFINITY,
            },
            FosterElement {
                r: f64::NAN,
                tau: 1.0,
            },
            FosterElement { r: -1.0, tau: 1.0 },
            FosterElement { r: 1.0, tau: 0.0 },
        ] {
            assert!(Foster::new(vec![e]).is_err(), "{e:?}");
        }
        assert!(Foster::new(vec![FosterElement { r: 0.0, tau: 1.0 }]).is_ok());
    }

    #[test]
    fn junction_temperature() {
        let path = ThermalPath {
            junction_case: foster(),
            r_case_sink: 0.2,
            r_sink_ambient: 0.4,
        };
        assert!((path.junction_temperature(10.0, 25.0) - 35.0).abs() < 1e-12);
    }
}
