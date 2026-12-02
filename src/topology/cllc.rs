//! Symmetric bidirectional CLLC resonant converter, simulation mode 1.
//!
//! **Stub** (V23-INT-01): the operating point below is the project-file contract (format
//! v11, `jouleon_io::Study`); the loss model follows in V23-CORE-06 (#238), which may
//! refine the fields.
//!
//! Circuit: primary full bridge, C_r1–L_r1, transformer with L_m, L_r2–C_r2, secondary full
//! bridge.

use serde::{Deserialize, Serialize};

use crate::losses::Losses;
use crate::{Error, Result};

/// Power flow direction of a bidirectional resonant converter. Stub of the type that
/// V23-CORE-06 defines in `topology::resonant` (the file format is the same: `"forward"` is
/// the default and omitted, `"reverse"` is written).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PowerDirection {
    /// From V_1 (`v_in`) to V_2 (`v_out`).
    #[default]
    Forward,
    /// From V_2 to V_1.
    Reverse,
}

impl PowerDirection {
    /// `true` for [`PowerDirection::Forward`] (serde: the field is omitted then).
    pub fn is_forward(&self) -> bool {
        *self == PowerDirection::Forward
    }
}

/// Operating point of the CLLC resonant converter (SI units, angles in rad).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CllcOperatingPoint {
    /// Input DC voltage in V (finite, > 0).
    pub v_in: f64,
    /// Secondary DC voltage in V (finite, > 0).
    pub v_out: f64,
    /// Transformer turns ratio N_p/N_s, primary over secondary turns (dimensionless,
    /// finite, > 0).
    pub n: f64,
    /// Primary resonant inductance L_r1 in H (finite, > 0).
    pub l_r1: f64,
    /// Primary resonant capacitance C_r1 in F (finite, > 0).
    pub c_r1: f64,
    /// Secondary resonant inductance L_r2 in H, on the secondary side (not referred;
    /// finite, > 0).
    pub l_r2: f64,
    /// Secondary resonant capacitance C_r2 in F, on the secondary side (not referred;
    /// finite, > 0).
    pub c_r2: f64,
    /// Magnetizing inductance referred to the primary in H (finite, > 0).
    pub l_m: f64,
    /// Switching frequency in Hz (finite, > 0); with both DC sides fixed it sets the
    /// transferred power (frequency control).
    pub f_sw: f64,
    /// Power flow direction (default forward, V_1 → V_2; omitted in the project file then).
    #[serde(default, skip_serializing_if = "PowerDirection::is_forward")]
    pub direction: PowerDirection,
}

/// Mode-1 semiconductor losses of the CLLC resonant converter at `op`: one [`Losses`] (W)
/// per switch position, in the order of the study's part roles (`jouleon_io` template
/// registry).
///
/// # Errors
///
/// Always [`Error::Unsupported`] until V23-CORE-06 implements the model.
pub fn cllc_losses(_op: &CllcOperatingPoint) -> Result<Vec<Losses>> {
    Err(Error::Unsupported(
        "mode-1 losses of the CLLC resonant converter (V23-CORE-06)".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op() -> CllcOperatingPoint {
        CllcOperatingPoint {
            v_in: 1.0,
            v_out: 2.0,
            n: 3.0,
            l_r1: 4.0,
            c_r1: 5.0,
            l_r2: 6.0,
            c_r2: 7.0,
            l_m: 8.0,
            f_sw: 9.0,
            direction: PowerDirection::Forward,
        }
    }

    #[test]
    fn stub_is_unsupported() {
        assert!(matches!(cllc_losses(&op()), Err(Error::Unsupported(_))));
        let t = crate::circuit::templates::CllcTemplate::from_operating_point(&op(), Vec::new());
        assert!(matches!(t, Err(Error::Unsupported(_))));
    }
}
