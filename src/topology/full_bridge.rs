//! Isolated phase-shifted full-bridge DC-DC converter (PSFB), simulation mode 1.
//!
//! **Stub** (V23-INT-01): the operating point below is the project-file contract (format
//! v11, `jouleon_io::Study`); the loss model follows in V23-CORE-04 (#236), which may
//! refine the fields.
//!
//! Circuit: primary full bridge with phase-shift modulation, leakage inductance,
//! transformer, rectifier, output LC filter.

use serde::{Deserialize, Serialize};

use crate::losses::Losses;
use crate::{Error, Result};

/// Operating point of the phase-shifted full bridge (SI units, angles in rad).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FullBridgeOperatingPoint {
    /// Input DC voltage in V (finite, > 0).
    pub v_in: f64,
    /// Output DC voltage in V (finite, > 0).
    pub v_out: f64,
    /// Output (load) DC current in A (finite, ≥ 0).
    pub i_out: f64,
    /// Transformer turns ratio N_p/N_s, primary over secondary turns (dimensionless,
    /// finite, > 0).
    pub n: f64,
    /// Leakage (plus resonant) inductance referred to the primary in H (finite, ≥ 0).
    pub l_lk: f64,
    /// Peak-to-peak output inductor ripple current in A (finite, ≥ 0).
    pub i_ripple: f64,
    /// Switching frequency in Hz (finite, > 0).
    pub f_sw: f64,
}

/// Mode-1 semiconductor losses of the phase-shifted full bridge at `op`: one [`Losses`] (W)
/// per switch position, in the order of the study's part roles (`jouleon_io` template
/// registry).
///
/// # Errors
///
/// Always [`Error::Unsupported`] until V23-CORE-04 implements the model.
pub fn full_bridge_losses(_op: &FullBridgeOperatingPoint) -> Result<Vec<Losses>> {
    Err(Error::Unsupported(
        "mode-1 losses of the phase-shifted full bridge (V23-CORE-04)".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op() -> FullBridgeOperatingPoint {
        FullBridgeOperatingPoint {
            v_in: 1.0,
            v_out: 2.0,
            i_out: 3.0,
            n: 4.0,
            l_lk: 5.0,
            i_ripple: 6.0,
            f_sw: 7.0,
        }
    }

    #[test]
    fn stub_is_unsupported() {
        assert!(matches!(
            full_bridge_losses(&op()),
            Err(Error::Unsupported(_))
        ));
        let t =
            crate::circuit::templates::FullBridgeTemplate::from_operating_point(&op(), Vec::new());
        assert!(matches!(t, Err(Error::Unsupported(_))));
    }
}
