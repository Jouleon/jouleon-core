//! Synchronous or asynchronous boost converter (non-isolated step-up), simulation mode 1.
//!
//! **Stub** (V23-INT-01): the operating point below is the project-file contract (format
//! v11, `jouleon_io::Study`); the loss model follows in V23-CORE-02 (#234), which may
//! refine the fields.
//!
//! Circuit: input source V_in, inductor, low-side switch to ground, high-side rectifier
//! (diode or MOSFET) to the output held at V_out.

use serde::{Deserialize, Serialize};

use crate::losses::Losses;
use crate::{Error, Result};

/// Operating point of the boost converter (SI units, angles in rad).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoostOperatingPoint {
    /// Input DC voltage in V (finite, > 0).
    pub v_in: f64,
    /// Output DC voltage in V (finite, > v_in).
    pub v_out: f64,
    /// Output (load) DC current in A (finite, ≥ 0).
    pub i_out: f64,
    /// Peak-to-peak inductor ripple current in A (finite, ≥ 0).
    pub i_ripple: f64,
    /// Switching frequency in Hz (finite, > 0).
    pub f_sw: f64,
}

/// Mode-1 semiconductor losses of the boost converter at `op`: one [`Losses`] (W) per
/// switch position, in the order of the study's part roles (`jouleon_io` template
/// registry).
///
/// # Errors
///
/// Always [`Error::Unsupported`] until V23-CORE-02 implements the model.
pub fn boost_losses(_op: &BoostOperatingPoint) -> Result<Vec<Losses>> {
    Err(Error::Unsupported(
        "mode-1 losses of the boost converter (V23-CORE-02)".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op() -> BoostOperatingPoint {
        BoostOperatingPoint {
            v_in: 1.0,
            v_out: 2.0,
            i_out: 3.0,
            i_ripple: 4.0,
            f_sw: 5.0,
        }
    }

    #[test]
    fn stub_is_unsupported() {
        assert!(matches!(boost_losses(&op()), Err(Error::Unsupported(_))));
        let t = crate::circuit::templates::BoostTemplate::from_operating_point(&op(), Vec::new());
        assert!(matches!(t, Err(Error::Unsupported(_))));
    }
}
