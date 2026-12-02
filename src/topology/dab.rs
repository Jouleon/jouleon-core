//! Dual active bridge (two full bridges, series inductance, transformer; single phase
//! shift), simulation mode 1.
//!
//! **Stub** (V23-INT-01): the operating point below is the project-file contract (format
//! v11, `jouleon_io::Study`); the loss model follows in V23-CORE-03 (#235), which may
//! refine the fields.
//!
//! Circuit: primary full bridge on V_in, series inductance, transformer N_p:N_s, secondary
//! full bridge on V_out.

use serde::{Deserialize, Serialize};

use crate::losses::Losses;
use crate::{Error, Result};

/// Operating point of the dual active bridge (SI units, angles in rad).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DabOperatingPoint {
    /// Input DC voltage in V (finite, > 0).
    pub v_in: f64,
    /// Secondary DC voltage V_2 in V (finite, > 0).
    pub v_out: f64,
    /// Transformer turns ratio N_p/N_s, primary over secondary turns (dimensionless,
    /// finite, > 0).
    pub n: f64,
    /// Series inductance (leakage plus external) referred to the primary in H
    /// (finite, > 0).
    pub l_s: f64,
    /// Phase shift φ of the secondary bridge behind the primary bridge in rad (finite,
    /// −π/2 ≤ φ ≤ π/2); φ > 0 transfers power from the primary to the secondary side,
    /// φ < 0 back.
    pub phase_shift: f64,
    /// Switching frequency in Hz (finite, > 0).
    pub f_sw: f64,
}

/// Mode-1 semiconductor losses of the dual active bridge at `op`: one [`Losses`] (W) per
/// switch position, in the order of the study's part roles (`jouleon_io` template
/// registry).
///
/// # Errors
///
/// Always [`Error::Unsupported`] until V23-CORE-03 implements the model.
pub fn dab_losses(_op: &DabOperatingPoint) -> Result<Vec<Losses>> {
    Err(Error::Unsupported(
        "mode-1 losses of the dual active bridge (V23-CORE-03)".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op() -> DabOperatingPoint {
        DabOperatingPoint {
            v_in: 1.0,
            v_out: 2.0,
            n: 3.0,
            l_s: 4.0,
            phase_shift: 5.0,
            f_sw: 6.0,
        }
    }

    #[test]
    fn stub_is_unsupported() {
        assert!(matches!(dab_losses(&op()), Err(Error::Unsupported(_))));
        let t = crate::circuit::templates::DabTemplate::from_operating_point(&op(), Vec::new());
        assert!(matches!(t, Err(Error::Unsupported(_))));
    }
}
