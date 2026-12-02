//! Flyback converter (coupled inductor, RCD clamp), simulation mode 1.
//!
//! **Stub** (V23-INT-01): the operating point below is the project-file contract (format
//! v11, `jouleon_io::Study`); the loss model follows in V23-CORE-05 (#237), which may
//! refine the fields.
//!
//! Circuit: primary switch, coupled inductor N_p:N_s, output rectifier (diode or
//! synchronous MOSFET), output capacitor.

use serde::{Deserialize, Serialize};

use crate::losses::Losses;
use crate::{Error, Result};

/// Operating point of the flyback converter (SI units, angles in rad).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FlybackOperatingPoint {
    /// Input DC voltage in V (finite, > 0).
    pub v_in: f64,
    /// Output DC voltage in V (finite, > 0).
    pub v_out: f64,
    /// Output (load) DC current in A (finite, ≥ 0).
    pub i_out: f64,
    /// Transformer turns ratio N_p/N_s, primary over secondary turns (dimensionless,
    /// finite, > 0).
    pub n: f64,
    /// Magnetizing inductance referred to the primary in H (finite, > 0); CCM or DCM
    /// follows from it.
    pub l_m: f64,
    /// Leakage inductance referred to the primary in H (finite, ≥ 0); 0: no clamp loss.
    pub l_lk: f64,
    /// Clamp voltage of the RCD clamp in V (finite, > n·v_out); unused for l_lk = 0.
    pub v_clamp: f64,
    /// Switching frequency in Hz (finite, > 0).
    pub f_sw: f64,
}

/// Mode-1 semiconductor losses of the flyback converter at `op`: one [`Losses`] (W) per
/// switch position, in the order of the study's part roles (`jouleon_io` template
/// registry).
///
/// # Errors
///
/// Always [`Error::Unsupported`] until V23-CORE-05 implements the model.
pub fn flyback_losses(_op: &FlybackOperatingPoint) -> Result<Vec<Losses>> {
    Err(Error::Unsupported(
        "mode-1 losses of the flyback converter (V23-CORE-05)".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op() -> FlybackOperatingPoint {
        FlybackOperatingPoint {
            v_in: 1.0,
            v_out: 2.0,
            i_out: 3.0,
            n: 4.0,
            l_m: 5.0,
            l_lk: 6.0,
            v_clamp: 7.0,
            f_sw: 8.0,
        }
    }

    #[test]
    fn stub_is_unsupported() {
        assert!(matches!(flyback_losses(&op()), Err(Error::Unsupported(_))));
        let t = crate::circuit::templates::FlybackTemplate::from_operating_point(&op(), Vec::new());
        assert!(matches!(t, Err(Error::Unsupported(_))));
    }
}
