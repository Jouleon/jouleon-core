//! Push-pull converter (centre-tapped primary and secondary), simulation mode 1.
//!
//! **Stub** (V23-INT-01): the operating point below is the project-file contract (format
//! v11, `jouleon_io::Study`); the loss model follows in V23-CORE-05 (#237), which may
//! refine the fields.
//!
//! Circuit: two primary switches on a centre-tapped primary, centre-tapped secondary with
//! two rectifiers, output LC filter.

use serde::{Deserialize, Serialize};

use crate::losses::Losses;
use crate::{Error, Result};

/// Operating point of the push-pull converter (SI units, angles in rad).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PushPullOperatingPoint {
    /// Input DC voltage in V (finite, > 0).
    pub v_in: f64,
    /// Output DC voltage in V (finite, > 0).
    pub v_out: f64,
    /// Output (load) DC current in A (finite, ≥ 0).
    pub i_out: f64,
    /// Turns ratio N_p/N_s of one primary half winding over one secondary half winding
    /// (dimensionless, finite, > 0).
    pub n: f64,
    /// Peak-to-peak output inductor ripple current in A (finite, ≥ 0).
    pub i_ripple: f64,
    /// Switching frequency in Hz (finite, > 0).
    pub f_sw: f64,
}

/// Mode-1 semiconductor losses of the push-pull converter at `op`: one [`Losses`] (W) per
/// switch position, in the order of the study's part roles (`jouleon_io` template
/// registry).
///
/// # Errors
///
/// Always [`Error::Unsupported`] until V23-CORE-05 implements the model.
pub fn push_pull_losses(_op: &PushPullOperatingPoint) -> Result<Vec<Losses>> {
    Err(Error::Unsupported(
        "mode-1 losses of the push-pull converter (V23-CORE-05)".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op() -> PushPullOperatingPoint {
        PushPullOperatingPoint {
            v_in: 1.0,
            v_out: 2.0,
            i_out: 3.0,
            n: 4.0,
            i_ripple: 5.0,
            f_sw: 6.0,
        }
    }

    #[test]
    fn stub_is_unsupported() {
        assert!(matches!(
            push_pull_losses(&op()),
            Err(Error::Unsupported(_))
        ));
        let t =
            crate::circuit::templates::PushPullTemplate::from_operating_point(&op(), Vec::new());
        assert!(matches!(t, Err(Error::Unsupported(_))));
    }
}
