//! Bidirectional CLL resonant converter (LLC tank C_s–L_s in series, L_p as magnetizing
//! inductance; A. Hillers, D. Christen, J. Biela, "Design of a Highly Efficient
//! Bidirectional Isolated LLC Resonant Converter", EPE-PEMC 2012, DOI
//! 10.1109/EPEPEMC.2012.6397282), simulation mode 1.
//!
//! **Stub** (V23-INT-01): the operating point below is the project-file contract (format
//! v11, `jouleon_io::Study`); the loss model follows in V23-CORE-06 (#238), which may
//! refine the fields.
//!
//! Circuit: primary full bridge, C_s–L_s, transformer with L_p, secondary full bridge
//! (synchronous rectification).

use serde::{Deserialize, Serialize};

use super::cllc::PowerDirection;
use crate::losses::Losses;
use crate::{Error, Result};

/// Operating point of the bidirectional CLL resonant converter (SI units, angles in rad).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BidirectionalCllOperatingPoint {
    /// Input DC voltage in V (finite, > 0).
    pub v_in: f64,
    /// Secondary (battery) DC voltage in V (finite, > 0).
    pub v_out: f64,
    /// Transformer turns ratio N_p/N_s, primary over secondary turns (dimensionless,
    /// finite, > 0).
    pub n: f64,
    /// Series resonant capacitance C_s in F, primary side (finite, > 0).
    pub c_s: f64,
    /// Series resonant inductance L_s in H, primary side (finite, > 0).
    pub l_s: f64,
    /// Parallel (magnetizing) inductance L_p referred to the primary in H
    /// (finite, > 0).
    pub l_p: f64,
    /// Switching frequency in Hz (finite, > 0); with both DC sides fixed it sets the
    /// transferred power (frequency control).
    pub f_sw: f64,
    /// Power flow direction (default forward, V_dc → V_bat; omitted in the project file
    /// then).
    #[serde(default, skip_serializing_if = "PowerDirection::is_forward")]
    pub direction: PowerDirection,
}

/// Mode-1 semiconductor losses of the bidirectional CLL resonant converter at `op`: one
/// [`Losses`] (W) per switch position, in the order of the study's part roles (`jouleon_io`
/// template registry).
///
/// # Errors
///
/// Always [`Error::Unsupported`] until V23-CORE-06 implements the model.
pub fn bidirectional_cll_losses(_op: &BidirectionalCllOperatingPoint) -> Result<Vec<Losses>> {
    Err(Error::Unsupported(
        "mode-1 losses of the bidirectional CLL resonant converter (V23-CORE-06)".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op() -> BidirectionalCllOperatingPoint {
        BidirectionalCllOperatingPoint {
            v_in: 1.0,
            v_out: 2.0,
            n: 3.0,
            c_s: 4.0,
            l_s: 5.0,
            l_p: 6.0,
            f_sw: 7.0,
            direction: PowerDirection::Forward,
        }
    }

    #[test]
    fn stub_is_unsupported() {
        assert!(matches!(
            bidirectional_cll_losses(&op()),
            Err(Error::Unsupported(_))
        ));
        let t = crate::circuit::templates::BidirectionalCllTemplate::from_operating_point(
            &op(),
            Vec::new(),
        );
        assert!(matches!(t, Err(Error::Unsupported(_))));
    }
}
