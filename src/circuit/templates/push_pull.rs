//! Push-pull converter template (simulation modes 2 and 3).
//!
//! **Stub** (V23-INT-01): the type exists so that `PeriodicTemplate` and the project
//! mapping compile; the circuit follows in V23-CORE-05 (#237).

use serde::{Deserialize, Serialize};

use super::{TemplateCircuit, TemplateDevice};
use crate::topology::PushPullOperatingPoint;
use crate::{Error, Result};

/// Mode-2/3 circuit of the push-pull converter: two primary switches on a centre-tapped
/// primary, centre-tapped secondary with two rectifiers, output LC filter. Not implemented
/// yet (V23-CORE-05): [`Self::validate`] and the build return [`Error::Unsupported`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PushPullTemplate {
    /// Mode-1 operating point the circuit is built for (SI units).
    pub operating_point: PushPullOperatingPoint,
    /// One device per switch position, in the order of the study's part roles.
    pub devices: Vec<TemplateDevice>,
}

impl PushPullTemplate {
    /// The template of the mode-1 operating point `op` with `devices`.
    ///
    /// # Errors
    ///
    /// Those of [`Self::validate`].
    pub fn from_operating_point(
        op: &PushPullOperatingPoint,
        devices: Vec<TemplateDevice>,
    ) -> Result<Self> {
        let t = Self {
            operating_point: *op,
            devices,
        };
        t.validate()?;
        Ok(t)
    }

    /// Checks the template parameters.
    ///
    /// # Errors
    ///
    /// Always [`Error::Unsupported`] until V23-CORE-05 implements the template.
    pub fn validate(&self) -> Result<()> {
        Err(unsupported())
    }

    /// The circuit at junction temperatures `t_j` (°C, one per device).
    pub(super) fn build(&self, _t_j: &[f64]) -> Result<TemplateCircuit> {
        Err(unsupported())
    }
}

fn unsupported() -> Error {
    Error::Unsupported("mode-2/3 template of the push-pull converter (V23-CORE-05)".into())
}
