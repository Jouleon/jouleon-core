//! Push-pull converter template (simulation modes 2 and 3).
//!
//! **Not available yet.** V23-CORE-05 (#237) implemented the mode-1 model
//! ([`crate::topology::push_pull`]) but not this circuit: with the multi-winding transformer
//! element (leakage on every winding), each primary half winding lies in a loop of off-state
//! elements (its switch and clamp, r_off = 1e9 Ω) while the other half conducts. The
//! switching of the other half excites that stiff loop (time constant L_σ/r_off ≈ 1e-17 s),
//! and the finite-difference monodromy of the shooting method perturbs its current; the
//! trapezoidal engine then fails with `StepTooSmall` (or the snubbed variants with a singular
//! consistent solve). The circuit needs an engine extension (L-stable damping of stiff
//! off-state loops, or states excluded from the perturbation); until then
//! [`PushPullTemplate::validate`] returns [`Error::Unsupported`].

use serde::{Deserialize, Serialize};

use super::{TemplateCircuit, TemplateDevice};
use crate::topology::PushPullOperatingPoint;
use crate::{Error, Result};

/// Mode-2/3 circuit of the push-pull converter: two primary switches on a centre-tapped
/// primary, centre-tapped secondary with two rectifiers, output LC filter. Not available yet
/// (module docs): [`Self::validate`] and the build return [`Error::Unsupported`].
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
    /// Always [`Error::Unsupported`] (module docs).
    pub fn validate(&self) -> Result<()> {
        Err(unsupported())
    }

    /// The circuit at junction temperatures `t_j` (°C, one per device).
    pub(super) fn build(&self, _t_j: &[f64]) -> Result<TemplateCircuit> {
        Err(unsupported())
    }
}

fn unsupported() -> Error {
    Error::Unsupported(
        "push-pull converter in the switching / shooting modes (the transformer circuit needs \
         an engine extension for stiff off-state winding loops); use the analytic mode"
            .into(),
    )
}
