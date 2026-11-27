//! Analytic operating-point loss calculation for converter topologies (simulation mode 1).
//!
//! Each topology lives in its own submodule (e.g. [`buck`], [`half_bridge`]); its public types
//! are re-exported here so callers use `jouleon_core::topology::<Type>` independent of the file
//! layout.
//! New topologies (B6 inverter, ...) are added as sibling files and re-exported
//! the same way.

pub mod buck;
pub mod commutation;
pub mod half_bridge;

pub use buck::{BuckLosses, BuckOperatingPoint, BuckThermalResult};
pub use commutation::HardSwitchedCurrents;
pub use half_bridge::{
    HalfBridgeLosses, HalfBridgeOperatingPoint, HalfBridgeSwitch, HalfBridgeThermalResult,
};
