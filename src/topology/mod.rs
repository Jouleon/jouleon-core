//! Analytic operating-point loss calculation for converter topologies (simulation mode 1).
//!
//! Each topology lives in its own submodule (e.g. [`buck`], [`half_bridge`]); its public types
//! are re-exported here so callers use `jouleon_core::topology::<Type>` independent of the file
//! layout.
//! New topologies are added as sibling files and re-exported the same way. [`filter`] adds the
//! output capacitance, output inductance and flyback magnetizing inductance from ripple targets
//! to the operating points, [`inductor`] the inductor current that gives the inductor losses.
//!
//! All topologies of v2.3.0 are implemented ([`boost`]: V23-CORE-02, [`dab`] with single
//! phase shift: V23-CORE-03, [`full_bridge`]: V23-CORE-04, [`flyback`] and [`push_pull`]:
//! V23-CORE-05, the resonant converters [`cllc`] and [`bidirectional_cll`] in the
//! first-harmonic approximation, [`resonant`]: V23-CORE-06); their operating points are the
//! project file contract (format v11).
//!
//! Every topology defines its output power `p_out()` in W; [`efficiency`] turns it and the
//! semiconductor loss into an efficiency.

pub mod b6;
pub mod bidirectional_cll;
pub mod boost;
pub mod buck;
pub mod cllc;
pub mod commutation;
pub mod dab;
pub mod filter;
pub mod flyback;
pub mod full_bridge;
pub mod half_bridge;
pub mod inductor;
pub mod push_pull;
pub mod resonant;
pub mod resonant_exact;

pub use b6::{sine_half_wave_factor, B6Losses, B6OperatingPoint, B6ThermalResult, B6_SWITCHES};
pub use bidirectional_cll::BidirectionalCllOperatingPoint;
pub use boost::{
    boost_losses, BoostLosses, BoostMode, BoostOperatingPoint, BoostRectifier,
    BoostSharedHeatsinkResult, BoostThermalResult, BoostWaveform,
};
pub use buck::{
    BuckInductorThermalResult, BuckLosses, BuckOperatingPoint, BuckSharedHeatsinkResult,
    BuckThermalResult, BuckTotalLosses, RIPPLE_INDUCTANCE_REL_TOL,
};
pub use cllc::CllcOperatingPoint;
pub use commutation::HardSwitchedCurrents;
pub use dab::{
    DabCurrents, DabLosses, DabOperatingPoint, DabSharedHeatsinkResult, DabSwitch,
    DabThermalResult, DAB_SWITCHES,
};
pub use flyback::{
    flyback_losses, FlybackLosses, FlybackMode, FlybackOperatingPoint, FlybackWaveforms,
};
pub use full_bridge::{
    full_bridge_losses, synchronous_rectifier, FullBridgeLosses, FullBridgeOperatingPoint,
    FullBridgeSharedHeatsinkResult, FullBridgeThermalResult, FullBridgeWaveforms,
    FULL_BRIDGE_DEVICES, FULL_BRIDGE_POSITIONS,
};
pub use half_bridge::{
    HalfBridgeLosses, HalfBridgeOperatingPoint, HalfBridgeSharedHeatsinkResult, HalfBridgeSwitch,
    HalfBridgeThermalResult,
};
pub use inductor::InductorWaveform;
pub use push_pull::{
    push_pull_loop_inductance, push_pull_losses, PushPullLosses, PushPullOperatingPoint,
    PushPullWaveforms,
};
pub use resonant::zvs_transition;
pub use resonant::{
    PowerDirection, ResonantFha, ResonantLosses, ResonantSharedHeatsinkResult, ResonantSwitch,
    ResonantThermalResult, ZvsResult, ZvsTransition, RESONANT_SWITCHES, ZVS_MARGIN_UNCERTAIN_HIGH,
    ZVS_MARGIN_UNCERTAIN_LOW,
};
pub use resonant_exact::{
    ResonantExactLosses, ResonantExactSharedHeatsinkResult, ResonantExactThermalResult,
    ResonantSteadyState,
};

use crate::thermal::SharedHeatsink;
use crate::{Error, Result};

/// Efficiency (dimensionless, 0 ≤ η ≤ 1) of a converter from the signed power `p_out` in W at
/// the port a topology calls its output (`p_out()` of [`BuckOperatingPoint`],
/// [`HalfBridgeOperatingPoint`], [`B6OperatingPoint`]) and the semiconductor loss `p_loss`
/// in W (finite, ≥ 0). Only the losses the model includes count (switches; no inductor,
/// capacitor or gate-drive loss).
///
/// Energy balance `P_in = P_delivered + P_loss` and `η = P_delivered / P_in`:
///
/// ```text
/// p_out ≥ 0 (forward):  η = p_out / (p_out + p_loss)
/// p_out < 0 (reverse):  η = (|p_out| − p_loss) / |p_out|
/// ```
///
/// In reverse power flow (half-bridge boost mode, B6 generator mode) the output port is the
/// input, so `|p_out|` is the input power and the other port receives `|p_out| − p_loss`.
///
/// # Errors
///
/// [`Error::InvalidParameter`] if an input is not finite, `p_loss < 0`, no power flows at all
/// (`p_out = 0` and `p_loss = 0`, η undefined), or in reverse flow `p_loss > |p_out|` (the
/// losses exceed the input power, so the other port also supplies power and η is undefined).
pub fn efficiency(p_out: f64, p_loss: f64) -> Result<f64> {
    if !(p_out.is_finite() && p_loss.is_finite() && p_loss >= 0.0) {
        return Err(Error::InvalidParameter(format!(
            "efficiency: p_out = {p_out} W must be finite and p_loss = {p_loss} W finite and ≥ 0"
        )));
    }
    if p_out >= 0.0 {
        let p_in = p_out + p_loss;
        if p_in > 0.0 {
            return Ok(p_out / p_in);
        }
        return Err(Error::InvalidParameter(
            "efficiency undefined: p_out = 0 W and p_loss = 0 W".into(),
        ));
    }
    let p_in = -p_out;
    if p_loss > p_in {
        return Err(Error::InvalidParameter(format!(
            "efficiency undefined: in reverse flow the loss {p_loss} W exceeds the input power \
             {p_in} W"
        )));
    }
    Ok((p_in - p_loss) / p_in)
}

/// `x` in W if finite, else [`Error::InvalidParameter`] naming `name`.
fn finite_power(name: &str, x: f64) -> Result<f64> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(Error::InvalidParameter(format!(
            "{name} = {x} W is not finite"
        )))
    }
}

/// A two-switch heat sink (device 0 high side, device 1 low side) for `topology`.
fn check_two_devices(topology: &str, heatsink: &SharedHeatsink) -> Result<()> {
    if heatsink.devices.len() == 2 {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "{topology} heat sink needs 2 devices (high side, low side), got {}",
            heatsink.devices.len()
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn efficiency_by_hand() {
        // Forward: 240 W out, 10 W loss → 240/250 = 0.96.
        assert_eq!(efficiency(240.0, 10.0).unwrap(), 0.96);
        // Reverse: 250 W in at the output port, 10 W loss → 240/250 = 0.96.
        assert_eq!(efficiency(-250.0, 10.0).unwrap(), 0.96);
        // No load but losses: nothing delivered.
        assert_eq!(efficiency(0.0, 5.0).unwrap(), 0.0);
        // Lossless.
        assert_eq!(efficiency(100.0, 0.0).unwrap(), 1.0);
        assert_eq!(efficiency(-100.0, 0.0).unwrap(), 1.0);
        // Reverse with loss = input: nothing reaches the other port.
        assert_eq!(efficiency(-10.0, 10.0).unwrap(), 0.0);
    }

    #[test]
    fn efficiency_rejects_undefined_and_invalid() {
        for (p, l) in [
            (0.0, 0.0),
            (-10.0, 10.5),
            (100.0, -1.0),
            (f64::NAN, 1.0),
            (100.0, f64::INFINITY),
        ] {
            assert!(
                matches!(efficiency(p, l), Err(Error::InvalidParameter(_))),
                "{p} {l}"
            );
        }
    }
}
