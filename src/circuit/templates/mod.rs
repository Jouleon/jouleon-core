//! Converter templates for the periodic steady state (simulation mode 3): a topology with
//! its devices and load becomes a [`Circuit`], and [`simulate_periodic`] finds its periodic
//! steady state, the device losses from the waveforms and, optionally, the junction
//! temperatures (electro-thermal coupling).
//!
//! - [`BuckTemplate`]: (synchronous or asynchronous) buck, R or constant-current load;
//! - [`HalfBridgeTemplate`]: DC-DC half bridge with split DC link, R-L(-EMF) load to the
//!   midpoint;
//! - [`B6Template`]: three-phase B6 inverter with sine PWM and R-L load per phase.
//! - [`BoostTemplate`]: (synchronous or asynchronous) boost, R or constant-current load;
//! - [`DabTemplate`]: dual active bridge (two full bridges, transformer, single phase shift)
//!   between two DC sources;
//! - [`FullBridgeTemplate`]: isolated phase-shifted full bridge with diode (or ideal-diode
//!   synchronous) rectifier, output LC and current-sink load;
//! - [`FlybackTemplate`]: isolated flyback with RCD clamp, CCM or DCM;
//! - [`PushPullTemplate`]: push-pull with centre-tapped primary and secondary, drain clamps,
//!   rectifier snubber, output LC and current-sink load;
//! - [`CllcTemplate`], [`BidirectionalCllTemplate`]: resonant converters (two full bridges,
//!   resonant tank, transformer) between two DC sources, either power direction.
//!
//! Each has `from_operating_point` to build the mode-3 circuit for a mode-1 operating point
//! ([`crate::topology`]) with the same devices and load, so the two modes can be compared.
//!
//! **Devices.** [`TemplateDevice`] sets the circuit elements and the loss model of one switch
//! position. The circuit's on-state parameters follow the device model at the junction
//! temperature (R_DS(on)(T_j); V_CE0(T_j) + r_CE(T_j)·i; V_F0(T_j) + r_F(T_j)·i), so with
//! electro-thermal coupling the waveforms are re-simulated at every T_j iterate. Every switch
//! and diode has the off-state resistance [`TEMPLATE_R_OFF`]. Switching energies are scaled
//! at the DC-link voltage ([`DeviceSpec::v_commutation`]), the convention of the datasheet
//! values and of mode 1.

mod b6;
mod bidirectional_cll;
mod boost;
mod buck;
mod cllc;
mod dab;
mod flyback;
mod full_bridge;
mod half_bridge;
mod push_pull;
mod resonant;

pub use b6::B6Template;
pub use bidirectional_cll::{BidirectionalCllTemplate, CLL_SECONDARY_LEAKAGE_REL};
pub use boost::{BoostTemplate, BOOST_V_RIPPLE};
pub use buck::{BuckLoad, BuckTemplate};
pub use cllc::CllcTemplate;
pub use dab::{DabTemplate, DAB_L_M_PER_L_S, DAB_SWITCH_NAMES};
pub use flyback::{FlybackTemplate, FLYBACK_SECONDARY_LEAKAGE_SHARE};
pub use full_bridge::{
    FullBridgeTemplate, FULL_BRIDGE_L_M_FACTOR, FULL_BRIDGE_SNUBBER_RING, FULL_BRIDGE_V_RIPPLE,
};
pub use half_bridge::HalfBridgeTemplate;
pub use push_pull::{
    PushPullTemplate, PUSH_PULL_CLAMP_FACTOR, PUSH_PULL_DEVICES, PUSH_PULL_LEAKAGE_FACTOR,
    PUSH_PULL_LEAKAGE_LIMIT, PUSH_PULL_L_M_FACTOR, PUSH_PULL_SNUBBER_RING, PUSH_PULL_V_RIPPLE,
};
pub use resonant::{
    RESONANT_SNUBBER_REL, RESONANT_SR_R_OFF, RESONANT_SS_TOL, RESONANT_SWITCH_NAMES,
};

use serde::{Deserialize, Serialize};

use super::losses::{
    circuit_losses_with_elements, CircuitLosses, DeviceSpec, ElementLosses, SwitchModel,
};
use super::shooting::{
    periodic_steady_state_observed, PeriodicMode, PeriodicOptions, PeriodicSolution,
};
use super::{Circuit, Control, ElementKind, NodeId, Progress, Pwm, SwitchingResult};
use crate::coupling::{solve_network_coupled, FixedPointOptions};
use crate::losses::{
    DiodeParams, IgbtParams, InductorParams, InductorWaveformLosses, InductorWaveformThermalResult,
    MosfetParams, SteinmetzFitRange,
};
use crate::thermal::ThermalNetwork;
use crate::{Error, Result};

/// Off-state resistance in Ω of every template switch and diode. The leakage V/R_off is
/// 4.8 µA at 48 V (5e-7 of a 10 A load current).
pub const TEMPLATE_R_OFF: f64 = 1e9;

/// The semiconductor in one switch position of a template.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TemplateDevice {
    /// Bidirectional resistive switch with on-state resistance `r_on` in Ω (finite, ≥ 0; 0 is
    /// ideal). Loss: conduction r_on·∫i² dt / T only, no switching energy. No antiparallel
    /// diode, so it needs t_dead = 0.
    Resistive {
        /// On-state resistance in Ω.
        r_on: f64,
    },
    /// MOSFET (bidirectional channel, R_DS(on)(T_j)), switching energies scaled linearly like
    /// [`MosfetParams::switching_loss`], optional body diode (needed for dead time).
    Mosfet {
        /// Channel: R_DS(on)(T_j) and switching energies.
        params: MosfetParams,
        /// Body diode (V_F0(T_j) + r_F(T_j)·i, recovery energy), `None` for none.
        body_diode: Option<DiodeParams>,
    },
    /// IGBT ([`ElementKind::Igbt`], forward only) with antiparallel freewheeling diode.
    Igbt {
        /// IGBT: V_CE0(T_j) + r_CE(T_j)·i and E_on/E_off.
        igbt: IgbtParams,
        /// Antiparallel freewheeling diode.
        diode: DiodeParams,
    },
    /// Diode only, no gate (buck low side: asynchronous buck, which can enter DCM).
    Diode(DiodeParams),
}

impl TemplateDevice {
    fn has_diode(&self) -> bool {
        !matches!(self, TemplateDevice::Resistive { .. })
    }

    fn validate(&self) -> Result<()> {
        match self {
            TemplateDevice::Resistive { r_on } => {
                if r_on.is_finite() && *r_on >= 0.0 {
                    Ok(())
                } else {
                    Err(Error::InvalidParameter(format!(
                        "resistive switch r_on = {r_on} Ω must be finite and >= 0"
                    )))
                }
            }
            TemplateDevice::Mosfet { params, body_diode } => {
                params.validate()?;
                body_diode.as_ref().map_or(Ok(()), DiodeParams::validate)
            }
            TemplateDevice::Igbt { igbt, diode } => {
                igbt.validate()?;
                diode.validate()
            }
            TemplateDevice::Diode(d) => d.validate(),
        }
    }

    /// Adds the elements of the device `name` between `a` (drain / collector / cathode) and
    /// `b` (source / emitter / anode) at junction temperature `t_j` (°C) and returns its loss
    /// specification, with the switching energies scaled at `v_commutation` (V, the DC-link
    /// voltage, [`DeviceSpec::v_commutation`]).
    fn add(
        &self,
        c: &mut Circuit,
        name: &str,
        (a, b): (NodeId, NodeId),
        gate: &Pwm,
        t_j: f64,
        v_commutation: f64,
    ) -> Result<DeviceSpec> {
        let v_commutation = Some(v_commutation);
        let r_off = TEMPLATE_R_OFF;
        let body = |c: &mut Circuit, d: &DiodeParams, n: &str| -> Result<(String, DiodeParams)> {
            c.diode(n, b, a, d.r_f(t_j)?, r_off, d.v_f0(t_j)?);
            Ok((n.to_string(), d.clone()))
        };
        Ok(match self {
            TemplateDevice::Resistive { r_on } => {
                c.switch(name, a, b, *r_on, r_off, gate.clone());
                let m = MosfetParams {
                    r_ds_on_25: *r_on,
                    r_ds_on_tc: 0.0,
                    e_on_ref: 0.0,
                    e_off_ref: 0.0,
                    i_ref: 1.0,
                    v_ref: 1.0,
                    e_on_tc: 0.0,
                    e_off_tc: 0.0,
                    freewheel: Default::default(),
                };
                DeviceSpec {
                    name: name.into(),
                    switch: Some((name.into(), SwitchModel::Mosfet(m))),
                    diode: None,
                    v_commutation,
                    c_oss: 0.0,
                }
            }
            TemplateDevice::Mosfet { params, body_diode } => {
                c.switch(
                    name,
                    a,
                    b,
                    params.r_ds_on_checked(t_j)?,
                    r_off,
                    gate.clone(),
                );
                let diode = match body_diode {
                    Some(d) => Some(body(c, d, &format!("{name}.body"))?),
                    None => None,
                };
                DeviceSpec {
                    name: name.into(),
                    switch: Some((name.into(), SwitchModel::Mosfet(params.clone()))),
                    diode,
                    v_commutation,
                    c_oss: 0.0,
                }
            }
            TemplateDevice::Igbt { igbt, diode } => {
                let kind = ElementKind::Igbt {
                    r_on: igbt.r_ce(t_j)?,
                    r_off,
                    v_ce0: igbt.v_ce0(t_j)?,
                    gate: gate.clone(),
                };
                c.add(name, a, b, kind);
                let diode = Some(body(c, diode, &format!("{name}.diode"))?);
                DeviceSpec {
                    name: name.into(),
                    switch: Some((name.into(), SwitchModel::Igbt(igbt.clone()))),
                    diode,
                    v_commutation,
                    c_oss: 0.0,
                }
            }
            TemplateDevice::Diode(d) => DeviceSpec {
                name: name.into(),
                switch: None,
                diode: Some(body(c, d, name)?),
                v_commutation,
                c_oss: 0.0,
            },
        })
    }
}

/// A converter template for [`simulate_periodic`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PeriodicTemplate {
    /// Buck converter, period 1/f_sw.
    Buck(BuckTemplate),
    /// DC-DC half bridge, period 1/f_sw.
    HalfBridge(HalfBridgeTemplate),
    /// B6 inverter with sine PWM, period 1/f_out.
    B6(B6Template),
    /// Boost converter (synchronous or diode rectifier), period 1/f_sw.
    Boost(BoostTemplate),
    /// Dual active bridge, period 1/f_sw.
    Dab(DabTemplate),
    /// Phase-shifted full bridge, period 1/f_sw, eight devices.
    FullBridge(FullBridgeTemplate),
    /// Flyback converter, CCM or DCM, period 1/f_sw.
    Flyback(FlybackTemplate),
    /// Push-pull converter, period 1/f_sw, four devices.
    PushPull(PushPullTemplate),
    /// CLLC resonant converter, period 1/f_sw.
    Cllc(CllcTemplate),
    /// Bidirectional CLL resonant converter, period 1/f_sw.
    BidirectionalCll(BidirectionalCllTemplate),
}

/// A template's circuit at given junction temperatures, with its loss specifications.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TemplateCircuit {
    /// The netlist (element names in the template docs).
    pub circuit: Circuit,
    /// One loss specification per thermal device, in the template's device order.
    pub devices: Vec<DeviceSpec>,
    /// Steady-state period T in s.
    pub period: f64,
    /// Initial guess of the periodic state (V, A) from the averaged ideal circuit.
    pub x0: Vec<f64>,
}

/// Values of one transformer winding of a template circuit, as the template builds it (for a
/// drawing of the circuit that must give the same netlist; the nodes are the template's).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TemplateWinding {
    /// Turns N_k of the winding (dimensionless, > 0); the template docs give the ratio.
    pub turns: f64,
    /// Leakage inductance L_σ,k of the winding in H (> 0), on the winding's own side.
    pub l_leak: f64,
    /// Winding current into the dotted terminal at t = 0 in A (the start state of the
    /// template circuit).
    pub i0: f64,
}

impl PeriodicTemplate {
    /// Checks the template parameters ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        match self {
            PeriodicTemplate::Buck(t) => t.validate(),
            PeriodicTemplate::HalfBridge(t) => t.validate(),
            PeriodicTemplate::B6(t) => t.validate(),
            PeriodicTemplate::Boost(t) => t.validate(),
            PeriodicTemplate::Dab(t) => t.validate(),
            PeriodicTemplate::FullBridge(t) => t.validate(),
            PeriodicTemplate::Flyback(t) => t.validate(),
            PeriodicTemplate::PushPull(t) => t.validate(),
            PeriodicTemplate::Cllc(t) => t.validate(),
            PeriodicTemplate::BidirectionalCll(t) => t.validate(),
        }
    }

    /// Number of thermal devices: buck and half bridge 2 (high side, low side), B6 12 (six
    /// IGBTs, then six diodes, see [`B6Template`]); the v2.3.0 templates one per entry of
    /// their `devices`.
    pub fn device_count(&self) -> usize {
        match self {
            PeriodicTemplate::Buck(_) | PeriodicTemplate::HalfBridge(_) => 2,
            PeriodicTemplate::B6(_) => 12,
            PeriodicTemplate::Boost(_) => 2,
            PeriodicTemplate::Dab(t) => t.devices.len(),
            PeriodicTemplate::FullBridge(t) => t.devices.len(),
            PeriodicTemplate::Flyback(t) => t.devices.len(),
            PeriodicTemplate::PushPull(t) => t.devices.len(),
            PeriodicTemplate::Cllc(t) => t.devices.len(),
            PeriodicTemplate::BidirectionalCll(t) => t.devices.len(),
        }
    }

    /// Periodic-steady-state options for this template with `mode` and the largest time step
    /// `h_max` (s): [`PeriodicOptions::new`] with the steady-state tolerances that the
    /// template reaches reliably. Callers that take tolerances from the user override the
    /// fields afterwards.
    ///
    /// - [`PeriodicTemplate::FullBridge`]: `ss_tol` = 1e-7, `loss_tol` = 1e-5. The ideal
    ///   rectifier diodes leave a period-to-period noise of about 1e-9 of the state, so the
    ///   defaults 1e-9 / 1e-6 are not always reached ([`FullBridgeTemplate`] docs).
    /// - [`PeriodicTemplate::PushPull`]: `ss_tol` = 1e-7 (same rectifier noise) and
    ///   `loss_tol` = 1e-4: the rectifier snubber's ring at [`PUSH_PULL_SNUBBER_RING`]·f_sw is
    ///   integrated to the LTE tolerance only, so its loss differs by a few 1e-4 between the
    ///   two periods of the loss check, up to ≈ 1e-5 of the dissipated power with real
    ///   devices ([`PushPullTemplate`] docs). With ideal devices (only the snubber
    ///   dissipates) the relative loss noise is ≈ 2e-4 and `loss_tol` must be raised to 1e-3.
    /// - [`PeriodicTemplate::Cllc`], [`PeriodicTemplate::BidirectionalCll`]: `ss_tol` =
    ///   [`RESONANT_SS_TOL`] (the resonant templates' numerical snubbers).
    /// - every other template: the defaults of [`PeriodicOptions::new`].
    pub fn recommended_options(&self, mode: PeriodicMode, h_max: f64) -> PeriodicOptions {
        let o = PeriodicOptions::new(mode, h_max);
        match self {
            PeriodicTemplate::FullBridge(_) => PeriodicOptions {
                ss_tol: 1e-7,
                loss_tol: 1e-5,
                ..o
            },
            PeriodicTemplate::PushPull(_) => PeriodicOptions {
                ss_tol: 1e-7,
                loss_tol: 1e-4,
                ..o
            },
            PeriodicTemplate::Cllc(_) | PeriodicTemplate::BidirectionalCll(_) => PeriodicOptions {
                ss_tol: RESONANT_SS_TOL,
                ..o
            },
            _ => o,
        }
    }

    /// Relative noise of the losses of one device from one steady state to the next (dimensionless): about ten
    /// times the tolerance on the total loss where the rectifier noise sets it
    /// ([`Self::recommended_options`]), else 0. The junction temperatures cannot settle below it.
    fn loss_noise(&self, opts: &PeriodicOptions) -> f64 {
        match self {
            PeriodicTemplate::FullBridge(_) | PeriodicTemplate::PushPull(_) => {
                (10.0 * opts.loss_tol).min(MAX_LOSS_NOISE)
            }
            _ => 0.0,
        }
    }

    /// Options of the search for the junction temperatures with `opts`: larger steps where they do not
    /// change the losses ([`simulate_periodic`]); `None` where a search saves nothing.
    fn search_options(&self, opts: &PeriodicOptions) -> Option<PeriodicOptions> {
        let f_sw = match self {
            PeriodicTemplate::Buck(t) => t.f_sw,
            PeriodicTemplate::Boost(t) => t.f_sw,
            PeriodicTemplate::HalfBridge(t) => t.f_sw,
            _ => return None,
        };
        let h_max = 1.0 / (SEARCH_STEPS * f_sw);
        (opts.mode == PeriodicMode::Shooting && opts.h_max <= 0.5 * h_max)
            .then_some(PeriodicOptions { h_max, ..*opts })
    }

    /// Output power in W of a steady state `result` of this template, for the templates whose
    /// transferred power is a result of the simulation rather than an input: the resonant
    /// templates ([`PeriodicTemplate::Cllc`], [`PeriodicTemplate::BidirectionalCll`]) between
    /// two stiff DC sources, where the load follows from the tank (the first-harmonic
    /// approximation of mode 1 may be far off or have no operating point). It is the average
    /// power absorbed by the receiving source: `V_2` in [`PowerDirection::Forward`], `V_1` in
    /// [`PowerDirection::Reverse`] (≥ 0 for a converter that transfers power in its
    /// direction). `None` for every other template (their output power is set by the
    /// operating point) or if the source is missing from `result`.
    ///
    /// [`PowerDirection::Forward`]: crate::topology::PowerDirection::Forward
    /// [`PowerDirection::Reverse`]: crate::topology::PowerDirection::Reverse
    pub fn simulated_p_out(&self, result: &PeriodicResult) -> Option<f64> {
        let direction = match self {
            PeriodicTemplate::Cllc(t) => t.operating_point.direction,
            PeriodicTemplate::BidirectionalCll(t) => t.operating_point.direction,
            _ => return None,
        };
        result.power(resonant::receiving_source(direction))
    }

    /// The circuit with the device on-state parameters at junction temperatures `t_j` (°C,
    /// one per device, [`Self::device_count`]).
    pub fn build(&self, t_j: &[f64]) -> Result<TemplateCircuit> {
        self.validate()?;
        if t_j.len() != self.device_count() {
            return Err(Error::InvalidParameter(format!(
                "t_j needs {} junction temperatures (°C)",
                self.device_count()
            )));
        }
        match self {
            PeriodicTemplate::Buck(t) => t.build(t_j),
            PeriodicTemplate::HalfBridge(t) => t.build(t_j),
            PeriodicTemplate::B6(t) => t.build(t_j),
            PeriodicTemplate::Boost(t) => t.build(t_j),
            PeriodicTemplate::Dab(t) => t.build(t_j),
            PeriodicTemplate::FullBridge(t) => t.build(t_j),
            PeriodicTemplate::Flyback(t) => t.build(t_j),
            PeriodicTemplate::PushPull(t) => t.build(t_j),
            PeriodicTemplate::Cllc(t) => t.build(t_j),
            PeriodicTemplate::BidirectionalCll(t) => t.build(t_j),
        }
    }
}

/// Thermal path of every template device: its own junction-to-ambient resistance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TemplateThermal {
    /// Ambient temperature in °C.
    pub t_ambient: f64,
    /// Junction-to-ambient thermal resistance per device in K/W (finite, > 0), e.g.
    /// R_th,jc + R_th,case-ambient. Length [`PeriodicTemplate::device_count`].
    pub r_th_ja: Vec<f64>,
    /// Fixed-point options of the T_j iteration.
    pub options: FixedPointOptions,
}

/// Junction temperatures of [`simulate_periodic`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum JunctionTemperature {
    /// Every device at this junction temperature in °C.
    Fixed(f64),
    /// Electro-thermal steady state T_j = T_a + R_th,ja·P(T_j).
    Coupled(TemplateThermal),
}

/// Average, RMS, minimum and maximum of a waveform over one period, in its unit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SignalStats {
    /// (1/T)·∫ u dt.
    pub avg: f64,
    /// √((1/T)·∫ u² dt).
    pub rms: f64,
    /// Minimum over the time points.
    pub min: f64,
    /// Maximum over the time points.
    pub max: f64,
}

impl SignalStats {
    /// Peak-to-peak value max − min.
    pub fn pp(&self) -> f64 {
        self.max - self.min
    }

    /// Statistics of `u` on the time points of `res` over [0, `period`] (s); exact for a
    /// waveform linear between the points ([`SwitchingResult::integrate`]).
    pub fn of(res: &SwitchingResult, u: &[f64], period: f64) -> Self {
        let avg = res.integrate(u, None, 0.0, period) / period;
        let ms = res.integrate(u, Some(u), 0.0, period) / period;
        Self {
            avg,
            rms: ms.max(0.0).sqrt(),
            min: u.iter().copied().fold(f64::INFINITY, f64::min),
            max: u.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        }
    }
}

/// Average power (1/T)·∫ v·i dt of one circuit element, in W (v = v_a − v_b, i from a to b:
/// positive = absorbed).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElementPower {
    /// Element name.
    pub name: String,
    /// Average absorbed power in W (negative for a source that delivers power).
    pub p: f64,
}

/// Result of [`PeriodicResult::capacitor`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CapacitorResult {
    /// RMS capacitor current in A.
    pub i_rms: f64,
    /// Loss ESR·I_rms² in W.
    pub p_esr: f64,
    /// Peak-to-peak voltage ripple with ESR in V.
    pub v_ripple: f64,
}

/// Harmonics listed by [`PeriodicResult::inductor_losses`] (the rest is the Parseval tail,
/// charged at F_R of the next harmonic).
pub const WAVEFORM_HARMONICS: usize = 1000;

/// Result of [`simulate_periodic`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeriodicResult {
    /// The circuit at the final junction temperatures, with the loss specifications.
    pub template: TemplateCircuit,
    /// Periodic steady state (waveforms of one period, iteration counts).
    pub solution: PeriodicSolution,
    /// Device losses (W) at `t_j`, period averages, plus the energy balance.
    pub losses: CircuitLosses,
    /// Junction temperature per device in °C.
    pub t_j: Vec<f64>,
    /// Fixed-point iterations of the T_j coupling (0 for fixed T_j).
    pub thermal_iterations: usize,
    /// Average absorbed power per element in W, in element order.
    pub element_power: Vec<ElementPower>,
    /// Device losses at `t_j` split per circuit element (W): conduction, switching and
    /// reverse recovery of every switch and diode element of the devices, in device order
    /// (switch before diode). Sums to [`CircuitLosses::total`] of `losses`.
    #[serde(default)]
    pub element_losses: Vec<ElementLosses>,
}

impl PeriodicResult {
    /// Statistics of the current (A, a → b) of the element called `name`.
    pub fn current_stats(&self, name: &str) -> Option<SignalStats> {
        let c = &self.template.circuit;
        let w = &self.solution.waveforms;
        Some(SignalStats::of(
            w,
            w.current(c, name)?,
            self.solution.period,
        ))
    }

    /// Statistics of the voltage (V) of node `name` against ground.
    pub fn voltage_stats(&self, name: &str) -> Option<SignalStats> {
        let n = self.template.circuit.node(name)?;
        let w = &self.solution.waveforms;
        Some(SignalStats::of(w, &w.voltage(n), self.solution.period))
    }

    /// Inductor losses in W from the simulated current of the inductor element `name`
    /// (simulation modes 2/3): [`InductorParams::losses_from_current_waveform`] with the
    /// element's inductance L (H), the steady-state period's time points and current, the
    /// winding temperature `t_winding` in °C, [`WAVEFORM_HARMONICS`] listed harmonics and
    /// the optional Steinmetz fit range.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] when `name` is not an inductor of the circuit; otherwise as
    /// [`InductorParams::losses_from_current_waveform`].
    pub fn inductor_losses(
        &self,
        name: &str,
        inductor: &InductorParams,
        t_winding: f64,
        fit: Option<&SteinmetzFitRange>,
    ) -> Result<InductorWaveformLosses> {
        let (l, i) = self.inductor_waveform(name)?;
        let t = &self.solution.waveforms.times;
        inductor.losses_from_current_waveform(l, t, i, t_winding, WAVEFORM_HARMONICS, fit)
    }

    /// [`Self::inductor_losses`] with the winding temperature from `r_th` in K/W to `t_ref` in
    /// °C: [`InductorParams::losses_from_current_waveform_coupled`].
    ///
    /// # Errors
    ///
    /// As [`Self::inductor_losses`] and
    /// [`InductorParams::losses_from_current_waveform_coupled`].
    pub fn inductor_losses_coupled(
        &self,
        name: &str,
        inductor: &InductorParams,
        r_th: f64,
        t_ref: f64,
        fit: Option<&SteinmetzFitRange>,
    ) -> Result<InductorWaveformThermalResult> {
        let (l, i) = self.inductor_waveform(name)?;
        let t = &self.solution.waveforms.times;
        inductor.losses_from_current_waveform_coupled(l, t, i, r_th, t_ref, WAVEFORM_HARMONICS, fit)
    }

    /// RMS current, ESR loss and voltage ripple of the capacitor element `name` from the
    /// simulated period (simulation modes 2/3), with the equivalent series resistance `esr`
    /// in Ω (finite, ≥ 0; the `esr` of the template where it has one, else the resistance the
    /// circuit leaves out). The ripple is the range of `v_C(t) + ESR·i_C(t)` over the period;
    /// an ESR that is not in the circuit does not act back on its currents.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] when `name` is not a capacitor of the circuit or for an
    /// invalid `esr`; [`Error::NonFinite`] on overflow.
    pub fn capacitor(&self, name: &str, esr: f64) -> Result<CapacitorResult> {
        let c = &self.template.circuit;
        let w = &self.solution.waveforms;
        let j = c
            .elements
            .iter()
            .position(|e| e.name == name && matches!(e.kind, ElementKind::Capacitor { .. }))
            .ok_or_else(|| {
                Error::InvalidParameter(format!("no capacitor element called \"{name}\""))
            })?;
        let i = &w.element_currents[j];
        let i_rms = SignalStats::of(w, i, self.solution.period).rms;
        let p_esr = crate::passives::esr_loss(i_rms, esr)?;
        let v: Vec<f64> = w
            .element_voltage(c, j)
            .iter()
            .zip(i)
            .map(|(v, i)| v + esr * i)
            .collect();
        let v_ripple = SignalStats::of(w, &v, self.solution.period).pp();
        if !v_ripple.is_finite() {
            return Err(Error::NonFinite("capacitor voltage ripple (V)".into()));
        }
        Ok(CapacitorResult {
            i_rms,
            p_esr,
            v_ripple,
        })
    }

    /// Inductance (H) and current waveform (A) of the inductor element `name`.
    fn inductor_waveform(&self, name: &str) -> Result<(f64, &[f64])> {
        let c = &self.template.circuit;
        let l = c
            .elements
            .iter()
            .find_map(|e| match e.kind {
                ElementKind::Inductor { l, .. } if e.name == name => Some(l),
                _ => None,
            })
            .ok_or_else(|| {
                Error::InvalidParameter(format!("no inductor element called \"{name}\""))
            })?;
        let i = self
            .solution
            .waveforms
            .current(c, name)
            .ok_or_else(|| Error::InvalidParameter(format!("no element called \"{name}\"")))?;
        Ok((l, i))
    }

    /// Average absorbed power (W) of the element called `name`.
    pub fn power(&self, name: &str) -> Option<f64> {
        self.element_power
            .iter()
            .find(|e| e.name == name)
            .map(|e| e.p)
    }
}

/// Periodic steady state of `template` with `opts` (brute force or shooting, see
/// [`periodic_steady_state`](super::periodic_steady_state)), device losses from the waveforms ([`circuit_losses`](super::losses::circuit_losses)) and the
/// junction temperatures `t_j`.
///
/// With [`JunctionTemperature::Coupled`] the fixed point T_j = T_a + R_th,ja·P(T_j) is solved
/// by [`solve_network_coupled`]; every loss evaluation rebuilds the circuit at the iterate
/// (R_DS(on)(T_j) etc.) and re-solves the steady state, warm-started from the previous
/// periodic state. The thermal time constants are assumed ≫ T, so T_j is constant over the
/// period and set by the period-average losses.
///
/// Shooting of a buck, boost or half bridge searches T_j with steps of up to T/10
/// (`SEARCH_STEPS`) and then solves the steady state at that T_j with `opts.h_max`. The waveforms and
/// losses returned always come from `opts.h_max`; T_j is within 5 mK of T_a + R_th,ja·P for them
/// (`SEARCH_TOL`, or the thermal tolerance if it is larger), else the whole iteration runs with
/// `opts.h_max`. Close to thermal runaway T_j itself is further off than this residual, by 1/(1 − loop gain).
///
/// The losses of the full bridge and the push-pull carry the noise of their rectifiers. There the iteration
/// ends when the temperatures move by less than 10·`opts.loss_tol` of the temperature rise (push-pull 1e-3, full
/// bridge 1e-4 of it with the recommended options; 1e-3 at most).
///
/// Errors: those of [`PeriodicTemplate::build`], [`periodic_steady_state`](super::periodic_steady_state),
/// [`circuit_losses`](super::losses::circuit_losses) and [`solve_network_coupled`] (thermal runaway, no convergence);
/// [`Error::InvalidParameter`] for an `r_th_ja` of the wrong length or not > 0.
pub fn simulate_periodic(
    template: &PeriodicTemplate,
    t_j: &JunctionTemperature,
    opts: &PeriodicOptions,
) -> Result<PeriodicResult> {
    simulate_periodic_observed(template, t_j, opts, &mut |_| Control::Continue)
}

/// Largest relative noise of the losses that ends the thermal iteration, also with a larger tolerance of the
/// caller on the losses (dimensionless): 0.1 K for a temperature rise of 100 K.
const MAX_LOSS_NOISE: f64 = 1e-3;

/// Steps per period of the search for the junction temperatures. Between two gate edges the currents of a
/// buck, boost or half bridge are almost straight lines, so the losses usually move by less than 1e-5; with a
/// very small output capacitor or a large ripple it can be 2e-3, and then the check with [`SEARCH_TOL`]
/// repeats the iteration. The ripple voltage of the output capacitor, a parabola, would be up to 4 % off.
const SEARCH_STEPS: f64 = 10.0;

/// Largest difference in K between T_j of the search and T_a + R_th·P with the losses of the step of the
/// caller. It moves the losses by about 0.4 %/K, that is 2e-5.
const SEARCH_TOL: f64 = 5e-3;

/// Steady state, losses and element breakdown of one template build.
type Solved = (
    TemplateCircuit,
    PeriodicSolution,
    CircuitLosses,
    Vec<ElementLosses>,
);

/// Steady state at the junction temperatures (°C) with the given options.
type Solve<'a> = dyn FnMut(&[f64], &PeriodicOptions) -> Result<Solved> + 'a;

/// [`simulate_periodic`] with a progress observer, called after every accepted step of every
/// period integration (see [`Progress`]). Over the whole call, including every steady-state
/// solve of the electro-thermal iteration, `t_simulated` (s) and `period` keep counting up
/// and `shooting_iteration` is the Newton iteration of the current steady-state solve.
/// Returning [`Control::Stop`] ends the call with [`Error::Cancelled`].
///
/// Errors: those of [`simulate_periodic`], plus [`Error::Cancelled`].
pub fn simulate_periodic_observed(
    template: &PeriodicTemplate,
    t_j: &JunctionTemperature,
    opts: &PeriodicOptions,
    observer: &mut dyn FnMut(Progress) -> Control,
) -> Result<PeriodicResult> {
    let nd = template.device_count();
    let mut warm: Option<Vec<f64>> = None;
    // Periods and simulated time (s) of the steady-state solves already finished.
    let (mut periods_done, mut t_done) = (0_usize, 0.0_f64);
    let mut solve = |t: &[f64], opts: &PeriodicOptions| -> Result<Solved> {
        let tc = template.build(t)?;
        let x0 = warm.clone().unwrap_or_else(|| tc.x0.clone());
        let (p0, t0) = (periods_done, t_done);
        let mut wrap = |p: Progress| {
            observer(Progress {
                t_simulated: t0 + p.t_simulated,
                period: p0 + p.period,
                ..p
            })
        };
        let sol =
            periodic_steady_state_observed(&tc.circuit, tc.period, Some(&x0), opts, &mut wrap)?;
        periods_done += sol.period_integrations;
        t_done += sol.period_integrations as f64 * sol.period;
        warm = Some(sol.x0.clone());
        let (mut l, mut el) = circuit_losses_with_elements(
            &tc.circuit,
            &sol.waveforms,
            (0.0, tc.period),
            &tc.devices,
            t,
        )?;
        // Losses that ideal switches do not show, because they commutate through a leakage inductance.
        let w = &sol.waveforms;
        match template {
            PeriodicTemplate::PushPull(p) => {
                p.add_commutation_losses(&tc, w, t, &mut l, &mut el)?;
            }
            PeriodicTemplate::Flyback(f) => {
                f.add_commutation_losses(&tc, w, t, &mut l, &mut el)?;
            }
            PeriodicTemplate::FullBridge(b) => {
                b.add_recovery_losses(&tc, w, t, &mut l, &mut el)?;
            }
            _ => {}
        }
        Ok((tc, sol, l, el))
    };
    // Junction temperatures (°C) and result of the last solve.
    let mut last = None;
    let thermal_iterations = match t_j {
        JunctionTemperature::Fixed(t) => {
            last = Some((vec![*t; nd], solve(&vec![*t; nd], opts)?));
            0
        }
        JunctionTemperature::Coupled(th) => {
            if th.r_th_ja.len() != nd {
                return Err(Error::InvalidParameter(format!(
                    "r_th_ja needs {nd} thermal resistances (K/W)"
                )));
            }
            let mut net = ThermalNetwork::new(nd);
            for (k, r) in th.r_th_ja.iter().enumerate() {
                net.add_resistance(Some(k), None, *r)?;
            }
            let nodes: Vec<usize> = (0..nd).collect();
            let noise = template.loss_noise(opts);
            let coupled = |solve: &mut Solve<'_>, opts: &PeriodicOptions, last: &mut Option<_>| {
                solve_network_coupled(
                    &net,
                    &nodes,
                    |t| {
                        // Temperatures that moved by less than the noise of the losses: the last pass holds.
                        if let Some((t_last, s)) = last.as_ref() {
                            let moved = |(a, b): (&f64, &f64)| (a - b).abs();
                            let rise = t.iter().map(|t| (t - th.t_ambient).abs());
                            let moved = t.iter().zip(t_last).map(moved).fold(0.0, f64::max);
                            if moved <= noise * rise.fold(0.0, f64::max) {
                                return Ok(device_losses(s));
                            }
                        }
                        let s = solve(t, opts)?;
                        let p = device_losses(&s);
                        *last = Some((t.to_vec(), s));
                        Ok(p)
                    },
                    th.t_ambient,
                    &th.options,
                )
                .map(|r| r.iterations)
            };
            let search = template.search_options(opts);
            match search.map(|o| coupled(&mut solve, &o, &mut last)) {
                None => coupled(&mut solve, opts, &mut last)?,
                Some(Err(Error::Cancelled)) => return Err(Error::Cancelled),
                // The caller gets the error of a run with its own step, if there is one.
                Some(Err(_)) => {
                    last = None;
                    coupled(&mut solve, opts, &mut last)?
                }
                Some(Ok(iterations)) => {
                    let t = last.take().map_or_else(Vec::new, |(t, _)| t);
                    let s = solve(&t, opts)?;
                    let p = device_losses(&s);
                    let off = (p.iter().zip(&th.r_th_ja))
                        .zip(&t)
                        .map(|((p, r), t)| (th.t_ambient + r * p - t).abs());
                    if off.fold(0.0, f64::max) <= th.options.tol.max(SEARCH_TOL) {
                        last = Some((t, s));
                        iterations + 1
                    } else {
                        coupled(&mut solve, opts, &mut last)?
                    }
                }
            }
        }
    };
    // The last pass is at temperatures within `tol` of the fixed point; reporting these keeps
    // losses and T_j of one simulation together and saves another steady state.
    let (t_final, (tc, solution, losses, element_losses)) =
        last.ok_or(Error::NoConvergence { iterations: 0 })?;
    let w = &solution.waveforms;
    let element_power = tc
        .circuit
        .elements
        .iter()
        .enumerate()
        .map(|(j, e)| {
            Ok(ElementPower {
                name: e.name.clone(),
                p: w.average_power(&tc.circuit, j, 0.0, tc.period)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(PeriodicResult {
        template: tc,
        solution,
        losses,
        t_j: t_final,
        thermal_iterations,
        element_power,
        element_losses,
    })
}

/// Total loss in W of every device.
fn device_losses(s: &Solved) -> Vec<f64> {
    s.2.devices.iter().map(|d| d.losses.total()).collect()
}

/// Adds the average power `p` in W of the element `element` of the device `device` to its switching or
/// reverse-recovery loss.
fn add_energy(
    losses: &mut CircuitLosses,
    elements: &mut [ElementLosses],
    device: usize,
    element: &str,
    p: f64,
    recovery: bool,
) -> Result<()> {
    if !p.is_finite() {
        return Err(Error::NonFinite(format!(
            "switching loss of {element}: {p} W"
        )));
    }
    let el = elements
        .iter_mut()
        .find(|x| x.element == element)
        .ok_or_else(|| Error::InvalidParameter(format!("no element {element}")))?;
    losses.devices[device].losses.switching += p;
    *if recovery {
        &mut el.reverse_recovery
    } else {
        &mut el.switching
    } += p;
    Ok(())
}

/// `x` finite and > 0 (`positive`) or ≥ 0, else [`Error::InvalidParameter`] naming it.
fn check(name: &str, x: f64, positive: bool, unit: &str) -> Result<()> {
    let ok = x.is_finite() && if positive { x > 0.0 } else { x >= 0.0 };
    if ok {
        Ok(())
    } else {
        let r = if positive { "> 0" } else { ">= 0" };
        Err(Error::InvalidParameter(format!(
            "{name} = {x} {unit} must be finite and {r}"
        )))
    }
}

/// Complementary gate signals with duty `duty`, `f_sw` (Hz) and dead time `t_dead` (s).
fn leg_gates(f_sw: f64, duty: f64, t_dead: f64) -> (Pwm, Pwm) {
    let hs = Pwm {
        t_dead,
        ..Pwm::new(f_sw, duty)
    };
    let ls = hs.complement();
    (hs, ls)
}

/// Removes nodes that no element uses and renumbers the rest.
fn prune_nodes(c: &mut Circuit) {
    let n = c.nodes.len();
    let mut used = vec![false; n + 1];
    used[0] = true;
    for e in &c.elements {
        used[e.a.0] = true;
        used[e.b.0] = true;
    }
    let mut map = vec![0; n + 1];
    let mut names = Vec::new();
    for k in 1..=n {
        if used[k] {
            names.push(c.nodes[k - 1].clone());
            map[k] = names.len();
        }
    }
    for e in &mut c.elements {
        e.a = NodeId(map[e.a.0]);
        e.b = NodeId(map[e.b.0]);
    }
    c.nodes = names;
}
