//! Electrical circuits: netlist, modified nodal analysis (MNA), DC operating point and
//! fixed-step transient analysis.
//!
//! - [`Circuit`]: named nodes plus ground and a list of [`Element`]s.
//! - [`Circuit::dc_operating_point`]: capacitors open, inductors shorted.
//! - [`Circuit::transient`]: backward Euler for the first step, then trapezoidal or BDF2
//!   ([`IntegrationMethod`]) with a fixed step h.
//!
//! **MNA formulation** (Ho, Ruehli, Brennan, "The modified nodal approach to network analysis",
//! IEEE Trans. Circuits Syst. 22(6), 1975): the unknowns are the node voltages (V, ground
//! excluded) followed by one branch current (A) per voltage source, inductor and transformer
//! winding, in element order. Reactive elements become companion models per step (Vlach & Singhal, *Computer Methods
//! for Circuit Analysis and Design*, 2nd ed., ch. 13).
//!
//! **Assembly is separated from solving.** Each element stamps itself (`stamp_dc`,
//! `stamp_transient(h, method)` for the matrix, `stamp_rhs` for the right-hand side) into an
//! `MnaSystem` with a sparse matrix; an LU solves it (dense with partial pivoting below 8
//! unknowns, otherwise a KLU-style sparse LU whose fill-reducing ordering is computed once per
//! sparsity pattern, `lu` and `sparse` modules) and its factors are reused for every step
//! while h, the method and the topology are unchanged.
//!
//! - [`Circuit::transient_coupled`]: the fixed-step transient with external n-port devices
//!   given as per-step Thevenin companions ([`CompanionDevice`], e.g. a field region of
//!   `jouleon-fem2d`, module `coupled`).
//! - [`Circuit::switching_transient`]: adaptive-step transient of circuits with controlled
//!   switches ([`ElementKind::Switch`], gate from a [`Pwm`]) and diodes ([`ElementKind::Diode`]),
//!   with switching events (module `switching`); [`losses`] turns its waveforms into device
//!   losses. [`ElementKind::Igbt`] is a forward-only gated switch; [`Pwm::sine`] gives
//!   regular-sampled sine PWM.
//! - [`periodic_steady_state`]: periodic steady state of a switched circuit by brute-force
//!   period integration or Newton shooting (module `shooting`); [`templates`] builds buck,
//!   half-bridge and B6 circuits and [`templates::simulate_periodic`] returns their losses
//!   with optional electro-thermal coupling.
//! - Long mode-3 runs take a progress observer (`*_observed` variants, [`Progress`],
//!   [`Control::Stop`] → [`Error::Cancelled`]); [`Circuit::switching_dc_state`] gives the DC
//!   operating point as start state; [`waveform`] holds the pure post-processing (ringdown
//!   measure, min/max decimation) that every interface uses.
//!
//! - [`ElementKind::Transformer`] with [`ElementKind::Winding`]s (module [`transformer`]):
//!   a multi-winding transformer (2 to [`MAX_WINDINGS`] windings) with magnetizing
//!   inductance, leakage and resistance per winding, stamped through its inductance matrix;
//!   [`transformer_losses`] gives the copper and core losses from switching waveforms.
//!
//! **Extending the element set.** [`ElementKind`] is a `#[non_exhaustive]` enum: a new element
//! kind (ideal switch, diode with state changes) is a new variant plus its arms in the three
//! stamp functions of `stamp.rs`. Elements whose stamp depends on a discrete state will add that
//! state to the factorisation key in `analysis.rs`, so a state change triggers a
//! refactorisation.
//!
//! Sign conventions: an element current flows from its first terminal `a` through the element
//! to its second terminal `b`. A voltage source that delivers power therefore
//! has a negative branch current (SPICE convention).

mod analysis;
pub mod coupled;
pub mod electro_thermal;
pub mod losses;
pub(crate) mod lu;
mod shooting;
pub mod signal_expr;
pub(crate) mod sparse;
mod stamp;
mod switching;
pub mod templates;
pub mod transformer;
pub mod waveform;

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

pub use analysis::{
    InitialCondition, IntegrationMethod, OperatingPoint, TransientOptions, TransientResult,
};
pub use coupled::{
    CompanionDevice, CoupledDevice, CoupledTransientResult, Linearization, MAX_NEWTON_ITERATIONS,
};
pub use shooting::{
    periodic_steady_state, periodic_steady_state_observed, PeriodicMode, PeriodicOptions,
    PeriodicSolution, MAX_LINE_SEARCH,
};
pub use switching::{
    Control, Progress, Pwm, SineModulation, SwitchingEvent, SwitchingOptions, SwitchingResult,
    INTERPOLATION_POINTS, INTERPOLATION_SPACING_RATIO, MAX_EVENT_REFINEMENTS, MAX_SWITCHING_STEPS,
    SDIRK_STAGES, TRAPEZOIDAL_RETRY_STEPS,
};
pub use transformer::{
    transformer_losses, TransformerCore, TransformerLosses, TransformerWinding,
    TransformerWindingLoss, CORE_LOSS_SUBSAMPLES, MAX_WINDINGS,
};
pub use waveform::Waveform;

/// A circuit node. `NodeId(0)` is ground (0 V); `NodeId(k)` for k ≥ 1 is the k-th node added
/// with [`Circuit::add_node`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NodeId(pub usize);

impl NodeId {
    /// The reference node (ground), 0 V.
    pub const GROUND: NodeId = NodeId(0);
}

/// What a two-terminal [`Element`] is, with its parameters.
///
/// Non-exhaustive: later tasks add switches and diodes (see the module docs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ElementKind {
    /// Resistor `r` (Ω, finite, > 0).
    Resistor { r: f64 },
    /// Capacitor `c` (F, finite, > 0); `v0` (V) is v_a − v_b at t = 0 for
    /// [`InitialCondition::Elements`].
    Capacitor { c: f64, v0: f64 },
    /// Inductor `l` (H, finite, > 0); `i0` (A) is its current a → b at t = 0 for
    /// [`InitialCondition::Elements`].
    Inductor { l: f64, i0: f64 },
    /// Independent voltage source: v_a − v_b = waveform(t) (V).
    VoltageSource(Waveform),
    /// Independent current source: waveform(t) (A) flows from `a` through the source into `b`.
    CurrentSource(Waveform),
    /// Controlled switch from `a` to `b`, piecewise linear: on-state resistance `r_on`
    /// (Ω, finite, ≥ 0; 0 is an ideal short, stamped as the branch equation v_a − v_b = 0, not
    /// as a conductance), off-state resistance `r_off` (Ω, finite, > `r_on`). On while the
    /// `gate` signal is high. Only [`Circuit::switching_transient`] simulates it.
    Switch { r_on: f64, r_off: f64, gate: Pwm },
    /// Diode, anode `a`, cathode `b`, piecewise linear: on v_ak = `v_f0` + `r_on`·i (V, finite,
    /// ≥ 0; Ω, finite, ≥ 0, 0 is ideal), off i = v_ak / `r_off` (Ω, finite, > `r_on`). Turns on
    /// when v_ak exceeds `v_f0`, off when its current becomes negative. Only
    /// [`Circuit::switching_transient`] simulates it.
    Diode { r_on: f64, r_off: f64, v_f0: f64 },
    /// Unidirectional controlled switch (IGBT-like), collector `a`, emitter `b`, piecewise
    /// linear: on v_ce = `v_ce0` + `r_on`·i (V, finite, ≥ 0; Ω, finite, ≥ 0, 0 is ideal), off
    /// i = v_ce / `r_off` (Ω, finite, > `r_on`). It conducts only forward (a → b) and only
    /// while the `gate` signal is high: a gated diode. With the gate high it turns on when
    /// v_ce exceeds `v_ce0` and off when its current becomes negative; a falling gate edge
    /// turns it off. Reverse current needs an antiparallel [`ElementKind::Diode`]. Only
    /// [`Circuit::switching_transient`] simulates it.
    Igbt {
        /// On-state slope resistance r_on in Ω.
        r_on: f64,
        /// Off-state resistance r_off in Ω.
        r_off: f64,
        /// On-state threshold voltage V_CE0 in V.
        v_ce0: f64,
        /// Gate signal.
        gate: Pwm,
    },
    /// Winding 1 of a multi-winding transformer, from its dotted terminal `a` to `b`, which
    /// also carries the magnetizing inductance and the optional core data. Windings 2 … 4
    /// are [`ElementKind::Winding`] elements that name this element (module `transformer`).
    ///
    /// Model (per winding k, current i_k from `a` through the winding to `b`, i.e. into the
    /// dot): v_k = R_k·i_k + L_σk·di_k/dt + (N_k/N_1)·L_m·di_m/dt with the magnetizing
    /// current referred to winding 1 i_m = Σ_j (N_j/N_1)·i_j; i.e. the inductance matrix
    /// L_kj = L_m·n_k·n_j + δ_kj·L_σk, n_k = N_k/N_1 (ideal coupling of the magnetizing
    /// inductances, k = 1, plus explicit leakage). Only [`Circuit::transient`],
    /// [`Circuit::transient_coupled`], [`Circuit::switching_transient`] and the analyses
    /// built on them simulate it; [`Circuit::dc_operating_point`] sees R_1 (a short for
    /// R_1 = 0).
    Transformer {
        /// Turns N_1 of winding 1 (finite, > 0). Only the ratios N_k/N_1 enter the circuit;
        /// N_1 sets the flux density B = L_m·i_m/(N_1·A_e) of the core loss.
        turns: f64,
        /// Magnetizing inductance L_m referred to winding 1, in H (finite, > 0).
        l_m: f64,
        /// Winding resistance R_1 in Ω (finite, ≥ 0).
        r: f64,
        /// Leakage inductance L_σ1 in H (finite, > 0).
        l_leak: f64,
        /// Winding current i_1 (A, a → b) at t = 0 for [`InitialCondition::Elements`].
        i0: f64,
        /// Core data for the core loss (iGSE of the magnetizing flux), `None` for none.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        core: Option<TransformerCore>,
    },
    /// Winding k ≥ 2 of the transformer element called `transformer`
    /// ([`ElementKind::Transformer`]), from its dotted terminal `a` to `b`; the element must
    /// come after its transformer element, at most three windings per transformer.
    Winding {
        /// Name of the [`ElementKind::Transformer`] element (winding 1) of this winding.
        transformer: String,
        /// Turns N_k (finite, > 0).
        turns: f64,
        /// Winding resistance R_k in Ω (finite, ≥ 0).
        r: f64,
        /// Leakage inductance L_σk in H (finite, > 0).
        l_leak: f64,
        /// Winding current i_k (A, a → b) at t = 0 for [`InitialCondition::Elements`].
        i0: f64,
    },
}

/// A two-terminal circuit element between nodes `a` and `b`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Element {
    /// Name, unique within the circuit and non-empty.
    pub name: String,
    /// First terminal.
    pub a: NodeId,
    /// Second terminal (different from `a`).
    pub b: NodeId,
    /// Kind and parameters.
    pub kind: ElementKind,
}

impl Element {
    /// True if the element has an MNA branch-current unknown (voltage sources, inductors,
    /// transformer windings).
    pub fn has_branch_current(&self) -> bool {
        matches!(
            self.kind,
            ElementKind::VoltageSource(_)
                | ElementKind::Inductor { .. }
                | ElementKind::Transformer { .. }
                | ElementKind::Winding { .. }
        )
    }

    /// True for the windings of a transformer ([`ElementKind::Transformer`] and
    /// [`ElementKind::Winding`]).
    pub fn is_winding(&self) -> bool {
        matches!(
            self.kind,
            ElementKind::Transformer { .. } | ElementKind::Winding { .. }
        )
    }

    /// Winding resistance R_k (Ω) and initial current i0 (A) of a transformer winding.
    pub(crate) fn winding_r_i0(&self) -> Option<(f64, f64)> {
        match &self.kind {
            ElementKind::Transformer { r, i0, .. } | ElementKind::Winding { r, i0, .. } => {
                Some((*r, *i0))
            }
            _ => None,
        }
    }

    /// True for the reactive state elements: capacitors, inductors, transformer windings.
    pub(crate) fn is_state(&self) -> bool {
        matches!(
            self.kind,
            ElementKind::Capacitor { .. } | ElementKind::Inductor { .. }
        ) || self.is_winding()
    }

    /// Initial state of a state element: `v0` (V) of a capacitor, `i0` (A) of an inductor
    /// or winding.
    pub(crate) fn initial_state(&self) -> Option<f64> {
        match &self.kind {
            ElementKind::Capacitor { v0, .. } => Some(*v0),
            ElementKind::Inductor { i0, .. } => Some(*i0),
            _ => self.winding_r_i0().map(|(_, i0)| i0),
        }
    }

    fn validate(&self) -> Result<()> {
        let name = &self.name;
        let check = |p: &str, v: f64, positive: bool, unit: &str| {
            if v.is_finite() && (!positive || v > 0.0) {
                return Ok(());
            }
            let range = if positive { " and > 0" } else { "" };
            Err(Error::InvalidParameter(format!(
                "{name}.{p} must be finite{range} {unit}"
            )))
        };
        match &self.kind {
            ElementKind::Resistor { r } => check("r", *r, true, "Ω"),
            ElementKind::Capacitor { c, v0 } => {
                check("c", *c, true, "F").and(check("v0", *v0, false, "V"))
            }
            ElementKind::Inductor { l, i0 } => {
                check("l", *l, true, "H").and(check("i0", *i0, false, "A"))
            }
            ElementKind::VoltageSource(w) | ElementKind::CurrentSource(w) => w.validate(name),
            ElementKind::Switch { r_on, r_off, gate } => {
                check_switched(name, *r_on, *r_off)?;
                gate.validate(name)
            }
            ElementKind::Diode { r_on, r_off, v_f0 } => {
                check_switched(name, *r_on, *r_off)?;
                if v_f0.is_finite() && *v_f0 >= 0.0 {
                    Ok(())
                } else {
                    Err(Error::InvalidParameter(format!(
                        "{name}.v_f0 must be finite and >= 0 V"
                    )))
                }
            }
            ElementKind::Igbt {
                r_on,
                r_off,
                v_ce0,
                gate,
            } => {
                check_switched(name, *r_on, *r_off)?;
                if !(v_ce0.is_finite() && *v_ce0 >= 0.0) {
                    return Err(Error::InvalidParameter(format!(
                        "{name}.v_ce0 must be finite and >= 0 V"
                    )));
                }
                gate.validate(name)
            }
            ElementKind::Transformer {
                turns,
                l_m,
                r,
                l_leak,
                i0,
                core,
            } => {
                check("turns", *turns, true, "(dimensionless)")?;
                check("l_m", *l_m, true, "H")?;
                check_winding(name, *r, *l_leak, *i0)?;
                match core {
                    Some(core) => core.validate(name),
                    None => Ok(()),
                }
            }
            ElementKind::Winding {
                transformer,
                turns,
                r,
                l_leak,
                i0,
            } => {
                if transformer.is_empty() {
                    return Err(Error::InvalidParameter(format!(
                        "{name}.transformer must name a transformer element"
                    )));
                }
                check("turns", *turns, true, "(dimensionless)")?;
                check_winding(name, *r, *l_leak, *i0)
            }
        }
    }

    /// True for switches, IGBTs and diodes (elements with a discrete on/off state).
    pub fn is_switched(&self) -> bool {
        matches!(
            self.kind,
            ElementKind::Switch { .. } | ElementKind::Diode { .. } | ElementKind::Igbt { .. }
        )
    }

    /// The gate signal of a [`ElementKind::Switch`] or [`ElementKind::Igbt`].
    pub fn gate(&self) -> Option<&Pwm> {
        match &self.kind {
            ElementKind::Switch { gate, .. } | ElementKind::Igbt { gate, .. } => Some(gate),
            _ => None,
        }
    }
}

/// Winding resistance `r` (Ω, finite, ≥ 0), leakage `l_leak` (H, finite, > 0), `i0` (A, finite).
fn check_winding(name: &str, r: f64, l_leak: f64, i0: f64) -> Result<()> {
    if !(r.is_finite() && r >= 0.0) {
        return Err(Error::InvalidParameter(format!(
            "{name}.r must be finite and >= 0 Ω"
        )));
    }
    if !(l_leak.is_finite() && l_leak > 0.0) {
        return Err(Error::InvalidParameter(format!(
            "{name}.l_leak must be finite and > 0 H (an ideal transformer needs a small \
             leakage inductance)"
        )));
    }
    if !i0.is_finite() {
        return Err(Error::InvalidParameter(format!(
            "{name}.i0 must be finite A"
        )));
    }
    Ok(())
}

/// `r_on` (Ω) finite and ≥ 0, `r_off` (Ω) finite and > `r_on`.
fn check_switched(name: &str, r_on: f64, r_off: f64) -> Result<()> {
    if !(r_on.is_finite() && r_on >= 0.0) {
        return Err(Error::InvalidParameter(format!(
            "{name}.r_on must be finite and >= 0 Ω"
        )));
    }
    if !(r_off.is_finite() && r_off > r_on) {
        return Err(Error::InvalidParameter(format!(
            "{name}.r_off must be finite and > r_on Ω"
        )));
    }
    Ok(())
}

impl Circuit {
    /// Errors with [`Error::InvalidParameter`] if the circuit has a switch or diode: the
    /// DC and fixed-step analyses do not model them, [`Circuit::switching_transient`] does.
    pub(crate) fn reject_switched(&self) -> Result<()> {
        match self.elements.iter().find(|e| e.is_switched()) {
            Some(e) => Err(Error::InvalidParameter(format!(
                "{}: switches and diodes need Circuit::switching_transient",
                e.name
            ))),
            None => Ok(()),
        }
    }
}

/// A netlist: named nodes plus ground ([`NodeId::GROUND`]) and elements.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Circuit {
    /// Node names; `nodes[k]` names `NodeId(k + 1)`. Unique and non-empty.
    pub nodes: Vec<String>,
    /// Elements in netlist order (this order fixes the branch-current order of the results).
    pub elements: Vec<Element>,
}

impl Circuit {
    /// An empty circuit (ground only).
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a node called `name` and returns its id.
    pub fn add_node(&mut self, name: &str) -> NodeId {
        self.nodes.push(name.to_string());
        NodeId(self.nodes.len())
    }

    /// The id of the node called `name` (ground is not named).
    pub fn node(&self, name: &str) -> Option<NodeId> {
        self.nodes
            .iter()
            .position(|n| n == name)
            .map(|k| NodeId(k + 1))
    }

    /// Number of non-ground nodes.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Adds element `name` of `kind` between `a` and `b`.
    pub fn add(&mut self, name: &str, a: NodeId, b: NodeId, kind: ElementKind) -> &mut Self {
        let name = name.to_string();
        self.elements.push(Element { name, a, b, kind });
        self
    }

    /// Adds a resistor `r` (Ω) between `a` and `b`.
    pub fn resistor(&mut self, name: &str, a: NodeId, b: NodeId, r: f64) -> &mut Self {
        self.add(name, a, b, ElementKind::Resistor { r })
    }

    /// Adds a capacitor `c` (F) between `a` and `b` with initial voltage `v0` (V).
    pub fn capacitor(&mut self, name: &str, a: NodeId, b: NodeId, c: f64, v0: f64) -> &mut Self {
        self.add(name, a, b, ElementKind::Capacitor { c, v0 })
    }

    /// Adds an inductor `l` (H) from `a` to `b` with initial current `i0` (A).
    pub fn inductor(&mut self, name: &str, a: NodeId, b: NodeId, l: f64, i0: f64) -> &mut Self {
        self.add(name, a, b, ElementKind::Inductor { l, i0 })
    }

    /// Adds a voltage source v_a − v_b = `w(t)` (V).
    pub fn voltage_source(&mut self, name: &str, a: NodeId, b: NodeId, w: Waveform) -> &mut Self {
        self.add(name, a, b, ElementKind::VoltageSource(w))
    }

    /// Adds a current source: `w(t)` (A) flows from `a` through the source into `b`.
    pub fn current_source(&mut self, name: &str, a: NodeId, b: NodeId, w: Waveform) -> &mut Self {
        self.add(name, a, b, ElementKind::CurrentSource(w))
    }

    /// Adds a controlled switch from `a` to `b` (`r_on`, `r_off` in Ω), on while `gate` is high.
    pub fn switch(
        &mut self,
        name: &str,
        a: NodeId,
        b: NodeId,
        r_on: f64,
        r_off: f64,
        gate: Pwm,
    ) -> &mut Self {
        self.add(name, a, b, ElementKind::Switch { r_on, r_off, gate })
    }

    /// Adds a diode from `anode` to `cathode` (`r_on`, `r_off` in Ω, `v_f0` in V).
    pub fn diode(
        &mut self,
        name: &str,
        anode: NodeId,
        cathode: NodeId,
        r_on: f64,
        r_off: f64,
        v_f0: f64,
    ) -> &mut Self {
        self.add(
            name,
            anode,
            cathode,
            ElementKind::Diode { r_on, r_off, v_f0 },
        )
    }

    /// Adds a MOSFET as a switch `name` from `drain` to `source` (`r_on`, `r_off` in Ω, gate
    /// `gate`) plus its antiparallel body diode `"{name}.body"` (anode = source, cathode =
    /// drain; `body_r_on` in Ω, `body_v_f0` in V, off-state resistance `r_off`).
    #[allow(clippy::too_many_arguments)]
    pub fn mosfet(
        &mut self,
        name: &str,
        drain: NodeId,
        source: NodeId,
        r_on: f64,
        r_off: f64,
        gate: Pwm,
        body_r_on: f64,
        body_v_f0: f64,
    ) -> &mut Self {
        self.switch(name, drain, source, r_on, r_off, gate);
        let body = format!("{name}.body");
        self.diode(&body, source, drain, body_r_on, r_off, body_v_f0)
    }

    /// Adds an IGBT `name` from `collector` to `emitter` ([`ElementKind::Igbt`]: `v_ce0` in V,
    /// `r_on`, `r_off` in Ω, gate `gate`) plus its antiparallel freewheeling diode
    /// `"{name}.diode"` (anode = emitter, cathode = collector; `diode_v_f0` in V,
    /// `diode_r_on` in Ω, off-state resistance `r_off`).
    #[allow(clippy::too_many_arguments)]
    pub fn igbt(
        &mut self,
        name: &str,
        collector: NodeId,
        emitter: NodeId,
        v_ce0: f64,
        r_on: f64,
        r_off: f64,
        gate: Pwm,
        diode_v_f0: f64,
        diode_r_on: f64,
    ) -> &mut Self {
        self.add(
            name,
            collector,
            emitter,
            ElementKind::Igbt {
                r_on,
                r_off,
                v_ce0,
                gate,
            },
        );
        let d = format!("{name}.diode");
        self.diode(&d, emitter, collector, diode_r_on, r_off, diode_v_f0)
    }

    /// Adds a transformer `name` with magnetizing inductance `l_m` (H, referred to winding 1)
    /// and 2 to [`MAX_WINDINGS`] `windings` (terminals, turns, resistance, leakage, initial
    /// current; terminal `a` is the dotted end), plus optional `core` data for the core loss.
    /// Winding 1 becomes the [`ElementKind::Transformer`] element `name`, winding k ≥ 2 the
    /// [`ElementKind::Winding`] element `"{name}.{k}"` (e.g. `T1.2`). A centre-tapped winding
    /// is two windings that share the tap node. The count and the parameters are checked by
    /// [`Circuit::validate`] (and every analysis), not here.
    pub fn transformer(
        &mut self,
        name: &str,
        l_m: f64,
        windings: &[TransformerWinding],
        core: Option<TransformerCore>,
    ) -> &mut Self {
        for (k, w) in windings.iter().enumerate() {
            if k == 0 {
                self.add(
                    name,
                    w.a,
                    w.b,
                    ElementKind::Transformer {
                        turns: w.turns,
                        l_m,
                        r: w.r,
                        l_leak: w.l_leak,
                        i0: w.i0,
                        core: core.clone(),
                    },
                );
            } else {
                self.add(
                    &format!("{name}.{}", k + 1),
                    w.a,
                    w.b,
                    ElementKind::Winding {
                        transformer: name.to_string(),
                        turns: w.turns,
                        r: w.r,
                        l_leak: w.l_leak,
                        i0: w.i0,
                    },
                );
            }
        }
        self
    }

    /// Checks names (unique, non-empty), node references, distinct terminals and element
    /// parameters. Errors are [`Error::InvalidParameter`] naming the parameter and its range.
    pub fn validate(&self) -> Result<()> {
        let invalid = |m: String| Err(Error::InvalidParameter(m));
        // Names seen so far (a set: the check is O(n log n), not quadratic, in the circuit size).
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for (k, n) in self.nodes.iter().enumerate() {
            if n.is_empty() || !seen.insert(n) {
                return invalid(format!("nodes[{k}] must be a non-empty, unique name"));
            }
        }
        seen.clear();
        for (k, e) in self.elements.iter().enumerate() {
            let name = &e.name;
            if name.is_empty() || !seen.insert(name) {
                return invalid(format!("elements[{k}].name must be non-empty and unique"));
            }
            for n in [e.a, e.b] {
                if n.0 > self.nodes.len() {
                    return invalid(format!(
                        "{name}: node {} must be in [0, {}]",
                        n.0,
                        self.nodes.len()
                    ));
                }
            }
            if e.a == e.b {
                return invalid(format!("{name}: terminals must be different nodes"));
            }
            e.validate()?;
        }
        transformer::validate_groups(self)
    }
}
