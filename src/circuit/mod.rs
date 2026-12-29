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
//! - [`Circuit::switching_transient_controlled`]: the switching transient in closed loop. The
//!   caller's [`Controller`] reads voltages and currents at sampling instants and when a comparator
//!   changes, and sets duty cycles, frequencies, phase shifts or switch states (module [`control`]:
//!   sampling, computation delay, PWM).
//! - [`ElementKind::Thyristor`] with the firing pulses of [`Pwm::firing`] and the check of its turn-off
//!   time (module [`thyristor`]).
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
//! - [`Circuit::ac_analysis`] (module [`ac`]): sinusoidal steady state of a linear circuit over
//!   the frequency.
//!
//! - Non-linear reactive elements (module [`reactive`]): [`ElementKind::SaturableInductor`] with a
//!   flux linkage ψ(i) and [`ElementKind::NonlinearCapacitor`] with a charge q(v), both as tables.
//!   The switching transient integrates flux and charge.
//!
//! - Controlled elements for amplifiers and signal chains: [`ElementKind::Vcvs`],
//!   [`ElementKind::Vccs`] and the ideal operational amplifier [`ElementKind::OpAmp`]
//!   (nullor); [`Circuit::op_amp_single_pole`] builds an amplifier with finite gain and one
//!   pole from them. They name two more nodes (control nodes, inputs) and are simulated by
//!   every analysis. Stamps (Ho, Ruehli, Brennan 1975; Vlach & Singhal, 2nd ed., ch. 4):
//!   a VCVS has a branch current and the row v_a − v_b − gain·(v_cp − v_cn) = 0; a VCCS
//!   adds ±g_m to the KCL rows of its terminals in the columns of its control nodes; the
//!   ideal amplifier has its output current as branch unknown and the row v_p − v_n = 0.
//!   Limits: no supply rails (no output limit, no slew rate); a VCVS and an amplifier output
//!   are voltage sources and the two inputs of an ideal amplifier a short for the loop rules
//!   of the transient analyses (see [`ElementKind::Vcvs`] and [`ElementKind::OpAmp`]).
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

pub mod ac;
mod analysis;
pub mod control;
pub mod control_design;
pub mod coupled;
mod cutset;
pub mod detailed;
pub mod electro_thermal;
pub mod frequency_response;
pub mod losses;
pub(crate) mod lu;
pub(crate) mod monodromy;
pub mod operating_points;
pub mod reactive;
#[cfg(test)]
mod roundoff_tests;
mod shooting;
pub mod signal_expr;
pub(crate) mod sparse;
mod stamp;
mod step_map;
pub mod step_response;
mod switching;
pub mod templates;
pub mod thermal_run;
pub mod thyristor;
pub mod transformer;
pub mod waveform;

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

pub use ac::{log_frequencies, AcResult, AcSource, Complex};
pub use analysis::{
    InitialCondition, IntegrationMethod, OperatingPoint, TransientOptions, TransientResult,
};
pub use control::{
    Comparator, ComparatorEdge, ComparatorLevel, ControlLoop, ControlSample, ControlSignal,
    ControlTrace, ControlledResult, Controller, DriveKind, DriveOutput, DutyOutput,
    MAX_PERIODS_PER_SAMPLE,
};
pub use control_design::{
    ControlDesign, ControlGains, ControlLaw, ControlPlant, DesignTarget, LoopFigures, PlantKind,
};
pub use coupled::{
    CompanionDevice, CoupledDevice, CoupledTransientResult, Linearization, MAX_NEWTON_ITERATIONS,
};
pub use reactive::ReactiveCurve;
pub use shooting::{
    periodic_steady_state, periodic_steady_state_observed, PeriodicMode, PeriodicOptions,
    PeriodicSolution, MAX_FD_STATES, MAX_LINE_SEARCH,
};
pub use step_response::{step_response, StepFigures, StepWindow};
pub use switching::{
    Control, Progress, Pwm, Recording, SineModulation, SwitchingEvent, SwitchingOptions,
    SwitchingResult, INTERPOLATION_POINTS, INTERPOLATION_SPACING_RATIO, MAX_EVENT_REFINEMENTS,
    MAX_RECORDED_VALUES, MAX_SWITCHING_STEPS, SDIRK_STAGES, TRAPEZOIDAL_RETRY_STEPS,
};
pub use transformer::{
    transformer_losses, TransformerCore, TransformerLosses, TransformerWinding,
    TransformerWindingLoss, CORE_LOSS_SUBSAMPLES, MAX_WINDINGS,
};
pub use waveform::Waveform;

/// Transconductance in S of the input stage of [`Circuit::op_amp_single_pole`]. It sets the
/// impedance level of the internal node only (R = A_OL/g_m, C = g_m/(2π·GBW)).
pub const OP_AMP_GM: f64 = 1e-3;

/// Parameters of the single-pole operational amplifier of [`Circuit::op_amp_single_pole`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OpAmpModel {
    /// DC open-loop gain A_OL (dimensionless, V/V; finite, > 0).
    pub a_ol: f64,
    /// Gain-bandwidth product GBW in Hz (finite, > 0): the open-loop gain is
    /// A_OL/(1 + j·f·A_OL/GBW), with unity gain at f = GBW for A_OL ≫ 1.
    pub gbw: f64,
    /// Output resistance in Ω (finite, ≥ 0). With 0 Ω the output is an ideal voltage source;
    /// a capacitor directly at it forms a capacitor loop, which
    /// [`Circuit::switching_transient`] solves and [`Circuit::transient`] from
    /// [`InitialCondition::Elements`] rejects as singular.
    pub r_out: f64,
}

/// A circuit node. `NodeId(0)` is ground (0 V); `NodeId(k)` for k ≥ 1 is the k-th node added
/// with [`Circuit::add_node`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NodeId(pub usize);

impl NodeId {
    /// The reference node (ground), 0 V.
    pub const GROUND: NodeId = NodeId(0);
}

/// What a two-terminal [`Element`] is, with its parameters. The controlled elements
/// ([`ElementKind::Vcvs`], [`ElementKind::Vccs`], [`ElementKind::OpAmp`]) name two more
/// nodes, their control nodes, in the kind.
///
/// Non-exhaustive: later tasks add element kinds (see the module docs).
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
    /// Inductor with a flux linkage ψ(i) that is not proportional to the current (saturation):
    /// v_a − v_b = dψ/dt. `flux` is ψ in Wb over the current a → b in A ([`ReactiveCurve`]); `i0` (A)
    /// is the current at t = 0. [`Circuit::switching_transient`] and the analyses built on it
    /// simulate it, integrating the flux; the fixed-step, field-coupled and AC analyses do not
    /// ([`Circuit::linearized`] gives them the inductance at an operating point).
    SaturableInductor {
        /// Flux linkage ψ (Wb) over the current (A).
        flux: ReactiveCurve,
        /// Current a → b in A at t = 0.
        i0: f64,
    },
    /// Capacitor with a charge q(v) that is not proportional to the voltage (class-2 ceramics,
    /// junction capacitances): i = dq/dt. `charge` is q in C over v_a − v_b in V
    /// ([`ReactiveCurve`]); `v0` (V) is the voltage at t = 0. Simulated by the same analyses as
    /// [`ElementKind::SaturableInductor`], integrating the charge.
    NonlinearCapacitor {
        /// Charge q (C) over the voltage v_a − v_b (V).
        charge: ReactiveCurve,
        /// Voltage v_a − v_b in V at t = 0.
        v0: f64,
    },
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
    /// Thyristor, anode `a`, cathode `b`, piecewise linear: on v_ak = `v_t0` + `r_on`·i (V, finite,
    /// ≥ 0; Ω, finite, ≥ 0, 0 is ideal), off i = v_ak / `r_off` (Ω, finite, > `r_on`). With the gate
    /// high it turns on when v_ak exceeds `v_t0`; from then on it conducts without the gate until its
    /// current becomes negative, and blocks. [`Pwm::firing`] gives the gate signal of a line-commutated
    /// converter.
    ///
    /// Limits: no latching and holding current, no recovery charge. A thyristor that gets forward
    /// voltage again before its turn-off time stays off here, a real one would conduct again:
    /// [`thyristor::turn_offs`] finds these cases. A run that starts from given states starts with
    /// blocked thyristors; [`periodic_steady_state`] carries the conducting ones over from period to
    /// period. Only [`Circuit::switching_transient`] simulates it.
    Thyristor {
        /// On-state slope resistance r_T in Ω.
        r_on: f64,
        /// Off-state resistance in Ω.
        r_off: f64,
        /// On-state threshold voltage V_T0 in V.
        v_t0: f64,
        /// Turn-off time t_q in s (finite, ≥ 0): shortest time from the end of the current until forward
        /// voltage may return. 0: not known.
        t_q: f64,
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
    /// Voltage-controlled voltage source (VCVS, SPICE `E`): v_a − v_b = `gain`·(v_cp − v_cn)
    /// with the control nodes `control` = [cp, cn]. No current flows into the control nodes.
    /// It has a branch current (a → b through the source, as for
    /// [`ElementKind::VoltageSource`]: the source delivers power when (v_a − v_b)·i < 0).
    ///
    /// Like an independent voltage source it must not close a loop of only voltage sources,
    /// VCVS and amplifier outputs ([`Error::SingularMatrix`]). A loop of only those and
    /// capacitors is solved by [`Circuit::switching_transient`] when the capacitor voltage
    /// follows from voltage sources and capacitors through the VCVS, e.g. a capacitor across
    /// a VCVS whose control voltage is a source or a capacitor voltage (`switching` module
    /// docs, "Capacitor loops"); not when the control voltage is set by resistors (then put
    /// a resistor in series with the capacitor). [`Circuit::transient`] from
    /// [`InitialCondition::OperatingPoint`] solves both, from
    /// [`InitialCondition::Elements`] it rejects both as singular.
    Vcvs {
        /// Voltage gain (dimensionless, V/V; finite).
        gain: f64,
        /// Control nodes [cp, cn] (different nodes); the control voltage is v_cp − v_cn in V.
        control: [NodeId; 2],
    },
    /// Voltage-controlled current source (VCCS, SPICE `G`): the current
    /// `gm`·(v_cp − v_cn) (A) flows from `a` through the source into `b`, with the control
    /// nodes `control` = [cp, cn]. No current flows into the control nodes.
    Vccs {
        /// Transconductance g_m in S (A/V; finite).
        gm: f64,
        /// Control nodes [cp, cn] (different nodes); the control voltage is v_cp − v_cn in V.
        control: [NodeId; 2],
    },
    /// Ideal operational amplifier (nullor; Vlach & Singhal, 2nd ed., ch. 4): output `a`,
    /// output reference `b` (usually ground), inputs `inputs` = [non-inverting, inverting].
    /// No current flows into the inputs, and the output supplies whatever current makes
    /// v_p − v_n = 0 (infinite gain, no bandwidth limit, no output limit). It has a branch
    /// current (a → b through the amplifier: positive when the output sinks current from the
    /// circuit, negative when it sources current into it).
    ///
    /// The circuit must give the output an influence on the input difference (a feedback
    /// path); without it the system is singular ([`Error::SingularMatrix`]). The model
    /// cannot tell negative from positive feedback: it returns the solution with
    /// v_p = v_n, which a real amplifier reaches only with negative feedback. So
    /// - swapping the two inputs does not change the result;
    /// - a Schmitt trigger or an oscillator comes out at its unstable equilibrium instead of
    ///   switching (a comparator without feedback is singular);
    /// - a rectifier with a single diode in the loop does not rectify: with the diode off the
    ///   amplifier still enforces v_p = v_n through the off-state resistance, with an output
    ///   voltage of v·r_off/R that no supply rail limits. The two-diode form, whose loop is
    ///   closed in both states, works.
    ///
    /// Loop rules: the output is a voltage source and the two inputs are a short between
    /// them (virtual short). A loop of only capacitors and such branches (a differentiator:
    /// source – C – virtual short; a charge amplifier: source – C – virtual short, and C_f
    /// across output and virtual short; a follower with a capacitor at its output) is solved
    /// by [`Circuit::switching_transient`] (`switching` module docs, "Capacitor loops": the
    /// capacitor voltages of the loop follow the source, start values that do not fit are
    /// redistributed at t = 0) and by [`Circuit::transient`] from the operating point;
    /// [`Circuit::transient`] from [`InitialCondition::Elements`] rejects it as singular.
    /// Not solved by the adaptive run: a capacitor at the output of an amplifier whose output
    /// voltage is set by feedback resistors (inverting and non-inverting amplifier with a
    /// load capacitor; the output voltage is then not a voltage law of the loop search), for
    /// which [`Circuit::op_amp_single_pole`] is the model to use, and an inductor as the
    /// only feedback element (its current is forced like by a current source).
    ///
    /// For a finite gain and bandwidth use [`Circuit::op_amp_single_pole`].
    OpAmp {
        /// Input nodes [non-inverting, inverting] (different nodes).
        inputs: [NodeId; 2],
    },
}

impl ElementKind {
    /// True for a capacitor, linear or not.
    pub fn is_capacitor(&self) -> bool {
        matches!(
            self,
            ElementKind::Capacitor { .. } | ElementKind::NonlinearCapacitor { .. }
        )
    }

    /// True for an inductor, linear or not (not for the windings of a transformer).
    pub fn is_inductor(&self) -> bool {
        matches!(
            self,
            ElementKind::Inductor { .. } | ElementKind::SaturableInductor { .. }
        )
    }

    /// The characteristic of a non-linear reactive element: ψ(i) of a
    /// [`ElementKind::SaturableInductor`], q(v) of a [`ElementKind::NonlinearCapacitor`].
    pub fn curve(&self) -> Option<&ReactiveCurve> {
        match self {
            ElementKind::SaturableInductor { flux: c, .. }
            | ElementKind::NonlinearCapacitor { charge: c, .. } => Some(c),
            _ => None,
        }
    }

    /// Incremental inductance (H) of an inductor at the current `x` (A), or capacitance (F) of a
    /// capacitor at the voltage `x` (V); `None` for other kinds.
    pub fn incremental(&self, x: f64) -> Option<f64> {
        match self {
            ElementKind::Capacitor { c: k, .. } | ElementKind::Inductor { l: k, .. } => Some(*k),
            _ => self.curve().map(|c| c.incremental(x)),
        }
    }

    /// Stored energy (J) of an inductor at the current `x` (A) or of a capacitor at the voltage `x`
    /// (V); `None` for other kinds.
    pub fn stored_energy(&self, x: f64) -> Option<f64> {
        match self {
            ElementKind::Capacitor { c: k, .. } | ElementKind::Inductor { l: k, .. } => {
                Some(0.5 * k * x * x)
            }
            _ => self.curve().map(|c| c.energy(x)),
        }
    }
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
    /// transformer windings, voltage-controlled voltage sources, operational amplifiers).
    pub fn has_branch_current(&self) -> bool {
        matches!(
            self.kind,
            ElementKind::VoltageSource(_)
                | ElementKind::Inductor { .. }
                | ElementKind::SaturableInductor { .. }
                | ElementKind::Transformer { .. }
                | ElementKind::Winding { .. }
                | ElementKind::Vcvs { .. }
                | ElementKind::OpAmp { .. }
        )
    }

    /// The control nodes of a controlled element: [cp, cn] of [`ElementKind::Vcvs`] and
    /// [`ElementKind::Vccs`], the inputs [non-inverting, inverting] of
    /// [`ElementKind::OpAmp`].
    pub fn control_nodes(&self) -> Option<[NodeId; 2]> {
        match &self.kind {
            ElementKind::Vcvs { control, .. } | ElementKind::Vccs { control, .. } => Some(*control),
            ElementKind::OpAmp { inputs } => Some(*inputs),
            _ => None,
        }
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
        self.kind.is_capacitor() || self.kind.is_inductor() || self.is_winding()
    }

    /// Initial state of a state element: `v0` (V) of a capacitor, `i0` (A) of an inductor
    /// or winding.
    pub(crate) fn initial_state(&self) -> Option<f64> {
        match &self.kind {
            ElementKind::Capacitor { v0, .. } | ElementKind::NonlinearCapacitor { v0, .. } => {
                Some(*v0)
            }
            ElementKind::Inductor { i0, .. } | ElementKind::SaturableInductor { i0, .. } => {
                Some(*i0)
            }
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
            ElementKind::SaturableInductor { flux: c, i0: x0 }
            | ElementKind::NonlinearCapacitor { charge: c, v0: x0 } => {
                c.validate().map_err(|e| match e {
                    Error::InvalidParameter(m) => Error::InvalidParameter(format!("{name}: {m}")),
                    e => e,
                })?;
                let unit = if self.kind.is_inductor() { "A" } else { "V" };
                check("initial value", *x0, false, unit)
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
            ElementKind::Thyristor {
                r_on,
                r_off,
                v_t0,
                t_q,
                gate,
            } => {
                check_switched(name, *r_on, *r_off)?;
                for (p, v, unit) in [("v_t0", v_t0, "V"), ("t_q", t_q, "s")] {
                    if !(v.is_finite() && *v >= 0.0) {
                        return Err(Error::InvalidParameter(format!(
                            "{name}.{p} must be finite and >= 0 {unit}"
                        )));
                    }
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
            ElementKind::Vcvs { gain, control } => {
                check("gain", *gain, false, "(dimensionless)")?;
                check_control(name, "control", *control)
            }
            ElementKind::Vccs { gm, control } => {
                check("gm", *gm, false, "S")?;
                check_control(name, "control", *control)
            }
            ElementKind::OpAmp { inputs } => check_control(name, "inputs", *inputs),
        }
    }

    /// True for switches, IGBTs, thyristors and diodes (elements with a discrete on/off state).
    pub fn is_switched(&self) -> bool {
        matches!(
            self.kind,
            ElementKind::Switch { .. }
                | ElementKind::Diode { .. }
                | ElementKind::Igbt { .. }
                | ElementKind::Thyristor { .. }
        )
    }

    /// The gate signal of a [`ElementKind::Switch`], [`ElementKind::Igbt`] or
    /// [`ElementKind::Thyristor`].
    pub fn gate(&self) -> Option<&Pwm> {
        match &self.kind {
            ElementKind::Switch { gate, .. }
            | ElementKind::Igbt { gate, .. }
            | ElementKind::Thyristor { gate, .. } => Some(gate),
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

/// The two control nodes of a controlled element must differ (a control voltage between a
/// node and itself is always 0 V).
fn check_control(name: &str, field: &str, nodes: [NodeId; 2]) -> Result<()> {
    if nodes[0] == nodes[1] {
        return Err(Error::InvalidParameter(format!(
            "{name}.{field} must be two different nodes"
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
            None => self.reject_nonlinear(),
        }
    }

    /// Errors with [`Error::InvalidParameter`] if the circuit has a saturable inductor or a
    /// voltage-dependent capacitor.
    pub(crate) fn reject_nonlinear(&self) -> Result<()> {
        match self.elements.iter().find(|e| e.kind.curve().is_some()) {
            Some(e) => Err(Error::InvalidParameter(format!(
                "{}: a saturable inductor or voltage-dependent capacitor needs \
                 Circuit::switching_transient, or Circuit::linearized for its value at an operating \
                 point",
                e.name
            ))),
            None => Ok(()),
        }
    }

    /// The circuit with every saturable inductor and voltage-dependent capacitor replaced by a linear
    /// one with its incremental value at an operating point, which also becomes its initial value: for
    /// small signals around this point (AC analysis, filters, a switching edge).
    ///
    /// `x`: capacitor voltages (V) and inductor and winding currents (A) of all state elements in
    /// element order, as in [`SwitchingResult::state_elements`]; `None` takes the initial values of the
    /// elements.
    ///
    /// Errors: [`Error::InvalidParameter`] if `x` does not have one finite entry per state element.
    pub fn linearized(&self, x: Option<&[f64]>) -> Result<Circuit> {
        let mut c = self.clone();
        let n = self.elements.iter().filter(|e| e.is_state()).count();
        if x.is_some_and(|x| x.len() != n || x.iter().any(|v| !v.is_finite())) {
            return Err(Error::InvalidParameter(format!(
                "the operating point needs {n} finite entries (V or A)"
            )));
        }
        let states = c.elements.iter_mut().filter(|e| e.is_state());
        for (k, e) in states.enumerate() {
            let Some(curve) = e.kind.curve() else {
                continue;
            };
            let x_k = x.map_or(e.initial_state().unwrap_or(0.0), |x| x[k]);
            let slope = curve.incremental(x_k);
            e.kind = if e.kind.is_inductor() {
                ElementKind::Inductor { l: slope, i0: x_k }
            } else {
                ElementKind::Capacitor { c: slope, v0: x_k }
            };
        }
        Ok(c)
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

    /// Adds a saturable inductor with the flux linkage `flux` (Wb over A) from `a` to `b` with
    /// initial current `i0` (A).
    pub fn saturable_inductor(
        &mut self,
        name: &str,
        a: NodeId,
        b: NodeId,
        flux: ReactiveCurve,
        i0: f64,
    ) -> &mut Self {
        self.add(name, a, b, ElementKind::SaturableInductor { flux, i0 })
    }

    /// Adds a voltage-dependent capacitor with the charge `charge` (C over V) between `a` and `b`
    /// with initial voltage `v0` (V).
    pub fn nonlinear_capacitor(
        &mut self,
        name: &str,
        a: NodeId,
        b: NodeId,
        charge: ReactiveCurve,
        v0: f64,
    ) -> &mut Self {
        self.add(name, a, b, ElementKind::NonlinearCapacitor { charge, v0 })
    }

    /// Adds a voltage source v_a − v_b = `w(t)` (V).
    pub fn voltage_source(&mut self, name: &str, a: NodeId, b: NodeId, w: Waveform) -> &mut Self {
        self.add(name, a, b, ElementKind::VoltageSource(w))
    }

    /// Adds a current source: `w(t)` (A) flows from `a` through the source into `b`.
    pub fn current_source(&mut self, name: &str, a: NodeId, b: NodeId, w: Waveform) -> &mut Self {
        self.add(name, a, b, ElementKind::CurrentSource(w))
    }

    /// Adds a voltage-controlled voltage source: v_a − v_b = `gain`·(v_cp − v_cn)
    /// (dimensionless gain, `control` = [cp, cn]; [`ElementKind::Vcvs`]).
    pub fn vcvs(
        &mut self,
        name: &str,
        a: NodeId,
        b: NodeId,
        control: [NodeId; 2],
        gain: f64,
    ) -> &mut Self {
        self.add(name, a, b, ElementKind::Vcvs { gain, control })
    }

    /// Adds a voltage-controlled current source: `gm`·(v_cp − v_cn) (A, `gm` in S) flows
    /// from `a` through the source into `b` (`control` = [cp, cn]; [`ElementKind::Vccs`]).
    pub fn vccs(
        &mut self,
        name: &str,
        a: NodeId,
        b: NodeId,
        control: [NodeId; 2],
        gm: f64,
    ) -> &mut Self {
        self.add(name, a, b, ElementKind::Vccs { gm, control })
    }

    /// Adds an ideal operational amplifier with the output `out` (referred to `reference`,
    /// usually ground) and the inputs `inputs` = [non-inverting, inverting]
    /// ([`ElementKind::OpAmp`]).
    pub fn op_amp(
        &mut self,
        name: &str,
        out: NodeId,
        reference: NodeId,
        inputs: [NodeId; 2],
    ) -> &mut Self {
        self.add(name, out, reference, ElementKind::OpAmp { inputs })
    }

    /// Adds an operational amplifier with finite gain and one pole, built from elements:
    ///
    /// - `{name}.gm`: VCCS that feeds g_m·(v_p − v_n) into the internal node `{name}.x`,
    /// - `{name}.r` and `{name}.c` from that node to `reference`: R = `a_ol`/g_m and
    ///   C = g_m/(2π·`gbw`), so v_x/(v_p − v_n) = A_OL/(1 + s·A_OL/(2π·GBW)),
    /// - `{name}.buf`: VCVS with gain 1 from the internal node to the output (through the
    ///   internal node `{name}.o` and the resistor `{name}.ro` if `r_out` > 0).
    ///
    /// g_m is 1 mS (it sets the impedance level of the internal node only: R = A_OL·1 kΩ).
    /// The open-loop gain is A(s) = A_OL/(1 + s/ω_p) with the pole ω_p = 2π·GBW/A_OL; a
    /// non-inverting amplifier with the feedback factor β has the closed-loop gain
    /// A_OL/(1 + β·A_OL) and the bandwidth f_c = GBW·(β + 1/A_OL) (Sedra & Smith,
    /// *Microelectronic Circuits*, 7th ed., sec. 2.7 and 11.1). With `r_out` > 0 the
    /// feedback network loads the output: with the divider k = R_L/(R_L + r_out) of the
    /// output resistance and the load R_L seen by the output, the gain is
    /// k·A_OL/(1 + β·k·A_OL) and the bandwidth GBW·(β·k + 1/A_OL). No input current, no
    /// offset, no output limit, no slew-rate limit.
    ///
    /// With positive feedback the internal state grows without bound (no output limit): a
    /// transient returns the exponentially growing values and ends with
    /// [`Error::NonFinite`] or [`Error::StepTooSmall`] only when they overflow or the step
    /// control gives up, while the DC operating point returns the unstable equilibrium.
    /// With `r_out` = 0 the output is a VCVS, so the loop rules of [`ElementKind::Vcvs`]
    /// apply (not directly across a capacitor).
    ///
    /// `model`: open-loop gain, gain-bandwidth product and output resistance
    /// ([`OpAmpModel`]). `inputs` = [non-inverting, inverting].
    ///
    /// Errors ([`Error::InvalidParameter`]): a parameter out of range. The node names
    /// `{name}.x` and `{name}.o` must be free ([`Circuit::validate`] reports a duplicate).
    pub fn op_amp_single_pole(
        &mut self,
        name: &str,
        out: NodeId,
        reference: NodeId,
        inputs: [NodeId; 2],
        model: &OpAmpModel,
    ) -> Result<&mut Self> {
        let OpAmpModel { a_ol, gbw, r_out } = *model;
        let positive = |p: &str, v: f64, unit: &str| {
            if v.is_finite() && v > 0.0 {
                Ok(())
            } else {
                Err(Error::InvalidParameter(format!(
                    "{name}.{p} must be finite and > 0 {unit}"
                )))
            }
        };
        positive("a_ol", a_ol, "(dimensionless)")?;
        positive("gbw", gbw, "Hz")?;
        if !(r_out.is_finite() && r_out >= 0.0) {
            return Err(Error::InvalidParameter(format!(
                "{name}.r_out must be finite and >= 0 Ω"
            )));
        }
        let x = self.add_node(&format!("{name}.x"));
        // Current into x: the VCCS current flows from its first terminal into its second.
        self.vccs(&format!("{name}.gm"), reference, x, inputs, OP_AMP_GM);
        self.resistor(&format!("{name}.r"), x, reference, a_ol / OP_AMP_GM);
        let c = OP_AMP_GM / (2.0 * std::f64::consts::PI * gbw);
        self.capacitor(&format!("{name}.c"), x, reference, c, 0.0);
        if r_out > 0.0 {
            let o = self.add_node(&format!("{name}.o"));
            self.vcvs(&format!("{name}.buf"), o, reference, [x, reference], 1.0);
            self.resistor(&format!("{name}.ro"), o, out, r_out);
        } else {
            self.vcvs(&format!("{name}.buf"), out, reference, [x, reference], 1.0);
        }
        Ok(self)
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

    /// Adds a thyristor `name` from `anode` to `cathode` ([`ElementKind::Thyristor`]: `v_t0` in V,
    /// `r_on`, `r_off` in Ω, turn-off time `t_q` in s, gate `gate`).
    /// Antiparallel thyristors (AC controller) need `v_t0` or `r_on` above 0: two ideal ones that conduct at
    /// once leave the split of their current open ([`Error::SingularMatrix`]).
    #[allow(clippy::too_many_arguments)]
    pub fn thyristor(
        &mut self,
        name: &str,
        anode: NodeId,
        cathode: NodeId,
        v_t0: f64,
        r_on: f64,
        r_off: f64,
        t_q: f64,
        gate: Pwm,
    ) -> &mut Self {
        self.add(
            name,
            anode,
            cathode,
            ElementKind::Thyristor {
                r_on,
                r_off,
                v_t0,
                t_q,
                gate,
            },
        )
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
            let control = e.control_nodes().unwrap_or([e.a, e.b]);
            for n in [e.a, e.b, control[0], control[1]] {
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
