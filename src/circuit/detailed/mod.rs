//! Detailed transient of real switching edges: MOSFETs with gate, non-linear capacitances and
//! body-diode recovery (nanoseconds to microseconds).
//!
//! The rest of the circuit engine works with ideal switches ([`super::Circuit::switching_transient`]):
//! an edge has no duration there, and the switching losses come from datasheet energies. This
//! module simulates the edge itself: Miller plateau, dv/dt and di/dt, overshoot and ringing with
//! the stray inductances, reverse recovery, and from them E_on, E_off and E_rec. It solves a
//! small circuit over a short time; it is not a replacement for the ideal-switch run over many
//! periods. The two belong together:
//!
//! - [`DoublePulse`]: double-pulse test of a half bridge ([`DoublePulse::run`]), and
//!   [`DoublePulse::tables`] for the energies on a grid of current, voltage and junction
//!   temperature as [`crate::losses::SwitchingEnergyTable`]. The loss evaluation of the
//!   ideal-switch run ([`super::losses::circuit_losses`]) does not read such tables yet: it scales one
//!   reference energy; a caller interpolates the tables itself;
//! - [`DetailWindow`]: a closer look at an edge of an ideal-switch run. It takes over the
//!   voltages, currents and gate edges of the run at an instant, replaces the ideal switches
//!   by [`MosfetModel`]s and simulates a short window.
//!
//! **Device models** ([`MosfetModel`], [`IgbtModel`], [`DiodeModel`]): parameters that a datasheet gives, see
//! there. Every device sits in a [`DetailedCircuit`] next to the linear elements of a
//! [`Circuit`].
//!
//! **Equations.** Modified nodal analysis as in the rest of the engine. The device capacitances
//! are integrated as charges, i = dq(v)/dt, not as C(v)·dv/dt: the charge that flows in and
//! out is then the same whatever the step (Ward & Dutton, "A charge-oriented model for MOS
//! transistor capacitances", IEEE J. Solid-State Circuits 13(5), 1978).
//!
//! **Integration.** TR-BDF2 (Bank, Coughran, Fichtner, Grosse, Rose & Smith, "Transient
//! simulation of silicon devices and circuits", IEEE Trans. Electron Devices 32(10), 1985) in
//! the form of Hosea & Shampine ("Analysis and implementation of TR-BDF2", Appl. Numer. Math.
//! 20, 1996): a trapezoidal stage to t + γh, γ = 2 − √2, and a BDF2 stage to t + h, both with
//! the diagonal coefficient d = 1 − √2/2, order 2, L-stable, with an embedded formula of order
//! 3 for the error. The first step after the start and after each kink of a source uses the
//! two-stage SDIRK method with the same d (Alexander, SIAM J. Numer. Anal. 14(6), 1977), which
//! does not read the derivatives at the step start. Each stage is solved by Newton-Raphson
//! iterations; a step that does not converge is retaken shorter. The step length follows the
//! filtered error of the capacitor voltages, inductor currents and device voltages, and the
//! error of the stored diode charges.
//!
//! Transformers are the coupled inductors of the rest of the engine (module `transformer`), their
//! winding currents are states like inductor currents. Capacitances between the windings are
//! capacitors in the circuit.
//!
//! **Limits.** No ideal switches in the circuit; sources with finite edges
//! only (no [`super::Waveform::Step`] or [`super::Waveform::Pulse`] edge inside the run);
//! constant junction temperature; no avalanche breakdown (a voltage above the rating is
//! computed, not limited); C_GS does not depend on V_GS; the recovery parameters do not depend
//! on the temperature ([`Recovery`]). A run that starts from a static state which is unstable
//! (small gate resistance with common source inductance) stays there until an edge disturbs it.

mod double_pulse;
mod model;
mod solver;
mod window;

use serde::{Deserialize, Serialize};

use super::{Circuit, Control, NodeId, Progress};
use crate::{Error, Result};

pub use double_pulse::{
    DoublePulse, DoublePulseResult, EdgeFigures, Freewheel, SwitchingTables, CURRENT_LIMIT,
    VOLTAGE_LIMIT,
};
pub use model::{
    transfer_from_points, CapacitanceCurve, CapacitancePoint, DiodeModel, IgbtModel, MosfetModel,
    Recovery, RecoveryPoint,
};
pub use window::{DetailWindow, WindowDevice, WindowDeviceKind, WindowIgbt};

fn bad(m: String) -> Error {
    Error::InvalidParameter(m)
}

/// Gate drive of a MOSFET.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GateDrive {
    /// Driver voltage of the on state in V.
    pub v_on: f64,
    /// Driver voltage of the off state in V (< `v_on`), e.g. −4 for SiC.
    pub v_off: f64,
    /// Turn-on gate resistance outside the device, driver included, in Ω (≥ 0).
    pub r_g_on: f64,
    /// Turn-off gate resistance outside the device, driver included, in Ω (≥ 0).
    pub r_g_off: f64,
    /// Rise and fall time of the driver voltage in s (> 0), a few nanoseconds.
    pub t_edge: f64,
}

impl GateDrive {
    /// Checks the ranges documented on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        if !(self.v_on.is_finite() && self.v_off.is_finite() && self.v_on > self.v_off) {
            return Err(bad("gate drive: v_on must be > v_off, both finite V".into()));
        }
        for (n, r) in [("r_g_on", self.r_g_on), ("r_g_off", self.r_g_off)] {
            if !(r.is_finite() && r >= 0.0) {
                return Err(bad(format!("gate drive: {n} must be finite and >= 0 Ω")));
            }
        }
        if !(self.t_edge.is_finite() && self.t_edge > 0.0) {
            return Err(bad("gate drive: t_edge must be finite and > 0 s".into()));
        }
        Ok(())
    }

    fn level(&self, on: bool) -> f64 {
        if on {
            self.v_on
        } else {
            self.v_off
        }
    }
}

/// Stray inductances of a device package and its gate connection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Package {
    /// Drain inductance in H (≥ 0).
    pub l_d: f64,
    /// Source inductance in H (≥ 0).
    pub l_s: f64,
    /// Inductance of the gate loop in H (≥ 0).
    pub l_g: f64,
    /// The driver returns to a Kelvin source terminal at the chip (4-lead package): `l_s` is not
    /// part of the gate loop. `false`: the driver returns to the source terminal, and di/dt in
    /// `l_s` slows the edges down.
    pub kelvin_source: bool,
}

impl Package {
    /// Checks the ranges documented on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        for (n, l) in [("l_d", self.l_d), ("l_s", self.l_s), ("l_g", self.l_g)] {
            if !(l.is_finite() && l >= 0.0) {
                return Err(bad(format!("package: {n} must be finite and >= 0 H")));
            }
        }
        Ok(())
    }
}

/// Voltage source with a resistance that differs between the on and the off state.
#[derive(Debug, Clone, PartialEq)]
struct GateDriver {
    out: NodeId,
    reference: NodeId,
    /// Total series resistance in the on and in the off state in Ω (> 0).
    r_on: f64,
    r_off: f64,
    start_on: bool,
    /// Command times in s with the new state, increasing.
    edges: Vec<(f64, bool)>,
    /// Kinks (s, V) of the driver voltage.
    points: Vec<(f64, f64)>,
}

impl GateDriver {
    /// Kinks of the driver voltage: a ramp with the full slope from every command on. A command
    /// inside a ramp turns it round at the voltage reached.
    fn ramps(drive: &GateDrive, start_on: bool, edges: &[(f64, bool)]) -> Vec<(f64, f64)> {
        let slope = (drive.v_on - drive.v_off) / drive.t_edge;
        let mut points: Vec<(f64, f64)> = Vec::new();
        let mut target = drive.level(start_on);
        // Voltage and time of the last kink.
        let (mut t0, mut v0) = (f64::NEG_INFINITY, target);
        for &(t, on) in edges {
            let reached = t0 + (target - v0).abs() / slope;
            let v = if t >= reached {
                if v0 != target {
                    points.push((reached, target));
                }
                target
            } else {
                v0 + (target - v0).signum() * slope * (t - t0)
            };
            points.push((t, v));
            (t0, v0, target) = (t, v, drive.level(on));
        }
        if v0 != target {
            points.push((t0 + (target - v0).abs() / slope, target));
        }
        // Two kinks at one instant (a command exactly at the end of a ramp) are one.
        points.dedup_by(|b, a| b.0 <= a.0);
        if points.is_empty() {
            points.push((0.0, target));
        }
        points
    }

    fn points(&self) -> &[(f64, f64)] {
        &self.points
    }

    fn voltage(&self, t: f64) -> f64 {
        let p = &self.points;
        let k = p.partition_point(|&(x, _)| x <= t);
        if k == 0 {
            return p[0].1;
        }
        if k == p.len() {
            return p[k - 1].1;
        }
        let ((t0, v0), (t1, v1)) = (p[k - 1], p[k]);
        v0 + (v1 - v0) * (t - t0) / (t1 - t0)
    }

    fn resistance(&self, t: f64) -> f64 {
        let k = self.edges.partition_point(|e| e.0 <= t);
        let on = k.checked_sub(1).map_or(self.start_on, |k| self.edges[k].1);
        if on {
            self.r_on
        } else {
            self.r_off
        }
    }
}

/// Gate signal of a MOSFET in a detailed run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateSignal {
    /// State at the start of the run.
    pub start_on: bool,
    /// (time in s, new state: true = on), times strictly increasing and not before the start of
    /// the run. The driver ramp starts at that time.
    pub edges: Vec<(f64, bool)>,
}

impl GateSignal {
    /// A gate that stays in the state `on`.
    pub fn constant(on: bool) -> Self {
        Self {
            start_on: on,
            edges: Vec::new(),
        }
    }

    fn validate(&self, name: &str) -> Result<()> {
        let ok = self.edges.iter().all(|e| e.0.is_finite())
            && self.edges.windows(2).all(|w| w[1].0 > w[0].0);
        if ok {
            Ok(())
        } else {
            Err(bad(format!(
                "{name}: gate edges must be finite and strictly increasing s"
            )))
        }
    }
}

/// Electrical state of a device at the start of a run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct DeviceStart {
    /// Drain-source voltage of the chip in V (cathode-anode for a diode).
    pub v_ds: f64,
    /// Drain current in A (cathode current for a diode, negative when it conducts). It sets the
    /// start currents of the package inductances.
    pub i_d: f64,
    /// Current of the body diode (or of the diode) in A, ≥ 0: its stored charge is τ·i.
    pub i_body: f64,
}

#[derive(Debug, Clone, PartialEq)]
enum DeviceKind {
    Mosfet {
        drain: NodeId,
        gate: NodeId,
        source: NodeId,
        model: Box<MosfetModel>,
    },
    Igbt {
        collector: NodeId,
        gate: NodeId,
        emitter: NodeId,
        model: Box<IgbtModel>,
    },
    Diode {
        anode: NodeId,
        cathode: NodeId,
        model: DiodeModel,
    },
}

/// Voltages (V) and diode current (A) at the start.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ChipStart {
    v_gs: f64,
    v_ds: f64,
    i_body: f64,
    /// Current of the transistor itself.
    i_on: f64,
}

/// Gate connection of a transistor.
struct Gate<'a> {
    package: &'a Package,
    drive: &'a GateDrive,
    signal: &'a GateSignal,
    /// Internal gate resistance in Ω.
    r_g_int: f64,
}

#[derive(Debug, Clone, PartialEq)]
struct Device {
    name: String,
    kind: DeviceKind,
    t_j: f64,
    start: ChipStart,
}

/// Linear circuit plus non-linear devices for [`DetailedCircuit::run`].
#[derive(Debug, Clone, PartialEq)]
pub struct DetailedCircuit {
    /// Linear elements and nodes. Allowed: resistors, capacitors and inductors with their
    /// start values, transformers, sources without jumps, controlled sources, operational
    /// amplifiers.
    pub circuit: Circuit,
    devices: Vec<Device>,
    drivers: Vec<GateDriver>,
}

impl DetailedCircuit {
    /// The circuit without devices.
    pub fn new(circuit: Circuit) -> Self {
        Self {
            circuit,
            devices: Vec::new(),
            drivers: Vec::new(),
        }
    }

    /// Adds a MOSFET `name` between the terminals `drain` and `source` with its package, gate
    /// driver and junction temperature `t_j` (°C).
    ///
    /// The chip nodes are named `{name}.d`, `{name}.s` and `{name}.g`, the package inductances
    /// `{name}.l_d`, `{name}.l_s` and `{name}.l_g`; an inductance of 0 H is left out and its two
    /// nodes are one. The gate starts at the driver level of the start state.
    ///
    /// Errors ([`Error::InvalidParameter`]): a parameter out of range, no gate resistance at
    /// all (external plus internal must be > 0 Ω).
    #[allow(clippy::too_many_arguments)]
    pub fn mosfet(
        &mut self,
        name: &str,
        drain: NodeId,
        source: NodeId,
        model: &MosfetModel,
        package: &Package,
        drive: &GateDrive,
        signal: &GateSignal,
        t_j: f64,
        start: DeviceStart,
    ) -> Result<()> {
        model.validate()?;
        let gate = Gate {
            package,
            drive,
            signal,
            r_g_int: model.r_g_int,
        };
        self.gated(name, [drain, source], gate, t_j, start, |[d, g, s]| {
            DeviceKind::Mosfet {
                drain: d,
                gate: g,
                source: s,
                model: Box::new(model.clone()),
            }
        })
    }

    /// Adds an IGBT `name` between the terminals `collector` and `emitter`, otherwise as
    /// [`Self::mosfet`]: the chip nodes are `{name}.d` (collector), `{name}.s` (emitter) and
    /// `{name}.g`, and `start` and the waveforms of the result use the names of the MOSFET (V_DS =
    /// V_CE, channel current = collector current without the capacitances, body diode =
    /// antiparallel diode). At the start the charge of the tail belongs to the collector current
    /// `start.i_d` + `start.i_body`, if the IGBT is on.
    ///
    /// Errors ([`Error::InvalidParameter`]): as [`Self::mosfet`].
    #[allow(clippy::too_many_arguments)]
    pub fn igbt(
        &mut self,
        name: &str,
        collector: NodeId,
        emitter: NodeId,
        model: &IgbtModel,
        package: &Package,
        drive: &GateDrive,
        signal: &GateSignal,
        t_j: f64,
        start: DeviceStart,
    ) -> Result<()> {
        model.validate()?;
        let gate = Gate {
            package,
            drive,
            signal,
            r_g_int: model.mos.r_g_int,
        };
        self.gated(name, [collector, emitter], gate, t_j, start, |[c, g, e]| {
            DeviceKind::Igbt {
                collector: c,
                gate: g,
                emitter: e,
                model: Box::new(model.clone()),
            }
        })
    }

    /// Package, gate driver and device of a transistor between the terminals [drain, source].
    /// `kind` gets the chip nodes [drain, gate, source].
    fn gated(
        &mut self,
        name: &str,
        [drain, source]: [NodeId; 2],
        gate: Gate<'_>,
        t_j: f64,
        start: DeviceStart,
        kind: impl FnOnce([NodeId; 3]) -> DeviceKind,
    ) -> Result<()> {
        let Gate {
            package,
            drive,
            signal,
            r_g_int,
        } = gate;
        model::check_t_j(t_j)?;
        package.validate()?;
        drive.validate()?;
        signal.validate(name)?;
        let (r_on, r_off) = (drive.r_g_on + r_g_int, drive.r_g_off + r_g_int);
        if !(r_on > 0.0 && r_off > 0.0) {
            return Err(bad(format!(
                "{name}: external plus internal gate resistance must be > 0 Ω"
            )));
        }
        let c = &mut self.circuit;
        let mut lead = |p: &str, l: f64, outer: NodeId, chip_first: bool, i0: f64| {
            if l == 0.0 {
                return outer;
            }
            let chip = c.add_node(&format!("{name}.{p}"));
            let (a, b) = if chip_first {
                (chip, outer)
            } else {
                (outer, chip)
            };
            c.inductor(&format!("{name}.l_{p}"), a, b, l, i0);
            chip
        };
        let d = lead("d", package.l_d, drain, false, start.i_d);
        let s = lead("s", package.l_s, source, true, start.i_d);
        let (g, out) = if package.l_g > 0.0 {
            let out = c.add_node(&format!("{name}.g_drv"));
            let g = c.add_node(&format!("{name}.g"));
            c.inductor(&format!("{name}.l_g"), out, g, package.l_g, 0.0);
            (g, out)
        } else {
            let g = c.add_node(&format!("{name}.g"));
            (g, g)
        };
        self.drivers.push(GateDriver {
            out,
            reference: if package.kelvin_source { s } else { source },
            r_on,
            r_off,
            start_on: signal.start_on,
            points: GateDriver::ramps(drive, signal.start_on, &signal.edges),
            edges: signal.edges.clone(),
        });
        self.devices.push(Device {
            name: name.to_string(),
            kind: kind([d, g, s]),
            t_j,
            start: ChipStart {
                v_gs: drive.level(signal.start_on),
                v_ds: start.v_ds,
                i_body: start.i_body,
                i_on: if signal.start_on {
                    (start.i_d + start.i_body).max(0.0)
                } else {
                    0.0
                },
            },
        });
        Ok(())
    }

    /// Adds a diode `name` from `anode` to `cathode` with the junction temperature `t_j` (°C).
    /// Without a junction capacitance ([`DiodeModel::c_j`]) its voltage may jump.
    ///
    /// Errors ([`Error::InvalidParameter`]): a parameter out of range.
    pub fn diode(
        &mut self,
        name: &str,
        anode: NodeId,
        cathode: NodeId,
        model: &DiodeModel,
        t_j: f64,
        start: DeviceStart,
    ) -> Result<()> {
        model.validate()?;
        model::check_t_j(t_j)?;
        self.devices.push(Device {
            name: name.to_string(),
            kind: DeviceKind::Diode {
                anode,
                cathode,
                model: model.clone(),
            },
            t_j,
            start: ChipStart {
                v_gs: 0.0,
                v_ds: start.v_ds,
                i_body: start.i_body,
                i_on: 0.0,
            },
        });
        Ok(())
    }

    fn validate(&self) -> Result<()> {
        self.circuit.validate()?;
        for e in &self.circuit.elements {
            if e.is_switched() {
                return Err(Error::Unsupported(format!(
                    "{}: ideal switches and ideal diodes in the detailed transient",
                    e.name
                )));
            }
        }
        let n = self.circuit.node_count();
        for (k, d) in self.devices.iter().enumerate() {
            let nodes = match &d.kind {
                DeviceKind::Mosfet {
                    drain,
                    gate,
                    source,
                    ..
                } => vec![*drain, *gate, *source],
                DeviceKind::Igbt {
                    collector,
                    gate,
                    emitter,
                    ..
                } => vec![*collector, *gate, *emitter],
                DeviceKind::Diode { anode, cathode, .. } => vec![*anode, *cathode],
            };
            let distinct =
                (0..nodes.len()).all(|i| (0..i).all(|j| nodes[i] != nodes[j]) && nodes[i].0 <= n);
            if !distinct {
                return Err(bad(format!(
                    "{}: terminals must be different nodes in [0, {n}]",
                    d.name
                )));
            }
            if self.devices[..k].iter().any(|o| o.name == d.name) {
                return Err(bad(format!("device name {} is not unique", d.name)));
            }
            let s = &d.start;
            if !(s.v_ds.is_finite() && s.i_body.is_finite() && s.i_body >= 0.0) {
                return Err(bad(format!(
                    "{}: start values must be finite, i_body >= 0 A",
                    d.name
                )));
            }
        }
        Ok(())
    }

    /// Detailed transient (module docs) from the start values of the elements and devices.
    ///
    /// Errors: [`Error::InvalidParameter`] for the circuit, a device or the options (also a
    /// source that jumps inside the run or a gate edge before its start), [`Error::Unsupported`] for ideal
    /// switches, [`Error::SingularMatrix`] for a floating node,
    /// [`Error::StepTooSmall`] when the error control or Newton needs a step below
    /// [`DetailedOptions::h_min`], and [`Error::InvalidParameter`] with the time reached when
    /// [`DetailedOptions::max_steps`] is too small for the run.
    pub fn run(&self, opts: &DetailedOptions) -> Result<DetailedResult> {
        self.run_observed(opts, &mut |_| Control::Continue)
    }

    /// [`DetailedCircuit::run`] with a progress observer, called after every accepted step
    /// ([`Control::Stop`] ends the run with [`Error::Cancelled`]).
    pub fn run_observed(
        &self,
        opts: &DetailedOptions,
        observer: &mut dyn FnMut(Progress) -> Control,
    ) -> Result<DetailedResult> {
        solver::run(self, opts, observer, None)
    }

    /// [`DetailedCircuit::run_observed`] for a long run: the points go to `sink` in pieces that follow
    /// each other, and the result holds none.
    pub(crate) fn run_in_pieces(
        &self,
        opts: &DetailedOptions,
        observer: &mut dyn FnMut(Progress) -> Control,
        sink: &mut dyn FnMut(&DetailedResult) -> Result<()>,
    ) -> Result<DetailedResult> {
        solver::run(self, opts, observer, Some(sink))
    }
}

/// Settings of a detailed run.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DetailedOptions {
    /// Start time in s (finite).
    pub t_start: f64,
    /// End time in s (finite, > `t_start`).
    pub t_stop: f64,
    /// Largest step in s (> 0).
    pub h_max: f64,
    /// Smallest step in s (0 < h_min ≤ h_max).
    pub h_min: f64,
    /// Relative tolerance of the local error per step (dimensionless, > 0), of each capacitor
    /// voltage, inductor current, device voltage and stored diode charge against its largest
    /// value so far.
    pub rel_tol: f64,
    /// Absolute tolerance of voltages in V (> 0).
    pub abs_tol_v: f64,
    /// Absolute tolerance of currents in A (> 0).
    pub abs_tol_i: f64,
    /// Largest number of steps, accepted and rejected (count, > 0). Every accepted step is a
    /// point of the result. A ringing that nothing damps takes about 100 steps per period of
    /// the ringing, i.e. some 10 000 steps in 10 µs at 100 MHz.
    pub max_steps: usize,
}

impl DetailedOptions {
    /// Options from `t_start` to `t_stop` (s): h_max = 1/50 and h_min = 1e-12 of the span,
    /// rel_tol = 1e-4, 1 mV, 1 mA, at most 200 000 steps.
    pub fn new(t_start: f64, t_stop: f64) -> Self {
        let span = t_stop - t_start;
        Self {
            t_start,
            t_stop,
            h_max: span / 50.0,
            h_min: 1e-12 * span,
            rel_tol: 1e-4,
            abs_tol_v: 1e-3,
            abs_tol_i: 1e-3,
            max_steps: 200_000,
        }
    }

    /// Checks the ranges documented on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        let pos = |x: f64| x.is_finite() && x > 0.0;
        let ok = self.t_start.is_finite()
            && self.t_stop.is_finite()
            && self.t_stop > self.t_start
            && pos(self.h_max)
            && pos(self.h_min)
            && self.h_min <= self.h_max
            && pos(self.rel_tol)
            && pos(self.abs_tol_v)
            && pos(self.abs_tol_i)
            && self.max_steps > 0;
        if ok {
            Ok(())
        } else {
            Err(bad(format!(
                "detailed options {self:?}: need finite t_start < t_stop (s), 0 < h_min <= h_max \
                 (s), tolerances > 0, max_steps > 0"
            )))
        }
    }
}

/// Waveforms of one device, at the chip (inside the package inductances).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DeviceTrace {
    /// Device name.
    pub name: String,
    /// Gate-source voltage in V (0 for a diode).
    pub v_gs: Vec<f64>,
    /// Drain-source voltage in V (cathode-anode for a diode).
    pub v_ds: Vec<f64>,
    /// Drain terminal current in A: channel, body diode and capacitances. This is the current a
    /// probe in the drain lead measures.
    pub i_d: Vec<f64>,
    /// Gate terminal current in A.
    pub i_g: Vec<f64>,
    /// Channel current in A.
    pub i_channel: Vec<f64>,
    /// Forward current of the body diode in A, with the recovery current (negative).
    pub i_body: Vec<f64>,
    /// ∫ v_ds·i_d dt from the start in J: the energy as a double-pulse test measures it. It
    /// includes the energy that goes into the output capacitance at turn-off and misses it at
    /// turn-on.
    pub e_terminal: Vec<f64>,
    /// ∫ v_ds·(i_channel − i_body) dt from the start in J: the heat in the chip.
    pub e_heat: Vec<f64>,
}

impl DeviceTrace {
    fn named(name: &str) -> Self {
        Self {
            name: name.to_string(),
            ..Self::default()
        }
    }
}

/// Waveforms of [`DetailedCircuit::run`] at the accepted time points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetailedResult {
    /// Time points in s, strictly increasing.
    pub times: Vec<f64>,
    /// Node names: `nodes[j]` belongs to `node_voltages[j]`.
    pub nodes: Vec<String>,
    /// Element names: `elements[j]` belongs to `element_currents[j]`.
    pub elements: Vec<String>,
    /// `node_voltages[j][k]`: voltage (V) of `NodeId(j + 1)` at `times[k]`.
    pub node_voltages: Vec<Vec<f64>>,
    /// `element_currents[j][k]`: current (A) of element j of the circuit at `times[k]`.
    pub element_currents: Vec<Vec<f64>>,
    /// Device waveforms in the order in which the devices were added.
    pub devices: Vec<DeviceTrace>,
    /// Accepted steps (count).
    pub steps_accepted: usize,
    /// Rejected steps (count).
    pub steps_rejected: usize,
    /// Newton iterations of the run (count). The circuit is factorised about once per step.
    pub newton_iterations: usize,
}

impl DetailedResult {
    /// The waveforms of the device called `name`.
    pub fn device(&self, name: &str) -> Option<&DeviceTrace> {
        self.devices.iter().find(|d| d.name == name)
    }

    /// Voltage (V) of the node called `name` against ground at `times`.
    pub fn voltage(&self, name: &str) -> Option<&[f64]> {
        let j = self.nodes.iter().position(|n| n == name)?;
        self.node_voltages.get(j).map(Vec::as_slice)
    }

    /// Current (A) of the circuit element called `name` at `times`; the package inductances of
    /// a device are `{device}.l_d`, `{device}.l_s` and `{device}.l_g`.
    pub fn current(&self, name: &str) -> Option<&[f64]> {
        let j = self.elements.iter().position(|n| n == name)?;
        self.element_currents.get(j).map(Vec::as_slice)
    }

    /// ∫ y(k) dt between `t_a` and `t_b` (s) by the trapezoidal rule, with y(k) at `times[k]`.
    fn integral(&self, t_a: f64, t_b: f64, y: impl Fn(usize) -> f64) -> f64 {
        let t = &self.times;
        let mut sum = 0.0;
        for k in t.partition_point(|&x| x <= t_a).max(1)..t.len() {
            let (lo, hi) = (t[k - 1].max(t_a), t[k].min(t_b));
            if hi <= lo {
                break;
            }
            let (y0, y1) = (y(k - 1), y(k));
            let at = |x: f64| y0 + (y1 - y0) * (x - t[k - 1]) / (t[k] - t[k - 1]);
            sum += 0.5 * (at(lo) + at(hi)) * (hi - lo);
        }
        sum
    }

    /// Value of waveform `y` at time `t` (s), linear between the points, clamped to the first
    /// and last one.
    pub fn value_at(&self, y: &[f64], t: f64) -> f64 {
        let ts = &self.times;
        let k = ts.partition_point(|&s| s <= t);
        if k == 0 {
            return y[0];
        }
        if k == ts.len() {
            return y[k - 1];
        }
        let (t0, t1) = (ts[k - 1], ts[k]);
        y[k - 1] + (y[k] - y[k - 1]) * (t - t0) / (t1 - t0)
    }

    /// Heat in J in the chip of the device called `name` between `t_a` and `t_b` (s).
    pub fn heat_between(&self, name: &str, t_a: f64, t_b: f64) -> Option<f64> {
        let e = &self.device(name)?.e_heat;
        Some(self.value_at(e, t_b) - self.value_at(e, t_a))
    }
}
