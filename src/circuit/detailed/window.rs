//! Detailed window into an ideal-switch simulation.

use serde::{Deserialize, Serialize};

use super::{
    bad, DetailedCircuit, DetailedOptions, DetailedResult, DeviceStart, DiodeModel, GateDrive,
    GateSignal, IgbtModel, MosfetModel, Package,
};
use crate::circuit::{Circuit, Control, ElementKind, Progress, SwitchingResult};
use crate::{Error, Result};

/// Detailed model of a switch or diode of the ideal circuit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum WindowDeviceKind {
    /// MOSFET in place of an [`ElementKind::Switch`] (drain = first terminal).
    Mosfet {
        /// Name of the antiparallel [`ElementKind::Diode`] that belongs to the device (e.g.
        /// `Q1.body`); it is replaced too. `None` if the ideal circuit has none.
        body: Option<String>,
        /// Device model.
        model: Box<MosfetModel>,
        /// Package inductances.
        package: Package,
        /// Gate drive.
        drive: GateDrive,
    },
    /// Junction diode in place of an [`ElementKind::Diode`].
    Diode(DiodeModel),
}

/// One replaced element.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WindowDevice {
    /// Name of the switch or diode in the ideal circuit; the detailed device has the same name.
    pub element: String,
    /// Junction temperature in °C, constant in the window.
    pub t_j: f64,
    /// Detailed model.
    pub kind: WindowDeviceKind,
}

/// Detailed model of an IGBT of the ideal circuit, for [`DetailWindow::circuit_with`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct WindowIgbt {
    /// Name of the [`ElementKind::Igbt`] or [`ElementKind::Switch`] in the ideal circuit; the
    /// detailed device has the same name.
    pub element: String,
    /// Name of the antiparallel [`ElementKind::Diode`] that belongs to the device (e.g.
    /// `Q1.diode`); it is replaced too, by [`IgbtModel::diode`]. `None` if there is none.
    pub diode: Option<String>,
    /// Junction temperature in °C, constant in the window.
    pub t_j: f64,
    /// Device model.
    pub model: Box<IgbtModel>,
    /// Package inductances.
    pub package: Package,
    /// Gate drive.
    pub drive: GateDrive,
}

impl WindowIgbt {
    /// The IGBT `element` with its antiparallel diode `{element}.diode` as
    /// [`Circuit::igbt`] names it, at the junction temperature `t_j` in °C, without
    /// package inductances.
    pub fn new(element: &str, model: IgbtModel, drive: GateDrive, t_j: f64) -> Self {
        Self {
            element: element.to_string(),
            diode: Some(format!("{element}.diode")),
            t_j,
            model: Box::new(model),
            package: Package::default(),
            drive,
        }
    }
}

/// A device of the window with the elements it replaces.
struct Found<'a> {
    name: &'a str,
    t_j: f64,
    /// Index of the switch or diode, and of the antiparallel diode of a switch.
    j: usize,
    body: Option<usize>,
    kind: FoundKind<'a>,
}

enum FoundKind<'a> {
    Mosfet(&'a MosfetModel, &'a Package, &'a GateDrive),
    Igbt(&'a IgbtModel, &'a Package, &'a GateDrive),
    Diode(&'a DiodeModel),
}

/// A closer look at an instant of an ideal-switch run ([`Circuit::switching_transient`], also in
/// closed loop): the same circuit with real devices, over a short window.
///
/// The window starts with the capacitor voltages and inductor currents of the ideal run at
/// `t_start`, and the gates follow the edges that the run had, including the duty cycles a
/// controller has set. The controller itself does not act inside the window. `t_start` should
/// lie some 100 ns before the edge of interest, so that the devices have settled from the ideal
/// on-state voltages to their own. The window is meant for a few edges: a whole period of a
/// bridge that rings takes some 10 000 steps, and [`DetailedOptions::max_steps`] ends a window
/// over many periods with an error.
///
/// The window adds the package inductances only. The stray inductance of the commutation loop
/// must be part of the ideal circuit, e.g. in series with the bus capacitor, else the overshoot
/// is too low.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetailWindow {
    /// Start in s, inside the ideal run.
    pub t_start: f64,
    /// End in s, inside the ideal run.
    pub t_stop: f64,
    /// Extra delay of every turn-on edge in s (≥ 0). An ideal bridge without dead time switches
    /// both devices at one instant, which shorts the bus through real devices. `t_start` must not
    /// lie within this time after a turn-on.
    pub t_dead: f64,
    /// Detailed models: every switch and diode of the ideal circuit needs one.
    pub devices: Vec<WindowDevice>,
}

impl DetailWindow {
    /// Builds the detailed circuit from the ideal circuit `c` and its run `run`.
    ///
    /// Nodes keep their ids and names; the elements are those of `c` without the replaced ones,
    /// plus the package inductances (see [`DetailedCircuit::mosfet`]).
    ///
    /// Errors: [`Error::InvalidParameter`] for a window outside the recorded run or a start
    /// within `t_dead` after a turn-on, a device
    /// name that is not a switch or diode of `c`, or a switch or diode without a detailed
    /// model; [`Error::Unsupported`] for IGBTs, which need [`Self::circuit_with`].
    pub fn circuit(&self, c: &Circuit, run: &SwitchingResult) -> Result<DetailedCircuit> {
        self.circuit_with(c, run, &[])
    }

    /// [`Self::circuit`] with models for the IGBTs of the circuit. They follow the devices of
    /// [`Self::devices`] in the result.
    ///
    /// Errors: as [`Self::circuit`]; [`Error::Unsupported`] for an IGBT without a model.
    pub fn circuit_with(
        &self,
        c: &Circuit,
        run: &SwitchingResult,
        igbts: &[WindowIgbt],
    ) -> Result<DetailedCircuit> {
        let (first, last) = match (run.times.first(), run.times.last()) {
            (Some(a), Some(b)) => (*a, *b),
            _ => return Err(bad("detail window: the ideal run has no points".into())),
        };
        if !(self.t_start >= first && self.t_stop <= last && self.t_start < self.t_stop) {
            return Err(bad(format!(
                "detail window [{}, {}] s must lie inside the recorded run [{first}, {last}] s",
                self.t_start, self.t_stop
            )));
        }
        if !(self.t_dead.is_finite() && self.t_dead >= 0.0) {
            return Err(bad("detail window: t_dead must be finite and >= 0 s".into()));
        }
        if run.node_voltages.len() != c.node_count()
            || run.element_currents.len() != c.elements.len()
        {
            return Err(bad(
                "detail window: the run does not belong to the circuit".into()
            ));
        }
        let index = |name: &str| {
            c.elements
                .iter()
                .position(|e| e.name == name)
                .ok_or_else(|| bad(format!("detail window: no element called {name}")))
        };
        let mut replaced = vec![false; c.elements.len()];
        let mut take = |name: &str, what: &str| -> Result<usize> {
            let j = index(name)?;
            let fits = match c.elements[j].kind {
                ElementKind::Switch { .. } => what != "diode",
                ElementKind::Igbt { .. } => what == "switch or IGBT",
                ElementKind::Diode { .. } => what == "diode",
                _ => false,
            };
            if !fits || replaced[j] {
                return Err(bad(format!(
                    "detail window: {name} must be a {what} that is replaced once"
                )));
            }
            replaced[j] = true;
            Ok(j)
        };
        let mut found = Vec::with_capacity(self.devices.len() + igbts.len());
        for d in &self.devices {
            let (what, body, kind) = match &d.kind {
                WindowDeviceKind::Mosfet {
                    body,
                    model,
                    package,
                    drive,
                } => (
                    "switch",
                    body.as_ref(),
                    FoundKind::Mosfet(model, package, drive),
                ),
                WindowDeviceKind::Diode(model) => ("diode", None, FoundKind::Diode(model)),
            };
            found.push(Found {
                name: &d.element,
                t_j: d.t_j,
                j: take(&d.element, what)?,
                body: body.map(|b| take(b, "diode")).transpose()?,
                kind,
            });
        }
        for d in igbts {
            if d.diode.is_some() && d.model.diode.is_none() {
                return Err(bad(format!(
                    "detail window: the model of {} has no diode to replace the drawn one",
                    d.element
                )));
            }
            found.push(Found {
                name: &d.element,
                t_j: d.t_j,
                j: take(&d.element, "switch or IGBT")?,
                body: d.diode.as_ref().map(|b| take(b, "diode")).transpose()?,
                kind: FoundKind::Igbt(&d.model, &d.package, &d.drive),
            });
        }
        for f in &found {
            if let Some(b) = f.body {
                let (sw, di) = (&c.elements[f.j], &c.elements[b]);
                if (di.a, di.b) != (sw.b, sw.a) {
                    return Err(bad(format!(
                        "detail window: {} is not antiparallel to {}",
                        di.name, sw.name
                    )));
                }
            }
        }
        let t0 = self.t_start;
        let mut lin = Circuit {
            nodes: c.nodes.clone(),
            elements: Vec::with_capacity(c.elements.len()),
        };
        for (j, e) in c.elements.iter().enumerate() {
            if replaced[j] {
                continue;
            }
            if matches!(e.kind, ElementKind::Igbt { .. }) {
                return Err(Error::Unsupported(format!(
                    "{}: an IGBT without a detailed device model in a detail window",
                    e.name
                )));
            }
            if e.is_switched() {
                return Err(bad(format!(
                    "detail window: {} needs a detailed device model",
                    e.name
                )));
            }
            let mut e = e.clone();
            // A window is short: a non-linear inductor or capacitor has its incremental value at t0.
            if e.kind.curve().is_some() {
                let inductor = e.kind.is_inductor();
                let x = if inductor {
                    run.value_at(&run.element_currents[j], t0)
                } else {
                    run.value_at(&run.element_voltage(c, j), t0)
                };
                if let Some(k) = e.kind.incremental(x) {
                    e.kind = if inductor {
                        ElementKind::Inductor { l: k, i0: x }
                    } else {
                        ElementKind::Capacitor { c: k, v0: x }
                    };
                }
            }
            match &mut e.kind {
                ElementKind::Capacitor { v0, .. } => {
                    *v0 = run.value_at(&run.element_voltage(c, j), t0)
                }
                ElementKind::Inductor { i0, .. }
                | ElementKind::Transformer { i0, .. }
                | ElementKind::Winding { i0, .. } => {
                    *i0 = run.value_at(&run.element_currents[j], t0)
                }
                _ => {}
            }
            lin.elements.push(e);
        }
        let mut dc = DetailedCircuit::new(lin);
        for f in &found {
            let (j, e) = (f.j, &c.elements[f.j]);
            let v = run.value_at(&run.element_voltage(c, j), t0);
            let i = run.value_at(&run.element_currents[j], t0);
            let i_body = f
                .body
                .map_or(0.0, |b| run.value_at(&run.element_currents[b], t0));
            let start = DeviceStart {
                v_ds: v,
                i_d: i - i_body,
                i_body: i_body.max(0.0),
            };
            match f.kind {
                FoundKind::Mosfet(m, package, drive) => {
                    let g = self.gate(run, j)?;
                    dc.mosfet(f.name, e.a, e.b, m, package, drive, &g, f.t_j, start)?;
                }
                FoundKind::Igbt(m, package, drive) => {
                    let g = self.gate(run, j)?;
                    dc.igbt(f.name, e.a, e.b, m, package, drive, &g, f.t_j, start)?;
                }
                FoundKind::Diode(m) => {
                    let start = DeviceStart {
                        v_ds: -v,
                        i_d: -i,
                        i_body: i.max(0.0),
                    };
                    dc.diode(f.name, e.a, e.b, m, f.t_j, start)?;
                }
            }
        }
        Ok(dc)
    }

    /// Gate signal of switch `j` in the window: the state at `t_start` and the edges of the ideal
    /// run after it, turn-on edges delayed by `t_dead`. An on-pulse that the delay swallows is
    /// left out.
    ///
    /// Error ([`Error::InvalidParameter`]): a start inside the delay of a turn-on. The ideal run
    /// has commutated the current there already, the real bridge has not.
    fn gate(&self, run: &SwitchingResult, j: usize) -> Result<GateSignal> {
        // The last edge at or before t_start decides the start state; without one, the first
        // edge after it does, else the recorded state.
        let own = || run.events.iter().filter(|e| e.element == j);
        let start_on = match own().rfind(|e| e.t <= self.t_start) {
            Some(e) if e.on && e.t + self.t_dead > self.t_start => {
                return Err(bad(format!(
                    "detail window: t_start = {} s lies within t_dead after the turn-on at {} s; \
                     start before that edge",
                    self.t_start, e.t
                )));
            }
            Some(e) => e.on,
            None => {
                let k = run.times.partition_point(|&t| t <= self.t_start);
                let s = &run.on_states[j];
                s.get(k).or(s.last()).copied().unwrap_or(false)
            }
        };
        let mut edges: Vec<(f64, bool)> = Vec::new();
        for e in own().filter(|e| e.t > self.t_start) {
            let t = if e.on { e.t + self.t_dead } else { e.t };
            // A turn-off at or before the delayed turn-on cancels it.
            while edges.last().is_some_and(|l| l.0 >= t) {
                edges.pop();
            }
            let state = edges.last().map_or(start_on, |l| l.1);
            if state != e.on {
                edges.push((t, e.on));
            }
        }
        edges.retain(|e| e.0 < self.t_stop);
        Ok(GateSignal { start_on, edges })
    }

    /// Builds the circuit and simulates the window with the default options
    /// ([`DetailedOptions::new`]). Use [`DetailWindow::circuit`] for other options.
    ///
    /// Errors: those of [`DetailWindow::circuit`] and [`DetailedCircuit::run`].
    pub fn run(&self, c: &Circuit, run: &SwitchingResult) -> Result<DetailedResult> {
        self.run_observed(c, run, &mut |_| Control::Continue)
    }

    /// [`DetailWindow::run`] with a progress observer ([`DetailedCircuit::run_observed`]).
    pub fn run_observed(
        &self,
        c: &Circuit,
        run: &SwitchingResult,
        observer: &mut dyn FnMut(Progress) -> Control,
    ) -> Result<DetailedResult> {
        self.circuit(c, run)?
            .run_observed(&DetailedOptions::new(self.t_start, self.t_stop), observer)
    }
}
