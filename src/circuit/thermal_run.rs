//! Junction temperature over time of a switched circuit (jouleon/jouleon#421).
//!
//! [`super::electro_thermal`] finds the temperatures of the steady state from mean losses. This module
//! follows them in time: the heat of every device drives a [`ThermalTransient`] of the thermal network,
//! whose heat capacities give the ripple of T_j over a mains or switching period and the heating after a
//! start.
//!
//! # Heat of a device
//!
//! Device k with the models of its [`DeviceSpec`] heats its node of the network
//!
//! - on every segment between two recorded points with the mean conduction loss of the segment,
//!   (V₀·∫i dt + r·∫i² dt)/h, exact for a current that is linear in between, and
//! - at every switching event with its energy E_on, E_off or E_rec (and C_oss·V_r² of an incomplete
//!   zero-voltage turn-on) at one instant: a switching edge is short against every thermal time constant,
//!   and a node with the heat capacity C rises by E/C ([`ThermalTransient::add_energy`]).
//!
//! These are the terms of [`super::losses`], so the energies of a period add up to the mean losses there.
//! Between the points the network is solved exactly ([`ThermalScheme::Exponential`]). A device whose
//! node has no heat capacity cannot take an energy at one instant: it gets the mean loss of the update
//! interval, and its T_j is a step function.
//!
//! # Feedback of T_j
//!
//! [`switching_transient_thermal`] takes the on-state parameters (R_DS(on), V_CE0, r_CE, V_F0, r_F) and
//! the switching energies at the junction temperature at the start of each *update interval* and keeps
//! them until its end: explicit coupling, first order in the interval. The interval has to be short
//! against the time in which T_j moves enough to change the losses; one switching period is short enough
//! for that in practice. The updates are at the multiples of the interval, in the run itself: the states
//! of the circuit, its controller and its switches go on.
//!
//! A [`Controller`] with a [`super::ControlSignal::JunctionTemperature`] reads the same temperatures: those at the
//! start of the interval.
//!
//! [`periodic_junction_temperature`] is the cheap way for a circuit in a periodic steady state whose
//! waveforms are known: the parameters stay at the given junction temperatures (the means) and only the
//! network is solved, for the state that repeats after the period.
//!
//! [`heating_curve`] is the case without any device: a network with constant heat sources, e.g. a drawn
//! heat sink without a circuit.
//!
//! Reference for the pulse-by-pulse superposition of losses on Z_th: A. Wintrich, U. Nicolai,
//! W. Tursky, T. Reimann, *Application Manual Power Semiconductors*, 2nd ed., SEMIKRON 2015,
//! section 5.2.2.

use std::cell::RefCell;

use serde::{Deserialize, Serialize};

use super::electro_thermal::{apply_junction_temperatures, CircuitThermal};
use super::losses::{
    device_elements, freewheel_at, hard_event, power_balance, zvs_oss_energies, CircuitLosses,
    DeviceLosses, DeviceSpec, ElementLosses, TurnOnEnergies,
};
use super::switching::{OnStateUpdate, Run, RunSetup, MAX_SWITCHING_STEPS};
use super::{
    Circuit, Control, ControlLoop, ControlTrace, Controller, Progress, SwitchingOptions,
    SwitchingResult, MAX_RECORDED_VALUES,
};
use crate::losses::Losses;
use crate::thermal::{ThermalNetwork, ThermalScheme, ThermalTransient};
use crate::{Error, Result};

/// Temperatures at the start of a [`switching_transient_thermal`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThermalStart {
    /// Every node of the network at the ambient temperature.
    Ambient,
    /// Every node at this temperature in °C (finite, above −273.15 °C).
    Uniform(f64),
    /// Temperature of every node in °C: the steady state
    /// ([`super::electro_thermal::CircuitElectroThermal::node_temperatures`]) or the end of another run
    /// ([`ThermalRun::node_temperatures`]).
    Nodes(Vec<f64>),
}

/// Options of [`switching_transient_thermal`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermalRunOptions {
    /// Time in s (finite, > 0) between two updates of the device parameters with T_j (module docs,
    /// "Feedback of T_j"); normally one switching period.
    pub update_interval: f64,
    /// Temperatures at the start of the run.
    pub start: ThermalStart,
    /// The mean losses are those from this time in s to the end of the run (within the run).
    pub average_from: f64,
    /// Nodes of the network whose temperatures over time are recorded besides those of the devices, e.g.
    /// a heat sink (indices).
    #[serde(default)]
    pub record_nodes: Vec<usize>,
}

/// Junction temperature and loss of one device over time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JunctionTrace {
    /// Device name from the [`DeviceSpec`].
    pub device: String,
    /// Junction temperature in °C at the times of the trace. An event has two points at its time: before
    /// and after its switching energy.
    pub t_j: Vec<f64>,
    /// Loss in W, conduction and switching, at the times of the trace: the mean over the interval
    /// ([`ThermalTrace::loss_interval`]) in which the segment before the point lies.
    pub loss: Vec<f64>,
    /// Lowest junction temperature in °C.
    pub t_j_min: f64,
    /// Highest junction temperature in °C.
    pub t_j_max: f64,
    /// Mean over time of the junction temperature in °C (trapezoidal rule on the points).
    pub t_j_mean: f64,
}

/// Temperature of a node of the thermal network over time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeTrace {
    /// Index of the node.
    pub node: usize,
    /// Temperature in °C at the times of the trace.
    pub t: Vec<f64>,
}

/// Lowest, highest and mean value of a temperature over a time window.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TemperatureRange {
    /// Lowest temperature in °C.
    pub min: f64,
    /// Highest temperature in °C.
    pub max: f64,
    /// Mean over time in °C.
    pub mean: f64,
}

impl TemperatureRange {
    /// Range of the temperatures `t` (°C) at the `times` (s, not decreasing) over the window from `from`
    /// to `to` (s), linear between the points (trapezoidal rule).
    fn of(times: &[f64], t: &[f64], from: f64, to: f64) -> Self {
        let mut r = Self {
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            mean: 0.0,
        };
        let mut area = 0.0;
        for p in 1..times.len() {
            let (t0, t1) = (times[p - 1], times[p]);
            if t1 < from || t0 > to {
                continue;
            }
            let at = |x: f64| {
                if t1 > t0 {
                    t[p - 1] + (t[p] - t[p - 1]) * ((x - t0) / (t1 - t0)).clamp(0.0, 1.0)
                } else {
                    t[p]
                }
            };
            let (a, b) = (at(from.max(t0)), at(to.min(t1)));
            r.min = r.min.min(a).min(b);
            r.max = r.max.max(a).max(b);
            area += 0.5 * (a + b) * (to.min(t1) - from.max(t0));
        }
        r.mean = area / (to - from);
        r
    }
}

/// Junction temperatures of all devices over time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermalTrace {
    /// Times of the points in s, not decreasing.
    pub times: Vec<f64>,
    /// Interval in s over which [`JunctionTrace::loss`] is averaged; its bounds are the multiples of it.
    pub loss_interval: f64,
    /// One trace per device, in the order of the [`DeviceSpec`]s.
    pub devices: Vec<JunctionTrace>,
    /// Temperatures of the recorded nodes ([`ThermalRunOptions::record_nodes`]).
    #[serde(default)]
    pub nodes: Vec<NodeTrace>,
}

impl ThermalTrace {
    /// Junction temperature of device `k` over the window from `from` to `to` in s (inside the trace),
    /// e.g. the last period of a run.
    ///
    /// Errors: [`Error::InvalidParameter`] for an unknown device or an empty window or one outside the
    /// trace.
    pub fn over(&self, k: usize, from: f64, to: f64) -> Result<TemperatureRange> {
        let t = self.devices.get(k).map(|d| d.t_j.as_slice());
        self.range(t, from, to)
            .ok_or_else(|| outside("device", k, from, to))
    }

    /// As [`Self::over`] for the recorded node `k` (index into [`Self::nodes`]).
    pub fn node_over(&self, k: usize, from: f64, to: f64) -> Result<TemperatureRange> {
        let t = self.nodes.get(k).map(|n| n.t.as_slice());
        self.range(t, from, to)
            .ok_or_else(|| outside("node", k, from, to))
    }

    fn range(&self, t: Option<&[f64]>, from: f64, to: f64) -> Option<TemperatureRange> {
        let inside = from >= *self.times.first()? && to <= *self.times.last()?;
        let t = t.filter(|_| inside && from < to)?;
        Some(TemperatureRange::of(&self.times, t, from, to))
    }
}

fn outside(what: &str, k: usize, from: f64, to: f64) -> Error {
    Error::InvalidParameter(format!(
        "{what} {k} from {from} s to {to} s is not in the trace of the temperatures"
    ))
}

/// Result of [`switching_transient_thermal`].
#[derive(Debug, Clone)]
pub struct ThermalRun {
    /// Waveforms of the circuit.
    pub waveforms: SwitchingResult,
    /// Samples of the controller (empty without one).
    pub control: ControlTrace,
    /// Junction temperatures and losses at the times of `waveforms`.
    pub thermal: ThermalTrace,
    /// Mean losses in W from [`ThermalRunOptions::average_from`] to the end of the run.
    pub losses: CircuitLosses,
    /// Split of `losses` per circuit element (switch before diode per device).
    pub element_losses: Vec<ElementLosses>,
    /// Temperature of every node of the network at the end of the run in °C.
    pub node_temperatures: Vec<f64>,
}

/// Kind of an energy of a device: index into [`Device::energies`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Heat {
    SwitchConduction,
    Switching,
    DiodeConduction,
    Recovery,
}

/// A device in the run.
struct Device<'a> {
    spec: &'a DeviceSpec,
    /// Element of the switch and of the diode.
    elements: (Option<usize>, Option<usize>),
    /// Largest blocking voltage of the diode so far (V), for the charge of a zero-voltage turn-on.
    v_block: f64,
    /// Energies (J) in the averaging window, by [`Heat`].
    energies: [f64; 4],
    /// Fit of E_on to the freewheeling device in the averaging window.
    turn_on: TurnOnEnergies,
}

/// On-state voltage (V) and resistance (Ω) of the elements of a device at its junction temperature.
#[derive(Debug, Clone, Copy, Default)]
struct OnState {
    switch: (f64, f64),
    diode: (f64, f64),
}

/// The thermal network over the waveforms of a run.
struct Integrator<'a> {
    c: &'a Circuit,
    devices: Vec<Device<'a>>,
    model: ThermalTransient,
    t_ambient: f64,
    /// Limit of the junction temperatures in °C.
    t_j_max: f64,
    /// Start of the averaging window (s).
    average_from: f64,
    /// Points done: the index of the last one.
    point: usize,
    /// Switching events done (count).
    events: usize,
    /// Per device the junction temperature (°C) and the energy (J) since the point before, per point.
    t_j: Vec<Vec<f64>>,
    energy: Vec<Vec<f64>>,
    /// Temperatures of the recorded nodes (°C) per point.
    nodes: Vec<NodeTrace>,
}

/// Energies (J) at one instant (s) of device `.1`.
type Pulse = (f64, usize, Heat, f64);

impl<'a> Integrator<'a> {
    fn new(
        c: &'a Circuit,
        specs: &'a [DeviceSpec],
        thermal: &CircuitThermal,
        average_from: f64,
        record_nodes: &[usize],
    ) -> Result<Self> {
        if specs.is_empty() || thermal.device_nodes.len() != specs.len() {
            return Err(Error::InvalidParameter(format!(
                "a thermal run needs one thermal node per device and at least one device, got {} nodes \
                 for {} devices",
                thermal.device_nodes.len(),
                specs.len()
            )));
        }
        let devices = specs
            .iter()
            .map(|spec| {
                Ok(Device {
                    spec,
                    elements: device_elements(c, spec)?,
                    v_block: 0.0,
                    energies: [0.0; 4],
                    turn_on: TurnOnEnergies::default(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let model = ThermalTransient::network(
            &thermal.network,
            &thermal.device_nodes,
            ThermalScheme::Exponential,
        )?;
        let nd = specs.len();
        if let Some(n) = record_nodes.iter().find(|&&n| n >= model.node_count()) {
            return Err(Error::InvalidParameter(format!(
                "record_nodes: the thermal network has no node {n}"
            )));
        }
        let nodes = record_nodes.iter().map(|&node| NodeTrace {
            node,
            t: Vec::new(),
        });
        Ok(Self {
            c,
            devices,
            model,
            t_ambient: thermal.t_ambient,
            t_j_max: thermal.options.t_j_max,
            average_from,
            point: 0,
            events: 0,
            t_j: vec![Vec::new(); nd],
            energy: vec![Vec::new(); nd],
            nodes: nodes.collect(),
        })
    }

    /// The first point of the trace, at the present temperatures.
    fn start(&mut self) {
        for (w, t) in self.t_j.iter_mut().zip(self.model.t_j()) {
            w.push(t);
        }
        self.energy.iter_mut().for_each(|w| w.push(0.0));
        self.record_nodes();
    }

    fn record_nodes(&mut self) {
        for n in &mut self.nodes {
            n.t.push(self.model.node_temperatures()[n.node]);
        }
    }

    fn on_states(&self, t_j: &[f64]) -> Result<Vec<OnState>> {
        self.devices
            .iter()
            .zip(t_j)
            .map(|(d, &t)| {
                let mut s = OnState::default();
                if let Some((_, m)) = &d.spec.switch {
                    s.switch = m.on_state(t)?;
                }
                if let Some((_, m)) = &d.spec.diode {
                    s.diode = (m.v_f0(t)?, m.r_f(t)?);
                }
                Ok(s)
            })
            .collect()
    }

    /// Energies of the hard-switched events `events` of the record, at the junction temperatures `t_j`
    /// (°C).
    fn hard_pulses(
        &mut self,
        res: &SwitchingResult,
        events: std::ops::Range<usize>,
        t_j: &[f64],
        out: &mut Vec<Pulse>,
    ) -> Result<()> {
        let mut kinds = vec![None; self.c.elements.len()];
        for d in &self.devices {
            for j in [d.elements.0, d.elements.1].into_iter().flatten() {
                kinds[j] = d.spec.freewheel_kind();
            }
        }
        for n in events {
            let e = &res.events[n];
            for (k, d) in self.devices.iter_mut().enumerate() {
                let hard = |diode| hard_event(e, diode, res.abs_tol, d.spec.v_commutation);
                if d.elements.0 == Some(e.element) {
                    if let (Some((_, m)), Some((i, v))) = (&d.spec.switch, hard(false)) {
                        let energy = if e.on {
                            let kind = freewheel_at(self.c, &res.events, n, res.abs_tol, &kinds);
                            let e_on = m.turn_on_energy(i, v, t_j[k], kind)?;
                            if e.t >= self.average_from {
                                d.turn_on.add(m.turn_on_basis(kind), e_on);
                            }
                            e_on
                        } else {
                            m.turn_off_energy(i, v, t_j[k])?
                        };
                        out.push((e.t, k, Heat::Switching, energy));
                    }
                } else if d.elements.1 == Some(e.element) && !e.on {
                    if let (Some((_, m)), Some((i, v))) = (&d.spec.diode, hard(true)) {
                        out.push((e.t, k, Heat::Recovery, m.e_rec(i, v, t_j[k])?));
                    }
                }
            }
        }
        Ok(())
    }

    /// Energies of the incomplete zero-voltage turn-ons among the events `events` (module docs of
    /// [`super::losses`], "Output capacitance at a ZVS turn-on"), from the diode charge since the last
    /// turn-on of the diode or the start of the record. `to` is the last recorded point.
    fn soft_pulses(
        &mut self,
        res: &SwitchingResult,
        events: std::ops::Range<usize>,
        to: usize,
        out: &mut Vec<Pulse>,
    ) {
        for (k, d) in self.devices.iter_mut().enumerate() {
            let (Some(js), Some(jd)) = d.elements else {
                continue;
            };
            let c_oss = d.spec.c_oss;
            if c_oss == 0.0 {
                continue;
            }
            let diode = &self.c.elements[jd];
            let at = |n: super::NodeId, p: usize| match n.0.checked_sub(1) {
                Some(n) => res.node_voltages[n][p],
                None => 0.0,
            };
            for p in self.point..=to {
                d.v_block = d.v_block.max(at(diode.b, p) - at(diode.a, p));
            }
            let v = d.spec.v_commutation.unwrap_or(d.v_block);
            for q in events.clone() {
                let e = &res.events[q];
                if e.element != js || !e.on || e.voltage > res.abs_tol {
                    continue;
                }
                let end = res.times.partition_point(|&t| t < e.t);
                if end == 0 || !res.on_states[jd][end] {
                    continue;
                }
                let since = res.events[..q]
                    .iter()
                    .rev()
                    .find(|e| e.element == jd && e.on)
                    .map_or(0, |e| res.times.partition_point(|&t| t < e.t));
                let i = &res.element_currents[jd];
                let charge: f64 = (since + 1..=end)
                    .filter(|&p| res.on_states[jd][p])
                    .map(|p| 0.5 * (i[p] + i[p - 1]) * (res.times[p] - res.times[p - 1]))
                    .sum();
                let v_r = (v - charge / (2.0 * c_oss)).max(0.0);
                if v_r > 0.0 {
                    out.push((e.t, k, Heat::Switching, c_oss * v_r * v_r));
                }
            }
        }
    }

    /// Energies (J) of the devices on the segment that ends at the point `p`, per element.
    fn conduction(
        &self,
        res: &SwitchingResult,
        p: usize,
        on: &[OnState],
        mut heat: impl FnMut(usize, Heat, f64),
    ) -> Result<()> {
        let h = res.times[p] - res.times[p - 1];
        if h <= 0.0 {
            // A switching instant: no energy, and the first point is still the leakage of the off state.
            return Ok(());
        }
        for (k, (d, s)) in self.devices.iter().zip(on).enumerate() {
            let parts = [
                (d.elements.0, s.switch, Heat::SwitchConduction),
                (d.elements.1, s.diode, Heat::DiodeConduction),
            ];
            for (j, (v_0, r), kind) in parts {
                let Some(j) = j.filter(|&j| res.on_states[j][p]) else {
                    continue;
                };
                let (a, b) = (res.element_currents[j][p - 1], res.element_currents[j][p]);
                if let (Heat::SwitchConduction, Some((n, m))) = (kind, &d.spec.switch) {
                    m.check_forward(n, a.min(b), res.abs_tol)?;
                }
                let e = v_0 * 0.5 * (a + b) * h + r * (a * a + a * b + b * b) / 3.0 * h;
                heat(k, kind, e);
            }
        }
        Ok(())
    }

    /// Advances the network from the point done last to the point `to` with the heat of the segments in
    /// between and of `pulses` (sorted by time), at the junction temperatures `t_j` (°C) of the device
    /// models. With `record` the points enter the trace.
    fn advance(
        &mut self,
        res: &SwitchingResult,
        to: usize,
        pulses: &[Pulse],
        t_j: &[f64],
        record: bool,
    ) -> Result<()> {
        let nd = self.devices.len();
        let on = self.on_states(t_j)?;
        let from = self.point;
        let span = res.times[to] - res.times[from];
        // Heat of the devices without heat capacity: the mean loss of the interval (W).
        let massless: Vec<bool> = (0..nd).map(|k| !self.model.stores_energy(k)).collect();
        let mut mean = vec![0.0; nd];
        if span > 0.0 && massless.contains(&true) {
            for p in from + 1..=to {
                self.conduction(res, p, &on, |k, _, e| mean[k] += e / span)?;
            }
            for &(_, k, _, e) in pulses {
                mean[k] += e / span;
            }
        }
        let mut next = 0;
        for p in from + 1..=to {
            let (t0, t1) = (res.times[p - 1], res.times[p]);
            let h = t1 - t0;
            let mut energies: Vec<(usize, Heat, f64)> = Vec::new();
            let mut at_once = vec![0.0; nd];
            while let Some(&(_, k, kind, e)) = pulses.get(next).filter(|x| x.0 <= t0) {
                at_once[k] += e;
                energies.push((k, kind, e));
                next += 1;
            }
            let mut power = vec![0.0; nd];
            if h > 0.0 {
                self.conduction(res, p, &on, |k, kind, e| {
                    power[k] += e / h;
                    energies.push((k, kind, e));
                })?;
            }
            let of_point = |k: usize| energies.iter().filter(|x| x.0 == k).map(|x| x.2).sum();
            let total: Vec<f64> = (0..nd).map(of_point).collect();
            for k in (0..nd).filter(|&k| massless[k]) {
                at_once[k] = 0.0;
                power[k] = mean[k];
            }
            if at_once.iter().any(|&e| e != 0.0) {
                self.model.add_energy(&at_once)?;
            }
            if h > 0.0 {
                self.model.step(h, &power, self.t_ambient)?;
            }
            if !record {
                continue;
            }
            let hot = self.model.t_j();
            if let Some(k) = (0..nd).find(|&k| hot[k] > self.t_j_max) {
                return Err(Error::ThermalRunaway {
                    device: k,
                    t_j: hot[k],
                });
            }
            for k in 0..nd {
                self.t_j[k].push(hot[k]);
                self.energy[k].push(total[k]);
            }
            self.record_nodes();
            // Part of the segment in the averaging window; an event at its start counts.
            let part = if h > 0.0 {
                ((t1 - self.average_from.max(t0)) / h).clamp(0.0, 1.0)
            } else {
                0.0
            };
            for (k, kind, e) in energies {
                let w = match kind {
                    Heat::SwitchConduction | Heat::DiodeConduction => part,
                    _ if t0 >= self.average_from => 1.0,
                    _ => 0.0,
                };
                self.devices[k].energies[kind as usize] += w * e;
            }
        }
        self.point = to;
        Ok(())
    }

    /// [`Self::advance`] over the points up to `to` in the intervals of the length `interval` (s) of the
    /// trace: a device without heat capacity gets the mean loss of each of them.
    #[allow(clippy::too_many_arguments)]
    fn advance_by(
        &mut self,
        res: &SwitchingResult,
        to: usize,
        interval: f64,
        pulses: &[Pulse],
        t_j: &[f64],
        record: bool,
    ) -> Result<()> {
        let mut rest = pulses;
        while self.point < to {
            let bin = interval_of(&res.times, self.point + 1, interval);
            let end = (self.point + 1..=to)
                .take_while(|&p| interval_of(&res.times, p, interval) == bin)
                .last()
                .unwrap_or(to);
            // An event at the last point heats the next interval.
            let here = if end == to {
                rest.len()
            } else {
                rest.partition_point(|x| x.0 < res.times[end])
            };
            self.advance(res, end, &rest[..here], t_j, record)?;
            rest = &rest[here..];
        }
        Ok(())
    }

    /// The trace on the points `times` (s) with the losses averaged over `loss_interval` (s).
    fn trace(&self, times: &[f64], loss_interval: f64) -> ThermalTrace {
        let bin = |p: usize| interval_of(times, p, loss_interval);
        let devices = self
            .devices
            .iter()
            .zip(self.t_j.iter().zip(&self.energy))
            .map(|(d, (t_j, energy))| {
                let ends = [times.first(), times.last()].map(|t| *t.unwrap_or(&0.0));
                let range = TemperatureRange::of(times, t_j, ends[0], ends[1]);
                let mut loss = vec![0.0; times.len()];
                let mut first = 1;
                while first < times.len() {
                    let last = (first..times.len())
                        .take_while(|&p| bin(p) == bin(first))
                        .last()
                        .unwrap_or(first);
                    let span = times[last] - times[first - 1];
                    let e: f64 = energy[first..=last].iter().sum();
                    let mean = if span > 0.0 { e / span } else { 0.0 };
                    loss[first..=last].iter_mut().for_each(|x| *x = mean);
                    first = last + 1;
                }
                if times.len() > 1 {
                    loss[0] = loss[1];
                }
                JunctionTrace {
                    device: d.spec.name.clone(),
                    loss,
                    t_j_min: range.min,
                    t_j_max: range.max,
                    t_j_mean: range.mean,
                    t_j: t_j.clone(),
                }
            })
            .collect();
        ThermalTrace {
            times: times.to_vec(),
            loss_interval,
            devices,
            nodes: self.nodes.clone(),
        }
    }

    /// Mean losses over the averaging window of the length `span` (s), per device and per element.
    fn mean_losses(&self, span: f64) -> (Vec<DeviceLosses>, Vec<ElementLosses>) {
        let mut elements = Vec::new();
        let mut devices = Vec::new();
        for d in &self.devices {
            let [conduction, switching, diode, recovery] = d.energies.map(|e| e / span);
            let mut push = |name: &str, conduction, switching, reverse_recovery| {
                elements.push(ElementLosses {
                    element: name.to_owned(),
                    device: d.spec.name.clone(),
                    conduction,
                    switching,
                    reverse_recovery,
                });
            };
            if let Some((n, _)) = &d.spec.switch {
                push(n, conduction, switching, 0.0);
            }
            if let Some((n, _)) = &d.spec.diode {
                push(n, diode, 0.0, recovery);
            }
            devices.push(DeviceLosses {
                name: d.spec.name.clone(),
                losses: Losses {
                    conduction: conduction + diode,
                    switching: switching + recovery,
                },
                turn_on: d.turn_on.worst(d.energies[Heat::Switching as usize]),
            });
        }
        (devices, elements)
    }
}

/// Number of the interval of the length `interval` (s) that holds the middle of the segment which ends
/// at the point `p` ≥ 1 of `times` (s).
fn interval_of(times: &[f64], p: usize, interval: f64) -> f64 {
    let t = 0.5 * (times[p - 1] + times[p]);
    (t / interval + 1e-9).floor()
}

fn check_interval(what: &str, t: f64) -> Result<()> {
    if t.is_finite() && t > 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "{what} = {t} s must be finite and > 0"
        )))
    }
}

/// Switching transient of the circuit `c` with the junction temperatures of its devices over time (see
/// the [module docs](self)). `devices` are the models of its semiconductors, `thermal` the network with
/// its heat capacities; `x0`, `opts`, `control` and `observer` are those of
/// [`Circuit::switching_transient_controlled`]. The on-state parameters of the device elements in `c`
/// are replaced by those of the models.
///
/// Errors: those of the transient, of [`apply_junction_temperatures`] and of the device models;
/// [`Error::InvalidParameter`] for the options, for `device_nodes` of the wrong length, without a device
/// and for `opts.record_from` after the start (every point is needed);
/// [`Error::SingularMatrix`] for a node without a path to ambient or to a fixed temperature;
/// [`Error::ThermalRunaway`] for a junction temperature above `thermal.options.t_j_max`.
#[allow(clippy::too_many_arguments)]
pub fn switching_transient_thermal(
    c: &Circuit,
    devices: &[DeviceSpec],
    thermal: &CircuitThermal,
    run: &ThermalRunOptions,
    opts: &SwitchingOptions,
    x0: Option<&[f64]>,
    control: Option<(&ControlLoop, &mut dyn Controller)>,
    observer: &mut dyn FnMut(Progress) -> Control,
) -> Result<ThermalRun> {
    check_interval("update_interval", run.update_interval)?;
    if (opts.t_stop - opts.t_start) / run.update_interval > MAX_SWITCHING_STEPS as f64 {
        return Err(Error::InvalidParameter(format!(
            "update_interval = {} s is too short: more than {MAX_SWITCHING_STEPS} updates in the run",
            run.update_interval
        )));
    }
    if opts.record_from > opts.t_start {
        return Err(Error::InvalidParameter(
            "a run with junction temperatures has to record from its start".into(),
        ));
    }
    if !(run.average_from >= opts.t_start && run.average_from < opts.t_stop) {
        return Err(Error::InvalidParameter(format!(
            "average_from = {} s must lie in the run from {} s to {} s",
            run.average_from, opts.t_start, opts.t_stop
        )));
    }
    let mut th = Integrator::new(c, devices, thermal, run.average_from, &run.record_nodes)?;
    set_start(&mut th.model, &run.start, thermal.t_ambient)?;
    th.start();
    let mut t_j = th.model.t_j();
    // The controller can measure the junction temperatures of the interval.
    let names: Vec<String> = devices.iter().map(|d| d.name.clone()).collect();
    let measured = RefCell::new(t_j.clone());
    let mut circuit = c.clone();
    apply_junction_temperatures(&mut circuit, devices, &t_j)?;

    // One interval of the network; the temperatures at its end are those of the next one.
    let mut interval = |res: &SwitchingResult| -> Result<Vec<(usize, f64, f64)>> {
        let to = res.times.len() - 1;
        let events = th.events..res.events.len();
        let mut pulses = Vec::new();
        th.hard_pulses(res, events.clone(), &t_j, &mut pulses)?;
        th.soft_pulses(res, events.clone(), to, &mut pulses);
        pulses.sort_by(|a, b| a.0.total_cmp(&b.0));
        th.advance(res, to, &pulses, &t_j, true)?;
        th.events = events.end;
        t_j = th.model.t_j();
        measured.borrow_mut().clone_from(&t_j);
        let mut new = Vec::new();
        for (d, s) in th.devices.iter().zip(th.on_states(&t_j)?) {
            new.extend(d.elements.0.map(|j| (j, s.switch.1, s.switch.0)));
            new.extend(d.elements.1.map(|j| (j, s.diode.1, s.diode.0)));
        }
        Ok(new)
    };
    let update = OnStateUpdate {
        interval: run.update_interval,
        update: &mut interval,
    };
    let setup = RunSetup {
        control: control.map(|(l, c)| (l, c as &mut dyn Controller)),
        on_state: Some(update),
        t_j: Some((&names, &measured)),
        ..RunSetup::default()
    };
    let Run {
        waveforms,
        trace: control,
        ..
    } = circuit.run_switching(opts, x0, setup, observer, MAX_RECORDED_VALUES)?;
    interval(&waveforms)?;
    let (t_a, t_b) = (run.average_from, waveforms.times[waveforms.times.len() - 1]);
    let (device_losses, element_losses) = th.mean_losses(t_b - t_a);
    let losses = CircuitLosses {
        period: t_b - t_a,
        devices: device_losses,
        power: power_balance(&circuit, &waveforms, (t_a, t_b))?,
    };
    Ok(ThermalRun {
        control,
        thermal: th.trace(&waveforms.times, run.update_interval),
        losses,
        element_losses,
        node_temperatures: th.model.node_temperatures().to_vec(),
        waveforms,
    })
}

/// Absolute zero in °C.
const T_ABS_ZERO: f64 = -273.15;

/// Number of equal steps of [`heating_times`].
const HEATING_STEPS: usize = 1000;

/// Times in s from 0 to `t_stop` (s) for a [`heating_curve`]: 1000 equal steps, and before them 20 points per
/// decade from 10⁻⁶·`t_stop` on, so that small heat capacities next to large ones show their rise.
///
/// Errors: [`Error::InvalidParameter`] for a `t_stop` that is not finite and > 0 or too small to divide.
pub fn heating_times(t_stop: f64) -> Result<Vec<f64>> {
    check_interval("t_stop", t_stop)?;
    let step = t_stop / HEATING_STEPS as f64;
    let early = (0..).map(|k| t_stop * 10f64.powf(-6.0 + f64::from(k) / 20.0));
    let mut times = vec![0.0];
    // Up to where the equal steps are the finer ones.
    times.extend(early.take_while(|t| t * (10f64.powf(0.05) - 1.0) < step));
    times.extend((1..HEATING_STEPS).map(|k| k as f64 * step));
    times.push(t_stop);
    times.sort_by(f64::total_cmp);
    // A point of both series is one point, also where the two differ by a rounding error.
    times.dedup_by(|b, a| *b - *a <= 1e-9 * *b);
    if times.len() < HEATING_STEPS || step < f64::MIN_POSITIVE {
        return Err(Error::InvalidParameter(format!(
            "t_stop = {t_stop} s is too short"
        )));
    }
    Ok(times)
}

/// Temperatures over time of a thermal `network` without devices: only its constant heat sources, its fixed
/// temperatures and the ambient temperature `t_ambient` (°C) act. `times` are the points in s (at least two,
/// not decreasing; the first one has the temperatures of `start`), `record_nodes` the indices of the nodes to
/// record. The result is exact at every point, whatever their distance ([`ThermalScheme::Exponential`]).
/// A node without heat capacity follows the others at once, so it leaves its temperature of `start` within
/// the first step.
///
/// Errors: [`Error::InvalidParameter`] for the times, the start temperatures, an unknown node or a recorded
/// temperature below absolute zero (heat sources that take out more heat than can flow in);
/// [`Error::SingularMatrix`] for a node without heat capacity that no resistance connects to the others.
pub fn heating_curve(
    network: &ThermalNetwork,
    t_ambient: f64,
    start: &ThermalStart,
    times: &[f64],
    record_nodes: &[usize],
) -> Result<ThermalTrace> {
    let (from, to) = match (times.first(), times.last()) {
        (Some(&a), Some(&b)) if b > a => (a, b),
        _ => {
            return Err(Error::InvalidParameter(
                "a heating curve needs times that increase".into(),
            ))
        }
    };
    if !times.iter().all(|t| t.is_finite()) || times.windows(2).any(|w| w[1] < w[0]) {
        return Err(Error::InvalidParameter(
            "the times of a heating curve must be finite and must not decrease".into(),
        ));
    }
    // The model wants a heat source: one without heat.
    let mut model = ThermalTransient::network(network, &[0], ThermalScheme::Exponential)?;
    if let Some(n) = record_nodes.iter().find(|&&n| n >= model.node_count()) {
        return Err(Error::InvalidParameter(format!(
            "record_nodes: the thermal network has no node {n}"
        )));
    }
    set_start(&mut model, start, t_ambient)?;
    let mut nodes: Vec<NodeTrace> = (record_nodes.iter())
        .map(|&node| NodeTrace {
            node,
            t: Vec::with_capacity(times.len()),
        })
        .collect();
    for p in 0..times.len() {
        let h = if p == 0 { 0.0 } else { times[p] - times[p - 1] };
        if h > 0.0 {
            model.step(h, &[0.0], t_ambient)?;
        }
        for n in &mut nodes {
            let t = model.node_temperatures()[n.node];
            if t < T_ABS_ZERO {
                return Err(Error::InvalidParameter(format!(
                    "the heat sources cool node {} below absolute zero ({t} °C at {} s)",
                    n.node, times[p]
                )));
            }
            n.t.push(t);
        }
    }
    Ok(ThermalTrace {
        times: times.to_vec(),
        loss_interval: to - from,
        devices: Vec::new(),
        nodes,
    })
}

/// Sets the temperatures of `start` at the ambient temperature `t_ambient` (°C).
fn set_start(model: &mut ThermalTransient, start: &ThermalStart, t_ambient: f64) -> Result<()> {
    match start {
        ThermalStart::Ambient => model.reset(t_ambient),
        ThermalStart::Uniform(t) => {
            let t = vec![*t; model.node_count()];
            model.set_node_temperatures(&t)
        }
        ThermalStart::Nodes(t) => model.set_node_temperatures(t),
    }
}

/// Junction temperatures over one period of a circuit in a periodic steady state (see the
/// [module docs](self)): `res` holds exactly the period, and `t_j` in °C are the temperatures at which
/// it was simulated and at which the device models are taken, one per device. The network starts in the
/// state that repeats after the period, whatever its time constants. The mean of each trace is the
/// steady-state temperature for the mean losses. [`JunctionTrace::loss`] is averaged over
/// `loss_interval` in s (finite, > 0), e.g. one switching period. `record_nodes` are further nodes of
/// the network to record.
///
/// Errors: [`Error::InvalidParameter`] for an empty record, a wrong number of temperatures or nodes and
/// the ranges of the device models; [`Error::SingularMatrix`] for a node without a path to ambient or to
/// a fixed temperature; [`Error::ThermalRunaway`] for a junction temperature above
/// `thermal.options.t_j_max`.
pub fn periodic_junction_temperature(
    c: &Circuit,
    res: &SwitchingResult,
    devices: &[DeviceSpec],
    t_j: &[f64],
    thermal: &CircuitThermal,
    loss_interval: f64,
    record_nodes: &[usize],
) -> Result<ThermalTrace> {
    check_interval("loss_interval", loss_interval)?;
    let (t_a, t_b) = match (res.times.first(), res.times.last()) {
        (Some(&a), Some(&b)) if b > a => (a, b),
        _ => return Err(Error::InvalidParameter("empty switching result".into())),
    };
    res.require_all(c, "junction temperature")?;
    if t_j.len() != devices.len() {
        return Err(Error::InvalidParameter(format!(
            "t_j needs {} junction temperatures (°C)",
            devices.len()
        )));
    }
    let mut th = Integrator::new(c, devices, thermal, t_a, record_nodes)?;
    let last = res.events.partition_point(|e| e.t < t_b);
    let mut pulses = Vec::new();
    th.hard_pulses(res, 0..last, t_j, &mut pulses)?;
    for (k, d) in th.devices.iter().enumerate() {
        if let (Some(js), Some(jd)) = d.elements {
            if d.spec.c_oss > 0.0 {
                let v = d.spec.v_commutation;
                let e = zvs_oss_energies(c, res, (t_a, t_b), js, jd, d.spec.c_oss, v);
                pulses.extend(e.into_iter().map(|(t, e)| (t, k, Heat::Switching, e)));
            }
        }
    }
    pulses.sort_by(|a, b| a.0.total_cmp(&b.0));
    // The points at the end of the period after the last segment belong to the next one.
    let to = res.times.partition_point(|&t| t < t_b);
    let on = th.on_states(t_j)?;
    let mut mean = vec![0.0; devices.len()];
    for p in 1..=to {
        th.conduction(res, p, &on, |k, _, e| mean[k] += e / (t_b - t_a))?;
    }
    for &(_, k, _, e) in &pulses {
        mean[k] += e / (t_b - t_a);
    }
    th.model.set_steady_state(&mean, thermal.t_ambient)?;
    let mut start = th.model.clone();
    start.set_periodic_state(t_b - t_a, |m| {
        std::mem::swap(&mut th.model, m);
        th.advance_by(res, to, loss_interval, &pulses, t_j, false)?;
        std::mem::swap(&mut th.model, m);
        Ok(())
    })?;
    th.model = start;
    th.point = 0;
    th.start();
    th.advance_by(res, to, loss_interval, &pulses, t_j, true)?;
    Ok(th.trace(&res.times[..=to], loss_interval))
}
