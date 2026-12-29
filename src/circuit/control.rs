//! Sampled closed-loop control of a switched circuit: a [`Controller`] (the caller's code)
//! reads voltages and currents at fixed sampling instants, and when a comparator changes, and sets
//! duty cycles, switching frequencies, phase shifts or the states of switches while the transient runs
//! ([`Circuit::switching_transient_controlled`]).
//!
//! The model is the one of a digital controller with a PWM unit (Buso & Mattavelli, *Digital
//! Control in Power Electronics*, 2nd ed., Morgan & Claypool 2015, ch. 2 and 3: sampling,
//! computation delay, duty register that is loaded once per carrier period):
//!
//! ```text
//! sample k at t_k = t_offset + k·t_sample     inputs = left limit of the waveforms at t_k
//! controller                                  duty d_k = f(inputs, own state)
//! result available at t_k + t_delay           waits in the duty register
//! gate g, period start t_p                    takes the newest d_k with t_k + t_delay <= t_p
//! ```
//!
//! - **Sampling.** Every t_k is a breakpoint of the step control, so an input is a computed
//!   point, not an interpolation. When a switching edge falls on t_k, the inputs are the values
//!   right before the edge (a sample-and-hold that closes before the switch turns on). A sample
//!   at the start of the run has nothing before it: it reads the settled start solution, with
//!   the switches already in the states of the first period.
//! - **Delay.** With `t_delay` = `t_sample` = 1/f_sw the duty computed from the sample at the
//!   start of one period acts in the next one, the usual one-period delay of a
//!   microcontroller. `t_delay` = 0 is the ideal controller: a sample at a period start sets the
//!   duty of the same period.
//! - **PWM.** Each controlled gate keeps its [`Pwm`] carrier (frequency, phase, dead time,
//!   complementary or not); only the duty changes, once per carrier period, never inside one.
//!   Duties are limited to [0, 1], and a duty within [`DUTY_RESOLUTION`] of a limit is that
//!   limit. At 0 the reference signal stays low for the whole period (the switch stays off, its
//!   complementary switch on), at 1 it stays high. The dead time delays every turn-on after an
//!   edge of the reference signal; without an edge at a period boundary there is none.
//! - **The controller is not physics.** The core only calls it and never interprets it; with
//!   a constant duty the run is that of [`Circuit::switching_transient`].
//!
//! # Frequency, phase shift and direct switching
//!
//! [`ControlLoop::drives`] are further outputs, after the duty cycles in the values of the controller:
//!
//! - **Frequency** ([`DriveKind::Frequency`]). All gates of the output count their periods on one time
//!   base, like the phase-shifted compare channels of one timer: with θ the number of periods, a gate
//!   with the phase φ and the duty d is high for θ − φ in [k, k + d). A new frequency starts when θ is
//!   a whole number, so that the phase relations between the gates stay the same at every instant.
//! - **Phase shift** ([`DriveKind::Phase`]), added to [`Pwm::phase`]. The newest value sets the start
//!   of the next period of the gate; the period under way becomes longer or shorter (at least the high
//!   time, and a tenth of a period). A start that the new value puts into the past is made up for at
//!   once. In a thyristor bridge the phase shift of the gate pulses is the firing angle.
//! - **State** ([`DriveKind::State`]): the switches of the output are on (complementary ones off) from
//!   the instant at which the result acts, without a carrier; [`Pwm::t_dead`] delays every turn-on.
//! - **Level** ([`DriveKind::Level`]): the threshold of a comparator, e.g. the peak current that an
//!   outer voltage control asks for.
//!
//! # Comparators
//!
//! A [`Comparator`] watches a signal continuously. The step loop locates the instant at which the
//! signal crosses the threshold, to the resolution of the event times on the far side of it, and calls
//! the controller there with [`ControlSample::event`]. Its result acts after
//! [`ControlLoop::t_comparator`] (0: at once), and overtakes older results that are still on their way
//! for the same output. This gives hysteresis control (two comparators and a state output), peak
//! current control (a sample per period turns on, a comparator with a slope for the compensation turns
//! off) and turn-on at the current zero. Set the threshold of a current zero to a small positive
//! current when a diode ends the current: a blocked diode carries no negative current to detect.
//!
//! Limits: a gate with sine modulation cannot be controlled. The periodic steady state
//! ([`super::periodic_steady_state`]) knows nothing of the controller's own state, so a
//! closed loop is only available as a transient. [`super::control_design`] finds the gains of a
//! PI or PID voltage controller for it.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use super::{Circuit, NodeId, Pwm, SwitchingResult};
use crate::{Error, Result};

/// Smallest distance of a duty cycle from 0 and 1 (dimensionless): a duty closer to a limit is
/// the limit itself, because the solver does not resolve shorter pulses.
pub const DUTY_RESOLUTION: f64 = 1e-6;

/// Resolution of the event times of the control loop relative to the shortest period (sampling
/// or carrier): instants closer than this are the same instant. Equal to the look-ahead of the
/// gate states in the step loop.
const TIME_RESOLUTION: f64 = 1e-7;

/// Largest `t_delay` in sampling periods (count).
pub const MAX_DELAY_SAMPLES: f64 = 1000.0;

/// Largest upper limit of a [`DriveKind::Frequency`] in switching periods per sampling period (count):
/// more than that is a mistake in the unit, and the run would not come to an end.
pub const MAX_PERIODS_PER_SAMPLE: f64 = 1e6;

/// A signal that the controller reads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ControlSignal {
    /// Voltage v_a − v_b in V.
    Voltage {
        /// Positive node.
        a: NodeId,
        /// Negative node.
        b: NodeId,
    },
    /// Current in A of the element with this name, from its first to its second terminal.
    Current {
        /// Element name.
        element: String,
    },
    /// Junction temperature in °C of the device with this name ([`super::losses::DeviceSpec::name`]) at
    /// the last update of the temperatures; only in
    /// [`super::thermal_run::switching_transient_thermal`].
    JunctionTemperature {
        /// Device name.
        device: String,
    },
}

/// What an output of [`ControlLoop::drives`] sets.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DriveKind {
    /// Switching frequency in Hz of the gates, limited to `min` … `max` (0 < min ≤ max, finite).
    Frequency {
        /// Lowest frequency in Hz.
        min: f64,
        /// Highest frequency in Hz.
        max: f64,
    },
    /// Phase shift of the gates in periods (dimensionless), added to [`Pwm::phase`] and limited to
    /// `min` … `max` (−1 ≤ min ≤ max ≤ 1).
    Phase {
        /// Smallest shift (periods).
        min: f64,
        /// Largest shift (periods).
        max: f64,
    },
    /// State of the switches: above 0.5 on, else off (dimensionless; 1 or 0 in the trace).
    /// Complementary gates ([`Pwm::complementary`]) have the opposite state. Duty and phase of the gate
    /// signals have no meaning then, and [`Pwm::f_sw`] sets the resolution of the event times alone
    /// (1e-7 of its period): give the expected switching frequency.
    State,
    /// Threshold of comparators ([`ComparatorLevel::Output`]) in the unit of their signal. It has no
    /// gates.
    Level,
}

impl DriveKind {
    /// `v` within the range of the output.
    fn limit(&self, v: f64) -> f64 {
        match *self {
            DriveKind::Frequency { min, max } | DriveKind::Phase { min, max } => v.clamp(min, max),
            DriveKind::State => f64::from(u8::from(v > 0.5)),
            DriveKind::Level => v,
        }
    }
}

/// An output of the controller that is not a duty cycle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DriveOutput {
    /// What it sets.
    pub kind: DriveKind,
    /// Names of the switched elements with a gate that follow it. A gate can follow a duty cycle, a
    /// frequency and a phase shift, one output each, or a state alone.
    pub gates: Vec<String>,
    /// Value until the first result of the controller acts. `None`: the frequency of the gate signals,
    /// which has to be the same for all gates of the output; a phase shift, a state and a level of 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial: Option<f64>,
}

impl DriveOutput {
    /// Output of the given kind for the switches `gates`, without an initial value.
    pub fn new(kind: DriveKind, gates: Vec<String>) -> Self {
        Self {
            kind,
            gates,
            initial: None,
        }
    }

    /// Value at the start of a run; `None` for the frequency of the gate signals.
    fn start_value(&self) -> Option<f64> {
        let own = matches!(self.kind, DriveKind::Frequency { .. });
        self.initial
            .or((!own).then_some(0.0))
            .map(|v| self.kind.limit(v))
    }
}

/// Threshold of a [`Comparator`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComparatorLevel {
    /// Fixed value in V, A or °C (finite).
    Value(f64),
    /// The output with this index in [`ControlLoop::drives`], which has the kind [`DriveKind::Level`].
    Output(usize),
}

/// The changes of a [`Comparator`] that call the controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComparatorEdge {
    /// The signal rises above the threshold.
    Rising,
    /// The signal falls below the threshold.
    Falling,
    /// Both.
    Both,
}

/// A comparator: calls the controller when a signal crosses a threshold ([module docs](self)).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Comparator {
    /// The signal.
    pub signal: ControlSignal,
    /// Threshold right after a sampling instant.
    pub level: ComparatorLevel,
    /// Slope of the threshold after each sampling instant in the unit of the signal per s (finite),
    /// from which it starts again at `level`. Negative values compensate the slope of a peak current
    /// control with duty cycles above 0.5.
    #[serde(default)]
    pub slope: f64,
    /// Changes that call the controller.
    pub edge: ComparatorEdge,
}

impl Comparator {
    /// Comparator without a slope.
    pub fn new(signal: ControlSignal, level: ComparatorLevel, edge: ComparatorEdge) -> Self {
        Self {
            signal,
            level,
            slope: 0.0,
            edge,
        }
    }
}

/// A duty cycle that the controller sets, and the gates that follow it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DutyOutput {
    /// Names of the switch or IGBT elements that follow this duty. The two switches of a phase
    /// leg belong to the same output; the complementary one is on for 1 − d
    /// ([`Pwm::complementary`]).
    pub gates: Vec<String>,
    /// Duty cycle (dimensionless, 0 ≤ d ≤ 1) until the first result of the controller is
    /// available; `None` takes [`Pwm::duty`] of each gate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial: Option<f64>,
}

/// Timing and connections of a control loop (see the [module docs](self)).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ControlLoop {
    /// Sampling period t_sample in s (finite, > 0).
    pub t_sample: f64,
    /// Time of the first sample in s (0 ≤ t_offset < t_sample), counted from t = 0.
    #[serde(default)]
    pub t_offset: f64,
    /// Time from a sample until its result can be taken over by the PWM, in s (0 ≤ t_delay ≤
    /// [`MAX_DELAY_SAMPLES`]·t_sample). 0 is the ideal controller, a real one needs about one
    /// sampling period ([`Self::new`]).
    pub t_delay: f64,
    /// Signals the controller reads, in the order of [`ControlSample::inputs`].
    pub inputs: Vec<ControlSignal>,
    /// Duty cycles the controller sets, in the order of its `duty` argument.
    pub outputs: Vec<DutyOutput>,
    /// Frequencies, phase shifts, states and thresholds the controller sets; they follow the duty
    /// cycles in its `duty` argument.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub drives: Vec<DriveOutput>,
    /// Comparators that call the controller between the samples.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub comparators: Vec<Comparator>,
    /// Time from the change of a comparator until the result of the controller acts, in s (0 ≤
    /// t_comparator ≤ [`MAX_DELAY_SAMPLES`]·t_sample): comparator and gate driver.
    #[serde(default)]
    pub t_comparator: f64,
}

impl ControlLoop {
    /// Loop with sampling period `t_sample` (s), first sample at 0 s and a delay of one
    /// sampling period, without inputs and outputs.
    pub fn new(t_sample: f64) -> Self {
        Self {
            t_sample,
            t_offset: 0.0,
            t_delay: t_sample,
            inputs: Vec::new(),
            outputs: Vec::new(),
            drives: Vec::new(),
            comparators: Vec::new(),
            t_comparator: 0.0,
        }
    }

    /// Checks the ranges documented on the fields and that every signal and gate exists in
    /// `c`; a gate may follow one output of a kind only, one state output alone, and has no sine
    /// modulation. The names of the devices of junction temperatures are not checked here.
    ///
    /// Errors: [`Error::InvalidParameter`].
    pub fn validate(&self, c: &Circuit) -> Result<()> {
        self.resolve(c, None).map(|_| ())
    }

    /// Limits the values of the controller to the ranges of their outputs.
    pub(super) fn limit_outputs(&self, values: &mut [f64]) {
        let (duties, drives) = values.split_at_mut(self.outputs.len());
        duties.iter_mut().for_each(|d| *d = limit(*d));
        for (v, d) in drives.iter_mut().zip(&self.drives) {
            *v = d.kind.limit(*v);
        }
    }

    /// Element or node indices of the inputs and gates; `devices` are the devices with a junction
    /// temperature, `None` if they are not known here.
    fn resolve(&self, c: &Circuit, devices: Option<&[String]>) -> Result<Resolved> {
        let bad = |m: String| Err(Error::InvalidParameter(format!("control loop: {m}")));
        if !(self.t_sample.is_finite() && self.t_sample > 0.0) {
            return bad(format!(
                "t_sample = {} s must be finite and > 0",
                self.t_sample
            ));
        }
        if !(self.t_offset >= 0.0 && self.t_offset < self.t_sample) {
            return bad(format!(
                "t_offset = {} s must be in [0, t_sample)",
                self.t_offset
            ));
        }
        if !(self.t_delay >= 0.0 && self.t_delay <= MAX_DELAY_SAMPLES * self.t_sample) {
            return bad(format!(
                "t_delay = {} s must be in [0, {MAX_DELAY_SAMPLES}·t_sample]",
                self.t_delay
            ));
        }
        if !(self.t_comparator >= 0.0 && self.t_comparator <= MAX_DELAY_SAMPLES * self.t_sample) {
            return bad(format!(
                "t_comparator = {} s must be in [0, {MAX_DELAY_SAMPLES}·t_sample]",
                self.t_comparator
            ));
        }
        let element = |name: &str| c.elements.iter().position(|e| e.name == name);
        let signal = |s: &ControlSignal, what: &str| -> Result<Input> {
            let bad = |m: String| Err(Error::InvalidParameter(format!("control loop: {m}")));
            Ok(match s {
                ControlSignal::Voltage { a, b } => {
                    if a.0.max(b.0) > c.node_count() {
                        return bad(format!("unknown node {} of {what}", a.0.max(b.0)));
                    }
                    Input::Voltage(*a, *b)
                }
                ControlSignal::Current { element: name } => match element(name) {
                    Some(j) => Input::Current(j),
                    None => return bad(format!("{what} current of unknown element {name}")),
                },
                ControlSignal::JunctionTemperature { device } => match devices {
                    None => Input::Temperature(0),
                    Some([]) => {
                        return bad(format!(
                        "{what} T_j of {device}: only a run with junction temperatures over time \
                             has it"
                    ))
                    }
                    Some(d) => match d.iter().position(|n| n == device) {
                        Some(k) => Input::Temperature(k),
                        None => return bad(format!("{what} T_j of unknown device {device}")),
                    },
                },
            })
        };
        let inputs = self
            .inputs
            .iter()
            .map(|s| signal(s, "input"))
            .collect::<Result<Vec<_>>>()?;
        let mut gates: Vec<ResolvedGate> = Vec::new();
        for (k, o) in self.outputs.iter().enumerate() {
            if let Some(d) = o.initial {
                if !(0.0..=1.0).contains(&d) {
                    return bad(format!("initial duty {d} must be in [0, 1]"));
                }
            }
            if o.gates.is_empty() {
                return bad(format!("output {k} has no gate"));
            }
            for name in &o.gates {
                let g = resolve_gate(c, &mut gates, name)?;
                if g.duty.replace(k).is_some() {
                    return bad(format!("{name} is set twice"));
                }
            }
        }
        for (k, o) in self.drives.iter().enumerate() {
            let k = self.outputs.len() + k;
            let range = |min: f64, max: f64, lo: f64, hi: f64| lo <= min && min <= max && max <= hi;
            let f_max = MAX_PERIODS_PER_SAMPLE / self.t_sample;
            let ok = match o.kind {
                DriveKind::Frequency { min, max } => range(min, max, f64::MIN_POSITIVE, f_max),
                DriveKind::Phase { min, max } => range(min, max, -1.0, 1.0),
                DriveKind::State | DriveKind::Level => true,
            };
            if !ok {
                return bad(format!(
                    "output {k}: the limits of {:?} are not valid",
                    o.kind
                ));
            }
            if o.initial.is_some_and(|v| !v.is_finite()) {
                return bad(format!("output {k}: the initial value must be finite"));
            }
            if o.gates.is_empty() != (o.kind == DriveKind::Level) {
                return bad(format!(
                    "output {k} needs at least one gate, except a level, which has none"
                ));
            }
            for name in &o.gates {
                let g = resolve_gate(c, &mut gates, name)?;
                let place = match o.kind {
                    DriveKind::Frequency { .. } => &mut g.frequency,
                    DriveKind::Phase { .. } => &mut g.phase,
                    _ => &mut g.state,
                };
                if place.replace(k).is_some() {
                    return bad(format!("{name} is set twice"));
                }
            }
            if matches!(o.kind, DriveKind::Frequency { .. }) && o.initial.is_none() {
                let f = |name: &String| {
                    let e = c.elements.iter().find(|e| e.name == *name);
                    e.and_then(|e| e.gate()).map(|g| g.f_sw)
                };
                if o.gates.iter().any(|g| f(g) != f(&o.gates[0])) {
                    return bad(format!(
                        "output {k}: gates with different frequencies need an initial frequency"
                    ));
                }
            }
        }
        for g in &gates {
            if g.state.is_some() && (g.duty.is_some() || g.frequency.is_some() || g.phase.is_some())
            {
                return bad(format!(
                    "{} has a state output and cannot follow another one",
                    c.elements[g.element].name
                ));
            }
        }
        if gates.is_empty() {
            return bad("no output: the controller must set at least one gate".into());
        }
        let mut watched = Vec::with_capacity(self.comparators.len());
        for w in &self.comparators {
            watched.push(signal(&w.signal, "comparator")?);
            let level = match w.level {
                ComparatorLevel::Value(v) => v.is_finite(),
                ComparatorLevel::Output(k) => self
                    .drives
                    .get(k)
                    .is_some_and(|d| d.kind == DriveKind::Level),
            };
            if !(level && w.slope.is_finite()) {
                return bad(
                    "a comparator needs a finite threshold or an output of the kind level, and a \
                     finite slope"
                        .into(),
                );
            }
        }
        Ok(Resolved {
            inputs,
            gates,
            watched,
        })
    }
}

/// The entry of the element `name` in `gates`, a new one if it has none yet.
fn resolve_gate<'g>(
    c: &Circuit,
    gates: &'g mut Vec<ResolvedGate>,
    name: &str,
) -> Result<&'g mut ResolvedGate> {
    let bad = |m: String| Err(Error::InvalidParameter(format!("control loop: {m}")));
    let Some(j) = c.elements.iter().position(|e| e.name == name) else {
        return bad(format!("unknown gate element {name}"));
    };
    let Some(pwm) = c.elements[j].gate() else {
        return bad(format!("{name} has no gate signal"));
    };
    if pwm.sine.is_some() {
        return bad(format!("{name} has sine modulation, its duty is not free"));
    }
    let at = gates.iter().position(|g| g.element == j);
    let at = at.unwrap_or_else(|| {
        gates.push(ResolvedGate {
            element: j,
            ..ResolvedGate::default()
        });
        gates.len() - 1
    });
    Ok(&mut gates[at])
}

/// An input as node or element indices.
#[derive(Debug, Clone, Copy)]
pub(super) enum Input {
    /// v_a − v_b (V).
    Voltage(NodeId, NodeId),
    /// Current of element j (A).
    Current(usize),
    /// Junction temperature of device k (°C).
    Temperature(usize),
}

/// A controlled gate: its element, and the outputs that it follows (index in the values of the
/// controller).
#[derive(Debug, Clone, Default)]
struct ResolvedGate {
    element: usize,
    duty: Option<usize>,
    frequency: Option<usize>,
    phase: Option<usize>,
    state: Option<usize>,
}

struct Resolved {
    inputs: Vec<Input>,
    gates: Vec<ResolvedGate>,
    /// Signals of the comparators.
    watched: Vec<Input>,
}

/// What the controller gets at a sampling instant.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ControlSample<'a> {
    /// Sampling instant t_k, or the instant of a comparator, in s (absolute time of the run).
    pub t: f64,
    /// Number of the call in this run (count, from 0).
    pub index: usize,
    /// Values of [`ControlLoop::inputs`] (V, A or °C).
    pub inputs: &'a [f64],
    /// Index in [`ControlLoop::comparators`] of the comparator that has changed; `None` at a sampling
    /// instant.
    pub event: Option<usize>,
}

/// The control law, called once per sampling instant and change of a comparator, in time order. It owns its state (an
/// integrator, a filter, the previous samples), so every run needs a fresh one.
///
/// Any closure `FnMut(&ControlSample, &mut [f64]) -> Result<()>` is a controller.
pub trait Controller {
    /// Reads `sample` and writes the duty cycles (dimensionless; limited to [0, 1] by the PWM)
    /// into `duty`, one per [`ControlLoop::outputs`], followed by the values of
    /// [`ControlLoop::drives`] (limited to their range). `duty` holds the values of the previous
    /// sample (at the first one the initial duties), so an untouched entry keeps its value.
    ///
    /// An error ends the run and is returned unchanged.
    fn sample(&mut self, sample: &ControlSample<'_>, duty: &mut [f64]) -> Result<()>;
}

impl<F> Controller for F
where
    F: FnMut(&ControlSample<'_>, &mut [f64]) -> Result<()>,
{
    fn sample(&mut self, sample: &ControlSample<'_>, duty: &mut [f64]) -> Result<()> {
        self(sample, duty)
    }
}

/// What the controller saw and set in a run, one entry per call: the samples, and the changes of the
/// comparators in between.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ControlTrace {
    /// Instants of the calls in s: t_k and the changes of comparators.
    pub times: Vec<f64>,
    /// `inputs[j][k]`: value (V, A or °C) of input j at `times[k]`.
    pub inputs: Vec<Vec<f64>>,
    /// `duties[j][k]`: duty cycle (dimensionless, limited to [0, 1]) of output j computed from
    /// the sample at `times[k]`; it acts from the first period start at or after
    /// `times[k] + t_delay`. The values of [`ControlLoop::drives`] follow after the duty cycles.
    pub duties: Vec<Vec<f64>>,
}

/// Result of [`Circuit::switching_transient_controlled`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlledResult {
    /// Waveforms of the closed loop.
    pub waveforms: SwitchingResult,
    /// Samples and duty cycles of the controller.
    pub trace: ControlTrace,
}

/// Duty limited to [0, 1], with the values within [`DUTY_RESOLUTION`] of a limit at the limit.
fn limit(d: f64) -> f64 {
    if d < DUTY_RESOLUTION {
        0.0
    } else if d > 1.0 - DUTY_RESOLUTION {
        1.0
    } else {
        d
    }
}

/// Counter of the carrier periods. Its number θ(t) grows by one per period; it is linear in time while
/// the period stays the same, and a new period (a controlled frequency) starts at a whole number.
#[derive(Debug, Clone)]
struct TimeBase {
    /// Output with the frequency; `None` for the fixed one of the gate signal.
    output: Option<usize>,
    /// Period in s.
    period: f64,
    /// Instant (s) at which θ was `n_0`; both 0 until the period changes for the first time.
    t_0: f64,
    n_0: f64,
    /// Whole part of θ now.
    n: f64,
}

impl TimeBase {
    fn new(output: Option<usize>, period: f64, t: f64, tol: f64) -> Self {
        Self {
            output,
            period,
            t_0: 0.0,
            n_0: 0.0,
            n: ((t + tol) / period).floor(),
        }
    }

    /// Instant (s) with θ = `k` + `phase`.
    fn at(&self, k: f64, phase: f64) -> f64 {
        self.t_0 + (phase * self.period + (k - self.n_0) * self.period)
    }

    /// θ at `t` (s).
    fn count(&self, t: f64) -> f64 {
        self.n_0 + (t - self.t_0) / self.period
    }

    /// The next whole number (s), at which a new frequency starts.
    fn next_period(&self) -> f64 {
        self.at(self.n + 1.0, 0.0)
    }

    /// Goes on to the next whole number, with the period `period` (s) from there on.
    fn advance(&mut self, period: f64) {
        let t = self.next_period();
        self.n += 1.0;
        if period != self.period {
            (self.period, self.t_0, self.n_0) = (period, t, self.n);
        }
    }
}

/// Shortest carrier period after a change of the phase shift, in periods.
const MIN_PERIOD: f64 = 0.1;

/// One controlled gate: the reference signal of the current carrier period and its last edges.
#[derive(Debug, Clone)]
struct Gate {
    /// Outputs that set the duty, the phase shift and the state of this gate.
    duty_output: Option<usize>,
    phase_output: Option<usize>,
    state_output: Option<usize>,
    /// Index of the time base.
    base: usize,
    /// Phase of the period starts (periods), with the phase shift of the controller.
    phase: f64,
    /// Phase of the gate signal itself (periods).
    own_phase: f64,
    t_dead: f64,
    complementary: bool,
    /// Number of the current period, which started at θ = k + `start`.
    k: f64,
    start: f64,
    /// Duty of the current period, limited; 1 or 0 with a state output.
    duty: f64,
    /// Whether the reference signal was high at the end of the previous period.
    was_high: bool,
    /// Whether the reference signal rises at the start of the current period.
    rises: bool,
    /// Whether it falls in the current period (at the end of the duty, or at the start with duty 0).
    falls: bool,
    /// Last rising and falling edge (s) before the current period, −∞ for none; with a state output
    /// the last ones at all.
    before: (f64, f64),
    /// Edges (s) of the current period that were over when the period of the time base changed.
    past: (Option<f64>, Option<f64>),
}

impl Gate {
    fn new(pwm: &Pwm, base: usize, phase: f64, duty: f64, b: &TimeBase, t: f64, tol: f64) -> Self {
        let all = pwm.phase + phase;
        let mut g = Gate {
            duty_output: None,
            phase_output: None,
            state_output: None,
            base,
            phase: all,
            own_phase: pwm.phase,
            t_dead: pwm.t_dead,
            complementary: pwm.complementary,
            k: ((t + tol - all * b.period) / b.period).floor(),
            start: all,
            duty: 0.0,
            was_high: false,
            rises: false,
            falls: false,
            before: (f64::NEG_INFINITY, f64::NEG_INFINITY),
            past: (None, None),
        };
        g.load(duty);
        g
    }

    /// Start of the current period (s).
    fn start(&self, b: &TimeBase) -> f64 {
        b.at(self.k, self.start)
    }

    /// Start of the next period (s). A new phase shift moves it, but not before the end of the high
    /// time.
    fn next_start(&self, b: &TimeBase) -> f64 {
        let next = b.at(self.k + 1.0, self.phase);
        if self.phase_output.is_none() {
            return next;
        }
        let high = if self.duty < 1.0 { self.duty } else { 0.0 };
        next.max(self.start(b) + high.max(MIN_PERIOD) * b.period)
    }

    /// Sets the duty of the current period: the reference signal is high on [t_p, t_p + d·T).
    fn load(&mut self, duty: f64) {
        self.duty = limit(duty);
        self.past = (None, None);
        self.rises = self.duty > 0.0 && !self.was_high;
        self.falls = self.duty < 1.0 && (self.duty > 0.0 || self.was_high);
    }

    /// Last or coming rising edge of the reference signal (s), −∞ for none.
    fn rise(&self, b: &TimeBase) -> f64 {
        if let Some(t) = self.past.0 {
            t
        } else if self.rises {
            self.start(b)
        } else {
            self.before.0
        }
    }

    /// Last or coming falling edge (s), likewise.
    fn fall(&self, b: &TimeBase) -> f64 {
        if let Some(t) = self.past.1 {
            t
        } else if self.falls {
            self.start(b) + self.duty * b.period
        } else {
            self.before.1
        }
    }

    /// Keeps the edges up to `t` (s) where they were: the period of the time base `b` changes there.
    fn keep_edges(&mut self, b: &TimeBase, t: f64) {
        self.past = (
            Some(self.rise(b)).filter(|&e| e <= t),
            Some(self.fall(b)).filter(|&e| e <= t),
        );
    }

    /// Goes on to the next period with `duty` at the instant `t` (s) or shortly before.
    fn advance(&mut self, duty: f64, b: &TimeBase, t: f64, tol: f64) {
        self.before = (self.rise(b), self.fall(b));
        self.was_high = self.duty >= 1.0;
        let next = self.next_start(b);
        let planned = self.phase_output.is_none()
            || (next == b.at(self.k + 1.0, self.phase) && next > t - 2.0 * tol);
        self.k += 1.0;
        // A phase shift that puts the start before now: the period starts now.
        self.start = if planned {
            self.phase
        } else {
            b.count(next.max(t)) - self.k
        };
        self.load(duty);
    }

    /// Sets the reference signal to `high` at `t` (s): a gate with a state output.
    fn set(&mut self, high: bool, t: f64) {
        if high != (self.duty > 0.0) {
            if high {
                self.before.0 = t;
            } else {
                self.before.1 = t;
            }
            self.duty = f64::from(u8::from(high));
        }
    }

    /// End of the high time of the reference signal in the current period (s).
    fn high_end(&self, b: &TimeBase) -> f64 {
        if self.duty >= 1.0 {
            f64::INFINITY
        } else {
            self.start(b) + self.duty * b.period
        }
    }

    /// Gate state at `t` (s) in the current period.
    fn is_on(&self, t: f64, b: &TimeBase) -> bool {
        let (high, rise, fall) = if self.state_output.is_some() {
            (self.duty > 0.0, self.before.0, self.before.1)
        } else {
            let high = self.duty > 0.0 && t < self.high_end(b);
            (high, self.rise(b), self.fall(b))
        };
        if self.complementary {
            !high && t >= fall + self.t_dead
        } else {
            high && t >= rise + self.t_dead
        }
    }

    /// First possible gate edge after `t` + `tol` (s): the switching instants of the current
    /// period, at the latest the start of the next one.
    fn next_edge(&self, t: f64, tol: f64, b: &TimeBase) -> f64 {
        let (next, high_end, rise, fall) = if self.state_output.is_some() {
            (f64::INFINITY, f64::INFINITY, self.before.0, self.before.1)
        } else {
            let edges = (self.high_end(b), self.rise(b), self.fall(b));
            (self.next_start(b), edges.0, edges.1, edges.2)
        };
        [high_end, rise + self.t_dead, fall + self.t_dead]
            .into_iter()
            .filter(|&e| e > t + tol)
            .fold(next, f64::min)
    }
}

/// A comparator in a run.
struct Watch {
    input: Input,
    /// Threshold at the last sampling instant (V, A or °C) or the output with it.
    level: ComparatorLevel,
    slope: f64,
    edge: ComparatorEdge,
    /// Whether the signal is above the threshold; `None` before the start.
    above: Option<bool>,
}

/// Outputs on their way to the gates.
struct Pending {
    /// Instant (s) at which they act.
    t: f64,
    /// Number of the call of the controller that set them.
    call: usize,
    /// (output, value).
    values: Vec<(usize, f64)>,
}

/// State of the control loop during a run.
pub(super) struct LoopState {
    spec: ControlLoop,
    inputs: Vec<Input>,
    bases: Vec<TimeBase>,
    gates: Vec<Gate>,
    /// Index in `gates` per circuit element.
    gate_of: Vec<Option<usize>>,
    watches: Vec<Watch>,
    /// Resolution of the event times (s).
    tol: f64,
    /// Number k of the next sampling instant.
    next_k: f64,
    /// Start of the ramps of the thresholds: the last sampling instant (s).
    ramp_from: f64,
    /// Values of the outputs after the last call of the controller.
    computed: Vec<f64>,
    /// Results on their way, by the time at which they act.
    pending: VecDeque<Pending>,
    /// Whether an output acts at once and not from the next carrier period on.
    direct: bool,
    /// Values that act, and the call they are from; `None` before the first result (the initial
    /// values).
    register: Vec<Option<(f64, usize)>>,
    /// Most samples of the trace (count).
    max_samples: usize,
    pub(super) trace: ControlTrace,
}

/// Most consecutive actions of comparators at one instant (count); more are an oscillation without
/// delay.
pub(super) const MAX_EVENTS_AT_ONCE: usize = 32;

impl LoopState {
    /// `devices` are the names of the devices whose junction temperatures the run knows.
    pub(super) fn new(
        spec: &ControlLoop,
        c: &Circuit,
        devices: &[String],
        t_start: f64,
        max_values: usize,
    ) -> Result<Self> {
        let r = spec.resolve(c, Some(devices))?;
        let pwm = |j: usize| c.elements[j].gate().expect("resolved gate");
        let duties = spec.outputs.len();
        // Shortest period: of the samples, the gate signals and the highest frequencies.
        let mut shortest = spec.t_sample;
        for g in &r.gates {
            shortest = shortest.min(match g.frequency.map(|k| &spec.drives[k - duties].kind) {
                Some(DriveKind::Frequency { max, .. }) => 1.0 / max,
                _ => pwm(g.element).period(),
            });
        }
        let tol = TIME_RESOLUTION * shortest;
        let mut gate_of = vec![None; c.elements.len()];
        let mut bases: Vec<TimeBase> = Vec::new();
        let mut gates = Vec::with_capacity(r.gates.len());
        // Values of the outputs at the start: the given ones, else those of the first gate.
        let mut computed: Vec<Option<f64>> = spec
            .outputs
            .iter()
            .map(|o| o.initial.map(limit))
            .chain(spec.drives.iter().map(DriveOutput::start_value))
            .collect();
        for g in &r.gates {
            let pwm = pwm(g.element);
            let known = g
                .frequency
                .and_then(|k| bases.iter().position(|b| b.output == Some(k)));
            let base = known.unwrap_or_else(|| {
                let period = match g.frequency {
                    Some(k) => 1.0 / *computed[k].get_or_insert(pwm.f_sw),
                    None => pwm.period(),
                };
                bases.push(TimeBase::new(g.frequency, period, t_start, tol));
                bases.len() - 1
            });
            let phase = g.phase.and_then(|k| computed[k]).unwrap_or(0.0);
            let duty = match (g.state, g.duty) {
                (Some(k), _) => computed[k].unwrap_or(0.0),
                (_, Some(k)) => spec.outputs[k].initial.unwrap_or(pwm.duty),
                _ => pwm.duty,
            };
            let mut gate = Gate::new(pwm, base, phase, duty, &bases[base], t_start, tol);
            if let Some(k) = g.duty {
                computed[k].get_or_insert(gate.duty);
            }
            gate.duty_output = g.duty;
            gate.phase_output = g.phase;
            gate.state_output = g.state;
            gate_of[g.element] = Some(gates.len());
            gates.push(gate);
        }
        let watches = spec
            .comparators
            .iter()
            .zip(&r.watched)
            .map(|(w, &input)| Watch {
                input,
                level: w.level,
                slope: w.slope,
                edge: w.edge,
                above: None,
            })
            .collect();
        let outputs = computed.len();
        let direct = spec
            .drives
            .iter()
            .any(|d| !matches!(d.kind, DriveKind::Frequency { .. }));
        Ok(Self {
            next_k: ((t_start - tol - spec.t_offset) / spec.t_sample).ceil(),
            ramp_from: t_start,
            inputs: r.inputs,
            bases,
            gates,
            gate_of,
            watches,
            tol,
            computed: computed.into_iter().map(|v| v.unwrap_or(0.0)).collect(),
            pending: VecDeque::new(),
            direct,
            register: vec![None; outputs],
            max_samples: max_values / (1 + spec.inputs.len() + outputs),
            trace: ControlTrace {
                times: Vec::new(),
                inputs: vec![Vec::new(); spec.inputs.len()],
                duties: vec![Vec::new(); outputs],
            },
            spec: spec.clone(),
        })
    }

    fn next_sampling_instant(&self) -> f64 {
        self.spec.t_offset + self.next_k * self.spec.t_sample
    }

    /// The next instant (s) at which the loop acts by itself, a breakpoint: a sample, or a result that
    /// acts at once. All instants up to the current time are done ([`Self::process`]).
    pub(super) fn next_sample(&self) -> f64 {
        let acts = self.pending.front().filter(|_| self.direct);
        acts.map_or(f64::INFINITY, |p| p.t)
            .min(self.next_sampling_instant())
    }

    /// State of the gate of element `j` on the step that starts at `t` (s); `None` when the
    /// loop does not control it.
    pub(super) fn is_on(&self, t: f64, j: usize) -> Option<bool> {
        self.gate_of[j].map(|g| {
            let g = &self.gates[g];
            g.is_on(t + self.tol, &self.bases[g.base])
        })
    }

    /// First gate edge or period start of a controlled gate after `t` (s).
    pub(super) fn next_gate_edge(&self, t: f64) -> f64 {
        let bases = self.bases.iter().filter(|b| b.output.is_some());
        self.gates
            .iter()
            .map(|g| g.next_edge(t, self.tol, &self.bases[g.base]))
            .chain(bases.map(TimeBase::next_period))
            .fold(f64::INFINITY, f64::min)
    }

    /// Whether the loop controls element `j`.
    pub(super) fn controls(&self, j: usize) -> bool {
        self.gate_of[j].is_some()
    }

    /// Resolution of the event times (s).
    pub(super) fn resolution(&self) -> f64 {
        self.tol
    }

    pub(super) fn has_comparators(&self) -> bool {
        !self.watches.is_empty()
    }

    /// Distance of the signal of a comparator from its threshold at `t` (s), positive while its state
    /// holds; `None` before the start.
    fn margin(&self, w: &Watch, t: f64, read: &dyn Fn(Input) -> f64) -> Option<f64> {
        let level = match w.level {
            ComparatorLevel::Value(v) => v,
            ComparatorLevel::Output(k) => {
                let k = self.spec.outputs.len() + k;
                self.register[k].map_or(
                    self.spec.drives[k - self.spec.outputs.len()]
                        .start_value()
                        .unwrap_or(0.0),
                    |r| r.0,
                )
            }
        };
        let over = read(w.input) - (level + w.slope * (t - self.ramp_from));
        w.above.map(|above| if above { over } else { -over })
    }

    /// Takes the state of the comparators from the solution at the start of the run.
    pub(super) fn start_comparators(&mut self, t: f64, read: &dyn Fn(Input) -> f64) {
        for k in 0..self.watches.len() {
            self.watches[k].above = Some(true);
            let over = self.margin(&self.watches[k], t, read);
            self.watches[k].above = over.map(|x| x > 0.0);
        }
    }

    /// Fraction of the step from `t` to `t` + `ht` (s) at which the first comparator changes, by linear
    /// interpolation between the solutions at both ends.
    pub(super) fn crossing(
        &self,
        t: f64,
        ht: f64,
        start: &dyn Fn(Input) -> f64,
        end: &dyn Fn(Input) -> f64,
    ) -> Option<f64> {
        let fractions = self.watches.iter().filter_map(|w| {
            let g1 = self.margin(w, t + ht, end).filter(|&g| g < 0.0)?;
            let g0 = self.margin(w, t, start)?;
            Some(if g0 > 0.0 { g0 / (g0 - g1) } else { 0.0 })
        });
        fractions.reduce(f64::min)
    }

    /// Whether a comparator has to change at `t` (s) with the solution `read`.
    pub(super) fn comparator_due(&self, t: f64, read: &dyn Fn(Input) -> f64) -> bool {
        let due = |w: &Watch| self.margin(w, t, read).is_some_and(|g| g < 0.0);
        self.watches.iter().any(due)
    }

    /// Runs the controller at `t` (s), for the comparator `event` or for a sample, and puts its result
    /// on its way.
    fn call(
        &mut self,
        t: f64,
        event: Option<usize>,
        controller: &mut dyn Controller,
        read: &dyn Fn(Input) -> f64,
    ) -> Result<()> {
        let call = self.trace.times.len();
        if call >= self.max_samples {
            return Err(Error::InvalidParameter(format!(
                "control loop: more than {} samples and events of comparators: shorten the run",
                self.max_samples
            )));
        }
        let inputs: Vec<f64> = self.inputs.iter().map(|&i| read(i)).collect();
        let sample = ControlSample {
            t,
            index: call,
            inputs: &inputs,
            event,
        };
        let before = self.computed.clone();
        controller.sample(&sample, &mut self.computed)?;
        if let Some(k) = self.computed.iter().position(|d| !d.is_finite()) {
            let what = if k < self.spec.outputs.len() {
                "duty cycle"
            } else {
                "output"
            };
            return Err(Error::NonFinite(format!(
                "{what} {k} of the controller at t = {t} s"
            )));
        }
        self.spec.limit_outputs(&mut self.computed);
        self.trace.times.push(t);
        for (w, v) in self.trace.inputs.iter_mut().zip(&inputs) {
            w.push(*v);
        }
        for (w, d) in self.trace.duties.iter_mut().zip(&self.computed) {
            w.push(*d);
        }
        // Only the outputs that change are on their way: a result of a comparator can overtake that of
        // a sample, which must not undo it later.
        let all = call == 0;
        let values: Vec<(usize, f64)> = (self.computed.iter().zip(&before))
            .enumerate()
            .filter(|(_, (new, old))| all || new != old)
            .map(|(k, (new, _))| (k, *new))
            .collect();
        if !values.is_empty() {
            let delay = match event {
                Some(_) => self.spec.t_comparator,
                None => self.spec.t_delay,
            };
            let p = Pending {
                t: t + delay,
                call,
                values,
            };
            let at = self.pending.partition_point(|q| q.t <= p.t);
            self.pending.insert(at, p);
        }
        Ok(())
    }

    /// Everything that is due at `t` (s): the comparators that change and the sample (`read` gives an
    /// input from the solution right before `t`) run the controller; its results that act now reach the
    /// gates. True when a gate signal started a new period or changed, or, at the start of the run
    /// (`first`), took over a new duty.
    pub(super) fn process(
        &mut self,
        t: f64,
        first: bool,
        controller: &mut dyn Controller,
        read: &dyn Fn(Input) -> f64,
    ) -> Result<bool> {
        for k in 0..self.watches.len() {
            let w = &self.watches[k];
            if self.margin(w, t, read).is_none_or(|g| g >= 0.0) {
                continue;
            }
            let above = w.above != Some(true);
            let calls = match w.edge {
                ComparatorEdge::Rising => above,
                ComparatorEdge::Falling => !above,
                ComparatorEdge::Both => true,
            };
            self.watches[k].above = Some(above);
            if calls {
                self.call(t, Some(k), controller, read)?;
            }
        }
        while self.next_sampling_instant() <= t + self.tol {
            let t_k = self.next_sampling_instant();
            self.next_k += 1.0;
            self.ramp_from = t_k;
            self.call(t_k, None, controller, read)?;
        }
        while self.pending.front().is_some_and(|p| p.t <= t + self.tol) {
            let Some(p) = self.pending.pop_front() else {
                break;
            };
            for (k, v) in p.values {
                // Not if a later call has set it already.
                if self.register[k].is_none_or(|r| r.1 <= p.call) {
                    self.register[k] = Some((v, p.call));
                }
            }
        }
        let value = |k: Option<usize>| k.and_then(|k| self.register[k]).map(|r| r.0);
        for (at, b) in self.bases.iter_mut().enumerate() {
            while b.output.is_some() && b.next_period() <= t + self.tol {
                let period = value(b.output).map_or(b.period, |f| 1.0 / f);
                let zero = b.next_period();
                for g in self.gates.iter_mut().filter(|g| g.base == at) {
                    if period != b.period {
                        g.keep_edges(b, zero);
                    }
                }
                b.advance(period);
            }
        }
        let mut changed = false;
        for g in &mut self.gates {
            if let Some(high) = value(g.state_output) {
                changed |= (high > 0.0) != (g.duty > 0.0);
                g.set(high > 0.0, t);
            }
            if g.state_output.is_some() {
                continue;
            }
            let b = &self.bases[g.base];
            if let Some(shift) = value(g.phase_output) {
                g.phase = g.own_phase + shift;
            }
            let new = value(g.duty_output);
            while g.next_start(b) <= t + self.tol {
                g.advance(new.unwrap_or(g.duty), b, t, self.tol);
                changed = true;
            }
            if let Some(d) = new.filter(|_| first && (g.start(b) - t).abs() <= self.tol) {
                g.load(d);
                changed = true;
            }
        }
        Ok(changed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On-intervals of a gate over `n` periods with the given duties, sampled at 1/1000 T.
    fn pattern(pwm: &Pwm, duties: &[f64]) -> Vec<(usize, usize)> {
        let t = pwm.period();
        let tol = 1e-7 * t;
        let b = TimeBase::new(None, t, 0.0, tol);
        let mut g = Gate::new(pwm, 0, 0.0, duties[0], &b, 0.0, tol);
        let mut on = Vec::new();
        for (k, _) in duties.iter().enumerate() {
            if k > 0 {
                g.advance(duties[k], &b, k as f64 * t, tol);
            }
            for i in 0..1000 {
                on.push(g.is_on((k as f64 + i as f64 / 1000.0) * t + tol, &b));
            }
        }
        let mut out = Vec::new();
        let mut start = None;
        for (i, &s) in on.iter().chain(&[false]).enumerate() {
            match (s, start) {
                (true, None) => start = Some(i),
                (false, Some(a)) => {
                    out.push((a, i));
                    start = None;
                }
                _ => {}
            }
        }
        out
    }

    /// Dead time 50/1000 T: high side delayed after each rising edge of the reference signal,
    /// low side after each falling edge, no dead time and no gap where the signal has no edge
    /// (duty 0 after a period that ended low, duty 1 after duty 1).
    #[test]
    fn gate_pattern_with_changing_duty_and_dead_time() {
        let hs = Pwm {
            t_dead: 0.05e-5,
            ..Pwm::new(1e5, 0.5)
        };
        let duties = [0.3, 0.0, 0.6, 1.0, 1.0, 0.0, 0.5];
        assert_eq!(
            pattern(&hs, &duties),
            vec![(50, 300), (2050, 2600), (3050, 5000), (6050, 6500)]
        );
        assert_eq!(
            pattern(&hs.complement(), &duties),
            // [350, 2000): no turn-off at the start of the period with duty 0. Duty 1 → 0 at
            // 5000: the falling edge lies on the period start.
            vec![(350, 2000), (2650, 3000), (5050, 6000), (6550, 7000)]
        );
    }

    /// Without duty changes the states and edges are those of [`Pwm`].
    #[test]
    fn constant_duty_equals_pwm() {
        for pwm in [
            Pwm::new(1e5, 0.3),
            Pwm {
                phase: 0.4,
                t_dead: 2e-7,
                ..Pwm::new(1e5, 0.7)
            },
        ] {
            for p in [pwm.clone(), pwm.complement()] {
                let (t, tol) = (p.period(), 1e-7 * p.period());
                let b = TimeBase::new(None, t, 0.0, tol);
                let mut g = Gate::new(&p, 0, 0.0, p.duty, &b, 0.0, tol);
                // From the second period on (the first may start before t = 0).
                for i in 0..5000 {
                    let x = (i as f64 + 0.5) / 1000.0 * t;
                    while g.next_start(&b) <= x {
                        g.advance(p.duty, &b, x, tol);
                    }
                    assert_eq!(g.is_on(x, &b), p.is_on(x), "{p:?} at {x}");
                    let (e, r) = (g.next_edge(x, tol, &b), p.next_edge(x));
                    // The period start is an extra breakpoint.
                    let expected = r.min(g.next_start(&b));
                    assert!((e - expected).abs() < 1e-9 * t || e < r, "{e} {r}");
                }
            }
        }
    }

    #[test]
    fn duty_is_limited_and_resolved() {
        assert_eq!(limit(-3.0), 0.0);
        assert_eq!(limit(1e-7), 0.0);
        assert_eq!(limit(7.0), 1.0);
        assert_eq!(limit(1.0 - 1e-7), 1.0);
        assert_eq!(limit(0.25), 0.25);
    }
}
