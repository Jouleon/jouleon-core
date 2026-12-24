//! Sampled closed-loop control of a switched circuit: a [`Controller`] (the caller's code)
//! reads voltages and currents at fixed sampling instants and sets the duty cycles of PWM
//! gates while the transient runs ([`Circuit::switching_transient_controlled`]).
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
//! Limits: only duty cycles can be set (not the frequency or the phase of a carrier), and a
//! gate with sine modulation cannot be controlled. The periodic steady state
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
        }
    }

    /// Checks the ranges documented on the fields and that every signal and gate exists in
    /// `c`; a gate may follow one output only and has no sine modulation.
    ///
    /// Errors: [`Error::InvalidParameter`].
    pub fn validate(&self, c: &Circuit) -> Result<()> {
        self.resolve(c).map(|_| ())
    }

    /// Element or node indices of the inputs and gates.
    fn resolve(&self, c: &Circuit) -> Result<Resolved> {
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
        let element = |name: &str| c.elements.iter().position(|e| e.name == name);
        let mut inputs = Vec::with_capacity(self.inputs.len());
        for s in &self.inputs {
            inputs.push(match s {
                ControlSignal::Voltage { a, b } => {
                    if a.0.max(b.0) > c.node_count() {
                        return bad(format!("unknown node {} of an input", a.0.max(b.0)));
                    }
                    Input::Voltage(*a, *b)
                }
                ControlSignal::Current { element: name } => match element(name) {
                    Some(j) => Input::Current(j),
                    None => return bad(format!("input current of unknown element {name}")),
                },
            });
        }
        let mut gates: Vec<(usize, usize)> = Vec::new();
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
                let Some(j) = element(name) else {
                    return bad(format!("unknown gate element {name}"));
                };
                let Some(pwm) = c.elements[j].gate() else {
                    return bad(format!("{name} has no gate signal"));
                };
                if pwm.sine.is_some() {
                    return bad(format!("{name} has sine modulation, its duty is not free"));
                }
                if gates.iter().any(|&(g, _)| g == j) {
                    return bad(format!("{name} is set twice"));
                }
                gates.push((j, k));
            }
        }
        if gates.is_empty() {
            return bad("no output: the controller must set at least one gate".into());
        }
        Ok(Resolved { inputs, gates })
    }
}

/// An input as node or element indices.
#[derive(Debug, Clone, Copy)]
pub(super) enum Input {
    /// v_a − v_b (V).
    Voltage(NodeId, NodeId),
    /// Current of element j (A).
    Current(usize),
}

struct Resolved {
    inputs: Vec<Input>,
    /// (element, output) per controlled gate.
    gates: Vec<(usize, usize)>,
}

/// What the controller gets at a sampling instant.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ControlSample<'a> {
    /// Sampling instant t_k in s (absolute time of the run).
    pub t: f64,
    /// Number of the sample in this run (count, from 0).
    pub index: usize,
    /// Values of [`ControlLoop::inputs`] (V or A).
    pub inputs: &'a [f64],
}

/// The control law, called once per sampling instant in time order. It owns its state (an
/// integrator, a filter, the previous samples), so every run needs a fresh one.
///
/// Any closure `FnMut(&ControlSample, &mut [f64]) -> Result<()>` is a controller.
pub trait Controller {
    /// Reads `sample` and writes the duty cycles (dimensionless; limited to [0, 1] by the PWM)
    /// into `duty`, one per [`ControlLoop::outputs`]. `duty` holds the values of the previous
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

/// What the controller saw and set in a run, one entry per sample.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ControlTrace {
    /// Sampling instants t_k in s.
    pub times: Vec<f64>,
    /// `inputs[j][k]`: value (V or A) of input j at `times[k]`.
    pub inputs: Vec<Vec<f64>>,
    /// `duties[j][k]`: duty cycle (dimensionless, limited to [0, 1]) of output j computed from
    /// the sample at `times[k]`; it acts from the first period start at or after
    /// `times[k] + t_delay`.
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

/// One controlled gate: the reference signal of the current carrier period and its last edges.
#[derive(Debug, Clone)]
struct Gate {
    output: usize,
    period: f64,
    /// Start of period 0 (s): phase·T.
    t_0: f64,
    t_dead: f64,
    complementary: bool,
    /// Number of the current period.
    k: f64,
    /// Duty of the current period, limited.
    duty: f64,
    /// Whether the reference signal was high at the end of the previous period.
    was_high: bool,
    /// Time of the last rising edge of the reference signal (s), −∞ for none. An edge of the
    /// current period may lie ahead.
    rise: f64,
    /// Time of the last falling edge (s), −∞ for none, likewise.
    fall: f64,
    /// `rise` and `fall` before the current period.
    before: (f64, f64),
}

impl Gate {
    fn new(output: usize, pwm: &Pwm, duty: f64, t: f64, tol: f64) -> Self {
        let period = pwm.period();
        let t_0 = pwm.phase * period;
        let mut g = Gate {
            output,
            period,
            t_0,
            t_dead: pwm.t_dead,
            complementary: pwm.complementary,
            k: ((t + tol - t_0) / period).floor(),
            duty: 0.0,
            was_high: false,
            rise: f64::NEG_INFINITY,
            fall: f64::NEG_INFINITY,
            before: (f64::NEG_INFINITY, f64::NEG_INFINITY),
        };
        g.load(duty);
        g
    }

    /// Start of the current period (s).
    fn start(&self) -> f64 {
        self.t_0 + self.k * self.period
    }

    /// Start of the next period (s).
    fn next_start(&self) -> f64 {
        self.t_0 + (self.k + 1.0) * self.period
    }

    /// Sets the duty of the current period: the reference signal is high on [t_p, t_p + d·T).
    fn load(&mut self, duty: f64) {
        self.duty = limit(duty);
        (self.rise, self.fall) = self.before;
        let t_p = self.start();
        if self.duty > 0.0 && !self.was_high {
            self.rise = t_p;
        }
        if self.duty > 0.0 && self.duty < 1.0 {
            self.fall = t_p + self.duty * self.period;
        } else if self.duty == 0.0 && self.was_high {
            self.fall = t_p;
        }
    }

    /// Goes on to the next period with `duty`.
    fn advance(&mut self, duty: f64) {
        self.was_high = self.duty >= 1.0;
        self.before = (self.rise, self.fall);
        self.k += 1.0;
        self.load(duty);
    }

    /// End of the high time of the reference signal in the current period (s).
    fn high_end(&self) -> f64 {
        if self.duty >= 1.0 {
            f64::INFINITY
        } else {
            self.start() + self.duty * self.period
        }
    }

    /// Gate state at `t` (s) in the current period.
    fn is_on(&self, t: f64) -> bool {
        let high = self.duty > 0.0 && t < self.high_end();
        if self.complementary {
            !high && t >= self.fall + self.t_dead
        } else {
            high && t >= self.rise + self.t_dead
        }
    }

    /// First possible gate edge after `t` + `tol` (s): the switching instants of the current
    /// period, at the latest the start of the next one.
    fn next_edge(&self, t: f64, tol: f64) -> f64 {
        let next = self.next_start();
        [
            self.high_end(),
            self.rise + self.t_dead,
            self.fall + self.t_dead,
        ]
        .into_iter()
        .filter(|&e| e > t + tol)
        .fold(next, f64::min)
    }
}

/// State of the control loop during a run.
pub(super) struct LoopState {
    spec: ControlLoop,
    inputs: Vec<Input>,
    gates: Vec<Gate>,
    /// Index in `gates` per circuit element.
    gate_of: Vec<Option<usize>>,
    /// Resolution of the event times (s).
    tol: f64,
    /// Number k of the next sampling instant.
    next_k: f64,
    /// Duties of the last sample.
    computed: Vec<f64>,
    /// Results on their way: (time available in s, duties).
    pending: VecDeque<(f64, Vec<f64>)>,
    /// Contents of the duty registers; `None` before the first result (the initial duties).
    register: Option<Vec<f64>>,
    pub(super) trace: ControlTrace,
}

impl LoopState {
    pub(super) fn new(spec: &ControlLoop, c: &Circuit, t_start: f64) -> Result<Self> {
        let r = spec.resolve(c)?;
        let pwm = |j: usize| c.elements[j].gate().expect("resolved gate");
        let shortest = r
            .gates
            .iter()
            .map(|&(j, _)| pwm(j).period())
            .fold(spec.t_sample, f64::min);
        let tol = TIME_RESOLUTION * shortest;
        let mut gate_of = vec![None; c.elements.len()];
        let mut gates = Vec::with_capacity(r.gates.len());
        for &(j, k) in &r.gates {
            gate_of[j] = Some(gates.len());
            let duty = spec.outputs[k].initial.unwrap_or(pwm(j).duty);
            gates.push(Gate::new(k, pwm(j), duty, t_start, tol));
        }
        let computed = (0..spec.outputs.len())
            .map(|k| {
                let g = gates.iter().find(|g| g.output == k);
                g.map_or(0.0, |g| g.duty)
            })
            .collect();
        Ok(Self {
            next_k: ((t_start - tol - spec.t_offset) / spec.t_sample).ceil(),
            inputs: r.inputs,
            gates,
            gate_of,
            tol,
            computed,
            pending: VecDeque::new(),
            register: None,
            trace: ControlTrace {
                times: Vec::new(),
                inputs: vec![Vec::new(); spec.inputs.len()],
                duties: vec![Vec::new(); spec.outputs.len()],
            },
            spec: spec.clone(),
        })
    }

    /// The next sampling instant (s), a breakpoint. All instants up to the current time are
    /// done ([`Self::process`]).
    pub(super) fn next_sample(&self) -> f64 {
        self.spec.t_offset + self.next_k * self.spec.t_sample
    }

    /// State of the gate of element `j` on the step that starts at `t` (s); `None` when the
    /// loop does not control it.
    pub(super) fn is_on(&self, t: f64, j: usize) -> Option<bool> {
        self.gate_of[j].map(|g| self.gates[g].is_on(t + self.tol))
    }

    /// First gate edge or period start of a controlled gate after `t` (s).
    pub(super) fn next_gate_edge(&self, t: f64) -> f64 {
        self.gates
            .iter()
            .map(|g| g.next_edge(t, self.tol))
            .fold(f64::INFINITY, f64::min)
    }

    /// Whether the loop controls element `j`.
    pub(super) fn controls(&self, j: usize) -> bool {
        self.gate_of[j].is_some()
    }

    /// Everything that is due at `t` (s): takes the sample (`read` gives an input from the
    /// solution right before `t`), runs the controller and loads the duty registers of the
    /// gates whose period starts at `t`. True when a gate started a new period or, at the
    /// start of the run (`first`), took over a new duty.
    pub(super) fn process(
        &mut self,
        t: f64,
        first: bool,
        controller: &mut dyn Controller,
        read: &dyn Fn(Input) -> f64,
    ) -> Result<bool> {
        while self.next_sample() <= t + self.tol {
            let t_k = self.next_sample();
            self.next_k += 1.0;
            let inputs: Vec<f64> = self.inputs.iter().map(|&i| read(i)).collect();
            let sample = ControlSample {
                t: t_k,
                index: self.trace.times.len(),
                inputs: &inputs,
            };
            controller.sample(&sample, &mut self.computed)?;
            if let Some(k) = self.computed.iter().position(|d| !d.is_finite()) {
                return Err(Error::NonFinite(format!(
                    "duty cycle {k} of the controller at t = {t_k} s"
                )));
            }
            self.computed.iter_mut().for_each(|d| *d = limit(*d));
            self.trace.times.push(t_k);
            for (w, v) in self.trace.inputs.iter_mut().zip(&inputs) {
                w.push(*v);
            }
            for (w, d) in self.trace.duties.iter_mut().zip(&self.computed) {
                w.push(*d);
            }
            self.pending
                .push_back((t_k + self.spec.t_delay, self.computed.clone()));
        }
        while self.pending.front().is_some_and(|p| p.0 <= t + self.tol) {
            self.register = self.pending.pop_front().map(|p| p.1);
        }
        let mut changed = false;
        for g in &mut self.gates {
            let new = self.register.as_ref().map(|r| r[g.output]);
            while g.next_start() <= t + self.tol {
                g.advance(new.unwrap_or(g.duty));
                changed = true;
            }
            if let Some(d) = new.filter(|_| first && (g.start() - t).abs() <= self.tol) {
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
        let mut g = Gate::new(0, pwm, duties[0], 0.0, tol);
        let mut on = Vec::new();
        for (k, _) in duties.iter().enumerate() {
            if k > 0 {
                g.advance(duties[k]);
            }
            for i in 0..1000 {
                on.push(g.is_on((k as f64 + i as f64 / 1000.0) * t + tol));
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
                let mut g = Gate::new(0, &p, p.duty, 0.0, tol);
                // From the second period on (the first may start before t = 0).
                for i in 0..5000 {
                    let x = (i as f64 + 0.5) / 1000.0 * t;
                    while g.next_start() <= x {
                        g.advance(p.duty);
                    }
                    assert_eq!(g.is_on(x), p.is_on(x), "{p:?} at {x}");
                    let (e, r) = (g.next_edge(x, tol), p.next_edge(x));
                    // The period start is an extra breakpoint.
                    let expected = r.min(g.next_start());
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
