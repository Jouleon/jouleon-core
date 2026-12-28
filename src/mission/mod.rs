//! Simulation mode 4: mission (load) profiles and thermal long-term simulation.
//!
//! [`simulate_mission`] runs a [`ThermalTransient`] model over a [`LoadProfile`] (seconds to
//! hours) and exchanges losses and junction temperatures every time step: at the start of each
//! step the caller's loss function gets the operating point and the current junction
//! temperatures and returns the losses, which are then held constant over the step (explicit
//! coupling, strategy §5.4). The thermal update itself is exact or implicit (see
//! [`crate::thermal::transient`]), so the step size limits only how fast the losses follow the
//! temperature and the profile.
//!
//! # Time grid
//!
//! The steps never straddle a profile row: every segment `[time[i], time[i+1]]` of every
//! repetition is split into `⌈Δt/h_max⌉` equal steps. The operating point of a step is the
//! profile value at the step midpoint (equal to the segment value for a step profile and to
//! the mean over the step for a linear one), so step profiles are reproduced exactly.
//!
//! # Results
//!
//! The junction temperature history is recorded every `record_every` steps; maximum, minimum,
//! loss energy and the rainflow cycles ([`rainflow()`], ASTM E1049-85) use every step.

use serde::{Deserialize, Serialize};

use crate::circuit::Control;
use crate::thermal::ThermalTransient;
use crate::{Error, Result};

pub mod lifetime;
pub mod profile;
pub mod rainflow;

#[cfg(test)]
mod verification;

pub use lifetime::{mission_lifetime, LifetimeModel, LifetimeResult};
pub use profile::{Interpolation, LoadProfile};
pub use rainflow::{
    rainflow, rainflow_hysteresis, rainflow_repeating, reversals, reversals_hysteresis,
    RainflowCycle,
};

/// Where the ambient temperature of a mission comes from.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Ambient {
    /// Constant ambient temperature in °C (finite, above −273.15 °C).
    Constant(f64),
    /// Profile channel with this index, in °C, sampled like the operating point.
    Channel(usize),
}

/// Initial thermal state of a mission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum InitialState {
    /// Every node at the ambient temperature of the first step.
    #[default]
    Ambient,
    /// Keep the state the caller set on the [`ThermalTransient`] (e.g. with
    /// [`ThermalTransient::set_steady_state`]).
    Current,
}

/// Options of [`simulate_mission`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MissionOptions {
    /// Largest time step in s (finite, `> 0`). Default 0.1 s.
    pub h_max: f64,
    /// Ambient temperature source. Default 25 °C constant.
    pub t_ambient: Ambient,
    /// Initial state. Default: at ambient.
    pub initial: InitialState,
    /// Record every n-th step (`≥ 1`); the initial state and the last step are always
    /// recorded. Default 1.
    pub record_every: usize,
    /// Also record every network node temperature (memory: nodes × samples). Default false.
    pub record_nodes: bool,
    /// Junction temperature limit in °C (finite); above it the run stops with
    /// [`Error::ThermalRunaway`]. Default 1000 °C.
    pub t_j_max: f64,
    /// Largest number of steps (`≥ 1`); a longer mission is rejected before it starts.
    /// Default 5·10⁷.
    pub max_steps: usize,
    /// Range threshold of the rainflow hysteresis filter in K (finite, `≥ 0`;
    /// [`rainflow::reversals_hysteresis`]): swings below it are removed before counting.
    /// Default 0 (no filter).
    #[serde(default)]
    pub rainflow_hysteresis: f64,
}

/// A lumped one-node thermal model attached to a mission (e.g. an inductor): heat capacity
/// `c_th` and resistance `r_th` to a reference node. The coupling is one-way, as in mode 1:
/// the attached loss does not heat the reference node.
///
/// Per step h with the loss P held constant and the reference temperature T_ref taken at the
/// end of the step, the exact solution of `C·dT/dt = P − (T − T_ref)/R` is
/// `T₁ = T_ref + (T₀ − T_ref)·e^(−h/τ) + R·P·(1 − e^(−h/τ))`, τ = R·C; with `c_th = 0` (or
/// `r_th = 0`) the node follows `T = T_ref + R·P`. It starts at the ambient temperature of the
/// first step.
///
/// Accuracy: the update is exact for a loss and reference that are constant over the step.
/// The loss is evaluated at the start-of-step temperatures and the reference is taken at the
/// step end, so with a temperature-dependent loss or a moving reference the scheme is first
/// order in h (as the electro-thermal coupling of the main network). With `c_th = 0` this is
/// one fixed-point (Picard) step per time step: the node lags the converged
/// `T = T_ref + R·P(T)` by one step. One-way coupling: with
/// [`AttachedReference::Node`] on a heat sink, the sink (and the junctions on it) are cooler
/// by `R_sa·P_attached` than with the attached loss included.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AttachedThermal {
    /// Thermal resistance to the reference node in K/W (finite, ≥ 0).
    pub r_th: f64,
    /// Heat capacity in J/K (finite, ≥ 0).
    pub c_th: f64,
    /// The reference node.
    pub reference: AttachedReference,
}

/// Reference node of an [`AttachedThermal`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttachedReference {
    /// The ambient temperature of the step.
    Ambient,
    /// Node `i` of the main model ([`ThermalTransient::node_temperatures`], e.g. the heat-sink
    /// node of a shared heat sink).
    Node(usize),
}

impl Default for MissionOptions {
    fn default() -> Self {
        Self {
            h_max: 0.1,
            t_ambient: Ambient::Constant(25.0),
            initial: InitialState::Ambient,
            record_every: 1,
            record_nodes: false,
            t_j_max: 1000.0,
            max_steps: 50_000_000,
            rainflow_hysteresis: 0.0,
        }
    }
}

/// Progress of a running mission, passed to the observer after every step.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct MissionProgress {
    /// Mission time at the end of the step in s.
    pub t: f64,
    /// Mission duration in s.
    pub t_end: f64,
    /// Steps done (count).
    pub steps: usize,
    /// Total steps of the mission (count).
    pub steps_total: usize,
}

impl MissionProgress {
    /// Progress before the first step of a mission of `t_end` in s, e.g. for a loss function that itself
    /// reports to the observer. `steps_total` is 0: unknown.
    pub fn start(t_end: f64) -> Self {
        Self {
            t: 0.0,
            t_end,
            steps: 0,
            steps_total: 0,
        }
    }
}

/// Result of [`simulate_mission`]. Recorded series are indexed `[source][sample]` (or
/// `[node][sample]`) and share the sample times `time`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MissionResult {
    /// Channel names of the profile (operating-point parameters).
    pub names: Vec<String>,
    /// Sample times in s (first sample 0 s = initial state).
    pub time: Vec<f64>,
    /// Junction temperature per heat source and sample in °C.
    pub t_j: Vec<Vec<f64>>,
    /// Loss per heat source in W: mean power over the interval ending at the sample (the
    /// first sample holds the power of the first step).
    pub losses: Vec<Vec<f64>>,
    /// Ambient temperature of the step ending at each sample in °C (first sample: first step).
    pub t_ambient: Vec<f64>,
    /// Node temperatures `[node][sample]` in °C when `record_nodes` is set and the model is a
    /// network (case/sink nodes: see [`crate::thermal::SharedHeatsink::transient_network`]);
    /// empty otherwise.
    pub node_temperatures: Vec<Vec<f64>>,
    /// Highest junction temperature per source over all steps in °C.
    pub t_j_max: Vec<f64>,
    /// Lowest junction temperature per source over all steps in °C.
    pub t_j_min: Vec<f64>,
    /// Loss energy per source, `∫P dt` in J.
    pub energy: Vec<f64>,
    /// Rainflow cycles of `T_j(t)` per source over all steps (range ΔT_j in K, mean in °C).
    pub cycles: Vec<Vec<RainflowCycle>>,
    /// Rainflow cycles per source of one pass of the mission repeated without end
    /// ([`rainflow::rainflow_repeating`]: the residue of `cycles` closed into full cycles);
    /// the basis of [`lifetime::mission_lifetime`].
    #[serde(default)]
    pub cycles_repeating: Vec<Vec<RainflowCycle>>,
    /// Number of time steps.
    pub steps: usize,
}

/// [`simulate_mission_observed`] without an observer.
pub fn simulate_mission<F>(
    profile: &LoadProfile,
    thermal: &mut ThermalTransient,
    loss_fn: F,
    options: &MissionOptions,
) -> Result<MissionResult>
where
    F: FnMut(f64, &[f64], &[f64]) -> Result<Vec<f64>>,
{
    simulate_mission_observed(profile, thermal, loss_fn, options, &mut |_| {
        Control::Continue
    })
}

/// Thermal long-term simulation over a load profile (see the module docs).
///
/// `loss_fn(t, op, t_j)` gets the step start time `t` in s, the operating point `op` (profile
/// channel values, see [`LoadProfile`]) and the junction temperatures `t_j` in °C (one per
/// heat source) and returns the losses in W (one per heat source, finite). It runs on the
/// caller's thread; its errors are passed through. `thermal` ends in the final state.
///
/// `observer` is called after every step; [`Control::Stop`] ends the run with
/// [`Error::Cancelled`].
///
/// Errors: [`Error::InvalidParameter`] for an invalid profile or options, a wrong ambient
/// channel or a wrong or non-finite loss vector; [`Error::ThermalRunaway`] when a junction
/// exceeds `options.t_j_max`; [`Error::NonFinite`] from the thermal update.
pub fn simulate_mission_observed<F>(
    profile: &LoadProfile,
    thermal: &mut ThermalTransient,
    loss_fn: F,
    options: &MissionOptions,
    observer: &mut dyn FnMut(MissionProgress) -> Control,
) -> Result<MissionResult>
where
    F: FnMut(f64, &[f64], &[f64]) -> Result<Vec<f64>>,
{
    simulate_mission_attached(profile, thermal, &[], loss_fn, options, observer)
}

/// [`simulate_mission_observed`] with further one-node heat sources `attached`
/// ([`AttachedThermal`]) after the sources of `thermal`: `loss_fn` gets and returns one
/// temperature / loss per source of `thermal` followed by one per attached node, and every
/// result series (junction temperatures, losses, extremes, energies, rainflow cycles) has
/// these extra entries at the end.
///
/// # Errors
///
/// As [`simulate_mission_observed`], plus [`Error::InvalidParameter`] for an attached node
/// with a negative or non-finite R or C or a reference node outside the main model.
pub fn simulate_mission_attached<F>(
    profile: &LoadProfile,
    thermal: &mut ThermalTransient,
    attached: &[AttachedThermal],
    mut loss_fn: F,
    options: &MissionOptions,
    observer: &mut dyn FnMut(MissionProgress) -> Control,
) -> Result<MissionResult>
where
    F: FnMut(f64, &[f64], &[f64]) -> Result<Vec<f64>>,
{
    profile.validate()?;
    for (k, a) in attached.iter().enumerate() {
        if !(a.r_th.is_finite() && a.r_th >= 0.0 && a.c_th.is_finite() && a.c_th >= 0.0) {
            return Err(Error::InvalidParameter(format!(
                "attached node {k}: r_th = {} K/W and c_th = {} J/K must be finite and >= 0",
                a.r_th, a.c_th
            )));
        }
        if let AttachedReference::Node(i) = a.reference {
            if i >= thermal.node_count() {
                return Err(Error::InvalidParameter(format!(
                    "attached node {k}: reference node {i} out of range ({} nodes)",
                    thermal.node_count()
                )));
            }
        }
    }
    if !(options.rainflow_hysteresis.is_finite() && options.rainflow_hysteresis >= 0.0) {
        return Err(Error::InvalidParameter(format!(
            "rainflow_hysteresis = {} K must be finite and >= 0",
            options.rainflow_hysteresis
        )));
    }
    let o = options;
    if !(o.h_max.is_finite() && o.h_max > 0.0) {
        return Err(Error::InvalidParameter(format!(
            "h_max = {} s must be finite and > 0",
            o.h_max
        )));
    }
    if o.record_every == 0 || o.max_steps == 0 {
        return Err(Error::InvalidParameter(
            "record_every and max_steps must be >= 1".into(),
        ));
    }
    if !o.t_j_max.is_finite() {
        return Err(Error::InvalidParameter(format!(
            "t_j_max = {} °C must be finite",
            o.t_j_max
        )));
    }
    if let Ambient::Channel(c) = o.t_ambient {
        if c >= profile.channel_count() {
            return Err(Error::InvalidParameter(format!(
                "ambient channel {c} out of range ({} channels)",
                profile.channel_count()
            )));
        }
    }
    // Steps per segment.
    let seg_steps: Vec<usize> = profile
        .time
        .windows(2)
        .map(|w| ((w[1] - w[0]) / o.h_max).ceil().max(1.0) as usize)
        .collect();
    let per_period: f64 = seg_steps.iter().map(|&n| n as f64).sum();
    let total_f = per_period * profile.repeat as f64;
    if total_f > o.max_steps as f64 {
        return Err(Error::InvalidParameter(format!(
            "mission needs {total_f} steps, more than max_steps = {}",
            o.max_steps
        )));
    }
    let steps_total = total_f as usize;
    let period = profile.period();
    let t_end = profile.duration();

    let n_main = thermal.source_count();
    let ns = n_main + attached.len();
    let nn = if o.record_nodes {
        thermal.node_count()
    } else {
        0
    };
    let mut op = vec![0.0; profile.channel_count()];
    let ambient_of = |op: &[f64]| match o.t_ambient {
        Ambient::Constant(t) => t,
        Ambient::Channel(c) => op[c],
    };

    // Initial state at the ambient temperature of the first step.
    profile.segment_value(0, 0.5 / seg_steps[0] as f64, &mut op);
    let t_a0 = ambient_of(&op);
    if o.initial == InitialState::Ambient {
        thermal.reset(t_a0)?;
    }

    let cap = steps_total / o.record_every + 2;
    let mut res = MissionResult {
        names: profile.names.clone(),
        time: Vec::with_capacity(cap),
        t_j: vec![Vec::with_capacity(cap); ns],
        losses: vec![Vec::with_capacity(cap); ns],
        t_ambient: Vec::with_capacity(cap),
        node_temperatures: vec![Vec::with_capacity(cap); nn],
        t_j_max: vec![f64::NEG_INFINITY; ns],
        t_j_min: vec![f64::INFINITY; ns],
        energy: vec![0.0; ns],
        cycles: Vec::new(),
        cycles_repeating: Vec::new(),
        steps: 0,
    };
    let mut revs = vec![rainflow::Reversals::default(); ns];
    let mut t_att = vec![t_a0; attached.len()];
    let mut t_j = thermal.t_j();
    t_j.extend_from_slice(&t_att);
    let track = |t_j: &[f64], res: &mut MissionResult, revs: &mut [rainflow::Reversals]| {
        for k in 0..ns {
            res.t_j_max[k] = res.t_j_max[k].max(t_j[k]);
            res.t_j_min[k] = res.t_j_min[k].min(t_j[k]);
            revs[k].push(t_j[k]);
        }
    };
    track(&t_j, &mut res, &mut revs);
    let record = |res: &mut MissionResult, t: f64, t_j: &[f64], thermal: &ThermalTransient| {
        res.time.push(t);
        for (series, &x) in res.t_j.iter_mut().zip(t_j) {
            series.push(x);
        }
        let nt = thermal.node_temperatures();
        for (i, series) in res.node_temperatures.iter_mut().enumerate() {
            series.push(nt[i]);
        }
    };
    record(&mut res, 0.0, &t_j, thermal);

    let mut e_since = vec![0.0; ns];
    let mut t_since = 0.0;
    let mut first = true;
    let mut steps = 0usize;
    for rep in 0..profile.repeat {
        let base = rep as f64 * period;
        for (seg, &n) in seg_steps.iter().enumerate() {
            let a = profile.time[seg] - profile.time[0];
            let len = profile.time[seg + 1] - profile.time[seg];
            for j in 0..n {
                let t0 = base + a + len * j as f64 / n as f64;
                let t1 = base + a + len * (j + 1) as f64 / n as f64;
                let h = t1 - t0;
                profile.segment_value(seg, (j as f64 + 0.5) / n as f64, &mut op);
                let t_a = ambient_of(&op);
                let p = loss_fn(t0, &op, &t_j)?;
                if p.len() != ns {
                    return Err(Error::InvalidParameter(format!(
                        "loss function returned {} losses for {ns} heat sources",
                        p.len()
                    )));
                }
                if let Some(x) = p.iter().find(|x| !x.is_finite()) {
                    return Err(Error::InvalidParameter(format!(
                        "loss function returned a non-finite loss {x} W at t = {t0} s"
                    )));
                }
                thermal.step(h, &p[..n_main], t_a)?;
                steps += 1;
                for (k, a) in attached.iter().enumerate() {
                    let t_ref = match a.reference {
                        AttachedReference::Ambient => t_a,
                        AttachedReference::Node(i) => thermal.node_temperatures()[i],
                    };
                    let rp = a.r_th * p[n_main + k];
                    let tau = a.r_th * a.c_th;
                    t_att[k] = if tau > 0.0 {
                        let e = (-h / tau).exp();
                        t_ref + (t_att[k] - t_ref) * e + rp * (1.0 - e)
                    } else {
                        t_ref + rp
                    };
                    if !t_att[k].is_finite() {
                        return Err(Error::NonFinite(format!(
                            "attached node {k} temperature at t = {t1} s"
                        )));
                    }
                }
                t_j = thermal.t_j();
                t_j.extend_from_slice(&t_att);
                for k in 0..ns {
                    if t_j[k] > o.t_j_max {
                        return Err(Error::ThermalRunaway {
                            device: k,
                            t_j: t_j[k],
                        });
                    }
                    res.energy[k] += p[k] * h;
                    e_since[k] += p[k] * h;
                }
                t_since += h;
                track(&t_j, &mut res, &mut revs);
                if first {
                    for (series, &x) in res.losses.iter_mut().zip(&p) {
                        series.push(x);
                    }
                    res.t_ambient.push(t_a);
                    first = false;
                }
                if steps.is_multiple_of(o.record_every) || steps == steps_total {
                    record(&mut res, t1, &t_j, thermal);
                    for (series, e) in res.losses.iter_mut().zip(e_since.iter_mut()) {
                        series.push(*e / t_since);
                        *e = 0.0;
                    }
                    res.t_ambient.push(t_a);
                    t_since = 0.0;
                }
                let progress = MissionProgress {
                    t: t1,
                    t_end,
                    steps,
                    steps_total,
                };
                if observer(progress) == Control::Stop {
                    return Err(Error::Cancelled);
                }
            }
        }
    }
    res.steps = steps;
    let revs = revs
        .into_iter()
        .map(|r| rainflow::reversals_hysteresis(&r.into_vec(), o.rainflow_hysteresis))
        .collect::<Result<Vec<_>>>()?;
    res.cycles = revs
        .iter()
        .map(|r| rainflow::rainflow_reversals(r))
        .collect();
    res.cycles_repeating = revs
        .iter()
        .map(|r| rainflow::rainflow_repeating(r))
        .collect();
    Ok(res)
}
