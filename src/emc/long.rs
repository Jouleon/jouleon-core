//! Disturbance voltage of a circuit whose waveforms repeat with a low frequency: an inverter with
//! sine PWM, a PFC stage, a mains rectifier.
//!
//! The period holds hundreds of switching cycles and hundreds of thousands of harmonics below 30 MHz.
//! So the waveforms go to the spectrum piece by piece ([`TrainPlan`]), the sources that stand for the
//! devices (module `linear`) act on the measuring ports through transfer functions on a grid of
//! frequencies, and the receiver reads the result ([`ReceiverSpectrum`]).

use super::linear::{device_resistance, Span};
use super::receiver::{ReceiverSpectrum, FILTER_REACH};
use super::run::{
    bad, kept_currents, longest_pause, start_attempts, with_stray, DeviceLoss, EdgeModel,
    ElementCurrent, EmissionDetail, EmissionExtras, EmissionOptions, EmissionRun, MeasuringPorts,
    RealEdges, QUIET_TIME, START_ROUNDS, START_TOL,
};
use super::transform::{Corners, TrainPlan};
use super::{DetectorKind, BANDWIDTH, F_MIN};
use crate::circuit::ac::Complex;
use crate::circuit::detailed::{DetailWindow, DetailedOptions, DetailedResult};
use crate::circuit::monodromy::{long_periodic_start, run_in_parts};
use crate::circuit::{
    periodic_steady_state_observed, Circuit, Control, Element, ElementKind, NodeId, Progress,
    SwitchingOptions, SwitchingResult, Waveform,
};
use crate::{Error, Result};

/// Switching cycles that are calculated and evaluated at a time (count).
const PART_CYCLES: usize = 50;

/// Place of the bounds between two parts in the switching cycle (1): where no carrier starts.
const PART_PHASE: f64 = 0.381_966;

/// Fewest steps of the ideal circuit per switching cycle (count).
const STEPS_PER_CYCLE: f64 = 50.0;

/// Fewest steps of the ideal circuit per period (count).
const STEPS_PER_PERIOD: f64 = 1000.0;

/// Longest step of the ideal circuit in s without a switching cycle. The sources that stand for the devices
/// are straight between the steps, which turns a blocked sine voltage into a chain of kinks with lines at
/// multiples of 1/step. They must lie where they are far below the diode edges: of 325 V at 50 Hz the
/// line at 2 MHz has 2·V·ω²/(2π·2 MHz)² = 0.4 µV, −11 dBµV.
const STEP_WITHOUT_CYCLE: f64 = 0.5e-6;

/// Relative tolerance of the integration of the ideal circuit.
const REL_TOL: f64 = 1e-5;

/// Most switching states of a period (count).
const MAX_SEGMENTS: usize = 200_000;

/// Largest number of steps with real edges (count).
const MAX_STEPS: usize = 40_000_000;

/// Most points of the transforms of all sources together (count), 1 GiB.
const MAX_TRAIN_POINTS: usize = 1 << 26;

/// Points per switching cycle that are kept of a waveform with real edges (count).
const KEPT_PER_CYCLE: f64 = 500.0;

/// Relative error of the transfer functions between two frequencies of the grid.
const TRANSFER_TOL: f64 = 1e-5;

/// Ratio of neighbouring frequencies of the first grid minus 1.
const TRANSFER_STEP: f64 = 0.01;

/// The source that stands for a part of the circuit.
struct Drive {
    /// Terminals of the part.
    a: NodeId,
    b: NodeId,
    kind: DriveKind,
}

enum DriveKind {
    /// Ideal switches and diodes between the terminals: indices and the direction of their current
    /// against a → b. `r` is the resistance in series with the source in Ω.
    Ideal { parts: Vec<(usize, f64)>, r: f64 },
    /// Real device with the index in the detailed run.
    Real { device: usize, sign: f64, r: f64 },
    /// A source of the circuit that is neither constant nor a sine, with its index in the linear
    /// circuit, and its index in the run.
    Source { linear: usize, run: usize },
}

/// Takes the points of a waveform with several channels between two instants.
struct Taker {
    from: f64,
    period: f64,
    last: Option<(f64, Vec<f64>)>,
    done: bool,
}

impl Taker {
    fn new(from: f64, period: f64) -> Self {
        Self {
            from,
            period,
            last: None,
            done: false,
        }
    }

    /// Passes the point `y` at `t` (s) on, with the time from the start; the values at both ends of the
    /// period are interpolated.
    fn point(&mut self, t: f64, y: &[f64], emit: &mut dyn FnMut(f64, &[f64])) {
        if self.done {
            return;
        }
        let x = t - self.from;
        if let Some((t_0, before)) = &self.last {
            let x_0 = t_0 - self.from;
            let at = |x_e: f64| -> Vec<f64> {
                let w = (x_e - x_0) / (x - x_0);
                before.iter().zip(y).map(|(a, b)| a + w * (b - a)).collect()
            };
            if x_0 < 0.0 && x > 0.0 {
                emit(0.0, &at(0.0));
            }
            if x >= self.period {
                if x_0 < self.period {
                    emit(self.period, &at(self.period));
                }
                self.done = true;
                return;
            }
        }
        if x >= 0.0 {
            emit(x, y);
        }
        self.last = Some((t, y.to_vec()));
    }
}

/// Transfer functions from the sources to the measuring ports on a grid of frequencies.
struct Transfer {
    f: Vec<f64>,
    /// `[k][s][port]` at `f[k]`.
    h: Vec<Vec<Vec<Complex>>>,
}

impl Transfer {
    /// From `f_min` to `f_max` in Hz, refined until the straight line between two frequencies is within
    /// [`TRANSFER_TOL`] of the value in the middle or they are `f_0` in Hz apart.
    fn new(
        c: &Circuit,
        sources: &[usize],
        ports: &MeasuringPorts,
        [f_min, f_max]: [f64; 2],
        f_0: f64,
    ) -> Result<Self> {
        let outputs = [
            [ports.line_1, ports.reference],
            [ports.line_2, ports.reference],
        ];
        let n = ((f_max / f_min).ln() / TRANSFER_STEP).ceil().max(1.0) as usize;
        let mut f: Vec<f64> = (0..=n)
            .map(|k| f_min * (f_max / f_min).powf(k as f64 / n as f64))
            .collect();
        let h = c.ac_transfer(&f, sources, &outputs)?;
        let mut points: Vec<(f64, Vec<Vec<Complex>>)> = f.drain(..).zip(h).collect();
        let mut open: Vec<_> = points
            .windows(2)
            .map(|w| (w[0].clone(), w[1].clone()))
            .collect();
        while !open.is_empty() {
            let middle: Vec<f64> = open.iter().map(|(a, b)| 0.5 * (a.0 + b.0)).collect();
            let at = c.ac_transfer(&middle, sources, &outputs)?;
            let mut next = Vec::new();
            for (((a, b), f), h) in open.into_iter().zip(middle).zip(at) {
                let m = (f, h);
                if b.0 - a.0 > 2.0 * f_0 && bend(&a.1, &b.1, &m.1) > TRANSFER_TOL {
                    next.push((a, m.clone()));
                    next.push((m.clone(), b));
                }
                points.push(m);
            }
            open = next;
        }
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (f, h) = points.into_iter().unzip();
        Ok(Self { f, h })
    }

    /// Adds the voltages at both ports to `out` that the source `s` causes with the phasors `e` of the
    /// harmonics 1, 2, … of `f_0` in Hz. Only harmonics within the grid count.
    fn apply(&self, s: usize, e: &[Complex], f_0: f64, out: &mut [Vec<Complex>; 2]) {
        let mut at = 0;
        for (k, e) in e.iter().enumerate() {
            let f = (k + 1) as f64 * f_0;
            if f < self.f[0] || f > self.f[self.f.len() - 1] {
                continue;
            }
            while at + 2 < self.f.len() && self.f[at + 1] < f {
                at += 1;
            }
            let x = (f - self.f[at]) / (self.f[at + 1] - self.f[at]);
            for (port, out) in out.iter_mut().enumerate() {
                let (a, b) = (self.h[at][s][port], self.h[at + 1][s][port]);
                out[k] = out[k] + (a + (b - a) * x) * *e;
            }
        }
    }
}

/// Largest distance of `m` from the mean of `a` and `b` against the largest of the three magnitudes.
fn bend(a: &[Vec<Complex>], b: &[Vec<Complex>], m: &[Vec<Complex>]) -> f64 {
    let all = a.iter().zip(b).zip(m);
    all.flat_map(|((a, b), m)| a.iter().zip(b).zip(m))
        .map(|((a, b), m)| {
            let size = a.abs().max(b.abs()).max(m.abs());
            if size > 0.0 {
                (*m - (*a + *b) * 0.5).abs() / size
            } else {
                0.0
            }
        })
        .fold(0.0, f64::max)
}

/// The sources that stand for the devices and for the sources with corners.
fn drives(c: &Circuit, real: Option<&RealEdges>, extras: &EmissionExtras) -> Result<Vec<Drive>> {
    let mut out: Vec<Drive> = Vec::new();
    if let Some(real) = real {
        let names = real.devices.iter().map(|d| &d.element);
        for (device, name) in names
            .chain(extras.igbts.iter().map(|d| &d.element))
            .enumerate()
        {
            let e = c.elements.iter().find(|e| e.name == *name);
            let e = e.ok_or_else(|| bad(format!("{name}: no element of this name")))?;
            // The current of a diode model counts from the cathode to the anode.
            let diode = matches!(e.kind, ElementKind::Diode { .. });
            out.push(Drive {
                a: e.a,
                b: e.b,
                kind: DriveKind::Real {
                    device,
                    sign: if diode { -1.0 } else { 1.0 },
                    r: 1.0,
                },
            });
        }
    }
    let mut linear = 0;
    for (j, e) in c.elements.iter().enumerate() {
        if e.is_switched() {
            if real.is_some() {
                continue;
            }
            // A switch with its antiparallel diode is one part.
            let same = out.iter_mut().find_map(|d| {
                let sign = match () {
                    () if (d.a, d.b) == (e.a, e.b) => 1.0,
                    () if (d.b, d.a) == (e.a, e.b) => -1.0,
                    () => return None,
                };
                match &mut d.kind {
                    DriveKind::Ideal { parts, .. } => Some((parts, sign)),
                    _ => None,
                }
            });
            match same {
                Some((parts, sign)) => parts.push((j, sign)),
                None => out.push(Drive {
                    a: e.a,
                    b: e.b,
                    kind: DriveKind::Ideal {
                        parts: vec![(j, 1.0)],
                        r: 1.0,
                    },
                }),
            }
            continue;
        }
        if let ElementKind::VoltageSource(w) | ElementKind::CurrentSource(w) = &e.kind {
            match w {
                Waveform::Dc { .. } => {}
                Waveform::Sine { f, .. } if *f < F_MIN - FILTER_REACH * BANDWIDTH => {}
                Waveform::Sine { .. } => {
                    return Err(Error::Unsupported(format!(
                        "{}: a sine source above 130 kHz in a circuit whose waveforms repeat with \
                         less than 9 kHz",
                        e.name
                    )))
                }
                _ => out.push(Drive {
                    a: e.a,
                    b: e.b,
                    kind: DriveKind::Source { linear, run: j },
                }),
            }
        }
        linear += 1;
    }
    Ok(out)
}

fn node(v: &[Vec<f64>], n: NodeId, k: usize) -> f64 {
    n.0.checked_sub(1).map_or(0.0, |j| v[j][k])
}

/// What is recorded over the evaluated period.
struct Record {
    plan: TrainPlan,
    corners: Vec<Corners>,
    /// Points closer than this in s to the one kept before are not kept.
    distance: f64,
    times: Vec<f64>,
    /// Voltages of both ports, then the wanted currents.
    waves: Vec<Vec<f64>>,
    /// Energies of the devices at the start and at the end in J.
    energy: [Vec<f64>; 2],
}

impl Record {
    fn point(&mut self, t: f64, y: &[f64]) {
        let (sources, rest) = y.split_at(self.corners.len());
        for (c, y) in self.corners.iter_mut().zip(sources) {
            c.point(&self.plan, t, *y);
        }
        let (waves, energy) = rest.split_at(self.waves.len());
        if t == 0.0 {
            self.energy[0] = energy.to_vec();
        }
        self.energy[1] = energy.to_vec();
        let end = t >= self.plan.period();
        if end || self.times.last().is_none_or(|l| t - l >= self.distance) {
            self.times.push(t);
            for (w, y) in self.waves.iter_mut().zip(waves) {
                w.push(*y);
            }
        }
    }
}

/// Shortest switching period of `c` in s, at most `period`; `None` without a controlled switch.
fn switching_cycle(c: &Circuit, period: f64) -> Option<f64> {
    let cycles = c.elements.iter().filter_map(Element::gate);
    cycles.map(|g| g.period().min(period)).reduce(f64::min)
}

/// Bounds in s of the parts from 0 to `end` for switching cycles of `cycle` in s.
fn bounds(end: f64, cycle: f64) -> Vec<f64> {
    let mut out = vec![0.0];
    for k in (1..).map(|k| ((k * PART_CYCLES) as f64 + PART_PHASE) * cycle) {
        if k >= end - 0.5 * cycle {
            break;
        }
        out.push(k);
    }
    out.push(end);
    out
}

/// [`super::conducted_emission_with`] for a period of less than [`super::F_0_MIN`]. The options are valid.
pub(super) fn long_emission(
    c: &Circuit,
    ports: MeasuringPorts,
    opts: &EmissionOptions,
    extras: &EmissionExtras,
    observer: &mut dyn FnMut(Progress) -> Control,
) -> Result<EmissionDetail> {
    let period = opts.period;
    let f_0 = 1.0 / period;
    let carrier = switching_cycle(c, period);
    let cycle = carrier.unwrap_or(period);
    let real = match &opts.edges {
        EdgeModel::Ideal => None,
        EdgeModel::Real(r) => Some(r.as_ref()),
    };
    let mut drives = drives(c, real, extras)?;
    let mut h_max = (cycle / STEPS_PER_CYCLE).min(period / STEPS_PER_PERIOD);
    if carrier.is_none() {
        h_max = h_max.min(STEP_WITHOUT_CYCLE);
    }
    let mut o = SwitchingOptions::new(period, h_max);
    o.rel_tol = opts.steady.rel_tol.min(REL_TOL);
    o.abs_tol = opts.steady.abs_tol;

    // Steady state with ideal switches, and the ranges of the voltage and the current of every device.
    let mut spans = vec![(Span::default(), Span::default()); drives.len()];
    let mut look = |run: &SwitchingResult| {
        for (d, (v, i)) in drives.iter().zip(&mut spans) {
            let current = |k: usize| match &d.kind {
                DriveKind::Ideal { parts, .. } => {
                    let of = parts.iter().map(|(j, s)| s * run.element_currents[*j][k]);
                    of.sum()
                }
                // The antiparallel diode is not worth a search: R is free.
                DriveKind::Real { device, .. } => {
                    let devices = real.map_or(0, |r| r.devices.len());
                    let name = match real {
                        Some(r) if *device < devices => &r.devices[*device].element,
                        _ => &extras.igbts[*device - devices].element,
                    };
                    let e = c.elements.iter().position(|e| e.name == *name);
                    e.map_or(0.0, |j| run.element_currents[j][k])
                }
                DriveKind::Source { .. } => 0.0,
            };
            for k in 0..run.times.len() {
                v.add(node(&run.node_voltages, d.a, k) - node(&run.node_voltages, d.b, k));
                i.add(current(k));
            }
        }
    };
    let parts = bounds(period, cycle);
    let mut start = |c: &Circuit, rel_tol: f64, observer: &mut dyn FnMut(Progress) -> Control| {
        let o = SwitchingOptions { rel_tol, ..o };
        let (n, tol, rounds) = (MAX_SEGMENTS, START_TOL, START_ROUNDS);
        long_periodic_start(c, &o, &parts, n, tol, rounds, observer, &mut look)
    };
    let x0 = match start_attempts(c, [o.rel_tol, opts.steady.rel_tol], &mut start, observer)? {
        Some(x) => x,
        None => {
            let mut steady = opts.steady;
            steady.h_max = h_max;
            let s = periodic_steady_state_observed(c, period, None, &steady, observer)?;
            look(&s.waveforms);
            s.x0
        }
    };
    for (d, (v, i)) in drives.iter_mut().zip(&spans) {
        if let DriveKind::Ideal { r, .. } | DriveKind::Real { r, .. } = &mut d.kind {
            *r = device_resistance(v.size(), i.size());
        }
    }

    let reach = FILTER_REACH * BANDWIDTH;
    let n = ((opts.f_max + reach) * period).ceil() as usize;
    let trains = drives.len() * if real.is_none() { 2 } else { 1 };
    if trains.saturating_mul(TrainPlan::size(n)) > MAX_TRAIN_POINTS {
        return Err(Error::Unsupported(format!(
            "a period of {period} s with {} switches and sources up to {} Hz needs too much memory: \
             take a lower highest frequency",
            drives.len(),
            opts.f_max
        )));
    }
    let plan = TrainPlan::new(period, n);
    let corners = drives
        .iter()
        .map(|_| Corners::new(&plan, real.is_none()))
        .collect();
    let mut record = Record {
        plan,
        corners,
        distance: real.map_or(0.0, |_| cycle / KEPT_PER_CYCLE),
        times: Vec::new(),
        waves: vec![Vec::new(); 2 + extras.currents.len()],
        energy: Default::default(),
    };
    let port = |v: &[Vec<f64>], k: usize| {
        let reference = node(v, ports.reference, k);
        [ports.line_1, ports.line_2].map(|n| node(v, n, k) - reference)
    };
    // The evaluated period starts in a pause of the switches of the first two cycles.
    let quiet = |run: &SwitchingResult, t_dead: f64, quiet: f64| -> Result<f64> {
        longest_pause(c, run, 2.0 * cycle, t_dead, quiet).map(|p| p.unwrap_or(0.0))
    };
    let linear_of = |c: &Circuit| {
        let mut linear = c.clone();
        linear.elements.retain(|e| !e.is_switched());
        linear
    };

    let (mut linear, steps, names) = match real {
        None => {
            let wanted = kept_currents(
                &extras.currents,
                &c.elements
                    .iter()
                    .map(|e| e.name.clone())
                    .collect::<Vec<_>>(),
            )?;
            let mut taker: Option<Taker> = None;
            let mut steps = 0;
            let run_to = bounds(period + 2.0 * cycle, cycle);
            run_in_parts(c, &o, &run_to, Some(&x0), observer, &mut |run| {
                steps += run.steps_accepted;
                if taker.is_none() {
                    taker = Some(Taker::new(quiet(&run, 0.0, 1e-6 * cycle)?, period));
                }
                let Some(taker) = &mut taker else {
                    return Ok(());
                };
                let (v, i) = (&run.node_voltages, &run.element_currents);
                let mut y = Vec::new();
                for (k, t) in run.times.iter().enumerate() {
                    y.clear();
                    y.extend(drives.iter().map(|d| {
                        let u = node(v, d.a, k) - node(v, d.b, k);
                        match &d.kind {
                            DriveKind::Ideal { parts, r } => {
                                let i: f64 = parts.iter().map(|(j, s)| s * i[*j][k]).sum();
                                u - r * i
                            }
                            DriveKind::Source { run, .. } => match c.elements[*run].kind {
                                ElementKind::CurrentSource(_) => i[*run][k],
                                _ => u,
                            },
                            DriveKind::Real { .. } => 0.0,
                        }
                    }));
                    y.extend(port(v, k));
                    y.extend(wanted.iter().map(|j| i[*j][k]));
                    taker.point(*t, &y, &mut |t, y| record.point(t, y));
                }
                Ok(())
            })?;
            (linear_of(c), steps, Vec::new())
        }
        Some(real) => {
            let settle = opts.settle_periods as f64 * cycle;
            let mut ideal: Option<SwitchingResult> = None;
            let run_to = bounds(period + settle + 3.0 * cycle, cycle);
            run_in_parts(c, &o, &run_to, Some(&x0), observer, &mut |run| {
                match &mut ideal {
                    None => ideal = Some(run),
                    // The gates need the edges, the window the end of the run.
                    Some(all) => {
                        let last = run.times.len() - 1;
                        all.times.push(run.times[last]);
                        let waves = all.node_voltages.iter_mut().zip(&run.node_voltages);
                        let i = all.element_currents.iter_mut().zip(&run.element_currents);
                        for (all, run) in waves.chain(i) {
                            all.push(run[last]);
                        }
                        for (all, run) in all.on_states.iter_mut().zip(&run.on_states) {
                            all.extend(run.last());
                        }
                        all.events.extend(run.events);
                    }
                }
                Ok(())
            })?;
            let ideal = ideal.ok_or_else(|| bad("no run".into()))?;
            let from = quiet(&ideal, real.t_dead, QUIET_TIME)?;
            let window = DetailWindow {
                t_start: from,
                t_stop: from + settle + period + 0.01 * cycle,
                t_dead: real.t_dead,
                devices: real.devices.clone(),
            };
            let with_stray = with_stray(c, &real.stray)?;
            let detailed = window.circuit_with(&with_stray, &ideal, &extras.igbts)?;
            drop(ideal);
            let mut o = DetailedOptions::new(window.t_start, window.t_stop);
            o.h_max = cycle / KEPT_PER_CYCLE;
            o.rel_tol = real.rel_tol;
            o.max_steps = MAX_STEPS;
            let mut taker = Taker::new(from + settle, period);
            let mut wanted: Option<Vec<usize>> = None;
            // Current sources of the circuit by their index there: the index in the run.
            let mut feeds: Vec<(usize, usize)> = Vec::new();
            let mut names = Vec::new();
            let r = detailed.run_in_pieces(&o, observer, &mut |r: &DetailedResult| {
                if wanted.is_none() {
                    wanted = Some(kept_currents(&extras.currents, &r.elements)?);
                    names = r.devices.iter().map(|d| d.name.clone()).collect();
                    for d in &drives {
                        let DriveKind::Source { run, .. } = &d.kind else {
                            continue;
                        };
                        let e = &c.elements[*run];
                        if matches!(e.kind, ElementKind::CurrentSource(_)) {
                            let j = kept_currents(std::slice::from_ref(&e.name), &r.elements)?;
                            feeds.push((*run, j[0]));
                        }
                    }
                }
                let (v, i) = (&r.node_voltages, &r.element_currents);
                let mut y = Vec::new();
                for (k, t) in r.times.iter().enumerate() {
                    y.clear();
                    y.extend(drives.iter().map(|d| {
                        let u = node(v, d.a, k) - node(v, d.b, k);
                        match &d.kind {
                            DriveKind::Real {
                                device,
                                sign,
                                r: r_d,
                            } => u - r_d * sign * r.devices[*device].i_d[k],
                            DriveKind::Source { run, .. } => {
                                let feed = feeds.iter().find(|(j, _)| j == run);
                                feed.map_or(u, |(_, j)| i[*j][k])
                            }
                            DriveKind::Ideal { .. } => u,
                        }
                    }));
                    y.extend(port(v, k));
                    y.extend(wanted.iter().flatten().map(|j| i[*j][k]));
                    y.extend(r.devices.iter().map(|d| d.e_heat[k]));
                    taker.point(*t, &y, &mut |t, y| record.point(t, y));
                }
                Ok(())
            })?;
            (linear_of(&with_stray), r.steps_accepted, names)
        }
    };

    // The sources in the linear circuit.
    let mut sources = Vec::with_capacity(drives.len());
    for (k, d) in drives.iter().enumerate() {
        let r = match &d.kind {
            DriveKind::Ideal { r, .. } | DriveKind::Real { r, .. } => *r,
            DriveKind::Source { linear, .. } => {
                sources.push(*linear);
                continue;
            }
        };
        sources.push(super::linear::add_source(
            &mut linear,
            k,
            [d.a, d.b],
            r,
            0.0,
        ));
    }
    let range = [F_MIN - reach, n as f64 * f_0];
    let transfer = Transfer::new(&linear, &sources, &ports, range, f_0)?;
    let Record {
        plan,
        corners,
        times,
        mut waves,
        energy,
        ..
    } = record;
    let mut v = [vec![Complex::ZERO; n], vec![Complex::ZERO; n]];
    for (s, c) in corners.into_iter().enumerate() {
        transfer.apply(s, &c.phasors(&plan), f_0, &mut v);
    }
    let tuning = ReceiverSpectrum::tuning(carrier.map(|c| 1.0 / c), opts.f_max);
    let receiver = ReceiverSpectrum::from_phasors(f_0, &v[0], &v[1], tuning)?;

    // The gaps between the ends, removed as straight lines: for the currents around the middle.
    let mut gaps = Vec::with_capacity(waves.len());
    for (k, w) in waves.iter_mut().enumerate() {
        let gap = w.last().zip(w.first()).map_or(0.0, |(b, a)| b - a);
        let zero = if k < 2 { 0.0 } else { 0.5 };
        for (t, y) in times.iter().zip(w) {
            *y -= gap * (t / period - zero);
        }
        gaps.push(gap.abs());
    }
    let currents = extras.currents.iter().zip(waves.drain(2..));
    let currents = currents
        .map(|(name, i)| ElementCurrent {
            element: name.clone(),
            i,
        })
        .collect();
    let v_2 = waves.pop().unwrap_or_default();
    let v_1 = waves.pop().unwrap_or_default();
    let losses = names
        .into_iter()
        .zip(energy[0].iter().zip(&energy[1]))
        .map(|(element, (a, b))| DeviceLoss {
            element,
            p: (b - a) / period,
        })
        .collect();
    Ok(EmissionDetail {
        run: EmissionRun {
            disturbance: receiver.disturbance(DetectorKind::Peak),
            times,
            v_1,
            v_2,
            repeat_change: 0.0,
            period_gap: gaps[0].max(gaps[1]),
            steps,
        },
        currents,
        losses,
        receiver: Some(receiver),
    })
}
