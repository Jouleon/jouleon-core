//! Disturbance voltage of a circuit in periodic steady state.

use serde::{Deserialize, Serialize};

use super::emission::check_fundamental;
use super::linear::{LinearPart, Port};
use super::long::long_emission;
use super::receiver::{ReceiverSpectrum, FILTER_REACH};
use super::{harmonics, Disturbance, Trace, BANDWIDTH, F_MAX};
use crate::circuit::ac::Complex;
use crate::circuit::detailed::{
    DetailWindow, DetailedOptions, DetailedResult, WindowDevice, WindowIgbt,
};
use crate::circuit::monodromy::periodic_start;
use crate::circuit::{
    periodic_steady_state_observed, Circuit, Control, Element, ElementKind, NodeId, PeriodicMode,
    PeriodicOptions, Progress, SwitchingOptions, SwitchingResult, Waveform,
};
use crate::{Error, Result};

/// Smallest number of time steps per cycle of the highest evaluated frequency (count). The
/// straight line between two points lowers a sine of this frequency by sinc²(π/20), 0.07 dB.
pub const POINTS_PER_CYCLE: f64 = 20.0;

/// Spectral lines below this level in dBµV do not count for [`EmissionRun::repeat_change`].
pub const REPEAT_LEVEL: f64 = 30.0;

/// Smallest distance in s of the start of the evaluated period from a switching edge. The real
/// devices settle in it from the ideal on-state voltages to their own.
pub(super) const QUIET_TIME: f64 = 50e-9;

/// The same for ideal switches as a part of the period: only apart from the edges themselves.
const QUIET_PART: f64 = 1e-6;

/// Change of the start state (relative, against at least 1 V or 1 A) at which it counts as settled.
pub(super) const START_TOL: f64 = 1e-4;

/// Relative tolerance of the integration that locates the instants of the diodes for the start state.
const START_REL_TOL: f64 = 1e-6;

/// Most switching sequences that the search for the start state tries (count).
pub(super) const START_ROUNDS: usize = 12;

/// Largest number of steps of a run (count).
pub(super) const MAX_STEPS: usize = 3_000_000;

/// The nodes at which the disturbance voltage is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeasuringPorts {
    /// Measuring port of line 1 ([`super::ArtificialNetwork::add_to`]).
    pub line_1: NodeId,
    /// Measuring port of line 2.
    pub line_2: NodeId,
    /// Reference of both networks.
    pub reference: NodeId,
}

/// An inductance that acts with real switching edges only, e.g. the ESL of a capacitor.
///
/// An ideal switch that interrupts the current of an inductance gives a voltage without a limit.
/// So the ideal circuit holds a source of 0 V in its place, and the run with real edges replaces
/// it by the inductance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrayInductance {
    /// Name of the [`ElementKind::VoltageSource`] of 0 V (DC) that it replaces.
    pub element: String,
    /// Inductance in H (finite, > 0).
    pub l: f64,
}

/// Real switching edges.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RealEdges {
    /// Device models of all switches and diodes, see [`DetailWindow::devices`].
    pub devices: Vec<WindowDevice>,
    /// Extra delay of every turn-on in s (≥ 0), see [`DetailWindow::t_dead`].
    pub t_dead: f64,
    /// Inductances that act with real edges only.
    pub stray: Vec<StrayInductance>,
    /// Relative tolerance of the integration, see [`DetailedOptions::rel_tol`].
    pub rel_tol: f64,
}

/// How the switching edges are calculated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum EdgeModel {
    /// Ideal switches: edges of zero length, no ringing, and a [`StrayInductance`] such as the ESL
    /// of a capacitor does not act. From some MHz on the levels can be far too high (where the
    /// real edges limit the spectrum, from about 1/(π·t_edge) on) or far too low (the
    /// differential mode, which the ESL and the ringing decide).
    Ideal,
    /// Real devices over whole periods, started from the steady state with ideal switches.
    Real(Box<RealEdges>),
}

/// Settings of [`conducted_emission`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmissionOptions {
    /// Period of the waveforms in s, 1/f_0 with f_0 ≥ [`super::F_0_LOWEST`].
    pub period: f64,
    /// Highest evaluated frequency in Hz ([`super::F_MIN`] … [`F_MAX`]). It sets the time step.
    pub f_max: f64,
    /// Search for the steady state with ideal switches.
    pub steady: PeriodicOptions,
    /// Periods between the steady state with ideal switches and the evaluated one (count, ≥ 1). For a
    /// period longer than 1/[`super::F_0_MIN`]: switching cycles, with real edges only.
    pub settle_periods: usize,
    /// Switching edges.
    pub edges: EdgeModel,
}

impl EmissionOptions {
    /// Options for the period `period` (s): up to 30 MHz, ideal edges, 2 settling periods,
    /// shooting with steps of at most 1/200 period, steady-state tolerance 1e-6.
    pub fn new(period: f64) -> Self {
        let mut steady = PeriodicOptions::new(PeriodicMode::Shooting, period / 200.0);
        steady.ss_tol = 1e-6;
        steady.loss_tol = 1e-4;
        Self {
            period,
            f_max: F_MAX,
            steady,
            settle_periods: 2,
            edges: EdgeModel::Ideal,
        }
    }
}

/// Result of [`conducted_emission`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmissionRun {
    /// Spectra of the disturbance voltage: lines, or below [`super::F_0_MIN`] peak readings.
    pub disturbance: Disturbance,
    /// Times of the evaluated period in s, from 0; a repeated time is a jump.
    pub times: Vec<f64>,
    /// Voltage of the measuring port of line 1 against the reference at `times` in V.
    pub v_1: Vec<f64>,
    /// Voltage of the measuring port of line 2 against the reference at `times` in V.
    pub v_2: Vec<f64>,
    /// Largest change of a level of line 1 or 2 from the period before in dB, over the spectral
    /// lines of at least [`REPEAT_LEVEL`]. A large value means that the circuit has not settled:
    /// take more settling periods, or expect an oscillation that does not follow the period.
    pub repeat_change: f64,
    /// Largest difference in V between the end and the start of the evaluated period, removed
    /// before the evaluation (a straight line over the period).
    pub period_gap: f64,
    /// Accepted time steps of the run that was evaluated (count).
    pub steps: usize,
}

/// Further input of [`conducted_emission_with`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct EmissionExtras {
    /// Models of the IGBTs for [`EdgeModel::Real`]; not used with ideal edges.
    pub igbts: Vec<WindowIgbt>,
    /// Names of the elements whose current is wanted. Switches and diodes that a real device
    /// replaces have no element current.
    pub currents: Vec<String>,
}

/// Current of an element over the evaluated period.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElementCurrent {
    /// Name of the element.
    pub element: String,
    /// Current in A (first → second terminal) at [`EmissionRun::times`] in the periodic steady
    /// state, from the harmonics up to [`EmissionOptions::f_max`]. A current that is no state of the
    /// circuit (a source), and every current of a circuit with a source that is not constant, is that
    /// of the integration, with the drift over the period removed as a straight line around its
    /// middle.
    pub i: Vec<f64>,
}

/// Mean loss of a real device over the evaluated period.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceLoss {
    /// Name of the device.
    pub element: String,
    /// Heat in the chip in W: conduction, switching and recovery losses together, the antiparallel
    /// diode included, without the gate drive.
    pub p: f64,
}

/// Result of [`conducted_emission_with`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct EmissionDetail {
    /// Disturbance voltage.
    pub run: EmissionRun,
    /// Currents in the order of [`EmissionExtras::currents`].
    pub currents: Vec<ElementCurrent>,
    /// Losses of all devices with real edges, first those of [`RealEdges::devices`], then the
    /// IGBTs; empty with ideal edges.
    pub losses: Vec<DeviceLoss>,
    /// Readings of a measuring receiver, for a period longer than 1/[`super::F_0_LINES`]. `None`
    /// above: there every line is alone in the bandwidth, and all detectors read the levels of
    /// [`EmissionRun::disturbance`].
    pub receiver: Option<ReceiverSpectrum>,
}

/// Disturbance voltage of the circuit `c` at `ports`.
///
/// 1. The periodic steady state with ideal switches: from the state matrices of the switching
///    sequence, else by [`periodic_steady_state_observed`] with [`EmissionOptions::steady`].
/// 2. [`EmissionOptions::settle_periods`] periods and the evaluated one, with time steps short
///    enough for `f_max`: with ideal switches, or with real devices from the state of the ideal
///    ones ([`DetailWindow`]). The evaluated period starts in the middle of the longest pause
///    between two switching edges.
/// 3. The spectrum of the last period. The switches and diodes become sources with their calculated
///    waveforms (substitution theorem), and one AC analysis per harmonic gives the periodic steady
///    state of everything else, the levels at the networks and the currents of
///    [`EmissionExtras::currents`]. Thus a filter needs no time to settle, and its attenuation is not
///    limited by the round-off of the integration. A circuit with a source that is not constant is
///    evaluated by the waveforms at the ports ([`Disturbance::from_voltages`]).
///
/// **Low repetition frequency.** Below [`super::F_0_MIN`] (inverters with sine PWM, PFC stages, mains
/// rectifiers) one period is evaluated, in pieces, and [`EmissionRun::disturbance`] holds the peak
/// readings of the receiver at its tuned frequencies ([`EmissionDetail::receiver`]).
/// [`EmissionRun::repeat_change`] is 0 then, and the waveforms with real edges hold only a part of the
/// calculated points. The sources in this case are constant or sines, whose lines lie far below
/// 150 kHz; others count with the points of the integration. With ideal switches a mains period takes
/// seconds, with real edges minutes: a relative tolerance of 1e-3 ([`RealEdges::rel_tol`]) is enough.
///
/// The real devices change the operating point a little (on-state voltages, dead time). Their
/// waveforms repeat after a few periods; the small drift that remains is removed as a straight line,
/// and [`EmissionRun::repeat_change`] shows what is left. The waveforms [`EmissionRun::v_1`] and
/// [`EmissionRun::v_2`] are those of the integration: behind a filter they still hold the slow
/// oscillation from the start, which the spectra do not.
///
/// `observer` gets the progress ([`Progress::t`] is the time in the current integration) and may
/// stop the calculation ([`Error::Cancelled`]).
///
/// The spectra come from the superposition of the harmonics, so the circuit without its switches must
/// be linear: give a circuit with saturable inductors or voltage-dependent capacitors as
/// [`Circuit::linearized_in_steady_state`].
///
/// Errors: [`Error::Unsupported`] for a fundamental below [`super::F_0_LOWEST`], and with real
/// edges for IGBTs (use [`conducted_emission_with`]); [`Error::InvalidParameter`] for invalid options, ports or
/// models, edges that follow each other too closely, or a run of more than 3 million time steps (40 million below [`super::F_0_MIN`]);
/// those of the simulations.
pub fn conducted_emission(
    c: &Circuit,
    ports: MeasuringPorts,
    opts: &EmissionOptions,
    observer: &mut dyn FnMut(Progress) -> Control,
) -> Result<EmissionRun> {
    conducted_emission_with(c, ports, opts, &EmissionExtras::default(), observer).map(|d| d.run)
}

/// Start state of the periodic steady state with ideal switches: from the state matrices of the
/// switching sequence, else (a source that is not constant, a sequence that does not settle) by the
/// search of `opts`. A drawn start state far from the steady state can need steps too small for the
/// tolerance of the first try; the second has the one of `opts`. Then both start without
/// currents: drawn currents that do not fit together (an inductor with a current in series with a
/// choke without one) would have to jump.
pub(super) fn steady_start(
    c: &Circuit,
    period: f64,
    opts: &PeriodicOptions,
    observer: &mut dyn FnMut(Progress) -> Control,
) -> Result<Vec<f64>> {
    let mut o = SwitchingOptions::new(period, opts.h_max.min(period));
    o.abs_tol = opts.abs_tol;
    o.t_break = period;
    let mut start = |c: &Circuit, rel_tol: f64, observer: &mut dyn FnMut(Progress) -> Control| {
        o.rel_tol = rel_tol;
        periodic_start(c, &o, START_TOL, START_ROUNDS, observer)
    };
    let fine = opts.rel_tol.min(START_REL_TOL);
    if let Some(x) = start_attempts(c, [fine, opts.rel_tol], &mut start, observer)? {
        return Ok(x);
    }
    periodic_steady_state_observed(c, period, None, opts, observer).map(|s| s.x0)
}

/// A search for the start state of a circuit with a relative tolerance.
type Search<'a> =
    &'a mut dyn FnMut(&Circuit, f64, &mut dyn FnMut(Progress) -> Control) -> Result<Vec<f64>>;

/// The first result of `start` with both tolerances, for `c` and for `c` without currents at the start;
/// `None` if none works.
pub(super) fn start_attempts(
    c: &Circuit,
    [fine, coarse]: [f64; 2],
    start: Search<'_>,
    observer: &mut dyn FnMut(Progress) -> Control,
) -> Result<Option<Vec<f64>>> {
    let mut no_currents = c.clone();
    for e in &mut no_currents.elements {
        match &mut e.kind {
            ElementKind::Inductor { i0, .. }
            | ElementKind::Transformer { i0, .. }
            | ElementKind::Winding { i0, .. } => *i0 = 0.0,
            _ => {}
        }
    }
    for (rel_tol, c) in [
        (fine, c),
        (coarse, c),
        (fine, &no_currents),
        (coarse, &no_currents),
    ] {
        match start(c, rel_tol, observer) {
            Err(Error::StepTooSmall { .. }) => {}
            Err(Error::Cancelled) => return Err(Error::Cancelled),
            Err(_) => break,
            Ok(x) => return Ok(Some(x)),
        }
    }
    Ok(None)
}

/// Indices in `elements` of the elements called `names`.
pub(super) fn kept_currents(names: &[String], elements: &[String]) -> Result<Vec<usize>> {
    names
        .iter()
        .map(|name| {
            elements.iter().position(|e| e == name).ok_or_else(|| {
                bad(format!(
                    "{name}: no current of an element of this name in the calculation"
                ))
            })
        })
        .collect()
}

/// [`conducted_emission`] with models for IGBTs, and with the currents of elements and the losses of
/// the real devices in the evaluated period.
///
/// Errors: as [`conducted_emission`]; [`Error::InvalidParameter`] for a current of an element that
/// does not exist or that a real device replaces.
pub fn conducted_emission_with(
    c: &Circuit,
    ports: MeasuringPorts,
    opts: &EmissionOptions,
    extras: &EmissionExtras,
    observer: &mut dyn FnMut(Progress) -> Control,
) -> Result<EmissionDetail> {
    let period = opts.period;
    if !(period.is_finite() && period > 0.0) {
        return Err(bad(format!(
            "period must be finite and > 0 s, got {period}"
        )));
    }
    c.reject_nonlinear()?;
    if period * super::F_0_LOWEST > 1.0 + 1e-6 {
        return Err(Error::Unsupported(format!(
            "the disturbance voltage of a circuit whose waveforms repeat with {:.4} Hz, less than {} \
             Hz",
            1.0 / period,
            super::F_0_LOWEST
        )));
    }
    if opts.settle_periods == 0 {
        return Err(bad("needs at least 1 settling period".into()));
    }
    if !(super::F_MIN..=F_MAX).contains(&opts.f_max) {
        return Err(bad(format!(
            "f_max must be {} to {F_MAX} Hz, got {}",
            super::F_MIN,
            opts.f_max
        )));
    }
    let nodes = [ports.line_1, ports.line_2, ports.reference];
    if nodes.iter().any(|n| n.0 > c.node_count()) {
        return Err(bad("a measuring port is not a node of the circuit".into()));
    }
    if check_fundamental(1.0 / period).is_err() {
        return long_emission(c, ports, opts, extras, observer);
    }
    let h_max = (1.0 / (POINTS_PER_CYCLE * opts.f_max)).min(period / 50.0);
    let real_edges = matches!(opts.edges, EdgeModel::Real(_));
    let steps = (opts.settle_periods + 1) as f64 * period / h_max;
    if steps > MAX_STEPS as f64 {
        return Err(bad(format!(
            "{} settling periods of {period} s need at least {steps:.0} time steps, more than \
             {MAX_STEPS}: use fewer settling periods",
            opts.settle_periods
        )));
    }
    let x0 = steady_start(c, period, &opts.steady, observer)?;
    // The start moves by less than one period, so the run needs one more.
    let mut o = SwitchingOptions::new((opts.settle_periods + 2) as f64 * period, h_max);
    o.rel_tol = opts.steady.rel_tol;
    o.abs_tol = opts.steady.abs_tol;
    let last = opts.settle_periods as f64 * period;
    // The window with real devices starts in the first period; else only the last periods count.
    let recorded = if real_edges { 0.0 } else { last - period };
    if recorded > 0.0 {
        o.record_from = recorded;
    }
    let ideal = c.switching_transient_observed(&o, Some(&x0), observer)?;
    let voltages = |node_voltages: &[Vec<f64>], points: usize| {
        let v = |n: NodeId, k: usize| n.0.checked_sub(1).map_or(0.0, |j| node_voltages[j][k]);
        [ports.line_1, ports.line_2].map(|n| {
            (0..points)
                .map(|k| v(n, k) - v(ports.reference, k))
                .collect::<Vec<f64>>()
        })
    };
    let currents = |elements: &[String], element_currents: &[Vec<f64>]| -> Result<Vec<Vec<f64>>> {
        let wanted = kept_currents(&extras.currents, elements)?;
        Ok(wanted
            .iter()
            .map(|j| element_currents[*j].clone())
            .collect())
    };
    let mut losses = Vec::new();
    // The devices with their waveforms, and the circuit without them.
    let across = |e: &Element, node_voltages: &[Vec<f64>], points: usize| -> Vec<f64> {
        let v = |n: NodeId, k: usize| n.0.checked_sub(1).map_or(0.0, |j| node_voltages[j][k]);
        (0..points).map(|k| v(e.a, k) - v(e.b, k)).collect()
    };
    let (start, times, volts, amps, steps, linear, devices) = match &opts.edges {
        EdgeModel::Ideal => {
            let start = quiet_instant(c, &ideal, recorded, period, 0.0, QUIET_PART * period)?;
            let v = voltages(&ideal.node_voltages, ideal.times.len());
            let names: Vec<String> = c.elements.iter().map(|e| e.name.clone()).collect();
            let i = currents(&names, &ideal.element_currents)?;
            let mut linear = c.clone();
            linear.elements.retain(|e| !e.is_switched());
            let switched = c.elements.iter().enumerate();
            let devices = switched
                .filter(|(_, e)| e.is_switched())
                .map(|(j, e)| Port {
                    a: e.a,
                    b: e.b,
                    v: across(e, &ideal.node_voltages, ideal.times.len()),
                    i: ideal.element_currents[j].clone(),
                })
                .collect::<Vec<_>>();
            let (times, steps) = (ideal.times, ideal.steps_accepted);
            (start, times, v, i, steps, linear, devices)
        }
        EdgeModel::Real(real) => {
            let start = quiet_instant(c, &ideal, recorded, period, real.t_dead, QUIET_TIME)?;
            let mut linear = with_stray(c, &real.stray)?;
            let to = start + last + period;
            let r = real_edges_run(
                &linear,
                &ideal,
                real,
                &extras.igbts,
                [start, to],
                h_max,
                observer,
            )?;
            linear.elements.retain(|e| !e.is_switched());
            // The nodes of `c` keep their numbers.
            let v = voltages(&r.node_voltages, r.times.len());
            let i = currents(&r.elements, &r.element_currents)?;
            for d in &r.devices {
                let e = r.heat_between(&d.name, to - period, to).unwrap_or(0.0);
                losses.push(DeviceLoss {
                    element: d.name.clone(),
                    p: e / period,
                });
            }
            let devices = device_ports(c, &r);
            (start, r.times, v, i, r.steps_accepted, linear, devices)
        }
    };
    // Other sources would need phasors of their own.
    let by_harmonics = !devices.is_empty() && linear.elements.iter().all(is_constant);
    // The receiver reads lines beyond the end of the range, too.
    let reads = 1.0 / period < super::F_0_LINES * (1.0 - 1e-6);
    let beyond = if reads { FILTER_REACH * BANDWIDTH } else { 0.0 };
    let lines = Disturbance::lines(period, opts.f_max)?.1 + (beyond * period).ceil() as usize;
    let evaluate = |from: f64| -> Result<Evaluated> {
        let mut gap = 0.0f64;
        let mut t = Vec::new();
        let v = [0, 1].map(|k| {
            let (ts, y, g) = closed(&times, &volts[k], from, period, 0.0);
            gap = gap.max(g.abs());
            t = ts;
            y
        });
        let (p, linear) = if by_harmonics {
            let cut = |y: &[f64]| closed(&times, y, from, period, 0.0).1;
            let ports_of: Vec<Port> = devices
                .iter()
                .map(|p| Port {
                    v: cut(&p.v),
                    i: cut(&p.i),
                    ..*p
                })
                .collect();
            let linear = LinearPart::new(linear.clone(), &ports_of, &t, lines)?;
            let p = [ports.line_1, ports.line_2].map(|n| linear.voltage(n, ports.reference));
            (p, Some(linear))
        } else {
            let p = [harmonics(&t, &v[0], lines)?, harmonics(&t, &v[1], lines)?];
            (p.map(|h| h.phasors()), None)
        };
        Ok(Evaluated {
            disturbance: Disturbance::from_phasors(period, opts.f_max, &p[0], &p[1])?,
            phasors: p,
            t,
            v,
            gap,
            linear,
        })
    };
    let before = evaluate(start + last - period)?.disturbance;
    let Evaluated {
        disturbance,
        phasors,
        t: evaluated,
        v: [v_1, v_2],
        gap: period_gap,
        linear,
    } = evaluate(start + last)?;
    let receiver = reads.then(|| {
        let carrier = c.elements.iter().filter_map(Element::gate).map(|g| g.f_sw);
        let tuning = ReceiverSpectrum::tuning(carrier.reduce(f64::max), opts.f_max);
        ReceiverSpectrum::from_phasors(1.0 / period, &phasors[0], &phasors[1], tuning)
    });
    let currents = extras
        .currents
        .iter()
        .zip(&amps)
        .map(|(name, y)| {
            let (t, integrated, _) = closed(&times, y, start + last, period, 0.5);
            let mean = harmonics(&t, &integrated, 1)?.mean;
            let settled = linear
                .as_ref()
                .and_then(|l| l.current(name, &evaluated, mean));
            Ok(ElementCurrent {
                element: name.clone(),
                i: settled.unwrap_or(integrated),
            })
        })
        .collect::<Result<_>>()?;
    let repeat_change = [Trace::Line1, Trace::Line2]
        .iter()
        .flat_map(|&x| disturbance.levels(x).iter().zip(before.levels(x)))
        .filter(|(a, b)| a.max(**b) >= REPEAT_LEVEL)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    Ok(EmissionDetail {
        run: EmissionRun {
            disturbance,
            times: evaluated,
            v_1,
            v_2,
            repeat_change,
            period_gap,
            steps,
        },
        currents,
        losses,
        receiver: receiver.transpose()?,
    })
}

/// Run of the circuit `c` with the real devices of `real` and `igbts` over `[from, to]` in s, started from
/// the state of the run `ideal` of the same circuit, with steps of at most `h_max` in s.
pub(super) fn real_edges_run(
    c: &Circuit,
    ideal: &SwitchingResult,
    real: &RealEdges,
    igbts: &[WindowIgbt],
    [from, to]: [f64; 2],
    h_max: f64,
    observer: &mut dyn FnMut(Progress) -> Control,
) -> Result<DetailedResult> {
    let window = DetailWindow {
        t_start: from,
        t_stop: to,
        t_dead: real.t_dead,
        devices: real.devices.clone(),
    };
    let mut o = DetailedOptions::new(from, to);
    o.h_max = h_max;
    o.rel_tol = real.rel_tol;
    o.max_steps = MAX_STEPS;
    window
        .circuit_with(c, ideal, igbts)?
        .run_observed(&o, observer)
}

/// The waveforms of the real devices of `r` at the terminals that the elements of the same names have in `c`.
pub(super) fn device_ports(c: &Circuit, r: &DetailedResult) -> Vec<Port> {
    let v = |n: NodeId, k: usize| n.0.checked_sub(1).map_or(0.0, |j| r.node_voltages[j][k]);
    r.devices
        .iter()
        .filter_map(|d| {
            // A device sits with its body diode, package and driver between the terminals of the
            // element whose name it has.
            let e = c.elements.iter().find(|e| e.name == d.name)?;
            // The current of a diode model counts from the cathode to the anode.
            let diode = matches!(e.kind, ElementKind::Diode { .. });
            let sign = if diode { -1.0 } else { 1.0 };
            Some(Port {
                a: e.a,
                b: e.b,
                v: (0..r.times.len()).map(|k| v(e.a, k) - v(e.b, k)).collect(),
                i: d.i_d.iter().map(|i| sign * i).collect(),
            })
        })
        .collect()
}

/// True if the element is no source, or a constant one.
pub(super) fn is_constant(e: &Element) -> bool {
    match &e.kind {
        ElementKind::VoltageSource(w) | ElementKind::CurrentSource(w) => {
            matches!(w, Waveform::Dc { .. })
        }
        _ => true,
    }
}

/// One evaluated period.
struct Evaluated {
    disturbance: Disturbance,
    /// Phasors (peak) in V of the voltages of both ports.
    phasors: [Vec<Complex>; 2],
    /// Times in s.
    t: Vec<f64>,
    /// Voltages of both ports in V.
    v: [Vec<f64>; 2],
    /// Removed gap in V.
    gap: f64,
    linear: Option<LinearPart>,
}

pub(super) fn bad(m: String) -> Error {
    Error::InvalidParameter(format!("conducted emission: {m}"))
}

/// The middle of the longest pause between two edges of the switches of `c` in a period of `run`
/// from `from` (s, a multiple of `period`) on, as a time in the period in s. It must be `quiet`
/// (s) away from the edges. A turn-on edge ends `t_dead` (s) later. 0 without any edge.
pub(super) fn quiet_instant(
    c: &Circuit,
    run: &SwitchingResult,
    from: f64,
    period: f64,
    t_dead: f64,
    quiet: f64,
) -> Result<f64> {
    let t = longest_pause(c, run, from + 2.0 * period, t_dead, quiet)?;
    Ok(t.unwrap_or(0.0) % period)
}

/// The middle in s of the longest pause between two edges of the switches of `c` in `run` before `to`
/// (s), at least `quiet` (s) away from the edges; `None` without any edge. A turn-on edge ends `t_dead`
/// (s) later.
pub(super) fn longest_pause(
    c: &Circuit,
    run: &SwitchingResult,
    to: f64,
    t_dead: f64,
    quiet: f64,
) -> Result<Option<f64>> {
    if !(t_dead.is_finite() && t_dead >= 0.0) {
        return Err(bad(format!(
            "t_dead must be finite and >= 0 s, got {t_dead}"
        )));
    }
    let mut busy: Vec<(f64, f64)> = run
        .events
        .iter()
        .filter(|e| e.t < to && c.elements[e.element].gate().is_some())
        .map(|e| (e.t, if e.on { e.t + t_dead } else { e.t }))
        .collect();
    if busy.is_empty() {
        return Ok(None);
    }
    busy.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut free: Option<(f64, f64)> = None;
    let mut end = busy[0].1;
    for &(from, to) in &busy[1..] {
        if free.is_none_or(|(a, b)| from - end > b - a) {
            free = Some((end, from));
        }
        end = end.max(to);
    }
    match free {
        Some((a, b)) if (b - a) / 2.0 >= quiet => Ok(Some(0.5 * (a + b))),
        _ => Err(bad(format!(
            "no pause of {} s between two switching edges: the evaluation cannot start",
            2.0 * quiet
        ))),
    }
}

/// `c` with the stray inductances in place of their 0 V sources.
pub(super) fn with_stray(c: &Circuit, stray: &[StrayInductance]) -> Result<Circuit> {
    let mut c = c.clone();
    for s in stray {
        if !(s.l.is_finite() && s.l > 0.0) {
            return Err(bad(format!(
                "{}: the stray inductance must be finite and > 0 H, got {}",
                s.element, s.l
            )));
        }
        let e = c
            .elements
            .iter_mut()
            .find(|e| e.name == s.element)
            .filter(|e| {
                matches!(e.kind, ElementKind::VoltageSource(Waveform::Dc { value }) if value == 0.0)
            })
            .ok_or_else(|| {
                bad(format!(
                    "{}: a stray inductance needs a 0 V source of this name in the circuit",
                    s.element
                ))
            })?;
        e.kind = ElementKind::Inductor { l: s.l, i0: 0.0 };
    }
    Ok(c)
}

/// [`slice`] without the gap between its end and its start, which is returned as well: a straight line
/// over the period that is 0 at the part `zero` of it.
pub(super) fn closed(
    t: &[f64],
    y: &[f64],
    from: f64,
    period: f64,
    zero: f64,
) -> (Vec<f64>, Vec<f64>, f64) {
    let (t, mut y) = slice(t, y, from, period);
    let gap = y[y.len() - 1] - y[0];
    for (x, y) in t.iter().zip(&mut y) {
        *y -= gap * (x / period - zero);
    }
    (t, y, gap)
}

/// The points of the waveform `y` over `t` (s, non-decreasing) in [`from`, `from` + `period`],
/// with interpolated ends and times from 0.
fn slice(t: &[f64], y: &[f64], from: f64, period: f64) -> (Vec<f64>, Vec<f64>) {
    let at = |x: f64| {
        let k = t.partition_point(|&s| s <= x);
        if k == 0 {
            y[0]
        } else if k == t.len() {
            y[k - 1]
        } else {
            y[k - 1] + (y[k] - y[k - 1]) * (x - t[k - 1]) / (t[k] - t[k - 1])
        }
    };
    let to = from + period;
    let (a, b) = (
        t.partition_point(|&s| s <= from),
        t.partition_point(|&s| s < to),
    );
    let mut ts = Vec::with_capacity(b - a + 2);
    let mut ys = Vec::with_capacity(b - a + 2);
    ts.push(0.0);
    ys.push(at(from));
    for k in a..b {
        // A point within rounding of an end is that end.
        let x = t[k] - from;
        if x > 1e-12 * period && x < period * (1.0 - 1e-12) {
            ts.push(x);
            ys.push(y[k]);
        }
    }
    ts.push(period);
    ys.push(at(to));
    (ts, ys)
}
