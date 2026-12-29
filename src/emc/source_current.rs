//! Currents that radiate, calculated from the circuit up to 300 MHz: the common-mode current of a
//! supply cable and the current of elements, as readings of a measuring receiver with 120 kHz
//! bandwidth. They are the input of [`super::radiated`].
//!
//! **Cable.** Two equal, lossless round wires over a conducting plane ([`CableGeometry`]) lie between the
//! artificial networks and the circuit. With the images of the wires their inductances per metre are (C. R.
//! Paul, *Analysis of Multiconductor Transmission Lines*, 2nd ed., 2008, section 4.2, for r, s ≪ h and
//! r ≪ s)
//!
//! ```text
//! L_s = μ₀/2π·ln(2h/r),   L_m = μ₀/2π·ln(√(s² + 4h²)/s)
//! ```
//!
//! and in air both modes travel with the speed of light c, which gives the capacitances. The
//! impedances are Z_cm = c·(L_s + L_m)/2 for the common mode (both wires together against the plane) and
//! Z_dm = 2c·(L_s − L_m) for the differential mode. A cable without a protective conductor is assumed.
//!
//! **Calculation.** The real devices run in the time domain with the cable as a chain of T sections.
//! Then the devices become sources with their waveforms (substitution theorem, as for the disturbance
//! voltage), and one AC analysis per harmonic gives the currents. There a section of the length Δ has
//! the values of an ideal line of this length at the frequency f, with x = πfΔ/c:
//!
//! ```text
//! L → L·tan(x)/x,   C → C·sin(2x)/(2x)
//! ```
//!
//! (equivalent T circuit of a line, D. M. Pozar, *Microwave Engineering*, 4th ed., Table 4.1), so the
//! chain is exact at the ends of its sections.
//!
//! **What the result is.** The radiation does not damp the cable here (see [`CableGeometry::height`]), its real losses are missing, and
//! so are the housing, the protective conductor and every coupling that is not drawn. Lumped parasitics describe a
//! layout only as long as it is short against the wavelength (1 m at 300 MHz). The current is an estimate,
//! and a current probe on the first sample is the better source.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use super::linear::{add_source, Port};
use super::radiated::{C_0, F_MAX, F_MIN, MAX_HEIGHT, MAX_LENGTH, MIN_LENGTH};
use super::receiver::{tuned_frequencies, FILTER_REACH};
use super::run::{
    closed, device_ports, is_constant, quiet_instant, real_edges_run, steady_start, with_stray,
    MAX_STEPS, QUIET_TIME,
};
use super::{Band, Corners, Detected, RealEdges, Receiver, TrainPlan, F_0_MIN, POINTS_PER_CYCLE};
use crate::circuit::ac::Complex;
use crate::circuit::detailed::WindowIgbt;
use crate::circuit::{
    Circuit, Control, Element, ElementKind, NodeId, PeriodicMode, PeriodicOptions, Progress,
    SwitchingOptions, SwitchingResult, TransformerWinding, Waveform,
};
use crate::{Error, Result};

/// Readings below this level in dBµA do not count for [`SourceCurrents::repeat_change`]: 1 µA, some
/// 10 dB below the common-mode current that brings a cable to the common limits.
pub const REPEAT_CURRENT: f64 = 0.0;

/// Sections of the cable per wavelength at [`F_MAX`] (count). In the AC analysis the largest current is at
/// most half a section away from a calculated one, cos(π/16), 0.17 dB. In the time domain a section
/// delays the wave of this frequency by 0.7 % too much.
const SECTIONS_PER_WAVELENGTH: f64 = 16.0;

/// Longest way in m: the longest cable of [`super::radiated`] with its vertical pieces.
const MAX_WAY: f64 = MAX_LENGTH + 2.0 * MAX_HEIGHT;

fn bad(m: String) -> Error {
    Error::InvalidParameter(format!("current from the circuit: {m}"))
}

/// Two equal round wires side by side over a conducting plane.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CableGeometry {
    /// Way of the current in m from the artificial network to the converter, with the pieces down to the
    /// plane ([`super::radiated::Cable::way`]); [`MIN_LENGTH`] to 18 m.
    pub length: f64,
    /// Height of the wires above the plane in m (finite, at least twice the spacing). Line theory holds for
    /// heights far below the wavelength ([`Self::LOW_HEIGHT`]). A higher cable loses power by radiation: its
    /// resonances are damped, and their calculated peaks are too high (at 0.8 m by about 10 to 15 dB).
    pub height: f64,
    /// Radius of a conductor in m (finite, > 0).
    pub radius: f64,
    /// Distance between the axes of the wires in m (finite, at least 3 radii).
    pub spacing: f64,
}

impl CableGeometry {
    /// Radius of a conductor of 2.5 mm² in m: √(2.5 mm²/π).
    pub const RADIUS: f64 = 0.892e-3;

    /// Distance of two such wires with 0.8 mm of insulation that touch each other, in m.
    pub const SPACING: f64 = 3.4e-3;

    /// Height in m up to which line theory holds at 300 MHz and the radiation hardly damps the cable: a tenth of
    /// the wavelength.
    pub const LOW_HEIGHT: f64 = 0.1;

    /// Two insulated wires of 2.5 mm² of the `length` and the `height` in m.
    pub const fn new(length: f64, height: f64) -> Self {
        Self {
            length,
            height,
            radius: Self::RADIUS,
            spacing: Self::SPACING,
        }
    }

    /// Checks the ranges documented on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        if !(MIN_LENGTH..=MAX_WAY).contains(&self.length) {
            return Err(bad(format!(
                "the way along the cable must be {MIN_LENGTH} to {MAX_WAY} m, got {}",
                self.length
            )));
        }
        let (r, s, h) = (self.radius, self.spacing, self.height);
        if !(r > 0.0 && s >= 3.0 * r && h >= 2.0 * s && h.is_finite()) {
            return Err(bad(format!(
                "the cable needs 0 < 3 * radius <= spacing <= height / 2, got a radius of {r} m, a \
                 spacing of {s} m and a height of {h} m"
            )));
        }
        Ok(())
    }

    /// Self and mutual inductance of the wires over the plane in H/m.
    fn inductances(&self) -> [f64; 2] {
        let (r, s, h2) = (self.radius, self.spacing, 2.0 * self.height);
        // μ₀/2π, with μ₀ = 4π·1e-7 H/m to 1e-9.
        [(h2 / r).ln(), (s.hypot(h2) / s).ln()].map(|x| 2e-7 * x)
    }

    /// Characteristic impedance in Ω of both wires together against the plane.
    pub fn common_mode_impedance(&self) -> f64 {
        let [s, m] = self.inductances();
        0.5 * C_0 * (s + m)
    }

    /// Characteristic impedance in Ω of one wire against the other. The formula for thin wires gives too much
    /// for close ones: 160 Ω instead of 151 Ω (120 Ω·arcosh(s/2r)) for those of [`Self::new`], and the
    /// insulation, which lowers it further, is missing. The common mode hardly depends on it.
    pub fn differential_mode_impedance(&self) -> f64 {
        let [s, m] = self.inductances();
        2.0 * C_0 * (s - m)
    }
}

/// A cable between the artificial networks and the circuit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SupplyCable {
    /// Names of two sources of 0 V (DC), one per wire, whose place the cable takes: first terminal
    /// at the artificial network, second one at the converter. The steady state with ideal switches is that
    /// without a cable.
    pub sources: [String; 2],
    /// The plane under the cable: the reference of the artificial networks.
    pub reference: NodeId,
    /// Wires.
    pub geometry: CableGeometry,
}

/// The cable in a circuit as a chain of `n` T sections.
struct Chain {
    /// Length of a section in m.
    delta: f64,
    /// Elements of the wires along the way: `[wire 1, wire 2]` at the start of the cable, after the first
    /// section, …, at its end.
    wires: Vec<[usize; 2]>,
    /// Indices of the shunt capacitors.
    shunts: Vec<usize>,
}

impl SupplyCable {
    /// Smallest number of sections of at most 1/[`SECTIONS_PER_WAVELENGTH`] wavelengths.
    fn sections(&self) -> usize {
        (self.geometry.length * F_MAX * SECTIONS_PER_WAVELENGTH / C_0).ceil() as usize
    }

    /// Indices of the two sources in `c`.
    fn source_elements(&self, c: &Circuit) -> Result<[usize; 2]> {
        let find = |name: &String| {
            c.elements
                .iter()
                .position(|e| {
                    let zero = |w: &Waveform| matches!(w, Waveform::Dc { value } if *value == 0.0);
                    e.name == *name && matches!(&e.kind, ElementKind::VoltageSource(w) if zero(w))
                })
                .ok_or_else(|| {
                    bad(format!(
                        "{name}: the cable needs a 0 V source of this name in the circuit"
                    ))
                })
        };
        let found = [find(&self.sources[0])?, find(&self.sources[1])?];
        if found[0] == found[1] {
            return Err(bad("the cable needs two different sources".into()));
        }
        if self.reference.0 > c.node_count() {
            return Err(bad("the reference is not a node of the circuit".into()));
        }
        Ok(found)
    }

    /// Puts `n` sections between the sources and the converter. The elements and nodes of `c` keep
    /// their numbers.
    fn insert(&self, c: &mut Circuit, n: usize) -> Result<Chain> {
        let sources = self.source_elements(c)?;
        let delta = self.geometry.length / n as f64;
        let [l_s, l_m] = self.geometry.inductances();
        let per_c2 = 1.0 / (C_0 * C_0);
        // Capacitances per metre from C = L⁻¹/c²: of each wire to the plane, and between the wires.
        let c_g = per_c2 / (l_s + l_m);
        let c_m = 0.5 * (per_c2 / (l_s - l_m) - c_g);
        let ends = sources.map(|j| c.elements[j].b);
        let mut at = [0, 1].map(|w| c.add_node(&format!("cable {} start", w + 1)));
        for (&j, &node) in sources.iter().zip(&at) {
            c.elements[j].b = node;
        }
        let mut chain = Chain {
            delta,
            wires: Vec::with_capacity(n + 1),
            shunts: Vec::with_capacity(3 * n),
        };
        for k in 0..=n {
            let last = k == n;
            let to = if last {
                ends
            } else {
                [0, 1].map(|w| c.add_node(&format!("cable {} {k}", w + 1)))
            };
            let way = if k == 0 || last { 0.5 * delta } else { delta };
            let windings =
                [0, 1].map(|w| TransformerWinding::new(at[w], to[w], 1.0, 0.0, (l_s - l_m) * way));
            chain.wires.push([c.elements.len(), c.elements.len() + 1]);
            c.transformer(&format!("cable {k}"), l_m * way, &windings, None);
            if !last {
                for (name, a, b, farad) in [
                    ("g1", to[0], self.reference, c_g),
                    ("g2", to[1], self.reference, c_g),
                    ("m", to[0], to[1], c_m),
                ] {
                    chain.shunts.push(c.elements.len());
                    c.capacitor(&format!("cable {k} {name}"), a, b, farad * delta, 0.0);
                }
            }
            at = to;
        }
        Ok(chain)
    }

    /// `run` for the circuit `with` that [`Self::insert`] made from the one of the run: the wires carry the
    /// currents of the sources and have their voltage everywhere.
    fn extend(&self, run: &mut SwitchingResult, with: &Circuit, chain: &Chain) -> Result<()> {
        let sources = self.source_elements(with)?;
        let points = run.times.len();
        // The added nodes alternate between the wires.
        let first = run.node_voltages.len();
        for k in first..with.node_count() {
            let n = with.elements[sources[(k - first) % 2]].a;
            let v = n.0.checked_sub(1).map(|j| run.node_voltages[j].clone());
            run.node_voltages
                .push(v.unwrap_or_else(|| vec![0.0; points]));
        }
        for j in run.element_currents.len()..with.elements.len() {
            let wire = chain
                .wires
                .iter()
                .find_map(|w| w.iter().position(|x| *x == j));
            run.element_currents.push(match wire {
                Some(w) => run.element_currents[sources[w]].clone(),
                None => vec![0.0; points],
            });
            run.on_states.push(Vec::new());
        }
        Ok(())
    }
}

impl Chain {
    /// Gives the elements of the chain in `c`, whose values without this are those of `plain`, the values of an
    /// ideal line at the frequency `f` in Hz.
    fn tune(&self, c: &mut Circuit, plain: &Circuit, f: f64) {
        let x = PI * f * self.delta / C_0;
        let (l_factor, c_factor) = (x.tan() / x, (2.0 * x).sin() / (2.0 * x));
        for &j in self.wires.iter().flatten() {
            match (&mut c.elements[j].kind, &plain.elements[j].kind) {
                (
                    ElementKind::Transformer { l_m, l_leak, .. },
                    ElementKind::Transformer {
                        l_m: m, l_leak: l, ..
                    },
                ) => {
                    *l_m = m * l_factor;
                    *l_leak = l * l_factor;
                }
                (ElementKind::Winding { l_leak, .. }, ElementKind::Winding { l_leak: l, .. }) => {
                    *l_leak = l * l_factor;
                }
                _ => {}
            }
        }
        for &j in &self.shunts {
            if let (ElementKind::Capacitor { c, .. }, ElementKind::Capacitor { c: farad, .. }) =
                (&mut c.elements[j].kind, &plain.elements[j].kind)
            {
                *c = farad * c_factor;
            }
        }
    }
}

/// Settings of [`source_currents`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SourceCurrentOptions {
    /// Period of the waveforms in s, 1/f_0 with f_0 ≥ [`F_0_MIN`].
    pub period: f64,
    /// Search for the steady state with ideal switches.
    pub steady: PeriodicOptions,
    /// Periods between the steady state with ideal switches and the evaluated one (count, ≥ 1).
    pub settle_periods: usize,
    /// Real switching edges. Ideal ones have no meaning at these frequencies.
    pub edges: RealEdges,
    /// Models of the IGBTs.
    pub igbts: Vec<WindowIgbt>,
}

impl SourceCurrentOptions {
    /// Options for the period `period` (s): 2 settling periods, the search for the steady state as
    /// [`super::EmissionOptions::new`].
    pub fn new(period: f64, edges: RealEdges) -> Self {
        let mut steady = PeriodicOptions::new(PeriodicMode::Shooting, period / 200.0);
        steady.ss_tol = 1e-6;
        steady.loss_tol = 1e-4;
        Self {
            period,
            steady,
            settle_periods: 2,
            edges,
            igbts: Vec::new(),
        }
    }
}

/// Result of [`source_currents`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SourceCurrents {
    /// Tuned frequencies of the receiver in Hz, [`F_MIN`] to [`F_MAX`].
    pub f: Vec<f64>,
    /// Common-mode current of the cable (both wires together, RMS) in dBµA, at every frequency where it is
    /// largest along the cable.
    pub cable: Option<Detected>,
    /// Way in m from the artificial network to the place of that current, per frequency; empty without a
    /// cable.
    pub place: Vec<f64>,
    /// Currents of the wanted elements in dBµA (RMS).
    pub elements: Vec<Detected>,
    /// Largest change of a peak reading from the period before in dB, over the readings of at least
    /// [`REPEAT_CURRENT`]. A large value means that the circuit has not settled.
    pub repeat_change: f64,
    /// Accepted time steps of the run with real devices (count).
    pub steps: usize,
}

/// Harmonics of the wanted currents.
struct Phasors {
    /// Number of the first harmonic.
    first: usize,
    /// Per place along the cable.
    cable: Vec<Vec<Complex>>,
    /// Per element.
    elements: Vec<Vec<Complex>>,
}

/// Currents that radiate from 30 MHz to 300 MHz, from the circuit `c` with real switching edges: the
/// common-mode current of `cable` and the currents of the elements `elements` (names), e.g. of the capacitor
/// in the commutation loop.
///
/// 1. The periodic steady state with ideal switches, without the cable.
/// 2. [`SourceCurrentOptions::settle_periods`] periods and the evaluated one with real devices and the cable, with
///    at least [`POINTS_PER_CYCLE`] steps per cycle of [`F_MAX`]. This takes ten times as long as a
///    calculation up to 30 MHz.
/// 3. The currents per harmonic, and from them the readings of a receiver for bands C and D ([`Band::Cd`]).
///
/// `observer` gets the progress ([`Progress::t`] is the time in the current integration) and may
/// stop the calculation ([`Error::Cancelled`]).
///
/// Non-linear inductors and capacitors must be linearised before
/// ([`Circuit::linearized_in_steady_state`]).
///
/// Errors: [`Error::Unsupported`] for a period longer than 1/[`F_0_MIN`], a source that is not constant and a
/// circuit without switches; [`Error::InvalidParameter`] for a cable or an element that does not fit the
/// circuit, invalid options or models, and a run of more than 3 million time steps; those of the simulations.
pub fn source_currents(
    c: &Circuit,
    cable: Option<&SupplyCable>,
    elements: &[String],
    opts: &SourceCurrentOptions,
    observer: &mut dyn FnMut(Progress) -> Control,
) -> Result<SourceCurrents> {
    let period = opts.period;
    if !(period.is_finite() && period > 0.0) {
        return Err(bad(format!(
            "the period must be finite and > 0 s, got {period}"
        )));
    }
    c.reject_nonlinear()?;
    if period * F_0_MIN > 1.0 + 1e-6 {
        return Err(Error::Unsupported(format!(
            "currents up to 300 MHz of a circuit whose waveforms repeat with {:.4} Hz, less than \
             {F_0_MIN} Hz: calculate one operating point with a constant duty cycle",
            1.0 / period
        )));
    }
    if opts.settle_periods == 0 {
        return Err(bad("needs at least 1 settling period".into()));
    }
    let not_constant = c.elements.iter().find(|e| !is_constant(e));
    if let Some(e) = not_constant {
        return Err(Error::Unsupported(format!(
            "currents up to 300 MHz with the source {}, which is not constant",
            e.name
        )));
    }
    if !c.elements.iter().any(Element::is_switched) {
        return Err(Error::Unsupported(
            "currents up to 300 MHz of a circuit without switches and diodes".into(),
        ));
    }
    for name in elements {
        if !c
            .elements
            .iter()
            .any(|e| e.name == *name && !e.is_switched())
        {
            return Err(bad(format!(
                "{name}: no element of this name whose current is calculated (a device with real edges \
                 has none)"
            )));
        }
    }
    if let Some(x) = cable {
        x.geometry.validate()?;
        x.source_elements(c)?;
    }
    let h_max = (1.0 / (POINTS_PER_CYCLE * F_MAX)).min(period / 50.0);
    let steps = (opts.settle_periods + 1) as f64 * period / h_max;
    if steps > MAX_STEPS as f64 {
        return Err(bad(format!(
            "{} settling periods of {period} s need at least {steps:.0} time steps, more than \
             {MAX_STEPS}: use fewer settling periods",
            opts.settle_periods
        )));
    }

    let x0 = steady_start(c, period, &opts.steady, observer)?;
    let mut o = SwitchingOptions::new((opts.settle_periods + 2) as f64 * period, period / 200.0);
    o.rel_tol = opts.steady.rel_tol;
    o.abs_tol = opts.steady.abs_tol;
    let mut ideal = c.switching_transient_observed(&o, Some(&x0), observer)?;
    let start = quiet_instant(c, &ideal, 0.0, period, opts.edges.t_dead, QUIET_TIME)?;
    let mut linear = with_stray(c, &opts.edges.stray)?;
    let mut with_cable = linear.clone();
    if let Some(x) = cable {
        let chain = x.insert(&mut with_cable, x.sections())?;
        x.extend(&mut ideal, &with_cable, &chain)?;
    }
    let last = start + opts.settle_periods as f64 * period;
    let window = [start, last + period];
    let r = real_edges_run(
        &with_cable,
        &ideal,
        &opts.edges,
        &opts.igbts,
        window,
        h_max,
        observer,
    )?;
    drop(ideal);
    let devices = device_ports(c, &r);

    linear.elements.retain(|e| !e.is_switched());
    let chain = cable
        .map(|x| x.insert(&mut linear, x.sections()))
        .transpose()?;
    // The harmonics that the filter of the receiver lets through.
    let reach = FILTER_REACH * Band::Cd.bandwidth();
    let harmonics = [
        ((F_MIN - reach) * period).floor().max(1.0) as usize,
        ((F_MAX + reach) * period).ceil() as usize,
    ];
    let plan = TrainPlan::new(period, harmonics[1]);
    let mut evaluate = |from: f64| {
        let ports: Vec<Port> = devices
            .iter()
            .map(|p| {
                let cut = |y: &[f64]| closed(&r.times, y, from, period, 0.0).1;
                Port {
                    v: cut(&p.v),
                    i: cut(&p.i),
                    ..*p
                }
            })
            .collect();
        let t = closed(&r.times, &r.times, from, period, 0.0).0;
        phasors(
            &linear,
            chain.as_ref(),
            elements,
            &ports,
            &t,
            &plan,
            harmonics,
            observer,
        )
    };
    let before = evaluate(last - period)?;
    let now = evaluate(last)?;

    let carrier = c.elements.iter().filter_map(Element::gate).map(|g| g.f_sw);
    let f = tuned_frequencies(
        carrier.reduce(f64::max),
        [F_MIN, F_MAX],
        Band::Cd.tuning_step(),
    );
    let (cable_now, place) = readings(&now, period, &f, chain.as_ref())?;
    let (cable_before, _) = readings(&before, period, &f, chain.as_ref())?;
    let change = cable_now
        .iter()
        .zip(&cable_before)
        .flat_map(|(a, b)| a.peak.iter().zip(&b.peak))
        .filter(|(a, b)| a.max(**b) >= REPEAT_CURRENT)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let mut all = cable_now.into_iter();
    Ok(SourceCurrents {
        f,
        cable: chain.as_ref().and_then(|_| all.next()),
        place,
        elements: all.collect(),
        repeat_change: change,
        steps: r.steps_accepted,
    })
}

/// Harmonics `first` to `last` of the wanted currents in the periodic steady state of `linear`, driven by
/// the devices `ports` with their waveforms at the times `t` (s) of one period.
#[allow(clippy::too_many_arguments)]
fn phasors(
    linear: &Circuit,
    chain: Option<&Chain>,
    elements: &[String],
    ports: &[Port],
    t: &[f64],
    plan: &TrainPlan,
    [first, last]: [usize; 2],
    observer: &mut dyn FnMut(Progress) -> Control,
) -> Result<Phasors> {
    let mut c = linear.clone();
    let mut sources = Vec::with_capacity(ports.len());
    for (k, p) in ports.iter().enumerate() {
        let (r, e) = p.source();
        let mut corners = Corners::new(plan, false);
        for (t, e) in t.iter().zip(&e) {
            corners.point(plan, *t, *e);
        }
        let j = add_source(&mut c, k, [p.a, p.b], r, 0.0);
        sources.push((j, corners.phasors(plan)));
    }
    let wanted: Vec<usize> = elements
        .iter()
        .filter_map(|name| linear.elements.iter().position(|e| e.name == *name))
        .collect();
    let n = last + 1 - first;
    let mut out = Phasors {
        first,
        cable: vec![Vec::with_capacity(n); chain.map_or(0, |c| c.wires.len())],
        elements: vec![Vec::with_capacity(n); wanted.len()],
    };
    let mut at_f = c.clone();
    for k in first..=last {
        let f = k as f64 / plan.period();
        if let Some(chain) = chain {
            chain.tune(&mut at_f, &c, f);
        }
        let ac = at_f.solve_ac(&[f], |j, _| {
            let source = sources.iter().find(|s| s.0 == j);
            source.map_or(Complex::ZERO, |s| s.1[k - 1])
        })?;
        let current = |j: usize| ac.element_currents[j][0];
        if let Some(chain) = chain {
            for (out, [a, b]) in out.cable.iter_mut().zip(&chain.wires) {
                out.push(current(*a) + current(*b));
            }
        }
        for (out, j) in out.elements.iter_mut().zip(&wanted) {
            out.push(current(*j));
        }
        if k % 1024 == 0 {
            // The time integration is over; its end is the time of the progress.
            let progress = Progress {
                t: plan.period(),
                t_simulated: plan.period(),
                period: 0,
                shooting_iteration: 0,
                steps_accepted: 0,
            };
            if observer(progress) == Control::Stop {
                return Err(Error::Cancelled);
            }
        }
    }
    Ok(out)
}

/// Readings of the receiver at the tuned frequencies `f` in Hz: of the cable, if there is a `chain`, then
/// of the elements. The second result is the place on the cable in m per frequency.
fn readings(
    p: &Phasors,
    period: f64,
    f: &[f64],
    chain: Option<&Chain>,
) -> Result<(Vec<Detected>, Vec<f64>)> {
    let f_0 = 1.0 / period;
    let mut receiver = Receiver::for_band(f_0, Band::Cd)?;
    let line = |y: &[Complex], k: usize| {
        let at = k.checked_sub(p.first).and_then(|k| y.get(k));
        at.copied().unwrap_or(Complex::ZERO)
    };
    let mut place = Vec::new();
    let mut out = Vec::new();
    if let Some(chain) = chain {
        let mut d = Detected::default();
        for &f in f {
            let power = |y: &Vec<Complex>| receiver.power(f, |k| line(y, k));
            let all = p.cable.iter().map(power).enumerate();
            let (at, _) = all.fold((0, -1.0), |a, b| if b.1 > a.1 { b } else { a });
            d.push(receiver.read(f, |k| line(&p.cable[at], k)));
            place.push(at as f64 * chain.delta);
        }
        out.push(d);
    }
    for y in &p.elements {
        let mut d = Detected::default();
        for &f in f {
            d.push(receiver.read(f, |k| line(y, k)));
        }
        out.push(d);
    }
    Ok((out, place))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The impedances against the usual formulas with the equivalent radius √(r·s) of the two wires:
    /// 60 Ω·ln(2h/√(r·s)) and 120 Ω·ln(s/r) (free space, plane far away).
    #[test]
    fn impedances_of_two_wires_over_a_plane() {
        let g = CableGeometry::new(1.5, 0.05);
        let cm = 60.0 * (2.0 * g.height / (g.radius * g.spacing).sqrt()).ln();
        let dm = 120.0 * (g.spacing / g.radius).ln();
        assert!((g.common_mode_impedance() / cm - 1.0).abs() < 1.5e-3);
        assert!((g.differential_mode_impedance() / dm - 1.0).abs() < 1.5e-3);
    }

    /// The chain of the time domain has no factors: near its cut-off c/(πΔ) it is another cable. Its electrical
    /// length 2·asin(βΔ/2) per section stays within 1 % of an ideal line, however long the cable is.
    #[test]
    fn long_cables_get_more_sections() {
        for length in [0.1, 1.5, 10.0, MAX_WAY] {
            let cable = SupplyCable {
                sources: ["W1".into(), "W2".into()],
                reference: NodeId::GROUND,
                geometry: CableGeometry::new(length, 0.05),
            };
            cable.geometry.validate().unwrap();
            let x = 2.0 * PI * F_MAX / C_0 * length / cable.sections() as f64;
            assert!(2.0 * (0.5 * x).asin() / x < 1.01, "{length} m: {x} rad");
        }
        assert!(CableGeometry::new(MAX_WAY + 0.1, 0.05).validate().is_err());
    }

    /// A line with one end at the plane, driven at the other: I(d) = V·cos(βd)/(jZ·sin(βl)) at the
    /// distance d from the shorted end, for both modes, with sections as long as λ/6.
    #[test]
    fn the_chain_is_an_ideal_line() {
        const GND: NodeId = NodeId::GROUND;
        for (wire_2, volt) in [(1.0, 1.0), (-1.0, 0.5)] {
            let mut c = Circuit::new();
            let [a, b] = ["a", "b"].map(|n| c.add_node(n));
            let zero = Waveform::Dc { value: 0.0 };
            c.voltage_source("V1", a, GND, zero.clone())
                .voltage_source("V2", b, GND, zero.clone());
            // The far ends lie at the plane.
            c.voltage_source("W1", a, GND, zero.clone())
                .voltage_source("W2", b, GND, zero);
            let cable = SupplyCable {
                sources: ["W1".into(), "W2".into()],
                reference: GND,
                geometry: CableGeometry::new(1.5, 0.05),
            };
            let chain = cable.insert(&mut c, 9).unwrap();
            let plain = c.clone();
            // Common mode: both wires at 1 V. Differential mode: 1 V between the wires.
            let z = match wire_2 > 0.0 {
                true => cable.geometry.common_mode_impedance(),
                false => cable.geometry.differential_mode_impedance(),
            };
            for f in [3e6, 40e6, 130e6, 290e6] {
                chain.tune(&mut c, &plain, f);
                let drive = [volt, wire_2 * volt];
                let ac = c
                    .solve_ac(&[f], |j, _| {
                        Complex::new(drive.get(j).copied().unwrap_or(0.0), 0.0)
                    })
                    .unwrap();
                let beta = 2.0 * PI * f / C_0;
                for (k, [w1, w2]) in chain.wires.iter().enumerate() {
                    let [i_1, i_2] = [w1, w2].map(|j| ac.element_currents[*j][0]);
                    let i = match wire_2 > 0.0 {
                        true => i_1 + i_2,
                        false => (i_1 - i_2) * 0.5,
                    };
                    let d = 1.5 * (1.0 - k as f64 / 9.0);
                    let want = -(beta * d).cos() / (z * (beta * 1.5).sin());
                    assert!(
                        i.re.abs() < 1e-9 && (i.im / want - 1.0).abs() < 1e-6,
                        "{f} Hz, place {k}: {i:?} instead of {want}"
                    );
                }
            }
        }
    }
}
