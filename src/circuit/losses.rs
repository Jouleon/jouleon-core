//! Device losses from switched-circuit waveforms (simulation mode 3).
//!
//! A [`DeviceSpec`] maps a semiconductor (MOSFET, IGBT, diode) to the circuit elements that
//! carry its current: a [`ElementKind::Switch`] and/or an antiparallel [`ElementKind::Diode`]
//! (body diode or freewheeling diode). The circuit elements set the waveforms (their r_on may be
//! 0, an ideal switch); the datasheet model is evaluated on the simulated current, as mode 1
//! evaluates it on analytic currents:
//!
//! - **Conduction** over the on-segments of the window [t_a, t_b], T = t_b − t_a:
//!   P = (1/T)·∫ v_model(i)·i dt with v_model = R_DS(on)(T_j)·i (MOSFET), V_CE0(T_j) + r_CE(T_j)·i
//!   (IGBT), V_F0(T_j) + r_F(T_j)·i (diode), i.e. P = (V₀·∫i dt + r·∫i² dt)/T; both integrals are
//!   exact for a current linear between the accepted points ([`SwitchingResult::integrate`]).
//! - **Switching** at each [`super::SwitchingEvent`] in [t_a, t_b): E_on (switch turn-on) and E_off
//!   (turn-off) at the event current and voltage, E_rec at a diode turn-off at its forward
//!   current and the reverse voltage after it. An event counts only with current and
//!   blocking voltage above the run's `abs_tol` in the device's forward direction; a turn-on into a conducting
//!   antiparallel diode (v ≤ 0) or a turn-off of a reverse (third-quadrant) current is
//!   zero-voltage switched. The energies scale with the event's blocking voltage, or with
//!   [`DeviceSpec::v_commutation`] (e.g. the DC-link voltage) when it is set. This reproduces the mode-1 hard/soft rule of
//!   [`crate::topology::HardSwitchedCurrents`] (issue #42). MOSFET energies scale linearly,
//!   E = E_ref(T_j)·(I/I_ref)·(V/V_ref) like [`MosfetParams::switching_loss`]; IGBT and diode
//!   energies use their [`crate::losses::EnergyScaling`]. E_on of a MOSFET is the energy measured with a
//!   freewheeling device of the kind in the circuit ([`crate::losses::turn_on`]): the device that turns off with a
//!   current at the same instant, a diode or the other switch of the leg.
//!
//! - **Output capacitance at a ZVS turn-on** ([`DeviceSpec::c_oss`] > 0, v2.11.0): the circuit
//!   has no C_oss, so in the dead time the current commutates at once to the antiparallel
//!   diode, whose conducted charge Q_d = ∫ i_diode dt (from the diode's turn-on to the
//!   switch turn-on) is the charge that would have swung the two output capacitances of the
//!   leg in the real circuit. The swing is complete when Q_d ≥ 2·C_oss·V; otherwise the switch
//!   turns on at V_r = max(0, V − Q_d/(2·C_oss)) and dissipates E = C_oss·V_r² (the stored
//!   energy of the capacitances, as in mode 1, [`crate::topology::resonant`] "ZVS
//!   transition"). V is [`DeviceSpec::v_commutation`], else the largest blocking voltage
//!   of the diode in the window. A diode that conducts since the start of the record is
//!   followed back periodically from the end of the window (the window is one period of a
//!   periodic steady state). The current is taken unchanged by the missing capacitances
//!   (valid while the swing is short against the period).
//!
//! The energy balance ([`PowerBalance`]) is computed from the circuit elements themselves:
//! sources deliver = resistors, switches and diodes dissipate + stored energy change / T.

use serde::{Deserialize, Serialize};

use super::transformer::Magnetics;
use super::{Circuit, ElementKind, NodeId, SwitchingEvent, SwitchingResult};
use crate::coupling::{solve_network_coupled, FixedPointOptions};
use crate::losses::{
    turn_on_warning, DiodeParams, FreewheelKind, IgbtParams, Losses, MosfetParams, TurnOnBasis,
};
use crate::thermal::ThermalNetwork;
use crate::{Error, Result};

/// Datasheet model of a controlled switch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SwitchModel {
    /// MOSFET: R_DS(on)(T_j) and linearly scaled E_on/E_off.
    Mosfet(MosfetParams),
    /// IGBT: V_CE0 + r_CE·I and scaled E_on/E_off.
    Igbt(IgbtParams),
}

/// One semiconductor device and the circuit elements it is made of.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceSpec {
    /// Device name (for the result).
    pub name: String,
    /// Switch element name and its model.
    pub switch: Option<(String, SwitchModel)>,
    /// Diode element name (body or freewheeling diode) and its model. A thyristor is a device with this
    /// part alone: V_T0 and r_T are V_F0 and r_F of the model, and e_rec is its recovery energy at the
    /// turn-off (0 if it is not known).
    pub diode: Option<(String, DiodeParams)>,
    /// Commutation voltage in V (finite, > 0) at which the switching and recovery energies
    /// of the hard-switched events are scaled, e.g. the DC-link voltage: the convention of
    /// the datasheet double-pulse test, where the energies are given at the supply voltage
    /// and the freewheeling path's drop is part of the measurement. `None` scales with the
    /// simulated blocking voltage of each event (which includes the conduction drop of the
    /// complementary device). The hard/soft decision always uses the simulated voltage.
    /// A fixed value ignores any DC-link ripple, which matters for a non-ideal link (finite
    /// capacitance, source impedance). `None` (per-event voltage, as in PLECS-style loss
    /// tables evaluated at the simulated blocking voltage) remains a valid choice; the two
    /// differ by about V_drop/V_dc (e.g. 1.9e-3 for 0.09 V of channel drop at 48 V).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v_commutation: Option<f64>,
    /// Charge-equivalent output capacitance C_oss of the switch in F (finite, ≥ 0; C_oss =
    /// Q_oss/V at the commutation voltage). With a diode element, a zero-voltage turn-on after
    /// a diode charge Q_d < 2·C_oss·V costs C_oss·V_r² with V_r = V − Q_d/(2·C_oss) (module
    /// docs); 0 (default, omitted in files): a ZVS turn-on is loss-free.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub c_oss: f64,
}

fn is_zero(x: &f64) -> bool {
    *x == 0.0
}

/// Losses of one device, period averages in W.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceLosses {
    /// Device name from the [`DeviceSpec`].
    pub name: String,
    /// Conduction (switch + diode) and switching (E_on + E_off + E_rec) loss in W.
    pub losses: Losses,
    /// How E_on of a MOSFET fits its freewheeling device, the misfit with the most energy in the window. `None`: no hard turn-on
    /// with a noticeable energy or no MOSFET.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_on: Option<TurnOnBasis>,
}

/// Power balance of the circuit over the window, averages in W.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PowerBalance {
    /// Net power delivered by the sources in W: −(1/T)∫ v·i dt summed over the independent
    /// sources, the controlled sources (VCVS, VCCS) and the amplifier outputs. The controlled
    /// elements are active: their power comes from a supply that is not part of the circuit.
    pub p_sources: f64,
    /// Power dissipated in resistors, switches, diodes and transformer winding resistances
    /// of the circuit in W (not the core loss of [`super::transformer_losses`]). It contains the magnetic
    /// energy that is lost where an inductor current has no other way than a blocking device: the
    /// current changes at once then (`switching` module docs, "Stiff off-state loops"), and no device
    /// loss shows this energy, which a real part takes in avalanche.
    pub p_dissipated: f64,
    /// Stored-energy change per time in W: (E(t_b) − E(t_a))/T with E = Σ ½Cv² + Σ ½Li²
    /// + Σ ½·iᵀ·L·i (transformers, inductance matrix L).
    pub p_stored: f64,
    /// `p_sources − p_dissipated − p_stored` in W (0 for an exact integration). A charge
    /// redistribution of a capacitor loop inside the window (`switching` module docs,
    /// "Capacitor loops", *Energy*) adds minus its stored-energy jump over the window; its
    /// impulse loss ½·C_s·ΔV² is in neither `p_dissipated` nor the residual.
    pub residual: f64,
}

/// Result of [`circuit_losses`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CircuitLosses {
    /// Averaging window length T = t_b − t_a in s.
    pub period: f64,
    /// Device losses in the order of the specs.
    pub devices: Vec<DeviceLosses>,
    /// Energy balance of the circuit elements.
    pub power: PowerBalance,
}

impl CircuitLosses {
    /// Total device loss in W.
    pub fn total(&self) -> f64 {
        self.devices.iter().map(|d| d.losses.total()).sum()
    }
}

/// Result of [`circuit_losses_coupled`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CircuitThermalResult {
    /// Losses at the junction temperatures below.
    pub losses: CircuitLosses,
    /// Junction temperature per device in °C.
    pub t_j: Vec<f64>,
    /// Fixed-point iterations.
    pub iterations: usize,
}

/// T_j-independent waveform data of one element over the window.
#[derive(Debug, Clone, Copy, Default)]
struct Part {
    /// ∫ i dt over the on-segments (A·s).
    q: f64,
    /// ∫ i² dt over the on-segments (A²·s).
    i2t: f64,
    /// Most negative current on an on-segment in the window (A, ≤ 0).
    i_min: f64,
}

/// Hard-switched (current A, voltage V) pairs of one element: (turn-on with the kind of the freewheeling
/// device, turn-off).
type HardEvents = (Vec<(f64, f64, Option<FreewheelKind>)>, Vec<(f64, f64)>);

/// Per device: spec, switch part, switch hard events, diode part, diode hard turn-offs,
/// C_oss energies (J) of the incomplete ZVS turn-ons of the switch.
type PreparedDevice = (
    DeviceSpec,
    Part,
    HardEvents,
    Part,
    Vec<(f64, f64)>,
    Vec<f64>,
);

/// Loss data of the waveforms of a window, for any junction temperatures ([`prepare`]).
pub(super) struct Prepared {
    period: f64,
    abs_tol: f64,
    devices: Vec<PreparedDevice>,
    power: PowerBalance,
}

fn element(c: &Circuit, name: &str, diode: bool) -> Result<usize> {
    let j = c
        .elements
        .iter()
        .position(|e| e.name == name)
        .ok_or_else(|| Error::InvalidParameter(format!("device element {name} not found")))?;
    let ok = match c.elements[j].kind {
        ElementKind::Switch { .. } | ElementKind::Igbt { .. } => !diode,
        ElementKind::Diode { .. } | ElementKind::Thyristor { .. } => diode,
        _ => false,
    };
    if !ok {
        let want = if diode {
            "a diode or thyristor"
        } else {
            "a switch or IGBT"
        };
        return Err(Error::InvalidParameter(format!("{name} must be {want}")));
    }
    Ok(j)
}

/// Checks the numbers of the device `d` and returns its elements in `c`: (switch, diode).
pub(super) fn device_elements(
    c: &Circuit,
    d: &DeviceSpec,
) -> Result<(Option<usize>, Option<usize>)> {
    if let Some(v) = d.v_commutation {
        if !(v.is_finite() && v > 0.0) {
            return Err(Error::InvalidParameter(format!(
                "{}.v_commutation = {v} V must be finite and > 0",
                d.name
            )));
        }
    }
    if !(d.c_oss.is_finite() && d.c_oss >= 0.0) {
        return Err(Error::InvalidParameter(format!(
            "{}.c_oss = {} F must be finite and >= 0",
            d.name, d.c_oss
        )));
    }
    let js = d.switch.as_ref().map(|(n, _)| element(c, n, false));
    let jd = d.diode.as_ref().map(|(n, _)| element(c, n, true));
    Ok((js.transpose()?, jd.transpose()?))
}

/// Current (A) and voltage (V; `v_com` if given) of a hard-switched event of a switch, or of a diode
/// whose blocking voltage is −v_ak; `None` for a soft one (module docs, "Switching").
pub(super) fn hard_event(
    e: &SwitchingEvent,
    diode: bool,
    abs_tol: f64,
    v_com: Option<f64>,
) -> Option<(f64, f64)> {
    let v = if diode { -e.voltage } else { e.voltage };
    (e.current > abs_tol && v > abs_tol).then(|| (e.current, v_com.unwrap_or(v)))
}

/// Turn-on energies (J) of a device per [`TurnOnBasis`].
#[derive(Debug, Clone, Default)]
pub(super) struct TurnOnEnergies(Vec<(TurnOnBasis, f64)>);

impl TurnOnEnergies {
    /// Part of the switching energy below which a turn-on is not reported (dimensionless): a switch that turns
    /// on without a current still carries the leakage current of the off state.
    const NEGLIGIBLE: f64 = 1e-3;

    pub(super) fn add(&mut self, basis: Option<TurnOnBasis>, energy: f64) {
        let Some(basis) = basis else { return };
        match self.0.iter_mut().find(|(b, _)| *b == basis) {
            Some((_, e)) => *e += energy,
            None => self.0.push((basis, energy)),
        }
    }

    /// The fit of the turn-ons with a noticeable part of the switching energy `total` in J: of those that need a
    /// warning the one with the most energy, else the least certain one.
    pub(super) fn worst(&self, total: f64) -> Option<TurnOnBasis> {
        let noticeable = || (self.0.iter()).filter(|(_, e)| *e > Self::NEGLIGIBLE * total);
        let misfits = noticeable().filter(|(b, _)| turn_on_warning(*b).is_some());
        let largest = misfits.max_by(|a, b| a.1.total_cmp(&b.1));
        largest
            .or_else(|| noticeable().max_by_key(|(b, _)| *b))
            .map(|(b, _)| *b)
    }
}

/// Kind of the device that hands its current over to the switch turning on at `events[n]`: of the devices that
/// turn off with a current at the same instant, the one at the commutation node whose current has the same
/// direction there (it gave the current of that node to this switch).
///
/// Nodes joined by a small resistor (a shunt, a line) are one node: its voltage drop at the current of the event is
/// below 5 % of the blocking voltage. A node with a voltage source or a capacitor is a rail and takes any current:
/// another leg on it can turn off at this instant as well, so it does not name the partner. If no device turns off
/// at a node of the switch that is no rail, the partner is behind an impedance or a transformer, and all devices that turn off have
/// to be of one kind.
///
/// `None` if the data of the device do not say, or if they differ. If no device turns off, e.g. with a resistive
/// load, there is no recovery. `kinds` holds the kind per element of `c`.
pub(super) fn freewheel_at(
    c: &Circuit,
    events: &[SwitchingEvent],
    n: usize,
    abs_tol: f64,
    kinds: &[Option<FreewheelKind>],
) -> Option<FreewheelKind> {
    let e = &events[n];
    let first = events.partition_point(|x| x.t < e.t);
    let off: Vec<&SwitchingEvent> = (events[first..].iter())
        .take_while(|x| x.t == e.t)
        .filter(|x| !x.on && x.element != e.element && x.current.abs() > abs_tol)
        .collect();
    if off.is_empty() {
        return Some(FreewheelKind::WithoutRecovery);
    }
    // Nodes that the current of an event leaves and enters.
    let ends = |x: &SwitchingEvent| {
        let el = &c.elements[x.element];
        if x.current >= 0.0 {
            (el.a, el.b)
        } else {
            (el.b, el.a)
        }
    };
    // The nodes joined with `node`; empty for a rail.
    let joined = |node: NodeId| {
        let mut nodes = vec![node];
        let mut k = 0;
        while let Some(&at) = nodes.get(k) {
            for el in c.elements.iter().filter(|x| x.a == at || x.b == at) {
                match el.kind {
                    ElementKind::VoltageSource(_)
                    | ElementKind::Capacitor { .. }
                    | ElementKind::NonlinearCapacitor { .. } => return Vec::new(),
                    ElementKind::Resistor { r } if r * e.current.abs() < 0.05 * e.voltage.abs() => {
                        let other = if el.a == at { el.b } else { el.a };
                        if !nodes.contains(&other) {
                            nodes.push(other);
                        }
                    }
                    _ => {}
                }
            }
            k += 1;
        }
        nodes
    };
    let (from, to) = ends(e);
    let (from, to) = (joined(from), joined(to));
    let near = |x: &&&SwitchingEvent| from.contains(&ends(x).0) || to.contains(&ends(x).1);
    let partners: Vec<_> = off.iter().filter(near).copied().collect();
    let mut found = if partners.is_empty() { off } else { partners }
        .into_iter()
        .map(|x| kinds[x.element]);
    let kind = found.next()??;
    found.all(|k| k == Some(kind)).then_some(kind)
}

impl DeviceSpec {
    /// Kind of this device as freewheeling device. A body diode without a statement of its own is that of its
    /// MOSFET.
    pub(super) fn freewheel_kind(&self) -> Option<FreewheelKind> {
        let diode = self.diode.as_ref().and_then(|(_, d)| d.freewheel_kind());
        diode.or(match &self.switch {
            Some((_, SwitchModel::Mosfet(m))) => Some(m.freewheel_kind()),
            _ => None,
        })
    }
}

impl SwitchModel {
    /// Reference current (A) and voltage (V) of the switching energies.
    pub(super) fn reference_point(&self) -> (f64, f64) {
        match self {
            SwitchModel::Mosfet(m) => (m.i_ref, m.v_ref),
            SwitchModel::Igbt(g) => (g.e_scaling.i_ref, g.e_scaling.v_ref),
        }
    }

    /// On-state voltage V₀ (V) and resistance r (Ω) of the switch at `t_j` in °C: v = V₀ + r·i.
    pub(super) fn on_state(&self, t_j: f64) -> Result<(f64, f64)> {
        match self {
            SwitchModel::Mosfet(m) => {
                m.validate()?;
                Ok((0.0, m.r_ds_on_checked(t_j)?))
            }
            SwitchModel::Igbt(g) => Ok((g.v_ce0(t_j)?, g.r_ce(t_j)?)),
        }
    }

    /// Energy (J) of one hard turn-on at the current `i` in A and the voltage `v` in V, at `t_j` in °C, with a
    /// freewheeling device of the kind `freewheel` (`None`: unknown; not used for an IGBT).
    pub(super) fn turn_on_energy(
        &self,
        i: f64,
        v: f64,
        t_j: f64,
        freewheel: Option<FreewheelKind>,
    ) -> Result<f64> {
        match self {
            SwitchModel::Mosfet(m) => {
                Ok(m.turn_on_energy(t_j, freewheel)? * (i / m.i_ref) * (v / m.v_ref))
            }
            SwitchModel::Igbt(g) => g.e_on(i, v, t_j),
        }
    }

    /// Energy (J) of one hard turn-off, arguments as [`Self::turn_on_energy`].
    pub(super) fn turn_off_energy(&self, i: f64, v: f64, t_j: f64) -> Result<f64> {
        match self {
            SwitchModel::Mosfet(m) => {
                Ok(m.switching_energies(t_j)?.1 * (i / m.i_ref) * (v / m.v_ref))
            }
            SwitchModel::Igbt(g) => g.e_off(i, v, t_j),
        }
    }

    /// How E_on fits a freewheeling device of the kind `freewheel`; `None` for an IGBT.
    pub(super) fn turn_on_basis(&self, freewheel: Option<FreewheelKind>) -> Option<TurnOnBasis> {
        match self {
            SwitchModel::Mosfet(m) => Some(m.turn_on_basis(freewheel)),
            SwitchModel::Igbt(_) => None,
        }
    }

    /// An IGBT `name` whose smallest on-state current is `i_min` in A must not conduct in reverse:
    /// V_CE0·∫i would count that current as a negative loss. Its antiparallel diode must be an element
    /// of its own.
    pub(super) fn check_forward(&self, name: &str, i_min: f64, abs_tol: f64) -> Result<()> {
        if matches!(self, SwitchModel::Igbt(_)) && i_min < -abs_tol {
            return Err(Error::InvalidParameter(format!(
                "IGBT {name} conducts reverse current {i_min} A; add the antiparallel diode as a \
                 separate Diode element"
            )));
        }
        Ok(())
    }
}

pub(super) fn prepare(
    c: &Circuit,
    res: &SwitchingResult,
    window: (f64, f64),
    devices: &[DeviceSpec],
) -> Result<Prepared> {
    let (t_a, t_b) = window;
    let (first, last) = match (res.times.first(), res.times.last()) {
        (Some(f), Some(l)) => (*f, *l),
        _ => return Err(Error::InvalidParameter("empty switching result".into())),
    };
    res.require_all(c, "circuit losses")?;
    if !(t_a.is_finite() && t_b.is_finite() && first <= t_a && t_a < t_b && t_b <= last) {
        return Err(Error::InvalidParameter(format!(
            "window [{t_a}, {t_b}] s must lie in the recorded range [{first}, {last}] s"
        )));
    }
    let period = t_b - t_a;
    let part = |j: usize| {
        let i = &res.element_currents[j];
        let on = &res.on_states[j];
        let in_window = |k: usize| on[k] && res.times[k] > t_a && res.times[k - 1] < t_b;
        // A segment without duration is a switching instant: its first point is still the leakage of the
        // off state, not a current of the channel.
        let i_min = (1..i.len())
            .filter(|&k| in_window(k) && res.times[k] > res.times[k - 1])
            .map(|k| i[k].min(i[k - 1]))
            .fold(0.0, f64::min);
        Part {
            q: res.integrate_where(i, None, t_a, t_b, |k| on[k]),
            i2t: res.integrate_where(i, Some(i), t_a, t_b, |k| on[k]),
            i_min,
        }
    };
    let mut kinds = vec![None; c.elements.len()];
    for d in devices {
        let (js, jd) = device_elements(c, d)?;
        for j in [js, jd].into_iter().flatten() {
            kinds[j] = d.freewheel_kind();
        }
    }
    let events = |j: usize, diode: bool, v_com: Option<f64>| {
        let mut hard: HardEvents = (Vec::new(), Vec::new());
        let of_element = res.events.iter().enumerate();
        let of_element = of_element.filter(|(_, e)| e.element == j);
        for (n, e) in of_element.filter(|(_, e)| e.t >= t_a && e.t < t_b) {
            if let Some((i, v)) = hard_event(e, diode, res.abs_tol, v_com) {
                if e.on {
                    let kind = freewheel_at(c, &res.events, n, res.abs_tol, &kinds);
                    hard.0.push((i, v, kind));
                } else {
                    hard.1.push((i, v));
                }
            }
        }
        hard
    };
    let mut out = Vec::new();
    for d in devices {
        let (js, jd) = device_elements(c, d)?;
        let (sp, se) = match js {
            Some(j) => (part(j), events(j, false, d.v_commutation)),
            None => (Part::default(), HardEvents::default()),
        };
        let (dp, de) = match jd {
            Some(j) => (part(j), events(j, true, d.v_commutation).1),
            None => (Part::default(), Vec::new()),
        };
        let e_oss = match (js, jd) {
            (Some(js), Some(jd)) if d.c_oss > 0.0 => {
                let e = zvs_oss_energies(c, res, (t_a, t_b), js, jd, d.c_oss, d.v_commutation);
                e.into_iter().map(|(_, e)| e).collect()
            }
            _ => Vec::new(),
        };
        out.push((d.clone(), sp, se, dp, de, e_oss));
    }

    Ok(Prepared {
        period,
        abs_tol: res.abs_tol,
        devices: out,
        power: power_balance(c, res, window)?,
    })
}

/// Power balance of the circuit over the window (t_a, t_b) in s of the record `res`.
pub(super) fn power_balance(
    c: &Circuit,
    res: &SwitchingResult,
    (t_a, t_b): (f64, f64),
) -> Result<PowerBalance> {
    let period = t_b - t_a;
    let (mut p_src, mut p_diss, mut e_a, mut e_b) = (0.0, 0.0, 0.0, 0.0);
    // Points of the switching instants in the window (with its start, without its end), and at its end.
    let ts = &res.times;
    let instants = |from: f64, to: f64| {
        let first = ts.partition_point(|&t| t < from).max(1);
        let last = ts.partition_point(|&t| t < to);
        (first..last.max(first)).filter(|&k| ts[k] == ts[k - 1])
    };
    // Magnetic energy `energy(k)` at the points of the record: what is lost at the instants in the window, and
    // the values before those at its ends, where the values below are those after them.
    let mut magnetic = |energy: &dyn Fn(usize) -> f64| {
        let lost = |from: f64, to: f64| -> f64 {
            instants(from, to).map(|k| energy(k - 1) - energy(k)).sum()
        };
        p_diss += lost(t_a, t_b) / period;
        e_a += lost(t_a, t_a.next_up());
        e_b += lost(t_b, t_b.next_up());
    };
    let groups = Magnetics::new(c, &[]).groups;
    for (j, e) in c.elements.iter().enumerate() {
        if e.kind.is_inductor() {
            let i = &res.element_currents[j];
            magnetic(&|k| e.kind.stored_energy(i[k]).unwrap_or(0.0));
        }
    }
    for g in &groups {
        let currents = |k: usize| -> Vec<f64> {
            let of = |&j: &usize| res.element_currents[j][k];
            g.elements.iter().map(of).collect()
        };
        magnetic(&|k| g.energy(&currents(k)));
    }
    for (j, e) in c.elements.iter().enumerate() {
        let i = &res.element_currents[j];
        match e.kind {
            // Controlled sources and ideal amplifiers are active: their power comes from a
            // supply outside the circuit, so they count as sources in the balance.
            ElementKind::VoltageSource(_)
            | ElementKind::CurrentSource(_)
            | ElementKind::Vcvs { .. }
            | ElementKind::Vccs { .. }
            | ElementKind::OpAmp { .. } => p_src -= res.average_power(c, j, t_a, t_b)?,
            ElementKind::Resistor { .. }
            | ElementKind::Switch { .. }
            | ElementKind::Igbt { .. }
            | ElementKind::Thyristor { .. }
            | ElementKind::Diode { .. } => p_diss += res.average_power(c, j, t_a, t_b)?,
            ElementKind::Capacitor { .. } | ElementKind::NonlinearCapacitor { .. } => {
                let v = res.element_voltage(c, j);
                let at = |t: f64| e.kind.stored_energy(res.value_for_balance(&v, t));
                e_a += at(t_a).unwrap_or(0.0);
                e_b += at(t_b).unwrap_or(0.0);
            }
            ElementKind::Inductor { .. } | ElementKind::SaturableInductor { .. } => {
                let at = |t: f64| e.kind.stored_energy(res.value_for_balance(i, t));
                e_a += at(t_a).unwrap_or(0.0);
                e_b += at(t_b).unwrap_or(0.0);
            }
            // Copper loss R·∫i²dt/T; the magnetic energy is added per transformer below.
            ElementKind::Transformer { r, .. } | ElementKind::Winding { r, .. } => {
                p_diss += r * res.integrate(i, Some(i), t_a, t_b) / period;
            }
        }
    }
    // Magnetic energy ½·iᵀ·L·i of every transformer (module `transformer`).
    for g in &groups {
        let at = |t: f64| -> Vec<f64> {
            g.elements
                .iter()
                .map(|&j| res.value_for_balance(&res.element_currents[j], t))
                .collect()
        };
        e_a += g.energy(&at(t_a));
        e_b += g.energy(&at(t_b));
    }
    let p_stored = (e_b - e_a) / period;
    let residual = p_src - p_diss - p_stored;
    if ![p_src, p_diss, p_stored, residual]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(Error::NonFinite("power balance".into()));
    }
    Ok(PowerBalance {
        p_sources: p_src,
        p_dissipated: p_diss,
        p_stored,
        residual,
    })
}

/// Times (s) and C_oss energies (J) of the zero-voltage turn-ons of switch element `js` in the window whose
/// antiparallel diode `jd` conducted before (module docs, "Output capacitance at a ZVS
/// turn-on"): E = c_oss·V_r², V_r = max(0, V − Q_d/(2·c_oss)), V = `v_com` or the largest
/// blocking voltage of the diode in the window. Turn-ons with V_r = 0 give no entry.
pub(super) fn zvs_oss_energies(
    c: &Circuit,
    res: &SwitchingResult,
    (t_a, t_b): (f64, f64),
    js: usize,
    jd: usize,
    c_oss: f64,
    v_com: Option<f64>,
) -> Vec<(f64, f64)> {
    let tol = res.abs_tol;
    let i_d = &res.element_currents[jd];
    let on_d = &res.on_states[jd];
    let q = |a: f64, b: f64| {
        if b > a {
            res.integrate_where(i_d, None, a, b, |k| on_d[k])
        } else {
            0.0
        }
    };
    let diode_on: Vec<_> = res
        .events
        .iter()
        .filter(|e| e.element == jd && e.on)
        .collect();
    // Blocking voltage of the diode: the largest −v_ak in the window (the leg voltage).
    let v = v_com.unwrap_or_else(|| {
        let (a, b) = (res.voltage(c.elements[jd].a), res.voltage(c.elements[jd].b));
        (0..res.times.len())
            .filter(|&k| res.times[k] >= t_a && res.times[k] <= t_b)
            .map(|k| b[k] - a[k])
            .fold(0.0, f64::max)
    });
    let mut out = Vec::new();
    for e in res.events.iter().filter(|e| e.element == js && e.on) {
        // A zero-voltage turn-on (not a hard event of `events` above) into the conducting
        // diode: the diode is on on the segment that ends at the event.
        if !(e.t >= t_a && e.t < t_b) || e.voltage > tol {
            continue;
        }
        let k = res.times.partition_point(|&s| s < e.t);
        if k == 0 || !on_d[k] {
            continue;
        }
        let q_d = match diode_on.iter().rev().find(|d| d.t <= e.t) {
            Some(d) => q(d.t, e.t),
            // Conducting since the start of the record: the charge since the window start
            // plus, periodically, that after the last diode turn-on of the window.
            None => {
                q(t_a, e.t)
                    + diode_on
                        .iter()
                        .rev()
                        .find(|d| d.t > e.t && d.t <= t_b)
                        .map_or(0.0, |d| q(d.t, t_b))
            }
        };
        let v_r = (v - q_d / (2.0 * c_oss)).max(0.0);
        if v_r > 0.0 {
            out.push((e.t, c_oss * v_r * v_r));
        }
    }
    out
}

impl Prepared {
    pub(super) fn evaluate(&self, t_j: &[f64]) -> Result<CircuitLosses> {
        Ok(self.evaluate_elements(t_j)?.0)
    }

    /// Device losses plus their split per circuit element (switch element, then diode
    /// element of each device, in device order).
    fn evaluate_elements(&self, t_j: &[f64]) -> Result<(CircuitLosses, Vec<ElementLosses>)> {
        if t_j.len() != self.devices.len() {
            return Err(Error::InvalidParameter(format!(
                "t_j needs {} junction temperatures (°C)",
                self.devices.len()
            )));
        }
        let tp = self.period;
        let mut devices = Vec::new();
        let mut elements = Vec::new();
        for ((spec, sp, se, dp, de, e_oss), &t) in self.devices.iter().zip(t_j) {
            let mut l = Losses::default();
            let mut turn_on = None;
            if let Some((n, model)) = &spec.switch {
                model.check_forward(n, sp.i_min, self.abs_tol)?;
                let (v_0, r) = model.on_state(t)?;
                let conduction = (v_0 * sp.q + r * sp.i2t) / tp;
                let mut e = 0.0;
                let mut on = TurnOnEnergies::default();
                for &(i, v, kind) in &se.0 {
                    let e_on = model.turn_on_energy(i, v, t, kind)?;
                    on.add(model.turn_on_basis(kind), e_on);
                    e += e_on;
                }
                for &(i, v) in &se.1 {
                    e += model.turn_off_energy(i, v, t)?;
                }
                turn_on = on.worst(e);
                // Capacitive turn-on after an incomplete ZVS transition (C_oss).
                let switching = (e + e_oss.iter().sum::<f64>()) / tp;
                l.conduction += conduction;
                l.switching += switching;
                elements.push(ElementLosses {
                    element: n.clone(),
                    device: spec.name.clone(),
                    conduction,
                    switching,
                    reverse_recovery: 0.0,
                });
            }
            if let Some((n, dm)) = &spec.diode {
                let conduction = (dm.v_f0(t)? * dp.q + dm.r_f(t)? * dp.i2t) / tp;
                let mut e = 0.0;
                for (i, v) in de {
                    e += dm.e_rec(*i, *v, t)?;
                }
                let reverse_recovery = e / tp;
                l.conduction += conduction;
                l.switching += reverse_recovery;
                elements.push(ElementLosses {
                    element: n.clone(),
                    device: spec.name.clone(),
                    conduction,
                    switching: 0.0,
                    reverse_recovery,
                });
            }
            if !(l.conduction.is_finite() && l.switching.is_finite()) {
                return Err(Error::NonFinite(format!("losses of {}", spec.name)));
            }
            devices.push(DeviceLosses {
                name: spec.name.clone(),
                losses: l,
                turn_on,
            });
        }
        let losses = CircuitLosses {
            period: tp,
            devices,
            power: self.power,
        };
        Ok((losses, elements))
    }
}

/// Loss split of one circuit element of a [`DeviceSpec`] (its switch or its diode element),
/// period averages in W, from the same device models as [`DeviceLosses`]. For each device the
/// element values sum to its [`DeviceLosses::losses`]: conduction to `losses.conduction`,
/// switching + reverse recovery to `losses.switching`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElementLosses {
    /// Circuit element name (switch, IGBT or diode element).
    pub element: String,
    /// Name of the device the element belongs to ([`DeviceSpec::name`]).
    pub device: String,
    /// Conduction loss in W: R_DS(on)·∫i²dt/T (MOSFET), (V_CE0·∫i dt + r_CE·∫i² dt)/T (IGBT),
    /// (V_F0·∫i dt + r_F·∫i² dt)/T (diode), over the on-segments.
    pub conduction: f64,
    /// Switching loss (E_on + E_off)·(events per window)/T in W; 0 for a diode element.
    pub switching: f64,
    /// Reverse-recovery loss ΣE_rec/T in W; 0 for a switch element.
    pub reverse_recovery: f64,
}

impl ElementLosses {
    /// Sum of conduction, switching and reverse-recovery loss in W.
    pub fn total(&self) -> f64 {
        self.conduction + self.switching + self.reverse_recovery
    }
}

/// Per-element split of [`circuit_losses`]: one [`ElementLosses`] per switch and diode element
/// named in `devices` (device order, switch before diode), with the same arguments, ranges and
/// errors as [`circuit_losses`]. The values sum to [`CircuitLosses::total`].
pub fn circuit_element_losses(
    c: &Circuit,
    res: &SwitchingResult,
    window: (f64, f64),
    devices: &[DeviceSpec],
    t_j: &[f64],
) -> Result<Vec<ElementLosses>> {
    Ok(prepare(c, res, window, devices)?.evaluate_elements(t_j)?.1)
}

/// [`circuit_losses`] and [`circuit_element_losses`] from one waveform preparation.
pub(crate) fn circuit_losses_with_elements(
    c: &Circuit,
    res: &SwitchingResult,
    window: (f64, f64),
    devices: &[DeviceSpec],
    t_j: &[f64],
) -> Result<(CircuitLosses, Vec<ElementLosses>)> {
    prepare(c, res, window, devices)?.evaluate_elements(t_j)
}

/// Device losses (W) over the window `(t_a, t_b)` (s) of a switching transient `res` of `c`
/// at junction temperatures `t_j` (°C, one per device); see the module docs. Use one period
/// in periodic steady state for period averages.
///
/// Errors: [`Error::InvalidParameter`] for a window outside the recorded range, an unknown or
/// wrong-kind element name, a `t_j` of the wrong length or invalid device parameters;
/// [`Error::NonFinite`] for an overflow.
pub fn circuit_losses(
    c: &Circuit,
    res: &SwitchingResult,
    window: (f64, f64),
    devices: &[DeviceSpec],
    t_j: &[f64],
) -> Result<CircuitLosses> {
    prepare(c, res, window, devices)?.evaluate(t_j)
}

/// [`circuit_losses`] with the junction temperatures from the electro-thermal fixed point
/// T_j = T_a + Z·P(T_j) of [`solve_network_coupled`] (same damping, runaway detection and
/// errors as the mode-1 coupled calculations). Device k heats node `device_nodes[k]` of
/// `network`; `t_ambient` in °C. The waveforms are not re-simulated: the circuit's switch
/// resistances fix them, only the device models depend on T_j.
#[allow(clippy::too_many_arguments)]
pub fn circuit_losses_coupled(
    c: &Circuit,
    res: &SwitchingResult,
    window: (f64, f64),
    devices: &[DeviceSpec],
    network: &ThermalNetwork,
    device_nodes: &[usize],
    t_ambient: f64,
    options: &FixedPointOptions,
) -> Result<CircuitThermalResult> {
    let prep = prepare(c, res, window, devices)?;
    let r = solve_network_coupled(
        network,
        device_nodes,
        |t| {
            Ok(prep
                .evaluate(t)?
                .devices
                .iter()
                .map(|d| d.losses.total())
                .collect())
        },
        t_ambient,
        options,
    )?;
    Ok(CircuitThermalResult {
        losses: prep.evaluate(&r.t_j)?,
        t_j: r.t_j,
        iterations: r.iterations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two partners of different kinds: the misfit with most of the energy counts, not the one named last in the enum.
    #[test]
    fn the_largest_misfit_is_reported() {
        use TurnOnBasis::*;
        let worst = |energies: &[(TurnOnBasis, f64)]| {
            let mut on = TurnOnEnergies::default();
            for (b, e) in energies {
                on.add(Some(*b), *e);
            }
            on.worst(1.0)
        };
        assert_eq!(worst(&[(TooHigh, 0.01), (TooLow, 0.9)]), Some(TooLow));
        assert_eq!(
            worst(&[(IncludesRecovery, 0.9), (TooHigh, 0.01)]),
            Some(TooHigh)
        );
        assert_eq!(
            worst(&[(NoRecovery, 0.9), (NotStated, 0.1)]),
            Some(NotStated)
        );
        assert_eq!(
            worst(&[(NoRecovery, 0.9), (TooHigh, 1e-4)]),
            Some(NoRecovery)
        );
        assert_eq!(worst(&[(TooHigh, 1e-4)]), None);
    }

    #[test]
    fn power_balance_rejects_non_finite_reactive_waveform() {
        use crate::circuit::{SwitchingOptions, Waveform};
        let mut c = Circuit::new();
        let a = c.add_node("a");
        c.voltage_source("V", a, NodeId::GROUND, Waveform::Dc { value: 10.0 })
            .capacitor("C", a, NodeId::GROUND, 1e-6, 10.0);
        let opts = SwitchingOptions::new(1e-5, 1e-6);
        let mut res = c.switching_transient(&opts, None).unwrap();
        // Inject NaN into the capacitor node voltage and verify power_balance fails cleanly.
        res.node_voltages[0][0] = f64::NAN;
        assert!(matches!(
            power_balance(&c, &res, (0.0, 1e-5)),
            Err(Error::NonFinite(_))
        ));
    }
}
