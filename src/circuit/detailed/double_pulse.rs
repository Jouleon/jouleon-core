//! Double-pulse test of a half bridge with the detailed device models.

use serde::{Deserialize, Serialize};

use super::{
    bad, DetailedCircuit, DetailedOptions, DetailedResult, DeviceStart, DeviceTrace, DiodeModel,
    GateDrive, GateSignal, MosfetModel, Package,
};
use crate::circuit::{Circuit, Control, NodeId, Waveform};
use crate::losses::SwitchingEnergyTable;
use crate::{Error, Result};

/// End of E_on: v_ds has fallen to this fraction of the bus voltage above its on-state value
/// (dimensionless).
pub const VOLTAGE_LIMIT: f64 = 0.02;
/// End of E_off: i_d has fallen to this fraction of the load current (dimensionless).
pub const CURRENT_LIMIT: f64 = 0.02;
/// Time before the gate command, as a fraction of the window (dimensionless).
const LEAD_FRACTION: f64 = 0.05;
/// Largest channel current of a blocking device as a fraction of the load current
/// (dimensionless).
const LEAKAGE_LIMIT: f64 = 1e-3;

/// How often [`DoublePulse::run_to_end`] doubles the window for an edge that does not finish (count).
const MAX_WINDOW_DOUBLINGS: usize = 12;

/// Length of a reverse recovery in time constants of its decay (dimensionless): e⁻⁸ = 0.03 % of
/// the charge are left.
const RECOVERY_LENGTH: f64 = 8.0;

/// Result of the edges of a window, or what does not happen in it.
type Edges = std::result::Result<DoublePulseResult, &'static str>;

/// Device that carries the load current while the tested device is off.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Freewheel {
    /// A MOSFET held off by its driver (synchronous half bridge during the dead time).
    Mosfet {
        /// Device model.
        model: Box<MosfetModel>,
        /// Package inductances.
        package: Package,
        /// Gate drive; the gate stays at `v_off` behind `r_g_off`.
        drive: GateDrive,
    },
    /// A diode.
    Diode(DiodeModel),
}

/// Double-pulse test: a half bridge on a stiff bus with the tested device (`dut`) at the low
/// side, the freewheeling device at the high side and an inductive load from the bus to the
/// switching node. This is also the commutation of a boost converter (tested device = low-side
/// switch) and, mirrored, of a buck converter.
///
/// The load inductor of a real test is large, so its current is constant during an edge: it is
/// a current source here. The turn-off at the end of the first pulse and the turn-on at the
/// start of the second then happen at exactly `i_load`, and each edge is a run of its own that
/// starts from the static state before it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoublePulse {
    /// Bus voltage in V (> 0).
    pub v_bus: f64,
    /// Load current in A (> 0).
    pub i_load: f64,
    /// Junction temperature of both devices in °C.
    pub t_j: f64,
    /// Tested device.
    pub dut: MosfetModel,
    /// Package of the tested device.
    pub package: Package,
    /// Gate drive of the tested device.
    pub drive: GateDrive,
    /// Freewheeling device.
    pub freewheel: Freewheel,
    /// Stray inductance of the commutation loop without the packages in H (> 0).
    pub l_loop: f64,
    /// Resistance of the commutation loop in Ω (≥ 0), damps the ringing.
    pub r_loop: f64,
    /// Parallel capacitance of the load inductor in F (≥ 0).
    pub c_load: f64,
    /// Simulated time after the gate command per edge in s (> 0).
    pub t_window: f64,
    /// Relative tolerance of the solver ([`DetailedOptions::rel_tol`], > 0), e.g. 1e-4. Below
    /// 1e-4 the absolute tolerances shrink with it.
    pub rel_tol: f64,
}

/// Figures of one edge of the tested device. Times are relative to the gate command.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EdgeFigures {
    /// Start of the energy integral in s: v_gs has made 10 % of its swing.
    pub t_start: f64,
    /// End of the energy integral in s ([`VOLTAGE_LIMIT`], [`CURRENT_LIMIT`]).
    pub t_end: f64,
    /// ∫ v_ds·i_d dt between these times in J: E_on or E_off as a double-pulse test measures it
    /// ([`DeviceTrace::e_terminal`]), but with the voltage at the chip. A probe at the package
    /// terminals adds ½·(L_D + L_S)·I² at turn-on and loses it at turn-off.
    pub energy: f64,
    /// Heat in the chip between these times in J ([`DeviceTrace::e_heat`]). At turn-on it is
    /// larger than `energy` by the energy stored in the output capacitance, at turn-off
    /// smaller.
    pub heat: f64,
    /// Loss of the edge in J that is neither in `heat` nor in [`DoublePulseResult::e_rec`]: the
    /// ringing after `t_end`, in the tested device and in the loop resistance, and at the
    /// turn-on the heat of the loop resistance before it. It can be slightly negative.
    ///
    /// The ringing follows from the state at `t_end`, so it depends neither on the damping nor on
    /// the length of the window. What becomes heat after `t_end` beyond the settled state is
    ///
    /// ½·L·(i_d − I)² + U·(Q_oss(V) − Q_oss(v)) − (E_oss(V) − E_oss(v)) + U·Q
    ///
    /// taken at `t_end`; at the turn-off, if the freewheeling device does not conduct yet, at the
    /// time at which it does. The load current charges the switching node until then without a
    /// loss, and what becomes heat meanwhile is added. The static loss of the freewheeling device
    /// counts from then on. (If the window ends before, the formula is taken at `t_end` and too
    /// large: use [`DoublePulse::run_to_end`].) With the inductance L of the loop and both packages, the final current I (load current or
    /// 0), the voltage v of the device that blocks after the edge, V when it has settled, and the
    /// charge Q that still flows through the diode and the channel of that device (recovery,
    /// parasitic turn-on). The bus and the load deliver U·ΔQ_oss and U·Q beyond the static power:
    /// U is the bus voltage, at the turn-on plus the on-state voltage, at the turn-off less the
    /// drop of the load current at the loop resistance. A parallel capacitance of the load
    /// adds ½·C·Δv² with the distance Δv of the switching node from its final voltage, less what
    /// the load current puts into it; L·(i_d − I)² is then a sum over both branches, because their
    /// currents differ by that of the capacitance. At the
    /// turn-on the heat of the freewheeling device is subtracted, because `e_rec` has it.
    ///
    /// Approximations: Q_oss at V_GS = 0, a constant voltage of the freewheeling device during the
    /// ringing (with a capacitance C at the node the turn-off is up to about ½·C·V_F0² too large).
    /// The heat of the loop resistance and the freewheeling device while the current of the
    /// turn-off falls, before `t_end`, is not counted: below 1 % of the loss of both edges. Against the integrated heat
    /// (ngspice, `tests/ngspice/double_pulse.py`) that is about a percent of the loss of both edges;
    /// with less damping, 10 mΩ in the loop, and a gate resistance of 1 Ω or less up to 13 %.
    ///
    /// With a fast device the voltage falls across L before the current has risen: `energy` is
    /// then small and most of the loss is here.
    pub loop_loss: f64,
    /// Mean slope |dv_ds/dt| in V/s between 10 % and 90 % of the way from the on-state voltage to
    /// the bus voltage. At turn-on this contains the inductive drop while the current rises.
    pub dv_dt: f64,
    /// Mean slope |di_d/dt| between 10 % and 90 % of the load current in A/s. At the turn-off
    /// from the last time at 90 % to the first at 10 %, also when the current falls before the
    /// voltage rises (a large capacitance at the switching node). At a small current the ringing
    /// can be larger than the load current; the slope is then that of the ringing.
    pub di_dt: f64,
    /// Largest v_ds of the tested device in V.
    pub v_ds_peak: f64,
    /// Largest i_d of the tested device in A.
    pub i_d_peak: f64,
}

/// Result of [`DoublePulse::run`]. The tested device is called `dut` in the waveforms, the
/// freewheeling one `freewheel`; t = 0 is the gate command.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoublePulseResult {
    /// Waveforms of the turn-on.
    pub turn_on: DetailedResult,
    /// Waveforms of the turn-off.
    pub turn_off: DetailedResult,
    /// Figures of the turn-on.
    pub on: EdgeFigures,
    /// Figures of the turn-off.
    pub off: EdgeFigures,
    /// Heat in the freewheeling device in J from the zero crossing of its current at the
    /// turn-on of the tested device to the end of the window: the reverse recovery, and the loss
    /// of a parasitic turn-on if there is one ([`Self::freewheel_v_gs_peak`]). The E_rr of a
    /// datasheet is a terminal energy and contains the energy stored in the output capacitance
    /// too; here that is part of E_on.
    pub e_rec: f64,
    /// Largest voltage of the freewheeling device at the turn-on in V.
    pub freewheel_v_peak: f64,
    /// Largest gate voltage of the freewheeling MOSFET at the turn-on in V (`None` for a
    /// diode). Above its threshold the bridge has a parasitic turn-on; with
    /// [`MosfetModel::dibl`] that is the threshold at the bus voltage.
    pub freewheel_v_gs_peak: Option<f64>,
}

impl DoublePulseResult {
    /// Loss of a period with hard switching in J: heat and [`EdgeFigures::loop_loss`] of both
    /// edges and [`Self::e_rec`].
    ///
    /// It is not the sum of the energies and `loop_loss`: [`EdgeFigures::energy`] of the turn-off
    /// contains what the overshoot stores in the output capacitance at the end of the edge, and
    /// `loop_loss` counts it again. At a low voltage the difference is above 20 %.
    ///
    /// The conduction loss and the loss of the gate drive are not in it. Accuracy: see
    /// [`EdgeFigures::loop_loss`].
    pub fn loss(&self) -> f64 {
        let edge = |f: &EdgeFigures| f.heat + f.loop_loss;
        edge(&self.on) + edge(&self.off) + self.e_rec
    }
}

/// Switching energies on a grid, result of [`DoublePulse::tables`].
///
/// **Hard switching**: the loss per period is `e_on` + `e_off` + `e_rec` + `e_loop`. `e_on` and
/// `e_off` belong together: the energy E_oss of the output capacitance is stored at the turn-off,
/// where `e_off` counts it, and becomes heat at the next turn-on, where `e_on` lacks it. A
/// datasheet gives E_on and E_off without the ringing: compare these with `e_on` and `e_off`.
///
/// **Zero-voltage switching**: the circuit takes E_oss back before the turn-on. Use
/// `e_off_heat` alone; `e_off` is far too large (e.g. at small currents, where nearly all of it
/// is E_oss). Do not add a separate C_oss loss ([`crate::circuit::losses::DeviceSpec::c_oss`]) to `e_off`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwitchingTables {
    /// Turn-on energy of the tested device in J ([`EdgeFigures::energy`]). At a low bus voltage and
    /// a small current the terminals of the device return more energy from its output
    /// capacitance than they take: E_on < 0. The table then has 0 J, and `e_off` the sum of
    /// both edges.
    pub e_on: SwitchingEnergyTable,
    /// Turn-off energy of the tested device in J ([`EdgeFigures::energy`], see also `e_on` and
    /// `e_loop`). It contains the energy E_oss that goes into the output capacitance.
    pub e_off: SwitchingEnergyTable,
    /// Heat of the turn-off in J without E_oss, with the ringing after it
    /// ([`EdgeFigures::heat`] + [`EdgeFigures::loop_loss`]): the turn-off loss of a bridge with
    /// zero-voltage switching.
    pub e_off_heat: SwitchingEnergyTable,
    /// Recovery energy of the freewheeling device in J.
    pub e_rec: SwitchingEnergyTable,
    /// Rest of the loss of both edges in J, mostly the ringing after the turn-on
    /// ([`EdgeFigures::loop_loss`]). The bus takes back what the overshoot at the end of the
    /// turn-off stores above E_oss(v_bus) in the tested device; where this makes the rest
    /// negative, the table has 0 J and `e_off` is smaller by it.
    pub e_loop: SwitchingEnergyTable,
}

/// First time at or after `t_from` at which `y` crosses `level` in the direction `rising`
/// (or is already beyond it), linear between the points.
fn crossing(t: &[f64], y: &[f64], t_from: f64, level: f64, rising: bool) -> Option<f64> {
    let beyond = |v: f64| if rising { v >= level } else { v <= level };
    let k = (0..t.len()).find(|&k| t[k] >= t_from && beyond(y[k]))?;
    if k == 0 || beyond(y[k - 1]) {
        return Some(t[k]);
    }
    let f = (level - y[k - 1]) / (y[k] - y[k - 1]);
    Some((t[k - 1] + f * (t[k] - t[k - 1])).max(t_from))
}

/// Time in s at or after `t_end` of the turn-off `r` at which the freewheeling device has no
/// blocking voltage left; `None` if the window ends before.
fn node_arrives(r: &DetailedResult, t_end: f64) -> Option<f64> {
    crossing(&r.times, &r.devices[1].v_ds, t_end, 0.0, false)
}

fn maximum(y: &[f64]) -> f64 {
    y.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

impl DoublePulse {
    /// Checks the ranges documented on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        let pos = [
            ("v_bus (V)", self.v_bus),
            ("i_load (A)", self.i_load),
            ("l_loop (H)", self.l_loop),
            ("t_window (s)", self.t_window),
            ("rel_tol", self.rel_tol),
        ];
        for (n, v) in pos {
            if !(v.is_finite() && v > 0.0) {
                return Err(bad(format!("double pulse: {n} must be finite and > 0")));
            }
        }
        for (n, v) in [("r_loop (Ω)", self.r_loop), ("c_load (F)", self.c_load)] {
            if !(v.is_finite() && v >= 0.0) {
                return Err(bad(format!("double pulse: {n} must be finite and >= 0")));
            }
        }
        Ok(())
    }

    /// The circuit before the edge to the state `on` of the tested device, commanded at t = 0.
    fn circuit(&self, on: bool) -> Result<DetailedCircuit> {
        let i = self.i_load;
        // Before the turn-on the freewheeling device carries the load current.
        let i_hs = if on { -i } else { 0.0 };
        let i_ls = i + i_hs;
        let mut c = Circuit::new();
        let bus = c.add_node("bus");
        let sw = c.add_node("sw");
        let p = c.add_node("p");
        let v_p = self.v_bus - self.r_loop * i_hs;
        c.voltage_source(
            "V_bus",
            bus,
            NodeId::GROUND,
            Waveform::Dc { value: self.v_bus },
        );
        c.current_source("I_load", bus, sw, Waveform::Dc { value: i });
        if self.r_loop > 0.0 {
            let m = c.add_node("loop");
            c.resistor("R_loop", bus, m, self.r_loop);
            c.inductor("L_loop", m, p, self.l_loop, i_hs);
        } else {
            c.inductor("L_loop", bus, p, self.l_loop, i_hs);
        }
        // Static voltages before the edge.
        let (v_hs, i_body, v_ls) = if on {
            let (v, i_body) = self.freewheel_state()?;
            (v, i_body, v_p - v)
        } else {
            let (v, _) = self.dut.static_v_ds(i, self.drive.v_on, self.t_j)?;
            (v_p - v, 0.0, v)
        };
        if self.c_load > 0.0 {
            c.capacitor("C_load", bus, sw, self.c_load, self.v_bus - v_ls);
        }
        let mut dc = DetailedCircuit::new(c);
        dc.mosfet(
            "dut",
            sw,
            NodeId::GROUND,
            &self.dut,
            &self.package,
            &self.drive,
            &GateSignal {
                start_on: !on,
                edges: vec![(0.0, on)],
            },
            self.t_j,
            DeviceStart {
                v_ds: v_ls,
                i_d: i_ls,
                i_body: 0.0,
            },
        )?;
        let start = DeviceStart {
            v_ds: v_hs,
            i_d: i_hs,
            i_body,
        };
        match &self.freewheel {
            Freewheel::Mosfet {
                model,
                package,
                drive,
            } => dc.mosfet(
                "freewheel",
                p,
                sw,
                model,
                package,
                drive,
                &GateSignal::constant(false),
                self.t_j,
                start,
            )?,
            Freewheel::Diode(d) => dc.diode("freewheel", sw, p, d, self.t_j, start)?,
        }
        Ok(dc)
    }

    fn options(&self) -> DetailedOptions {
        let o = DetailedOptions::new(-LEAD_FRACTION * self.t_window, self.t_window);
        // The absolute tolerances follow a tighter relative one; else they take over.
        let f = (self.rel_tol / o.rel_tol).min(1.0);
        DetailedOptions {
            rel_tol: self.rel_tol,
            abs_tol_v: f * o.abs_tol_v,
            abs_tol_i: f * o.abs_tol_i,
            ..o
        }
    }

    /// Static voltage (V, negative) of the freewheeling device that carries the load current, and
    /// the current of its diode (A).
    fn freewheel_state(&self) -> Result<(f64, f64)> {
        let i = self.i_load;
        match &self.freewheel {
            Freewheel::Mosfet { model, drive, .. } => model.static_v_ds(-i, drive.v_off, self.t_j),
            Freewheel::Diode(d) => Ok((-d.static_voltage(i, self.t_j)?, i)),
        }
    }

    /// [`EdgeFigures::loop_loss`] of the edge `r` that ends at `t_end` (s); `t_rec` is the start
    /// of [`DoublePulseResult::e_rec`] (s).
    fn loop_loss(
        &self,
        r: &DetailedResult,
        on: bool,
        v_on: f64,
        t_end: f64,
        t_rec: f64,
    ) -> Result<f64> {
        let (dut, hs) = (&r.devices[0], &r.devices[1]);
        // Inductances of the branches of the tested and of the freewheeling device.
        let l_dut = self.package.l_d + self.package.l_s;
        let l_hs = self.l_loop
            + match &self.freewheel {
                Freewheel::Mosfet { package, .. } => package.l_d + package.l_s,
                Freewheel::Diode(_) => 0.0,
            };
        let i_loop = r.current("L_loop").unwrap_or_default();
        let in_resistor = |a: f64, b: f64| {
            r.integral(a, b, |k| i_loop.get(k).map_or(0.0, |i| self.r_loop * i * i))
        };
        // From here on both devices have their final state.
        let t0 = match on {
            true => t_end,
            false => node_arrives(r, t_end).unwrap_or(t_end),
        };
        // The device that blocks after the edge: its voltage now and in the end, and the final
        // voltage of the switching node, at which the load capacitance sits. The loop carries
        // the load current after the turn-off and nothing after the turn-on.
        //
        // u: the sources deliver v_bus·i_d + I·(v_sw − v_bus). Less the static power that is, with
        // the charge ΔQ that flows into the blocking device and the terms of the inductances
        // moved to ½·L·(i − i_end)²: (v_bus + v_on)·ΔQ or (v_bus − r_loop·I)·ΔQ.
        //
        // The load capacitance (bus to node) takes the current that the two branches do not
        // share. With the distance dv of the node from sw_end that gives ½·C·dv² − C·dv·v_c:
        // v_c = 2·v_on at the turn-on, (sw_end − v_bus) + r_loop·I at the turn-off.
        let (blocks, i_end, v_end, sw_end, u, v_c) = if on {
            let v = self.v_bus - v_on;
            (
                hs,
                (self.i_load, 0.0),
                v,
                v_on,
                self.v_bus + v_on,
                2.0 * v_on,
            )
        } else {
            let drop = self.r_loop * self.i_load;
            let v = self.v_bus + drop - self.freewheel_state()?.0;
            let v_c = v - self.v_bus + drop;
            (dut, (0.0, -self.i_load), v, v, self.v_bus - drop, v_c)
        };
        let v = r.value_at(&blocks.v_ds, t0);
        let stored = |v: f64| -> Result<(f64, f64)> {
            match (&self.freewheel, on) {
                (_, false) => Ok((self.dut.q_oss(v)?, self.dut.e_oss(v)?)),
                (Freewheel::Mosfet { model, .. }, true) => Ok((model.q_oss(v)?, model.e_oss(v)?)),
                (Freewheel::Diode(d), true) => match &d.c_j {
                    Some(c) => Ok((c.charge(v)?, c.energy(v)?)),
                    None => Ok((0.0, 0.0)),
                },
            }
        };
        let ((q0, e0), (q1, e1)) = (stored(v)?, stored(v_end)?);
        let di_dut = r.value_at(&dut.i_d, t0) - i_end.0;
        let di_hs = r.value_at(&hs.i_d, t0) - i_end.1;
        let dv = sw_end - r.voltage("sw").map_or(sw_end, |v| r.value_at(v, t0));
        let q = r.integral(t0, f64::INFINITY, |k| {
            blocks.i_channel[k] - blocks.i_body[k]
        });
        let ringing = 0.5 * (l_dut * di_dut * di_dut + l_hs * di_hs * di_hs) + u * (q1 - q0 + q)
            - (e1 - e0)
            + self.c_load * dv * (0.5 * dv - v_c);
        if !on {
            let heat = |d: &DeviceTrace| r.value_at(&d.e_heat, t0) - r.value_at(&d.e_heat, t_end);
            return Ok(ringing + heat(dut) + heat(hs) + in_resistor(t_end, t0));
        }
        let in_e_rec =
            r.value_at(&hs.e_heat, f64::INFINITY) - r.value_at(&hs.e_heat, t_end.max(t_rec));
        Ok(ringing - in_e_rec + in_resistor(t_rec, t_end))
    }

    /// Both channels block the bus voltage with the gate at `v_off`: the runs start from a state
    /// without leakage.
    ///
    /// Error ([`Error::InvalidParameter`]): a channel carries more than [`LEAKAGE_LIMIT`].
    fn check_blocking(&self) -> Result<()> {
        let mut devices = vec![("tested", &self.dut, &self.drive)];
        if let Freewheel::Mosfet { model, drive, .. } = &self.freewheel {
            devices.push(("freewheeling", model, drive));
        }
        for (name, m, g) in devices {
            let i = m.channel_current(g.v_off, self.v_bus, self.t_j)?;
            if i > LEAKAGE_LIMIT * self.i_load {
                return Err(bad(format!(
                    "double pulse: the {name} device does not block v_bus = {} V at v_off = {} V: \
                     its channel carries {i} A (threshold voltage at this v_ds too low)",
                    self.v_bus, g.v_off
                )));
            }
        }
        Ok(())
    }

    /// Static on-state voltage of the tested device in V.
    ///
    /// Error ([`Error::InvalidParameter`]): the device saturates at `i_load`, or its on-state
    /// voltage is not below the bus voltage.
    fn v_on_state(&self) -> Result<f64> {
        let (i, v_g) = (self.i_load, self.drive.v_on);
        let (v, _) = self.dut.static_v_ds(i, v_g, self.t_j)?;
        if v >= self.dut.v_ds_sat(v_g, self.t_j)? || v >= self.v_bus {
            return Err(bad(format!(
                "double pulse: the tested device cannot carry i_load = {i} A in the on state at \
                 v_gs = {v_g} V: v_ds = {v} V is beyond its saturation voltage or the bus voltage"
            )));
        }
        Ok(v)
    }

    /// Evaluates one edge; `Err(what)` names the level that the run does not reach.
    fn figures(
        &self,
        r: &DetailedResult,
        on: bool,
        v_on: f64,
    ) -> std::result::Result<EdgeFigures, &'static str> {
        let d = &r.devices[0];
        let t = &r.times;
        let find = |y: &[f64], from: f64, level: f64, rising: bool, what: &'static str| {
            crossing(t, y, from, level, rising).ok_or(what)
        };
        let (g, vb, i) = (&self.drive, self.v_bus, self.i_load);
        let swing = g.v_on - g.v_off;
        let (low, high) = (v_on + 0.1 * (vb - v_on), v_on + 0.9 * (vb - v_on));
        let (t_start, t_end, dv, di);
        if on {
            t_start = find(&d.v_gs, 0.0, g.v_off + 0.1 * swing, true, "10 % of V_GS")?;
            let i10 = find(&d.i_d, 0.0, 0.1 * i, true, "10 % of the load current")?;
            let i90 = find(&d.i_d, i10, 0.9 * i, true, "90 % of the load current")?;
            di = i90 - i10;
            let v90 = find(&d.v_ds, 0.0, high, false, "90 % of the voltage swing")?;
            dv = find(&d.v_ds, v90, low, false, "10 % of the voltage swing")? - v90;
            // At a low bus voltage L·di/dt takes the voltage away before the current is there.
            let v_end = v_on + VOLTAGE_LIMIT * vb;
            t_end = find(
                &d.v_ds,
                t_start.max(i90),
                v_end,
                false,
                "the on-state voltage",
            )?;
        } else {
            t_start = find(&d.v_gs, 0.0, g.v_off + 0.9 * swing, false, "90 % of V_GS")?;
            let v10 = find(&d.v_ds, 0.0, low, true, "10 % of the voltage swing")?;
            let v90 = find(&d.v_ds, v10, high, true, "90 % of the voltage swing")?;
            dv = v90 - v10;
            let i10 = find(&d.i_d, t_start, 0.1 * i, false, "10 % of the load current")?;
            // The last point above 90 % before it; the next one is below.
            let from = (0..t.len())
                .rfind(|&k| t[k] < i10 && d.i_d[k] >= 0.9 * i)
                .map_or(t_start, |k| t[k]);
            di = i10 - find(&d.i_d, from, 0.9 * i, false, "90 % of the load current")?;
            let end = "the end of the current";
            t_end = find(&d.i_d, v90, CURRENT_LIMIT * i, false, end)?;
        }
        let between = |e: &[f64]| r.value_at(e, t_end) - r.value_at(e, t_start);
        Ok(EdgeFigures {
            t_start,
            t_end,
            energy: between(&d.e_terminal),
            heat: between(&d.e_heat),
            loop_loss: 0.0,
            dv_dt: 0.8 * (vb - v_on) / dv,
            di_dt: 0.8 * i / di,
            v_ds_peak: maximum(&d.v_ds),
            i_d_peak: maximum(&d.i_d),
        })
    }

    /// Simulates both edges and evaluates them.
    ///
    /// Energy limits as in the double-pulse test of IGBTs (IEC 60747-9): E_on from 10 % of the
    /// gate voltage swing to v_ds = on-state value + 2 % of the bus voltage (not before 90 % of
    /// the load current flows), E_off from 90 % of
    /// the gate swing to 2 % of the load current. Datasheets of MOSFETs often integrate
    /// between other limits; the difference is small when the edge is steep.
    ///
    /// Errors: parameters out of range, a device that saturates below `i_load` or whose channel
    /// carries more than 0.1 % of `i_load` at `v_bus` and `v_off` ([`Error::InvalidParameter`]), an edge that does not finish within `t_window`
    /// ([`Error::InvalidParameter`]), and those of [`DetailedCircuit::run`].
    pub fn run(&self) -> Result<DoublePulseResult> {
        self.edges(false)?.map_err(|what| self.not_reached(what))
    }

    fn not_reached(&self, what: &str) -> Error {
        bad(format!(
            "double pulse: {what} not reached within t_window = {} s after the gate command; \
             the window is too short or the gate drive too weak",
            self.t_window
        ))
    }

    /// Time constant in s with which the recovery current of the blocking freewheeling device
    /// decays: dq/dt = −q/t_m − q/τ. 0 without recovery.
    fn recovery_decay(&self) -> f64 {
        let diode = match &self.freewheel {
            Freewheel::Mosfet { model, .. } => model.body.as_ref(),
            Freewheel::Diode(d) => Some(d),
        };
        diode
            .and_then(|d| d.recovery)
            .map_or(0.0, |r| r.tau * r.t_m / (r.tau + r.t_m))
    }

    /// Both edges; the inner error names the level that an edge does not reach in the window. With
    /// `to_end` the reverse recovery must be over, too, and the freewheeling device conduct after
    /// the turn-off.
    fn edges(&self, to_end: bool) -> Result<Edges> {
        self.validate()?;
        self.check_blocking()?;
        let v_on = self.v_on_state()?;
        let o = self.options();
        let turn_on = self.circuit(true)?.run(&o)?;
        let mut on = match self.figures(&turn_on, true, v_on) {
            Ok(f) => f,
            Err(what) => return Ok(Err(what)),
        };
        let turn_off = self.circuit(false)?.run(&o)?;
        let mut off = match self.figures(&turn_off, false, v_on) {
            Ok(f) => f,
            Err(what) => return Ok(Err(what)),
        };
        let hs: &DeviceTrace = &turn_on.devices[1];
        let t_rec = crossing(&turn_on.times, &hs.i_d, 0.0, 0.0, true).unwrap_or(f64::INFINITY);
        if to_end {
            let end = turn_on.times.last().copied().unwrap_or(0.0);
            if t_rec.is_finite() && end < t_rec + RECOVERY_LENGTH * self.recovery_decay() {
                return Ok(Err("the end of the reverse recovery"));
            }
            if node_arrives(&turn_off, off.t_end).is_none() {
                return Ok(Err("the conduction of the freewheeling device"));
            }
        }
        let e_rec =
            turn_on.value_at(&hs.e_heat, f64::INFINITY) - turn_on.value_at(&hs.e_heat, t_rec);
        on.loop_loss = self.loop_loss(&turn_on, true, v_on, on.t_end, t_rec)?;
        off.loop_loss = self.loop_loss(&turn_off, false, v_on, off.t_end, t_rec)?;
        Ok(Ok(DoublePulseResult {
            e_rec,
            freewheel_v_peak: maximum(&hs.v_ds),
            freewheel_v_gs_peak: match self.freewheel {
                Freewheel::Mosfet { .. } => Some(maximum(&hs.v_gs)),
                Freewheel::Diode(_) => None,
            },
            on,
            off,
            turn_on,
            turn_off,
        }))
    }

    /// Runs the test on the grid `currents` (A) × `voltages` (V) × `temperatures` (°C) and
    /// returns the energies as tables. `progress` is called after every point with the number of
    /// finished points and of all points; [`Control::Stop`] ends the call with
    /// [`Error::Cancelled`].
    ///
    /// A turn-off takes about Q_oss·V/I and is slow at small currents: the window starts at
    /// `t_window` and doubles for a point whose edges do not finish.
    ///
    /// Errors: those of [`DoublePulse::run`], with the grid point, and [`Error::InvalidParameter`]
    /// for an axis that is empty or not strictly increasing.
    ///
    /// Over `temperatures` the channel and the diode voltage change, the recovery does not
    /// ([`Recovery`](super::Recovery)). For the hot values of a device with recovery set the
    /// parameters of the hot test point and compute one table per temperature.
    pub fn tables(
        &self,
        currents: &[f64],
        voltages: &[f64],
        temperatures: &[f64],
        progress: &mut dyn FnMut(usize, usize) -> Control,
    ) -> Result<SwitchingTables> {
        let table = |e: Vec<f64>| {
            SwitchingEnergyTable::new(
                currents.to_vec(),
                voltages.to_vec(),
                temperatures.to_vec(),
                e,
            )
        };
        // The axes are checked before the first run.
        let total = currents.len() * voltages.len() * temperatures.len();
        table(vec![0.0; total])?;
        let mut e: [Vec<f64>; 5] = Default::default();
        for &t_j in temperatures {
            for &v_bus in voltages {
                for &i_load in currents {
                    let point = Self {
                        v_bus,
                        i_load,
                        t_j,
                        ..self.clone()
                    };
                    let r = point.run_to_end().map_err(|e| match e {
                        Error::InvalidParameter(m) => {
                            bad(format!("{m} (at {i_load} A, {v_bus} V, {t_j} °C)"))
                        }
                        e => e,
                    })?;
                    // The sum is the loss of a period; what a table cannot hold because it is
                    // negative goes to e_off, see SwitchingTables.
                    let off_heat = r.off.heat + r.off.loop_loss;
                    let rest = r.on.heat + r.on.loop_loss + off_heat - r.on.energy - r.off.energy;
                    let off = r.off.energy + r.on.energy.min(0.0) + rest.min(0.0);
                    e[0].push(r.on.energy.max(0.0));
                    e[1].push(off.max(0.0));
                    e[2].push(off_heat.max(0.0));
                    e[3].push(r.e_rec.max(0.0));
                    e[4].push(rest.max(0.0));
                    if progress(e[0].len(), total) == Control::Stop {
                        return Err(Error::Cancelled);
                    }
                }
            }
        }
        let [e_on, e_off, e_off_heat, e_rec, e_loop] = e.map(table);
        Ok(SwitchingTables {
            e_on: e_on?,
            e_off: e_off?,
            e_off_heat: e_off_heat?,
            e_rec: e_rec?,
            e_loop: e_loop?,
        })
    }

    /// [`DoublePulse::run`] with a window that starts at `t_window` and doubles until both edges
    /// finish, the reverse recovery is over and the freewheeling device conducts after the
    /// turn-off, for callers that do not know how slow an edge is (small current, weak gate
    /// drive, long recovery). The window of the result is the end of its waveforms.
    ///
    /// The recovery is over after 8 time constants τ·t_m/(τ + t_m) of its decay
    /// ([`Recovery`](super::Recovery)).
    ///
    /// Errors: those of [`DoublePulse::run`]; an edge or a recovery that does not finish in 4096
    /// times `t_window` is one.
    pub fn run_to_end(&self) -> Result<DoublePulseResult> {
        let mut test = self.clone();
        for _ in 0..MAX_WINDOW_DOUBLINGS {
            if let Ok(r) = test.edges(true)? {
                return Ok(r);
            }
            test.t_window *= 2.0;
        }
        test.edges(true)?.map_err(|what| test.not_reached(what))
    }
}
