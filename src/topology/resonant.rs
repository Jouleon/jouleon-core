//! First-harmonic approximation (FHA) of the bidirectional resonant converters ([`super::cllc`],
//! [`super::bidirectional_cll`]), simulation mode 1. **An approximation**: it replaces the
//! square-wave bridge voltages by their fundamentals and the rectifier by a resistor, so it is
//! accurate near the series resonance and off by tens of per cent far from it (the power of a
//! converter between two stiff DC voltages is very sensitive to the tank there). Mode 3 (the
//! circuit templates) is the exact model of the same circuit.
//!
//! # Model
//!
//! Both converters are a primary full bridge on V_1 (`v_in`), a T network referred to the
//! primary and a secondary full bridge on V_2 (`v_out`) with the turns ratio n = N_p/N_s:
//!
//! ```text
//! Z_1 = jωL_1 + 1/(jωC_1)            primary series tank (C_r1–L_r1; CLL: C_s–L_s)
//! Z_m = jωL_m                        magnetizing (CLL: L_p)
//! Z_2 = n²·(jωL_2 + 1/(jωC_2))       secondary series tank referred (CLLC: L_r2–C_r2; CLL: 0)
//! ```
//!
//! The driving bridge (primary in [`PowerDirection::Forward`], secondary in
//! [`PowerDirection::Reverse`]) runs at 50 % duty and f_sw; its square wave ±V has the
//! fundamental amplitude (4/π)·V. The receiving bridge rectifies (synchronous rectification,
//! ideal diodes) into its DC voltage, which the FHA replaces by the AC resistance referred to
//! the primary (Steigerwald 1988; Hillers et al. 2012, eq. 2)
//!
//! ```text
//! R_ac = 8·n²·R_2/π² (forward),  R_ac = 8·R_1/π² (reverse),  R = V_dc/I_dc of the receiving port
//! ```
//!
//! so that the fundamental of the receiving square wave, (4/π)·n·V_2 (forward) or (4/π)·V_1
//! (reverse), is the voltage across R_ac. Both DC voltages are fixed, so the voltage gain
//!
//! ```text
//! M = n·V_2/V_1 (forward),  M = V_1/(n·V_2) (reverse)
//! ```
//!
//! is given, and R_ac (that is, the power) follows from |H(R_ac)| = M with the transfer
//! function of the T network from the driving to the receiving port,
//!
//! ```text
//! H(R) = Z_p/(Z_d + Z_p) · R/(Z_r + R),  Z_p = Z_m ∥ (Z_r + R)
//! ```
//!
//! with Z_d, Z_r the series tank on the driving and receiving side (forward Z_d = Z_1,
//! Z_r = Z_2; reverse swapped). For the CLL (Z_2 = 0) this is the closed form of Hillers,
//! Christen, Biela, EPE-PEMC 2012, eq. (3) forward and eq. (6) reverse,
//! `M = 1/√((Q·(k − 1/k))² + (1 + 1/h − 1/(h·k²))²)` and `M_rev = 1/√((Q·(k − 1/k))² + 1)`
//! with k = f_sw/f_r, h = L_p/L_s, Q = Z_0/R_ac, Z_0 = √(L_s/C_s) (`tests/resonant_converters.rs`
//! checks the general solution against both). |H| rises monotonically from 0 (R → 0) to the
//! no-load gain |Z_m/(Z_d + Z_m)| (R → ∞), and R_ac is found by bisection on ln R; a gain M at
//! or above the no-load gain (or at f_sw = f_r for the CLL, where |H| = 1 for every load) has
//! no FHA operating point ([`Error::InvalidParameter`]).
//!
//! From R_ac, with the driving fundamental V_s = (4/π)·V_drive as the real reference phasor
//! (driving bridge voltage v(θ) = V_s·sin θ, θ = ω·t, leg a (c) upper switch on at θ = 0):
//!
//! ```text
//! I_d = V_s/(Z_d + Z_p),  V_p = I_d·Z_p,  I_r = V_p/(Z_r + R_ac),  I_m = V_p/Z_m
//! P = |I_r|²·R_ac/2,  φ = arg(Z_d + Z_p)
//! ```
//!
//! all currents referred to the primary. The transferred power P is also V_2²/R_2 (forward)
//! or V_1²/R_1 (reverse). φ > 0: the driving current lags its voltage (inductive input, the
//! precondition of zero-voltage switching, ZVS).
//!
//! # Currents and losses
//!
//! - **Winding currents** (sinusoidal): primary I_1 = I_d (forward) or I_r (reverse);
//!   secondary n·I_r (forward) or n·I_d (reverse), on the secondary side. RMS = amplitude/√2.
//! - **Switch RMS**: each switch carries its bridge's winding current for one half period:
//!   `I_rms = Î/2`.
//! - **Switch currents at the switching instants** (FHA): the driving current
//!   Î_d·sin(θ − φ) at θ = 0 (turn-on of the leg a (c) upper switch), `i_on = −Î_d·sin φ`,
//!   and at θ = π (its turn-off), `i_off = +Î_d·sin φ`, in driving-side units (×n for the
//!   secondary bridge). In inductive operation (φ > 0) the switch turns on with the current in
//!   its body diode (ZVS) and turns off a forward current; in capacitive operation (φ < 0) the
//!   current at turn-off is negative (no turn-off loss) and the turn-on is hard.
//! - **Conduction**: `I_rms²·R_DS(on)(T_j)` for every switch (the receiving bridge conducts
//!   through the channel, synchronous rectification).
//! - **Switching** of the driving bridge, energies scaled linearly from the datasheet point at
//!   the driving DC voltage V: `P = f_sw·(E_off,ref·max(i_off, 0) +
//!   E_on,ref·max(i_on, 0))/I_ref·(V/V_ref)` per switch (dead time and the output-capacitance
//!   charge are not modelled, so a ZVS turn-on is loss-free). The receiving bridge switches at
//!   zero current (no switching loss).
//!
//! **Accuracy of the switched current.** In continuous conduction of the receiving rectifier
//! (above resonance, and below resonance at heavy load) the tank current at the switching
//! instant is the magnetizing current plus the rectifier current, which the fundamental
//! phasor tracks: against the exact ideal circuit (`tests/oracle/v23_resonant_lib.py`, same
//! voltages and f_sw) the CLL of Hillers et al. 2012 at 150 kHz gives 6.030 A against 5.724 A
//! (+5.4 %), the CLLC template tank at 162 kHz 5.804 A against 6.022 A (−3.6 %); in the
//! capacitive region below resonance (CLL, 36 V, 110 kHz) −4.82 A against −5.95 A (−19 %).
//! The earlier model (V23-CORE-06), the triangular magnetizing peak V_m/(4·f_sw·L_m), is
//! exact only when the receiving rectifier has stopped conducting before the switching
//! instant (light load at or below resonance); it gave 3.63 A at the 150 kHz point and the
//! wrong sign in capacitive operation. At exactly f_sw = f_r with the rectifier current
//! ending at the switching instant the FHA gives the magnetizing fundamental, 8/π² of that
//! peak (−19 %).
//!
//! Outside the model: dead time and the output-capacitance charge of the ZVS transition,
//! harmonics (the exact waveforms are not sinusoidal), the clamped reverse modulation of
//! Hillers et al. (eqs. 8–20, for reverse gains M_rev > 1), winding and core losses.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::coupling::{solve_network_coupled, FixedPointOptions};
use crate::losses::{Losses, MosfetParams};
use crate::thermal::{SharedHeatsink, SharedHeatsinkTemperatures, ThermalNetwork};
use crate::{Error, Result};

/// Number of switches of the resonant converters (two full bridges); the length of every
/// per-switch slice of [`super::cllc`] and [`super::bidirectional_cll`]. Positions 0…3 are the
/// primary bridge (leg a upper, a lower, b upper, b lower), 4…7 the secondary bridge (leg c
/// upper, c lower, d upper, d lower).
pub const RESONANT_SWITCHES: usize = 8;

/// Power flow direction of a bidirectional resonant converter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PowerDirection {
    /// From V_1 (`v_in`) to V_2 (`v_out`): the primary bridge drives, the secondary bridge
    /// rectifies.
    #[default]
    Forward,
    /// From V_2 to V_1: the secondary bridge drives, the primary bridge rectifies.
    Reverse,
}

impl PowerDirection {
    /// `true` for [`PowerDirection::Forward`] (serde: the field is omitted then).
    pub fn is_forward(&self) -> bool {
        *self == PowerDirection::Forward
    }
}

/// First-harmonic operating point of a resonant converter (module docs).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResonantFha {
    /// Power flow direction.
    pub direction: PowerDirection,
    /// Required voltage gain M (dimensionless, > 0): n·V_2/V_1 forward, V_1/(n·V_2) reverse.
    pub gain: f64,
    /// Equivalent AC load resistance R_ac referred to the primary in Ω (> 0).
    pub r_ac: f64,
    /// Quality factor Q = Z_0/R_ac with Z_0 = √(L_1/C_1) of the primary series tank
    /// (dimensionless).
    pub q: f64,
    /// Transferred power in W at port 2 (V_2), signed: > 0 forward, < 0 reverse.
    pub p_out: f64,
    /// DC current at port 1 in A, signed like the power into V_1's converter terminal:
    /// P/V_1 forward (drawn from V_1), −P/V_1 reverse (delivered to V_1).
    pub i_in: f64,
    /// DC current at port 2 in A, `p_out/V_2` (> 0 forward: delivered to V_2).
    pub i_out: f64,
    /// Phase of the driving bridge's current fundamental behind its voltage in rad
    /// (−π/2…π/2; > 0 inductive).
    pub phi: f64,
    /// `true` if φ > 0, the FHA precondition of zero-voltage turn-on of the driving bridge.
    pub zvs: bool,
    /// RMS of the primary winding (tank) current in A.
    pub i_1_rms: f64,
    /// RMS of the secondary winding current in A, on the secondary side.
    pub i_2_rms: f64,
    /// RMS of the magnetizing current referred to the primary in A.
    pub i_m_rms: f64,
    /// Driving-bridge current at the turn-on of its leg a (c) upper switch in A, FHA
    /// `−Î_d·sin φ` in driving-side units (negative: ZVS).
    pub i_switched: f64,
    /// Driving-bridge current at the turn-off of its leg a (c) upper switch in A (driving-side
    /// units), the FHA tank current at that instant `+Î_d·sin φ = −i_switched` (module docs;
    /// > 0: hard turn-off of a forward current, < 0 in capacitive operation).
    pub i_turn_off: f64,
}

/// One switch position of a resonant converter, mode 1.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResonantSwitch {
    /// RMS current in A (half of the winding current amplitude).
    pub i_rms: f64,
    /// Current at the turn-on in A, drain to source: [`ResonantFha::i_switched`] (≤ 0: the
    /// body diode or channel carries it, zero-voltage turn-on) for the driving bridge, 0 for
    /// the receiving bridge (synchronous rectifier switching at zero current, module docs).
    pub i_turn_on: f64,
    /// Current at the turn-off in A, drain to source: [`ResonantFha::i_turn_off`] (> 0: hard
    /// turn-off) for the driving bridge, 0 for the receiving bridge.
    pub i_turn_off: f64,
    /// Conduction and switching loss in W.
    pub losses: Losses,
}

/// Mode-1 result of a resonant converter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResonantLosses {
    /// First-harmonic operating point.
    pub fha: ResonantFha,
    /// The [`RESONANT_SWITCHES`] switches in position order.
    pub switches: Vec<ResonantSwitch>,
}

impl ResonantLosses {
    /// Sum of all switch losses in W.
    pub fn total(&self) -> f64 {
        self.switches.iter().map(|s| s.losses.total()).sum()
    }

    /// Total loss per switch in W, in position order.
    pub fn switch_totals(&self) -> Vec<f64> {
        self.switches.iter().map(|s| s.losses.total()).collect()
    }
}

/// Result of a resonant converter's `losses_coupled`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResonantThermalResult {
    /// Losses at the final junction temperatures.
    pub losses: ResonantLosses,
    /// Junction temperature per switch in °C.
    pub t_j: Vec<f64>,
    /// Fixed-point iterations.
    pub iterations: usize,
}

/// Result of a resonant converter's `losses_coupled_shared_heatsink`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResonantSharedHeatsinkResult {
    /// Losses at the final junction temperatures.
    pub losses: ResonantLosses,
    /// Junction, case and heat-sink temperatures in °C (device k = switch position k).
    pub temperatures: SharedHeatsinkTemperatures,
    /// Fixed-point iterations.
    pub iterations: usize,
}

/// The tank and port data the FHA needs (all referred to the primary, SI units).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Tank {
    /// Converter name for messages.
    pub name: &'static str,
    /// V_1 in V.
    pub v_1: f64,
    /// V_2 in V.
    pub v_2: f64,
    /// n = N_p/N_s.
    pub n: f64,
    /// Primary series L_1 (H), C_1 (F).
    pub l_1: f64,
    pub c_1: f64,
    /// Secondary series tank on the secondary side (L_2 in H, C_2 in F); `None` for the CLL.
    pub tank_2: Option<(f64, f64)>,
    /// Magnetizing inductance referred to the primary in H.
    pub l_m: f64,
    /// Switching frequency in Hz.
    pub f_sw: f64,
    /// Power direction.
    pub direction: PowerDirection,
}

/// Start state of a mode-3 template from the FHA (see `Tank::start_state`), V and A.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FhaStart {
    pub i_1: f64,
    pub i_2: f64,
    pub v_c1: f64,
    pub v_c2: f64,
    pub v_bridge: f64,
}

/// FHA phasors referred to the primary (A): driving, receiving, magnetizing current.
#[derive(Debug, Clone, Copy)]
struct Phasors {
    i_d: C,
    i_r: C,
    i_m: C,
}

/// Complex number (re, im) arithmetic for the FHA phasors.
#[derive(Debug, Clone, Copy, PartialEq)]
struct C(f64, f64);

impl C {
    fn add(self, o: C) -> C {
        C(self.0 + o.0, self.1 + o.1)
    }
    fn mul(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn div(self, o: C) -> C {
        let d = o.0 * o.0 + o.1 * o.1;
        C(
            (self.0 * o.0 + self.1 * o.1) / d,
            (self.1 * o.0 - self.0 * o.1) / d,
        )
    }
    fn abs(self) -> f64 {
        self.0.hypot(self.1)
    }
    fn arg(self) -> f64 {
        self.1.atan2(self.0)
    }
    fn re(x: f64) -> C {
        C(x, 0.0)
    }
}

impl Tank {
    fn omega(&self) -> f64 {
        2.0 * PI * self.f_sw
    }

    /// Series impedances (Ω) of the driving and receiving side, and Z_m.
    fn impedances(&self) -> (C, C, C) {
        let w = self.omega();
        let z1 = C(0.0, w * self.l_1 - 1.0 / (w * self.c_1));
        let z2 = match self.tank_2 {
            Some((l, c)) => C(0.0, self.n * self.n * (w * l - 1.0 / (w * c))),
            None => C(0.0, 0.0),
        };
        let zm = C(0.0, w * self.l_m);
        match self.direction {
            PowerDirection::Forward => (z1, z2, zm),
            PowerDirection::Reverse => (z2, z1, zm),
        }
    }

    /// Required gain M (module docs).
    fn gain(&self) -> f64 {
        match self.direction {
            PowerDirection::Forward => self.n * self.v_2 / self.v_1,
            PowerDirection::Reverse => self.v_1 / (self.n * self.v_2),
        }
    }

    /// |H(R)| of the T network at load R (Ω).
    fn transfer(&self, r: f64) -> f64 {
        let (zd, zr, zm) = self.impedances();
        let zl = zr.add(C::re(r));
        let zp = zm.mul(zl).div(zm.add(zl));
        zp.div(zd.add(zp)).mul(C::re(r).div(zl)).abs()
    }

    /// The FHA operating point (module docs).
    pub(crate) fn fha(&self) -> Result<ResonantFha> {
        Ok(self.solve()?.0)
    }

    /// Start state of the mode-3 template from the FHA at θ = 0 (x(θ) = Im(X·e^{jθ})):
    /// winding currents into the dots (primary, secondary side), the series capacitor
    /// voltages (C_1 from bridge leg a to the dot, C_2 from the undotted secondary winding end
    /// to bridge leg d, secondary side) and the AC voltage of the receiving bridge
    /// (±its DC voltage).
    pub(crate) fn start_state(&self) -> Result<FhaStart> {
        let (_, p) = self.solve()?;
        let w = self.omega();
        let n = self.n;
        let reverse = self.direction == PowerDirection::Reverse;
        // Primary winding current into the dot: the driving current forward, minus the
        // receiving current reverse; secondary: n·(i_m − i_1).
        let i_1 = if reverse {
            C(-p.i_r.0, -p.i_r.1)
        } else {
            p.i_d
        };
        let i_2 = C(n * (p.i_m.0 - i_1.0), n * (p.i_m.1 - i_1.1));
        let v_c = |i: C, c: f64| i.div(C(0.0, w * c)).1;
        let v_c2 = self.tank_2.map_or(0.0, |(_, c2)| v_c(i_2, c2));
        // Receiving bridge current out of its leg a (c) node: −i_1 reverse, −i_2 forward.
        let (i_rec, v_rec) = if reverse {
            (-i_1.1, self.v_1)
        } else {
            (-i_2.1, self.v_2)
        };
        Ok(FhaStart {
            i_1: i_1.1,
            i_2: i_2.1,
            v_c1: v_c(i_1, self.c_1),
            v_c2,
            v_bridge: v_rec.copysign(i_rec),
        })
    }

    /// What to change when the gain `m` is outside the FHA range of the tank (no-load gain
    /// `g_max`): the reverse CLL is a series-resonant tank behind the magnetizing inductance,
    /// whose gain stays below 1 at every frequency (Hillers et al. 2012, eq. (6); their
    /// clamped modulation, eqs. 8–20, is not modelled); otherwise a gain above the tank's
    /// range needs a lower f_sw (above 1 only below the series resonance f_r of the driving
    /// side), a gain below it a higher one.
    fn unreachable_hint(&self, m: f64, g_max: f64) -> String {
        let reverse = self.direction == PowerDirection::Reverse;
        if self.tank_2.is_none() && reverse {
            return format!(
                "in reverse the CLL is a series-resonant tank seen from the secondary (L_p \
                 across the driving winding) and cannot step up: its gain V_1/(n·V_2) stays \
                 below 1 at every frequency, so V_2 must exceed V_1/n = {} V; the clamped \
                 reverse modulation for higher gains (Hillers et al. 2012) is not modelled",
                self.v_1 / self.n
            );
        }
        let f_r = match (reverse, self.tank_2) {
            (true, Some((l_2, c_2))) => resonant_frequency(l_2, c_2),
            _ => resonant_frequency(self.l_1, self.c_1),
        };
        if m >= g_max && self.f_sw >= f_r {
            format!(
                "a gain above 1 needs f_sw below the series resonance f_r = {f_r:.0} Hz of the \
                 driving side (lower f_sw), or simulate the circuit (mode 3)"
            )
        } else if m >= g_max {
            format!(
                "the tank's no-load gain at this frequency is only {g_max:.4}: lower f_sw further \
                 below f_r = {f_r:.0} Hz or change the turns ratio, or simulate the circuit (mode 3)"
            )
        } else {
            format!(
                "raise f_sw (the gain falls above the series resonance f_r = {f_r:.0} Hz) or \
                 change the turns ratio, or simulate the circuit (mode 3)"
            )
        }
    }

    /// FHA result and phasors.
    fn solve(&self) -> Result<(ResonantFha, Phasors)> {
        let m = self.gain();
        let z0 = (self.l_1 / self.c_1).sqrt();
        // Bisection on u = ln R over 18 decades around Z_0 for |H(R)| = M; |H| rises with R.
        let g = |u: f64| self.transfer(u.exp()) - m;
        let (mut lo, mut hi) = ((z0 * 1e-9).ln(), (z0 * 1e9).ln());
        let (g_lo, g_hi) = (g(lo), g(hi));
        if !(g_lo < 0.0 && g_hi > 0.0) {
            return Err(Error::InvalidParameter(format!(
                "{}: the first-harmonic approximation has no operating point at f_sw = {} Hz \
                 for the voltage gain M = {m} (the gain of the tank ranges from {:.4} to \
                 {:.4} between short circuit and no load); {}",
                self.name,
                self.f_sw,
                g_lo + m,
                g_hi + m,
                self.unreachable_hint(m, g_hi + m)
            )));
        }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if g(mid) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
            if hi - lo <= 1e-15 * hi.abs().max(1.0) {
                break;
            }
        }
        let r = (0.5 * (lo + hi)).exp();
        let (zd, zr, zm) = self.impedances();
        let reverse = self.direction == PowerDirection::Reverse;
        let v_drive = if reverse { self.n * self.v_2 } else { self.v_1 };
        let v_s = C::re(4.0 / PI * v_drive);
        let zl = zr.add(C::re(r));
        let zp = zm.mul(zl).div(zm.add(zl));
        let z_in = zd.add(zp);
        let i_d = v_s.div(z_in);
        let v_p = i_d.mul(zp);
        let i_r = v_p.div(zl);
        let i_m = v_p.div(zm);
        let p = 0.5 * i_r.abs().powi(2) * r;
        let phi = z_in.arg();
        let (i_1, i_2) = if reverse {
            (i_r.abs(), self.n * i_d.abs())
        } else {
            (i_d.abs(), self.n * i_r.abs())
        };
        // Driving-side units: primary current forward, secondary (n × referred) reverse.
        let to_drive = if reverse { self.n } else { 1.0 };
        // Driving current Î_d·sin(θ − φ) at the switching instants θ = 0 (turn-on of the leg a
        // (c) upper switch) and θ = π (its turn-off): ∓Î_d·sin φ.
        let i_switched = -to_drive * i_d.abs() * phi.sin();
        let p_out = if reverse { -p } else { p };
        let res = ResonantFha {
            direction: self.direction,
            gain: m,
            r_ac: r,
            q: z0 / r,
            p_out,
            i_in: p_out / self.v_1,
            i_out: p_out / self.v_2,
            phi,
            zvs: phi > 0.0,
            i_1_rms: i_1 / 2f64.sqrt(),
            i_2_rms: i_2 / 2f64.sqrt(),
            i_m_rms: i_m.abs() / 2f64.sqrt(),
            i_switched,
            i_turn_off: -i_switched,
        };
        let all = [
            res.r_ac,
            res.q,
            res.p_out,
            res.phi,
            res.i_1_rms,
            res.i_2_rms,
            res.i_m_rms,
            res.i_switched,
            res.i_turn_off,
        ];
        if all.iter().all(|x| x.is_finite()) {
            Ok((res, Phasors { i_d, i_r, i_m }))
        } else {
            Err(Error::InvalidParameter(format!(
                "{}: first-harmonic result is not finite (overflow): {res:?}",
                self.name
            )))
        }
    }

    /// Mode-1 losses of the switches at junction temperatures `t_j` (°C, one per switch).
    pub(crate) fn losses(&self, switches: &[MosfetParams], t_j: &[f64]) -> Result<ResonantLosses> {
        check_switches(self.name, switches, t_j)?;
        let fha = self.fha()?;
        let reverse = self.direction == PowerDirection::Reverse;
        let i_rms_1 = fha.i_1_rms / 2f64.sqrt();
        let i_rms_2 = fha.i_2_rms / 2f64.sqrt();
        let mut out = Vec::with_capacity(RESONANT_SWITCHES);
        for (k, (fet, &t)) in switches.iter().zip(t_j).enumerate() {
            let primary = k < 4;
            let (i_rms, v) = if primary {
                (i_rms_1, self.v_1)
            } else {
                (i_rms_2, self.v_2)
            };
            let driving = primary != reverse;
            let (i_on, i_off, sw) = if driving {
                let (i_on, i_off) = (fha.i_switched, fha.i_turn_off);
                // Turn-off loss for a forward current, hard turn-on loss for a forward
                // current at turn-on (capacitive operation, φ < 0); module docs.
                let e = fet.e_off_ref * i_off.max(0.0) + fet.e_on_ref * i_on.max(0.0);
                (i_on, i_off, self.f_sw * e / fet.i_ref * (v / fet.v_ref))
            } else {
                (0.0, 0.0, 0.0)
            };
            out.push(ResonantSwitch {
                i_rms,
                i_turn_on: i_on,
                i_turn_off: i_off,
                losses: Losses {
                    conduction: fet.conduction_loss(i_rms, t),
                    switching: sw,
                },
            });
        }
        let res = ResonantLosses { fha, switches: out };
        if res
            .switches
            .iter()
            .all(|s| s.losses.conduction.is_finite() && s.losses.switching.is_finite())
        {
            Ok(res)
        } else {
            Err(Error::InvalidParameter(format!(
                "{}: losses are not finite (overflow)",
                self.name
            )))
        }
    }

    /// Losses with each switch on its own thermal path `r_th_ja` (K/W, finite and > 0) to
    /// `t_ambient` (°C).
    pub(crate) fn losses_coupled(
        &self,
        switches: &[MosfetParams],
        r_th_ja: &[f64],
        t_ambient: f64,
        options: &FixedPointOptions,
    ) -> Result<ResonantThermalResult> {
        check_len(self.name, "r_th_ja", r_th_ja.len())?;
        check_switches(self.name, switches, &[t_ambient; RESONANT_SWITCHES])?;
        let mut net = ThermalNetwork::new(RESONANT_SWITCHES);
        for (k, &r) in r_th_ja.iter().enumerate() {
            net.add_resistance(Some(k), None, r)?;
        }
        let nodes: Vec<usize> = (0..RESONANT_SWITCHES).collect();
        let res = solve_network_coupled(
            &net,
            &nodes,
            |t| Ok(self.losses(switches, t)?.switch_totals()),
            t_ambient,
            options,
        )?;
        Ok(ResonantThermalResult {
            losses: self.losses(switches, &res.t_j)?,
            t_j: res.t_j,
            iterations: res.iterations,
        })
    }

    /// Losses with all switches on one shared heat sink (device k = switch position k).
    pub(crate) fn losses_coupled_shared_heatsink(
        &self,
        switches: &[MosfetParams],
        heatsink: &SharedHeatsink,
        t_ambient: f64,
        options: &FixedPointOptions,
    ) -> Result<ResonantSharedHeatsinkResult> {
        check_switches(self.name, switches, &[t_ambient; RESONANT_SWITCHES])?;
        if heatsink.devices.len() != RESONANT_SWITCHES {
            return Err(Error::InvalidParameter(format!(
                "{} heat sink needs {RESONANT_SWITCHES} devices (primary, then secondary \
                 bridge), got {}",
                self.name,
                heatsink.devices.len()
            )));
        }
        let (temperatures, res) = heatsink.solve_coupled(
            |t| Ok(self.losses(switches, t)?.switch_totals()),
            t_ambient,
            options,
        )?;
        Ok(ResonantSharedHeatsinkResult {
            losses: self.losses(switches, &res.t_j)?,
            temperatures,
            iterations: res.iterations,
        })
    }
}

fn check_len(name: &str, what: &str, len: usize) -> Result<()> {
    if len == RESONANT_SWITCHES {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "{name}: {what} needs {RESONANT_SWITCHES} values (one per switch), got {len}"
        )))
    }
}

/// Validates the switches and their junction temperatures (°C).
fn check_switches(name: &str, switches: &[MosfetParams], t_j: &[f64]) -> Result<()> {
    check_len(name, "switches", switches.len())?;
    check_len(name, "t_j", t_j.len())?;
    for (k, (fet, &t)) in switches.iter().zip(t_j).enumerate() {
        let tag = |e: Error| match e {
            Error::InvalidParameter(m) => {
                Error::InvalidParameter(format!("{name} switch {k}: {m}"))
            }
            other => other,
        };
        fet.validate().map_err(tag)?;
        fet.r_ds_on_checked(t).map_err(tag)?;
    }
    Ok(())
}

/// `x` finite and > 0, else [`Error::InvalidParameter`] naming the field and unit.
pub(crate) fn check_positive(conv: &str, name: &str, x: f64, unit: &str) -> Result<()> {
    if x.is_finite() && x > 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "{conv}: {name} = {x} {unit} must be finite and > 0"
        )))
    }
}

/// Series resonant frequency 1/(2π·√(L·C)) in Hz of L (H) and C (F).
pub(crate) fn resonant_frequency(l: f64, c: f64) -> f64 {
    1.0 / (2.0 * PI * (l * c).sqrt())
}
