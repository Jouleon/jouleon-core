//! First-harmonic approximation (FHA) of the bidirectional resonant converters ([`super::cllc`],
//! [`super::bidirectional_cll`]), simulation mode 1. **An approximation**: it replaces the
//! square-wave bridge voltages by their fundamentals and the rectifier by a resistor, so it is
//! accurate near the series resonance and off by tens of per cent far from it (the power of a
//! converter between two stiff DC voltages is very sensitive to the tank there), and it leaves out
//! the on-resistance of the switches. [`super::resonant_exact`] solves the same circuit without
//! both approximations: use its losses, and the FHA for a design by hand. Mode 3 (the circuit
//! templates) agrees with the exact solution.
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
//! # ZVS transition (dead time, output capacitance)
//!
//! With [`ZvsTransition`] (`c_oss` > 0 and `t_dead` > 0 on the operating point) the turn-on of
//! the driving bridge is evaluated after the dead time (v2.11.0, issue #246; derived here
//! from the ideal leg, no literature coefficients). After the turn-off at θ = π the FHA tank
//! current i(t) = Î·sin(φ − ωt) (I_off = Î·sin φ, driving-side units) charges the output
//! capacitances of each leg; a leg needs Q_req = 2·C_oss·V for the full swing (one C_oss
//! charged, one discharged, C_oss charge-equivalent per switch). The charge delivered after
//! the turn-off is Q(t) = (Î/ω)·(cos(φ − ωt) − cos φ); it peaks at the current zero t_0 = φ/ω.
//! The swing within the dead time t_d is ΔV = min(V, Q(min(t_d, t_0))/(2·C_oss)); for
//! t_d > t_0 the reversed current swings the node back by ΔV_b = (Î/ω)·(1 − cos(ω·(t_d −
//! t_0)))/(2·C_oss), so the switch turns on at V_r = V − max(ΔV − ΔV_b, 0). Full ZVS iff
//! V_r = 0; the swing completes at t_tr = (φ − acos(cos φ + ω·Q_req/Î))/ω. The turn-on loss
//! per driving switch is E_on = C_oss·V_r² (the energy of the capacitances dissipated in the
//! channel, as in [`super::full_bridge`]), P = f_sw·E_on. In capacitive operation (φ ≤ 0)
//! the hard turn-on with E_on,ref stays. Without dead time or C_oss the results are those
//! of the model above, bit for bit.
//!
//! **The verdict carries the FHA error**: the switched current is 5–20 % off (above), so
//! [`ZvsResult::zvs_margin`] = Q_avail/Q_req between 0.75 and 1.25 sets
//! [`ZvsResult::margin_within_fha_error`] (use the circuit template, mode 3, there). Not
//! modelled: body-diode conduction during the rest of the dead time (no V_SD in
//! [`MosfetParams`]) and the voltage dependence of C_oss.
//!
//! Outside the model: harmonics (the exact waveforms are not sinusoidal), the clamped reverse modulation of
//! Hillers et al. (eqs. 8–20, for reverse gains M_rev > 1), winding and core losses.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::coupling::{solve_network_coupled, FixedPointOptions};
use crate::losses::turn_on::is_hard_turn_on;
use crate::losses::{Losses, MosfetParams, TurnOnBasis};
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
    /// How E_on fits the freewheeling device, the other switch of the leg; `None` without a hard turn-on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_on: Option<TurnOnBasis>,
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
    /// ZVS transition of the driving bridge in the dead time (module docs); `None` without
    /// dead time or output capacitance (`t_dead` = 0 or `c_oss` = 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zvs: Option<ZvsResult>,
}

/// Dead time and output capacitance of the driving bridge for the ZVS transition (module
/// docs, "ZVS transition").
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ZvsTransition {
    /// Charge-equivalent output capacitance C_oss per switch in F (finite, ≥ 0): the
    /// capacitance that stores the charge Q_oss(V) of the datasheet at the bridge voltage,
    /// C_oss = Q_oss/V.
    pub c_oss: f64,
    /// Dead time t_d between the turn-off of one switch of a leg and the turn-on of the other
    /// in s (finite, ≥ 0).
    pub t_dead: f64,
}

impl ZvsTransition {
    /// `Some` when both `c_oss` and `t_dead` are > 0 (the transition is modelled), `None`
    /// when either is 0; [`Error::InvalidParameter`] for a negative or non-finite value.
    pub(crate) fn from_parts(conv: &str, c_oss: f64, t_dead: f64) -> Result<Option<Self>> {
        for (name, x, unit) in [("c_oss", c_oss, "F"), ("t_dead", t_dead, "s")] {
            if !(x.is_finite() && x >= 0.0) {
                return Err(Error::InvalidParameter(format!(
                    "{conv}: {name} = {x} {unit} must be finite and >= 0"
                )));
            }
        }
        Ok((c_oss > 0.0 && t_dead > 0.0).then_some(Self { c_oss, t_dead }))
    }
}

/// Lower bound of the [`ZvsResult::zvs_margin`] band in which the ZVS verdict is within the
/// FHA error of the switched current (dimensionless).
pub const ZVS_MARGIN_UNCERTAIN_LOW: f64 = 0.75;
/// Upper bound of that band (dimensionless).
pub const ZVS_MARGIN_UNCERTAIN_HIGH: f64 = 1.25;

/// Result of [`zvs_transition`] (module docs, "ZVS transition"), per leg of the driving
/// bridge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ZvsResult {
    /// Charge for the full swing of one leg, Q_req = 2·C_oss·V, in C.
    pub q_required: f64,
    /// Charge the tank current delivers before the dead time ends or the current reverses,
    /// Q(min(t_d, t_0)) = (Î/ω)·(cos(φ − ω·min(t_d, t_0)) − cos φ), in C (0 for φ ≤ 0).
    pub q_available: f64,
    /// Q_avail/Q_req (dimensionless, ≥ 0); ≥ 1 is needed for ZVS.
    pub zvs_margin: f64,
    /// Time from the turn-off to the end of the full swing,
    /// t_tr = (φ − acos(cos φ + ω·Q_req/Î))/ω, in s; `None` if the swing is not complete
    /// within the dead time (or the current reverses first).
    pub t_transition: Option<f64>,
    /// Voltage across the switch at its turn-on, V_r = V − max(ΔV − ΔV_b, 0), in V (0: ZVS).
    pub v_residual: f64,
    /// Turn-on energy per driving switch, E_on = C_oss·V_r², in J. In capacitive operation
    /// (φ ≤ 0) the losses use the hard turn-on with E_on,ref instead (module docs).
    pub e_on: f64,
    /// True when [`ZVS_MARGIN_UNCERTAIN_LOW`] < `zvs_margin` < [`ZVS_MARGIN_UNCERTAIN_HIGH`]:
    /// the ZVS verdict is within the FHA error of the switched current (5–20 %, module docs);
    /// simulate the circuit (mode 3) for a reliable answer. See [`Self::warning`].
    pub margin_within_fha_error: bool,
}

impl ZvsResult {
    /// Warning text when [`Self::margin_within_fha_error`] is set, else `None`.
    pub fn warning(&self) -> Option<String> {
        self.margin_within_fha_error.then(|| {
            format!(
                "ZVS margin Q_avail/Q_req = {:.3} is within the error of the first-harmonic \
                 approximation ({ZVS_MARGIN_UNCERTAIN_LOW}…{ZVS_MARGIN_UNCERTAIN_HIGH}): the \
                 ZVS verdict is uncertain, simulate the circuit (mode 3)",
                self.zvs_margin
            )
        })
    }
}

/// ZVS transition of a bridge leg in the dead time (module docs, "ZVS transition"): tank
/// current amplitude `i_hat` (A, finite, ≥ 0) of i(t) = Î·sin(φ − ωt) after the turn-off,
/// phase `phi` (rad, finite; > 0 inductive), switching frequency `f_sw` (Hz, finite, > 0),
/// bridge DC voltage `v` (V, finite, > 0) and the dead time and output capacitance `zvs`
/// (both > 0).
///
/// # Errors
///
/// [`Error::InvalidParameter`] for a value outside these ranges; [`Error::NonFinite`] for an
/// overflow.
pub fn zvs_transition(
    i_hat: f64,
    phi: f64,
    f_sw: f64,
    v: f64,
    zvs: &ZvsTransition,
) -> Result<ZvsResult> {
    let ok = i_hat.is_finite()
        && i_hat >= 0.0
        && phi.is_finite()
        && f_sw.is_finite()
        && f_sw > 0.0
        && v.is_finite()
        && v > 0.0
        && zvs.c_oss.is_finite()
        && zvs.c_oss > 0.0
        && zvs.t_dead.is_finite()
        && zvs.t_dead > 0.0;
    if !ok {
        return Err(Error::InvalidParameter(format!(
            "zvs_transition: i_hat = {i_hat} A (>= 0), phi = {phi} rad, f_sw = {f_sw} Hz (> 0), \
             v = {v} V (> 0), c_oss = {} F (> 0), t_dead = {} s (> 0) must be finite",
            zvs.c_oss, zvs.t_dead
        )));
    }
    let (c, t_d) = (zvs.c_oss, zvs.t_dead);
    let w = 2.0 * PI * f_sw;
    let q_required = 2.0 * c * v;
    let q = |t: f64| (i_hat / w) * ((phi - w * t).cos() - phi.cos());
    let (q_available, t_transition, v_residual) = if phi > 0.0 && i_hat > 0.0 {
        let t_0 = phi / w;
        let q_available = q(t_d.min(t_0)).max(0.0);
        let swing = (q_available / (2.0 * c)).min(v);
        let back = if t_d > t_0 {
            (i_hat / w) * (1.0 - (w * (t_d - t_0)).cos()) / (2.0 * c)
        } else {
            0.0
        };
        let x = phi.cos() + w * q_required / i_hat;
        let t_tr = (x <= 1.0)
            .then(|| (phi - x.acos()) / w)
            .filter(|&t| t <= t_d);
        (q_available, t_tr, v - (swing - back).max(0.0))
    } else {
        (0.0, None, v)
    };
    let zvs_margin = q_available / q_required;
    let r = ZvsResult {
        q_required,
        q_available,
        zvs_margin,
        t_transition,
        v_residual,
        e_on: c * v_residual * v_residual,
        margin_within_fha_error: zvs_margin > ZVS_MARGIN_UNCERTAIN_LOW
            && zvs_margin < ZVS_MARGIN_UNCERTAIN_HIGH,
    };
    if [r.q_available, r.zvs_margin, r.v_residual, r.e_on]
        .iter()
        .all(|x| x.is_finite())
    {
        Ok(r)
    } else {
        Err(Error::NonFinite(format!("zvs_transition: {r:?}")))
    }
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

/// Currents of the switches of both bridges, from the FHA or from the exact steady state.
pub(crate) struct Switched {
    /// RMS of the primary and of the secondary winding current in A.
    pub i_1_rms: f64,
    pub i_2_rms: f64,
    /// Drain current of a driving switch at its turn-on and its turn-off in A.
    pub i_on: f64,
    pub i_off: f64,
    /// Energy of the output capacitance at the turn-on of a driving switch in J.
    pub e_oss: f64,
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
    /// Dead time and output capacitance of the driving bridge (`None`: ZVS turn-on loss-free).
    pub zvs: Option<ZvsTransition>,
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
    /// `g_max`) (the reverse CLL with M_rev ≥ 1 is [`Error::Unsupported`] before, in
    /// [`Self::solve`]): a gain above the tank's range needs a lower f_sw (above 1 only below the series resonance f_r of the driving
    /// side), a gain below it a higher one.
    fn unreachable_hint(&self, m: f64, g_max: f64) -> String {
        let reverse = self.direction == PowerDirection::Reverse;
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

    /// The reverse CLL cannot step up (gain < 1 at every frequency, Hillers et al. 2012,
    /// eq. (6)); a gain ≥ 1 needs their clamped modulation, which is not implemented.
    pub(crate) fn check_reverse_step_up(&self) -> Result<()> {
        let m = self.gain();
        if self.tank_2.is_none() && self.direction == PowerDirection::Reverse && m >= 1.0 {
            return Err(Error::Unsupported(format!(
                "bidirectional CLL reverse with V_1 > n·V_2 needs the clamped modulation \
                 (Hillers 2012 eq. 8–20); here V_1/(n·V_2) = {m:.4} (V_1 = {} V, \
                 n·V_2 = {} V)",
                self.v_1,
                self.n * self.v_2
            )));
        }
        Ok(())
    }

    /// Error of an operating point whose receiving bridge never conducts.
    pub(crate) fn no_power(&self) -> Error {
        // Peak of the open rectifier voltage over the driving voltage, without resistance
        // (tests/resonant_exact.rs): L_m/(L_d + L_m)/|cos θ|, θ = T/(4·√((L_d + L_m)·C_d)).
        let n2 = self.n * self.n;
        let driving = match self.direction {
            PowerDirection::Forward => Some((self.l_1, self.c_1)),
            PowerDirection::Reverse => self.tank_2.map(|(l, c)| (n2 * l, c / n2)),
        };
        let g_max = driving.map_or(1.0, |(l, c)| {
            let theta = 0.25 / (self.f_sw * ((l + self.l_m) * c).sqrt());
            self.l_m / (l + self.l_m) / theta.cos().abs()
        });
        Error::InvalidParameter(format!(
            "{}: no power is transferred at f_sw = {} Hz for the voltage gain M = {} (the \
             receiving bridge never conducts); without load the tank reaches a gain of about {g_max:.3} \
             at this frequency, change f_sw or the voltages",
            self.name,
            self.f_sw,
            self.gain(),
        ))
    }

    /// FHA currents (A) and series capacitor voltages (V) of the driving and the receiving side at
    /// θ = 0, referred to the primary: [i_d, i_r, v_d, v_r]; `None` without an FHA operating point.
    pub(crate) fn driving_start(&self) -> Option<[f64; 4]> {
        let (_, p) = self.solve().ok()?;
        let w = self.omega();
        let one = Some(self.c_1);
        let two = self.tank_2.map(|(_, c)| c / (self.n * self.n));
        let (c_d, c_r) = match self.direction {
            PowerDirection::Forward => (one, two),
            PowerDirection::Reverse => (two, one),
        };
        let v = |i: C, c: Option<f64>| c.map_or(0.0, |c| i.div(C(0.0, w * c)).1);
        Some([p.i_d.1, p.i_r.1, v(p.i_d, c_d), v(p.i_r, c_r)])
    }

    /// FHA result and phasors.
    fn solve(&self) -> Result<(ResonantFha, Phasors)> {
        self.check_reverse_step_up()?;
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
        let (fha, ph) = self.solve()?;
        let reverse = self.direction == PowerDirection::Reverse;
        // ZVS transition of the driving bridge (module docs): amplitude in driving-side units.
        let zvs = match self.zvs {
            Some(z) => {
                let (i_hat, v_drive) = if reverse {
                    (self.n * ph.i_d.abs(), self.v_2)
                } else {
                    (ph.i_d.abs(), self.v_1)
                };
                Some(zvs_transition(i_hat, fha.phi, self.f_sw, v_drive, &z)?)
            }
            None => None,
        };
        let switched = Switched {
            i_1_rms: fha.i_1_rms,
            i_2_rms: fha.i_2_rms,
            i_on: fha.i_switched,
            i_off: fha.i_turn_off,
            // Capacitive turn-on after an incomplete ZVS transition (inductive only).
            e_oss: zvs.filter(|_| fha.phi > 0.0).map_or(0.0, |z| z.e_on),
        };
        Ok(ResonantLosses {
            fha,
            switches: self.switch_losses(switches, t_j, &switched)?,
            zvs,
        })
    }

    /// Losses of the eight switches with the currents `s` at junction temperatures `t_j` (°C).
    pub(crate) fn switch_losses(
        &self,
        switches: &[MosfetParams],
        t_j: &[f64],
        s: &Switched,
    ) -> Result<Vec<ResonantSwitch>> {
        let reverse = self.direction == PowerDirection::Reverse;
        let mut out = Vec::with_capacity(RESONANT_SWITCHES);
        for (k, (fet, &t)) in switches.iter().zip(t_j).enumerate() {
            let primary = k < 4;
            let (i_winding, v) = if primary {
                (s.i_1_rms, self.v_1)
            } else {
                (s.i_2_rms, self.v_2)
            };
            let i_rms = i_winding / 2f64.sqrt();
            let driving = primary != reverse;
            let mut turn_on = None;
            let (i_on, i_off, sw) = if driving {
                // Turn-off loss for a forward current, hard turn-on loss for a forward
                // current at turn-on (capacitive operation, φ < 0); module docs.
                // The other switch of the leg (positions k and k ^ 1) is the freewheeling device.
                let other = switches.get(k ^ 1).map(MosfetParams::freewheel_kind);
                let e_on = fet.turn_on_energy(t, other)?;
                turn_on = is_hard_turn_on(s.i_on, s.i_off).then(|| fet.turn_on_basis(other));
                let (_, e_off) = fet.switching_energies(t)?;
                let e = e_off * s.i_off.max(0.0) + e_on * s.i_on.max(0.0);
                let hard = self.f_sw * e / fet.i_ref * (v / fet.v_ref);
                (s.i_on, s.i_off, hard + self.f_sw * s.e_oss)
            } else {
                (0.0, 0.0, 0.0)
            };
            out.push(ResonantSwitch {
                i_rms,
                i_turn_on: i_on,
                i_turn_off: i_off,
                turn_on,
                losses: Losses {
                    conduction: fet.conduction_loss(i_rms, t),
                    switching: sw,
                },
            });
        }
        if out
            .iter()
            .all(|s| s.losses.conduction.is_finite() && s.losses.switching.is_finite())
        {
            Ok(out)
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

    /// The heat sink carries the eight switches.
    pub(crate) fn check_heatsink(&self, heatsink: &SharedHeatsink) -> Result<()> {
        if heatsink.devices.len() == RESONANT_SWITCHES {
            return Ok(());
        }
        Err(Error::InvalidParameter(format!(
            "{} heat sink needs {RESONANT_SWITCHES} devices (primary, then secondary bridge), got {}",
            self.name,
            heatsink.devices.len()
        )))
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
        self.check_heatsink(heatsink)?;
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

pub(crate) fn check_len(name: &str, what: &str, len: usize) -> Result<()> {
    if len == RESONANT_SWITCHES {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "{name}: {what} needs {RESONANT_SWITCHES} values (one per switch), got {len}"
        )))
    }
}

/// Validates the switches and their junction temperatures (°C).
pub(crate) fn check_switches(name: &str, switches: &[MosfetParams], t_j: &[f64]) -> Result<()> {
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

/// Serde helper: a zero `c_oss` or `t_dead` (the default) is omitted, so that operating
/// points without the ZVS transition serialize as before.
pub(crate) fn is_zero(x: &f64) -> bool {
    *x == 0.0
}

/// Series resonant frequency 1/(2π·√(L·C)) in Hz of L (H) and C (F).
pub(crate) fn resonant_frequency(l: f64, c: f64) -> f64 {
    1.0 / (2.0 * PI * (l * c).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: f64, want: f64, rel: f64) {
        assert!(
            (got - want).abs() <= rel * want.abs(),
            "got {got:e}, want {want:e} (rel {rel:e})"
        );
    }

    fn zvs(c_oss: f64, t_dead: f64) -> ZvsTransition {
        ZvsTransition { c_oss, t_dead }
    }

    /// Reference case `zvs-transition` (v2.11.0 plan §2), f = 100 kHz, V = 400 V. Hand
    /// numbers from the formulas of the module docs, evaluated by a separate script and
    /// confirmed there by a direct time integration of the leg node voltage
    /// du/dt = Î·sin(φ − ωt)/(2·C_oss), clamped to [0, V] by the body diodes (2e5 steps over
    /// the dead time, agreement better than 1e-9 relative):
    /// - Î 10 A, φ 30°, C 500 pF, t_d 200 ns: I_off = 5 A, Q_req = 400 nC,
    ///   t_tr = 83.865043 ns, V_r = 0.
    /// - same, t_d 50 ns: Q = 243.15769 nC, V_r = 156.84231 V, E_on = 12.299755 µJ, four
    ///   driving switches 4.9199020 W.
    /// - Î 2 A, φ 10°, C 500 pF, t_d 200 ns: Q = 44.558241 nC, V_r = 355.44176 V,
    ///   E_on = 63.169422 µJ.
    /// - Î 2 A, φ 10°, C 100 pF, t_d 350 ns (> t_0 = 277.78 ns): Q(t_0) = 48.358424 nC,
    ///   ΔV_b = 16.383891 V, V_r = 174.59177 V, E_on = 3.0482286 µJ.
    /// - C 50 pF, t_d 350 ns: full swing at t_tr = 162.41456 ns, then the back-swing
    ///   V_r = 32.767781 V.
    #[test]
    fn zvs_transition_reference_values() {
        let (f, v) = (100e3, 400.0);
        let phi30 = 30f64.to_radians();
        let phi10 = 10f64.to_radians();

        let r = zvs_transition(10.0, phi30, f, v, &zvs(500e-12, 200e-9)).unwrap();
        close(10.0 * phi30.sin(), 5.0, 1e-12);
        close(r.q_required, 400e-9, 1e-12);
        close(r.t_transition.unwrap(), 83.865_043_09e-9, 1e-9);
        assert_eq!((r.v_residual, r.e_on), (0.0, 0.0));
        assert!(r.zvs_margin > 1.25 && !r.margin_within_fha_error);
        assert!(r.warning().is_none());

        let r = zvs_transition(10.0, phi30, f, v, &zvs(500e-12, 50e-9)).unwrap();
        close(r.q_available, 243.157_690_5e-9, 1e-9);
        close(r.v_residual, 156.842_309_5, 1e-9);
        close(r.e_on, 12.299_755_03e-6, 1e-9);
        close(4.0 * f * r.e_on, 4.919_902_012, 1e-9);
        assert!(r.t_transition.is_none());
        close(r.zvs_margin, 243.157_690_5e-9 / 400e-9, 1e-9);
        assert!(!r.margin_within_fha_error);

        let r = zvs_transition(2.0, phi10, f, v, &zvs(500e-12, 200e-9)).unwrap();
        close(r.q_available, 44.558_241_23e-9, 1e-9);
        close(r.v_residual, 355.441_758_8, 1e-9);
        close(r.e_on, 63.169_421_94e-6, 1e-9);

        let r = zvs_transition(2.0, phi10, f, v, &zvs(100e-12, 350e-9)).unwrap();
        close(r.q_available, 48.358_424_10e-9, 1e-9);
        // Back-swing ΔV_b = ΔV − (V − V_r) with ΔV = Q(t_0)/(2·C_oss) (a difference of two
        // values of order 10² V, hence rel 1e-8 on the 16 V result).
        close(
            r.q_available / 200e-12 - (400.0 - r.v_residual),
            16.383_890_64,
            1e-8,
        );
        close(r.v_residual, 174.591_770_2, 1e-9);
        close(r.e_on, 3.048_228_621e-6, 1e-9);
        assert!(r.t_transition.is_none());

        let r = zvs_transition(2.0, phi10, f, v, &zvs(50e-12, 350e-9)).unwrap();
        close(r.t_transition.unwrap(), 162.414_563_8e-9, 1e-9);
        close(r.v_residual, 32.767_781_28, 1e-9);
    }

    /// The warning band 0.75 < Q_avail/Q_req < 1.25: Î 10 A, φ 30°, C 500 pF; the swing of
    /// Q_req = 400 nC takes 83.87 ns, so t_d = 80 ns gives a margin just below 1 (warning),
    /// 50 ns 0.61 and 200 ns 2.2 (no warning). Capacitive operation (φ ≤ 0): no charge
    /// before the current reverses, V_r = V.
    #[test]
    fn zvs_margin_warning_and_capacitive_operation() {
        let (f, v) = (100e3, 400.0);
        let phi = 30f64.to_radians();
        let r = zvs_transition(10.0, phi, f, v, &zvs(500e-12, 80e-9)).unwrap();
        assert!(r.zvs_margin > 0.9 && r.zvs_margin < 1.0, "{}", r.zvs_margin);
        assert!(r.margin_within_fha_error);
        assert!(r.warning().unwrap().contains("mode 3"));
        assert!(r.v_residual > 0.0);

        let r = zvs_transition(10.0, -phi, f, v, &zvs(500e-12, 80e-9)).unwrap();
        assert_eq!((r.q_available, r.zvs_margin, r.v_residual), (0.0, 0.0, v));
        close(r.e_on, 500e-12 * v * v, 1e-15);
        assert!(r.t_transition.is_none());

        for bad in [
            zvs_transition(-1.0, phi, f, v, &zvs(500e-12, 80e-9)),
            zvs_transition(1.0, f64::NAN, f, v, &zvs(500e-12, 80e-9)),
            zvs_transition(1.0, phi, 0.0, v, &zvs(500e-12, 80e-9)),
            zvs_transition(1.0, phi, f, 0.0, &zvs(500e-12, 80e-9)),
            zvs_transition(1.0, phi, f, v, &zvs(0.0, 80e-9)),
            zvs_transition(1.0, phi, f, v, &zvs(500e-12, 0.0)),
        ] {
            assert!(matches!(bad, Err(Error::InvalidParameter(_))), "{bad:?}");
        }
        assert!(ZvsTransition::from_parts("x", 0.0, 1e-7).unwrap().is_none());
        assert!(ZvsTransition::from_parts("x", 1e-9, 0.0).unwrap().is_none());
        assert!(ZvsTransition::from_parts("x", 1e-9, 1e-7)
            .unwrap()
            .is_some());
        assert!(ZvsTransition::from_parts("x", -1e-9, 1e-7).is_err());
        assert!(ZvsTransition::from_parts("x", 1e-9, f64::INFINITY).is_err());
    }
}
