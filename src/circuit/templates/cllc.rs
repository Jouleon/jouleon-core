//! CLLC resonant converter template (simulation modes 2 and 3).

use serde::{Deserialize, Serialize};

use super::resonant::{validate, Spec, RESONANT_SNUBBER_REL};
use super::{TemplateCircuit, TemplateDevice};
use crate::topology::CllcOperatingPoint;
use crate::Result;

/// Mode-2/3 circuit of the symmetric bidirectional CLLC resonant converter between two ideal
/// DC sources (mode-1 model: [`crate::topology::cllc`]).
///
/// Netlist (nodes `in`, `a`, `b`, `x`, `c`, `y`, `d`, `out`, `out_n`, `s`, numbered in this
/// order of first appearance; elements in this order):
///
/// ```text
/// V_1: in → 0 (v_in)
/// P_a+: in → a   P_a-: a → 0   P_b+: in → b   P_b-: b → 0         (primary bridge)
/// C_r1: a → x (c_r1)
/// T: x → b (winding 1, dot at x, N_1 = n, L_σ1 = l_r1, R = 0, L_m = l_m)
/// T.2: c → y (winding 2, dot at c, N_2 = 1, L_σ2 = l_r2, R = 0)
/// C_r2: y → d (c_r2)
/// S_c+: out → c  S_c-: c → out_n  S_d+: out → d  S_d-: d → out_n  (secondary bridge)
/// C_sn: c → s, R_sn: s → d (forward) or C_sn: a → s, R_sn: s → b (reverse)
/// V_2: out → out_n (v_out)
/// ```
///
/// The resonant inductances are the winding leakages, so the circuit is the T network of the
/// mode-1 model. The **driving bridge** (primary forward, secondary reverse) has gated
/// switches, 50 % duty: `P_a+`, `P_b-` (or `S_c+`, `S_d-`) on during [t_dead, T/2), the other
/// diagonal during [T/2 + t_dead, T). The **receiving bridge** rectifies synchronously: each
/// position is an ideal diode (anode at the source, V_F0 = 0, r_on = R_DS(on)(T_j) of its
/// MOSFET), i.e. a synchronous rectifier with perfect timing; its loss is the channel
/// conduction loss.
///
/// **Snubber** (numerical): with all four rectifier diodes off, the winding current would have
/// to flow through their off-state resistance, a stiff L/R_off mode that the trapezoidal rule
/// does not damp (the diodes chatter). C_sn = `k_snubber`·C_r1 referred to the receiving side
/// (n²·k·C_r1 forward, k·C_r1 reverse) with R_sn = √(L_eff/C_sn) across the receiving bridge
/// carries it instead; L_eff is the inductance seen at the bridge terminals with the driving
/// bridge shorted. Physically it stands for the output capacitance of the rectifier switches.
/// It delays each rectifier commutation by about √(2·C_sn·2V/(di/dt)) and dissipates about
/// 4·f_sw·C_sn·V² in R_sn (V the receiving DC voltage); both vanish with `k_snubber` → 0,
/// at the price of a stiffer circuit (smaller steps). The power deviation grows with
/// √`k_snubber` (the commutation delay) times the sensitivity (f/P)·dP/df of the operating
/// point to the tank: for the symmetric tank L_r = 30e-6 H, C_r = 37.5e-9 F, L_m = 150e-6 H
/// at 400 V → 380 V, 162 kHz ((f/P)·dP/df ≈ −33, above resonance) the ideal-device power is
/// about 21 %, 7 % and 3.7 % above the snubber-free value for k = 1e-3,
/// [`RESONANT_SNUBBER_REL`] = 1e-4 (the default) and 3e-5 (`tests/resonant_converters.rs`);
/// below resonance, where the power is insensitive, the deviation is small. Lower `k_snubber` where accuracy at a sensitive point matters.
///
/// Steady state: use [`super::RESONANT_SS_TOL`] as `ss_tol` (see there).
///
/// Devices: one per switch position in [`super::resonant::RESONANT_SWITCH_NAMES`] order
/// (MOSFET or resistive switch; a body diode in every position for t_dead > 0); the energies
/// scale at V_1 (primary) and V_2 (secondary). The operating point's `c_oss` goes to the
/// [`crate::circuit::losses::DeviceSpec::c_oss`] of the driving bridge: with dead time, a
/// turn-on after an incomplete swing (body-diode charge Q_d < 2·C_oss·V) costs C_oss·V_r²
/// (the operating point's `t_dead` is for mode 1; the circuit uses this template's
/// `t_dead`). States: C_r1, the two winding currents, C_r2,
/// C_sn; the initial guess is the FHA solution at t = 0 (zero where the FHA has none).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CllcTemplate {
    /// Mode-1 operating point the circuit is built for (SI units), including the power
    /// direction.
    pub operating_point: CllcOperatingPoint,
    /// Dead time before each turn-on of the driving bridge in s (0, or in [1e-6·T, T/2)); > 0
    /// needs a body diode in every position.
    pub t_dead: f64,
    /// Snubber capacitance across the receiving bridge, referred to the primary, as a
    /// fraction of C_r1 (dimensionless, finite, > 0; see the type docs).
    pub k_snubber: f64,
    /// One device per switch position (primary bridge, then secondary bridge), exactly
    /// [`crate::topology::RESONANT_SWITCHES`].
    pub devices: Vec<TemplateDevice>,
}

impl CllcTemplate {
    /// The template of the mode-1 operating point `op` with `devices` (one per switch
    /// position): no dead time, `k_snubber` = [`RESONANT_SNUBBER_REL`].
    ///
    /// # Errors
    ///
    /// Those of [`Self::validate`].
    pub fn from_operating_point(
        op: &CllcOperatingPoint,
        devices: Vec<TemplateDevice>,
    ) -> Result<Self> {
        let t = Self {
            operating_point: *op,
            t_dead: 0.0,
            k_snubber: RESONANT_SNUBBER_REL,
            devices,
        };
        t.validate()?;
        Ok(t)
    }

    /// Checks the operating point ([`CllcOperatingPoint::validate`]), `t_dead`, `k_snubber`,
    /// the device count and the devices ([`crate::Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        let op = &self.operating_point;
        op.validate()?;
        validate("CLLC", op.f_sw, self.t_dead, self.k_snubber, &self.devices)
    }

    /// The circuit at junction temperatures `t_j` (°C, one per device).
    pub(super) fn build(&self, t_j: &[f64]) -> Result<TemplateCircuit> {
        let op = &self.operating_point;
        Spec {
            name: "CLLC",
            v_1: op.v_in,
            v_2: op.v_out,
            n: op.n,
            c_1: ("C_r1", op.c_r1),
            l_1: op.l_r1,
            c_2: Some(("C_r2", op.c_r2)),
            l_2: op.l_r2,
            l_m: op.l_m,
            f_sw: op.f_sw,
            direction: op.direction,
            t_dead: self.t_dead,
            c_oss: op.c_oss,
            k_snubber: self.k_snubber,
            devices: &self.devices,
            start: op.tank()?.start_state().ok(),
        }
        .build(t_j)
    }
}
