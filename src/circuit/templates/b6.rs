//! B6 inverter template with sine PWM.

use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};

use super::{check, prune_nodes, TemplateCircuit, TEMPLATE_R_OFF};
use crate::circuit::losses::{DeviceSpec, SwitchModel};
use crate::circuit::{Circuit, ElementKind, NodeId, Pwm, Waveform};
use crate::losses::{DiodeParams, IgbtParams};
use crate::topology::B6OperatingPoint;
use crate::{Error, Result};

/// Three-phase two-level inverter (B6) with IGBTs and antiparallel diodes on a split ideal DC
/// link (two sources V_dc/2, midpoint = ground), regular-sampled sine PWM per leg
/// ([`Pwm::sine`], no third harmonic) and a series R-L load per phase from the leg output to
/// the DC-link midpoint.
///
/// **Load choice.** An R-L load per phase (instead of sinusoidal current sources) keeps the
/// switching-frequency current ripple, which mode 1 neglects, and lets the steady state set
/// the current: Î = (m·V_dc/2)/|R + jωL|, φ = atan(ωL/R) for the fundamental. The star point
/// is tied to the midpoint, so the legs are decoupled (with an isolated star point the sum of
/// the three inductor currents would be constrained to zero, which the state-space form of
/// the shooting method does not allow). The device currents of a leg are the same in both
/// cases up to the zero-sequence part of the ripple. That part is overstated here: all three
/// legs use left-aligned pulses that start together at every carrier period, so their
/// switching-frequency ripples are largely in phase (common mode), and the midpoint connection
/// lets this zero-sequence ripple flow, which an isolated star point would block. The ripple
/// per phase, and with it the ripple-dependent part of the losses (valley/peak commutation
/// currents, ΔI²/12 in the RMS), is therefore larger than in a drive with an isolated star
/// point and centred pulses.
///
/// Netlist (nodes `p`, `n`, `sw_a`, `x_a`, …; elements in this order):
///
/// ```text
/// V_p: p → 0 (V_dc/2)    V_n: 0 → n (V_dc/2)
/// per leg k ∈ {a, b, c}:  T_k+: p → sw_k (IGBT)  T_k+.diode: sw_k → p
///                         T_k-: sw_k → n (IGBT)  T_k-.diode: n → sw_k
///                         L_k: sw_k → x_k (l)    R_k: x_k → 0 (r)
/// ```
///
/// Leg k modulates with angle `angle` − k·2π/3 (k = 0, 1, 2), the upper IGBT on during
/// [t_dead, d·T_sw) of each carrier period, the lower one during [d·T_sw + t_dead, T_sw). States: the
/// three phase currents (A, out of the leg). Devices (the order of
/// [`B6OperatingPoint::losses_coupled`]): index 2·k + s is the IGBT and 6 + 2·k + s the diode
/// of leg k and side s (0 = upper, 1 = lower). Period T = 1/f_out; f_sw must be an integer
/// multiple of f_out so that the gates are T-periodic.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct B6Template {
    /// DC-link voltage V_dc in V (finite, > 0).
    pub v_dc: f64,
    /// Modulation index m (dimensionless, 0 ≤ m < 1): phase-voltage amplitude m·V_dc/2.
    pub m: f64,
    /// Output (fundamental) frequency in Hz (finite, > 0).
    pub f_out: f64,
    /// Carrier frequency in Hz (finite, integer multiple of `f_out`).
    pub f_sw: f64,
    /// Dead time before each turn-on in s (0, or in [1e-6·T_sw, shortest on-time)).
    pub t_dead: f64,
    /// Load resistance per phase in Ω (finite, > 0).
    pub r: f64,
    /// Load inductance per phase in H (finite, > 0).
    pub l: f64,
    /// Modulation angle of leg a in rad (finite).
    pub angle: f64,
    /// IGBT model of all six switches.
    pub igbt: IgbtParams,
    /// Diode model of all six freewheeling diodes.
    pub diode: DiodeParams,
}

impl B6Template {
    /// Mode-3 circuit of the mode-1 operating point `op` at output frequency `f_out` (Hz):
    /// the R-L load that draws the fundamental Î at power factor cos φ from the phase voltage
    /// m·V_dc/2, |Z| = m·V_dc/(2·Î), R = |Z|·cos φ, ωL = |Z|·sin φ (ω = 2π·f_out). Needs
    /// Î > 0, 0 < m < 1 and 0 < cos φ < 1 (motor operation with a passive inductive load); no
    /// dead time, angle 0.
    pub fn from_operating_point(
        op: &B6OperatingPoint,
        f_out: f64,
        igbt: &IgbtParams,
        diode: &DiodeParams,
    ) -> Result<Self> {
        op.validate()?;
        check("i_peak", op.i_peak, true, "A")?;
        check("m", op.m, true, "")?;
        check("f_out", f_out, true, "Hz")?;
        if !(op.cos_phi > 0.0 && op.cos_phi < 1.0) {
            return Err(Error::InvalidParameter(format!(
                "cos_phi = {} must be in (0, 1) for a passive R-L load",
                op.cos_phi
            )));
        }
        let z = op.m * op.v_dc / (2.0 * op.i_peak);
        let sin_phi = (1.0 - op.cos_phi * op.cos_phi).sqrt();
        let t = Self {
            v_dc: op.v_dc,
            m: op.m,
            f_out,
            f_sw: op.f_sw,
            t_dead: 0.0,
            r: z * op.cos_phi,
            l: z * sin_phi / (TAU * f_out),
            angle: 0.0,
            igbt: igbt.clone(),
            diode: diode.clone(),
        };
        t.validate()?;
        Ok(t)
    }

    /// Checks the ranges stated on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        check("v_dc", self.v_dc, true, "V")?;
        check("f_out", self.f_out, true, "Hz")?;
        check("f_sw", self.f_sw, true, "Hz")?;
        check("t_dead", self.t_dead, false, "s")?;
        check("r", self.r, true, "Ω")?;
        check("l", self.l, true, "H")?;
        if !self.angle.is_finite() {
            return Err(Error::InvalidParameter("angle must be finite (rad)".into()));
        }
        if !(self.m.is_finite() && (0.0..1.0).contains(&self.m)) {
            return Err(Error::InvalidParameter(format!(
                "m = {} must be in [0, 1)",
                self.m
            )));
        }
        let ratio = self.f_sw / self.f_out;
        if !(ratio >= 1.0 && (ratio - ratio.round()).abs() <= 1e-9 * ratio) {
            return Err(Error::InvalidParameter(format!(
                "f_sw / f_out = {ratio} must be an integer >= 1"
            )));
        }
        self.igbt.validate()?;
        self.diode.validate()?;
        self.gate(0).validate("T_a+")?;
        self.gate(0).complement().validate("T_a-")
    }

    /// Upper-switch gate of leg `k`.
    fn gate(&self, k: usize) -> Pwm {
        Pwm {
            t_dead: self.t_dead,
            ..Pwm::sine(
                self.f_sw,
                self.m,
                self.f_out,
                self.angle - k as f64 * TAU / 3.0,
            )
        }
    }

    pub(super) fn build(&self, t_j: &[f64]) -> Result<TemplateCircuit> {
        let mut c = Circuit::new();
        let g = NodeId::GROUND;
        let p = c.add_node("p");
        let n = c.add_node("n");
        let half = Waveform::Dc {
            value: 0.5 * self.v_dc,
        };
        c.voltage_source("V_p", p, g, half.clone());
        c.voltage_source("V_n", g, n, half);
        let mut igbts: Vec<DeviceSpec> = Vec::new();
        let mut diodes: Vec<DeviceSpec> = Vec::new();
        // Fundamental of the averaged circuit for the initial guess.
        let w = TAU * self.f_out;
        let z = self.r.hypot(w * self.l);
        let phi = (w * self.l).atan2(self.r);
        let i_hat = self.m * self.v_dc / (2.0 * z);
        let mut x0 = Vec::new();
        for (k, leg) in ["a", "b", "c"].iter().enumerate() {
            let sw = c.add_node(&format!("sw_{leg}"));
            let x = c.add_node(&format!("x_{leg}"));
            let gate = self.gate(k);
            for (s, (name, nodes, gate)) in [
                (format!("T_{leg}+"), (p, sw), gate.clone()),
                (format!("T_{leg}-"), (sw, n), gate.complement()),
            ]
            .into_iter()
            .enumerate()
            {
                // The IGBT and its diode are separate thermal devices, each at its own T_j.
                let (tj_t, tj_d) = (t_j[2 * k + s], t_j[6 + 2 * k + s]);
                let (a, b) = nodes;
                let kind = ElementKind::Igbt {
                    r_on: self.igbt.r_ce(tj_t)?,
                    r_off: TEMPLATE_R_OFF,
                    v_ce0: self.igbt.v_ce0(tj_t)?,
                    gate,
                };
                c.add(&name, a, b, kind);
                let dn = format!("{name}.diode");
                let (r_f, v_f0) = (self.diode.r_f(tj_d)?, self.diode.v_f0(tj_d)?);
                c.diode(&dn, b, a, r_f, TEMPLATE_R_OFF, v_f0);
                igbts.push(DeviceSpec {
                    name: name.clone(),
                    switch: Some((name, SwitchModel::Igbt(self.igbt.clone()))),
                    diode: None,
                    v_commutation: Some(self.v_dc),
                    c_oss: 0.0,
                });
                diodes.push(DeviceSpec {
                    name: dn.clone(),
                    switch: None,
                    diode: Some((dn, self.diode.clone())),
                    v_commutation: Some(self.v_dc),
                    c_oss: 0.0,
                });
            }
            let i0 = i_hat * (self.angle - k as f64 * TAU / 3.0 - phi).sin();
            c.inductor(&format!("L_{leg}"), sw, x, self.l, i0);
            c.resistor(&format!("R_{leg}"), x, g, self.r);
            x0.push(i0);
        }
        prune_nodes(&mut c);
        igbts.extend(diodes);
        Ok(TemplateCircuit {
            circuit: c,
            devices: igbts,
            period: 1.0 / self.f_out,
            x0,
        })
    }
}
