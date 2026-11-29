//! DC-DC half-bridge template.

use serde::{Deserialize, Serialize};

use super::{check, leg_gates, prune_nodes, TemplateCircuit, TemplateDevice};
use crate::circuit::{Circuit, NodeId, Waveform};
use crate::{Error, Result};

/// Phase leg on a split ideal DC link (two sources V_dc/2, midpoint = ground) with a series
/// R-L load, optionally with a back-EMF source, from the switch node to the midpoint.
///
/// Netlist (nodes `p`, `n`, `sw`, `x`, `e`; elements in this order):
///
/// ```text
/// V_p: p → 0 (V_dc/2)    V_n: 0 → n (V_dc/2)    HS: p → sw    LS: sw → n
/// L: sw → x (l)    R: x → e (r)    V_emf: e → 0 (v_emf, only if v_emf ≠ 0, else R ends at 0)
/// ```
///
/// State: the load current (A, sw → x, positive out of the switch node). Devices: 0 = `HS`,
/// 1 = `LS` (elements as in [`TemplateDevice`]). Gates: HS on during [t_dead, D·T), LS during
/// [D·T + t_dead, T). Period T = 1/f_sw.
///
/// The mode-1 [`crate::topology::HalfBridgeOperatingPoint`] (inductor into an output held at
/// V_out, average current I of either sign) maps to
/// [`super::BuckTemplate::from_half_bridge_operating_point`] instead: a current-sink output
/// fixes I independent of the switch drops, an R-L-EMF load would not.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HalfBridgeTemplate {
    /// DC-link voltage V_dc in V (finite, > 0); the rails are at ±V_dc/2.
    pub v_dc: f64,
    /// High-side duty cycle (dimensionless, 0 < D < 1), on-time first in the period.
    pub duty: f64,
    /// Switching frequency in Hz (finite, > 0).
    pub f_sw: f64,
    /// Dead time before each turn-on in s (0, or in [1e-6·T, shortest on-time)); > 0 needs an
    /// antiparallel diode in both positions.
    pub t_dead: f64,
    /// Load resistance in Ω (finite, > 0).
    pub r: f64,
    /// Load inductance in H (finite, > 0).
    pub l: f64,
    /// Back-EMF of the load in V (finite), v(e) against the midpoint.
    pub v_emf: f64,
    /// High-side device (a switch).
    pub high_side: TemplateDevice,
    /// Low-side device (a switch).
    pub low_side: TemplateDevice,
}

impl HalfBridgeTemplate {
    /// Checks the ranges stated on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        check("v_dc", self.v_dc, true, "V")?;
        check("f_sw", self.f_sw, true, "Hz")?;
        check("t_dead", self.t_dead, false, "s")?;
        check("r", self.r, true, "Ω")?;
        check("l", self.l, true, "H")?;
        check("v_emf", self.v_emf.abs(), false, "V")?;
        if !(self.duty > 0.0 && self.duty < 1.0) {
            return Err(Error::InvalidParameter(format!(
                "duty = {} must be in (0, 1)",
                self.duty
            )));
        }
        for d in [&self.high_side, &self.low_side] {
            if matches!(d, TemplateDevice::Diode(_)) {
                return Err(Error::InvalidParameter(
                    "half-bridge devices must be switches, not diodes".into(),
                ));
            }
            d.validate()?;
        }
        if self.t_dead > 0.0 && !(self.high_side.has_diode() && self.low_side.has_diode()) {
            return Err(Error::InvalidParameter(
                "t_dead > 0 needs an antiparallel (body) diode in both positions".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn build(&self, t_j: &[f64]) -> Result<TemplateCircuit> {
        let mut c = Circuit::new();
        let g = NodeId::GROUND;
        let p = c.add_node("p");
        let n = c.add_node("n");
        let sw = c.add_node("sw");
        let x = c.add_node("x");
        let e = c.add_node("e");
        let half = Waveform::Dc {
            value: 0.5 * self.v_dc,
        };
        let (hs_gate, ls_gate) = leg_gates(self.f_sw, self.duty, self.t_dead);
        c.voltage_source("V_p", p, g, half.clone());
        c.voltage_source("V_n", g, n, half);
        let hs = self
            .high_side
            .add(&mut c, "HS", (p, sw), &hs_gate, t_j[0], self.v_dc)?;
        let ls = self
            .low_side
            .add(&mut c, "LS", (sw, n), &ls_gate, t_j[1], self.v_dc)?;
        // Averaged circuit: I = ((D − ½)·V_dc − v_emf)/R, ripple V_dc·D·(1 − D)/(L·f_sw).
        let i = ((self.duty - 0.5) * self.v_dc - self.v_emf) / self.r;
        let ripple = self.v_dc * self.duty * (1.0 - self.duty) / (self.l * self.f_sw);
        let i_v = i - 0.5 * ripple;
        c.inductor("L", sw, x, self.l, i_v);
        if self.v_emf != 0.0 {
            c.resistor("R", x, e, self.r);
            c.voltage_source("V_emf", e, g, Waveform::Dc { value: self.v_emf });
        } else {
            c.resistor("R", x, g, self.r);
        }
        prune_nodes(&mut c);
        Ok(TemplateCircuit {
            circuit: c,
            devices: vec![hs, ls],
            period: 1.0 / self.f_sw,
            x0: vec![i_v],
        })
    }
}
