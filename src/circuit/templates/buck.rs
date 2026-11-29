//! Buck converter template.

use serde::{Deserialize, Serialize};

use super::{check, leg_gates, prune_nodes, TemplateCircuit, TemplateDevice};
use crate::circuit::{Circuit, NodeId, Waveform};
use crate::losses::MosfetParams;
use crate::topology::{BuckOperatingPoint, HalfBridgeOperatingPoint};
use crate::{Error, Result};

/// Load of a [`BuckTemplate`] across the output.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum BuckLoad {
    /// Resistor `r` in Ω (finite, > 0).
    Resistor { r: f64 },
    /// Constant current sink `i` in A (finite) from the output to ground.
    CurrentSink { i: f64 },
}

/// Buck converter: input source, high-side switch, low-side switch or diode, inductor with
/// series resistance, output capacitor with ESR, load.
///
/// Netlist (nodes `in`, `sw`, `x`, `out`, `c`; elements in this order):
///
/// ```text
/// V_in: in → 0 (v_in)     HS: in → sw (drain/collector at in)     LS: sw → 0
/// L: sw → x (l)    R_L: x → out (r_l, only if r_l > 0, else L ends at out)
/// ESR: out → c (esr, only if esr > 0)    C: c → 0 (c_out; at out without ESR)
/// R_load: out → 0  or  I_load: current source out → 0 (sink)
/// ```
///
/// Device elements as in [`TemplateDevice`]: `HS`, `HS.body` (MOSFET body diode, anode sw);
/// a diode low side is the element `LS` with anode 0, cathode sw. States: inductor current
/// (A, sw → x), capacitor voltage (V). Devices: 0 = `HS`, 1 = `LS`. Gates: HS on during
/// [t_dead, D·T) of every period, LS (if a switch) during [D·T + t_dead, T). Period
/// T = 1/f_sw.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuckTemplate {
    /// Input voltage in V (finite, > 0).
    pub v_in: f64,
    /// High-side duty cycle (dimensionless, 0 < D < 1), on-time first in the period.
    pub duty: f64,
    /// Switching frequency in Hz (finite, > 0).
    pub f_sw: f64,
    /// Dead time before each turn-on in s (0, or in [1e-6·T, shortest on-time)); > 0 needs an
    /// antiparallel diode in both positions.
    pub t_dead: f64,
    /// Inductance in H (finite, > 0).
    pub l: f64,
    /// Inductor series resistance in Ω (finite, ≥ 0).
    pub r_l: f64,
    /// Output capacitance in F (finite, > 0).
    pub c_out: f64,
    /// Capacitor ESR in Ω (finite, ≥ 0).
    pub esr: f64,
    /// Load across the output.
    pub load: BuckLoad,
    /// High-side device (not a diode).
    pub high_side: TemplateDevice,
    /// Low-side device (a diode gives an asynchronous buck).
    pub low_side: TemplateDevice,
}

impl BuckTemplate {
    /// Mode-3 circuit of the mode-1 operating point `op` (ideal CCM synchronous buck):
    /// D = V_out/V_in, L = (V_in − V_out)·D/(ΔI·f_sw) so that the ideal ripple is ΔI, constant
    /// current sink I_out as load (so the inductor average is I_out exactly), output capacitor
    /// `c_out` (F) without ESR, R_L = 0, no dead time, MOSFETs `hs`, `ls` without body diodes.
    /// Needs ΔI > 0 (Erickson & Maksimović, *Fundamentals of Power Electronics*, 3rd ed., ch. 2).
    pub fn from_operating_point(
        op: &BuckOperatingPoint,
        c_out: f64,
        hs: &MosfetParams,
        ls: &MosfetParams,
    ) -> Result<Self> {
        op.validate()?;
        check("i_ripple", op.i_ripple, true, "A")?;
        let d = op.duty();
        let mosfet = |p: &MosfetParams| TemplateDevice::Mosfet {
            params: p.clone(),
            body_diode: None,
        };
        let t = Self {
            v_in: op.v_in,
            duty: d,
            f_sw: op.f_sw,
            t_dead: 0.0,
            l: (op.v_in - op.v_out) * d / (op.i_ripple * op.f_sw),
            r_l: 0.0,
            c_out,
            esr: 0.0,
            load: BuckLoad::CurrentSink { i: op.i_out },
            high_side: mosfet(hs),
            low_side: mosfet(ls),
        };
        t.validate()?;
        Ok(t)
    }

    /// Mode-3 circuit of the mode-1 half-bridge operating point `op` (rail 0…V_dc, inductor
    /// into an output at V_out, signed average current I, ripple ΔI > 0): a synchronous buck
    /// from V_dc with D = V_out/V_dc, L = V_dc·D·(1 − D)/(ΔI·f_sw), output capacitor `c_out`
    /// (F) and a current sink I (negative I: the sink delivers, boost mode), MOSFETs `hs`,
    /// `ls` without body diodes, no dead time. The current sink makes the inductor average I
    /// exactly, whatever the switch drops (volt-second balance, Erickson & Maksimović, 3rd ed.,
    /// ch. 2).
    pub fn from_half_bridge_operating_point(
        op: &HalfBridgeOperatingPoint,
        c_out: f64,
        hs: &MosfetParams,
        ls: &MosfetParams,
    ) -> Result<Self> {
        op.validate()?;
        check("i_ripple", op.i_ripple, true, "A")?;
        let buck = BuckOperatingPoint {
            v_in: op.v_dc,
            v_out: op.v_out,
            i_out: 0.0,
            i_ripple: op.i_ripple,
            f_sw: op.f_sw,
        };
        let t = Self {
            load: BuckLoad::CurrentSink { i: op.i_l_avg },
            ..Self::from_operating_point(&buck, c_out, hs, ls)?
        };
        t.validate()?;
        Ok(t)
    }

    /// Checks the ranges stated on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        check("v_in", self.v_in, true, "V")?;
        check("f_sw", self.f_sw, true, "Hz")?;
        check("t_dead", self.t_dead, false, "s")?;
        check("l", self.l, true, "H")?;
        check("r_l", self.r_l, false, "Ω")?;
        check("c_out", self.c_out, true, "F")?;
        check("esr", self.esr, false, "Ω")?;
        if !(self.duty > 0.0 && self.duty < 1.0) {
            return Err(Error::InvalidParameter(format!(
                "duty = {} must be in (0, 1)",
                self.duty
            )));
        }
        match self.load {
            BuckLoad::Resistor { r } => check("load.r", r, true, "Ω")?,
            BuckLoad::CurrentSink { i } => check("load.i", i.abs(), false, "A")?,
        }
        if matches!(self.high_side, TemplateDevice::Diode(_)) {
            return Err(Error::InvalidParameter(
                "the buck high side must be a switch, not a diode".into(),
            ));
        }
        self.high_side.validate()?;
        self.low_side.validate()?;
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
        let n_in = c.add_node("in");
        let sw = c.add_node("sw");
        let x = c.add_node("x");
        let out = c.add_node("out");
        let n_c = c.add_node("c");
        let (hs_gate, ls_gate) = leg_gates(self.f_sw, self.duty, self.t_dead);
        c.voltage_source("V_in", n_in, g, Waveform::Dc { value: self.v_in });
        let hs = self
            .high_side
            .add(&mut c, "HS", (n_in, sw), &hs_gate, t_j[0], self.v_in)?;
        let ls = self
            .low_side
            .add(&mut c, "LS", (sw, g), &ls_gate, t_j[1], self.v_in)?;
        // Averaged ideal circuit for the initial guess: V = D·V_in − I·R_L.
        let (v, i) = match self.load {
            BuckLoad::Resistor { r } => {
                let v = self.duty * self.v_in * r / (r + self.r_l);
                (v, v / r)
            }
            BuckLoad::CurrentSink { i } => (self.duty * self.v_in - i * self.r_l, i),
        };
        let ripple = (self.v_in - v).max(0.0) * self.duty / (self.l * self.f_sw);
        let mut i_v = i - 0.5 * ripple;
        if matches!(self.low_side, TemplateDevice::Diode(_)) {
            i_v = i_v.max(0.0);
        }
        if self.r_l > 0.0 {
            c.inductor("L", sw, x, self.l, i_v);
            c.resistor("R_L", x, out, self.r_l);
        } else {
            c.inductor("L", sw, out, self.l, i_v);
        }
        if self.esr > 0.0 {
            c.resistor("ESR", out, n_c, self.esr);
            c.capacitor("C", n_c, g, self.c_out, v);
        } else {
            c.capacitor("C", out, g, self.c_out, v);
        }
        match self.load {
            BuckLoad::Resistor { r } => c.resistor("R_load", out, g, r),
            BuckLoad::CurrentSink { i } => {
                c.current_source("I_load", out, g, Waveform::Dc { value: i })
            }
        };
        // Nodes x (without R_L) and c (without ESR) may be unused: remove them.
        prune_nodes(&mut c);
        Ok(TemplateCircuit {
            circuit: c,
            devices: vec![hs, ls],
            period: 1.0 / self.f_sw,
            x0: vec![i_v, v],
        })
    }
}
