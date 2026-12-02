//! Flyback converter template (simulation modes 2 and 3).

use serde::{Deserialize, Serialize};

use super::{check, TemplateCircuit, TemplateDevice};
use crate::circuit::{Circuit, NodeId, Pwm, TransformerWinding, Waveform};
use crate::losses::{DiodeParams, MosfetParams};
use crate::topology::{FlybackMode, FlybackOperatingPoint};
use crate::{Error, Result};

/// Part of the leakage inductance put on the secondary winding (referred to the primary),
/// dimensionless. The transformer element needs L_σ > 0 on every winding; the clamp loss
/// depends on the total leakage referred to the primary only (module docs of
/// [`crate::topology::flyback`]), so the split does not change the model.
pub const FLYBACK_SECONDARY_LEAKAGE_SHARE: f64 = 1e-3;

/// Mode-2/3 circuit of the flyback converter in CCM.
///
/// Netlist (nodes `in`, `d`, `cl`, `s`, `out`; elements in this order):
///
/// ```text
/// V_in: in → 0 (v_in)
/// T: winding 1 in (dot) → d, N_1 = n, L_σ1 = (1 − ε)·L_lk;  T.2: winding 2 0 (dot) → s,
///    N_2 = 1, L_σ2 = ε·L_lk/n² (ε = FLYBACK_SECONDARY_LEAKAGE_SHARE); L_m referred to
///    winding 1
/// S: d → 0 (primary switch, gate on during [0, D·T))
/// D_cl: d → cl (ideal clamp diode)    V_cl: cl → in (v_clamp)
/// D: s → out (rectifier element D, anode s; a MOSFET rectifier is its
///    `DiodeParams::synchronous_rectifier` equivalent)
/// C: out → 0 (c_out)    I_load: current sink out → 0 (i_out)
/// ```
///
/// The RCD clamp is modelled with a constant clamp voltage (clamp capacitor ≫, its resistor
/// dissipating what the source `V_cl` absorbs: the clamp loss is −(average power of `V_cl`)).
/// The constant-current load makes the average rectifier current I_out exactly. Devices:
/// 0 = `S` (switching energies scaled at V_in + V_cl), 1 = `D` (recovery scaled at
/// V_in/n + V_out). States: winding currents of `T`, `T.2` (A, into the dots), capacitor
/// voltage (V). Period T = 1/f_sw.
///
/// The duty cycle is the mode-1 value ([`FlybackOperatingPoint::waveforms`], including the
/// leakage divider). Only CCM is supported: in DCM the idle magnetizing current rings in
/// loops of off-state elements, which the trapezoidal engine does not resolve
/// ([`Error::Unsupported`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlybackTemplate {
    /// Mode-1 operating point the circuit is built for (SI units; l_lk > 0 here).
    pub operating_point: FlybackOperatingPoint,
    /// Output capacitance in F (finite, > 0).
    pub c_out: f64,
    /// Devices: [primary switch (not a diode), rectifier].
    pub devices: Vec<TemplateDevice>,
}

impl FlybackTemplate {
    /// The template of the mode-1 operating point `op` with the output capacitor `c_out`
    /// (F), the primary MOSFET `switch` (no body diode) and the rectifier `rectifier`.
    ///
    /// # Errors
    ///
    /// Those of [`Self::validate`].
    pub fn from_operating_point(
        op: &FlybackOperatingPoint,
        c_out: f64,
        switch: &MosfetParams,
        rectifier: &DiodeParams,
    ) -> Result<Self> {
        let t = Self {
            operating_point: *op,
            c_out,
            devices: vec![
                TemplateDevice::Mosfet {
                    params: switch.clone(),
                    body_diode: None,
                },
                TemplateDevice::Diode(rectifier.clone()),
            ],
        };
        t.validate()?;
        Ok(t)
    }

    /// Checks the template: a valid operating point with l_lk > 0 (H) in CCM, c_out > 0 (F),
    /// two devices: a switch, then a diode ([`Error::InvalidParameter`]);
    /// [`Error::Unsupported`] for DCM.
    pub fn validate(&self) -> Result<()> {
        let op = &self.operating_point;
        let w = op.waveforms()?;
        check("c_out", self.c_out, true, "F")?;
        if op.l_lk <= 0.0 {
            return Err(Error::InvalidParameter(
                "the flyback circuit template needs a leakage inductance l_lk > 0 H (the \
                 transformer element has a leakage on every winding)"
                    .into(),
            ));
        }
        if w.mode == FlybackMode::Discontinuous {
            return Err(Error::Unsupported(
                "flyback in discontinuous conduction mode in the switching / shooting modes \
                 (the idle magnetizing current rings in off-state loops); use the analytic \
                 mode or a smaller L_m·f_sw / larger load"
                    .into(),
            ));
        }
        if self.devices.len() != 2 {
            return Err(Error::InvalidParameter(format!(
                "the flyback template needs 2 devices (switch, rectifier), got {}",
                self.devices.len()
            )));
        }
        if matches!(self.devices[0], TemplateDevice::Diode(_)) {
            return Err(Error::InvalidParameter(
                "the flyback primary switch must be a switch, not a diode".into(),
            ));
        }
        if !matches!(self.devices[1], TemplateDevice::Diode(_)) {
            return Err(Error::InvalidParameter(
                "the flyback rectifier must be a diode (a MOSFET as its \
                 DiodeParams::synchronous_rectifier equivalent)"
                    .into(),
            ));
        }
        self.devices.iter().try_for_each(TemplateDevice::validate)
    }

    /// The circuit at junction temperatures `t_j` (°C, one per device).
    pub(super) fn build(&self, t_j: &[f64]) -> Result<TemplateCircuit> {
        let op = &self.operating_point;
        let w = op.waveforms()?;
        let n = op.n;
        let eps = FLYBACK_SECONDARY_LEAKAGE_SHARE;
        let mut c = Circuit::new();
        let g = NodeId::GROUND;
        let n_in = c.add_node("in");
        let d = c.add_node("d");
        let cl = c.add_node("cl");
        let s = c.add_node("s");
        let out = c.add_node("out");
        c.voltage_source("V_in", n_in, g, Waveform::Dc { value: op.v_in });
        let mut w2 = TransformerWinding::new(g, s, 1.0, 0.0, eps * op.l_lk / (n * n));
        // At t = 0 the leakage is reset (primary current 0) and the rectifier carries the
        // magnetizing valley current n·I_v.
        w2.i0 = n * w.i_valley;
        let w1 = TransformerWinding::new(n_in, d, n, 0.0, (1.0 - eps) * op.l_lk);
        c.transformer("T", op.l_m, &[w1, w2], None);
        let gate = Pwm::new(op.f_sw, w.duty);
        let sw = self.devices[0].add(&mut c, "S", (d, g), &gate, t_j[0], op.v_in + op.v_clamp)?;
        c.diode("D_cl", d, cl, 0.0, super::TEMPLATE_R_OFF, 0.0);
        c.voltage_source("V_cl", cl, n_in, Waveform::Dc { value: op.v_clamp });
        let rect =
            self.devices[1].add(&mut c, "D", (out, s), &gate, t_j[1], op.v_in / n + op.v_out)?;
        c.capacitor("C", out, g, self.c_out, op.v_out);
        c.current_source("I_load", out, g, Waveform::Dc { value: op.i_out });
        Ok(TemplateCircuit {
            circuit: c,
            devices: vec![sw, rect],
            period: 1.0 / op.f_sw,
            x0: vec![0.0, n * w.i_valley, op.v_out],
        })
    }
}
