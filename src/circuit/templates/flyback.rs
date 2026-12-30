//! Flyback converter template (simulation modes 2 and 3).

use serde::{Deserialize, Serialize};

use super::{add_energy, check, TemplateCircuit, TemplateDevice, TemplateWinding};
use crate::circuit::losses::{CircuitLosses, ElementLosses};
use crate::circuit::{Circuit, NodeId, Pwm, SwitchingResult, TransformerWinding, Waveform};
use crate::losses::turn_on::is_hard_turn_on;
use crate::losses::{DiodeParams, MosfetParams, T_J_RISE};
use crate::topology::FlybackOperatingPoint;
use crate::{Error, Result};

/// Part of the leakage inductance put on the secondary winding (referred to the primary),
/// dimensionless. The transformer element needs L_σ > 0 on every winding; the clamp loss
/// depends on the total leakage referred to the primary only (module docs of
/// [`crate::topology::flyback`]), so the split does not change the model.
pub const FLYBACK_SECONDARY_LEAKAGE_SHARE: f64 = 1e-3;

/// Mode-2/3 circuit of the flyback converter (CCM or DCM).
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
/// leakage divider and, in CCM, the turn-on commutation t_c), in CCM and in DCM. In DCM the idle interval (switch, clamp and rectifier
/// off) leaves both windings in loops of off-state elements only; the switching engine treats
/// them as stiff off-state loops (quasi-static, module docs of `circuit::switching`), so the
/// magnetizing current stays at its quasi-static value V/r_off instead of ringing (the
/// output capacitance of the switch, which would ring with L_m in a real converter, is not
/// modelled). With the current-sink load the DCM output voltage follows from the energy
/// balance ½·L_m·I_pk²·f_sw = (V_out + rectifier drop)·I_out.
///
/// The ideal switch commutates through the leakage at zero current, so the waveforms show no turn-on energy
/// and no recovery. `simulate_periodic` adds both from the simulated rectifier current at the turn-on, and the
/// energy of [`FlybackOperatingPoint::c_oss`], with the model of [`crate::topology::flyback`] ("Losses").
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

    /// Checks the template: a valid operating point with l_lk > 0 (H), c_out > 0 (F), two
    /// devices: a switch, then a diode ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        let op = &self.operating_point;
        op.waveforms()?;
        check("c_out", self.c_out, true, "F")?;
        if op.l_lk <= 0.0 {
            return Err(Error::InvalidParameter(
                "the flyback circuit template needs a leakage inductance l_lk > 0 H (the \
                 transformer element has a leakage on every winding)"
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

    /// The two windings `T` (primary) and `T.2` (secondary) of the template circuit of `op`:
    /// N_1 = n, L_σ1 = (1 − ε)·L_lk; N_2 = 1, L_σ2 = ε·L_lk/n² (ε =
    /// [`FLYBACK_SECONDARY_LEAKAGE_SHARE`], the total leakage referred to the primary stays
    /// L_lk); start currents 0 A (primary, the leakage is reset) and n·I_on (secondary: at
    /// the switch turn-on the rectifier carries the magnetizing current
    /// [`crate::topology::FlybackWaveforms::i_m_turn_on`] of
    /// [`FlybackOperatingPoint::waveforms`] referred to the secondary, 0 in DCM).
    ///
    /// # Errors
    ///
    /// Those of [`FlybackOperatingPoint::waveforms`].
    pub fn windings(op: &FlybackOperatingPoint) -> Result<[TemplateWinding; 2]> {
        let w = op.waveforms()?;
        let n = op.n;
        let eps = FLYBACK_SECONDARY_LEAKAGE_SHARE;
        Ok([
            TemplateWinding {
                turns: n,
                l_leak: (1.0 - eps) * op.l_lk,
                i0: 0.0,
            },
            TemplateWinding {
                turns: 1.0,
                l_leak: eps * op.l_lk / (n * n),
                i0: n * w.i_m_turn_on,
            },
        ])
    }

    /// Gate signal of the primary switch `S` for `op`: on during [0, D·T) with the duty of
    /// [`FlybackOperatingPoint::waveforms`] (including the leakage divider), T = 1/f_sw.
    ///
    /// # Errors
    ///
    /// Those of [`FlybackOperatingPoint::waveforms`].
    pub fn gate(op: &FlybackOperatingPoint) -> Result<Pwm> {
        Ok(Pwm::new(op.f_sw, op.waveforms()?.duty))
    }

    /// Adds the turn-on energy of the switch, the energy of its output capacitance and the recovery of the
    /// rectifier (type docs) of one period of the waveforms `w` of `tc` at `t_j` (°C) to the losses.
    pub(super) fn add_commutation_losses(
        &self,
        tc: &TemplateCircuit,
        w: &SwitchingResult,
        t_j: &[f64],
        losses: &mut CircuitLosses,
        elements: &mut [ElementLosses],
    ) -> Result<()> {
        let op = &self.operating_point;
        let current = |name: &str| {
            let k = tc.circuit.elements.iter().position(|e| e.name == name);
            k.map(|k| &w.element_currents[k])
                .ok_or_else(|| Error::InvalidParameter(format!("flyback: no element {name}")))
        };
        // The rectifier current at the turn-on (t = 0) is n·I_on in CCM and about 0 in DCM. While the
        // switch takes it over, the magnetizing current falls by n·V_out·t_c/L_m to I_v
        // (`topology::flyback`, "CCM").
        let i_d = current("D")?;
        let i_rect = w.value_at(i_d, 0.0).max(0.0);
        let ccm = i_rect > 1e-6 * i_d.iter().copied().fold(0.0, f64::max);
        let v_r = op.n * op.v_out;
        let i_on = i_rect / op.n / (1.0 + v_r * op.l_lk / (op.l_m * (op.v_in + v_r)));
        if let Some((name, model)) = &tc.devices[0].switch {
            let i_off = current(name)?.iter().copied().fold(0.0, f64::max);
            let e_off = model.turn_off_energy(i_off, op.v_in + op.v_clamp, t_j[0])?;
            let mut e = op.capacitive_energy(ccm, e_off);
            if ccm {
                let (i_ref, v_ref) = model.reference_point();
                let kind = tc.devices[1].freewheel_kind();
                let e_ref = model.turn_on_energy(i_ref, v_ref, T_J_RISE, kind)?;
                losses.devices[0].turn_on =
                    (model.turn_on_basis(kind)).filter(|_| is_hard_turn_on(i_on, i_off));
                e += op.turn_on_factor(e_ref, i_ref, v_ref, i_on)?
                    * model.turn_on_energy(i_on, op.v_turn_on(true), t_j[0], kind)?;
            }
            add_energy(losses, elements, 0, name, e * op.f_sw, false)?;
        }
        if let (true, Some((name, d))) = (ccm, &tc.devices[1].diode) {
            let e = d.e_rec(i_rect, op.v_in / op.n + op.v_out, t_j[1])?;
            add_energy(losses, elements, 1, name, e * op.f_sw, true)?;
        }
        Ok(())
    }

    /// The circuit at junction temperatures `t_j` (°C, one per device).
    pub(super) fn build(&self, t_j: &[f64]) -> Result<TemplateCircuit> {
        let op = &self.operating_point;
        let n = op.n;
        let [tw1, tw2] = Self::windings(op)?;
        let mut c = Circuit::new();
        let g = NodeId::GROUND;
        let n_in = c.add_node("in");
        let d = c.add_node("d");
        let cl = c.add_node("cl");
        let s = c.add_node("s");
        let out = c.add_node("out");
        c.voltage_source("V_in", n_in, g, Waveform::Dc { value: op.v_in });
        // At t = 0 the leakage is reset (primary current 0) and the rectifier carries the
        // magnetizing current n·I_on at the turn-on (0 in DCM), see [`Self::windings`].
        let mut w2 = TransformerWinding::new(g, s, tw2.turns, 0.0, tw2.l_leak);
        w2.i0 = tw2.i0;
        let mut w1 = TransformerWinding::new(n_in, d, tw1.turns, 0.0, tw1.l_leak);
        w1.i0 = tw1.i0;
        c.transformer("T", op.l_m, &[w1, w2], None);
        let gate = Self::gate(op)?;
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
            x0: vec![tw1.i0, tw2.i0, op.v_out],
        })
    }
}
