//! Shared circuit of the resonant converter templates ([`super::CllcTemplate`],
//! [`super::BidirectionalCllTemplate`]).

use super::{check, leg_gates, TemplateCircuit, TemplateDevice};
use crate::circuit::losses::DeviceSpec;
use crate::circuit::{Circuit, NodeId, TransformerWinding, Waveform};
use crate::losses::{DiodeParams, EnergyScaling};
use crate::topology::resonant::FhaStart;
use crate::topology::{PowerDirection, RESONANT_SWITCHES};
use crate::{Error, Result};

/// Element names of the resonant template switches in position order: primary leg a upper,
/// a lower, b upper, b lower, then the secondary legs c and d.
pub const RESONANT_SWITCH_NAMES: [&str; RESONANT_SWITCHES] = [
    "P_a+", "P_a-", "P_b+", "P_b-", "S_c+", "S_c-", "S_d+", "S_d-",
];

/// Default snubber capacitance of the resonant templates across the AC terminals of the
/// receiving bridge, referred to the primary, as a fraction of the primary resonant
/// capacitance (dimensionless). See [`super::CllcTemplate`] for its purpose and effect.
pub const RESONANT_SNUBBER_REL: f64 = 1e-4;

/// Recommended steady-state tolerance `ss_tol` of [`crate::circuit::PeriodicOptions`] for the
/// resonant templates (dimensionless; the core default is 1e-9).
///
/// The period map of the synchronous-rectifier bridge carries a noise floor of about 1e-8
/// relative (the located diode events and the step-size sequence change discontinuously with
/// the start state), so the shooting Newton iteration can stall between 1e-8 and 1e-7 above
/// a 1e-9 target (`NoConvergence`). A residual of 1e-7 relative to the states (V, A) changes
/// the period averages by far less than the integration error of `rel_tol` = 1e-4.
pub const RESONANT_SS_TOL: f64 = 1e-7;

/// Off-state resistance of the synchronous-rectifier diodes of the receiving bridge in Ω.
///
/// Larger than [`super::TEMPLATE_R_OFF`] (1e9 Ω): with the receiving bridge idle, the leakage
/// V/R_off of a blocking rectifier must stay below the default absolute current tolerance of
/// the switching engine (1e-9 A) up to 1 kV, otherwise the off diodes of the four-diode bridge
/// chatter between their states with minimum-length steps (observed as an ill-conditioned
/// system in reverse power flow).
pub const RESONANT_SR_R_OFF: f64 = 1e12;

/// Name of the DC source of the receiving bridge, which absorbs the transferred power:
/// `V_2` forward, `V_1` reverse.
pub(super) fn receiving_source(direction: PowerDirection) -> &'static str {
    match direction {
        PowerDirection::Forward => "V_2",
        PowerDirection::Reverse => "V_1",
    }
}

/// The circuit data both resonant templates share (SI units, secondary tank on the secondary
/// side).
pub(super) struct Spec<'a> {
    pub name: &'static str,
    pub v_1: f64,
    pub v_2: f64,
    pub n: f64,
    /// Name, L_σ1 (H), C (F) of the primary series tank.
    pub c_1: (&'static str, f64),
    pub l_1: f64,
    /// Secondary series capacitor (name, F), `None` for the CLL.
    pub c_2: Option<(&'static str, f64)>,
    /// Secondary leakage L_σ2 in H (secondary side).
    pub l_2: f64,
    pub l_m: f64,
    pub f_sw: f64,
    pub direction: PowerDirection,
    pub t_dead: f64,
    /// Charge-equivalent output capacitance per switch of the driving bridge in F (≥ 0),
    /// passed to [`DeviceSpec::c_oss`] (operating point `c_oss`).
    pub c_oss: f64,
    /// Snubber capacitance referred to the primary as a fraction of C_1.
    pub k_snubber: f64,
    pub devices: &'a [TemplateDevice],
    /// Start state from the FHA at θ = 0, if the FHA has an operating point.
    pub start: Option<FhaStart>,
}

/// Checks the template fields shared by both resonant templates.
pub(super) fn validate(
    name: &str,
    f_sw: f64,
    t_dead: f64,
    k_snubber: f64,
    devices: &[TemplateDevice],
) -> Result<()> {
    check("t_dead", t_dead, false, "s")?;
    check("k_snubber", k_snubber, true, "")?;
    if devices.len() != RESONANT_SWITCHES {
        return Err(Error::InvalidParameter(format!(
            "the {name} template needs {RESONANT_SWITCHES} devices (primary, then secondary \
             bridge), got {}",
            devices.len()
        )));
    }
    for (k, d) in devices.iter().enumerate() {
        d.validate()?;
        if matches!(d, TemplateDevice::Diode(_) | TemplateDevice::Igbt { .. }) {
            return Err(Error::InvalidParameter(format!(
                "{name} device {k} must be a MOSFET or a resistive switch (both bridges drive \
                 or rectify synchronously, depending on the power direction)"
            )));
        }
        let body = matches!(
            d,
            TemplateDevice::Mosfet {
                body_diode: Some(_),
                ..
            }
        );
        if t_dead > 0.0 && !body {
            return Err(Error::InvalidParameter(
                "t_dead > 0 needs a body diode in every position".into(),
            ));
        }
    }
    let (hs, _) = leg_gates(f_sw, 0.5, t_dead);
    hs.validate("P_a+")
}

impl Spec<'_> {
    /// The circuit at junction temperatures `t_j` (°C, one per device); netlist in the
    /// template docs.
    pub(super) fn build(&self, t_j: &[f64]) -> Result<TemplateCircuit> {
        let g = NodeId::GROUND;
        let mut c = Circuit::new();
        let n_in = c.add_node("in");
        let a = c.add_node("a");
        let b = c.add_node("b");
        let x = c.add_node("x");
        // Nodes in order of first appearance over the element terminals (winding 2 is c → y).
        let cc = c.add_node("c");
        let y = if self.c_2.is_some() {
            Some(c.add_node("y"))
        } else {
            None
        };
        let d = c.add_node("d");
        let out = c.add_node("out");
        let out_n = c.add_node("out_n");
        let reverse = self.direction == PowerDirection::Reverse;
        let (p_on, p_off) = leg_gates(self.f_sw, 0.5, self.t_dead);
        let gates = [&p_on, &p_off, &p_off, &p_on];

        c.voltage_source("V_1", n_in, g, Waveform::Dc { value: self.v_1 });
        let mut specs = Vec::with_capacity(RESONANT_SWITCHES);
        let primary = [(n_in, a), (a, g), (n_in, b), (b, g)];
        let secondary = [(out, cc), (cc, out_n), (out, d), (d, out_n)];
        for (k, nodes) in primary.into_iter().enumerate() {
            specs.push(self.device(&mut c, k, nodes, gates[k], t_j[k], !reverse)?);
        }
        // Initial state from the FHA phasors at θ = 0 (x(θ) = Im(X·e^{jθ})), zero without.
        let x0 = self.initial_state();
        c.capacitor(self.c_1.0, a, x, self.c_1.1, x0.v_c1);
        let w2_b = y.unwrap_or(d);
        let w1 = TransformerWinding {
            i0: x0.i_1,
            ..TransformerWinding::new(x, b, self.n, 0.0, self.l_1)
        };
        let w2 = TransformerWinding {
            i0: x0.i_2,
            ..TransformerWinding::new(cc, w2_b, 1.0, 0.0, self.l_2)
        };
        c.transformer("T", self.l_m, &[w1, w2], None);
        if let (Some((name, c_2)), Some(y)) = (self.c_2, y) {
            c.capacitor(name, y, d, c_2, x0.v_c2);
        }
        for (j, nodes) in secondary.into_iter().enumerate() {
            let k = 4 + j;
            specs.push(self.device(&mut c, k, nodes, gates[j], t_j[k], reverse)?);
        }
        // Snubber across the AC terminals of the receiving bridge.
        let (c_sn, r_sn) = self.snubber();
        let s = c.add_node("s");
        let (sa, sb) = if reverse { (a, b) } else { (cc, d) };
        c.capacitor("C_sn", sa, s, c_sn, x0.v_sn);
        c.resistor("R_sn", s, sb, r_sn);
        c.voltage_source("V_2", out, out_n, Waveform::Dc { value: self.v_2 });
        let x0 = c
            .elements
            .iter()
            .filter(|e| e.is_state())
            .filter_map(|e| e.initial_state())
            .collect();
        Ok(TemplateCircuit {
            circuit: c,
            devices: specs,
            period: 1.0 / self.f_sw,
            x0,
        })
    }

    /// Snubber capacitance (F) and its damping resistance √(L_eff/C) (Ω) on the receiving
    /// side, L_eff the inductance seen at the receiving bridge terminals with the driving
    /// bridge shorted.
    fn snubber(&self) -> (f64, f64) {
        let par = |p: f64, q: f64| p * q / (p + q);
        let n2 = self.n * self.n;
        let (c_sn, l_eff) = match self.direction {
            PowerDirection::Forward => (
                self.k_snubber * self.c_1.1 * n2,
                par(self.l_1, self.l_m) / n2 + self.l_2,
            ),
            PowerDirection::Reverse => (
                self.k_snubber * self.c_1.1,
                self.l_1 + par(self.l_m, n2 * self.l_2),
            ),
        };
        (c_sn, (l_eff / c_sn).sqrt())
    }

    /// Adds switch position `k` between `nodes` (drain, source): a gated switch on the driving
    /// bridge, an ideal diode (anode = source, synchronous rectification with the channel
    /// resistance R_DS(on)(T_j)) on the receiving bridge.
    fn device(
        &self,
        c: &mut Circuit,
        k: usize,
        (drain, source): (NodeId, NodeId),
        gate: &crate::circuit::Pwm,
        t_j: f64,
        driving: bool,
    ) -> Result<DeviceSpec> {
        let name = RESONANT_SWITCH_NAMES[k];
        let v = if k < 4 { self.v_1 } else { self.v_2 };
        let dev = &self.devices[k];
        if driving {
            let mut spec = dev.add(c, name, (drain, source), gate, t_j, v)?;
            spec.c_oss = self.c_oss;
            return Ok(spec);
        }
        let (r_on, r_25, tc) = match dev {
            TemplateDevice::Resistive { r_on } => (*r_on, *r_on, 0.0),
            TemplateDevice::Mosfet { params, .. } => (
                params.r_ds_on_checked(t_j)?,
                params.r_ds_on_25,
                params.r_ds_on_tc,
            ),
            _ => {
                return Err(Error::InvalidParameter(format!(
                    "{} device {k} must be a MOSFET or a resistive switch",
                    self.name
                )))
            }
        };
        c.diode(name, source, drain, r_on, RESONANT_SR_R_OFF, 0.0);
        // The channel as a diode model: V_F0 = 0, r_F = R_DS(on)(T_j), no recovery energy.
        let diode = DiodeParams {
            t_j_ref: 25.0,
            v_f0_ref: 0.0,
            v_f0_tc: 0.0,
            r_f_ref: r_25,
            r_f_tc: tc,
            e_rec_ref: 0.0,
            recovery: None,
            e_scaling: EnergyScaling::linear(1.0, v, 25.0),
        };
        Ok(DeviceSpec {
            name: name.into(),
            switch: None,
            diode: Some((name.into(), diode)),
            v_commutation: Some(v),
            c_oss: 0.0,
        })
    }

    fn initial_state(&self) -> InitialState {
        match self.start {
            Some(f) => InitialState {
                v_c1: f.v_c1,
                i_1: f.i_1,
                i_2: f.i_2,
                v_c2: f.v_c2,
                v_sn: f.v_bridge,
            },
            None => InitialState::default(),
        }
    }
}

/// Start guess of the template states (V, A).
#[derive(Debug, Default, Clone, Copy)]
struct InitialState {
    v_c1: f64,
    i_1: f64,
    i_2: f64,
    v_c2: f64,
    v_sn: f64,
}
