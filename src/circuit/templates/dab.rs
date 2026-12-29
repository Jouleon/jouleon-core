//! Dual active bridge template (simulation modes 2 and 3).

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use super::{check, leg_gates, TemplateCircuit, TemplateDevice};
use crate::circuit::{Circuit, NodeId, Pwm, TransformerWinding, Waveform};
use crate::topology::{DabOperatingPoint, DAB_SWITCHES};
use crate::{Error, Result};

/// Magnetizing inductance of [`DabTemplate::from_operating_point`] as a multiple of the
/// series inductance L_s (dimensionless). Mode 1 neglects the magnetizing current; with
/// L_m = 1000·L_s its peak V_1/(8·f_sw·L_m) is below 0.1 % of the load current peak of a
/// typical DAB (|φ| ≳ 0.1 rad), so modes 1 and 3 stay comparable.
pub const DAB_L_M_PER_L_S: f64 = 1000.0;

/// Element names of the [`DabTemplate`] switches in position order (primary leg a upper,
/// a lower, b upper, b lower, then the secondary bridge, whose legs are called c and d).
pub const DAB_SWITCH_NAMES: [&str; DAB_SWITCHES] = [
    "P_a+", "P_a-", "P_b+", "P_b-", "S_c+", "S_c-", "S_d+", "S_d-",
];

/// Mode-2/3 circuit of the dual active bridge with single phase shift: two MOSFET full
/// bridges between ideal DC sources V_1 and V_2, coupled by a two-winding transformer whose
/// leakage inductances form the series inductance L_s (module
/// [`crate::topology::dab`] for the mode-1 model).
///
/// Netlist (nodes `in`, `a`, `b`, `c`, `d`, `out`, `out_n`, numbered in this order of first
/// appearance; elements in this order):
///
/// ```text
/// V_1: in → 0 (v_in)
/// P_a+: in → a    P_a-: a → 0    P_b+: in → b    P_b-: b → 0          (primary bridge)
/// T: a → b (winding 1, dot at a, N_1 = n, L_σ1 = L_s/2, R = 0, L_m = l_m)
/// T.2: c → d (winding 2, dot at c, N_2 = 1, L_σ2 = L_s/(2·n²), R = 0)
/// S_c+: out → c   S_c-: c → out_n   S_d+: out → d   S_d-: d → out_n   (secondary bridge)
/// V_2: out → out_n (v_out)
/// ```
///
/// The secondary side has no galvanic path to ground; the transformer element references it
/// (module [`crate::circuit::transformer`]). The leakage is split equally between the
/// windings (referred to the primary L_σ1 + n²·L_σ2 = L_s), so without magnetizing current
/// the circuit is the mode-1 model.
///
/// Gates (period T = 1/f_sw, 50 % duty): `P_a+`, `P_b-` on during [t_dead, T/2), `P_a-`,
/// `P_b+` during [T/2 + t_dead, T); the secondary gates are the same shifted by
/// φ/(2π)·T (taken modulo T): `S_c+`, `S_d-` on from φ/(2π)·T, `S_c-`, `S_d+` half a period
/// later. Devices: one per switch in [`DAB_SWITCH_NAMES`] order (elements as in
/// [`TemplateDevice`]), switching energies scaled at V_1 (primary) and V_2 (secondary).
/// States: the two winding currents (A, into the dots), initial guess from the mode-1
/// currents plus the magnetizing current of the averaged winding voltage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DabTemplate {
    /// Mode-1 operating point the circuit is built for (SI units): V_1, V_2, n, L_s
    /// referred to the primary, φ and f_sw.
    pub operating_point: DabOperatingPoint,
    /// Magnetizing inductance referred to the primary in H (finite, > 0).
    pub l_m: f64,
    /// Dead time before each turn-on in s (0, or in [1e-6·T, T/2)); > 0 needs an antiparallel
    /// (body) diode in every position.
    pub t_dead: f64,
    /// One device per switch position ([`DAB_SWITCH_NAMES`] order), exactly
    /// [`DAB_SWITCHES`], no diode-only positions.
    pub devices: Vec<TemplateDevice>,
}

impl DabTemplate {
    /// The template of the mode-1 operating point `op` with `devices` (one per switch
    /// position): L_m = [`DAB_L_M_PER_L_S`]·L_s, no dead time.
    ///
    /// # Errors
    ///
    /// Those of [`Self::validate`].
    pub fn from_operating_point(
        op: &DabOperatingPoint,
        devices: Vec<TemplateDevice>,
    ) -> Result<Self> {
        let t = Self {
            operating_point: *op,
            l_m: DAB_L_M_PER_L_S * op.l_s,
            t_dead: 0.0,
            devices,
        };
        t.validate()?;
        Ok(t)
    }

    /// Checks the operating point ([`DabOperatingPoint::validate`]), `l_m` and `t_dead`, the
    /// device count and the devices ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        let op = &self.operating_point;
        op.validate()?;
        check("l_m", self.l_m, true, "H")?;
        check("t_dead", self.t_dead, false, "s")?;
        if self.devices.len() != DAB_SWITCHES {
            return Err(Error::InvalidParameter(format!(
                "the DAB template needs {DAB_SWITCHES} devices (primary, then secondary \
                 bridge), got {}",
                self.devices.len()
            )));
        }
        for (k, d) in self.devices.iter().enumerate() {
            if matches!(d, TemplateDevice::Diode(_)) {
                return Err(Error::InvalidParameter(format!(
                    "DAB device {k} must be a switch, not a diode"
                )));
            }
            d.validate()?;
            let antiparallel = matches!(
                d,
                TemplateDevice::Mosfet {
                    body_diode: Some(_),
                    ..
                } | TemplateDevice::Igbt { .. }
            );
            if self.t_dead > 0.0 && !antiparallel {
                return Err(Error::InvalidParameter(
                    "t_dead > 0 needs an antiparallel (body) diode in every position".into(),
                ));
            }
        }
        // Validate the gates once here (dead time against the half-period on-time).
        let (hs, _) = leg_gates(op.f_sw, 0.5, self.t_dead);
        hs.validate("P_a+")?;
        Ok(())
    }

    /// The circuit at junction temperatures `t_j` (°C, one per device).
    pub(super) fn build(&self, t_j: &[f64]) -> Result<TemplateCircuit> {
        let op = &self.operating_point;
        let mut c = Circuit::new();
        let g = NodeId::GROUND;
        let n_in = c.add_node("in");
        let a = c.add_node("a");
        let b = c.add_node("b");
        let cc = c.add_node("c");
        let d = c.add_node("d");
        let out = c.add_node("out");
        let out_n = c.add_node("out_n");

        let (p_on, p_off) = leg_gates(op.f_sw, 0.5, self.t_dead);
        let shift = (op.phase_shift / (2.0 * PI)).rem_euclid(1.0);
        let shifted = |p: &Pwm| Pwm {
            phase: if shift < 1.0 { shift } else { 0.0 },
            ..p.clone()
        };
        let (s_on, s_off) = (shifted(&p_on), shifted(&p_off));

        c.voltage_source("V_1", n_in, g, Waveform::Dc { value: op.v_in });
        let pos = [
            ((n_in, a), &p_on, op.v_in),
            ((a, g), &p_off, op.v_in),
            ((n_in, b), &p_off, op.v_in),
            ((b, g), &p_on, op.v_in),
        ];
        let mut specs = Vec::with_capacity(DAB_SWITCHES);
        for (k, (nodes, gate, v)) in pos.into_iter().enumerate() {
            specs.push(self.devices[k].add(&mut c, DAB_SWITCH_NAMES[k], nodes, gate, t_j[k], v)?);
        }
        // Initial guess: mode-1 current at θ = 0 plus the magnetizing current there. The
        // magnetizing branch sees about the mean of v_1 and n·v_2 (equal leakage split); its
        // mean over the positive primary half period is (V_1 + n·V_2·(1 − 2|φ|/π))/2, and the
        // antisymmetric triangle starts at minus half its rise over T/2.
        let cur = op.currents()?;
        let v_m = 0.5 * (op.v_in + op.n * op.v_out * (1.0 - 2.0 * op.phase_shift.abs() / PI));
        let i_m0 = -0.25 * v_m / (op.f_sw * self.l_m);
        let i1 = cur.i_0 + i_m0;
        let i2 = -op.n * cur.i_0;
        let w1 = TransformerWinding {
            i0: i1,
            ..TransformerWinding::new(a, b, op.n, 0.0, 0.5 * op.l_s)
        };
        let w2 = TransformerWinding {
            i0: i2,
            ..TransformerWinding::new(cc, d, 1.0, 0.0, 0.5 * op.l_s / (op.n * op.n))
        };
        c.transformer("T", self.l_m, &[w1, w2], None);
        let pos = [
            ((out, cc), &s_on),
            ((cc, out_n), &s_off),
            ((out, d), &s_off),
            ((d, out_n), &s_on),
        ];
        for (j, (nodes, gate)) in pos.into_iter().enumerate() {
            let k = 4 + j;
            specs.push(self.devices[k].add(
                &mut c,
                DAB_SWITCH_NAMES[k],
                nodes,
                gate,
                t_j[k],
                op.v_out,
            )?);
        }
        c.voltage_source("V_2", out, out_n, Waveform::Dc { value: op.v_out });
        Ok(TemplateCircuit {
            circuit: c,
            devices: specs,
            period: 1.0 / op.f_sw,
            x0: vec![i1, i2],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::templates::{simulate_periodic, JunctionTemperature, PeriodicTemplate};
    use crate::circuit::{PeriodicMode, PeriodicOptions};
    use crate::losses::{DiodeParams, EnergyScaling, MosfetParams};

    fn op(phase_shift: f64) -> DabOperatingPoint {
        DabOperatingPoint {
            v_in: 800.0,
            v_out: 400.0,
            n: 2.0,
            l_s: 60e-6,
            phase_shift,
            f_sw: 100e3,
        }
    }

    fn fet(body: bool) -> TemplateDevice {
        TemplateDevice::Mosfet {
            params: MosfetParams {
                r_ds_on_25: 5e-3,
                r_ds_on_tc: 0.0,
                e_on_ref: 100e-6,
                e_off_ref: 50e-6,
                i_ref: 20.0,
                v_ref: 400.0,
                e_on_tc: 0.0,
                e_off_tc: 0.0,
                freewheel: Default::default(),
            },
            body_diode: body.then(|| DiodeParams {
                t_j_ref: 25.0,
                v_f0_ref: 1.0,
                v_f0_tc: 0.0,
                r_f_ref: 0.02,
                r_f_tc: 0.0,
                e_rec_ref: 0.0,
                recovery: None,
                e_scaling: EnergyScaling::linear(1.0, 1.0, 25.0),
            }),
        }
    }

    #[test]
    fn netlist_order_and_gates() {
        let t = DabTemplate::from_operating_point(&op(-0.5), vec![fet(false); 8]).unwrap();
        assert_eq!(t.l_m, 1000.0 * 60e-6);
        let tc = PeriodicTemplate::Dab(t).build(&[25.0; 8]).unwrap();
        let c = &tc.circuit;
        assert_eq!(c.nodes, ["in", "a", "b", "c", "d", "out", "out_n"]);
        let names: Vec<&str> = c.elements.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "V_1", "P_a+", "P_a-", "P_b+", "P_b-", "T", "T.2", "S_c+", "S_c-", "S_d+", "S_d-",
                "V_2"
            ]
        );
        // φ = −0.5 rad: the secondary period starts at 1 − 0.5/(2π) of T.
        let gate = |name: &str| match &c.elements.iter().find(|e| e.name == name).unwrap().kind {
            crate::circuit::ElementKind::Switch { gate, .. } => gate.clone(),
            k => panic!("{k:?}"),
        };
        assert!((gate("S_c+").phase - (1.0 - 0.5 / (2.0 * PI))).abs() < 1e-15);
        assert!(!gate("S_c+").complementary && gate("S_c-").complementary);
        assert!(gate("S_d+").complementary && !gate("S_d-").complementary);
        assert_eq!(gate("P_a+").phase, 0.0);
        assert!(gate("P_b+").complementary);
        assert_eq!(tc.devices[0].v_commutation, Some(800.0));
        assert_eq!(tc.devices[7].v_commutation, Some(400.0));
    }

    #[test]
    fn invalid_templates_are_errors() {
        let o = op(0.3);
        assert!(DabTemplate::from_operating_point(&o, vec![fet(false); 7]).is_err());
        let mut d = vec![fet(false); 8];
        d[3] = TemplateDevice::Diode(match fet(true) {
            TemplateDevice::Mosfet { body_diode, .. } => body_diode.unwrap(),
            _ => unreachable!(),
        });
        assert!(DabTemplate::from_operating_point(&o, d).is_err());
        let mut t = DabTemplate::from_operating_point(&o, vec![fet(false); 8]).unwrap();
        t.t_dead = 100e-9;
        assert!(t.validate().is_err(), "dead time without body diodes");
        t.devices = vec![fet(true); 8];
        t.validate().unwrap();
        t.t_dead = 5e-6;
        assert!(t.validate().is_err(), "dead time of a whole half period");
        t.t_dead = 0.0;
        t.l_m = 0.0;
        assert!(t.validate().is_err());
        let bad = DabOperatingPoint {
            phase_shift: 2.0,
            ..o
        };
        assert!(DabTemplate::from_operating_point(&bad, vec![fet(false); 8]).is_err());
    }

    #[test]
    fn dead_time_with_body_diodes_runs() {
        // With 100 ns dead time the body diodes carry the current during the dead time under
        // ZVS; the power stays close to the mode-1 value (the dead time shifts the effective
        // phase only slightly at this current direction).
        let mut t = DabTemplate::from_operating_point(&op(0.5), vec![fet(true); 8]).unwrap();
        t.t_dead = 100e-9;
        let r = simulate_periodic(
            &PeriodicTemplate::Dab(t),
            &JunctionTemperature::Fixed(25.0),
            &PeriodicOptions::new(PeriodicMode::Shooting, 1e-8),
        )
        .unwrap();
        let p = op(0.5).p_out().unwrap();
        let p2 = r.power("V_2").unwrap();
        assert!((p2 - p).abs() < 0.05 * p, "{p2} W vs {p} W");
        let diode: f64 = r
            .element_losses
            .iter()
            .filter(|e| e.element.ends_with(".body"))
            .map(|e| e.conduction)
            .sum();
        assert!(diode > 0.0);
    }
}
