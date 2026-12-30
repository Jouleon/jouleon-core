//! Boost converter template (simulation modes 2 and 3).

use serde::{Deserialize, Serialize};

use super::{check, leg_gates, prune_nodes, BuckLoad, TemplateCircuit, TemplateDevice};
use crate::circuit::{Circuit, NodeId, Waveform};
use crate::losses::MosfetParams;
use crate::topology::{BoostOperatingPoint, BoostRectifier};
use crate::{Error, Result};

/// Relative peak-to-peak output-voltage ripple (dimensionless) that
/// [`BoostTemplate::nominal_c_out`] sizes the output capacitor for.
pub const BOOST_V_RIPPLE: f64 = 0.01;

/// Boost converter: input source, inductor with series resistance, low-side switch Q to
/// ground, high-side rectifier (diode: asynchronous boost, or MOSFET: synchronous boost) to
/// the output, output capacitor with ESR, load.
///
/// Netlist (nodes `in`, `sw`, `x`, `out`, `c`; elements in this order):
///
/// ```text
/// V_in: in → 0 (v_in)     LS: sw → 0 (drain/collector at sw)     HS: sw → out (anode / source at sw)
/// L: in → sw (l)    R_L: in → x (r_l, only if r_l > 0; then L: x → sw)
/// ESR: out → c (esr, only if esr > 0)    C: c → 0 (c_out; at out without ESR)
/// R_load: out → 0  or  I_load: current source out → 0 (sink)
/// ```
///
/// Device elements as in [`TemplateDevice`]: `LS`, `LS.body` (MOSFET body diode, anode 0);
/// a diode rectifier is the element `HS` with anode sw, cathode out; a MOSFET rectifier
/// `HS` with `HS.body` (anode sw). States: inductor current (A, in → sw), capacitor voltage
/// (V). Devices: 0 = `HS` (rectifier), 1 = `LS` (main switch Q). Gates: LS on during
/// [t_dead, D·T) of every period, HS (if a switch) during [D·T + t_dead, T). Period
/// T = 1/f_sw.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoostTemplate {
    /// Input voltage in V (finite, > 0).
    pub v_in: f64,
    /// Duty cycle of the low-side switch (dimensionless, 0 < D < 1), on-time first in the
    /// period.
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
    /// High-side rectifier: a diode (asynchronous boost, can enter DCM) or a switch.
    pub high_side: TemplateDevice,
    /// Low-side (main) switch Q (not a diode).
    pub low_side: TemplateDevice,
}

impl BoostTemplate {
    /// Mode-3 circuit of the mode-1 operating point `op`: duty and inductance as the mode-1
    /// model ([`BoostOperatingPoint::waveform`], so the DCM duty for a diode rectifier below
    /// the CCM boundary), L = V_in·D_c/(ΔI·f_sw) so that the ideal CCM ripple is ΔI, a
    /// constant current sink I_out as load (so the output charge balance, and with it the
    /// average inductor current I_out/(1 − D), is exact), output capacitor `c_out` (F)
    /// without ESR, R_L = 0, no dead time, Q = `low_side` and the rectifier (a MOSFET
    /// without body diode, or a diode). Needs ΔI > 0 (Erickson & Maksimović, *Fundamentals of
    /// Power Electronics*, 3rd ed., ch. 2 and 5).
    pub fn from_operating_point(
        op: &BoostOperatingPoint,
        c_out: f64,
        rectifier: &BoostRectifier,
        low_side: &MosfetParams,
    ) -> Result<Self> {
        op.validate()?;
        check("i_ripple", op.i_ripple, true, "A")?;
        let w = op.waveform(matches!(rectifier, BoostRectifier::Synchronous(_)))?;
        if !(w.duty > 0.0 && w.duty < 1.0) {
            return Err(Error::InvalidParameter(format!(
                "the boost duty {} is not in (0, 1) (no load current in DCM)",
                w.duty
            )));
        }
        let high_side = match rectifier {
            BoostRectifier::Synchronous(p) => TemplateDevice::Mosfet {
                params: p.clone(),
                body_diode: None,
            },
            BoostRectifier::Diode(d) => TemplateDevice::Diode(d.clone()),
        };
        let t = Self {
            v_in: op.v_in,
            duty: w.duty,
            f_sw: op.f_sw,
            t_dead: 0.0,
            l: op.inductance()?,
            r_l: 0.0,
            c_out,
            esr: 0.0,
            load: BuckLoad::CurrentSink { i: op.i_out },
            high_side,
            low_side: TemplateDevice::Mosfet {
                params: low_side.clone(),
                body_diode: None,
            },
        };
        t.validate()?;
        Ok(t)
    }

    /// Output capacitance in F for a peak-to-peak output-voltage ripple of
    /// [`BOOST_V_RIPPLE`]·V_out: `C = I_pk·D/(f_sw·ΔV)` with the duty D and the inductor peak
    /// current I_pk of [`BoostOperatingPoint::waveform`] (`synchronous`: MOSFET rectifier,
    /// else diode). While Q is on (D·T) the capacitor alone feeds the load, so ΔV =
    /// I_out·D/(f_sw·C) (Erickson & Maksimović, *Fundamentals of Power Electronics*, 3rd ed.,
    /// ch. 2, output voltage ripple of the boost); I_pk ≥ I_out makes the value an upper
    /// bound.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or a non-positive result.
    pub fn nominal_c_out(op: &BoostOperatingPoint, synchronous: bool) -> Result<f64> {
        let w = op.waveform(synchronous)?;
        let c = w.i_peak * w.duty / (op.f_sw * BOOST_V_RIPPLE * op.v_out);
        check("c_out", c, true, "F")?;
        Ok(c)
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
            BuckLoad::CurrentSink { i } => check("load.i", i, false, "A")?,
        }
        if matches!(self.low_side, TemplateDevice::Diode(_)) {
            return Err(Error::InvalidParameter(
                "the boost low side must be a switch, not a diode".into(),
            ));
        }
        if matches!(self.high_side, TemplateDevice::Igbt { .. }) {
            return Err(Error::InvalidParameter(
                "the boost rectifier must be a diode or a MOSFET, not an IGBT".into(),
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

    /// Averaged ideal circuit for the initial guess: (V_out, I_out, valley current) with the
    /// CCM ratio 1/(1 − D) or, for a diode rectifier below the CCM boundary, the DCM ratio of
    /// Erickson & Maksimović, 3rd ed., ch. 5 (M = (1 + √(1 + 4D²/K))/2, K = 2L/(R·T)).
    fn averaged(&self) -> (f64, f64, f64) {
        let d = self.duty;
        let m_ccm = 1.0 / (1.0 - d);
        let diode = matches!(self.high_side, TemplateDevice::Diode(_));
        let (m, i_out) = match self.load {
            BuckLoad::Resistor { r } => {
                let k = 2.0 * self.l * self.f_sw / r;
                let m = if diode && k < d * (1.0 - d).powi(2) {
                    0.5 * (1.0 + (1.0 + 4.0 * d * d / k).sqrt())
                } else {
                    m_ccm
                };
                (m, self.v_in * m / r)
            }
            BuckLoad::CurrentSink { i } => {
                let m = if diode && i > 0.0 {
                    m_ccm.max(1.0 + self.v_in * d * d / (2.0 * self.l * self.f_sw * i))
                } else {
                    m_ccm
                };
                (m, i)
            }
        };
        let v = self.v_in * m;
        let i_l = i_out * m;
        let ripple = self.v_in * d / (self.l * self.f_sw);
        let mut i_v = i_l - 0.5 * ripple;
        if diode {
            i_v = i_v.max(0.0);
        }
        (v, i_out, i_v)
    }

    pub(super) fn build(&self, t_j: &[f64]) -> Result<TemplateCircuit> {
        let mut c = Circuit::new();
        let g = NodeId::GROUND;
        let n_in = c.add_node("in");
        let sw = c.add_node("sw");
        let x = c.add_node("x");
        let out = c.add_node("out");
        let n_c = c.add_node("c");
        let (ls_gate, hs_gate) = leg_gates(self.f_sw, self.duty, self.t_dead);
        c.voltage_source("V_in", n_in, g, Waveform::Dc { value: self.v_in });
        // Switching energies are scaled at the output voltage, the commutated rail (the
        // averaged-model value, see `averaged`).
        let (v, _, i_v) = self.averaged();
        let ls = self
            .low_side
            .add(&mut c, "LS", (sw, g), &ls_gate, t_j[1], v)?;
        let hs = self
            .high_side
            .add(&mut c, "HS", (out, sw), &hs_gate, t_j[0], v)?;
        if self.r_l > 0.0 {
            c.resistor("R_L", n_in, x, self.r_l);
            c.inductor("L", x, sw, self.l, i_v);
        } else {
            c.inductor("L", n_in, sw, self.l, i_v);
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
        prune_nodes(&mut c);
        Ok(TemplateCircuit {
            circuit: c,
            devices: vec![hs, ls],
            period: 1.0 / self.f_sw,
            x0: vec![i_v, v],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::templates::{
        simulate_periodic, JunctionTemperature, PeriodicTemplate, TemplateThermal,
    };
    use crate::circuit::{PeriodicMode, PeriodicOptions};
    use crate::coupling::FixedPointOptions;

    fn si() -> MosfetParams {
        MosfetParams {
            r_ds_on_25: 4e-3,
            r_ds_on_tc: 0.007,
            e_on_ref: 60e-6,
            e_off_ref: 40e-6,
            i_ref: 50.0,
            v_ref: 50.0,
            e_on_tc: 0.0,
            e_off_tc: 0.0,
            freewheel: Default::default(),
        }
    }

    fn op() -> BoostOperatingPoint {
        BoostOperatingPoint {
            v_in: 12.0,
            v_out: 48.0,
            i_out: 5.0,
            i_ripple: 4.0,
            f_sw: 200e3,
        }
    }

    /// C = I_pk·D/(f_sw·0.01·V_out) by hand: D = 0.75, I_L = 5·48/12 = 20 A, I_pk = 22 A,
    /// C = 22·0.75/(200e3·0.48) = 171.875 µF (Erickson & Maksimović ch. 2 with I_pk ≥ I_out).
    #[test]
    fn nominal_c_out_by_hand() {
        let c = BoostTemplate::nominal_c_out(&op(), true).unwrap();
        assert!((c - 171.875e-6).abs() < 1e-18, "{c}");
        let flat = BoostOperatingPoint {
            v_out: 12.0,
            ..op()
        };
        assert!(BoostTemplate::nominal_c_out(&flat, true).is_err());
    }

    #[test]
    fn mapping_gives_the_mode_1_duty_and_inductance() {
        let t = BoostTemplate::from_operating_point(
            &op(),
            100e-6,
            &BoostRectifier::Synchronous(si()),
            &si(),
        )
        .unwrap();
        // D = 1 − 12/48 = 0.75, L = 12·0.75/(4·200e3) = 11.25 µH.
        assert!((t.duty - 0.75).abs() < 1e-15);
        assert!((t.l - 11.25e-6).abs() < 1e-18);
        assert_eq!(t.load, BuckLoad::CurrentSink { i: 5.0 });
        let flat = BoostOperatingPoint {
            i_ripple: 0.0,
            ..op()
        };
        assert!(BoostTemplate::from_operating_point(
            &flat,
            1e-4,
            &BoostRectifier::Synchronous(si()),
            &si()
        )
        .is_err());
    }

    #[test]
    fn invalid_templates_are_rejected() {
        let good = BoostTemplate::from_operating_point(
            &op(),
            1e-4,
            &BoostRectifier::Synchronous(si()),
            &si(),
        )
        .unwrap();
        let bad = [
            BoostTemplate {
                duty: 1.0,
                ..good.clone()
            },
            BoostTemplate {
                l: 0.0,
                ..good.clone()
            },
            BoostTemplate {
                c_out: f64::NAN,
                ..good.clone()
            },
            BoostTemplate {
                low_side: TemplateDevice::Resistive { r_on: -1.0 },
                ..good.clone()
            },
            // Dead time with a diode-less (resistive) switch.
            BoostTemplate {
                t_dead: 1e-8,
                high_side: TemplateDevice::Resistive { r_on: 0.0 },
                ..good.clone()
            },
            BoostTemplate {
                load: BuckLoad::Resistor { r: 0.0 },
                ..good.clone()
            },
        ];
        for b in bad {
            assert!(b.validate().is_err(), "{b:?}");
        }
    }

    #[test]
    fn coupled_run_reaches_the_thermal_fixed_point() {
        let t = BoostTemplate::from_operating_point(
            &op(),
            100e-6,
            &BoostRectifier::Synchronous(si()),
            &si(),
        )
        .unwrap();
        let th = TemplateThermal {
            t_ambient: 40.0,
            r_th_ja: vec![2.0, 2.0],
            options: FixedPointOptions::default(),
        };
        let po = PeriodicOptions::new(PeriodicMode::Shooting, 1.0 / (200.0 * 200e3));
        let r = simulate_periodic(
            &PeriodicTemplate::Boost(t),
            &JunctionTemperature::Coupled(th),
            &po,
        )
        .unwrap();
        for (d, tj) in r.losses.devices.iter().zip(&r.t_j) {
            assert!((tj - (40.0 + 2.0 * d.losses.total())).abs() < 1e-3, "{tj}");
        }
        // Energy balance of the simulated circuit.
        assert!(r.losses.power.residual.abs() < 1e-6 * r.losses.power.p_sources.abs());
    }
}
