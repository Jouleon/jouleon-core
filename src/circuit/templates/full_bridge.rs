//! Phase-shifted full bridge template (simulation modes 2 and 3).

use serde::{Deserialize, Serialize};

use super::{add_energy, check, prune_nodes, TemplateCircuit, TemplateDevice};
use crate::circuit::losses::{CircuitLosses, ElementLosses};
use crate::circuit::{Circuit, NodeId, Pwm, SwitchingResult, TransformerWinding, Waveform};
use crate::topology::{FullBridgeOperatingPoint, FULL_BRIDGE_DEVICES, FULL_BRIDGE_POSITIONS};
use crate::{Error, Result};

/// Magnetizing inductance of [`FullBridgeTemplate::from_operating_point`] relative to the
/// leakage (dimensionless): L_m = 1000·L_lk, so the magnetizing current, which the mode-1
/// model neglects, stays small (peak V_in·D·T_h/(2·L_m), about 2 % of the reflected load
/// current at the registry default point).
pub const FULL_BRIDGE_L_M_FACTOR: f64 = 1000.0;

/// Relative peak-to-peak output-voltage ripple (dimensionless) that
/// [`FullBridgeTemplate::nominal_c_out`] sizes the output capacitor for.
pub const FULL_BRIDGE_V_RIPPLE: f64 = 0.01;

/// Ringing frequency of the rectifier snubber of [`FullBridgeTemplate::from_operating_point`]
/// relative to f_sw (dimensionless): C_sn = 1/(L_lk/n²·(2π·300·f_sw)²).
///
/// Why a snubber: while two rectifier diodes block, the secondary leakage and the output
/// inductor are inductive states in series whose difference current could only flow through
/// the blocking diodes (1e9 Ω), a mode with the time constant L/r_off ≈ 1e-14 s that the
/// trapezoidal rule does not damp (its amplification tends to −1), so the diode states
/// chatter (the limit noted in the centre-tapped rectifier test of
/// `tests/circuit_transformer.rs`). A series R_sn–C_sn across the rectifier output closes that
/// loop: it becomes the series R-L-C of the leakage referred to the secondary (L_lk/n²) and
/// the snubber, critically damped by R_sn = 2·√(L_lk/(n²·C_sn)). The resistor in series also
/// keeps C_sn from being shorted by the conducting diodes (r_on·C_sn ≈ 1e-12 s would be stiff
/// in the same way). Real converters have an RC snubber across the rectifier for the same
/// reason (the rectifier ringing). Its loss, about 2·f_sw·C_sn·(V_in/n)² (0.2 W at the
/// registry default point, 2e-4 of the output power), is a resistor loss and not part of the
/// device losses.
pub const FULL_BRIDGE_SNUBBER_RING: f64 = 300.0;

/// Isolated phase-shifted full bridge: primary full bridge on V_in, transformer with the
/// leakage split equally between the windings, full-bridge rectifier, output inductor,
/// output capacitor and a constant-current load.
///
/// Netlist (nodes `in`, `a`, `b`, `s1`, `s2`, `p`, `m`, `x`, `out`; elements in this order):
///
/// ```text
/// V_in: in → 0 (v_in)
/// Q_AU: in → a    Q_AL: a → 0    Q_BU: in → b    Q_BL: b → 0     (drain → source)
/// T: a → b (n turns, L_σ = l_lk/2, L_m = l_m)    T.2: s1 → s2 (1 turn, L_σ = l_lk/(2·n²))
/// D_AU: s1 → p   D_AL: m → s1   D_BU: s2 → p   D_BL: m → s2     (anode → cathode)
/// R_sn: p → x (r_snubber)    C_sn: x → m (c_snubber)               (rectifier snubber)
/// L_out: p → out (l_out)    C_out: out → m (c_out)    I_load: out → m (i_load, sink)
/// ```
///
/// The snubber R_sn–C_sn is explained at [`FULL_BRIDGE_SNUBBER_RING`]. The secondary (nodes
/// `s1` … `out`) is galvanically isolated; the solver references it
/// (`crate::circuit::transformer`). Device elements as in [`TemplateDevice`] (a MOSFET body
/// diode is `"{name}.body"`). Devices (order of the study's part roles): 0–3 = `Q_AU`, `Q_AL`,
/// `Q_BU`, `Q_BL`, 4–7 = `D_AU`, `D_AL`, `D_BU`, `D_BL`. States: winding currents of `T` and
/// `T.2` (A, a → b), snubber capacitor voltage (V), output inductor current (A), output
/// capacitor voltage (V). Period T = 1/f_sw.
///
/// Gates ([`Self::gates`], no dead time): each leg runs at 50 % duty. Leg b (lagging):
/// `Q_BL` on during [0, T/2), `Q_BU` during [T/2, T). Leg a (leading) leads by the phase
/// shift: `Q_AU` on during [(1 + D)·T/2, (2 + D)·T/2) modulo T, `Q_AL` complementary. So
/// v_AB = +V_in during [0, D·T/2), 0 until T/2, −V_in during [T/2, (1 + D)·T/2), then 0
/// (module documentation of [`crate::topology::full_bridge`]).
///
/// Steady state: the four ideal rectifier diodes change state at nearly the same instants
/// (series pairs, and an idle pair close to zero voltage while freewheeling), which leaves a
/// period-to-period noise of about 1e-9 of the state. Shooting reaches
/// `PeriodicOptions::ss_tol` = 1e-7 and `loss_tol` = 1e-5 reliably, the defaults 1e-9 and
/// 1e-6 not always (`tests/full_bridge_reference.rs`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FullBridgeTemplate {
    /// Input voltage in V (finite, > 0).
    pub v_in: f64,
    /// Primary duty D (dimensionless, 0 < D ≤ 1): fraction of each half period with ±V_in
    /// applied (phase shift π·D rad between the legs).
    pub duty: f64,
    /// Switching frequency of each leg in Hz (finite, > 0).
    pub f_sw: f64,
    /// Turns ratio n = N_p/N_s (dimensionless, finite, > 0).
    pub n: f64,
    /// Total leakage inductance referred to the primary in H (finite, > 0), split equally:
    /// l_lk/2 on the primary, l_lk/(2·n²) on the secondary.
    pub l_lk: f64,
    /// Magnetizing inductance referred to the primary in H (finite, > 0).
    pub l_m: f64,
    /// Resistance of the rectifier snubber in Ω (finite, > 0).
    pub r_snubber: f64,
    /// Capacitance of the rectifier snubber in F (finite, > 0).
    pub c_snubber: f64,
    /// Output inductance in H (finite, > 0).
    pub l_out: f64,
    /// Output capacitance in F (finite, > 0).
    pub c_out: f64,
    /// Load current of the current sink in A (finite, ≥ 0).
    pub i_load: f64,
    /// Eight devices: the primary switches (not diodes) a_upper, a_lower, b_upper, b_lower,
    /// then the rectifiers (diodes, e.g.
    /// [`crate::topology::synchronous_rectifier`] for synchronous rectification) in the same
    /// order.
    pub devices: Vec<TemplateDevice>,
}

impl FullBridgeTemplate {
    /// Mode-3 circuit of the mode-1 operating point `op`: duty D = D_eff + ΔD and output
    /// inductance L_out of the exact interval solution of
    /// [`FullBridgeOperatingPoint::waveforms`] (so the ideal circuit has the ripple ΔI and the
    /// output voltage V_out, the secondary leakage in series with L_out included), leakage l_lk, L_m = [`FULL_BRIDGE_L_M_FACTOR`]·l_lk, the rectifier
    /// snubber of [`FULL_BRIDGE_SNUBBER_RING`], output
    /// capacitor `c_out` (F, finite, > 0) and a current sink I_out (so the inductor average is
    /// I_out whatever the device drops), with `devices` (see the field). The primary output
    /// capacitances `op.c_oss` are not part of the circuit. Needs l_lk > 0 and ΔI > 0.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point, l_lk = 0, ΔI = 0, or the
    /// errors of [`Self::validate`].
    pub fn from_operating_point(
        op: &FullBridgeOperatingPoint,
        c_out: f64,
        devices: Vec<TemplateDevice>,
    ) -> Result<Self> {
        let w = op.waveforms()?;
        check("l_lk", op.l_lk, true, "H")?;
        check("i_ripple", op.i_ripple, true, "A")?;
        let l_out = w.l_out.ok_or_else(|| {
            Error::InvalidParameter("full-bridge template needs i_ripple > 0 A".into())
        })?;
        let l_sec = op.l_lk / (op.n * op.n);
        let omega = std::f64::consts::TAU * FULL_BRIDGE_SNUBBER_RING * op.f_sw;
        let c_snubber = 1.0 / (l_sec * omega * omega);
        let t = Self {
            v_in: op.v_in,
            duty: w.duty,
            f_sw: op.f_sw,
            n: op.n,
            l_lk: op.l_lk,
            l_m: FULL_BRIDGE_L_M_FACTOR * op.l_lk,
            r_snubber: 2.0 * (l_sec / c_snubber).sqrt(),
            c_snubber,
            l_out,
            c_out,
            i_load: op.i_out,
            devices,
        };
        t.validate()?;
        Ok(t)
    }

    /// Output capacitance in F for a peak-to-peak output-voltage ripple of
    /// [`FULL_BRIDGE_V_RIPPLE`]·V_out from the inductor ripple ΔI at the ripple frequency
    /// 2·f_sw: `C = ΔI/(8·2·f_sw·ΔV)` (triangular ripple current into the capacitor,
    /// Erickson & Maksimović, *Fundamentals of Power Electronics*, 3rd ed., ch. 2, output
    /// voltage ripple of the buck).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or ΔI = 0.
    pub fn nominal_c_out(op: &FullBridgeOperatingPoint) -> Result<f64> {
        op.validate()?;
        check("i_ripple", op.i_ripple, true, "A")?;
        let c = op.i_ripple / (16.0 * op.f_sw * FULL_BRIDGE_V_RIPPLE * op.v_out);
        check("c_out", c, true, "F")?;
        Ok(c)
    }

    /// Checks the ranges stated on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        check("v_in", self.v_in, true, "V")?;
        check("f_sw", self.f_sw, true, "Hz")?;
        check("n", self.n, true, "")?;
        check("l_lk", self.l_lk, true, "H")?;
        check("l_m", self.l_m, true, "H")?;
        check("r_snubber", self.r_snubber, true, "Ω")?;
        check("c_snubber", self.c_snubber, true, "F")?;
        check("l_out", self.l_out, true, "H")?;
        check("c_out", self.c_out, true, "F")?;
        check("i_load", self.i_load, false, "A")?;
        if !(self.duty > 0.0 && self.duty <= 1.0) {
            return Err(Error::InvalidParameter(format!(
                "duty = {} must be in (0, 1]",
                self.duty
            )));
        }
        if self.devices.len() != FULL_BRIDGE_DEVICES {
            return Err(Error::InvalidParameter(format!(
                "the full-bridge template needs {FULL_BRIDGE_DEVICES} devices (four primary \
                 switches, four rectifiers), got {}",
                self.devices.len()
            )));
        }
        for (k, d) in self.devices.iter().enumerate() {
            let rectifier = k >= FULL_BRIDGE_POSITIONS;
            if rectifier != matches!(d, TemplateDevice::Diode(_)) {
                return Err(Error::InvalidParameter(format!(
                    "full-bridge device {k}: the primary positions need switches, the \
                     rectifier positions diodes"
                )));
            }
            d.validate()?;
        }
        Ok(())
    }

    /// Gate signals of `Q_AU`, `Q_AL`, `Q_BU`, `Q_BL` (see the type documentation).
    pub fn gates(&self) -> [Pwm; FULL_BRIDGE_POSITIONS] {
        let half = Pwm::new(self.f_sw, 0.5);
        let a = Pwm {
            phase: (0.5 * (1.0 + self.duty)) % 1.0,
            ..half.clone()
        };
        let b = Pwm { phase: 0.5, ..half };
        [a.clone(), a.complement(), b.clone(), b.complement()]
    }

    /// Adds the recovery of the rectifiers of one period of the waveforms `w` of `tc` at `t_j` (°C) to the
    /// losses: every diode that turns off commutates the output-inductor current at the start of the
    /// commutation against V_in/n ([`crate::topology::full_bridge`], "Switching losses"). The ideal diodes
    /// turn off at zero current through the leakage, so the waveforms do not show it.
    pub(super) fn add_recovery_losses(
        &self,
        tc: &TemplateCircuit,
        w: &SwitchingResult,
        t_j: &[f64],
        losses: &mut CircuitLosses,
        elements: &mut [ElementLosses],
    ) -> Result<()> {
        let l_out = tc.circuit.elements.iter().position(|e| e.name == "L_out");
        let l_out = l_out.ok_or_else(|| Error::InvalidParameter("full bridge: no L_out".into()))?;
        // +V_in at t = 0 turns D_AL and D_BU off, −V_in at T/2 turns D_AU and D_BL off.
        for (t, off) in [(0.0, [1, 2]), (0.5 / self.f_sw, [0, 3])] {
            let i = w.value_at(&w.element_currents[l_out], t).max(0.0);
            for k in off.map(|k| FULL_BRIDGE_POSITIONS + k) {
                if let Some((name, d)) = &tc.devices[k].diode {
                    let e = d.e_rec(i, self.v_in / self.n, t_j[k])?;
                    add_energy(losses, elements, k, name, e * self.f_sw, true)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn build(&self, t_j: &[f64]) -> Result<TemplateCircuit> {
        let mut c = Circuit::new();
        let g = NodeId::GROUND;
        let n_in = c.add_node("in");
        let a = c.add_node("a");
        let b = c.add_node("b");
        let s1 = c.add_node("s1");
        let s2 = c.add_node("s2");
        let p = c.add_node("p");
        let m = c.add_node("m");
        // `x` before `out`: the order in which the elements below first use them (the node
        // numbering of the hand-placed schematic of jouleon-io).
        let x = c.add_node("x");
        let out = c.add_node("out");
        c.voltage_source("V_in", n_in, g, Waveform::Dc { value: self.v_in });
        let gates = self.gates();
        let primary = [
            ("Q_AU", (n_in, a)),
            ("Q_AL", (a, g)),
            ("Q_BU", (n_in, b)),
            ("Q_BL", (b, g)),
        ];
        let mut specs = Vec::with_capacity(FULL_BRIDGE_DEVICES);
        for (k, (name, nodes)) in primary.into_iter().enumerate() {
            specs.push(self.devices[k].add(&mut c, name, nodes, &gates[k], t_j[k], self.v_in)?);
        }
        // Initial guess from the ideal averaged circuit: inductor current I_load (ripple
        // neglected), primary current −I_load/n at t = 0 (end of the negative half period),
        // output voltage V_in/n·(D − ΔD) with the duty-cycle loss for ΔI = 0.
        let n = self.n;
        let i0 = self.i_load;
        let duty_loss = 4.0 * self.l_lk * self.f_sw * i0 / (n * self.v_in);
        let v0 = (self.v_in / n * (self.duty - duty_loss)).max(0.0);
        let w = |a, b, turns, l_leak, i0| TransformerWinding {
            i0,
            ..TransformerWinding::new(a, b, turns, 0.0, l_leak)
        };
        c.transformer(
            "T",
            self.l_m,
            &[
                w(a, b, n, 0.5 * self.l_lk, -i0 / n),
                w(s1, s2, 1.0, 0.5 * self.l_lk / (n * n), i0),
            ],
            None,
        );
        let rectifier = [
            ("D_AU", (p, s1)),
            ("D_AL", (s1, m)),
            ("D_BU", (p, s2)),
            ("D_BL", (s2, m)),
        ];
        let v_rev = self.v_in / n;
        for (k, (name, nodes)) in rectifier.into_iter().enumerate() {
            let d = &self.devices[FULL_BRIDGE_POSITIONS + k];
            let t = t_j[FULL_BRIDGE_POSITIONS + k];
            specs.push(d.add(&mut c, name, nodes, &gates[0], t, v_rev)?);
        }
        // Snubber voltage at t = 0 (end of the freewheeling interval): about 0 V.
        c.resistor("R_sn", p, x, self.r_snubber);
        c.capacitor("C_sn", x, m, self.c_snubber, 0.0);
        c.inductor("L_out", p, out, self.l_out, i0);
        c.capacitor("C_out", out, m, self.c_out, v0);
        c.current_source("I_load", out, m, Waveform::Dc { value: self.i_load });
        prune_nodes(&mut c);
        Ok(TemplateCircuit {
            circuit: c,
            devices: specs,
            period: 1.0 / self.f_sw,
            x0: vec![-i0 / n, i0, 0.0, i0, v0],
        })
    }
}
