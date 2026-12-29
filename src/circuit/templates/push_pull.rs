//! Push-pull converter template (simulation modes 2 and 3).

use serde::{Deserialize, Serialize};

use super::{check, prune_nodes, TemplateCircuit, TemplateDevice, TemplateWinding};
use crate::circuit::losses::{CircuitLosses, ElementLosses, SwitchModel};
use crate::circuit::SwitchingResult;
use crate::circuit::{Circuit, NodeId, Pwm, TransformerWinding, Waveform};
use crate::losses::leakage_turn_on_factor;
use crate::topology::{push_pull_loop_inductance, PushPullOperatingPoint};
use crate::{Error, Result};

/// Number of devices of the push-pull template: switches a, b, then rectifiers a, b.
pub const PUSH_PULL_DEVICES: usize = 4;

/// Total leakage inductance of [`PushPullTemplate::from_operating_point`], referred to one
/// primary half, relative to the output inductance referred to the primary, n²·L_out
/// (dimensionless). The mode-1 model has no leakage; 1e-3 keeps its effects small at the
/// registry default point (commutation of the rectifiers 3 ns, 0.03 % of T; clamp loss
/// 0.1 W, about 2 % of the device losses). A small ripple means a large L_out:
/// [`PUSH_PULL_LEAKAGE_LIMIT`] ends the growth.
pub const PUSH_PULL_LEAKAGE_FACTOR: f64 = 1e-3;

/// Upper limit of the assumed leakage relative to V_in·n/(I_out·f_sw), the inductance that takes a whole
/// period to carry the load current at V_in (dimensionless). The commutation then takes at most
/// 0.75·5·10⁻⁴ of the period, for every ripple.
pub const PUSH_PULL_LEAKAGE_LIMIT: f64 = 5e-4;

/// Magnetizing inductance of [`PushPullTemplate::from_operating_point`], referred to one
/// primary half, relative to n²·L_out (dimensionless): L_m = 100·n²·L_out keeps the
/// magnetizing ripple V_in·D·T/L_m, which the mode-1 model neglects, below 1 % of the
/// reflected load current at the registry default point.
pub const PUSH_PULL_L_M_FACTOR: f64 = 100.0;

/// Clamp voltage of [`PushPullTemplate::from_operating_point`] relative to the blocking
/// voltage 2·V_in of an off switch (dimensionless): V_cl = 1.5·2·V_in.
pub const PUSH_PULL_CLAMP_FACTOR: f64 = 1.5;

/// Ringing frequency of the rectifier snubber of [`PushPullTemplate::from_operating_point`]
/// relative to f_sw (dimensionless): C_sn = 1/(L_σs·(2π·1000·f_sw)²), L_σs = l_lk/(2·n²) the
/// leakage of one secondary half, critically damped by R_sn = 2·√(L_σs/C_sn).
///
/// Why a snubber: the centre tap `m` and the output `out` of a centre-tapped rectifier with
/// an output inductor are connected to the rest of the circuit only through the two
/// secondary windings and the output inductor (a cut set of inductive elements), whose node
/// potentials the consistent solve of the switching engine, with inductors as current
/// sources, cannot fix ([`crate::Error::SingularMatrix`]). The series R_sn–C_sn from the
/// rectifier output `p` to `m` closes it, as in the full-bridge template
/// ([`super::FULL_BRIDGE_SNUBBER_RING`]); real rectifiers carry such a snubber against the
/// leakage ringing. Its loss, about 2·f_sw·C_sn·(V_in/n)² (0.035 W at the registry default
/// point, 0.03 % of the output power), is a resistor loss and not part of the device losses.
/// The ringing frequency is higher than the full bridge's 300·f_sw so that this loss and
/// its share of the period-to-period loss noise stay small with the small leakage of
/// [`PUSH_PULL_LEAKAGE_FACTOR`] (with 300·f_sw, C_sn = 7.5 nF dissipates 0.38 W and the
/// shooting loss check of 1e-5 is not reached with the example MOSFETs).
pub const PUSH_PULL_SNUBBER_RING: f64 = 1000.0;

/// Relative peak-to-peak output-voltage ripple (dimensionless) that
/// [`PushPullTemplate::nominal_c_out`] sizes the output capacitor for.
pub const PUSH_PULL_V_RIPPLE: f64 = 0.01;

/// Push-pull converter: centre-tapped primary on V_in with two switches to ground, drain
/// clamps, centre-tapped secondary with two rectifiers, rectifier snubber, output inductor,
/// output capacitor and a constant-current load.
///
/// Netlist (nodes `in`, `da`, `db`, `sb`, `m`, `sa`, `cl`, `p`, `x`, `out` in this order;
/// elements in this order):
///
/// ```text
/// V_in: in → 0 (v_in)
/// T:   da (dot) → in   n turns, L_σ = l_lk/2, L_m = l_m (primary half a)
/// T.2: in (dot) → db   n turns, L_σ = l_lk/2            (primary half b)
/// T.3: sb (dot) → m    1 turn,  L_σ = l_lk/(2·n²)       (secondary half b)
/// T.4: m (dot) → sa    1 turn,  L_σ = l_lk/(2·n²)       (secondary half a)
/// S_a: da → 0    S_b: db → 0                             (drain → source)
/// D_cla: da → cl    D_clb: db → cl    V_cl: cl → 0 (v_clamp)   (drain clamps)
/// D_a: sa → p    D_b: sb → p                             (anode → cathode)
/// R_sn: p → x (r_snubber)    C_sn: x → m (c_snubber)        (rectifier snubber)
/// L_out: p → out (l_out)    C_out: out → m (c_out)    I_load: out → m (i_load, sink)
/// ```
///
/// Both halves of each centre-tapped winding are wound in the same sense (dot to undotted end
/// from top to bottom: `da`, `in`, `db` and `sb`, `m`, `sa`), so while `S_a` conducts every
/// winding carries −V_in/n per turn from its dot: `db` rises to 2·V_in and `sa` to V_in/n
/// above `m`, so `D_a` conducts; with `S_b` on the signs reverse and `D_b` conducts
/// (Erickson & Maksimović, *Fundamentals of Power Electronics*, 3rd ed., ch. 6, push-pull
/// isolated buck converter). The windings carry n = N_p/N_s as N_1 = N_2 = n, N_3 = N_4 = 1.
///
/// The drain clamps (ideal diodes into the constant clamp voltage V_cl > 2·V_in, an RCD clamp
/// with a large capacitor whose resistor dissipates what the source absorbs) take the leakage
/// current of the half that turns off; the clamp loss is the average power that `V_cl`
/// absorbs. The rectifier
/// snubber R_sn–C_sn is explained at [`PUSH_PULL_SNUBBER_RING`]. The secondary (nodes `sb` …
/// `out`) is galvanically isolated; the solver references it (`crate::circuit::transformer`).
///
/// Devices (order of the study's part roles): 0 = `S_a`, 1 = `S_b` (switches, switching
/// energies scaled at the blocking voltage 2·V_in, as in mode 1), 2 = `D_a`, 3 = `D_b`
/// (rectifiers, recovery scaled at 2·V_in/n). Device elements as in [`TemplateDevice`] (a
/// MOSFET body diode is `"{name}.body"`). States: winding currents of `T` … `T.4` (A, a → b),
/// snubber capacitor voltage (V), output inductor current (A), output capacitor voltage (V).
/// Period T = 1/f_sw (each switch switches once per period, the output inductor sees 2·f_sw).
///
/// Gates ([`Self::gates`], no dead time): `S_a` on during [0, D·T), `S_b` during
/// [T/2, (½ + D)·T).
///
/// Commutation at a turn-on: in the circuit of ideal switches the current of the switch rises from
/// zero through the leakage and the rectifier stops at zero current, so the switching events show
/// neither a turn-on energy nor a recovery. Real parts have both, as the edge takes about as long as the
/// commutation. The template adds them to the losses with the simulated output inductor current i_L at the
/// turn-on, as mode 1 ([`crate::topology::push_pull`]) does: E_on at i_L/n and V_in times
/// [`leakage_turn_on_factor`] of the loop inductance
/// ([`push_pull_loop_inductance`]), and the recovery of the outgoing rectifier at i_L/2 and 2·V_in/n.
/// The turn-off of the switches is hard. The losses agree with mode 1 at the same leakage up to
/// the magnetizing current and the commutation intervals.
///
/// Steady state: like the full bridge, the ideal rectifiers leave a period-to-period noise of
/// a few 1e-9 of the state; shooting reaches `PeriodicOptions::ss_tol` = 1e-7 reliably. The
/// snubber ring after each commutation is integrated to the LTE tolerance only, so its loss
/// differs by a few 1e-4 between the two periods of the loss check (their step sequences
/// differ after the start); relative to the dissipated power that is ≈ 1e-6 with the
/// example MOSFETs, ≈ 1e-5 with synchronous rectifiers and ≈ 2e-4 with ideal devices (only
/// the snubber dissipates). `loss_tol` = 1e-4 is reached with real devices.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PushPullTemplate {
    /// Input voltage in V (finite, > 0).
    pub v_in: f64,
    /// Duty cycle D of each switch (dimensionless, 0 < D < ½).
    pub duty: f64,
    /// Switching frequency of each switch in Hz (finite, > 0).
    pub f_sw: f64,
    /// Turns ratio n = N_p/N_s of one primary half over one secondary half (dimensionless,
    /// finite, > 0).
    pub n: f64,
    /// Total leakage inductance referred to one primary half in H (finite, > 0), split
    /// equally: l_lk/2 on each primary half, l_lk/(2·n²) on each secondary half.
    pub l_lk: f64,
    /// Magnetizing inductance referred to one primary half in H (finite, > 0).
    pub l_m: f64,
    /// Clamp voltage of the drains in V (finite, > 2·v_in).
    pub v_clamp: f64,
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
    /// Four devices: switches a, b (not diodes), rectifiers a, b (diodes, e.g.
    /// [`crate::losses::DiodeParams::synchronous_rectifier`] for synchronous rectification).
    pub devices: Vec<TemplateDevice>,
}

impl PushPullTemplate {
    /// Mode-3 circuit of the mode-1 operating point `op`: duty D = n·V_out/(2·V_in), output
    /// inductance L_out = [`PushPullOperatingPoint::output_inductance`] (so the ideal ripple
    /// is ΔI), leakage l_lk = [`PUSH_PULL_LEAKAGE_FACTOR`]·n²·L_out, L_m =
    /// [`PUSH_PULL_L_M_FACTOR`]·n²·L_out, clamp voltage [`PUSH_PULL_CLAMP_FACTOR`]·2·V_in, the
    /// rectifier snubber of [`PUSH_PULL_SNUBBER_RING`], output capacitor `c_out` (F, finite
    /// and positive) and a current sink I_out (so the inductor average is I_out whatever the device
    /// drops), with `devices` (see the field). Needs ΔI > 0.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point, ΔI = 0, or the errors of
    /// [`Self::validate`].
    pub fn from_operating_point(
        op: &PushPullOperatingPoint,
        c_out: f64,
        devices: Vec<TemplateDevice>,
    ) -> Result<Self> {
        let l_out = op.output_inductance()?;
        let n2 = op.n * op.n;
        let l_lk = op.assumed_leakage()?;
        let (r_snubber, c_snubber) = Self::snubber(l_lk, op.n, op.f_sw);
        let t = Self {
            v_in: op.v_in,
            duty: op.duty(),
            f_sw: op.f_sw,
            n: op.n,
            l_lk,
            l_m: PUSH_PULL_L_M_FACTOR * n2 * l_out,
            v_clamp: PUSH_PULL_CLAMP_FACTOR * 2.0 * op.v_in,
            r_snubber,
            c_snubber,
            l_out,
            c_out,
            i_load: op.i_out,
            devices,
        };
        t.validate()?;
        Ok(t)
    }

    /// This template with the total leakage inductance `l_lk` (H, finite, > 0, referred to one primary half)
    /// and the rectifier snubber that belongs to it ([`PUSH_PULL_SNUBBER_RING`]).
    ///
    /// # Errors
    ///
    /// Those of [`Self::validate`].
    pub fn with_leakage(mut self, l_lk: f64) -> Result<Self> {
        check("l_lk", l_lk, true, "H")?;
        self.l_lk = l_lk;
        (self.r_snubber, self.c_snubber) = Self::snubber(l_lk, self.n, self.f_sw);
        self.validate()?;
        Ok(self)
    }

    /// Resistance (Ω) and capacitance (F) of the snubber of [`PUSH_PULL_SNUBBER_RING`].
    fn snubber(l_lk: f64, n: f64, f_sw: f64) -> (f64, f64) {
        let l_sec = 0.5 * l_lk / (n * n);
        let omega = std::f64::consts::TAU * PUSH_PULL_SNUBBER_RING * f_sw;
        let c = 1.0 / (l_sec * omega * omega);
        (2.0 * (l_sec / c).sqrt(), c)
    }

    /// Adds the turn-on energies of the switches and the recovery of the rectifiers (type docs) of one
    /// period of the waveforms `w` of `tc` at `t_j` (°C, one per device) to the losses.
    pub(super) fn add_commutation_losses(
        &self,
        tc: &TemplateCircuit,
        w: &SwitchingResult,
        t_j: &[f64],
        losses: &mut CircuitLosses,
        elements: &mut [ElementLosses],
    ) -> Result<()> {
        let missing = |what: &str| Error::InvalidParameter(format!("push-pull: no {what}"));
        let names = tc.circuit.elements.iter().map(|e| e.name.as_str());
        let l_out = names.clone().position(|n| n == "L_out");
        let l_out = &w.element_currents[l_out.ok_or_else(|| missing("L_out"))?];
        let mut add = |device: usize, element: &str, e: f64, recovery: bool| -> Result<()> {
            let p = e * self.f_sw;
            if !p.is_finite() {
                return Err(Error::NonFinite(format!(
                    "switching loss of {element}: {p} W"
                )));
            }
            losses.devices[device].losses.switching += p;
            let el = elements.iter_mut().find(|x| x.element == element);
            let el = el.ok_or_else(|| missing(element))?;
            *if recovery {
                &mut el.reverse_recovery
            } else {
                &mut el.switching
            } += p;
            Ok(())
        };
        // S_a turns on at 0 and takes the current from D_b, S_b at T/2 from D_a.
        for (k, t) in [(0, 0.0), (1, 0.5 / self.f_sw)] {
            let i_l = w.value_at(l_out, t).max(0.0);
            if let Some((name, model)) = &tc.devices[k].switch {
                let (i_ref, v_ref) = match model {
                    SwitchModel::Mosfet(m) => (m.i_ref, m.v_ref),
                    SwitchModel::Igbt(g) => (g.e_scaling.i_ref, g.e_scaling.v_ref),
                };
                let e_ref = model.switching_energy(true, i_ref, v_ref, t_j[k])?;
                let (i, v) = (i_l / self.n, self.v_in);
                let l_loop = push_pull_loop_inductance(self.l_lk);
                let factor = leakage_turn_on_factor(e_ref, i_ref, v_ref, i, v, l_loop)?;
                let e = factor * model.switching_energy(true, i, v, t_j[k])?;
                add(k, name, e, false)?;
            }
            let r = 3 - k;
            if let Some((name, d)) = &tc.devices[r].diode {
                let e = d.e_rec(0.5 * i_l, 2.0 * self.v_in / self.n, t_j[r])?;
                add(r, name, e, true)?;
            }
        }
        Ok(())
    }

    /// Output capacitance in F for a peak-to-peak output-voltage ripple of
    /// [`PUSH_PULL_V_RIPPLE`]·V_out from the inductor ripple ΔI at the ripple frequency
    /// 2·f_sw: `C = ΔI/(8·2·f_sw·ΔV)` (triangular ripple current into the capacitor,
    /// Erickson & Maksimović, *Fundamentals of Power Electronics*, 3rd ed., ch. 2, output
    /// voltage ripple of the buck).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or ΔI = 0.
    pub fn nominal_c_out(op: &PushPullOperatingPoint) -> Result<f64> {
        op.validate()?;
        check("i_ripple", op.i_ripple, true, "A")?;
        let c = op.i_ripple / (16.0 * op.f_sw * PUSH_PULL_V_RIPPLE * op.v_out);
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
        check("v_clamp", self.v_clamp, true, "V")?;
        check("r_snubber", self.r_snubber, true, "Ω")?;
        check("c_snubber", self.c_snubber, true, "F")?;
        check("l_out", self.l_out, true, "H")?;
        check("c_out", self.c_out, true, "F")?;
        check("i_load", self.i_load, false, "A")?;
        if !(self.duty > 0.0 && self.duty < 0.5) {
            return Err(Error::InvalidParameter(format!(
                "push-pull duty = {} must be in (0, 1/2)",
                self.duty
            )));
        }
        if self.v_clamp <= 2.0 * self.v_in {
            return Err(Error::InvalidParameter(format!(
                "push-pull v_clamp = {} V must be above the blocking voltage 2·v_in = {} V",
                self.v_clamp,
                2.0 * self.v_in
            )));
        }
        if self.devices.len() != PUSH_PULL_DEVICES {
            return Err(Error::InvalidParameter(format!(
                "the push-pull template needs {PUSH_PULL_DEVICES} devices (switches a, b, \
                 rectifiers a, b), got {}",
                self.devices.len()
            )));
        }
        for (k, d) in self.devices.iter().enumerate() {
            let rectifier = k >= 2;
            if rectifier != matches!(d, TemplateDevice::Diode(_)) {
                return Err(Error::InvalidParameter(format!(
                    "push-pull device {k}: the switch positions need switches, the rectifier \
                     positions diodes"
                )));
            }
            d.validate()?;
        }
        Ok(())
    }

    /// Gate signals of `S_a` and `S_b` (see the type documentation).
    pub fn gates(&self) -> [Pwm; 2] {
        let a = Pwm::new(self.f_sw, self.duty);
        let b = Pwm {
            phase: 0.5,
            ..a.clone()
        };
        [a, b]
    }

    /// Initial output inductor current I_v = I_load − ΔI/2 in A of the start state (t = 0,
    /// start of the on-time of `S_a`, end of a freewheeling interval of the ideal circuit),
    /// with the ideal ripple ΔI = (V_in/n − V_o)·D·T/L_out, V_o = 2·D·V_in/n (Erickson &
    /// Maksimović, 3rd ed., ch. 6, push-pull isolated buck; inductor volt-second balance).
    /// Each secondary half carries I_v/2 in it.
    pub fn i_valley(&self) -> f64 {
        let d_i =
            (self.v_in / self.n * (1.0 - 2.0 * self.duty)) * self.duty / (self.l_out * self.f_sw);
        self.i_load - 0.5 * d_i
    }

    /// The four windings `T`, `T.2`, `T.3`, `T.4` of the template circuit (type docs): the
    /// primary halves with n turns and L_σ = l_lk/2, start current 0 A; the secondary halves
    /// with 1 turn and L_σ = l_lk/(2·n²), start currents −I_v/2 (`T.3`, half b) and +I_v/2
    /// (`T.4`, half a) into the dots, I_v = [`Self::i_valley`] (each half carries half the
    /// output-inductor current while both rectifiers freewheel at t = 0).
    pub fn windings(&self) -> [TemplateWinding; 4] {
        let n = self.n;
        let (l_p, l_s) = (0.5 * self.l_lk, 0.5 * self.l_lk / (n * n));
        let i_v = self.i_valley();
        let w = |turns, l_leak, i0| TemplateWinding { turns, l_leak, i0 };
        [
            w(n, l_p, 0.0),
            w(n, l_p, 0.0),
            w(1.0, l_s, -0.5 * i_v),
            w(1.0, l_s, 0.5 * i_v),
        ]
    }

    /// The circuit at junction temperatures `t_j` (°C, one per device).
    pub(super) fn build(&self, t_j: &[f64]) -> Result<TemplateCircuit> {
        let mut c = Circuit::new();
        let g = NodeId::GROUND;
        // Nodes in the order in which the elements below first use them (the node numbering
        // of the hand-placed schematic of jouleon-io).
        let n_in = c.add_node("in");
        let da = c.add_node("da");
        let db = c.add_node("db");
        let sb = c.add_node("sb");
        let m = c.add_node("m");
        let sa = c.add_node("sa");
        let cl = c.add_node("cl");
        let p = c.add_node("p");
        let x = c.add_node("x");
        let out = c.add_node("out");
        let n = self.n;
        c.voltage_source("V_in", n_in, g, Waveform::Dc { value: self.v_in });
        // Initial guess from the ideal circuit at t = 0 ([`Self::i_valley`]): no magnetizing
        // current; output voltage 2·D·V_in/n.
        let i_v = self.i_valley();
        let v0 = 2.0 * self.duty * self.v_in / n;
        let [t1, t2, t3, t4] = self.windings();
        let w = |a, b, tw: TemplateWinding| TransformerWinding {
            i0: tw.i0,
            ..TransformerWinding::new(a, b, tw.turns, 0.0, tw.l_leak)
        };
        c.transformer(
            "T",
            self.l_m,
            &[w(da, n_in, t1), w(n_in, db, t2), w(sb, m, t3), w(m, sa, t4)],
            None,
        );
        let gates = self.gates();
        let v_sw = 2.0 * self.v_in;
        let mut specs = Vec::with_capacity(PUSH_PULL_DEVICES);
        for (k, (name, drain)) in [("S_a", da), ("S_b", db)].into_iter().enumerate() {
            specs.push(self.devices[k].add(&mut c, name, (drain, g), &gates[k], t_j[k], v_sw)?);
        }
        c.diode("D_cla", da, cl, 0.0, super::TEMPLATE_R_OFF, 0.0);
        c.diode("D_clb", db, cl, 0.0, super::TEMPLATE_R_OFF, 0.0);
        c.voltage_source(
            "V_cl",
            cl,
            g,
            Waveform::Dc {
                value: self.v_clamp,
            },
        );
        let v_rev = v_sw / n;
        for (k, (name, anode)) in [("D_a", sa), ("D_b", sb)].into_iter().enumerate() {
            let d = &self.devices[2 + k];
            specs.push(d.add(&mut c, name, (p, anode), &gates[k], t_j[2 + k], v_rev)?);
        }
        c.resistor("R_sn", p, x, self.r_snubber);
        c.capacitor("C_sn", x, m, self.c_snubber, 0.0);
        c.inductor("L_out", p, out, self.l_out, i_v);
        c.capacitor("C_out", out, m, self.c_out, v0);
        c.current_source("I_load", out, m, Waveform::Dc { value: self.i_load });
        prune_nodes(&mut c);
        Ok(TemplateCircuit {
            circuit: c,
            devices: specs,
            period: 1.0 / self.f_sw,
            x0: vec![t1.i0, t2.i0, t3.i0, t4.i0, 0.0, i_v, v0],
        })
    }
}
