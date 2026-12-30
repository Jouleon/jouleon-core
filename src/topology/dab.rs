//! Dual active bridge (DAB) with single phase shift (SPS) modulation, simulation mode 1.
//!
//! # Circuit
//!
//! A primary MOSFET full bridge on the DC voltage V_1 (`v_in`), a series inductance L_s
//! (leakage plus external, referred to the primary), a transformer with the turns ratio
//! n = N_p/N_s and a secondary MOSFET full bridge on the DC voltage V_2 (`v_out`). Both bridges
//! switch with 50 % duty and no dead time; the secondary bridge is delayed by the phase shift
//! φ (`phase_shift`):
//!
//! ```text
//! v_1(θ) = +V_1 on [0, π), −V_1 on [π, 2π)          (primary bridge voltage, θ = ω·t)
//! v_2(θ) = +V_2 on [φ, φ + π), −V_2 elsewhere        (secondary bridge voltage)
//! L_s · di_L/dt = v_1 − n·v_2                        (ω = 2π·f_sw)
//! ```
//!
//! φ > 0 transfers power from V_1 to V_2, φ < 0 back (both directions, −π/2 ≤ φ ≤ π/2).
//!
//! **Switch positions** (the order of the study's part roles, a full-bridge role lists its
//! switches as leg a upper, a lower, b upper, b lower): index 0…3 is the primary bridge (leg a
//! upper on during [0, π), leg b upper during [π, 2π)), index 4…7 the secondary bridge (leg a
//! upper on during [φ, φ + π), leg b upper during [φ + π, φ + 2π)). Each lower switch is the
//! complement of the upper switch of its leg. The primary bridge's leg a drives the dotted
//! end of the primary winding, the secondary bridge's leg a is connected to the dotted end of
//! the secondary winding.
//!
//! # Derivation (Kheraluwala et al. 1992; Krismer 2010, ch. 2)
//!
//! References: M. N. Kheraluwala, R. W. Gascoigne, D. M. Divan, E. D. Baumann, "Performance
//! characterization of a high-power dual active bridge DC-to-DC converter", IEEE Trans. Ind.
//! Appl. 28(6), 1992, pp. 1294–1301 (power transfer and soft-switching boundaries of SPS);
//! F. Krismer, "Modeling and Optimization of Bidirectional Dual Active Bridge DC–DC Converter
//! Topologies", Diss. ETH Zürich No. 19177, 2010, ch. 2 (inductor current at the switching
//! instants of the SPS modulation).
//!
//! With ψ = |φ|, the voltage conversion ratio d = n·V_2/V_1 and ideal switches, the inductor
//! current is piecewise linear and half-wave antisymmetric in steady state,
//! i_L(θ + π) = −i_L(θ) (the bridge voltages are). Integrating `L_s·di_L/dt = v_1 − n·v_2`
//! over the two intervals of a half period and imposing the antisymmetry gives the currents
//! at the switching instants of the primary (θ = 0) and secondary (θ = φ) bridge:
//!
//! ```text
//! I_0 = i_L(0) = (n·V_2·(1 − 2ψ/π) − V_1) / (4·f_sw·L_s)
//! I_φ = i_L(φ) = (V_1·(2ψ/π − 1) + n·V_2) / (4·f_sw·L_s)
//! ```
//!
//! For φ > 0 the current ramps from I_0 to I_φ during [0, ψ) and from I_φ to −I_0 during
//! [ψ, π); for φ < 0 from I_0 to −I_φ during [0, π − ψ) and from −I_φ to −I_0 during
//! [π − ψ, π). Both values depend on |φ| only, so the RMS currents and losses are equal for
//! both power directions. Further:
//!
//! - **Power** (average of v_1·i_L, Kheraluwala et al. 1992, eq. for P):
//!   `P = n·V_1·V_2·φ·(π − |φ|) / (2π²·f_sw·L_s)`.
//! - **RMS inductor current** (mean square of the two linear segments, a ramp from x to y
//!   has the mean square (x² + x·y + y²)/3):
//!   `I_L,rms² = [ψ·(I_0² + I_0·I_φ + I_φ²) + (π − ψ)·(I_0² − I_0·I_φ + I_φ²)] / (3π)`.
//!   The secondary winding carries n·i_L (no magnetizing current), so `I_2,rms = n·I_L,rms`.
//! - **Switch RMS**: each switch conducts its winding current during one half period, and
//!   both halves have the same mean square, so `I_rms = I_L,rms/√2` (primary) and
//!   `n·I_L,rms/√2` (secondary).
//! - **Switch average** (drain to source): `P/(2·V_1)` for each primary switch,
//!   `−P/(2·V_2)` for each secondary switch (the mean of v_k·i over the half period in which a
//!   switch conducts is the port power; secondary switches conduct in the third quadrant when
//!   P > 0).
//!
//! # Switching losses and ZVS
//!
//! Each leg commutates once per half period at the current of its bridge's switching
//! instant; the symmetric hard/soft rule of a phase leg ([`HardSwitchedCurrents`], module
//! [`super::commutation`]) gives per switch either a hard turn-off or a hard turn-on:
//!
//! - **Primary bridge**, leg current out of the switch node at the turn-on of the leg's upper
//!   switch I_0 (leg a; leg b the same by symmetry). Switched current `I_sw,1 = −I_0`:
//!   `I_sw,1 ≥ 0` is zero-voltage switching (ZVS: the turn-on is lossless, the complementary
//!   switch turns off hard at I_sw,1), `I_sw,1 < 0` hard switching (the turn-off is into the
//!   body diode of the turning-off switch and lossless, the turn-on is hard at |I_sw,1|).
//! - **Secondary bridge**, switched current `I_sw,2 = n·I_φ` (secondary side), same rule.
//!
//! ZVS boundaries (I_sw = 0, Kheraluwala et al. 1992): primary bridge ZVS for
//! `|φ| ≥ π/2·(1 − 1/d)` (always for d ≤ 1), secondary bridge ZVS for `|φ| ≥ π/2·(1 − d)`
//! (always for d ≥ 1).
//!
//! The energies scale linearly from the datasheet point like
//! [`MosfetParams::switching_loss`]: primary switches at V_1, secondary switches at V_2:
//! `P_sw = f_sw · E_ref,on/off · (I/I_ref) · (V/V_ref)`. Conduction: `I_rms² · R_DS(on)(T_j)`.
//!
//! Outside this model: magnetizing current, dead time and output-capacitance charge (ZVS here
//! means a turn-on at a reversed current; the C_oss energy needed for a complete ZVS
//! transition is not checked), reverse recovery, winding and core losses of the transformer.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use super::commutation::HardSwitchedCurrents;
use crate::coupling::{solve_network_coupled, FixedPointOptions};
use crate::losses::{Losses, MosfetParams, TurnOnBasis};
use crate::thermal::{SharedHeatsink, SharedHeatsinkTemperatures, ThermalNetwork};
use crate::{Error, Result};

/// Number of switches of the dual active bridge (two full bridges); the length of every
/// per-switch slice of this module.
pub const DAB_SWITCHES: usize = 8;

/// Operating point of the dual active bridge (SI units, angles in rad).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DabOperatingPoint {
    /// Input (primary) DC voltage V_1 in V (finite, > 0).
    pub v_in: f64,
    /// Secondary DC voltage V_2 in V (finite, > 0).
    pub v_out: f64,
    /// Transformer turns ratio N_p/N_s, primary over secondary turns (dimensionless,
    /// finite, > 0).
    pub n: f64,
    /// Series inductance (leakage plus external) referred to the primary in H
    /// (finite, > 0).
    pub l_s: f64,
    /// Phase shift φ of the secondary bridge behind the primary bridge in rad (finite,
    /// −π/2 ≤ φ ≤ π/2); φ > 0 transfers power from the primary to the secondary side,
    /// φ < 0 back.
    pub phase_shift: f64,
    /// Switching frequency in Hz (finite, > 0).
    pub f_sw: f64,
}

/// Inductor and winding currents of the dual active bridge (module docs for the formulas).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DabCurrents {
    /// Inductor (primary winding) current I_0 = i_L(0) in A at the switching instant of the
    /// primary bridge (start of the positive primary half period).
    pub i_0: f64,
    /// Inductor current I_φ = i_L(φ) in A (referred to the primary) at the switching instant
    /// of the secondary bridge (start of the positive secondary half period).
    pub i_phi: f64,
    /// Peak inductor current max(|I_0|, |I_φ|) in A.
    pub i_peak: f64,
    /// RMS inductor (primary winding) current in A.
    pub i_rms: f64,
    /// RMS secondary winding current n·I_L,rms in A.
    pub i_rms_secondary: f64,
    /// Current commutated by each primary leg, −I_0, in A: ≥ 0 is zero-voltage switching.
    pub i_switched_primary: f64,
    /// Current commutated by each secondary leg, n·I_φ (secondary side), in A: ≥ 0 is
    /// zero-voltage switching.
    pub i_switched_secondary: f64,
    /// The primary bridge switches at zero voltage (`i_switched_primary ≥ 0`).
    pub zvs_primary: bool,
    /// The secondary bridge switches at zero voltage (`i_switched_secondary ≥ 0`).
    pub zvs_secondary: bool,
}

/// Currents and losses of one switch of the dual active bridge.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct DabSwitch {
    /// RMS current in A (≥ 0).
    pub i_rms: f64,
    /// Average drain-to-source current in A (signed): P/(2·V_1) primary, −P/(2·V_2)
    /// secondary.
    pub i_avg: f64,
    /// Hard-switched turn-on current in A (≥ 0; 0 for a zero-voltage turn-on).
    pub i_turn_on: f64,
    /// Hard-switched turn-off current in A (≥ 0; 0 for a turn-off into the body diode).
    pub i_turn_off: f64,
    /// How E_on fits the freewheeling device, the other switch of the leg; `None` without a hard turn-on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_on: Option<TurnOnBasis>,
    /// Conduction and switching loss in W.
    pub losses: Losses,
}

/// Loss result of the dual active bridge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DabLosses {
    /// Inductor and winding currents.
    pub currents: DabCurrents,
    /// The [`DAB_SWITCHES`] switches in position order (module docs).
    pub switches: Vec<DabSwitch>,
}

impl DabLosses {
    /// Total loss of all switches in W.
    pub fn total(&self) -> f64 {
        self.switches.iter().map(|s| s.losses.total()).sum()
    }

    /// Total loss (W) per switch, in position order.
    pub fn switch_totals(&self) -> Vec<f64> {
        self.switches.iter().map(|s| s.losses.total()).collect()
    }
}

/// Result of [`DabOperatingPoint::losses_coupled`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DabThermalResult {
    /// Losses at the junction temperatures below.
    pub losses: DabLosses,
    /// Junction temperature per switch in °C, in position order.
    pub t_j: Vec<f64>,
    /// Fixed-point iterations.
    pub iterations: usize,
}

/// Result of [`DabOperatingPoint::losses_coupled_shared_heatsink`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DabSharedHeatsinkResult {
    /// Losses at the junction temperatures of `temperatures`.
    pub losses: DabLosses,
    /// Junction, case and heat-sink temperatures in °C; device k is switch position k.
    pub temperatures: SharedHeatsinkTemperatures,
    /// Fixed-point iterations.
    pub iterations: usize,
}

impl DabOperatingPoint {
    /// Checks the operating point: all fields finite, `v_in`, `v_out` (V), `n`, `l_s` (H) and
    /// `f_sw` (Hz) > 0, `|phase_shift| ≤ π/2` (rad). Returns [`Error::InvalidParameter`]
    /// otherwise.
    pub fn validate(&self) -> Result<()> {
        let fields = [
            ("v_in", self.v_in, "V"),
            ("v_out", self.v_out, "V"),
            ("n", self.n, ""),
            ("l_s", self.l_s, "H"),
            ("f_sw", self.f_sw, "Hz"),
        ];
        for (name, x, unit) in fields {
            if !(x.is_finite() && x > 0.0) {
                return Err(Error::InvalidParameter(format!(
                    "DAB operating point: {name} = {x} {unit} must be finite and > 0"
                )));
            }
        }
        let phi = self.phase_shift;
        if !(phi.is_finite() && phi.abs() <= 0.5 * PI) {
            return Err(Error::InvalidParameter(format!(
                "DAB operating point: phase_shift = {phi} rad must be finite with |φ| ≤ π/2"
            )));
        }
        Ok(())
    }

    /// Voltage conversion ratio d = n·V_2/V_1 (dimensionless).
    pub fn voltage_ratio(&self) -> f64 {
        self.n * self.v_out / self.v_in
    }

    /// Smallest |φ| in rad for zero-voltage switching of (primary, secondary) bridge:
    /// `(π/2·max(0, 1 − 1/d), π/2·max(0, 1 − d))` with d = n·V_2/V_1 (module docs,
    /// Kheraluwala et al. 1992).
    pub fn zvs_phase_shift_limits(&self) -> (f64, f64) {
        let d = self.voltage_ratio();
        (
            0.5 * PI * (1.0 - 1.0 / d).max(0.0),
            0.5 * PI * (1.0 - d).max(0.0),
        )
    }

    /// Signed power in W transferred from the primary to the secondary DC port,
    /// `P = n·V_1·V_2·φ·(π − |φ|)/(2π²·f_sw·L_s)` (Kheraluwala et al. 1992): P > 0 for
    /// φ > 0 (V_2 receives P), P < 0 for φ < 0 (V_2 delivers |P|). Mode 1 is lossless in
    /// the power stage, so it is both the input and the output power of the ideal converter;
    /// [`super::efficiency`] takes this signed value.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point ([`Self::validate`]) or a
    /// non-finite result (overflow).
    pub fn p_out(&self) -> Result<f64> {
        self.validate()?;
        let phi = self.phase_shift;
        super::finite_power(
            "DAB p_out",
            self.n * self.v_in * self.v_out * phi * (PI - phi.abs())
                / (2.0 * PI * PI * self.f_sw * self.l_s),
        )
    }

    /// Average current in A drawn from the primary DC port V_1, `P/V_1` with the signed
    /// power of [`Self::p_out`] (power balance of the lossless mode-1 converter; negative
    /// when power flows back, φ < 0).
    ///
    /// # Errors
    ///
    /// As [`Self::p_out`].
    pub fn i_in_avg(&self) -> Result<f64> {
        Ok(self.p_out()? / self.v_in)
    }

    /// Average current in A delivered into the secondary DC port V_2, `P/V_2` with the signed
    /// power of [`Self::p_out`] (power balance of the lossless mode-1 converter).
    ///
    /// # Errors
    ///
    /// As [`Self::p_out`].
    pub fn i_out_avg(&self) -> Result<f64> {
        Ok(self.p_out()? / self.v_out)
    }

    /// Inductor and winding currents (module docs).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point ([`Self::validate`]) or a
    /// non-finite result (overflow).
    pub fn currents(&self) -> Result<DabCurrents> {
        self.validate()?;
        let psi = self.phase_shift.abs();
        let k = 4.0 * self.f_sw * self.l_s;
        let nv2 = self.n * self.v_out;
        let i_0 = (nv2 * (1.0 - 2.0 * psi / PI) - self.v_in) / k;
        let i_phi = (self.v_in * (2.0 * psi / PI - 1.0) + nv2) / k;
        let ms = (psi * (i_0 * i_0 + i_0 * i_phi + i_phi * i_phi)
            + (PI - psi) * (i_0 * i_0 - i_0 * i_phi + i_phi * i_phi))
            / (3.0 * PI);
        let i_rms = ms.max(0.0).sqrt();
        let c = DabCurrents {
            i_0,
            i_phi,
            i_peak: i_0.abs().max(i_phi.abs()),
            i_rms,
            i_rms_secondary: self.n * i_rms,
            i_switched_primary: -i_0,
            i_switched_secondary: self.n * i_phi,
            zvs_primary: -i_0 >= 0.0,
            zvs_secondary: i_phi >= 0.0,
        };
        let all = [
            c.i_0,
            c.i_phi,
            c.i_rms,
            c.i_rms_secondary,
            c.i_switched_secondary,
        ];
        if all.iter().all(|x| x.is_finite()) {
            Ok(c)
        } else {
            Err(Error::InvalidParameter(format!(
                "DAB currents are not finite (overflow) for {self:?}"
            )))
        }
    }

    /// Losses of the [`DAB_SWITCHES`] switches `switches` (position order, module docs) at the
    /// junction temperatures `t_j` (°C, one per switch).
    ///
    /// Conduction `I_rms²·R_DS(on)(T_j)`; switching by the leg rule of
    /// [`HardSwitchedCurrents`] at the switched currents of [`Self::currents`], primary
    /// energies scaled at V_1, secondary at V_2 (module docs).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point, a slice length other than
    /// [`DAB_SWITCHES`], invalid MOSFET parameters, a junction temperature that is not finite
    /// or not above −273.15 °C, a negative R_DS(on) at that temperature or a non-finite
    /// result. Never NaN.
    pub fn losses(&self, switches: &[MosfetParams], t_j: &[f64]) -> Result<DabLosses> {
        let c = self.currents()?;
        check_switches(switches, t_j)?;
        let p = self.p_out()?;
        let pri = HardSwitchedCurrents::from_commutation_currents(c.i_0, -c.i_0)?;
        let sec = HardSwitchedCurrents::from_commutation_currents(
            -c.i_switched_secondary,
            c.i_switched_secondary,
        )?;
        let mut out = Vec::with_capacity(DAB_SWITCHES);
        for leg in 0..4 {
            let (hard, v, i_rms, i_avg) = if leg < 2 {
                (pri, self.v_in, c.i_rms / 2f64.sqrt(), p / (2.0 * self.v_in))
            } else {
                (
                    sec,
                    self.v_out,
                    c.i_rms_secondary / 2f64.sqrt(),
                    -p / (2.0 * self.v_out),
                )
            };
            let (hs, ls) = (&switches[2 * leg], &switches[2 * leg + 1]);
            let (sw_hs, sw_ls) = hard.mosfet_switching_losses(
                hs,
                ls,
                v,
                self.f_sw,
                (t_j[2 * leg], t_j[2 * leg + 1]),
            )?;
            let basis = hard.turn_on_basis(hs, ls);
            let of_hs = (sw_hs, hard.hs_turn_on, hard.hs_turn_off, basis.0);
            let of_ls = (sw_ls, hard.ls_turn_on, hard.ls_turn_off, basis.1);
            for (fet, t, (sw, on, off, turn_on)) in
                [(hs, t_j[2 * leg], of_hs), (ls, t_j[2 * leg + 1], of_ls)]
            {
                out.push(DabSwitch {
                    i_rms,
                    i_avg,
                    i_turn_on: on,
                    i_turn_off: off,
                    turn_on,
                    losses: Losses {
                        conduction: fet.conduction_loss(i_rms, t),
                        switching: sw,
                    },
                });
            }
        }
        let res = DabLosses {
            currents: c,
            switches: out,
        };
        if res
            .switches
            .iter()
            .all(|s| s.losses.conduction.is_finite() && s.i_avg.is_finite())
        {
            Ok(res)
        } else {
            Err(Error::InvalidParameter(format!(
                "DAB losses are not finite (overflow) for {self:?}"
            )))
        }
    }

    /// Losses and junction temperatures with electro-thermal coupling, each switch on its own
    /// thermal path `r_th_ja` (K/W, finite and > 0, one per switch) to ambient `t_ambient`
    /// (°C). The steady state `T_j,k = T_a + R_th,ja,k · P_k(T_j,k)` of all switches is solved
    /// by [`solve_network_coupled`] with `options` (only the conduction loss depends on T_j).
    ///
    /// # Errors
    ///
    /// Those of [`Self::losses`], [`Error::InvalidParameter`] for a thermal resistance that is
    /// not finite and > 0 or a slice of the wrong length, and [`Error::ThermalRunaway`] /
    /// [`Error::NoConvergence`] of the fixed point.
    pub fn losses_coupled(
        &self,
        switches: &[MosfetParams],
        r_th_ja: &[f64],
        t_ambient: f64,
        options: &FixedPointOptions,
    ) -> Result<DabThermalResult> {
        self.validate()?;
        check_len("r_th_ja", r_th_ja.len())?;
        check_switches(switches, &[t_ambient; DAB_SWITCHES])?;
        let mut net = ThermalNetwork::new(DAB_SWITCHES);
        for (k, &r) in r_th_ja.iter().enumerate() {
            net.add_resistance(Some(k), None, r)?;
        }
        let nodes: Vec<usize> = (0..DAB_SWITCHES).collect();
        let res = solve_network_coupled(
            &net,
            &nodes,
            |t| Ok(self.losses(switches, t)?.switch_totals()),
            t_ambient,
            options,
        )?;
        Ok(DabThermalResult {
            losses: self.losses(switches, &res.t_j)?,
            t_j: res.t_j,
            iterations: res.iterations,
        })
    }

    /// Losses and junction temperatures of all switches on one shared heat sink with
    /// [`DAB_SWITCHES`] devices (device k is switch position k), solved by
    /// [`SharedHeatsink::solve_coupled`] from ambient `t_ambient` (°C) with `options`.
    ///
    /// # Errors
    ///
    /// Those of [`Self::losses`], [`Error::InvalidParameter`] for a heat sink with another
    /// device count or invalid resistances, and [`Error::ThermalRunaway`] /
    /// [`Error::NoConvergence`] of the fixed point.
    pub fn losses_coupled_shared_heatsink(
        &self,
        switches: &[MosfetParams],
        heatsink: &SharedHeatsink,
        t_ambient: f64,
        options: &FixedPointOptions,
    ) -> Result<DabSharedHeatsinkResult> {
        self.validate()?;
        check_switches(switches, &[t_ambient; DAB_SWITCHES])?;
        if heatsink.devices.len() != DAB_SWITCHES {
            return Err(Error::InvalidParameter(format!(
                "DAB heat sink needs {DAB_SWITCHES} devices (primary, then secondary bridge), \
                 got {}",
                heatsink.devices.len()
            )));
        }
        let (temperatures, res) = heatsink.solve_coupled(
            |t| Ok(self.losses(switches, t)?.switch_totals()),
            t_ambient,
            options,
        )?;
        Ok(DabSharedHeatsinkResult {
            losses: self.losses(switches, &res.t_j)?,
            temperatures,
            iterations: res.iterations,
        })
    }
}

fn check_len(name: &str, len: usize) -> Result<()> {
    if len == DAB_SWITCHES {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "DAB: {name} needs {DAB_SWITCHES} values (one per switch), got {len}"
        )))
    }
}

/// Validates the switches and their junction temperatures (°C).
fn check_switches(switches: &[MosfetParams], t_j: &[f64]) -> Result<()> {
    check_len("switches", switches.len())?;
    check_len("t_j", t_j.len())?;
    for (k, (fet, &t)) in switches.iter().zip(t_j).enumerate() {
        let tag = |e: Error| match e {
            Error::InvalidParameter(m) => Error::InvalidParameter(format!("DAB switch {k}: {m}")),
            other => other,
        };
        fet.validate().map_err(tag)?;
        fet.r_ds_on_checked(t).map_err(tag)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_6;

    use super::*;

    fn close(got: f64, want: f64, rel: f64) {
        assert!(
            (got - want).abs() <= rel * want.abs().max(1e-12),
            "got {got}, want {want}"
        );
    }

    /// `example-sic-1200v`: 25 mΩ, 0.004 1/K, E_on 500 µJ, E_off 150 µJ at 40 A / 800 V.
    fn sic() -> MosfetParams {
        MosfetParams {
            r_ds_on_25: 25e-3,
            r_ds_on_tc: 0.004,
            e_on_ref: 500e-6,
            e_off_ref: 150e-6,
            i_ref: 40.0,
            v_ref: 800.0,
            e_on_tc: 0.0,
            e_off_tc: 0.0,
            freewheel: Default::default(),
        }
    }

    /// `example-gan-650v`: 50 mΩ, 0.01 1/K, E_on 15 µJ, E_off 5 µJ at 15 A / 400 V.
    fn gan() -> MosfetParams {
        MosfetParams {
            r_ds_on_25: 50e-3,
            r_ds_on_tc: 0.010,
            e_on_ref: 15e-6,
            e_off_ref: 5e-6,
            i_ref: 15.0,
            v_ref: 400.0,
            e_on_tc: 0.0,
            e_off_tc: 0.0,
            freewheel: Default::default(),
        }
    }

    fn fets() -> Vec<MosfetParams> {
        let mut v = vec![sic(); 4];
        v.extend(vec![gan(); 4]);
        v
    }

    fn op(v_out: f64, phase_shift: f64) -> DabOperatingPoint {
        DabOperatingPoint {
            v_in: 800.0,
            v_out,
            n: 2.0,
            l_s: 60e-6,
            phase_shift,
            f_sw: 100e3,
        }
    }

    #[test]
    fn matched_ratio_by_hand() {
        // d = 1, φ = π/6: flat-top current, I_p = V_1·φ/(ω·L_s) = 800·(π/6)/(2π·1e5·60e-6)
        // = 100/9 A; I_rms² = I_p²·(1 − 2φ/(3π)) = I_p²·8/9 (ramp over φ, flat over π − φ).
        let o = op(400.0, FRAC_PI_6);
        let c = o.currents().unwrap();
        let i_p = 100.0 / 9.0;
        close(c.i_0, -i_p, 1e-14);
        close(c.i_phi, i_p, 1e-14);
        close(c.i_rms, i_p * (8.0f64 / 9.0).sqrt(), 1e-14);
        close(c.i_rms_secondary, 2.0 * c.i_rms, 1e-15);
        assert!(c.zvs_primary && c.zvs_secondary);
        // P = n·V_1·V_2·φ(π − φ)/(2π²·f·L) = 640000·(5π²/36)/(12π²) = 200000/27 W.
        close(o.p_out().unwrap(), 200000.0 / 27.0, 1e-14);
        // Losses at 25 °C: switch I_rms² = I_L,rms²/2 = I_p²·4/9 (primary).
        let l = o.losses(&fets(), &[25.0; 8]).unwrap();
        for s in &l.switches[..4] {
            // (I_p²·4/9)·25 mΩ and 1e5·150 µJ·(I_p/40)·(800/800).
            close(s.losses.conduction, i_p * i_p * 4.0 / 9.0 * 25e-3, 1e-13);
            close(s.losses.switching, 1e5 * 150e-6 * i_p / 40.0, 1e-13);
            close(s.i_avg, 200000.0 / 27.0 / 1600.0, 1e-13);
        }
        for s in &l.switches[4..] {
            // Secondary: n²·I_p²·4/9·50 mΩ and 1e5·5 µJ·(2·I_p/15)·(400/400).
            close(
                s.losses.conduction,
                4.0 * i_p * i_p * 4.0 / 9.0 * 50e-3,
                1e-13,
            );
            close(s.losses.switching, 1e5 * 5e-6 * 2.0 * i_p / 15.0, 1e-13);
            close(s.i_avg, -200000.0 / 27.0 / 800.0, 1e-13);
        }
        // ZVS: every switch has exactly one hard turn-off at its bridge's switched current.
        for (k, s) in l.switches.iter().enumerate() {
            let i = if k < 4 { i_p } else { 2.0 * i_p };
            assert_eq!(s.i_turn_on, 0.0, "{k}");
            close(s.i_turn_off, i, 1e-14);
        }
    }

    #[test]
    fn both_directions_have_equal_losses_and_opposite_power() {
        for (v_out, phi) in [(400.0, 0.5), (300.0, 0.2), (450.0, 0.05), (350.0, 1.5)] {
            let a = op(v_out, phi);
            let b = op(v_out, -phi);
            let la = a.losses(&fets(), &[60.0; 8]).unwrap();
            let lb = b.losses(&fets(), &[60.0; 8]).unwrap();
            assert_eq!(la.currents, lb.currents);
            for (x, y) in la.switches.iter().zip(&lb.switches) {
                assert_eq!(x.losses, y.losses);
                assert_eq!(x.i_avg, -y.i_avg);
            }
            assert_eq!(a.p_out().unwrap(), -b.p_out().unwrap());
        }
    }

    #[test]
    fn port_power_equals_average_switch_currents() {
        // V_1 times the average current drawn by two primary switches in series (one leg
        // upper + other leg lower per half period, two such pairs) is P: 2·I_avg·V_1 = P.
        let o = op(300.0, 0.7);
        let l = o.losses(&fets(), &[25.0; 8]).unwrap();
        let p = o.p_out().unwrap();
        close(2.0 * l.switches[0].i_avg * o.v_in, p, 1e-14);
        close(-2.0 * l.switches[4].i_avg * o.v_out, p, 1e-14);
        // Energy balance of the I²R split: Σ_primary I_rms² = 2·I_L,rms² (two switches carry
        // i_L at any time), Σ_secondary = 2·n²·I_L,rms².
        let c = l.currents;
        let s1: f64 = l.switches[..4].iter().map(|s| s.i_rms * s.i_rms).sum();
        let s2: f64 = l.switches[4..].iter().map(|s| s.i_rms * s.i_rms).sum();
        close(s1, 2.0 * c.i_rms * c.i_rms, 1e-14);
        close(s2, 2.0 * c.i_rms_secondary * c.i_rms_secondary, 1e-14);
    }

    #[test]
    fn zvs_boundaries() {
        // d = 0.75: secondary ZVS from |φ| = π/2·0.25 = π/8, primary always.
        let o = op(300.0, PI / 8.0);
        let (p, s) = o.zvs_phase_shift_limits();
        assert_eq!(p, 0.0);
        close(s, PI / 8.0, 1e-15);
        let c = o.currents().unwrap();
        assert!(c.i_switched_secondary.abs() < 1e-12, "{c:?}");
        let below = op(300.0, 0.2).currents().unwrap();
        assert!(!below.zvs_secondary && below.zvs_primary);
        // d = 1.25 (V_2 = 500 V): primary ZVS from |φ| = π/2·(1 − 0.8) = π/10.
        let o = op(500.0, -PI / 10.0);
        let (p, s) = o.zvs_phase_shift_limits();
        close(p, PI / 10.0, 1e-15);
        assert_eq!(s, 0.0);
        assert!(o.currents().unwrap().i_switched_primary.abs() < 1e-12);
        assert!(!op(500.0, 0.2).currents().unwrap().zvs_primary);
    }

    #[test]
    fn hard_switching_moves_loss_to_turn_on() {
        // d = 0.75, φ = 0.2 < π/8: secondary hard switched at |n·I_φ| (Python oracle of the
        // closed form: I_φ = −4.089201517549455 A), E_on scaled at V_2 = 300 V.
        let o = op(300.0, 0.2);
        let l = o.losses(&fets(), &[25.0; 8]).unwrap();
        let i = 2.0 * 4.089201517549455;
        for s in &l.switches[4..] {
            assert_eq!(s.i_turn_off, 0.0);
            close(s.i_turn_on, i, 1e-13);
            close(
                s.losses.switching,
                1e5 * 15e-6 * i / 15.0 * 300.0 / 400.0,
                1e-13,
            );
        }
        for s in &l.switches[..4] {
            assert_eq!(s.i_turn_on, 0.0);
            close(s.i_turn_off, 11.51643219517124, 1e-13);
        }
    }

    #[test]
    fn coupled_matches_independent_fixed_point() {
        // Only R_DS(on) depends on T_j, linearly: T_j = (T_a + R·(P_c0·(1 − 25α) + P_sw))/
        // (1 − R·P_c0·α) with P_c0 = I_rms²·R_25 (closed form of the linear fixed point).
        let o = op(400.0, FRAC_PI_6);
        let r = [2.35, 2.35, 2.35, 2.35, 2.6, 2.6, 2.6, 2.6];
        let res = o
            .losses_coupled(&fets(), &r, 40.0, &FixedPointOptions::default())
            .unwrap();
        let l25 = o.losses(&fets(), &[25.0; 8]).unwrap();
        for (k, (fet, s)) in fets().iter().zip(&l25.switches).enumerate() {
            let p_c0 = s.losses.conduction;
            let a = fet.r_ds_on_tc;
            let want = (40.0 + r[k] * (p_c0 * (1.0 - 25.0 * a) + s.losses.switching))
                / (1.0 - r[k] * p_c0 * a);
            close(res.t_j[k], want, 1e-6);
        }
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let good = op(400.0, 0.3);
        let bad = [
            DabOperatingPoint { v_in: 0.0, ..good },
            DabOperatingPoint {
                v_out: -1.0,
                ..good
            },
            DabOperatingPoint { n: 0.0, ..good },
            DabOperatingPoint {
                l_s: f64::NAN,
                ..good
            },
            DabOperatingPoint { f_sw: 0.0, ..good },
            DabOperatingPoint {
                phase_shift: 1.6,
                ..good
            },
            DabOperatingPoint {
                phase_shift: f64::INFINITY,
                ..good
            },
        ];
        for b in bad {
            assert!(
                matches!(b.validate(), Err(Error::InvalidParameter(_))),
                "{b:?}"
            );
            assert!(b.losses(&fets(), &[25.0; 8]).is_err());
            assert!(b.p_out().is_err());
        }
        assert!(good.losses(&fets()[..7], &[25.0; 7]).is_err());
        assert!(good.losses(&fets(), &[25.0; 7]).is_err());
        assert!(good.losses(&fets(), &[f64::NAN; 8]).is_err());
        let mut f = fets();
        f[5].i_ref = 0.0;
        assert!(good.losses(&f, &[25.0; 8]).is_err());
        let o = FixedPointOptions::default();
        assert!(good.losses_coupled(&fets(), &[1.0; 7], 40.0, &o).is_err());
        assert!(good.losses_coupled(&fets(), &[0.0; 8], 40.0, &o).is_err());
        // Overflow is an error, not inf.
        let huge = DabOperatingPoint {
            v_in: 1e300,
            v_out: 1e300,
            l_s: 1e-300,
            ..good
        };
        assert!(huge.losses(&fets(), &[25.0; 8]).is_err());
    }

    #[test]
    fn runaway_is_an_error() {
        let r = op(400.0, FRAC_PI_6).losses_coupled(
            &fets(),
            &[1e4; 8],
            40.0,
            &FixedPointOptions::default(),
        );
        assert!(
            matches!(
                r,
                Err(Error::ThermalRunaway { .. }) | Err(Error::NoConvergence { .. })
            ),
            "{r:?}"
        );
    }
}
