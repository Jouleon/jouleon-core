//! IGBT and freewheeling-diode loss model from datasheet parameters.
//!
//! # Conduction
//!
//! The output characteristic is linearised as a threshold voltage plus a slope resistance
//! (Graovac, Pürschel: *IGBT Power Losses Calculation Using the Data-Sheet Parameters*,
//! Infineon application note, v1.1, 2009, section 2; Wintrich, Nicolai, Tursky, Reimann:
//! *Application Manual Power Semiconductors*, 2nd ed., SEMIKRON, 2015, section 3.3):
//!
//! ```text
//! v_CE(i) = V_CE0(T_j) + r_CE(T_j) · i            (IGBT)
//! v_F(i)  = V_F0(T_j)  + r_F(T_j)  · i            (diode)
//! ```
//!
//! Averaging `v · i` over a period gives the conduction loss from the average and RMS current
//! of the device (same sources):
//!
//! ```text
//! P_cond = V_0(T_j) · I_avg + r(T_j) · I_rms²
//! ```
//!
//! Temperature dependence is linear around a reference temperature T_ref. The linear form follows
//! Wintrich et al., section 3.3. The split of units below is this crate's own convention, not
//! taken from that source: the threshold voltage has an absolute coefficient TC_V in V/K, the
//! slope resistance a relative coefficient TC_r in 1/K (as [`super::MosfetParams::r_ds_on_tc`]):
//!
//! ```text
//! V_0(T_j) = V_0,ref + TC_V · (T_j − T_ref)
//! r(T_j)   = r_ref · (1 + TC_r · (T_j − T_ref))
//! ```
//!
//! A relative coefficient TC_V,rel in 1/K, `V_0(T) = V_0,ref·(1 + TC_V,rel·(T − T_ref))`, converts
//! exactly to this form with `TC_V = TC_V,rel · V_0,ref` (V/K). A coefficient fitted from two
//! datasheet curves at T_1 and T_2 is `TC_V = (V_0(T_2) − V_0(T_1)) / (T_2 − T_1)`.
//!
//! **Validity range of the temperature model:** the linear coefficients are fitted between the
//! datasheet temperatures (typically 25 °C and 125 … 175 °C). Outside that range the result is
//! an extrapolation without a warning; it is rejected with an error only where V_0, r or the
//! switching-energy factor would become negative. The same holds for `TC_E` below.
//!
//! # Switching
//!
//! Datasheet energies E_on, E_off (IGBT) and E_rec (diode) are scaled from their test conditions
//! with the semi-empirical law of Wintrich et al., section 3.3 (used by SEMIKRON SemiSel):
//!
//! ```text
//! E(I, V, T_j) = E_ref · (I / I_ref)^K_i · (V / V_ref)^K_v · (1 + TC_E · (T_j − T_ref,E))
//! P_sw = f_sw · E
//! ```
//!
//! Typical exponents from that source: IGBT K_i ≈ 1, K_v ≈ 1.3 … 1.4, TC_E ≈ 0.003 1/K;
//! diode K_i ≈ 0.6, K_v ≈ 0.6, TC_E ≈ 0.006 1/K. With K_i = K_v = 1 and TC_E = 0 the law reduces
//! to the linear scaling of Graovac/Pürschel (section 3).
//!
//! **Sine output (inverter):** the energy law is applied per switching event, so the
//! period-average switching loss over one fundamental period with i = Î·sin θ, where the device
//! switches only in its own half-wave, is
//!
//! ```text
//! P_sw = f_sw · E_ref · (Î / I_ref)^K_i · k(K_i) · (V/V_ref)^K_v · (1 + TC_E·ΔT)
//! k(K_i) = (1/2π) · ∫₀^π sin^K_i θ dθ = Γ((K_i + 1)/2) / (2·√π · Γ(K_i/2 + 1))
//! ```
//!
//! k(1) = 1/π ≈ 0.318310 (the familiar Î/π), k(0.6) ≈ 0.365943. The equivalent switched
//! current to pass as [`SwitchOperatingPoint::i_sw`] is therefore `Î · k(K_i)^(1/K_i)`, which
//! equals Î/π only for K_i = 1. (The Γ form is the Wallis/beta integral, e.g. Abramowitz &
//! Stegun 6.2.1 and 6.2.2.)
//!
//! **Zero current:** for K_i > 0 the energy is 0 at I = 0. For K_i = 0 the energy is independent
//! of current by definition, `(I/I_ref)^0 = 1` also at I = 0 (IEEE `powf(0, 0) = 1`), so E = E_ref
//! there; this is intended.
//!
//! Validity: hard switching, inductive load, gate resistance as in the datasheet test. For
//! measured energies over current, voltage and temperature use
//! [`super::table::SwitchingEnergyTable`] instead.

use serde::{Deserialize, Serialize};

use super::Losses;
use crate::{Error, Result};

/// Absolute zero in °C; junction temperatures must be above it.
const T_ABS_ZERO: f64 = -273.15;

pub(super) fn check_finite(name: &str, x: f64) -> Result<()> {
    if x.is_finite() {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "{name} must be finite, got {x}"
        )))
    }
}

pub(super) fn check_non_negative(name: &str, x: f64) -> Result<()> {
    if x.is_finite() && x >= 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "{name} must be finite and ≥ 0, got {x}"
        )))
    }
}

pub(super) fn check_positive(name: &str, x: f64) -> Result<()> {
    if x.is_finite() && x > 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "{name} must be finite and > 0, got {x}"
        )))
    }
}

pub(super) fn check_t_j(t_j: f64) -> Result<()> {
    if t_j.is_finite() && t_j > T_ABS_ZERO {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "t_j must be finite and > −273.15 °C, got {t_j}"
        )))
    }
}

/// Threshold voltage with absolute linear temperature coefficient, `V_0,ref + TC_V·(T_j − T_ref)`
/// in V. Errors when the result is negative (the coefficient is extrapolated too far).
fn threshold_voltage(name: &str, v_ref: f64, tc: f64, t_ref: f64, t_j: f64) -> Result<f64> {
    check_t_j(t_j)?;
    let v = v_ref + tc * (t_j - t_ref);
    if v.is_finite() && v >= 0.0 {
        Ok(v)
    } else {
        Err(Error::InvalidParameter(format!(
            "{name} at t_j = {t_j} °C is {v} V (< 0): temperature coefficient extrapolated too far"
        )))
    }
}

/// Slope resistance with relative linear temperature coefficient, `r_ref·(1 + TC_r·(T_j − T_ref))`
/// in Ω. Errors when the result is negative.
pub(super) fn slope_resistance(
    name: &str,
    r_ref: f64,
    tc: f64,
    t_ref: f64,
    t_j: f64,
) -> Result<f64> {
    linear_in_temperature(name, "Ω", r_ref, tc, t_ref, t_j)
}

/// `x_ref·(1 + tc·(t_j − t_ref))` in `unit`, checked: `t_j` (°C) valid and the result finite and ≥ 0.
pub(super) fn linear_in_temperature(
    name: &str,
    unit: &str,
    x_ref: f64,
    tc: f64,
    t_ref: f64,
    t_j: f64,
) -> Result<f64> {
    check_t_j(t_j)?;
    let x = x_ref * (1.0 + tc * (t_j - t_ref));
    if x.is_finite() && x >= 0.0 {
        Ok(x)
    } else {
        Err(Error::InvalidParameter(format!(
            "{name} at t_j = {t_j} °C is {x} {unit} (< 0): temperature coefficient extrapolated too far"
        )))
    }
}

/// Scaling law of a datasheet switching energy from its test conditions to an operating point.
///
/// `E(I, V, T_j) = E_ref · (I/I_ref)^k_i · (V/V_ref)^k_v · (1 + tc_e·(T_j − t_j_ref))`
/// (Wintrich et al., *Application Manual Power Semiconductors*, 2nd ed., SEMIKRON, 2015,
/// section 3.3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnergyScaling {
    /// Test current of the datasheet energies in A. Range: > 0.
    pub i_ref: f64,
    /// Test (DC-link) voltage of the datasheet energies in V. Range: > 0.
    pub v_ref: f64,
    /// Test junction temperature of the datasheet energies in °C.
    pub t_j_ref: f64,
    /// Current exponent K_i, dimensionless. Range: ≥ 0 (typ. 1 IGBT, 0.6 diode). K_i = 0 makes
    /// the energy independent of current, including E = E_ref at I = 0.
    pub k_i: f64,
    /// Voltage exponent K_v, dimensionless. Range: ≥ 0 (typ. 1.3–1.4 IGBT, 0.6 diode).
    pub k_v: f64,
    /// Linear temperature coefficient of the energy in 1/K (typ. 0.003 IGBT, 0.006 diode).
    pub tc_e: f64,
}

impl EnergyScaling {
    /// Linear scaling (K_i = K_v = 1, no temperature dependence) from the test point
    /// (`i_ref` in A, `v_ref` in V, `t_j_ref` in °C), as in Graovac/Pürschel, section 3.
    pub fn linear(i_ref: f64, v_ref: f64, t_j_ref: f64) -> Self {
        Self {
            i_ref,
            v_ref,
            t_j_ref,
            k_i: 1.0,
            k_v: 1.0,
            tc_e: 0.0,
        }
    }

    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        check_positive("i_ref", self.i_ref)?;
        check_positive("v_ref", self.v_ref)?;
        check_t_j(self.t_j_ref)?;
        check_non_negative("k_i", self.k_i)?;
        check_non_negative("k_v", self.k_v)?;
        check_finite("tc_e", self.tc_e)
    }

    /// Dimensionless factor `E(I, V, T_j) / E_ref` for switched current `i` in A (≥ 0), blocking
    /// voltage `v` in V (≥ 0) and junction temperature `t_j` in °C.
    ///
    /// Errors on invalid inputs and when the temperature factor becomes negative.
    pub fn factor(&self, i: f64, v: f64, t_j: f64) -> Result<f64> {
        self.validate()?;
        check_non_negative("i", i)?;
        check_non_negative("v", v)?;
        check_t_j(t_j)?;
        let k_t = 1.0 + self.tc_e * (t_j - self.t_j_ref);
        if k_t < 0.0 {
            return Err(Error::InvalidParameter(format!(
                "switching-energy temperature factor at t_j = {t_j} °C is {k_t} (< 0): \
                 tc_e extrapolated too far"
            )));
        }
        let f = (i / self.i_ref).powf(self.k_i) * (v / self.v_ref).powf(self.k_v) * k_t;
        if f.is_finite() {
            Ok(f)
        } else {
            Err(Error::InvalidParameter(format!(
                "switching-energy scaling overflowed at i = {i} A, v = {v} V"
            )))
        }
    }
}

/// Operating point of one switch (IGBT or diode) over a switching or fundamental period.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SwitchOperatingPoint {
    /// Average device current in A. Range: ≥ 0.
    pub i_avg: f64,
    /// RMS device current in A. Range: ≥ `i_avg`.
    pub i_rms: f64,
    /// Current at the switching instants in A. Range: ≥ 0. For a sine output with amplitude Î
    /// use the equivalent value `Î · k(K_i)^(1/K_i)` with the half-wave factor
    /// k(K_i) = (1/2π)·∫₀^π sin^K_i θ dθ (k = 1/π for K_i = 1, 0.365943 for K_i = 0.6), see the
    /// module documentation.
    pub i_sw: f64,
    /// Blocking (DC-link) voltage at the switching instants in V. Range: ≥ 0.
    pub v_sw: f64,
    /// Switching frequency in Hz. Range: ≥ 0.
    pub f_sw: f64,
}

impl SwitchOperatingPoint {
    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        check_non_negative("i_avg", self.i_avg)?;
        check_non_negative("i_rms", self.i_rms)?;
        check_non_negative("i_sw", self.i_sw)?;
        check_non_negative("v_sw", self.v_sw)?;
        check_non_negative("f_sw", self.f_sw)?;
        // RMS ≥ mean (Cauchy–Schwarz): checked by the shared conduction-loss helper.
        conduction(0.0, 0.0, self.i_avg, self.i_rms).map(|_| ())
    }
}

fn conduction(v0: f64, r: f64, i_avg: f64, i_rms: f64) -> Result<f64> {
    check_non_negative("i_avg", i_avg)?;
    check_non_negative("i_rms", i_rms)?;
    // RMS ≥ mean for any waveform (Cauchy–Schwarz); allow rounding in the caller's math.
    if i_rms < i_avg * (1.0 - 1e-12) {
        return Err(Error::InvalidParameter(format!(
            "i_rms ({i_rms} A) must be ≥ i_avg ({i_avg} A)"
        )));
    }
    let p = v0 * i_avg + r * i_rms * i_rms;
    if p.is_finite() {
        Ok(p)
    } else {
        Err(Error::InvalidParameter(format!(
            "conduction loss overflowed at i_avg = {i_avg} A, i_rms = {i_rms} A"
        )))
    }
}

/// `v0 + r·i` in V, error instead of inf.
fn on_state_voltage(name: &str, v0: f64, r: f64, i: f64) -> Result<f64> {
    let v = v0 + r * i;
    if v.is_finite() {
        Ok(v)
    } else {
        Err(Error::InvalidParameter(format!(
            "{name} overflowed at i = {i} A"
        )))
    }
}

fn power(e: f64, f_sw: f64) -> Result<f64> {
    check_non_negative("f_sw", f_sw)?;
    let p = e * f_sw;
    if p.is_finite() {
        Ok(p)
    } else {
        Err(Error::InvalidParameter(format!(
            "switching loss overflowed at f_sw = {f_sw} Hz"
        )))
    }
}

/// IGBT parameters from a datasheet (conduction: linearised output characteristic; switching:
/// E_on/E_off at a test point with [`EnergyScaling`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IgbtParams {
    /// Reference junction temperature of `v_ce0_ref` and `r_ce_ref` in °C.
    pub t_j_ref: f64,
    /// Collector-emitter threshold voltage V_CE0 at `t_j_ref` in V. Range: ≥ 0.
    pub v_ce0_ref: f64,
    /// Absolute temperature coefficient of V_CE0 in V/K (usually < 0, e.g. −1e-3).
    pub v_ce0_tc: f64,
    /// Collector-emitter slope resistance r_CE at `t_j_ref` in Ω. Range: ≥ 0.
    pub r_ce_ref: f64,
    /// Relative temperature coefficient of r_CE in 1/K (e.g. 0.004 for +0.4 %/K).
    pub r_ce_tc: f64,
    /// Turn-on energy E_on at the test point of `e_scaling` in J. Range: ≥ 0.
    pub e_on_ref: f64,
    /// Turn-off energy E_off at the test point of `e_scaling` in J. Range: ≥ 0.
    pub e_off_ref: f64,
    /// Test conditions and scaling law of `e_on_ref` and `e_off_ref`.
    pub e_scaling: EnergyScaling,
}

impl IgbtParams {
    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        check_t_j(self.t_j_ref)?;
        check_non_negative("v_ce0_ref", self.v_ce0_ref)?;
        check_finite("v_ce0_tc", self.v_ce0_tc)?;
        check_non_negative("r_ce_ref", self.r_ce_ref)?;
        check_finite("r_ce_tc", self.r_ce_tc)?;
        check_non_negative("e_on_ref", self.e_on_ref)?;
        check_non_negative("e_off_ref", self.e_off_ref)?;
        self.e_scaling.validate()
    }

    /// Threshold voltage V_CE0 in V at junction temperature `t_j` in °C.
    pub fn v_ce0(&self, t_j: f64) -> Result<f64> {
        self.validate()?;
        threshold_voltage("v_ce0", self.v_ce0_ref, self.v_ce0_tc, self.t_j_ref, t_j)
    }

    /// Slope resistance r_CE in Ω at junction temperature `t_j` in °C.
    pub fn r_ce(&self, t_j: f64) -> Result<f64> {
        self.validate()?;
        slope_resistance("r_ce", self.r_ce_ref, self.r_ce_tc, self.t_j_ref, t_j)
    }

    /// On-state voltage v_CE = V_CE0 + r_CE·i in V for collector current `i` in A (≥ 0) at
    /// junction temperature `t_j` in °C.
    pub fn v_ce(&self, i: f64, t_j: f64) -> Result<f64> {
        check_non_negative("i", i)?;
        on_state_voltage("v_ce", self.v_ce0(t_j)?, self.r_ce(t_j)?, i)
    }

    /// Conduction loss in W: `V_CE0(T_j)·I_avg + r_CE(T_j)·I_rms²` with average and RMS
    /// collector current in A and junction temperature `t_j` in °C (Graovac/Pürschel, section 2).
    pub fn conduction_loss(&self, i_avg: f64, i_rms: f64, t_j: f64) -> Result<f64> {
        conduction(self.v_ce0(t_j)?, self.r_ce(t_j)?, i_avg, i_rms)
    }

    /// Turn-on energy in J for switched current `i` in A, voltage `v` in V and `t_j` in °C.
    pub fn e_on(&self, i: f64, v: f64, t_j: f64) -> Result<f64> {
        self.validate()?;
        Ok(self.e_on_ref * self.e_scaling.factor(i, v, t_j)?)
    }

    /// Turn-off energy in J for switched current `i` in A, voltage `v` in V and `t_j` in °C.
    pub fn e_off(&self, i: f64, v: f64, t_j: f64) -> Result<f64> {
        self.validate()?;
        Ok(self.e_off_ref * self.e_scaling.factor(i, v, t_j)?)
    }

    /// Switching loss in W: `f_sw·(E_on + E_off)` at current `i` in A, voltage `v` in V,
    /// switching frequency `f_sw` in Hz and junction temperature `t_j` in °C.
    pub fn switching_loss(&self, i: f64, v: f64, f_sw: f64, t_j: f64) -> Result<f64> {
        power(self.e_on(i, v, t_j)? + self.e_off(i, v, t_j)?, f_sw)
    }

    /// Conduction and switching loss in W at operating point `op` and junction temperature
    /// `t_j` in °C.
    pub fn losses(&self, op: &SwitchOperatingPoint, t_j: f64) -> Result<Losses> {
        op.validate()?;
        Ok(Losses {
            conduction: self.conduction_loss(op.i_avg, op.i_rms, t_j)?,
            switching: self.switching_loss(op.i_sw, op.v_sw, op.f_sw, t_j)?,
        })
    }
}

/// Freewheeling-diode parameters from a datasheet (conduction: linearised forward
/// characteristic; switching: reverse-recovery energy E_rec at a test point).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiodeParams {
    /// Reference junction temperature of `v_f0_ref` and `r_f_ref` in °C.
    pub t_j_ref: f64,
    /// Forward threshold voltage V_F0 at `t_j_ref` in V. Range: ≥ 0.
    pub v_f0_ref: f64,
    /// Absolute temperature coefficient of V_F0 in V/K (usually < 0, e.g. −2e-3).
    pub v_f0_tc: f64,
    /// Forward slope resistance r_F at `t_j_ref` in Ω. Range: ≥ 0.
    pub r_f_ref: f64,
    /// Relative temperature coefficient of r_F in 1/K.
    pub r_f_tc: f64,
    /// Reverse-recovery energy E_rec at the test point of `e_scaling` in J. Range: ≥ 0.
    pub e_rec_ref: f64,
    /// Whether the diode has a recovery, for the turn-on energy of the switch that commutates with it
    /// ([`super::turn_on`]). `None` (default, omitted in files): it has one if `e_rec_ref` > 0, else unknown. A
    /// diode without recovery has `e_rec_ref` = 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovery: Option<super::FreewheelKind>,
    /// Test conditions and scaling law of `e_rec_ref`.
    pub e_scaling: EnergyScaling,
}

impl DiodeParams {
    /// A synchronous-rectifier MOSFET `m` as an equivalent diode (ideal diode emulation): the
    /// channel is on exactly while forward current flows, so v_F = R_DS(on)(T_j)·i with
    /// V_F0 = 0 V, r_F(T_j) = R_DS(on),25·(1 + TC·(T_j − 25 °C)) (the linear R_DS(on) model
    /// of [`super::MosfetParams::r_ds_on`]), and no recovery energy (the channel turns off at
    /// zero current; body-diode conduction and recovery are neglected). The switching energies
    /// of `m` are not used: a rectifier commutates at zero voltage or zero current.
    pub fn synchronous_rectifier(m: &super::MosfetParams) -> Self {
        Self {
            t_j_ref: 25.0,
            v_f0_ref: 0.0,
            v_f0_tc: 0.0,
            r_f_ref: m.r_ds_on_25,
            r_f_tc: m.r_ds_on_tc,
            e_rec_ref: 0.0,
            recovery: Some(m.freewheel_kind()),
            e_scaling: EnergyScaling::linear(m.i_ref, m.v_ref, 25.0),
        }
    }

    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        check_t_j(self.t_j_ref)?;
        check_non_negative("v_f0_ref", self.v_f0_ref)?;
        check_finite("v_f0_tc", self.v_f0_tc)?;
        check_non_negative("r_f_ref", self.r_f_ref)?;
        check_finite("r_f_tc", self.r_f_tc)?;
        check_non_negative("e_rec_ref", self.e_rec_ref)?;
        if self.recovery == Some(super::FreewheelKind::WithoutRecovery) && self.e_rec_ref > 0.0 {
            return Err(Error::InvalidParameter(format!(
                "a diode without recovery needs e_rec_ref = 0, got {} J",
                self.e_rec_ref
            )));
        }
        self.e_scaling.validate()
    }

    /// Threshold voltage V_F0 in V at junction temperature `t_j` in °C.
    pub fn v_f0(&self, t_j: f64) -> Result<f64> {
        self.validate()?;
        threshold_voltage("v_f0", self.v_f0_ref, self.v_f0_tc, self.t_j_ref, t_j)
    }

    /// Slope resistance r_F in Ω at junction temperature `t_j` in °C.
    pub fn r_f(&self, t_j: f64) -> Result<f64> {
        self.validate()?;
        slope_resistance("r_f", self.r_f_ref, self.r_f_tc, self.t_j_ref, t_j)
    }

    /// Forward voltage v_F = V_F0 + r_F·i in V for forward current `i` in A (≥ 0) at `t_j` in °C.
    pub fn v_f(&self, i: f64, t_j: f64) -> Result<f64> {
        check_non_negative("i", i)?;
        on_state_voltage("v_f", self.v_f0(t_j)?, self.r_f(t_j)?, i)
    }

    /// Conduction loss in W: `V_F0(T_j)·I_avg + r_F(T_j)·I_rms²` with average and RMS forward
    /// current in A and junction temperature `t_j` in °C (Graovac/Pürschel, section 2).
    pub fn conduction_loss(&self, i_avg: f64, i_rms: f64, t_j: f64) -> Result<f64> {
        conduction(self.v_f0(t_j)?, self.r_f(t_j)?, i_avg, i_rms)
    }

    /// Reverse-recovery energy in J for commutated current `i` in A, voltage `v` in V and `t_j`
    /// in °C.
    pub fn e_rec(&self, i: f64, v: f64, t_j: f64) -> Result<f64> {
        self.validate()?;
        Ok(self.e_rec_ref * self.e_scaling.factor(i, v, t_j)?)
    }

    /// Reverse-recovery loss in W: `f_sw·E_rec` (turn-on loss of the diode is neglected,
    /// Graovac/Pürschel, section 3).
    pub fn recovery_loss(&self, i: f64, v: f64, f_sw: f64, t_j: f64) -> Result<f64> {
        power(self.e_rec(i, v, t_j)?, f_sw)
    }

    /// Conduction and recovery loss in W at operating point `op` and junction temperature `t_j`
    /// in °C. The recovery loss is reported as [`Losses::switching`].
    pub fn losses(&self, op: &SwitchOperatingPoint, t_j: f64) -> Result<Losses> {
        op.validate()?;
        Ok(Losses {
            conduction: self.conduction_loss(op.i_avg, op.i_rms, t_j)?,
            switching: self.recovery_loss(op.i_sw, op.v_sw, op.f_sw, t_j)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Generic example IGBT (`example-igbt`), not a real part.
    fn igbt() -> IgbtParams {
        IgbtParams {
            t_j_ref: 25.0,
            v_ce0_ref: 0.8,
            v_ce0_tc: -1e-3,
            r_ce_ref: 0.010,
            r_ce_tc: 0.004,
            e_on_ref: 2e-3,
            e_off_ref: 3e-3,
            e_scaling: EnergyScaling {
                i_ref: 100.0,
                v_ref: 600.0,
                t_j_ref: 125.0,
                k_i: 1.0,
                k_v: 1.4,
                tc_e: 0.003,
            },
        }
    }

    /// Generic example diode (`example-diode`), not a real part.
    fn diode() -> DiodeParams {
        DiodeParams {
            t_j_ref: 25.0,
            v_f0_ref: 1.0,
            v_f0_tc: -2e-3,
            r_f_ref: 0.008,
            r_f_tc: 0.002,
            e_rec_ref: 1e-3,
            recovery: None,
            e_scaling: EnergyScaling {
                i_ref: 100.0,
                v_ref: 600.0,
                t_j_ref: 125.0,
                k_i: 0.6,
                k_v: 0.6,
                tc_e: 0.006,
            },
        }
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-12 * b.abs().max(1e-12)
    }

    #[test]
    fn conduction_parameters_vs_temperature() {
        let t = igbt();
        // ΔT = 100 K: V_CE0 = 0.8 − 0.1 = 0.7 V; r_CE = 10 mΩ · 1.4 = 14 mΩ.
        assert!(close(t.v_ce0(125.0).unwrap(), 0.7));
        assert!(close(t.r_ce(125.0).unwrap(), 0.014));
        // v_CE(100 A) = 0.7 + 1.4 = 2.1 V.
        assert!(close(t.v_ce(100.0, 125.0).unwrap(), 2.1));
        let d = diode();
        // V_F0 = 1.0 − 0.2 = 0.8 V; r_F = 8 mΩ · 1.2 = 9.6 mΩ.
        assert!(close(d.v_f0(125.0).unwrap(), 0.8));
        assert!(close(d.r_f(125.0).unwrap(), 0.0096));
    }

    #[test]
    fn switching_at_datasheet_reference_point() {
        let t = igbt();
        // At (100 A, 600 V, 125 °C): E_on + E_off = 5 mJ, P = 5 mJ · 10 kHz = 50 W.
        assert!(close(t.e_on(100.0, 600.0, 125.0).unwrap(), 2e-3));
        assert!(close(t.e_off(100.0, 600.0, 125.0).unwrap(), 3e-3));
        assert!(close(
            t.switching_loss(100.0, 600.0, 10e3, 125.0).unwrap(),
            50.0
        ));
        let d = diode();
        assert!(close(d.e_rec(100.0, 600.0, 125.0).unwrap(), 1e-3));
        assert!(close(
            d.recovery_loss(100.0, 600.0, 10e3, 125.0).unwrap(),
            10.0
        ));
    }

    #[test]
    fn switching_scaling_current_and_temperature() {
        let t = igbt();
        // K_i = 1: half current halves E_on → 1 mJ.
        assert!(close(t.e_on(50.0, 600.0, 125.0).unwrap(), 1e-3));
        // TC_E = 0.003, ΔT = −100 K: factor 0.7 → E_off = 2.1 mJ.
        assert!(close(t.e_off(100.0, 600.0, 25.0).unwrap(), 2.1e-3));
        // Diode K_i = 0.6 at I = 100 A / 32 = 3.125 A: (2^−5)^0.6 = 2^−3 = 0.125 → 0.125 mJ.
        let d = diode();
        assert!(close(d.e_rec(3.125, 600.0, 125.0).unwrap(), 0.125e-3));
    }

    #[test]
    fn rejects_invalid_inputs() {
        let t = igbt();
        assert!(t.conduction_loss(-1.0, 1.0, 25.0).is_err());
        assert!(t.conduction_loss(1.0, 1.0, f64::NAN).is_err());
        assert!(t.e_on(1.0, -1.0, 25.0).is_err());
        assert!(t.switching_loss(1.0, 1.0, f64::INFINITY, 25.0).is_err());
        // V_CE0 would become negative at 0.8 V / 1 mV/K = 800 K above t_j_ref.
        assert!(t.v_ce0(900.0).is_err());
        let mut bad = igbt();
        bad.e_scaling.i_ref = 0.0;
        assert!(bad.validate().is_err());
        assert!(bad.e_on(1.0, 1.0, 25.0).is_err());
        let op = SwitchOperatingPoint {
            i_avg: 10.0,
            i_rms: 5.0,
            i_sw: 10.0,
            v_sw: 600.0,
            f_sw: 1e3,
        };
        assert!(t.losses(&op, 25.0).is_err());
        // The RMS ≥ mean check also applies to direct calls.
        assert!(t.conduction_loss(10.0, 5.0, 25.0).is_err());
        assert!(diode().conduction_loss(10.0, 5.0, 25.0).is_err());
        // r_CE = 10 Ω at 1e308 A overflows to inf → error, not inf.
        let mut big_r = igbt();
        big_r.r_ce_ref = 10.0;
        assert!(big_r.v_ce(1e308, 25.0).is_err());
    }
}
