//! Synchronous or asynchronous boost converter (non-isolated step-up), simulation mode 1.
//!
//! Circuit: input source V_in, inductor L, low-side (main) switch Q from the switch node to
//! ground, high-side rectifier from the switch node to the output held at V_out: a
//! synchronous MOSFET ([`BoostRectifier::Synchronous`]) or a boost diode
//! ([`BoostRectifier::Diode`], asynchronous boost). The inductor current i_L is positive from
//! V_in towards the switch node.
//!
//! # Model
//!
//! The ideal lossless converter (Erickson & Maksimović, *Fundamentals of Power Electronics*,
//! 3rd ed., ch. 2 and 5) fixes the duty and the average currents from the operating point:
//!
//! ```text
//! M = V_out/V_in = 1/(1 − D)          (CCM, volt-second balance, ch. 2)
//! D_c = 1 − V_in/V_out                (duty of the CCM)
//! I_L = I_out/(1 − D) = I_out·V_out/V_in   (average inductor current, charge balance)
//! L = V_in·D_c/(ΔI·f_sw)              (the ripple ΔI of the operating point fixes L)
//! ```
//!
//! **CCM** (valley I_v = I_L − ΔI/2 ≥ 0, or a synchronous rectifier in forced CCM): the
//! inductor current is a triangle between I_v and the peak I_p = I_L + ΔI/2. Q carries it
//! for D_c·T, the rectifier for (1 − D_c)·T:
//!
//! ```text
//! I_L,rms² = I_L² + ΔI²/12;  I_Q,rms = I_L,rms·√D_c;  I_R,rms = I_L,rms·√(1 − D_c);  I_R,avg = I_out
//! ```
//!
//! **DCM** (asynchronous boost with I_L < ΔI/2, i.e. K < K_crit(D) = D(1 − D)² with
//! K = 2L/(R·T), R = V_out/I_out; ch. 5, section 5.2): the inductor current is zero at the
//! end of every period. The duty follows from `M = (1 + √(1 + 4D²/K))/2` (ch. 5, boost
//! DCM conversion ratio), solved for D with the given M:
//!
//! ```text
//! D = √(K·M·(M − 1)) = D_c·√(2·I_L/ΔI),   i_pk = V_in·D·T/L = √(2·I_L·ΔI),
//! D_2 = D·V_in/(V_out − V_in)  (rectifier conduction),   D + D_2 = √(2·I_L/ΔI) < 1
//! ```
//!
//! Q carries a triangle 0 → i_pk for D·T (RMS² = i_pk²·D/3), the diode i_pk → 0 for D_2·T
//! (RMS² = i_pk²·D_2/3, average I_out). At the boundary I_L = ΔI/2 both models give D = D_c,
//! i_pk = ΔI.
//!
//! **Switching losses** follow the hard/soft rule of a phase leg ([`HardSwitchedCurrents`],
//! issue #42) with the boost mapping: the leg runs from V_out (rail) to ground, the rectifier
//! is the high side, Q the low side, and the buck-convention current out of the switch node is
//! −i_L. So Q turns on hard at the valley I_v > 0 and off hard at the peak I_p > 0
//! (energies scaled at V_out); a synchronous rectifier turns on at zero voltage (its body
//! diode conducts) and turns off hard only when the valley is negative (forced CCM, at
//! |I_v|). A diode rectifier adds its reverse-recovery loss f_sw·E_rec(I_v, V_out) at the
//! valley (CCM), and E_on of Q is the energy measured with a device of the same kind
//! ([`crate::losses::turn_on`]); in DCM Q turns on at 0 A and the diode turns off at 0 A, so only the turn-off
//! of Q at i_pk is counted. Energies scale linearly from the datasheet point
//! (MOSFET, [`MosfetParams`]) or by the diode's [`crate::losses::EnergyScaling`].
//! Commutation energies of the output capacitances and dead-time conduction are outside the
//! model, as for the buck.

use serde::{Deserialize, Serialize};

use super::commutation::HardSwitchedCurrents;
use crate::coupling::{check_thermal_inputs, solve_junction_temperature, FixedPointOptions};
use crate::losses::turn_on::is_hard_turn_on;
use crate::losses::{DiodeParams, Losses, MosfetParams, TurnOnBasis};
use crate::thermal::{SharedHeatsink, SharedHeatsinkTemperatures};
use crate::{Error, Result};

/// Operating point of the boost converter (SI units).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoostOperatingPoint {
    /// Input DC voltage in V (finite, > 0).
    pub v_in: f64,
    /// Output DC voltage in V (finite, > v_in).
    pub v_out: f64,
    /// Output (load) DC current in A (finite, ≥ 0).
    pub i_out: f64,
    /// Peak-to-peak inductor ripple current in A of the CCM (finite, ≥ 0): fixes the
    /// inductance L = V_in·D_c/(ΔI·f_sw). 0: ideal (infinite) inductance, no ripple.
    pub i_ripple: f64,
    /// Switching frequency in Hz (finite, > 0).
    pub f_sw: f64,
}

/// The high-side rectifier of a boost converter and its loss model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BoostRectifier {
    /// Synchronous MOSFET (conduction R_DS(on)·I_rms², switching as [`MosfetParams`]): the
    /// converter stays in (forced) continuous conduction.
    Synchronous(MosfetParams),
    /// Boost diode (conduction V_F0·I_avg + r_F·I_rms², reverse recovery E_rec): the
    /// converter enters DCM when the current reaches zero.
    Diode(DiodeParams),
}

/// Conduction mode of the inductor current.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoostMode {
    /// Continuous conduction, including the forced CCM of a synchronous rectifier with a
    /// negative valley current.
    Ccm,
    /// Discontinuous conduction (diode rectifier, I_L < ΔI/2).
    Dcm,
}

/// Currents of the boost converter over one switching period (lossless model, see the module
/// documentation). Currents in A, fractions dimensionless.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoostWaveform {
    /// Conduction mode.
    pub mode: BoostMode,
    /// Duty cycle of Q (on-time/T, 0 < D < 1): D_c in CCM, the DCM duty in DCM.
    pub duty: f64,
    /// Fraction of the period in which the rectifier carries current (D_2 in DCM, 1 − D in
    /// CCM).
    pub duty_rectifier: f64,
    /// Average inductor current I_L = I_out·V_out/V_in in A.
    pub i_l_avg: f64,
    /// Inductor current at the start of the Q on-time (valley) in A; 0 in DCM.
    pub i_valley: f64,
    /// Inductor current at the end of the Q on-time (peak) in A.
    pub i_peak: f64,
    /// RMS current of Q over the period in A.
    pub i_rms_switch: f64,
    /// Average current of Q over the period in A.
    pub i_avg_switch: f64,
    /// RMS current of the rectifier over the period in A.
    pub i_rms_rectifier: f64,
    /// Average current of the rectifier over the period in A (= I_out).
    pub i_avg_rectifier: f64,
}

/// Loss result of the boost converter: W per switch position.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoostLosses {
    /// High-side rectifier in W; for a diode the recovery loss is `switching`.
    pub high_side: Losses,
    /// Low-side (main) switch Q in W.
    pub low_side: Losses,
}

impl BoostLosses {
    /// Total semiconductor loss in W.
    pub fn total(&self) -> f64 {
        self.high_side.total() + self.low_side.total()
    }
}

/// Result of [`BoostOperatingPoint::losses_coupled`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoostThermalResult {
    /// Losses in W at the junction temperatures below.
    pub losses: BoostLosses,
    /// Junction temperature of the high-side rectifier in °C.
    pub t_j_high_side: f64,
    /// Junction temperature of the low-side switch in °C.
    pub t_j_low_side: f64,
}

/// Result of [`BoostOperatingPoint::losses_coupled_shared_heatsink`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoostSharedHeatsinkResult {
    /// Losses in W at the junction temperatures of the final iterate.
    pub losses: BoostLosses,
    /// Junction, case and heat-sink temperatures in °C; device 0 is the high-side rectifier,
    /// device 1 the low-side switch.
    pub temperatures: SharedHeatsinkTemperatures,
    /// Number of fixed-point iterations.
    pub iterations: usize,
}

impl BoostOperatingPoint {
    /// Checks the operating point: all fields finite, `0 < v_in < v_out` (V), `f_sw > 0` (Hz),
    /// `i_out ≥ 0` and `i_ripple ≥ 0` (A). Returns [`Error::InvalidParameter`] otherwise.
    pub fn validate(&self) -> Result<()> {
        let fields = [
            ("v_in", self.v_in),
            ("v_out", self.v_out),
            ("i_out", self.i_out),
            ("i_ripple", self.i_ripple),
            ("f_sw", self.f_sw),
        ];
        if let Some((name, x)) = fields.iter().find(|(_, x)| !x.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "boost operating point: {name} = {x} must be finite"
            )));
        }
        if !(self.v_in > 0.0 && self.v_out > self.v_in) {
            return Err(Error::InvalidParameter("need 0 < v_in < v_out".into()));
        }
        if !(self.f_sw > 0.0 && self.i_out >= 0.0 && self.i_ripple >= 0.0) {
            return Err(Error::InvalidParameter(
                "need f_sw > 0, i_out ≥ 0, i_ripple ≥ 0".into(),
            ));
        }
        Ok(())
    }

    /// Duty cycle of the lossless CCM, D_c = 1 − V_in/V_out (Erickson & Maksimović, 3rd ed.,
    /// ch. 2: M = 1/(1 − D)). In DCM the duty of Q is [`BoostWaveform::duty`].
    pub fn duty(&self) -> f64 {
        1.0 - self.v_in / self.v_out
    }

    /// Average inductor current I_L = I_out·V_out/V_in in A (charge balance of the output
    /// capacitor, lossless).
    pub fn i_l_avg(&self) -> f64 {
        self.i_out * self.v_out / self.v_in
    }

    /// Inductance in H that gives the ripple `i_ripple` in the CCM: L = V_in·D_c/(ΔI·f_sw).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or `i_ripple = 0` (infinite
    /// inductance).
    pub fn inductance(&self) -> Result<f64> {
        self.validate()?;
        if self.i_ripple <= 0.0 {
            return Err(Error::InvalidParameter(
                "the inductance is undefined without ripple (i_ripple = 0)".into(),
            ));
        }
        crate::passives::finite(
            "boost inductance (H)",
            self.v_in * self.duty() / (self.i_ripple * self.f_sw),
        )
    }

    /// Peak-to-peak inductor ripple in A of the CCM from the inductance `l` in H (finite and
    /// positive): during the on-time D_c·T the inductor sees V_in, so `L·ΔI = V_in·D_c/f_sw`
    /// with D_c = 1 − V_in/V_out (Erickson & Maksimović, *Fundamentals of Power Electronics*,
    /// 3rd ed., ch. 2, boost inductor current ripple), i.e. `ΔI = V_in·D_c/(L·f_sw)`; inverse of
    /// [`Self::inductance`]. Inputs in V, V, H, Hz. In DCM (diode rectifier) this ΔI is the
    /// parameter that fixes L, as the field [`Self::i_ripple`] documents.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] unless `0 < v_in < v_out`, `f_sw > 0`, `l > 0`, all
    /// finite; [`Error::NonFinite`] on overflow.
    pub fn ripple_from_inductance(v_in: f64, v_out: f64, l: f64, f_sw: f64) -> Result<f64> {
        let op = Self {
            v_in,
            v_out,
            i_out: 0.0,
            i_ripple: 0.0,
            f_sw,
        };
        op.validate()?;
        if !(l.is_finite() && l > 0.0) {
            return Err(Error::InvalidParameter(format!(
                "inductance l = {l} H must be finite and > 0"
            )));
        }
        let di = v_in * op.duty() / (l * f_sw);
        if di.is_finite() {
            Ok(di)
        } else {
            Err(Error::NonFinite("boost ripple from inductance (A)".into()))
        }
    }

    /// Operating point from the inductance `l` in H instead of the ripple: voltages in V,
    /// output current in A, `f_sw` in Hz; `i_ripple` from [`Self::ripple_from_inductance`].
    ///
    /// # Errors
    ///
    /// As [`Self::ripple_from_inductance`] and [`Self::validate`].
    pub fn from_inductance(v_in: f64, v_out: f64, i_out: f64, l: f64, f_sw: f64) -> Result<Self> {
        Self::from_ripple_or_inductance(v_in, v_out, i_out, f_sw, None, Some(l))
    }

    /// Operating point from either the ripple `i_ripple` in A or the inductance `l` in H (or
    /// both): with only `l`, [`Self::ripple_from_inductance`]; with only `i_ripple`, that
    /// ripple; with both, `i_ripple` must agree with ΔI(L) within
    /// [`super::RIPPLE_INDUCTANCE_REL_TOL`] (relative) and is used. Voltages in V, `i_out` in
    /// A, `f_sw` in Hz. Same rules as
    /// [`super::BuckOperatingPoint::from_ripple_or_inductance`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] when neither is given, when both are given and disagree,
    /// or for invalid values ([`Self::validate`], [`Self::ripple_from_inductance`]).
    pub fn from_ripple_or_inductance(
        v_in: f64,
        v_out: f64,
        i_out: f64,
        f_sw: f64,
        i_ripple: Option<f64>,
        l: Option<f64>,
    ) -> Result<Self> {
        let i_ripple = match (i_ripple, l) {
            (None, None) => {
                return Err(Error::InvalidParameter(
                    "boost operating point needs i_ripple (A) or inductance l (H)".into(),
                ))
            }
            (Some(di), None) => di,
            (di, Some(l)) => {
                let from_l = Self::ripple_from_inductance(v_in, v_out, l, f_sw)?;
                match di {
                    Some(di) if (di - from_l).abs() > super::RIPPLE_INDUCTANCE_REL_TOL * from_l => {
                        return Err(Error::InvalidParameter(format!(
                            "i_ripple = {di} A disagrees with ΔI = {from_l} A from l = {l} H \
                             (relative tolerance {})",
                            super::RIPPLE_INDUCTANCE_REL_TOL
                        )))
                    }
                    Some(di) => di,
                    None => from_l,
                }
            }
        };
        let op = Self {
            v_in,
            v_out,
            i_out,
            i_ripple,
            f_sw,
        };
        op.validate()?;
        Ok(op)
    }

    /// Output power `P_out = V_out · I_out` in W of the ideal boost. Use it with
    /// [`super::efficiency`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or a non-finite product.
    pub fn p_out(&self) -> Result<f64> {
        self.validate()?;
        super::finite_power("boost p_out", self.v_out * self.i_out)
    }

    /// Critical load parameter K_crit = D(1 − D)² of the CCM/DCM boundary (dimensionless) at
    /// the duty D_c of this operating point (Erickson & Maksimović, 3rd ed., ch. 5, eq. for
    /// the boost: DCM when K = 2L/(R·T) < K_crit(D)).
    pub fn k_crit(&self) -> f64 {
        let d = self.duty();
        d * (1.0 - d) * (1.0 - d)
    }

    /// Load parameter K = 2L/(R·T) = 2·L·f_sw·I_out/V_out (dimensionless) of the operating
    /// point (L from [`Self::inductance`], R = V_out/I_out); 0 for `i_out = 0`.
    ///
    /// # Errors
    ///
    /// As [`Self::inductance`].
    pub fn k(&self) -> Result<f64> {
        Ok(2.0 * self.inductance()? * self.f_sw * self.i_out / self.v_out)
    }

    /// Currents over one period for the given rectifier type (`synchronous`: forced CCM, else
    /// DCM when the valley current would be negative); the module documentation derives them.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or a non-finite result.
    pub fn waveform(&self, synchronous: bool) -> Result<BoostWaveform> {
        self.validate()?;
        let d_c = self.duty();
        let i_l = self.i_l_avg();
        let half = 0.5 * self.i_ripple;
        let dcm = !synchronous && self.i_ripple > 0.0 && i_l < half;
        let w = if dcm {
            // i_l < ΔI/2, so r = √(2·I_L/ΔI) < 1 (0 for I_out = 0: no power transfer).
            let r = (2.0 * i_l / self.i_ripple).sqrt();
            let duty = d_c * r;
            let duty_rect = r * self.v_in / self.v_out;
            let i_pk = (2.0 * i_l * self.i_ripple).sqrt();
            BoostWaveform {
                mode: BoostMode::Dcm,
                duty,
                duty_rectifier: duty_rect,
                i_l_avg: i_l,
                i_valley: 0.0,
                i_peak: i_pk,
                i_rms_switch: i_pk * (duty / 3.0).sqrt(),
                i_avg_switch: 0.5 * i_pk * duty,
                i_rms_rectifier: i_pk * (duty_rect / 3.0).sqrt(),
                i_avg_rectifier: 0.5 * i_pk * duty_rect,
            }
        } else {
            let i_rms = (i_l * i_l + self.i_ripple * self.i_ripple / 12.0).sqrt();
            BoostWaveform {
                mode: BoostMode::Ccm,
                duty: d_c,
                duty_rectifier: 1.0 - d_c,
                i_l_avg: i_l,
                i_valley: i_l - half,
                i_peak: i_l + half,
                i_rms_switch: i_rms * d_c.sqrt(),
                i_avg_switch: d_c * i_l,
                i_rms_rectifier: i_rms * (1.0 - d_c).sqrt(),
                i_avg_rectifier: (1.0 - d_c) * i_l,
            }
        };
        let all = [
            w.duty,
            w.duty_rectifier,
            w.i_valley,
            w.i_peak,
            w.i_rms_switch,
            w.i_avg_switch,
            w.i_rms_rectifier,
            w.i_avg_rectifier,
        ];
        if all.iter().all(|x| x.is_finite()) {
            Ok(w)
        } else {
            Err(Error::InvalidParameter(format!(
                "boost currents are not finite (overflow) for {self:?}"
            )))
        }
    }

    /// Loss calculation for the given junction temperatures (rectifier, low-side switch Q)
    /// in °C. Conduction and switching follow the module documentation; the DCM branch
    /// applies to a diode rectifier only.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point ([`Self::validate`]),
    /// invalid device parameters, a junction temperature that is not finite or not above
    /// −273.15 °C, a negative R_DS(on) / V_F0 / r_F at that temperature, or a non-finite
    /// result (overflow). Never NaN.
    pub fn losses(
        &self,
        rectifier: &BoostRectifier,
        low_side: &MosfetParams,
        t_j: (f64, f64),
    ) -> Result<BoostLosses> {
        self.validate()?;
        check_devices(rectifier, low_side, t_j)?;
        let w = self.waveform(matches!(rectifier, BoostRectifier::Synchronous(_)))?;
        let f = self.f_sw;
        let low = |p_sw: f64| Losses {
            conduction: low_side.conduction_loss(w.i_rms_switch, t_j.1),
            switching: p_sw,
        };
        let res = match rectifier {
            BoostRectifier::Synchronous(hs) => {
                // Buck-convention current out of the switch node is −i_L: valley ↔ peak swap.
                let (sw_hs, sw_ls) =
                    HardSwitchedCurrents::from_commutation_currents(-w.i_peak, -w.i_valley)?
                        .mosfet_switching_losses(hs, low_side, self.v_out, f, t_j)?;
                BoostLosses {
                    high_side: Losses {
                        conduction: hs.conduction_loss(w.i_rms_rectifier, t_j.0),
                        switching: sw_hs,
                    },
                    low_side: low(sw_ls),
                }
            }
            BoostRectifier::Diode(d) => {
                // Q turns on at the valley (diode recovery) and off at the peak, hard, at V_out.
                let hard = HardSwitchedCurrents::from_commutation_currents(-w.i_peak, -w.i_valley)?;
                let (_, sw_ls) = hard.switching_losses(
                    low_side,
                    low_side,
                    (d.freewheel_kind(), None),
                    self.v_out,
                    f,
                    (t_j.1, t_j.1),
                )?;
                BoostLosses {
                    high_side: Losses {
                        conduction: d.conduction_loss(
                            w.i_avg_rectifier,
                            w.i_rms_rectifier,
                            t_j.0,
                        )?,
                        switching: d.recovery_loss(w.i_valley, self.v_out, f, t_j.0)?,
                    },
                    low_side: low(sw_ls),
                }
            }
        };
        let all = [
            res.high_side.conduction,
            res.high_side.switching,
            res.low_side.conduction,
            res.low_side.switching,
        ];
        if all.iter().all(|x| x.is_finite()) {
            Ok(res)
        } else {
            Err(Error::InvalidParameter(format!(
                "boost losses are not finite (overflow) for {self:?}: {res:?}"
            )))
        }
    }

    /// How the turn-on energies of (rectifier, low side) fit the freewheeling device; `None` for a diode and
    /// for a switch without a hard turn-on. Errors as [`Self::waveform`].
    pub fn turn_on_basis(
        &self,
        rectifier: &BoostRectifier,
        low_side: &MosfetParams,
    ) -> Result<(Option<TurnOnBasis>, Option<TurnOnBasis>)> {
        let w = self.waveform(matches!(rectifier, BoostRectifier::Synchronous(_)))?;
        let i = HardSwitchedCurrents::from_commutation_currents(-w.i_peak, -w.i_valley)?;
        Ok(match rectifier {
            BoostRectifier::Synchronous(hs) => i.turn_on_basis(hs, low_side),
            BoostRectifier::Diode(d) => {
                let basis = || low_side.turn_on_basis(d.freewheel_kind());
                (
                    None,
                    is_hard_turn_on(i.ls_turn_on, i.ls_turn_off).then(basis),
                )
            }
        })
    }

    /// Losses and junction temperatures with electro-thermal coupling: each device has its
    /// own thermal path to ambient (`r_th_ja` = (rectifier, low side) in K/W, finite and ≥ 0),
    /// `t_ambient` in °C. Each T_j solves `T_j = T_a + R_th,ja·P(T_j)` by fixed-point
    /// iteration ([`solve_junction_temperature`]); the losses of one device do not depend on
    /// the other's temperature.
    ///
    /// # Errors
    ///
    /// The input errors of [`Self::losses`], an invalid thermal resistance or ambient
    /// temperature; [`Error::NoConvergence`] for thermal runaway.
    pub fn losses_coupled(
        &self,
        rectifier: &BoostRectifier,
        low_side: &MosfetParams,
        r_th_ja: (f64, f64),
        t_ambient: f64,
    ) -> Result<BoostThermalResult> {
        self.validate()?;
        check_thermal_inputs(r_th_ja.0, t_ambient)?;
        check_thermal_inputs(r_th_ja.1, t_ambient)?;
        check_devices(rectifier, low_side, (t_ambient, t_ambient))?;
        let hs = solve_junction_temperature(
            |t| {
                self.losses(rectifier, low_side, (t, 25.0))
                    .map(|l| l.high_side.total())
                    .unwrap_or(f64::NAN)
            },
            r_th_ja.0,
            t_ambient,
            1e-6,
            500,
        )?;
        let ls = solve_junction_temperature(
            |t| {
                self.losses(rectifier, low_side, (25.0, t))
                    .map(|l| l.low_side.total())
                    .unwrap_or(f64::NAN)
            },
            r_th_ja.1,
            t_ambient,
            1e-6,
            500,
        )?;
        Ok(BoostThermalResult {
            losses: self.losses(rectifier, low_side, (hs.t_j, ls.t_j))?,
            t_j_high_side: hs.t_j,
            t_j_low_side: ls.t_j,
        })
    }

    /// Losses and junction temperatures of both devices on one shared heat sink: device 0 is
    /// the rectifier, device 1 the low-side switch ([`SharedHeatsink::solve_coupled`]).
    ///
    /// # Errors
    ///
    /// As [`Self::losses_coupled`], plus an invalid heat sink or a device count other than 2;
    /// [`Error::ThermalRunaway`] or [`Error::NoConvergence`] from the fixed point.
    pub fn losses_coupled_shared_heatsink(
        &self,
        rectifier: &BoostRectifier,
        low_side: &MosfetParams,
        heatsink: &SharedHeatsink,
        t_ambient: f64,
        options: &FixedPointOptions,
    ) -> Result<BoostSharedHeatsinkResult> {
        self.validate()?;
        check_devices(rectifier, low_side, (t_ambient, t_ambient))?;
        super::check_two_devices("boost", heatsink)?;
        let (temperatures, res) = heatsink.solve_coupled(
            |t_j| {
                let l = self.losses(rectifier, low_side, (t_j[0], t_j[1]))?;
                Ok(vec![l.high_side.total(), l.low_side.total()])
            },
            t_ambient,
            options,
        )?;
        Ok(BoostSharedHeatsinkResult {
            losses: self.losses(rectifier, low_side, (res.t_j[0], res.t_j[1]))?,
            temperatures,
            iterations: res.iterations,
        })
    }
}

/// Mode-1 semiconductor losses of the boost converter at `op`: [`BoostOperatingPoint::losses`]
/// as a function.
///
/// # Errors
///
/// As [`BoostOperatingPoint::losses`].
pub fn boost_losses(
    op: &BoostOperatingPoint,
    rectifier: &BoostRectifier,
    low_side: &MosfetParams,
    t_j: (f64, f64),
) -> Result<BoostLosses> {
    op.losses(rectifier, low_side, t_j)
}

/// Validates both devices and their junction temperatures (°C).
fn check_devices(
    rectifier: &BoostRectifier,
    low_side: &MosfetParams,
    t_j: (f64, f64),
) -> Result<()> {
    fn tag(side: &'static str) -> impl Fn(Error) -> Error {
        move |e| match e {
            Error::InvalidParameter(m) => Error::InvalidParameter(format!("{side}: {m}")),
            other => other,
        }
    }
    match rectifier {
        BoostRectifier::Synchronous(m) => {
            m.validate().map_err(tag("high-side switch"))?;
            m.r_ds_on_checked(t_j.0).map_err(tag("high-side switch"))?;
        }
        BoostRectifier::Diode(d) => {
            d.validate().map_err(tag("boost diode"))?;
            d.v_f0(t_j.0).map_err(tag("boost diode"))?;
            d.r_f(t_j.0).map_err(tag("boost diode"))?;
        }
    }
    low_side.validate().map_err(tag("low-side switch"))?;
    low_side
        .r_ds_on_checked(t_j.1)
        .map_err(tag("low-side switch"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::losses::EnergyScaling;

    /// Generic `example-si-100v` part: E_on = 60 µJ, E_off = 40 µJ at 50 A / 50 V.
    fn si() -> MosfetParams {
        MosfetParams {
            r_ds_on_25: 4e-3,
            r_ds_on_tc: 0.0,
            e_on_ref: 60e-6,
            e_off_ref: 40e-6,
            i_ref: 50.0,
            v_ref: 50.0,
            e_on_tc: 0.0,
            e_off_tc: 0.0,
            freewheel: Default::default(),
        }
    }

    /// Generic example diode, linear recovery energy 20 µJ at 10 A / 50 V.
    fn diode() -> DiodeParams {
        DiodeParams {
            t_j_ref: 25.0,
            v_f0_ref: 0.5,
            v_f0_tc: 0.0,
            r_f_ref: 5e-3,
            r_f_tc: 0.0,
            e_rec_ref: 20e-6,
            recovery: None,
            e_scaling: EnergyScaling::linear(10.0, 50.0, 25.0),
        }
    }

    fn op(i_out: f64, i_ripple: f64) -> BoostOperatingPoint {
        BoostOperatingPoint {
            v_in: 12.0,
            v_out: 48.0,
            i_out,
            i_ripple,
            f_sw: 200e3,
        }
    }

    #[test]
    fn invalid_operating_points_are_errors() {
        let bad = [
            BoostOperatingPoint {
                v_out: 12.0,
                ..op(1.0, 1.0)
            },
            BoostOperatingPoint {
                v_out: 6.0,
                ..op(1.0, 1.0)
            },
            BoostOperatingPoint {
                f_sw: 0.0,
                ..op(1.0, 1.0)
            },
            BoostOperatingPoint {
                i_out: -1.0,
                ..op(1.0, 1.0)
            },
            BoostOperatingPoint {
                f_sw: f64::NAN,
                ..op(1.0, 1.0)
            },
        ];
        let r = BoostRectifier::Synchronous(si());
        for b in bad {
            assert!(b.validate().is_err(), "{b:?}");
            assert!(b.losses(&r, &si(), (25.0, 25.0)).is_err());
        }
        let huge = BoostOperatingPoint {
            v_in: 1e300,
            v_out: 1e308,
            i_out: 1e300,
            i_ripple: 0.0,
            f_sw: 1e5,
        };
        assert!(huge.losses(&r, &si(), (25.0, 25.0)).is_err());
        assert!(op(1.0, 1.0).losses(&r, &si(), (25.0, f64::NAN)).is_err());
    }

    #[test]
    fn ccm_waveform_closed_form() {
        // 12 V → 48 V: D = 0.75, I_L = 5 A · 4 = 20 A, ΔI = 4 A: valley 18 A, peak 22 A.
        let w = op(5.0, 4.0).waveform(false).unwrap();
        assert_eq!(w.mode, BoostMode::Ccm);
        assert!((w.duty - 0.75).abs() < 1e-15);
        assert!((w.i_valley - 18.0).abs() < 1e-12 && (w.i_peak - 22.0).abs() < 1e-12);
        // I_L,rms² = 400 + 16/12; Q: ·0.75, rectifier: ·0.25; rectifier average = I_out.
        let i2 = 400.0 + 16.0 / 12.0;
        assert!((w.i_rms_switch.powi(2) - 0.75 * i2).abs() < 1e-9);
        assert!((w.i_rms_rectifier.powi(2) - 0.25 * i2).abs() < 1e-9);
        assert!((w.i_avg_rectifier - 5.0).abs() < 1e-12);
        assert!((w.i_avg_switch - 15.0).abs() < 1e-12);
    }

    #[test]
    fn ccm_losses_with_diode_and_synchronous_rectifier() {
        let o = op(5.0, 4.0);
        // Q: 200e3 · (60 µJ · 18 + 40 µJ · 22)/50 · 48/50 = 7.5264 W (as the buck HS case at
        // the same currents and V_out = 48 V); conduction 4 mΩ · 0.75 · (400 + 16/12).
        let sync = o
            .losses(&BoostRectifier::Synchronous(si()), &si(), (25.0, 25.0))
            .unwrap();
        assert!((sync.low_side.switching - 7.5264).abs() < 1e-12);
        assert!((sync.low_side.conduction - 4e-3 * 0.75 * (400.0 + 16.0 / 12.0)).abs() < 1e-12);
        assert_eq!(sync.high_side.switching, 0.0);
        assert!((sync.high_side.conduction - 4e-3 * 0.25 * (400.0 + 16.0 / 12.0)).abs() < 1e-12);
        let asy = o
            .losses(&BoostRectifier::Diode(diode()), &si(), (25.0, 25.0))
            .unwrap();
        assert!((asy.low_side.switching - 7.5264).abs() < 1e-12);
        // Diode: 0.5 V · 5 A + 5 mΩ · 0.25 · (400 + 16/12); recovery: 200e3 · 20 µJ ·
        // (18/10) · (48/50) = 6.912 W.
        assert!(
            (asy.high_side.conduction - (2.5 + 5e-3 * 0.25 * (400.0 + 16.0 / 12.0))).abs() < 1e-12
        );
        assert!((asy.high_side.switching - 6.912).abs() < 1e-12);
    }

    #[test]
    fn forced_ccm_moves_turn_off_loss_to_the_rectifier() {
        // I_out = 0.25 A: I_L = 1 A, ΔI = 4 A, valley −1 A, peak 3 A. Sync: Q turns on at
        // zero voltage (valley < 0), turns off hard at 3 A; the rectifier turns off hard at
        // 1 A (its body diode takes the current): both at V_out = 48 V.
        let o = op(0.25, 4.0);
        let l = o
            .losses(&BoostRectifier::Synchronous(si()), &si(), (25.0, 25.0))
            .unwrap();
        assert!((l.low_side.switching - 200e3 * 40e-6 * 3.0 / 50.0 * 0.96).abs() < 1e-12);
        assert!((l.high_side.switching - 200e3 * 40e-6 * 1.0 / 50.0 * 0.96).abs() < 1e-12);
    }

    #[test]
    fn dcm_closed_form_and_boundary_continuity() {
        // Erickson & Maksimović ch. 5: M = (1 + √(1 + 4D²/K))/2 with K = 2L/(RT).
        // 12 V → 48 V, ΔI = 4 A at 200 kHz: L = 12·0.75/(4·200e3) = 11.25 µH. I_out = 1 A:
        // R = 48 Ω, K = 2·11.25e-6·200e3/48 = 0.09375 < K_crit = 0.75·0.0625 = 0.046875? No:
        // K_crit = 0.046875, K = 0.09375 > K_crit, so CCM. Use I_out = 0.25 A: K = 0.0234375.
        let o = op(0.25, 4.0);
        assert!((o.k_crit() - 0.046875).abs() < 1e-15);
        assert!((o.k().unwrap() - 0.0234375).abs() < 1e-12);
        let w = o.waveform(false).unwrap();
        assert_eq!(w.mode, BoostMode::Dcm);
        // D = √(K·M·(M − 1)) = √(0.0234375 · 12) = 0.53033...; and the M formula holds.
        let k = o.k().unwrap();
        let d = w.duty;
        assert!((d - (k * 4.0 * 3.0).sqrt()).abs() < 1e-12);
        let m = 0.5 * (1.0 + (1.0 + 4.0 * d * d / k).sqrt());
        assert!((m - 4.0).abs() < 1e-12);
        // Peak current V_in·D·T/L and average diode current I_out.
        assert!((w.i_peak - 12.0 * d / (11.25e-6 * 200e3)).abs() < 1e-12);
        assert!((w.i_avg_rectifier - 0.25).abs() < 1e-12);
        // Charge balance of the inductor: average i_L = I_pk (D + D_2)/2 = I_L.
        assert!((0.5 * w.i_peak * (w.duty + w.duty_rectifier) - 1.0).abs() < 1e-12);
        // Boundary: I_L = ΔI/2 → both branches coincide (D = D_c, i_pk = ΔI, valley 0).
        let b = op(0.5, 4.0);
        assert!((b.i_l_avg() - 2.0).abs() < 1e-15);
        let ccm = b.waveform(true).unwrap();
        let dcm_side = BoostOperatingPoint {
            i_out: 0.5 * (1.0 - 1e-12),
            ..b
        }
        .waveform(false)
        .unwrap();
        assert_eq!(dcm_side.mode, BoostMode::Dcm);
        assert!((dcm_side.duty - ccm.duty).abs() < 1e-9);
        assert!((dcm_side.i_peak - 4.0).abs() < 1e-9);
        assert!((dcm_side.i_rms_switch - ccm.i_rms_switch).abs() < 1e-9);
    }

    #[test]
    fn dcm_losses_have_only_turn_off_of_q_and_no_recovery() {
        let o = op(0.25, 4.0);
        let w = o.waveform(false).unwrap();
        let l = o
            .losses(&BoostRectifier::Diode(diode()), &si(), (25.0, 25.0))
            .unwrap();
        // Q: E_off(i_pk) at 48 V; no turn-on loss (0 A), no diode recovery.
        assert!((l.low_side.switching - 200e3 * 40e-6 * w.i_peak / 50.0 * 0.96).abs() < 1e-12);
        assert_eq!(l.high_side.switching, 0.0);
        assert!((l.low_side.conduction - 4e-3 * w.i_peak.powi(2) * w.duty / 3.0).abs() < 1e-12);
        let d = 0.5 + 0.0; // V_F0
        assert!(
            (l.high_side.conduction
                - (d * 0.25 + 5e-3 * w.i_peak.powi(2) * w.duty_rectifier / 3.0))
                .abs()
                < 1e-12
        );
    }

    #[test]
    fn zero_load_has_no_losses_in_dcm_and_only_ripple_losses_when_synchronous() {
        let o = op(0.0, 4.0);
        let l = o
            .losses(&BoostRectifier::Diode(diode()), &si(), (25.0, 25.0))
            .unwrap();
        assert_eq!(l.total(), 0.0);
        let s = o
            .losses(&BoostRectifier::Synchronous(si()), &si(), (25.0, 25.0))
            .unwrap();
        // I_L = 0, valley −2 A, peak 2 A: I_rms² = ΔI²/12 = 16/12 A² split D + (1 − D) = 1.
        assert!(
            (s.high_side.conduction + s.low_side.conduction - 4e-3 * 16.0 / 12.0).abs() < 1e-12
        );
        assert!(s.total() > 0.0);
        // No ripple, no load: nothing at all.
        let z = op(0.0, 0.0)
            .losses(&BoostRectifier::Diode(diode()), &si(), (25.0, 25.0))
            .unwrap();
        assert_eq!(z.total(), 0.0);
    }

    #[test]
    fn coupled_temperature_is_consistent_with_the_losses() {
        let hot = MosfetParams {
            r_ds_on_tc: 0.007,
            ..si()
        };
        let r = BoostRectifier::Diode(diode());
        let c = op(5.0, 4.0)
            .losses_coupled(&r, &hot, (3.0, 2.0), 40.0)
            .unwrap();
        assert!((c.t_j_high_side - (40.0 + 3.0 * c.losses.high_side.total())).abs() < 1e-5);
        assert!((c.t_j_low_side - (40.0 + 2.0 * c.losses.low_side.total())).abs() < 1e-5);
        assert!(op(5.0, 4.0)
            .losses_coupled(&r, &hot, (-1.0, 2.0), 40.0)
            .is_err());
    }
}
