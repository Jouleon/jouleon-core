//! Synchronous buck converter in continuous conduction mode (simulation mode 1).

use serde::{Deserialize, Serialize};

use super::commutation::HardSwitchedCurrents;
use crate::coupling::FixedPointOptions;
use crate::losses::magnetics::{
    steinmetz_t_factor, triangle_current_spectrum, triangle_remainder_bound,
};
use crate::losses::{
    dc_bias_warnings, CurrentSpectrum, InductorLosses, InductorParams, LossTotal, LossWarning,
    Losses, MosfetParams, SteinmetzFitRange, TurnOnBasis,
};
use crate::thermal::{SharedHeatsink, SharedHeatsinkTemperatures};
use crate::{Error, Result};

/// Synchronous buck converter operating point (continuous conduction mode).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuckOperatingPoint {
    /// Input voltage in V.
    pub v_in: f64,
    /// Output voltage in V.
    pub v_out: f64,
    /// Output (inductor DC) current in A.
    pub i_out: f64,
    /// Peak-to-peak inductor ripple current in A.
    pub i_ripple: f64,
    /// Switching frequency in Hz.
    pub f_sw: f64,
}

/// Loss result for a synchronous buck converter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BuckLosses {
    pub high_side: Losses,
    pub low_side: Losses,
}

impl BuckLosses {
    pub fn total(&self) -> f64 {
        self.high_side.total() + self.low_side.total()
    }
}

impl BuckOperatingPoint {
    /// Checks the operating point: all fields finite, `0 < v_out < v_in` (V), `f_sw > 0` (Hz),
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
                "buck operating point: {name} = {x} must be finite"
            )));
        }
        if !(self.v_in > 0.0 && self.v_out > 0.0 && self.v_out < self.v_in) {
            return Err(Error::InvalidParameter("need 0 < v_out < v_in".into()));
        }
        if !(self.f_sw > 0.0 && self.i_out >= 0.0 && self.i_ripple >= 0.0) {
            return Err(Error::InvalidParameter(
                "need f_sw > 0, i_out ≥ 0, i_ripple ≥ 0".into(),
            ));
        }
        Ok(())
    }

    /// Duty cycle D = V_out / V_in (lossless approximation).
    pub fn duty(&self) -> f64 {
        self.v_out / self.v_in
    }

    /// RMS of the inductor current (DC + triangular ripple).
    fn i_l_rms(&self) -> f64 {
        (self.i_out.powi(2) + self.i_ripple.powi(2) / 12.0).sqrt()
    }

    /// RMS currents of (high-side, low-side) switch.
    pub fn switch_rms_currents(&self) -> (f64, f64) {
        let d = self.duty();
        let i = self.i_l_rms();
        (i * d.sqrt(), i * (1.0 - d).sqrt())
    }

    /// Loss calculation for the given junction temperatures (high side, low side) in °C.
    ///
    /// Switching losses follow the symmetric hard/soft rule of a phase leg
    /// ([`HardSwitchedCurrents`], issue #42): the inductor current at each commutation decides
    /// which switch commutates against V_in. With the valley I_v = I_out − ΔI/2 and the peak
    /// I_p = I_out + ΔI/2:
    /// - I_p > 0: high-side hard turn-off at I_p, low-side ZVS turn-on;
    /// - I_v > 0: high-side hard turn-on at I_v, low-side turn-off into its body diode (soft);
    /// - I_v < 0 (forced CCM): high-side ZVS turn-on, low-side hard turn-off at |I_v|.
    ///
    /// Energies scale linearly from the datasheet point:
    /// P_sw = f_sw · (E_on·I_on + E_off·I_off)/I_ref · V_in/V_ref per switch.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point ([`Self::validate`]), invalid
    /// MOSFET parameters ([`MosfetParams::validate`]), a junction temperature that is not
    /// finite or not above −273.15 °C, a negative R_DS(on) at that temperature
    /// ([`MosfetParams::r_ds_on_checked`]) or a non-finite result (overflow). Never NaN.
    pub fn losses(
        &self,
        hs: &MosfetParams,
        ls: &MosfetParams,
        t_j: (f64, f64),
    ) -> Result<BuckLosses> {
        self.validate()?;
        check_switches(hs, ls, t_j)?;
        let res = self.losses_unchecked(hs, ls, t_j)?;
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
                "buck losses are not finite (overflow) for {self:?}: {res:?}"
            )))
        }
    }

    /// How the turn-on energies of (high side, low side) fit the freewheeling device; `None` for a switch
    /// without a hard turn-on ([`HardSwitchedCurrents::turn_on_basis`]). Errors as [`Self::validate`].
    pub fn turn_on_basis(
        &self,
        hs: &MosfetParams,
        ls: &MosfetParams,
    ) -> Result<(Option<TurnOnBasis>, Option<TurnOnBasis>)> {
        self.validate()?;
        let half = self.i_ripple / 2.0;
        let i =
            HardSwitchedCurrents::from_commutation_currents(self.i_out - half, self.i_out + half)?;
        Ok(i.turn_on_basis(hs, ls))
    }

    /// Loss formulas of [`Self::losses`] for already validated inputs.
    fn losses_unchecked(
        &self,
        hs: &MosfetParams,
        ls: &MosfetParams,
        t_j: (f64, f64),
    ) -> Result<BuckLosses> {
        let (i_hs, i_ls) = self.switch_rms_currents();
        let i_valley = self.i_out - self.i_ripple / 2.0;
        let i_peak = self.i_out + self.i_ripple / 2.0;
        let (sw_hs, sw_ls) = HardSwitchedCurrents::from_commutation_currents(i_valley, i_peak)?
            .mosfet_switching_losses(hs, ls, self.v_in, self.f_sw, t_j)?;
        Ok(BuckLosses {
            high_side: Losses {
                conduction: hs.conduction_loss(i_hs, t_j.0),
                switching: sw_hs,
            },
            low_side: Losses {
                conduction: ls.conduction_loss(i_ls, t_j.1),
                switching: sw_ls,
            },
        })
    }
}

/// Validates both switches and their junction temperatures (°C) for [`BuckOperatingPoint`].
fn check_switches(hs: &MosfetParams, ls: &MosfetParams, t_j: (f64, f64)) -> Result<()> {
    fn tag(side: &'static str) -> impl Fn(Error) -> Error {
        move |e| match e {
            Error::InvalidParameter(m) => Error::InvalidParameter(format!("{side} switch: {m}")),
            other => other,
        }
    }
    hs.validate().map_err(tag("high-side"))?;
    ls.validate().map_err(tag("low-side"))?;
    hs.r_ds_on_checked(t_j.0).map_err(tag("high-side"))?;
    ls.r_ds_on_checked(t_j.1).map_err(tag("low-side"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fet() -> MosfetParams {
        MosfetParams {
            r_ds_on_25: 0.01,
            r_ds_on_tc: 0.0,
            e_on_ref: 10e-6,
            e_off_ref: 10e-6,
            i_ref: 10.0,
            v_ref: 48.0,
            e_on_tc: 0.0,
            e_off_tc: 0.0,
            freewheel: Default::default(),
        }
    }

    #[test]
    fn rms_split_conserves_i2r() {
        let op = BuckOperatingPoint {
            v_in: 48.0,
            v_out: 12.0,
            i_out: 10.0,
            i_ripple: 0.0,
            f_sw: 100e3,
        };
        let (a, b) = op.switch_rms_currents();
        assert!((a * a + b * b - 100.0).abs() < 1e-9);
        assert!((a - 5.0).abs() < 1e-12); // 10 · √0.25
    }

    #[test]
    fn buck_losses_at_reference_point() {
        let op = BuckOperatingPoint {
            v_in: 48.0,
            v_out: 24.0,
            i_out: 10.0,
            i_ripple: 0.0,
            f_sw: 100e3,
        };
        let l = op.losses(&fet(), &fet(), (25.0, 25.0)).unwrap();
        // Conduction: 50 A² · 10 mΩ = 0.5 W per switch.
        assert!((l.high_side.conduction - 0.5).abs() < 1e-12);
        assert!((l.low_side.conduction - 0.5).abs() < 1e-12);
        // Switching: 100 kHz · 20 µJ = 2 W.
        assert!((l.high_side.switching - 2.0).abs() < 1e-12);
        assert!((l.total() - 3.0).abs() < 1e-12);
    }

    /// Generic `example-si-100v` part: E_on = 60 µJ, E_off = 40 µJ at 50 A / 50 V.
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

    #[test]
    fn negative_valley_low_side_turns_off_hard() {
        // Issue #42, case topology/buck-forced-ccm-zvs: 48 V → 12 V, I = 2 A, ΔI = 8 A,
        // 200 kHz: valley −2 A, peak 6 A.
        let op = BuckOperatingPoint {
            v_in: 48.0,
            v_out: 12.0,
            i_out: 2.0,
            i_ripple: 8.0,
            f_sw: 200e3,
        };
        let l = op.losses(&si(), &si(), (25.0, 25.0)).unwrap();
        // HS: ZVS turn-on, hard turn-off at 6 A: 200e3 · 40 µJ · 6/50 · 48/50 = 0.9216 W.
        assert!((l.high_side.switching - 0.9216).abs() < 1e-12);
        // LS: hard turn-off at |−2 A|: 200e3 · 40 µJ · 2/50 · 48/50 = 0.3072 W.
        assert!((l.low_side.switching - 0.3072).abs() < 1e-12);
        // Conduction at 25 °C: I_L,rms² = 4 + 64/12 = 28/3 A²; LS gets (1 − D) = 0.75 of it:
        // 7 A² · 4 mΩ = 28 mW; HS 7/3 A² · 4 mΩ = 9.3333 mW.
        assert!((l.low_side.conduction - 0.028).abs() < 1e-15);
        assert!((l.high_side.conduction - 0.028 / 3.0).abs() < 1e-15);
    }

    #[test]
    fn positive_valley_low_side_switches_soft() {
        // 48 V → 12 V, I = 20 A, ΔI = 4 A, 200 kHz: valley 18 A, peak 22 A.
        let op = BuckOperatingPoint {
            v_in: 48.0,
            v_out: 12.0,
            i_out: 20.0,
            i_ripple: 4.0,
            f_sw: 200e3,
        };
        let l = op.losses(&si(), &si(), (25.0, 25.0)).unwrap();
        // HS: 200e3 · (60 µJ · 18 + 40 µJ · 22)/50 · 48/50 = 200e3 · 39.2 µJ · 0.96 = 7.5264 W.
        assert!((l.high_side.switching - 7.5264).abs() < 1e-12);
        assert_eq!(l.low_side.switching, 0.0);
    }

    #[test]
    fn zero_valley_counts_no_turn_on_or_low_side_loss() {
        // I = 2 A, ΔI = 4 A: valley exactly 0 A, peak 4 A at 50 V, 100 kHz.
        let op = BuckOperatingPoint {
            v_in: 50.0,
            v_out: 25.0,
            i_out: 2.0,
            i_ripple: 4.0,
            f_sw: 100e3,
        };
        let l = op.losses(&si(), &si(), (25.0, 25.0)).unwrap();
        // HS: 100e3 · 40 µJ · 4/50 = 0.32 W.
        assert!((l.high_side.switching - 0.32).abs() < 1e-12);
        assert_eq!(l.low_side.switching, 0.0);
    }

    #[test]
    fn invalid_operating_point() {
        let op = BuckOperatingPoint {
            v_in: 12.0,
            v_out: 24.0,
            i_out: 1.0,
            i_ripple: 0.0,
            f_sw: 1e3,
        };
        assert!(op.losses(&fet(), &fet(), (25.0, 25.0)).is_err());
    }

    #[test]
    fn non_finite_and_out_of_range_inputs_are_errors() {
        let op = BuckOperatingPoint {
            v_in: 48.0,
            v_out: 12.0,
            i_out: 0.0,
            i_ripple: 0.0,
            f_sw: f64::INFINITY,
        };
        assert!(op.validate().is_err());
        let op = BuckOperatingPoint { f_sw: 100e3, ..op };
        let bad_fet = MosfetParams {
            i_ref: 0.0,
            ..fet()
        };
        assert!(op.losses(&bad_fet, &fet(), (25.0, 25.0)).is_err());
        assert!(op.losses(&fet(), &bad_fet, (25.0, 25.0)).is_err());
        assert!(op.losses(&fet(), &fet(), (25.0, f64::NAN)).is_err());
        assert!(op.losses(&fet(), &fet(), (-273.15, 25.0)).is_err());
        // 1 + 0.01 · (−150 − 25) = −0.75: R_DS(on) would be negative.
        let tc = MosfetParams {
            r_ds_on_tc: 0.01,
            ..fet()
        };
        assert!(op.losses(&tc, &tc, (-150.0, 25.0)).is_err());
        // Finite but overflowing input gives an error, not inf.
        let huge = BuckOperatingPoint {
            v_in: 1e308,
            v_out: 1e307,
            i_out: 1e300,
            ..op
        };
        assert!(huge.losses(&fet(), &fet(), (25.0, 25.0)).is_err());
    }
}

/// Result of a coupled electro-thermal buck calculation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BuckThermalResult {
    pub losses: BuckLosses,
    /// Junction temperature of the high-side switch in °C.
    pub t_j_high_side: f64,
    /// Junction temperature of the low-side switch in °C.
    pub t_j_low_side: f64,
}

impl BuckOperatingPoint {
    /// Losses and junction temperatures with electro-thermal coupling.
    ///
    /// Each switch has its own thermal path to ambient (`r_th_ja` in K/W), e.g. its own
    /// heatsink. Coupling through a shared heatsink follows with the thermal network solver.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for the input errors of [`Self::losses`], a thermal
    /// resistance that is not finite and `≥ 0` K/W, or an ambient temperature that is not
    /// finite and above −273.15 °C (both checked by [`solve_junction_temperature`]);
    /// [`Error::NoConvergence`] for thermal runaway.
    ///
    /// [`solve_junction_temperature`]: crate::coupling::solve_junction_temperature
    pub fn losses_coupled(
        &self,
        hs: &MosfetParams,
        ls: &MosfetParams,
        r_th_ja: (f64, f64),
        t_ambient: f64,
    ) -> Result<BuckThermalResult> {
        use crate::coupling::{check_thermal_inputs, solve_junction_temperature};
        self.validate()?;
        check_thermal_inputs(r_th_ja.0, t_ambient)?;
        check_thermal_inputs(r_th_ja.1, t_ambient)?;
        check_switches(hs, ls, (t_ambient, t_ambient))?;
        let hs_res = solve_junction_temperature(
            |t| {
                self.losses(hs, ls, (t, 25.0))
                    .map(|l| l.high_side.total())
                    .unwrap_or(f64::NAN)
            },
            r_th_ja.0,
            t_ambient,
            1e-6,
            500,
        )?;
        let ls_res = solve_junction_temperature(
            |t| {
                self.losses(hs, ls, (25.0, t))
                    .map(|l| l.low_side.total())
                    .unwrap_or(f64::NAN)
            },
            r_th_ja.1,
            t_ambient,
            1e-6,
            500,
        )?;
        let losses = self.losses(hs, ls, (hs_res.t_j, ls_res.t_j))?;
        Ok(BuckThermalResult {
            losses,
            t_j_high_side: hs_res.t_j,
            t_j_low_side: ls_res.t_j,
        })
    }
}

/// Result of [`BuckOperatingPoint::losses_coupled_shared_heatsink`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuckSharedHeatsinkResult {
    /// Losses in W, evaluated at the junction temperatures of the final iterate (within the
    /// iteration tolerance of `temperatures.t_j`).
    pub losses: BuckLosses,
    /// Junction, case and heat-sink temperatures in °C at the steady state; device 0 is the
    /// high side, device 1 the low side.
    pub temperatures: SharedHeatsinkTemperatures,
    /// Number of fixed-point iterations.
    pub iterations: usize,
}

impl BuckOperatingPoint {
    /// Output power `P_out = V_out · I_out` in W (≥ 0 for a valid operating point): the power
    /// delivered to the load by the ideal buck (lossless duty D = V_out/V_in, Erickson &
    /// Maksimović, *Fundamentals of Power Electronics*, 3rd ed., ch. 2). Use it with
    /// [`super::efficiency`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point ([`Self::validate`]) or a
    /// non-finite product (overflow).
    pub fn p_out(&self) -> Result<f64> {
        self.validate()?;
        super::finite_power("buck p_out", self.v_out * self.i_out)
    }

    /// Losses and junction temperatures of both switches on one shared heat sink.
    ///
    /// `heatsink` holds exactly two devices: index 0 is the high side, index 1 the low side.
    /// Network of [`SharedHeatsink`]: junction k ─R_th,jc,k─ case k ─R_th,cs,k─ sink ─R_th,sa─
    /// ambient. Both branches carry only their own device loss and meet at the sink node, so
    /// the steady state is (series/parallel reduction)
    ///
    /// ```text
    /// T_s   = T_a + R_th,sa · (P_HS + P_LS)
    /// T_j,k = T_s + (R_th,jc,k + R_th,cs,k) · P_k(T_j,k)
    /// ```
    ///
    /// Each switch's loss is evaluated at its own junction temperature with [`Self::losses`];
    /// the coupled fixed point is solved by [`SharedHeatsink::solve_coupled`] with `options`
    /// from ambient `t_ambient` in °C. Reference case
    /// `tests/reference/topology/buck-shared-heatsink`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for the input errors of [`Self::losses`], an invalid heat
    /// sink ([`SharedHeatsink::validate`]), an invalid ambient temperature or a device count
    /// other than 2; [`Error::ThermalRunaway`] or [`Error::NoConvergence`] from the fixed point.
    pub fn losses_coupled_shared_heatsink(
        &self,
        hs: &MosfetParams,
        ls: &MosfetParams,
        heatsink: &SharedHeatsink,
        t_ambient: f64,
        options: &FixedPointOptions,
    ) -> Result<BuckSharedHeatsinkResult> {
        self.validate()?;
        check_switches(hs, ls, (t_ambient, t_ambient))?;
        super::check_two_devices("buck", heatsink)?;
        let (temperatures, res) = heatsink.solve_coupled(
            |t_j| {
                let l = self.losses(hs, ls, (t_j[0], t_j[1]))?;
                Ok(vec![l.high_side.total(), l.low_side.total()])
            },
            t_ambient,
            options,
        )?;
        let losses = self.losses(hs, ls, (res.t_j[0], res.t_j[1]))?;
        Ok(BuckSharedHeatsinkResult {
            losses,
            temperatures,
            iterations: res.iterations,
        })
    }
}

#[cfg(test)]
mod coupled_tests {
    use super::*;

    #[test]
    fn junction_temperature_consistent_with_losses() {
        let fet = MosfetParams {
            r_ds_on_25: 0.01,
            r_ds_on_tc: 0.005,
            e_on_ref: 10e-6,
            e_off_ref: 10e-6,
            i_ref: 10.0,
            v_ref: 48.0,
            e_on_tc: 0.0,
            e_off_tc: 0.0,
            freewheel: Default::default(),
        };
        let op = BuckOperatingPoint {
            v_in: 48.0,
            v_out: 24.0,
            i_out: 10.0,
            i_ripple: 2.0,
            f_sw: 100e3,
        };
        let r = op.losses_coupled(&fet, &fet, (5.0, 5.0), 40.0).unwrap();
        assert!((r.t_j_high_side - (40.0 + 5.0 * r.losses.high_side.total())).abs() < 1e-4);
        assert!((r.t_j_low_side - (40.0 + 5.0 * r.losses.low_side.total())).abs() < 1e-4);
        assert!(r.t_j_high_side > r.t_j_low_side);
    }

    #[test]
    fn coupled_rejects_invalid_thermal_inputs() {
        let fet = MosfetParams {
            r_ds_on_25: 0.01,
            r_ds_on_tc: 0.005,
            e_on_ref: 10e-6,
            e_off_ref: 10e-6,
            i_ref: 10.0,
            v_ref: 48.0,
            e_on_tc: 0.0,
            e_off_tc: 0.0,
            freewheel: Default::default(),
        };
        let op = BuckOperatingPoint {
            v_in: 48.0,
            v_out: 24.0,
            i_out: 10.0,
            i_ripple: 2.0,
            f_sw: 100e3,
        };
        for (r, t_a) in [
            ((-1.0, 1.0), 40.0),
            ((1.0, -1.0), 40.0),
            ((f64::INFINITY, 1.0), 40.0),
            ((1.0, 1.0), -300.0),
        ] {
            let res = op.losses_coupled(&fet, &fet, r, t_a);
            assert!(
                matches!(res, Err(Error::InvalidParameter(_))),
                "{r:?} {t_a}"
            );
        }
    }
}

/// Relative bound on the truncated ripple energy for the harmonic count chosen by
/// [`BuckOperatingPoint::inductor_losses`]: `remainder ≤ 1e-6 · ΔI²/12`.
const RIPPLE_REMAINDER_REL: f64 = 1e-6;

/// Upper limit of the harmonic count chosen by [`BuckOperatingPoint::inductor_losses`].
const MAX_RIPPLE_HARMONICS: usize = 10_000;

/// Result of [`BuckOperatingPoint::inductor_losses_coupled`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BuckInductorThermalResult {
    /// Inductor losses in W at the winding temperature `t_winding`.
    pub losses: InductorLosses,
    /// Inductor (winding) temperature in °C.
    pub t_winding: f64,
    /// Number of fixed-point iterations.
    pub iterations: usize,
}

/// Smallest harmonic count N of a triangular ripple with rise fraction `d` (dimensionless,
/// 0 < d < 1) for a remainder bound ≤ 1e-6·ΔI²/12, limited to 1…10 000.
pub(super) fn ripple_harmonic_count(d: f64) -> usize {
    let pi4 = std::f64::consts::PI.powi(4);
    let n = (2.0 / (pi4 * d * d * (1.0 - d) * (1.0 - d) * RIPPLE_REMAINDER_REL)).cbrt();
    if n.is_finite() {
        (n.ceil() as usize).clamp(1, MAX_RIPPLE_HARMONICS)
    } else {
        MAX_RIPPLE_HARMONICS
    }
}

impl BuckOperatingPoint {
    /// Inductor current as DC part (I_out) plus the first `n_harmonics` (≥ 1) harmonics of the
    /// triangular ripple at k·f_sw, RMS amplitudes in A, with the Parseval tail in A²:
    /// [`crate::losses::magnetics::triangle_current_spectrum`] with f_0 = f_sw, I_dc = I_out,
    /// ΔI = i_ripple and D = V_out/V_in. The tail is at most
    /// [`Self::inductor_ripple_remainder_bound`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or `n_harmonics = 0`.
    pub fn inductor_current_spectrum(&self, n_harmonics: usize) -> Result<CurrentSpectrum> {
        self.validate()?;
        triangle_current_spectrum(
            self.f_sw,
            self.i_out,
            self.i_ripple,
            self.duty(),
            n_harmonics,
        )
    }

    /// Upper bound in A² of the ripple mean square above harmonic N = `n_harmonics` (≥ 1),
    /// [`crate::losses::magnetics::triangle_remainder_bound`] with ΔI = i_ripple and
    /// D = V_out/V_in: `ΔI² / (6·π⁴·D²·(1 − D)²·N³)`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or `n_harmonics = 0`.
    pub fn inductor_ripple_remainder_bound(&self, n_harmonics: usize) -> Result<f64> {
        self.validate()?;
        triangle_remainder_bound(self.i_ripple, self.duty(), n_harmonics)
    }

    /// Smallest harmonic count N with `remainder bound ≤ 1e-6 · ΔI²/12`, i.e.
    /// `N³ ≥ 2/(π⁴·D²·(1 − D)²·1e-6)`, limited to 1…10 000.
    fn ripple_harmonic_count(&self) -> usize {
        ripple_harmonic_count(self.duty())
    }

    /// Peak-to-peak flux density swing ΔB in T of the buck inductor with `turns` (≥ 1) on a
    /// core of effective cross-section `a_e` in m² (> 0), from Faraday's law over the on time:
    /// `ΔB = (V_in − V_out) · D / (f_sw · N · A_e)` (lossless duty D = V_out/V_in).
    ///
    /// It depends only on the voltages, not on `i_ripple`; the two agree for an inductance
    /// `L = (V_in − V_out)·D/(f_sw·ΔI)`.
    ///
    /// Valid in continuous conduction mode (`i_ripple/2 ≤ i_out`), like the mode-1 buck model.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point, `turns = 0` or an invalid
    /// `a_e`; [`Error::NonFinite`] on overflow.
    pub fn inductor_flux_swing(&self, turns: u32, a_e: f64) -> Result<f64> {
        self.validate()?;
        if turns == 0 || !(a_e.is_finite() && a_e > 0.0) {
            return Err(Error::InvalidParameter(format!(
                "need turns ≥ 1 and a_e > 0 m², got {turns} and {a_e}"
            )));
        }
        let db = (self.v_in - self.v_out) * self.duty() / (self.f_sw * f64::from(turns) * a_e);
        if db.is_finite() {
            Ok(db)
        } else {
            Err(Error::NonFinite("buck inductor flux swing (T)".into()))
        }
    }

    /// Inductor core and winding losses in W at winding temperature `t_winding` in °C.
    ///
    /// - Core: iGSE for the triangular flux of [`Self::inductor_flux_swing`] (rise time D/f_sw,
    ///   [`crate::losses::SteinmetzParams::p_v_piecewise_linear`]) times V_e times the
    ///   temperature factor c_T(t_winding) of [`InductorParams::steinmetz_t`] (1 without it).
    ///   DC bias is not modelled.
    /// - Winding: [`crate::losses::WindingResistance::loss`] of
    ///   [`Self::inductor_current_spectrum`] with N chosen so that the remainder bound is at
    ///   most 1e-6 of the ripple mean square (N ≤ 10 000); the remainder itself is charged at
    ///   F_R((N+1)·f_sw), so with F_R ≡ 1 the loss is `(I_out² + ΔI²/12)·R_dc(T)`.
    ///
    /// Assumes continuous conduction mode (triangular inductor current, `i_ripple/2 ≤ i_out`).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point, inductor or temperature;
    /// [`Error::NonFinite`] on overflow.
    pub fn inductor_losses(
        &self,
        inductor: &InductorParams,
        t_winding: f64,
    ) -> Result<InductorLosses> {
        inductor.validate()?;
        let p_core = self.inductor_core_loss(inductor)?;
        let c_t = steinmetz_t_factor(inductor.steinmetz_t.as_ref(), t_winding)?;
        self.inductor_losses_with_core(inductor, p_core * c_t, t_winding)
    }

    fn inductor_core_loss(&self, inductor: &InductorParams) -> Result<f64> {
        let db = self.inductor_flux_swing(inductor.turns, inductor.a_e)?;
        Ok(inductor
            .core
            .core_loss_triangle(self.f_sw, db, self.duty(), inductor.v_e)?
            .p)
    }

    fn inductor_losses_with_core(
        &self,
        inductor: &InductorParams,
        p_core: f64,
        t_winding: f64,
    ) -> Result<InductorLosses> {
        let spectrum = self.inductor_current_spectrum(self.ripple_harmonic_count())?;
        let w = inductor.winding.loss(&spectrum, t_winding)?;
        Ok(InductorLosses {
            p_core,
            p_winding: w.p,
            p_winding_extrapolated: w.p_extrapolated,
            winding_extrapolated: w.extrapolated,
        })
    }

    /// Inductor losses and temperature with one thermal resistance `r_th` in K/W (finite,
    /// ≥ 0) from the inductor to a reference node at `t_ref` in °C: ambient, or the heat-sink
    /// temperature of a [`SharedHeatsink`] result (one-way coupling: the inductor loss does
    /// not heat that node).
    ///
    /// Fixed point (lumped inductor): `T_L = T_ref + R_th · (P_core·c_T(T_L) + P_winding(T_L))`
    /// with the copper temperature coefficient in P_winding and the optional core-loss
    /// temperature factor c_T ([`InductorParams::steinmetz_t`], 1 without it), solved by [`crate::coupling::solve_junction_temperature`]
    /// (tolerance 1e-6 K, at most 500 iterations).
    ///
    /// # Errors
    ///
    /// As [`Self::inductor_losses`], [`Error::InvalidParameter`] for an invalid `r_th` or
    /// `t_ref`, [`Error::NoConvergence`] for thermal runaway.
    pub fn inductor_losses_coupled(
        &self,
        inductor: &InductorParams,
        r_th: f64,
        t_ref: f64,
    ) -> Result<BuckInductorThermalResult> {
        use crate::coupling::{check_thermal_inputs, solve_junction_temperature};
        inductor.validate()?;
        check_thermal_inputs(r_th, t_ref)?;
        let p_core = self.inductor_core_loss(inductor)?;
        let st = inductor.steinmetz_t.as_ref();
        let at = |t: f64| -> Result<InductorLosses> {
            let c_t = steinmetz_t_factor(st, t)?;
            self.inductor_losses_with_core(inductor, p_core * c_t, t)
        };
        // Validate once at the start temperature so that the closure only fails on runaway.
        at(t_ref)?;
        let res = solve_junction_temperature(
            |t| at(t).map(|l| l.total()).unwrap_or(f64::NAN),
            r_th,
            t_ref,
            1e-6,
            500,
        )?;
        let losses = at(res.t_j)?;
        Ok(BuckInductorThermalResult {
            losses,
            t_winding: res.t_j,
            iterations: res.iterations,
        })
    }
}

#[cfg(test)]
mod inductor_tests {
    use super::*;
    use crate::losses::{
        AcFactorTable, AcResistanceFactor, SteinmetzParams, WindingResistance, COPPER_TC,
    };

    fn op() -> BuckOperatingPoint {
        BuckOperatingPoint {
            v_in: 48.0,
            v_out: 12.0,
            i_out: 20.0,
            i_ripple: 4.0,
            f_sw: 200e3,
        }
    }

    fn inductor(ac_factor: AcResistanceFactor) -> InductorParams {
        InductorParams {
            core: SteinmetzParams {
                k: 5.0,
                alpha: 1.4,
                beta: 2.5,
            },
            v_e: 2e-6,
            a_e: 50e-6,
            turns: 10,
            winding: WindingResistance {
                r_dc_20: 5e-3,
                alpha_t: COPPER_TC,
                ac_factor,
            },
            steinmetz_t: None,
        }
    }

    #[test]
    fn symmetric_triangle_harmonics() {
        // D = 1/2: 4·ΔI/(π²k²) peak for odd k, 0 for even k.
        let op = BuckOperatingPoint {
            v_out: 24.0,
            ..op()
        };
        let s = op.inductor_current_spectrum(4).unwrap();
        let pi2 = std::f64::consts::PI.powi(2);
        let peak1 = 4.0 * 4.0 / pi2;
        assert!((s.i_rms[0] * 2f64.sqrt() - peak1).abs() < 1e-12);
        assert!(s.i_rms[1].abs() < 1e-12);
        assert!((s.i_rms[2] * 2f64.sqrt() - peak1 / 9.0).abs() < 1e-12);
    }

    #[test]
    fn flux_swing_faraday() {
        // (48 − 12)·0.25 / (200 kHz · 10 · 50 mm²) = 9 / 100 = 0.09 T.
        assert!((op().inductor_flux_swing(10, 50e-6).unwrap() - 0.09).abs() < 1e-12);
        assert!(op().inductor_flux_swing(0, 50e-6).is_err());
        assert!(op().inductor_flux_swing(10, 0.0).is_err());
    }

    #[test]
    fn table_extrapolation_is_flagged() {
        let ind = inductor(AcResistanceFactor::Table(AcFactorTable {
            frequencies: vec![100e3, 1e6],
            factors: vec![1.0, 2.0],
        }));
        let l = op().inductor_losses(&ind, 20.0).unwrap();
        assert!(l.winding_extrapolated);
        assert!(l.p_winding_extrapolated > 0.0 && l.p_winding_extrapolated < l.p_winding);
        let l = op()
            .inductor_losses(&inductor(AcResistanceFactor::None), 20.0)
            .unwrap();
        assert!(!l.winding_extrapolated);
        assert_eq!(l.p_winding_extrapolated, 0.0);
    }

    #[test]
    fn dc_bias_closed_form() {
        // 48 V → 12 V, 200 kHz, ΔI = 4 A: L = (48 − 12)·0.25/(4 A · 200 kHz) = 11.25 µH.
        // N = 10, A_e = 50 mm²: ΔB = 0.09 T (flux_swing_faraday), ΔB/2 = 0.045 T.
        // I_out = 20 A: B_dc = 11.25e-6 · 20 / (10 · 50e-6) = 0.45 T = 10 · ΔB/2 → warning.
        let ind = inductor(AcResistanceFactor::None);
        let b_dc = op().inductor_dc_flux_density(&ind).unwrap();
        assert!((b_dc - 0.45).abs() < 1e-12, "{b_dc}");
        let w = op().inductor_dc_bias_warnings(&ind, None).unwrap();
        let [LossWarning::DcBiasNotModelled { b_dc, delta_b }] = w[..] else {
            panic!("{w:?}")
        };
        assert!((b_dc - 0.45).abs() < 1e-12 && (delta_b - 0.09).abs() < 1e-12);
        // Saturation: B_max = 0.45 + 0.045 = 0.495 T, above 0.49 T, not above 0.5 T.
        let w = op().inductor_dc_bias_warnings(&ind, Some(0.49)).unwrap();
        assert_eq!(w.len(), 2);
        let LossWarning::FluxDensityAboveSaturation { b_max, b_sat } = w[1] else {
            panic!("{w:?}")
        };
        assert!((b_max - 0.495).abs() < 1e-12 && b_sat == 0.49);
        assert_eq!(
            op().inductor_dc_bias_warnings(&ind, Some(0.5))
                .unwrap()
                .len(),
            1
        );
        // At the CCM boundary I_out = ΔI/2 = 2 A: B_dc = 0.045 T = ΔB/2 → no warning
        // (strict threshold); just above it, I_out = 2.1 A: B_dc = 0.04725 T → warning.
        let at = |i_out| BuckOperatingPoint { i_out, ..op() };
        assert!((at(2.0).inductor_dc_flux_density(&ind).unwrap() - 0.045).abs() < 1e-15);
        assert!(at(2.0)
            .inductor_dc_bias_warnings(&ind, None)
            .unwrap()
            .is_empty());
        assert_eq!(
            at(2.1).inductor_dc_bias_warnings(&ind, None).unwrap().len(),
            1
        );
        // No ripple: L undetermined, no warning; the flux density itself is an error.
        let flat = BuckOperatingPoint {
            i_ripple: 0.0,
            ..op()
        };
        assert!(flat
            .inductor_dc_bias_warnings(&ind, None)
            .unwrap()
            .is_empty());
        assert!(flat.inductor_dc_flux_density(&ind).is_err());
        assert!(op().inductor_dc_bias_warnings(&ind, Some(-1.0)).is_err());
        // The core loss does not change with the DC bias (not modelled).
        assert_eq!(
            at(2.0).inductor_losses(&ind, 25.0).unwrap().p_core,
            op().inductor_losses(&ind, 25.0).unwrap().p_core
        );
    }

    #[test]
    fn coupled_temperature_consistent() {
        let ind = inductor(AcResistanceFactor::None);
        let r = op().inductor_losses_coupled(&ind, 20.0, 40.0).unwrap();
        assert!((r.t_winding - (40.0 + 20.0 * r.losses.total())).abs() < 1e-5);
        let cold = op().inductor_losses(&ind, 40.0).unwrap();
        assert!(r.losses.p_winding > cold.p_winding);
        assert_eq!(r.losses.p_core, cold.p_core);
        assert!(op().inductor_losses_coupled(&ind, -1.0, 40.0).is_err());
        assert!(op().inductor_losses_coupled(&ind, 1.0, f64::NAN).is_err());
    }
}

/// Relative tolerance of [`BuckOperatingPoint::from_ripple_or_inductance`] when both the
/// ripple and the inductance are given (dimensionless): `|ΔI_given − ΔI(L)| ≤ 1e-3·ΔI(L)`.
pub const RIPPLE_INDUCTANCE_REL_TOL: f64 = 1e-3;

/// Result of [`BuckOperatingPoint::losses_with_inductor`]: device and inductor losses and
/// their sum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuckTotalLosses {
    /// Switch losses in W.
    pub devices: BuckLosses,
    /// Inductor losses in W.
    pub inductor: InductorLosses,
    /// Sum in W (devices + core + winding) with the validity warnings.
    pub total: LossTotal,
}

impl BuckLosses {
    /// Sum of these switch losses and the inductor losses `inductor` (if any), all in W, with
    /// `warnings`: [`LossTotal::new`] with `p_devices = self.total()`.
    ///
    /// # Errors
    ///
    /// As [`LossTotal::new`].
    pub fn total_with_inductor(
        &self,
        inductor: Option<&InductorLosses>,
        warnings: Vec<LossWarning>,
    ) -> Result<LossTotal> {
        LossTotal::new(self.total(), inductor, warnings)
    }
}

impl BuckOperatingPoint {
    /// Peak-to-peak inductor ripple in A of an ideal CCM buck from the inductance `l` in H
    /// (finite, > 0): on-time volt-seconds `L·ΔI = (V_in − V_out)·D/f_sw` with D = V_out/V_in
    /// (Erickson & Maksimović, *Fundamentals of Power Electronics*, 3rd ed., ch. 2), i.e.
    /// `ΔI = (V_in − V_out)·D/(L·f_sw)`. Inputs in V, V, H, Hz.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] unless `0 < v_out < v_in`, `f_sw > 0`, `l > 0`, all finite;
    /// [`Error::NonFinite`] on overflow.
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
        let di = (v_in - v_out) * op.duty() / (l * f_sw);
        if di.is_finite() {
            Ok(di)
        } else {
            Err(Error::NonFinite("buck ripple from inductance (A)".into()))
        }
    }

    /// Operating point from the inductance `l` in H instead of the ripple: voltages in V,
    /// output current in A, `f_sw` in Hz; `i_ripple` from [`Self::ripple_from_inductance`].
    ///
    /// # Errors
    ///
    /// As [`Self::ripple_from_inductance`] and [`Self::validate`].
    pub fn from_inductance(v_in: f64, v_out: f64, i_out: f64, l: f64, f_sw: f64) -> Result<Self> {
        let op = Self {
            v_in,
            v_out,
            i_out,
            i_ripple: Self::ripple_from_inductance(v_in, v_out, l, f_sw)?,
            f_sw,
        };
        op.validate()?;
        Ok(op)
    }

    /// Operating point from either the ripple `i_ripple` in A or the inductance `l` in H (or
    /// both): with only `l`, [`Self::from_inductance`]; with only `i_ripple`, that ripple;
    /// with both, `i_ripple` must agree with ΔI(L) within [`RIPPLE_INDUCTANCE_REL_TOL`]
    /// (relative) and is used. Voltages in V, `i_out` in A, `f_sw` in Hz.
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
                    "buck operating point needs i_ripple (A) or inductance l (H)".into(),
                ))
            }
            (Some(di), None) => di,
            (di, Some(l)) => {
                let from_l = Self::ripple_from_inductance(v_in, v_out, l, f_sw)?;
                match di {
                    Some(di) if (di - from_l).abs() > RIPPLE_INDUCTANCE_REL_TOL * from_l => {
                        return Err(Error::InvalidParameter(format!(
                            "i_ripple = {di} A disagrees with ΔI = {from_l} A from l = {l} H \
                             (relative tolerance {RIPPLE_INDUCTANCE_REL_TOL})"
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

    /// Inductance in H that gives this ripple in an ideal CCM buck:
    /// `L = (V_in − V_out)·D/(ΔI·f_sw)` (inverse of [`Self::ripple_from_inductance`]).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or `i_ripple = 0`.
    pub fn inductance(&self) -> Result<f64> {
        self.validate()?;
        if self.i_ripple <= 0.0 {
            return Err(Error::InvalidParameter(
                "inductance needs i_ripple > 0 A".into(),
            ));
        }
        let l = (self.v_in - self.v_out) * self.duty() / (self.i_ripple * self.f_sw);
        if l.is_finite() {
            Ok(l)
        } else {
            Err(Error::NonFinite("buck inductance (H)".into()))
        }
    }

    /// Validity warnings of the analytic CCM model itself: a
    /// [`LossWarning::BuckDiscontinuousConduction`] when `i_ripple/2 > i_out` (A), i.e. the
    /// triangular inductor current has its valley `I_out − ΔI/2` below zero (CCM/DCM boundary
    /// `ΔI = 2·I_out`, Erickson & Maksimović, 3rd ed., §5.1). Applies equally to points from
    /// [`Self::from_inductance`] and [`Self::from_ripple_or_inductance`]. Empty at and below
    /// the boundary.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point ([`Self::validate`]).
    pub fn model_warnings(&self) -> Result<Vec<LossWarning>> {
        self.validate()?;
        let half_ripple = 0.5 * self.i_ripple;
        Ok(if half_ripple > self.i_out {
            vec![LossWarning::BuckDiscontinuousConduction {
                i_out: self.i_out,
                half_ripple,
            }]
        } else {
            Vec::new()
        })
    }

    /// Steinmetz fit-range warnings ([`SteinmetzFitRange::check_triangle`]) of the buck
    /// inductor's triangular flux: ΔB in T from [`Self::inductor_flux_swing`] (B̂ = ΔB/2, DC
    /// bias not modelled), rising during D·T with D = [`Self::duty`]. The frequency bounds are
    /// compared with the iGSE equivalent frequencies of the ramps, f_sw/(2D) (on-time) and
    /// f_sw/(2(1 − D)) (off-time) in Hz (Sullivan 2010, Mühlethaler 2012), the same ramps
    /// the core loss ([`Self::inductor_losses`]) is evaluated on; the temperature bounds with
    /// `t_core` in °C (the inductor is one lumped thermal node, so pass the winding
    /// temperature).
    ///
    /// # Errors
    ///
    /// As [`Self::inductor_flux_swing`] and [`SteinmetzFitRange::check_triangle`].
    pub fn inductor_fit_warnings(
        &self,
        inductor: &InductorParams,
        fit: &SteinmetzFitRange,
        t_core: f64,
    ) -> Result<Vec<LossWarning>> {
        let db = self.inductor_flux_swing(inductor.turns, inductor.a_e)?;
        fit.check_triangle(self.f_sw, db, self.duty(), t_core)
    }

    /// DC flux density `B_dc = L·I_out/(N·A_e)` in T of the buck inductor
    /// ([`InductorParams::dc_flux_density`]) with L in H from [`Self::inductance`] (the
    /// inductance that gives `i_ripple`) and N, A_e (m²) of `inductor`. Evaluated in the
    /// algebraically identical form `B_dc = ΔB·I_out/ΔI` with ΔB of
    /// [`Self::inductor_flux_swing`] (substitute `L = (V_in − V_out)·D/(ΔI·f_sw)`), so that
    /// the ratio `B_dc/(ΔB/2) = 2·I_out/ΔI` checked by [`Self::inductor_dc_bias_warnings`] has
    /// no extra rounding at the CCM boundary.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point, `i_ripple = 0` (L
    /// undetermined) or an invalid inductor; [`Error::NonFinite`] on overflow.
    pub fn inductor_dc_flux_density(&self, inductor: &InductorParams) -> Result<f64> {
        inductor.validate()?;
        self.inductance()?;
        let db = self.inductor_flux_swing(inductor.turns, inductor.a_e)?;
        let b_dc = db * self.i_out / self.i_ripple;
        if b_dc.is_finite() {
            Ok(b_dc)
        } else {
            Err(Error::NonFinite("buck inductor DC flux density (T)".into()))
        }
    }

    /// DC-bias warnings of the buck inductor ([`dc_bias_warnings`]): B_dc from
    /// [`Self::inductor_dc_flux_density`] and ΔB from [`Self::inductor_flux_swing`], both in
    /// T, against [`crate::losses::DC_BIAS_RATIO_THRESHOLD`] and, when given, the material's
    /// saturation flux density `b_sat` in T (finite, > 0). Empty for `i_ripple = 0` (L and so
    /// B_dc are undetermined).
    ///
    /// The core loss ([`Self::inductor_losses`]) is not changed: the warning only says that
    /// it ignores the DC bias.
    ///
    /// # Errors
    ///
    /// As [`Self::inductor_dc_flux_density`], [`Self::inductor_flux_swing`] and
    /// [`dc_bias_warnings`].
    pub fn inductor_dc_bias_warnings(
        &self,
        inductor: &InductorParams,
        b_sat: Option<f64>,
    ) -> Result<Vec<LossWarning>> {
        self.validate()?;
        inductor.validate()?;
        if self.i_ripple == 0.0 {
            return Ok(Vec::new());
        }
        let b_dc = self.inductor_dc_flux_density(inductor)?;
        let db = self.inductor_flux_swing(inductor.turns, inductor.a_e)?;
        dc_bias_warnings(b_dc, db, b_sat)
    }

    /// Total buck loss in W: switch losses ([`Self::losses`] at junction temperatures `t_j`,
    /// high side, low side, in °C) plus inductor core and winding loss
    /// ([`Self::inductor_losses`] at `t_winding` in °C), summed by [`LossTotal::new`], with the
    /// fit-range warnings of [`Self::inductor_fit_warnings`] (at `t_winding`) when `fit` is
    /// given (core temperature = winding temperature `t_winding`, one lumped node), the
    /// model warnings of [`Self::model_warnings`] (DCM) and the DC-bias warning of
    /// [`Self::inductor_dc_bias_warnings`] (without `b_sat`; call that function for the
    /// saturation check). The values are returned also when a warning is present.
    ///
    /// # Errors
    ///
    /// As [`Self::losses`], [`Self::inductor_losses`] and [`Self::inductor_fit_warnings`].
    pub fn losses_with_inductor(
        &self,
        hs: &MosfetParams,
        ls: &MosfetParams,
        t_j: (f64, f64),
        inductor: &InductorParams,
        fit: Option<&SteinmetzFitRange>,
        t_winding: f64,
    ) -> Result<BuckTotalLosses> {
        let devices = self.losses(hs, ls, t_j)?;
        let l = self.inductor_losses(inductor, t_winding)?;
        let mut warnings = self.model_warnings()?;
        if let Some(r) = fit {
            warnings.extend(self.inductor_fit_warnings(inductor, r, t_winding)?);
        }
        warnings.extend(self.inductor_dc_bias_warnings(inductor, None)?);
        Ok(BuckTotalLosses {
            devices,
            inductor: l,
            total: devices.total_with_inductor(Some(&l), warnings)?,
        })
    }
}
