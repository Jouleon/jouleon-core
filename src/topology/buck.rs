//! Synchronous buck converter in continuous conduction mode (simulation mode 1).

use serde::{Deserialize, Serialize};

use super::commutation::HardSwitchedCurrents;
use crate::coupling::FixedPointOptions;
use crate::losses::{Losses, MosfetParams};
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
            .mosfet_switching_losses(hs, ls, self.v_in, self.f_sw)?;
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
