//! Synchronous buck converter in continuous conduction mode (simulation mode 1).

use serde::{Deserialize, Serialize};

use crate::losses::{Losses, MosfetParams};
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
    /// The high side switches hard at the valley (turn-on) and peak (turn-off) current;
    /// the low side switches at zero voltage (synchronous rectifier), so only conduction loss
    /// is counted for it in this phase-0 model.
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
        let i_on = (self.i_out - self.i_ripple / 2.0).max(0.0);
        let i_off = self.i_out + self.i_ripple / 2.0;
        let sw = self.f_sw
            * (hs.e_on_ref * i_on / hs.i_ref + hs.e_off_ref * i_off / hs.i_ref)
            * (self.v_in / hs.v_ref);
        Ok(BuckLosses {
            high_side: Losses {
                conduction: hs.conduction_loss(i_hs, t_j.0),
                switching: sw,
            },
            low_side: Losses {
                conduction: ls.conduction_loss(i_ls, t_j.1),
                switching: 0.0,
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
