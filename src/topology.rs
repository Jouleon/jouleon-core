//! Analytic operating-point loss calculation for converter topologies (simulation mode 1).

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
    pub fn validate(&self) -> Result<()> {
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
    pub fn losses(
        &self,
        hs: &MosfetParams,
        ls: &MosfetParams,
        t_j: (f64, f64),
    ) -> Result<BuckLosses> {
        self.validate()?;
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
    pub fn losses_coupled(
        &self,
        hs: &MosfetParams,
        ls: &MosfetParams,
        r_th_ja: (f64, f64),
        t_ambient: f64,
    ) -> Result<BuckThermalResult> {
        use crate::coupling::solve_junction_temperature;
        self.validate()?;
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
}
