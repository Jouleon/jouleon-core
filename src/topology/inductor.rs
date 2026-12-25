//! Inductor of the converter operating points: current waveform and losses (jouleon#398).
//!
//! The buck has its own inductor model in closed form ([`super::BuckOperatingPoint`],
//! `inductor_losses` and related methods). This module gives every topology with a plain
//! filter inductor the same result from one description, the inductance and the
//! piecewise-linear current of one period ([`InductorWaveform`]):
//!
//! | Topology | Inductor | Frequency | L |
//! |---|---|---|---|
//! | buck | output | f_sw | (V_in − V_out)·D/(ΔI·f_sw) |
//! | boost | input | f_sw | V_in·D/(ΔI·f_sw) |
//! | half bridge | output, signed current | f_sw | (V_dc − V_out)·D/(ΔI·f_sw) |
//! | push-pull | output | 2·f_sw | (V_in/n − V_out)·D/(ΔI·f_sw) |
//! | full bridge | output | 2·f_sw | [`super::FullBridgeWaveforms::l_out`] |
//!
//! (inductor volt-second balance, Erickson & Maksimović, *Fundamentals of Power Electronics*,
//! 3rd ed., ch. 2 and 6). A boost with a diode enters DCM: triangle and zero-current interval
//! (ibid., ch. 5). The current of the full bridge with leakage has three segments
//! ([`super::full_bridge`], steps 1 to 3).
//!
//! Losses: winding from the harmonic spectrum of the current, core from the iGSE of
//! `B(t) = L·i(t)/(N·A_e)` ([`InductorParams::losses_from_current_waveform`]). For the
//! triangular current this equals the closed form of the buck. The flyback stores its energy
//! in a coupled inductor with two windings and is not covered.

use serde::{Deserialize, Serialize};

use super::buck::ripple_harmonic_count;
use super::{
    BoostMode, BoostOperatingPoint, BuckOperatingPoint, FullBridgeOperatingPoint,
    HalfBridgeOperatingPoint, PushPullOperatingPoint,
};
use crate::losses::{
    Excitation, InductorParams, InductorWaveformLosses, InductorWaveformThermalResult,
    SteinmetzFitRange,
};
use crate::{Error, Result};

/// Inductance and current of a filter inductor over one period of its ripple.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InductorWaveform {
    /// Inductance in H (finite, > 0) that belongs to the ripple.
    pub l: f64,
    /// Corner times in s, increasing over one period of the ripple.
    pub t: Vec<f64>,
    /// Inductor current in A at `t`, linear between the corners, last value = first value.
    pub i: Vec<f64>,
    /// The same current as the excitation of a magnetics design
    /// ([`crate::losses::MagneticDesign`]): triangle, or triangle with zero-current interval.
    pub excitation: Excitation,
}

impl InductorWaveform {
    /// Triangle around `i_dc` in A with the peak-to-peak ripple `delta_i` in A (> 0), rise
    /// fraction `duty` and frequency `f` in Hz.
    fn triangle(l: f64, f: f64, i_dc: f64, delta_i: f64, duty: f64) -> Self {
        let t = 1.0 / f;
        let (i_v, i_p) = (i_dc - 0.5 * delta_i, i_dc + 0.5 * delta_i);
        Self {
            l,
            t: vec![0.0, duty * t, t],
            i: vec![i_v, i_p, i_v],
            excitation: Excitation::Triangle {
                f,
                i_dc,
                delta_i,
                duty,
            },
        }
    }

    /// `self` if it has an inductance and a corner sequence that the losses can use. Rounding at
    /// the limits of an operating point (an inductance that underflows to 0 H, a ramp that fills
    /// the whole period) ends here instead of in a wrong waveform.
    fn checked(self) -> Result<Self> {
        if self.l > 0.0 && self.t.windows(2).all(|t| t[1] > t[0]) {
            Ok(self)
        } else {
            Err(Error::InvalidParameter(format!(
                "the inductor current has no usable triangle at this operating point \
                 (L = {} H, corners at {:?} s)",
                self.l, self.t
            )))
        }
    }

    /// Number of listed harmonics: that of the buck's closed form at the shorter ramp of
    /// `excitation`. The commutation ramp of a full bridge with leakage is shorter; I_rms stays
    /// exact, only the split of the AC winding loss over the harmonics gets coarser.
    fn harmonics(&self) -> usize {
        match self.excitation {
            Excitation::Sine { .. } => 1,
            Excitation::Triangle { duty, .. } => ripple_harmonic_count(duty),
            Excitation::TriangleDcm { d_rise, d_fall, .. } => {
                ripple_harmonic_count(d_rise.min(d_fall))
            }
        }
    }

    /// Core and winding losses in W at the winding temperature `t_winding` in °C, with peak
    /// flux densities, RMS current and the warnings of the fit range `fit` and of the DC bias:
    /// [`InductorParams::losses_from_current_waveform`].
    ///
    /// # Errors
    ///
    /// As [`InductorParams::losses_from_current_waveform`].
    pub fn losses(
        &self,
        inductor: &InductorParams,
        t_winding: f64,
        fit: Option<&SteinmetzFitRange>,
    ) -> Result<InductorWaveformLosses> {
        inductor.losses_from_current_waveform(
            self.l,
            &self.t,
            &self.i,
            t_winding,
            self.harmonics(),
            fit,
        )
    }

    /// [`Self::losses`] with the winding temperature from the thermal resistance `r_th` in K/W
    /// to the reference `t_ref` in °C:
    /// [`InductorParams::losses_from_current_waveform_coupled`].
    ///
    /// # Errors
    ///
    /// As [`InductorParams::losses_from_current_waveform_coupled`].
    pub fn losses_coupled(
        &self,
        inductor: &InductorParams,
        r_th: f64,
        t_ref: f64,
        fit: Option<&SteinmetzFitRange>,
    ) -> Result<InductorWaveformThermalResult> {
        inductor.losses_from_current_waveform_coupled(
            self.l,
            &self.t,
            &self.i,
            r_th,
            t_ref,
            self.harmonics(),
            fit,
        )
    }
}

/// `delta_i` in A if > 0, else the error for the undetermined inductance.
fn need_ripple(delta_i: f64) -> Result<f64> {
    if delta_i > 0.0 {
        Ok(delta_i)
    } else {
        Err(Error::InvalidParameter(
            "the inductor needs a ripple current i_ripple > 0 A (it fixes the inductance)".into(),
        ))
    }
}

impl BuckOperatingPoint {
    /// Output inductor: triangle I_out ± ΔI/2 (module documentation of `topology::inductor`).
    /// Its losses equal those of [`Self::inductor_losses`]. Forced continuous conduction
    /// (synchronous rectifier): for a diode buck with ΔI/2 > I_out the triangle does not hold,
    /// see [`Self::model_warnings`].
    ///
    /// # Errors
    ///
    /// As [`Self::inductance`]; [`Error::InvalidParameter`] also if rounding leaves no triangle.
    pub fn inductor_waveform(&self) -> Result<InductorWaveform> {
        InductorWaveform::triangle(
            self.inductance()?,
            self.f_sw,
            self.i_out,
            self.i_ripple,
            self.duty(),
        )
        .checked()
    }
}

impl BoostOperatingPoint {
    /// Input inductor (`synchronous`: forced CCM of a synchronous rectifier, else a diode with
    /// DCM): triangle around I_L = I_out·V_out/V_in, in DCM 0 → I_peak over D·T, back to 0
    /// over D_2·T, then zero (module documentation of `topology::inductor`). Without load
    /// current a diode boost has no inductor current and no inductor loss.
    ///
    /// # Errors
    ///
    /// As [`Self::inductance`]; [`Error::InvalidParameter`] also if rounding leaves no triangle.
    pub fn inductor_waveform(&self, synchronous: bool) -> Result<InductorWaveform> {
        let l = self.inductance()?;
        let w = self.waveform(synchronous)?;
        if w.mode == BoostMode::Ccm {
            return InductorWaveform::triangle(l, self.f_sw, w.i_l_avg, self.i_ripple, w.duty)
                .checked();
        }
        let t = 1.0 / self.f_sw;
        if w.i_peak <= 0.0 {
            // No load: no pulses. The CCM fractions only complete the (zero) triangle.
            let d = self.duty();
            return InductorWaveform {
                l,
                t: vec![0.0, d * t, t],
                i: vec![0.0; 3],
                excitation: Excitation::TriangleDcm {
                    f: self.f_sw,
                    i_peak: 0.0,
                    d_rise: d,
                    d_fall: 1.0 - d,
                },
            }
            .checked();
        }
        let (t_1, t_2) = (w.duty * t, (w.duty + w.duty_rectifier) * t);
        let (times, currents) = if t_2 < t {
            (vec![0.0, t_1, t_2, t], vec![0.0, w.i_peak, 0.0, 0.0])
        } else {
            (vec![0.0, t_1, t], vec![0.0, w.i_peak, 0.0])
        };
        InductorWaveform {
            l,
            t: times,
            i: currents,
            excitation: Excitation::TriangleDcm {
                f: self.f_sw,
                i_peak: w.i_peak,
                d_rise: w.duty,
                d_fall: w.duty_rectifier.min(1.0 - w.duty),
            },
        }
        .checked()
    }
}

impl HalfBridgeOperatingPoint {
    /// Inductance in H that gives the ripple `i_ripple`: the inductor sees V_dc − V_out during
    /// the high-side on-time, `L = (V_dc − V_out)·D/(ΔI·f_sw)` with D = V_out/V_dc (module
    /// documentation of [`super::half_bridge`]).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or `i_ripple = 0`,
    /// [`Error::NonFinite`] if the result overflows.
    pub fn inductance(&self) -> Result<f64> {
        self.validate()?;
        let delta_i = need_ripple(self.i_ripple)?;
        crate::passives::finite(
            "half-bridge inductance (H)",
            (self.v_dc - self.v_out) * self.duty() / (delta_i * self.f_sw),
        )
    }

    /// Output inductor: triangle I ± ΔI/2 around the signed average current (module
    /// documentation of `topology::inductor`).
    ///
    /// # Errors
    ///
    /// As [`Self::inductance`]; [`Error::InvalidParameter`] also if rounding leaves no triangle.
    pub fn inductor_waveform(&self) -> Result<InductorWaveform> {
        InductorWaveform::triangle(
            self.inductance()?,
            self.f_sw,
            self.i_l_avg,
            self.i_ripple,
            self.duty(),
        )
        .checked()
    }
}

impl PushPullOperatingPoint {
    /// Output inductor: triangle I_out ± ΔI/2 at 2·f_sw, rising during the on-time D·T of a
    /// switch, i.e. the fraction 2·D of its period (module documentation of
    /// `topology::inductor`).
    ///
    /// # Errors
    ///
    /// As [`Self::output_inductance`]; [`Error::InvalidParameter`] also for `i_ripple = 0` and if
    /// rounding leaves no triangle.
    pub fn inductor_waveform(&self) -> Result<InductorWaveform> {
        self.validate()?;
        need_ripple(self.i_ripple)?;
        InductorWaveform::triangle(
            self.output_inductance()?,
            2.0 * self.f_sw,
            self.i_out,
            self.i_ripple,
            2.0 * self.duty(),
        )
        .checked()
    }
}

impl FullBridgeOperatingPoint {
    /// Output inductor over one half period at 2·f_sw: I_0 → I_v (commutation), I_v → I_p
    /// (power transfer), I_p → I_0 (freewheeling), see [`super::full_bridge`]. The losses use
    /// these three segments. The `excitation` for a magnetics design joins the two falling
    /// segments to one ramp, which is exact without leakage; with leakage the two
    /// slopes V_out/L_o and V_out/(L_o + L_lk/n²) differ, and a design from the joined ramp is
    /// off by about 1 % in the losses and 2 % in the peak flux density.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point, `i_ripple = 0` or a triangle lost
    /// to rounding, [`Error::NonFinite`] if the result overflows.
    pub fn inductor_waveform(&self) -> Result<InductorWaveform> {
        self.validate()?;
        need_ripple(self.i_ripple)?;
        let w = self.waveforms()?;
        let l = w.l_out.ok_or_else(|| {
            Error::InvalidParameter("full bridge: no output inductance without ripple".into())
        })?;
        let f = 2.0 * self.f_sw;
        let mut points = self.output_current_points()?;
        points.dedup_by(|b, a| b.0 <= a.0);
        InductorWaveform {
            l,
            t: points.iter().map(|p| p.0).collect(),
            i: points.iter().map(|p| p.1).collect(),
            excitation: Excitation::Triangle {
                f,
                i_dc: self.i_out,
                delta_i: self.i_ripple,
                duty: w.duty_eff,
            },
        }
        .checked()
    }
}
