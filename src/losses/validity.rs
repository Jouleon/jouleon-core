//! Validity warnings of loss models and the summed loss of a converter.
//!
//! A Steinmetz fit is only trustworthy inside the range of the measurements it was fitted to
//! (frequency, peak flux density, temperature). [`SteinmetzFitRange`] states that range;
//! [`SteinmetzFitRange::check`] returns a [`LossWarning`] for every quantity outside it. The
//! loss value is still computed and returned; the warning tells the caller it is extrapolated.
//! For triangular and piecewise-linear flux ([`SteinmetzFitRange::check_triangle`],
//! [`SteinmetzFitRange::check_piecewise_linear`]) the frequency checked is the iGSE equivalent
//! frequency of each linear segment.

use serde::{Deserialize, Serialize};

use super::igbt::{check_finite, check_non_negative};
use super::magnetics::{
    check_closed_period, piecewise_linear_equivalent_frequencies,
    triangle_dcm_equivalent_frequencies, triangle_equivalent_frequencies,
};
use super::InductorLosses;
#[cfg(doc)]
use super::SteinmetzParams;
use super::TurnOnBasis;
use crate::{Error, Result};

/// Fit range of a set of Steinmetz parameters ([`super::SteinmetzParams`]): the measured
/// operating points they were fitted to, e.g. from the material datasheet's loss curves.
///
/// Every bound is optional (`None` = not stated, never warned); bounds are inclusive. A bound
/// that is given must be finite, and `min ≤ max` when both are given.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct SteinmetzFitRange {
    /// Lowest fitted frequency in Hz (> 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f_min: Option<f64>,
    /// Highest fitted frequency in Hz (> 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f_max: Option<f64>,
    /// Lowest fitted peak flux density B̂ in T (≥ 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b_peak_min: Option<f64>,
    /// Highest fitted peak flux density B̂ in T (≥ 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b_peak_max: Option<f64>,
    /// Lowest fitted core temperature in °C (> −273.15); compared with the winding
    /// temperature of the lumped inductor node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_min: Option<f64>,
    /// Highest fitted core temperature in °C (> −273.15); compared with the winding
    /// temperature of the lumped inductor node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_max: Option<f64>,
}

/// Quantity of a [`SteinmetzFitRange`] bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FitQuantity {
    /// Frequency in Hz.
    Frequency,
    /// Peak flux density B̂ in T (half the peak-to-peak swing; DC bias not modelled).
    FluxDensityPeak,
    /// Core temperature in °C. The inductor is one lumped thermal node, so this is the
    /// winding temperature of the loss model (`t_winding`).
    Temperature,
}

/// A warning attached to a loss result: the value was computed, but a model was used outside
/// its stated validity range.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LossWarning {
    /// The operating point is outside the Steinmetz fit range in `quantity`: `value` (unit of
    /// the quantity, see [`FitQuantity`]) is below `min` or above `max` (same unit; `None` =
    /// bound not stated).
    OutsideSteinmetzFitRange {
        quantity: FitQuantity,
        value: f64,
        min: Option<f64>,
        max: Option<f64>,
    },
    /// The analytic CCM buck model ([`crate::topology::BuckOperatingPoint`]) was used at a
    /// point with `half_ripple = ΔI/2 > i_out` (both in A): the triangular current reaches
    /// below zero. A synchronous buck then runs in forced CCM (negative valley), which the
    /// model covers; an asynchronous (diode) buck enters DCM, which it does not (use the
    /// simulated current of mode 2/3 instead).
    BuckDiscontinuousConduction { i_out: f64, half_ripple: f64 },
    /// The inductor core carries a DC flux density `b_dc` in T (signed, `B_dc = L·I_dc/(N·A_e)`)
    /// with `|b_dc|` above [`DC_BIAS_RATIO_THRESHOLD`] times half the peak-to-peak AC swing
    /// `delta_b` in T (> 0): the mean flux lies above half the swing (unipolar flux for waveforms
    /// symmetric about their mean, such as the CCM triangle). The Steinmetz / iGSE core loss is evaluated
    /// from the AC swing only, as if `b_dc` were 0; under DC bias the real loss is typically
    /// higher (Mühlethaler et al., IEEE TPEL 27(2), 2012), so the core loss is not covered by
    /// the model. See [`dc_bias_warnings`].
    DcBiasNotModelled { b_dc: f64, delta_b: f64 },
    /// The peak flux density `b_max = |B_dc| + ΔB/2` in T exceeds the saturation flux density
    /// `b_sat` in T of the core material: the core saturates, the inductance collapses and
    /// neither the current waveform nor the core loss of the linear model is valid. See
    /// [`dc_bias_warnings`].
    FluxDensityAboveSaturation { b_max: f64, b_sat: f64 },
    /// The junction temperature `t_j` in °C of a semiconductor exceeds the maximum junction
    /// temperature `t_j_max` in °C of its datasheet (since v2.7.0): the device is operated
    /// outside its ratings (destruction or drastically shortened life), and the loss models,
    /// fitted at or below `t_j_max`, are extrapolated. See [`junction_temperature_warning`].
    JunctionTemperatureAboveMaximum { t_j: f64, t_j_max: f64 },
    /// The turn-on energy of a MOSFET was measured with another kind of freewheeling device than that of the
    /// converter, or it is unknown whether it was; `basis` gives the direction of the error. See
    /// [`turn_on_warning`].
    TurnOnEnergyMismatch { basis: TurnOnBasis },
}

/// Ratio `|B_dc| / (ΔB/2)` (dimensionless) above which [`dc_bias_warnings`] reports
/// [`LossWarning::DcBiasNotModelled`].
///
/// Why 1: Steinmetz parameters (and the iGSE built on them) are fitted to symmetric,
/// bipolar excitation with no DC flux (B_dc = 0, loop centred on the origin). Mühlethaler,
/// Biela, Kolar and Ecklebe, "Core Losses Under the DC Bias Condition Based on Steinmetz
/// Parameters", IEEE Trans. Power Electron., vol. 27, no. 2, pp. 953–963, Feb. 2012, show that
/// the loss density under DC bias is not a function of (f, B̂) alone: the Steinmetz parameters
/// themselves change with the premagnetisation H_dc (their "Steinmetz premagnetization graph"),
/// in general towards higher loss. The size of that change depends on H_dc and the material,
/// which the model does not have; so no literature value gives a sharp limit, and this ratio is
/// an engineering threshold. 1 is the point where the flux becomes unipolar
/// for waveforms symmetric about their mean (`|B_dc| > ΔB/2` ⇔ B(t) never changes sign; a DCM
/// waveform is unipolar with a mean below its midpoint and is not flagged): the minor loop then lies entirely on one side
/// of the B–H curve, qualitatively outside the conditions of the fit. For a linear inductor
/// `B_dc/(ΔB/2) = 2·I_dc/ΔI`, so in a CCM buck the warning appears whenever
/// `I_out > ΔI/2`, i.e. at every CCM point away from the CCM/DCM boundary.
pub const DC_BIAS_RATIO_THRESHOLD: f64 = 1.0;

/// DC-bias and saturation warnings of an inductor core with DC flux density `b_dc` in T
/// (finite, signed), peak-to-peak AC flux swing `delta_b` in T (finite, ≥ 0) and, if the
/// material states one, saturation flux density `b_sat` in T (finite, > 0).
///
/// - [`LossWarning::DcBiasNotModelled`] when `delta_b > 0` and
///   `|b_dc| > DC_BIAS_RATIO_THRESHOLD · delta_b/2` (see [`DC_BIAS_RATIO_THRESHOLD`]; without
///   AC swing there is no core loss to misjudge).
/// - [`LossWarning::FluxDensityAboveSaturation`] when `|b_dc| + delta_b/2 > b_sat`.
///
/// At most one warning of each kind, in that order; empty otherwise. For a linear inductor
/// `b_dc = L·I_dc/(N·A_e)` ([`super::InductorParams::dc_flux_density`]), from the flux linkage
/// λ = L·i = N·A_e·B.
///
/// # Errors
///
/// [`Error::InvalidParameter`] for a non-finite `b_dc`, an invalid `delta_b` or `b_sat`;
/// [`Error::NonFinite`] when `|b_dc| + delta_b/2` overflows.
pub fn dc_bias_warnings(b_dc: f64, delta_b: f64, b_sat: Option<f64>) -> Result<Vec<LossWarning>> {
    check_finite("DC flux density b_dc (T)", b_dc)?;
    check_non_negative("flux swing delta_b (T)", delta_b)?;
    if let Some(b) = b_sat {
        check_finite("saturation flux density b_sat (T)", b)?;
        if b <= 0.0 {
            return Err(Error::InvalidParameter(format!(
                "saturation flux density b_sat = {b} T must be > 0"
            )));
        }
    }
    let half = 0.5 * delta_b;
    let mut out = Vec::new();
    if delta_b > 0.0 && b_dc.abs() > DC_BIAS_RATIO_THRESHOLD * half {
        out.push(LossWarning::DcBiasNotModelled { b_dc, delta_b });
    }
    if let Some(b_sat) = b_sat {
        let b_max = b_dc.abs() + half;
        if !b_max.is_finite() {
            return Err(Error::NonFinite("peak flux density (T)".into()));
        }
        if b_max > b_sat {
            out.push(LossWarning::FluxDensityAboveSaturation { b_max, b_sat });
        }
    }
    Ok(out)
}

/// Saturation warning of a magnetic core with peak flux density `b_max` in T (the largest
/// |B(t)| over the period; finite, ≥ 0) and saturation flux density `b_sat` in T (finite, > 0)
/// at the core temperature: [`LossWarning::FluxDensityAboveSaturation`] when `b_max > b_sat`
/// (strictly; `b_max = b_sat` is still on the curve), `None` otherwise.
///
/// For a linear inductor `B(t) = L·i(t)/(N·A_e)` (flux linkage λ = L·i = N·A_e·B), so
/// `b_max = L·max|i|/(N·A_e)`. [`dc_bias_warnings`] uses the same comparison with
/// `b_max = |B_dc| + ΔB/2`, which equals the peak for waveforms symmetric about their mean.
///
/// # Errors
///
/// [`Error::InvalidParameter`] for a non-finite or negative `b_max`, or an invalid `b_sat`.
pub fn saturation_warning(b_max: f64, b_sat: f64) -> Result<Option<LossWarning>> {
    check_non_negative("peak flux density b_max (T)", b_max)?;
    check_finite("saturation flux density b_sat (T)", b_sat)?;
    if b_sat <= 0.0 {
        return Err(Error::InvalidParameter(format!(
            "saturation flux density b_sat = {b_sat} T must be > 0"
        )));
    }
    Ok((b_max > b_sat).then_some(LossWarning::FluxDensityAboveSaturation { b_max, b_sat }))
}

/// Warning for a junction temperature `t_j` in °C (finite) above the maximum junction
/// temperature `t_j_max` in °C (finite, > −273.15) of the device's datasheet:
/// [`LossWarning::JunctionTemperatureAboveMaximum`] when `t_j > t_j_max` (strictly; operation
/// at the rating is allowed by the datasheet), `None` otherwise.
///
/// The limit is the datasheet's absolute maximum rating (e.g. T_j,max / T_vj,op,max), not a
/// derated design limit; a design margin is the user's choice.
///
/// # Errors
///
/// [`Error::InvalidParameter`] for a non-finite `t_j` or an invalid `t_j_max`.
pub fn junction_temperature_warning(t_j: f64, t_j_max: f64) -> Result<Option<LossWarning>> {
    check_finite("junction temperature t_j (°C)", t_j)?;
    check_finite("maximum junction temperature t_j_max (°C)", t_j_max)?;
    if t_j_max <= -273.15 {
        return Err(Error::InvalidParameter(format!(
            "maximum junction temperature t_j_max = {t_j_max} °C must be > -273.15 °C"
        )));
    }
    Ok((t_j > t_j_max).then_some(LossWarning::JunctionTemperatureAboveMaximum { t_j, t_j_max }))
}

/// Warning for a turn-on energy that does not fit its freewheeling device or may not fit it:
/// [`LossWarning::TurnOnEnergyMismatch`] for [`TurnOnBasis::TooLow`], [`TurnOnBasis::TooHigh`] and their `Maybe…`
/// variants. `None` for an energy that fits, and for [`TurnOnBasis::NotStated`]: a freewheeling device with recovery is
/// what datasheets use as a rule.
pub fn turn_on_warning(basis: TurnOnBasis) -> Option<LossWarning> {
    match basis {
        TurnOnBasis::NoRecovery | TurnOnBasis::IncludesRecovery | TurnOnBasis::NotStated => None,
        TurnOnBasis::MaybeTooLow
        | TurnOnBasis::MaybeTooHigh
        | TurnOnBasis::TooLow
        | TurnOnBasis::TooHigh => Some(LossWarning::TurnOnEnergyMismatch { basis }),
    }
}

impl SteinmetzFitRange {
    /// Checks the ranges stated on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        let pairs = [
            ("f", self.f_min, self.f_max, 0.0, false),
            ("b_peak", self.b_peak_min, self.b_peak_max, 0.0, true),
            ("t", self.t_min, self.t_max, -273.15, false),
        ];
        for (name, lo, hi, floor, floor_ok) in pairs {
            for x in [lo, hi].into_iter().flatten() {
                check_finite(&format!("Steinmetz fit range {name} bound"), x)?;
                if x < floor || (!floor_ok && x == floor) {
                    return Err(Error::InvalidParameter(format!(
                        "Steinmetz fit range {name} bound {x} must be {} {floor}",
                        if floor_ok { "≥" } else { ">" }
                    )));
                }
            }
            if let (Some(lo), Some(hi)) = (lo, hi) {
                if lo > hi {
                    return Err(Error::InvalidParameter(format!(
                        "Steinmetz fit range {name}: min {lo} > max {hi}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Warnings for the operating point frequency `f` in Hz, peak flux density `b_peak` in T
    /// and core temperature `t` in °C (all finite; the winding temperature of the lumped
    /// inductor node): one [`LossWarning`] per quantity below its
    /// `min` or above its `max` (bounds inclusive); empty inside the range.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid range ([`Self::validate`]) or a non-finite
    /// operating point.
    pub fn check(&self, f: f64, b_peak: f64, t: f64) -> Result<Vec<LossWarning>> {
        self.validate()?;
        let items = [
            (FitQuantity::Frequency, f, self.f_min, self.f_max),
            (
                FitQuantity::FluxDensityPeak,
                b_peak,
                self.b_peak_min,
                self.b_peak_max,
            ),
            (FitQuantity::Temperature, t, self.t_min, self.t_max),
        ];
        let mut out = Vec::new();
        for (quantity, value, min, max) in items {
            push_if_outside(&mut out, quantity, value, min, max)?;
        }
        Ok(out)
    }

    /// Warnings for a triangular flux density of frequency `f` in Hz (finite, > 0),
    /// peak-to-peak swing `delta_b` in T (finite, ≥ 0) and rise fraction `duty`
    /// (dimensionless, 0 < D < 1), as in [`SteinmetzParams::p_v_triangle`], at core temperature
    /// `t` in °C (finite; the winding temperature of the lumped inductor node).
    ///
    /// The frequency bounds are compared with the iGSE equivalent frequency of each ramp,
    /// `f/(2D)` (rise) and `f/(2(1 − D))` (fall)
    /// ([`triangle_equivalent_frequencies`]; Sullivan 2010, Mühlethaler
    /// 2012), not with f; the peak flux bounds with B̂ = ΔB/2; the temperature bounds with `t`.
    /// The result has the type of [`Self::check`], at most one
    /// [`LossWarning::OutsideSteinmetzFitRange`] per bound: the highest ramp frequency if it
    /// is above `f_max`, the lowest if it is below `f_min`, then B̂, then temperature. A zero
    /// swing (no core loss) is not frequency-checked.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid range ([`Self::validate`]) or inputs,
    /// [`Error::NonFinite`] on overflow.
    pub fn check_triangle(
        &self,
        f: f64,
        delta_b: f64,
        duty: f64,
        t: f64,
    ) -> Result<Vec<LossWarning>> {
        check_non_negative("flux swing delta_b (T)", delta_b)?;
        let f_eq = triangle_equivalent_frequencies(f, duty)?;
        let f_eq: &[f64] = if delta_b == 0.0 { &[] } else { &f_eq };
        self.check_segments(f_eq, 0.5 * delta_b, t)
    }

    /// Warnings for a DCM triangle ([`SteinmetzParams::p_v_triangle_dcm`]: frequency `f` in Hz,
    /// swing `delta_b` in T, ramp fractions `d_rise`, `d_fall`) at core temperature `t` in °C:
    /// the frequency bounds are compared with the equivalent frequencies `f/(2·D_rise)` and
    /// `f/(2·D_fall)` of the two ramps (the idle interval has no dB/dt), the peak flux bounds
    /// with ΔB/2, the temperature bounds with `t`. Result as [`Self::check_triangle`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid range or inputs, [`Error::NonFinite`] on
    /// overflow.
    pub fn check_triangle_dcm(
        &self,
        f: f64,
        delta_b: f64,
        d_rise: f64,
        d_fall: f64,
        t: f64,
    ) -> Result<Vec<LossWarning>> {
        check_non_negative("flux swing delta_b (T)", delta_b)?;
        let f_eq = triangle_dcm_equivalent_frequencies(f, d_rise, d_fall)?;
        let f_eq: &[f64] = if delta_b == 0.0 { &[] } else { &f_eq };
        self.check_segments(f_eq, 0.5 * delta_b, t)
    }

    /// Warnings for a periodic piecewise-linear flux density (inputs as
    /// [`SteinmetzParams::p_v_piecewise_linear`]: `period` in s, corner times `t_points` in s,
    /// flux densities `b_points` in T) at core temperature `t` in °C (finite; the winding
    /// temperature of the lumped inductor node).
    ///
    /// The frequency bounds are compared with the iGSE equivalent frequency
    /// `f_eq,k = |ΔB_k|/(2·ΔB·Δt_k)` of every flux ramp (monotonic run between turning points;
    /// [`piecewise_linear_equivalent_frequencies`], which also says how noise and idle
    /// intervals are handled; Venkatachalam 2002 eq. (11), Sullivan 2010, Mühlethaler 2012),
    /// the peak flux bounds with B̂ = ΔB/2 (ΔB = max b − min b, DC bias not modelled), the
    /// temperature bounds with `t`. A sampled sine of frequency f gives f_eq ≈ f (within +0.5 %). Result as
    /// [`Self::check`], at most one [`LossWarning::OutsideSteinmetzFitRange`] per bound: the
    /// highest ramp frequency if it is above `f_max`, the lowest if it is below `f_min`, then
    /// B̂, then temperature.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid range or waveform, [`Error::NonFinite`] on
    /// overflow.
    pub fn check_piecewise_linear(
        &self,
        period: f64,
        t_points: &[f64],
        b_points: &[f64],
        t: f64,
    ) -> Result<Vec<LossWarning>> {
        let f_eq = piecewise_linear_equivalent_frequencies(period, t_points, b_points)?;
        let b_max = b_points.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let b_min = b_points.iter().copied().fold(f64::INFINITY, f64::min);
        self.check_segments(&f_eq, 0.5 * (b_max - b_min), t)
    }

    /// As [`Self::check_piecewise_linear`] for one closed period given with its closing point,
    /// like [`SteinmetzParams::core_loss_closed_period`]: corner times `t_points` in s
    /// (strictly increasing, at least 3), flux densities `b_points` in T with
    /// `b[last] = b[0]`, period `t[last] − t[0]`; core temperature `t` in °C.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for different lengths, fewer than 3 points or an open
    /// period; otherwise as [`Self::check_piecewise_linear`].
    pub fn check_closed_period(
        &self,
        t_points: &[f64],
        b_points: &[f64],
        t: f64,
    ) -> Result<Vec<LossWarning>> {
        let n = check_closed_period(t_points, b_points)?;
        self.check_piecewise_linear(t_points[n] - t_points[0], &t_points[..n], &b_points[..n], t)
    }

    /// Fit-range warnings for ramp equivalent frequencies `f_eq` in Hz (the highest if
    /// above `f_max`, then the lowest if below `f_min`), peak flux density `b_peak` in T and
    /// core temperature `t` in °C.
    fn check_segments(&self, f_eq: &[f64], b_peak: f64, t: f64) -> Result<Vec<LossWarning>> {
        self.validate()?;
        let mut out = Vec::new();
        for &f in f_eq {
            check_finite("ramp equivalent frequency (Hz)", f)?;
        }
        if let Some(f_hi) = f_eq.iter().copied().reduce(f64::max) {
            if self.f_max.is_some_and(|m| f_hi > m) {
                push_if_outside(
                    &mut out,
                    FitQuantity::Frequency,
                    f_hi,
                    self.f_min,
                    self.f_max,
                )?;
            }
        }
        if let Some(f_lo) = f_eq.iter().copied().reduce(f64::min) {
            if self.f_min.is_some_and(|m| f_lo < m) {
                push_if_outside(
                    &mut out,
                    FitQuantity::Frequency,
                    f_lo,
                    self.f_min,
                    self.f_max,
                )?;
            }
        }
        push_if_outside(
            &mut out,
            FitQuantity::FluxDensityPeak,
            b_peak,
            self.b_peak_min,
            self.b_peak_max,
        )?;
        push_if_outside(
            &mut out,
            FitQuantity::Temperature,
            t,
            self.t_min,
            self.t_max,
        )?;
        Ok(out)
    }
}

/// Pushes a [`LossWarning::OutsideSteinmetzFitRange`] when `value` (finite, unit of
/// `quantity`) is below `min` or above `max` (inclusive bounds, `None` = not stated).
fn push_if_outside(
    out: &mut Vec<LossWarning>,
    quantity: FitQuantity,
    value: f64,
    min: Option<f64>,
    max: Option<f64>,
) -> Result<()> {
    check_finite("fit-range operating point", value)?;
    let below = min.is_some_and(|m| value < m);
    let above = max.is_some_and(|m| value > m);
    if below || above {
        out.push(LossWarning::OutsideSteinmetzFitRange {
            quantity,
            value,
            min,
            max,
        });
    }
    Ok(())
}

/// Summed losses of a converter in W: semiconductors plus inductor, with the warnings of the
/// models used. This is the one place where the parts are added up.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct LossTotal {
    /// All semiconductor losses (conduction + switching + recovery) in W.
    pub p_devices: f64,
    /// Inductor core loss in W (0 without an inductor).
    pub p_core: f64,
    /// Inductor winding loss in W (0 without an inductor).
    pub p_winding: f64,
    /// Total `p_devices + p_core + p_winding` in W.
    pub total: f64,
    /// Validity warnings of the models (empty when every model was inside its range).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<LossWarning>,
}

impl LossTotal {
    /// Sums `p_devices` in W (finite, ≥ 0) and the inductor losses (if any) into a
    /// [`LossTotal`] carrying `warnings`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for a negative or non-finite part, [`Error::NonFinite`] when
    /// the sum overflows.
    pub fn new(
        p_devices: f64,
        inductor: Option<&InductorLosses>,
        warnings: Vec<LossWarning>,
    ) -> Result<Self> {
        let (p_core, p_winding) = inductor.map_or((0.0, 0.0), |l| (l.p_core, l.p_winding));
        for (name, x) in [
            ("p_devices (W)", p_devices),
            ("p_core (W)", p_core),
            ("p_winding (W)", p_winding),
        ] {
            if !(x.is_finite() && x >= 0.0) {
                return Err(Error::InvalidParameter(format!(
                    "loss total: {name} = {x} must be finite and ≥ 0"
                )));
            }
        }
        let total = p_devices + p_core + p_winding;
        if !total.is_finite() {
            return Err(Error::NonFinite("total loss (W)".into()));
        }
        Ok(Self {
            p_devices,
            p_core,
            p_winding,
            total,
            warnings,
        })
    }

    /// Total inductor loss `p_core + p_winding` in W.
    pub fn p_inductor(&self) -> f64 {
        self.p_core + self.p_winding
    }
}

/// [`LossTotal`] with the ESR loss of the output capacitor as a further part: the losses of a
/// whole converter in W.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct LossBalance {
    /// All semiconductor losses (conduction + switching + recovery) in W.
    pub p_devices: f64,
    /// Inductor core loss in W (0 without an inductor).
    pub p_core: f64,
    /// Inductor winding loss in W (0 without an inductor).
    pub p_winding: f64,
    /// Output capacitor loss ESR·I_rms² in W (0 without an ESR).
    #[serde(default)]
    pub p_capacitor: f64,
    /// Total `p_devices + p_core + p_winding + p_capacitor` in W.
    pub total: f64,
    /// Validity warnings of the models (empty when every model was inside its range).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<LossWarning>,
}

impl LossBalance {
    /// Adds the output capacitor loss `p_capacitor` in W (finite, ≥ 0) to the semiconductor
    /// and inductor losses `parts`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for a negative or non-finite `p_capacitor`,
    /// [`Error::NonFinite`] when the sum overflows.
    pub fn new(parts: LossTotal, p_capacitor: f64) -> Result<Self> {
        if !(p_capacitor.is_finite() && p_capacitor >= 0.0) {
            return Err(Error::InvalidParameter(format!(
                "loss balance: p_capacitor (W) = {p_capacitor} must be finite and ≥ 0"
            )));
        }
        let total = parts.total + p_capacitor;
        if !total.is_finite() {
            return Err(Error::NonFinite("total loss (W)".into()));
        }
        Ok(Self {
            p_devices: parts.p_devices,
            p_core: parts.p_core,
            p_winding: parts.p_winding,
            p_capacitor,
            total,
            warnings: parts.warnings,
        })
    }

    /// Total inductor loss `p_core + p_winding` in W.
    pub fn p_inductor(&self) -> f64 {
        self.p_core + self.p_winding
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loss_balance_adds_the_capacitor() {
        let inductor = InductorLosses {
            p_core: 2.0,
            p_winding: 3.0,
            p_winding_extrapolated: 0.0,
            winding_extrapolated: false,
        };
        let parts = LossTotal::new(10.0, Some(&inductor), Vec::new()).unwrap();
        let b = LossBalance::new(parts.clone(), 1.5).unwrap();
        assert_eq!((b.p_devices, b.p_inductor()), (10.0, 5.0));
        assert_eq!((b.p_capacitor, b.total), (1.5, 16.5));
        for p in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(LossBalance::new(parts.clone(), p).is_err());
        }
    }

    #[test]
    fn saturation_warning_is_strict_and_checks_inputs() {
        assert_eq!(saturation_warning(0.39, 0.39).unwrap(), None);
        assert_eq!(
            saturation_warning(0.4, 0.39).unwrap(),
            Some(LossWarning::FluxDensityAboveSaturation {
                b_max: 0.4,
                b_sat: 0.39
            })
        );
        assert_eq!(saturation_warning(0.0, 0.3).unwrap(), None);
        assert!(saturation_warning(-0.1, 0.3).is_err());
        assert!(saturation_warning(f64::NAN, 0.3).is_err());
        assert!(saturation_warning(0.1, 0.0).is_err());
        assert!(saturation_warning(0.1, f64::INFINITY).is_err());
    }

    #[test]
    fn junction_temperature_warning_is_strict_and_checks_inputs() {
        assert_eq!(junction_temperature_warning(175.0, 175.0).unwrap(), None);
        assert_eq!(junction_temperature_warning(-40.0, 150.0).unwrap(), None);
        assert_eq!(
            junction_temperature_warning(8098.0, 175.0).unwrap(),
            Some(LossWarning::JunctionTemperatureAboveMaximum {
                t_j: 8098.0,
                t_j_max: 175.0
            })
        );
        assert!(junction_temperature_warning(f64::NAN, 150.0).is_err());
        assert!(junction_temperature_warning(100.0, f64::INFINITY).is_err());
        assert!(junction_temperature_warning(100.0, -300.0).is_err());
    }

    #[test]
    fn fit_range_bounds_inclusive() {
        let r = SteinmetzFitRange {
            f_min: Some(25e3),
            f_max: Some(500e3),
            b_peak_max: Some(0.2),
            ..Default::default()
        };
        assert!(r.check(25e3, 0.2, 200.0).unwrap().is_empty());
        let w = r.check(24.9e3, 0.2001, 25.0).unwrap();
        assert_eq!(w.len(), 2);
        assert!(r.check(f64::NAN, 0.1, 25.0).is_err());
        let bad = SteinmetzFitRange {
            f_min: Some(2e3),
            f_max: Some(1e3),
            ..Default::default()
        };
        assert!(bad.validate().is_err());
        let bad = SteinmetzFitRange {
            f_min: Some(0.0),
            ..Default::default()
        };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn dc_bias_threshold_and_saturation() {
        // Threshold |B_dc| > ΔB/2 (strict); ΔB = 0.09 T, so the boundary is 0.045 T.
        assert!(dc_bias_warnings(0.045, 0.09, None).unwrap().is_empty());
        assert_eq!(
            dc_bias_warnings(-0.0451, 0.09, None).unwrap(),
            vec![LossWarning::DcBiasNotModelled {
                b_dc: -0.0451,
                delta_b: 0.09
            }]
        );
        // No AC swing: no core loss, no DC-bias warning.
        assert!(dc_bias_warnings(0.3, 0.0, None).unwrap().is_empty());
        // Saturation: 0.3 + 0.05 = 0.35 T against 0.35 T (not above) and 0.34 T (above).
        assert_eq!(dc_bias_warnings(0.3, 0.1, Some(0.35)).unwrap().len(), 1);
        let w = dc_bias_warnings(0.3, 0.1, Some(0.34)).unwrap();
        assert_eq!(w.len(), 2);
        match w[1] {
            LossWarning::FluxDensityAboveSaturation { b_max, b_sat } => {
                assert!((b_max - 0.35).abs() < 1e-15);
                assert_eq!(b_sat, 0.34);
            }
            other => panic!("{other:?}"),
        }
        assert!(dc_bias_warnings(f64::NAN, 0.1, None).is_err());
        assert!(dc_bias_warnings(0.1, -0.1, None).is_err());
        assert!(dc_bias_warnings(0.1, 0.1, Some(0.0)).is_err());
        assert!(dc_bias_warnings(0.1, 0.1, Some(f64::INFINITY)).is_err());
    }

    #[test]
    fn loss_total_sums_and_rejects_bad_parts() {
        let l = InductorLosses {
            p_core: 0.5,
            p_winding: 0.25,
            ..Default::default()
        };
        let t = LossTotal::new(2.0, Some(&l), vec![]).unwrap();
        assert_eq!((t.total, t.p_inductor()), (2.75, 0.75));
        assert_eq!(LossTotal::new(2.0, None, vec![]).unwrap().total, 2.0);
        assert!(LossTotal::new(f64::NAN, None, vec![]).is_err());
        assert!(LossTotal::new(-1.0, None, vec![]).is_err());
        assert!(LossTotal::new(
            f64::MAX,
            Some(&InductorLosses {
                p_core: f64::MAX,
                ..l
            }),
            vec![]
        )
        .is_err());
    }
}
