//! Inductor losses from a simulated, periodic inductor current (simulation modes 2 and 3).
//!
//! The current of one period is given as a piecewise-linear waveform (the output of the
//! switched-circuit solver). Its Fourier series is computed exactly per linear segment, the
//! winding loss follows from the harmonic superposition of
//! [`super::WindingResistance::loss`], and the core loss is the iGSE
//! ([`super::SteinmetzParams::p_v_piecewise_linear`]) of the flux density
//! `B(t) = L·i(t)/(N·A_e)` (flux linkage λ = L·i = N·A_e·B of a linear inductor). The DC
//! flux `B_dc = L·I_dc/(N·A_e)` is not part of the core loss; [`super::dc_bias_warnings`]
//! reports when it is large.

use serde::{Deserialize, Serialize};

use super::igbt::check_finite;
use super::magnetics::steinmetz_t_factor;
use super::validity::{dc_bias_warnings, LossWarning, SteinmetzFitRange};
use super::{CurrentSpectrum, InductorLosses, InductorParams};
use crate::circuit::ReactiveCurve;
use crate::{Error, Result};

/// Corner points of one period of a piecewise-linear waveform: distinct times `t` in s from
/// t_0 to t_0 + T (the last equals the first plus one period), left and right limits of the
/// value at each time (they differ only at a jump).
struct Corners {
    t: Vec<f64>,
    left: Vec<f64>,
    right: Vec<f64>,
}

impl Corners {
    /// Merges repeated time points (event left/right limits) of `t` (s, non-decreasing, span
    /// > 0) with values `y`.
    fn new(t: &[f64], y: &[f64]) -> Result<Self> {
        if t.len() != y.len() || t.len() < 2 {
            return Err(Error::InvalidParameter(format!(
                "periodic waveform needs t and y of equal length ≥ 2, got {} and {}",
                t.len(),
                y.len()
            )));
        }
        for (&tj, &yj) in t.iter().zip(y) {
            check_finite("waveform time t (s)", tj)?;
            check_finite("waveform value", yj)?;
        }
        if t.windows(2).any(|w| w[1] < w[0]) || t[t.len() - 1] <= t[0] {
            return Err(Error::InvalidParameter(
                "waveform times t (s) must be non-decreasing and span a period > 0".into(),
            ));
        }
        let mut c = Self {
            t: vec![t[0]],
            left: vec![y[0]],
            right: vec![y[0]],
        };
        for (&tj, &yj) in t.iter().zip(y).skip(1) {
            let last = c.t.len() - 1;
            if tj == c.t[last] {
                c.right[last] = yj;
            } else {
                c.t.push(tj);
                c.left.push(yj);
                c.right.push(yj);
            }
        }
        if c.t.len() < 2 {
            return Err(Error::InvalidParameter(
                "waveform needs at least two distinct time points".into(),
            ));
        }
        Ok(c)
    }

    fn period(&self) -> f64 {
        self.t[self.t.len() - 1] - self.t[0]
    }

    /// Number of linear segments M (corner m runs from `t[m]` to `t[m+1]`).
    fn segments(&self) -> usize {
        self.t.len() - 1
    }

    /// Slope of segment m (value unit per s).
    fn slope(&self, m: usize) -> f64 {
        (self.left[m + 1] - self.right[m]) / (self.t[m + 1] - self.t[m])
    }
}

/// Fourier coefficients of one period of a piecewise-linear signal.
pub(crate) struct Fourier {
    /// Period T in s.
    pub(crate) period: f64,
    /// Mean value (unit of the signal).
    pub(crate) mean: f64,
    /// Mean of the square (unit of the signal squared).
    pub(crate) mean_sq: f64,
    /// Real parts of T·c_k, k = 1 … n (unit of the signal times s), phase counted from `t[0]`.
    pub(crate) re: Vec<f64>,
    /// Imaginary parts of T·c_k.
    pub(crate) im: Vec<f64>,
}

/// Mean value, mean square and the coefficients T·c_k, k = 1 … `n_harmonics` (≥ 1), of the
/// signal `y` over one period `t`; formula and errors as in [`periodic_current_spectrum`].
pub(crate) fn fourier(t: &[f64], y: &[f64], n_harmonics: usize) -> Result<Fourier> {
    if n_harmonics == 0 {
        return Err(Error::InvalidParameter("n_harmonics must be ≥ 1".into()));
    }
    let c = Corners::new(t, y)?;
    let period = c.period();
    let m = c.segments();
    let (mut mean, mut ms) = (0.0, 0.0);
    for s in 0..m {
        let (a, b, dt) = (c.right[s], c.left[s + 1], c.t[s + 1] - c.t[s]);
        mean += dt * 0.5 * (a + b);
        ms += dt * (a * a + a * b + b * b) / 3.0;
    }
    let mean = mean / period;
    let mean_sq = ms / period;
    // Accumulate c_k·T·(per corner) with the rotation e^{−jω_k τ} = z^k, τ = t_p − t_0.
    let mut re = vec![0.0; n_harmonics];
    let mut im = vec![0.0; n_harmonics];
    let w1 = 2.0 * std::f64::consts::PI / period;
    for p in 0..m {
        let (y_minus, s_minus) = if p == 0 {
            (c.left[m], c.slope(m - 1))
        } else {
            (c.left[p], c.slope(p - 1))
        };
        let jump = y_minus - c.right[p];
        let kink = s_minus - c.slope(p);
        if jump == 0.0 && kink == 0.0 {
            continue;
        }
        let phase = w1 * (c.t[p] - c.t[0]);
        let (z_im, z_re) = (-phase).sin_cos();
        let (mut zr, mut zi) = (1.0, 0.0);
        for k in 0..n_harmonics {
            // z^(k+1), recomputed exactly every 64 steps to bound the rounding drift.
            if k % 64 == 63 {
                let (si, co) = (-(phase * (k + 1) as f64)).sin_cos();
                (zr, zi) = (co, si);
            } else {
                (zr, zi) = (zr * z_re - zi * z_im, zr * z_im + zi * z_re);
            }
            let w = w1 * (k + 1) as f64;
            // bracket = j·jump/ω + kink/ω²
            let (br, bi) = (kink / (w * w), jump / w);
            re[k] += zr * br - zi * bi;
            im[k] += zr * bi + zi * br;
        }
    }
    Ok(Fourier {
        period,
        mean,
        mean_sq,
        re,
        im,
    })
}

/// Spectrum of one period of a piecewise-linear current: times `t` in s (non-decreasing, a
/// repeated time is a left/right limit pair; the period is `T = t[last] − t[0]` > 0) and
/// currents `i` in A (finite), the waveform repeated with period T. Returns I_dc, the RMS
/// amplitudes of the harmonics k = 1 … `n_harmonics` (≥ 1) at k·f_0, f_0 = 1/T, and the
/// Parseval tail in A².
///
/// Exact per segment: with ω_k = 2πk/T, the antiderivative of `i(t)·e^{−jω t}` on a linear
/// segment with slope s is `e^{−jω t}·(j·i(t)/ω + s/ω²)` (integration by parts), so
///
/// ```text
/// c_k = (1/T) Σ_corners e^{−jω_k t_p} · [ j·(i_p⁻ − i_p⁺)/ω_k + (s_p⁻ − s_p⁺)/ω_k² ]
/// I_k,rms = √2·|c_k|,   I_dc = (1/T)·Σ_seg Δt·(i_a + i_b)/2
/// tail = (1/T)·Σ_seg Δt·(i_a² + i_a·i_b + i_b²)/3 − I_dc² − Σ_k I_k,rms²   (≥ 0)
/// ```
///
/// (i_p⁻, i_p⁺ and s_p⁻, s_p⁺ are the values and slopes left/right of corner p; the end of
/// the period wraps to its start, so a waveform that is not exactly periodic has a jump
/// there). A triangle gives the closed form of
/// [`super::magnetics::triangle_current_spectrum`].
///
/// # Errors
///
/// [`Error::InvalidParameter`] for fewer than 2 points, different lengths, non-finite values,
/// decreasing times, a zero period or `n_harmonics = 0`; [`Error::NonFinite`] on overflow.
pub fn periodic_current_spectrum(
    t: &[f64],
    i: &[f64],
    n_harmonics: usize,
) -> Result<CurrentSpectrum> {
    let Fourier {
        period,
        mean: i_dc,
        mean_sq: ms,
        re,
        im,
    } = fourier(t, i, n_harmonics)?;
    let i_rms: Vec<f64> = re
        .iter()
        .zip(&im)
        .map(|(r, i)| std::f64::consts::SQRT_2 * r.hypot(*i) / period)
        .collect();
    let ac: f64 = i_rms.iter().map(|x| x * x).sum();
    let spectrum = CurrentSpectrum {
        f_0: 1.0 / period,
        i_dc,
        tail_rms_sq: (ms - i_dc * i_dc - ac).max(0.0),
        i_rms,
    };
    if spectrum.i_rms.iter().all(|x| x.is_finite()) && spectrum.tail_rms_sq.is_finite() {
        Ok(spectrum)
    } else {
        Err(Error::NonFinite("periodic current spectrum (A)".into()))
    }
}

/// Inductor losses from a periodic current waveform, with its fundamental frequency and peak
/// flux density. The Steinmetz fit range is checked at the iGSE equivalent frequency of each
/// flux segment ([`SteinmetzFitRange::check_piecewise_linear`]), not at `f_0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InductorWaveformLosses {
    /// Core and winding losses in W.
    pub losses: InductorLosses,
    /// Fundamental frequency f_0 = 1/T of the waveform in Hz.
    pub f_0: f64,
    /// Peak flux density B̂ = (B_max − B_min)/2 in T (AC part; DC bias not modelled).
    pub b_peak: f64,
    /// Largest flux density magnitude max|B(t)| = L·max|i(t)|/(N·A_e) in T over the period
    /// (DC part included), for the saturation check ([`super::saturation_warning`] against
    /// B_sat at the core temperature). Since v2.7.0.
    #[serde(default)]
    pub b_max: f64,
    /// RMS inductor current in A (exact for the piecewise-linear waveform).
    pub i_rms: f64,
    /// Fit-range warnings (only with a fit range), then the DC-bias warning
    /// ([`LossWarning::DcBiasNotModelled`], [`super::dc_bias_warnings`] without `b_sat`);
    /// empty when none applies.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<LossWarning>,
}

/// Flux linkage of an inductor over its current.
#[derive(Clone, Copy)]
enum Linkage<'a> {
    /// ψ = L·i with L in H.
    Linear(f64),
    /// ψ(i) in Wb.
    Curve(&'a ReactiveCurve),
}

impl InductorParams {
    /// Inductor losses in W of one period of a simulated inductor current: times `t` in s and
    /// currents `i` in A as for [`periodic_current_spectrum`], inductance `l` in H (finite,
    /// > 0), winding temperature `t_winding` in °C, `n_harmonics` (≥ 1) listed harmonics.
    ///
    /// - Winding: [`super::WindingResistance::loss`] of [`periodic_current_spectrum`]; the
    ///   Parseval tail above harmonic N is charged at F_R((N+1)·f_0), so with F_R ≡ 1 the loss
    ///   is `I_rms²·R_dc(T)` exactly for every N.
    /// - Core: iGSE ([`super::SteinmetzParams::p_v_piecewise_linear`], Venkatachalam 2002,
    ///   eq. (13)) of `B(t) = L·i(t)/(N·A_e)` (linear inductor, λ = L·i = N·A_e·B) on the
    ///   corner points of the current, times V_e and the temperature factor c_T(t_winding) of
    ///   [`Self::steinmetz_t`] (1 without it). DC bias is not modelled. The inductor
    ///   current is continuous, so the core loss assumes no jumps: at a repeated time point
    ///   only the right limit is used (a jump, or an end value ≠ start value, is closed by a
    ///   linear segment instead of the infinite dB/dt the iGSE would give it).
    /// - Warnings: [`SteinmetzFitRange::check_piecewise_linear`] of the same flux corners
    ///   when `fit` is given: the frequency bounds at the iGSE equivalent frequency
    ///   `|ΔB_k|/(2·ΔB·Δt_k)` of every flux ramp between turning points
    ///   ([`super::piecewise_linear_equivalent_frequencies`]: solver steps and noise do not
    ///   split a ramp, idle intervals do not lengthen it; in DCM the ramps are shorter than
    ///   the period, so their frequencies exceed f_0), B̂ and `t_winding`; then
    ///   [`LossWarning::DcBiasNotModelled`] from [`super::dc_bias_warnings`] with
    ///   `B_dc = L·I_dc/(N·A_e)` (I_dc the mean current of the period) and ΔB = 2·B̂, whether
    ///   or not `fit` is given (no saturation check: the parameters carry no B_sat).
    ///
    /// For a CCM buck the triangular current gives the analytic
    /// [`crate::topology::BuckOperatingPoint::inductor_losses`]; in DCM the zero-current
    /// interval changes both parts.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for invalid parameters, waveform, `l`, `fit` or
    /// temperature; [`Error::NonFinite`] on overflow.
    pub fn losses_from_current_waveform(
        &self,
        l: f64,
        t: &[f64],
        i: &[f64],
        t_winding: f64,
        n_harmonics: usize,
        fit: Option<&SteinmetzFitRange>,
    ) -> Result<InductorWaveformLosses> {
        self.prepare_waveform(Linkage::Linear(l), t, i, n_harmonics)?
            .at(self, t_winding, fit)
    }

    /// [`Self::losses_from_current_waveform`] of a saturating inductor with the flux linkage `flux`
    /// (ψ in Wb over the current in A): the core loss is that of B(t) = ψ(i(t))/(N·A_e), so a current
    /// peak behind the knee does not count as a flux peak. The characteristic must be that of the coil
    /// with the turns N and the area A_e of these parameters.
    ///
    /// # Errors
    ///
    /// As [`Self::losses_from_current_waveform`], and for an invalid characteristic.
    pub fn losses_from_saturating_waveform(
        &self,
        flux: &ReactiveCurve,
        t: &[f64],
        i: &[f64],
        t_winding: f64,
        n_harmonics: usize,
        fit: Option<&SteinmetzFitRange>,
    ) -> Result<InductorWaveformLosses> {
        self.prepare_waveform(Linkage::Curve(flux), t, i, n_harmonics)?
            .at(self, t_winding, fit)
    }

    /// [`Self::losses_from_current_waveform_coupled`] of a saturating inductor with the flux linkage
    /// `flux`, see [`Self::losses_from_saturating_waveform`].
    ///
    /// # Errors
    ///
    /// As [`Self::losses_from_current_waveform_coupled`], and for an invalid characteristic.
    #[allow(clippy::too_many_arguments)]
    pub fn losses_from_saturating_waveform_coupled(
        &self,
        flux: &ReactiveCurve,
        t: &[f64],
        i: &[f64],
        r_th: f64,
        t_ref: f64,
        n_harmonics: usize,
        fit: Option<&SteinmetzFitRange>,
    ) -> Result<InductorWaveformThermalResult> {
        self.coupled_waveform(Linkage::Curve(flux), t, i, [r_th, t_ref], n_harmonics, fit)
    }

    /// [`Self::losses_from_current_waveform`] with the winding temperature from one thermal
    /// resistance `r_th` in K/W (finite, ≥ 0) to a reference node at `t_ref` in °C:
    /// `T_L = T_ref + R_th·(P_core·c_T(T_L) + P_winding(T_L))` (lumped inductor, c_T = 1 without
    /// [`Self::steinmetz_t`]), solved by [`crate::coupling::solve_junction_temperature`] (tolerance
    /// 1e-6 K, at most 500 iterations), like
    /// [`crate::topology::BuckOperatingPoint::inductor_losses_coupled`]. The fit range is
    /// checked at the final winding temperature.
    ///
    /// # Errors
    ///
    /// As [`Self::losses_from_current_waveform`]; [`Error::InvalidParameter`] for an invalid
    /// `r_th` or `t_ref`, [`Error::NoConvergence`] for thermal runaway.
    #[allow(clippy::too_many_arguments)]
    pub fn losses_from_current_waveform_coupled(
        &self,
        l: f64,
        t: &[f64],
        i: &[f64],
        r_th: f64,
        t_ref: f64,
        n_harmonics: usize,
        fit: Option<&SteinmetzFitRange>,
    ) -> Result<InductorWaveformThermalResult> {
        self.coupled_waveform(Linkage::Linear(l), t, i, [r_th, t_ref], n_harmonics, fit)
    }

    fn coupled_waveform(
        &self,
        flux: Linkage,
        t: &[f64],
        i: &[f64],
        [r_th, t_ref]: [f64; 2],
        n_harmonics: usize,
        fit: Option<&SteinmetzFitRange>,
    ) -> Result<InductorWaveformThermalResult> {
        use crate::coupling::{check_thermal_inputs, solve_junction_temperature};
        check_thermal_inputs(r_th, t_ref)?;
        let prep = self.prepare_waveform(flux, t, i, n_harmonics)?;
        prep.at(self, t_ref, None)?;
        let res = solve_junction_temperature(
            |tw| {
                prep.at(self, tw, None)
                    .map(|x| x.losses.total())
                    .unwrap_or(f64::NAN)
            },
            r_th,
            t_ref,
            1e-6,
            500,
        )?;
        Ok(InductorWaveformThermalResult {
            losses: prep.at(self, res.t_j, fit)?,
            t_winding: res.t_j,
            iterations: res.iterations,
        })
    }

    fn prepare_waveform(
        &self,
        flux: Linkage,
        t: &[f64],
        i: &[f64],
        n_harmonics: usize,
    ) -> Result<PreparedWaveform> {
        self.validate()?;
        match flux {
            Linkage::Linear(l) if !(l.is_finite() && l > 0.0) => {
                return Err(Error::InvalidParameter(format!(
                    "inductance l = {l} H must be finite and > 0"
                )))
            }
            Linkage::Linear(_) => {}
            Linkage::Curve(c) => c.validate()?,
        }
        let spectrum = periodic_current_spectrum(t, i, n_harmonics)?;
        let c = Corners::new(t, i)?;
        let period = c.period();
        let area = f64::from(self.turns) * self.a_e;
        let flux_density = |i: f64| match flux {
            Linkage::Linear(l) => l / area * i,
            Linkage::Curve(c) => c.value(i) / area,
        };
        let n = c.segments();
        let b: Vec<f64> = c.right[..n].iter().map(|&x| flux_density(x)).collect();
        let p_core = self
            .core
            .core_loss_piecewise_linear(period, &c.t[..n], &b, self.v_e)?
            .p;
        let t_corners = c.t[..n].to_vec();
        let b_max = b.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let b_min = b.iter().copied().fold(f64::INFINITY, f64::min);
        let b_peak = 0.5 * (b_max - b_min);
        if !b_peak.is_finite() {
            return Err(Error::NonFinite("flux density (T)".into()));
        }
        let b_dc = flux_density(spectrum.i_dc);
        let dc_bias = dc_bias_warnings(b_dc, 2.0 * b_peak, None)?;
        Ok(PreparedWaveform {
            spectrum,
            p_core,
            b_peak,
            b_abs_max: b_max.abs().max(b_min.abs()),
            dc_bias,
            period,
            t_corners,
            b_corners: b,
        })
    }
}

/// `p` in W if finite, else [`Error::NonFinite`].
fn finite_loss(p: f64) -> Result<f64> {
    if p.is_finite() {
        Ok(p)
    } else {
        Err(Error::NonFinite("core loss (W)".into()))
    }
}

/// Temperature-independent part of a waveform loss evaluation.
struct PreparedWaveform {
    spectrum: CurrentSpectrum,
    /// Core loss in W without the temperature factor c_T.
    p_core: f64,
    b_peak: f64,
    /// max|B(t)| over the corners in T.
    b_abs_max: f64,
    /// DC-bias warning of the waveform (empty or one [`LossWarning::DcBiasNotModelled`]).
    dc_bias: Vec<LossWarning>,
    /// Period in s and flux corners (times in s, flux densities in T, closing point dropped)
    /// the core loss was evaluated on.
    period: f64,
    t_corners: Vec<f64>,
    b_corners: Vec<f64>,
}

impl PreparedWaveform {
    fn at(
        &self,
        p: &InductorParams,
        t_winding: f64,
        fit: Option<&SteinmetzFitRange>,
    ) -> Result<InductorWaveformLosses> {
        let w = p.winding.loss(&self.spectrum, t_winding)?;
        let c_t = steinmetz_t_factor(p.steinmetz_t.as_ref(), t_winding)?;
        let f_0 = self.spectrum.f_0;
        let mut warnings = match fit {
            Some(r) => {
                r.check_piecewise_linear(self.period, &self.t_corners, &self.b_corners, t_winding)?
            }
            None => Vec::new(),
        };
        warnings.extend(self.dc_bias.iter().copied());
        Ok(InductorWaveformLosses {
            losses: InductorLosses {
                p_core: finite_loss(self.p_core * c_t)?,
                p_winding: w.p,
                p_winding_extrapolated: w.p_extrapolated,
                winding_extrapolated: w.extrapolated,
            },
            f_0,
            b_peak: self.b_peak,
            b_max: self.b_abs_max,
            i_rms: self.spectrum.i_rms_total(),
            warnings,
        })
    }
}

/// Result of [`InductorParams::losses_from_current_waveform_coupled`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InductorWaveformThermalResult {
    /// Losses in W (and warnings) at the winding temperature `t_winding`.
    pub losses: InductorWaveformLosses,
    /// Inductor (winding) temperature in °C.
    pub t_winding: f64,
    /// Number of fixed-point iterations.
    pub iterations: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn square_wave_with_jumps_closed_form() {
        // ±1 A square wave, duty 0.5: c_k peak 4/(πk) for odd k (Fourier series of a square).
        let t = [0.0, 0.5, 0.5, 1.0];
        let i = [1.0, 1.0, -1.0, -1.0];
        let s = periodic_current_spectrum(&t, &i, 5).unwrap();
        assert!(s.i_dc.abs() < 1e-15);
        for k in [1usize, 3, 5] {
            let want = 4.0 / (PI * k as f64) / std::f64::consts::SQRT_2;
            assert!(((s.i_rms[k - 1] - want) / want).abs() < 1e-12, "{k}");
        }
        assert!(s.i_rms[1] < 1e-14);
        assert!((s.i_rms_total() - 1.0).abs() < 1e-12);
    }

    fn example_inductor() -> InductorParams {
        use crate::losses::{AcResistanceFactor, SteinmetzParams, WindingResistance, COPPER_TC};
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
                ac_factor: AcResistanceFactor::None,
            },
            steinmetz_t: None,
        }
    }

    #[test]
    fn waveform_dc_bias_warning() {
        // L = 11.25 µH, N = 10, A_e = 50 mm²: B = L·i/(N·A_e) = 0.0225 T/A · i.
        // Triangle 18 → 22 A (D = 0.25): I_dc = 20 A, B_dc = 0.45 T, ΔB = 4 A · 0.0225 T/A
        // = 0.09 T; 0.45 T > 0.045 T → one DcBiasNotModelled.
        let ind = example_inductor();
        let l = 11.25e-6;
        let t = [0.0, 1.25e-6, 5e-6];
        let r = ind
            .losses_from_current_waveform(l, &t, &[18.0, 22.0, 18.0], 25.0, 8, None)
            .unwrap();
        let [LossWarning::DcBiasNotModelled { b_dc, delta_b }] = r.warnings[..] else {
            panic!("{:?}", r.warnings)
        };
        // Peak |B| = 0.0225 T/A · 22 A = 0.495 T (= B_dc + ΔB/2 for the symmetric triangle).
        assert!((r.b_max - 0.495).abs() < 1e-12, "{}", r.b_max);
        assert!((b_dc - 0.45).abs() < 1e-12, "{b_dc}");
        assert!((delta_b - 0.09).abs() < 1e-12, "{delta_b}");
        // Zero-mean triangle −2 → 2 A: B_dc = 0 → no warning.
        let r = ind
            .losses_from_current_waveform(l, &t, &[-2.0, 2.0, -2.0], 25.0, 8, None)
            .unwrap();
        assert!(r.warnings.is_empty(), "{:?}", r.warnings);
        // Peak |B| = L·max|i|/(N·A_e) = 0.0225 T/A · 2 A = 0.045 T.
        assert!((r.b_max - 0.045).abs() < 1e-15, "{}", r.b_max);
        // DCM-like waveform 0 → 22 A → 0 → 0: peak 0.0225 T/A · 22 A = 0.495 T, which a
        // mean-plus-half-swing estimate (|B_dc| + ΔB/2 = 0.1375 + 0.2475 T) underestimates.
        let r = ind
            .losses_from_current_waveform(
                l,
                &[0.0, 1.25e-6, 2.5e-6, 5e-6],
                &[0.0, 22.0, 0.0, 0.0],
                25.0,
                8,
                None,
            )
            .unwrap();
        assert!((r.b_max - 0.495).abs() < 1e-12, "{}", r.b_max);
        // InductorParams::dc_flux_density closed form and errors.
        assert!((ind.dc_flux_density(l, -20.0).unwrap() + 0.45).abs() < 1e-12);
        assert!(ind.dc_flux_density(0.0, 1.0).is_err());
        assert!(ind.dc_flux_density(l, f64::NAN).is_err());
    }

    /// A flux triangle of a saturating coil has the core loss of the flux, not that of its current
    /// peak: the same as a linear coil with the same flux linkage in every point.
    #[test]
    fn core_loss_of_a_saturating_coil_follows_the_flux() {
        let ind = example_inductor();
        // Linear 11.25 µH to 20 A (225 µWb), then 1/9 of it: 236.25 µWb at 29 A.
        let flux = ReactiveCurve::symmetric(&[20.0, 38.0], &[225e-6, 247.5e-6]).unwrap();
        let t = [0.0, 1.0e-6, 1.25e-6, 1.5e-6, 5e-6];
        let psi = [180e-6, 225e-6, 236.25e-6, 225e-6, 180e-6];
        let i = [16.0, 20.0, 29.0, 20.0, 16.0];
        let same_flux: Vec<f64> = psi.iter().map(|p| p / 11.25e-6).collect();
        let a = ind
            .losses_from_saturating_waveform(&flux, &t, &i, 25.0, 8, None)
            .unwrap();
        let b = ind
            .losses_from_current_waveform(11.25e-6, &t, &same_flux, 25.0, 8, None)
            .unwrap();
        assert!((a.losses.p_core / b.losses.p_core - 1.0).abs() < 1e-12);
        // B̂ = 236.25 µWb/(10·50 mm²).
        assert!((a.b_max - 0.4725).abs() < 1e-12, "{}", a.b_max);
        assert!(a.losses.p_winding > 1.05 * b.losses.p_winding);
        // With a constant inductance the loss of the peak would be far too high.
        let peak = ind
            .losses_from_current_waveform(11.25e-6, &t, &i, 25.0, 8, None)
            .unwrap();
        assert!(peak.losses.p_core > 3.0 * a.losses.p_core);
        let hot = ind
            .losses_from_saturating_waveform_coupled(&flux, &t, &i, 5.0, 40.0, 8, None)
            .unwrap();
        assert!((hot.t_winding - 40.0 - 5.0 * hot.losses.losses.total()).abs() < 1e-4);
    }

    #[test]
    fn invalid_waveforms() {
        assert!(periodic_current_spectrum(&[0.0], &[1.0], 1).is_err());
        assert!(periodic_current_spectrum(&[0.0, 0.0], &[1.0, 2.0], 1).is_err());
        assert!(periodic_current_spectrum(&[1.0, 0.0], &[1.0, 2.0], 1).is_err());
        assert!(periodic_current_spectrum(&[0.0, 1.0], &[1.0, f64::NAN], 1).is_err());
        assert!(periodic_current_spectrum(&[0.0, 1.0], &[1.0, 1.0], 0).is_err());
    }
}
