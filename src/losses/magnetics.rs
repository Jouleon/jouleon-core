//! Loss models for inductors and transformers: core loss (Steinmetz / iGSE) and winding loss
//! (R_dc with copper temperature coefficient, R_ac(f)/R_dc from a table or from Dowell).
//!
//! # Core loss
//!
//! The original Steinmetz equation gives the time-averaged loss density for a sinusoidal flux
//! density B(t) = B̂·sin(2π·f·t):
//!
//! ```text
//! P_v = k · f^α · B̂^β          (P_v in W/m³, f in Hz, B̂ in T)
//! ```
//!
//! For non-sinusoidal B(t) the improved generalized Steinmetz equation (iGSE) of
//! Venkatachalam, Sullivan, Abdallah and Tacca, "Accurate prediction of ferrite core loss with
//! nonsinusoidal waveforms using only Steinmetz parameters", IEEE COMPEL 2002, eq. (11)–(12):
//!
//! ```text
//! P_v = (1/T) ∫₀ᵀ k_i · |dB/dt|^α · (ΔB)^(β−α) dt
//! k_i = k / ( (2π)^(α−1) · ∫₀^{2π} |cos θ|^α · 2^(β−α) dθ )
//! ```
//!
//! with ΔB the peak-to-peak flux density of the period. For piecewise-linear B(t) the integral
//! is closed form per segment j (duration Δt_j, flux change ΔB_j):
//! `∫ |dB/dt|^α dt = |ΔB_j|^α · Δt_j^(1−α)` (Venkatachalam 2002, eq. (13)).
//! The angular integral is a Beta function (Gradshteyn & Ryzhik 3.621.5 with
//! ∫₀^{2π} = 4·∫₀^{π/2}): `∫₀^{2π} |cos θ|^α dθ = 2·√π · Γ((α+1)/2) / Γ(α/2 + 1)`.
//!
//! Limitations: the whole period is treated as one major loop (no minor-loop splitting,
//! Venkatachalam 2002 sec. IV) and DC bias is not modelled here (use parameters fitted at the
//! operating bias, or the bias factor of the magnetics designer). The temperature dependence
//! is the optional factor [`SteinmetzTemperature`] (`P_v(T) = P_v · c_T(T)`).
//! The core loss is P = P_v · V_e with the effective core volume V_e in m³.
//!
//! # Winding loss
//!
//! `R_dc(T) = R_dc,20 · (1 + α_T · (T − 20 °C))`, with α_T = 0.00393 1/K for annealed copper
//! (IEC 60028:1925, ρ20 = 1/58 Ω·mm²/m). The AC factor F_R(f) = R_ac(f)/R_dc comes either from a
//! table (e.g. a 2D field sweep, interpolated linearly over ln f, clamped with a warning flag
//! like [`super::table`]) or from Dowell's one-dimensional solution for m foil or layer
//! windings (P. L. Dowell, "Effects of eddy currents in transformer windings", Proc. IEE 113(8),
//! 1966, eq. (16)):
//!
//! ```text
//! F_R = φ1(Δ) + (2/3)·(m² − 1)·φ2(Δ)
//! φ1  = Δ · (sinh 2Δ + sin 2Δ) / (cosh 2Δ − cos 2Δ)
//! φ2  = Δ · (sinh Δ − sin Δ) / (cosh Δ + cos Δ)
//! Δ   = √η · h / δ,   δ = √(ρ(T) / (π · f · μ0))
//! ```
//!
//! The winding loss of a periodic current with DC part I_dc and harmonics I_k,rms at k·f_0 is
//! `P_cu = R_dc(T) · (I_dc² + Σ_k I_k,rms² · F_R(k·f_0))` (superposition of the orthogonal
//! harmonics; RMS amplitudes, not peak).

use serde::{Deserialize, Serialize};

use super::igbt::{check_finite, check_non_negative, check_positive, check_t_j};
use crate::{Error, Result};

/// Temperature coefficient of the resistivity of annealed copper at 20 °C in 1/K
/// (IEC 60028:1925; 0.00393 1/K).
pub const COPPER_TC: f64 = 0.00393;

/// Resistivity of annealed copper at 20 °C in Ω·m (IEC 60028:1925: 1/58 Ω·mm²/m).
pub const COPPER_RHO_20: f64 = 1.0 / 58.0e6;

/// Vacuum permeability μ0 in H/m (CODATA 2018: 1.25663706212e-6 H/m).
pub const MU_0: f64 = 1.256_637_062_12e-6;

/// Reference temperature of [`WindingResistance::r_dc_20`] and [`DowellWinding::rho_20`] in °C.
const T_REF_WINDING: f64 = 20.0;

/// Steinmetz parameters of a core material: `P_v = k · f^α · B̂^β` for sinusoidal flux.
///
/// Units: P_v in W/m³ with f in Hz and B̂ (peak flux density) in T. Datasheet fits often use
/// kW/m³, kHz or mT; convert k at the edge (`k_SI = k' · 10³ · (10³)^(−α) · (10⁻³)^(−β)` for a
/// fit in kW/m³, kHz and mT).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SteinmetzParams {
    /// Steinmetz coefficient k in W/m³ (with f in Hz, B̂ in T). Range: finite, > 0.
    pub k: f64,
    /// Frequency exponent α (dimensionless). Range: finite, > 0 (typically 1…2).
    pub alpha: f64,
    /// Flux-density exponent β (dimensionless). Range: finite, > 0 (typically 2…3).
    pub beta: f64,
}

impl SteinmetzParams {
    /// Checks the ranges stated on the fields; [`Error::InvalidParameter`] names the first bad
    /// one.
    pub fn validate(&self) -> Result<()> {
        check_positive("steinmetz k (W/m³)", self.k)?;
        check_positive("steinmetz alpha", self.alpha)?;
        check_positive("steinmetz beta", self.beta)
    }

    /// iGSE coefficient k_i in W/m³ · (s/T)^α · T^(α−β) (Venkatachalam 2002, eq. (12)):
    /// `k_i = k / ((2π)^(α−1) · 2^(β−α) · ∫₀^{2π} |cos θ|^α dθ)`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for invalid parameters, [`Error::NonFinite`] on overflow.
    pub fn k_i(&self) -> Result<f64> {
        self.validate()?;
        let two_pi = 2.0 * std::f64::consts::PI;
        let k_i = self.k
            / (two_pi.powf(self.alpha - 1.0)
                * 2f64.powf(self.beta - self.alpha)
                * cos_abs_pow_integral(self.alpha));
        finite("iGSE k_i", k_i)
    }

    /// Core-loss density in W/m³ for sinusoidal flux density with frequency `f` in Hz (> 0)
    /// and peak `b_peak` in T (≥ 0).
    ///
    /// Evaluated with the iGSE for B(t) = B̂·sin(2πft): dB/dt = 2πf·B̂·cos(2πft), ΔB = 2B̂, so
    /// `P_v = k_i · (2B̂)^(β−α) · (2πf·B̂)^α · (1/2π)·∫₀^{2π}|cos θ|^α dθ`, which reduces to the
    /// original Steinmetz equation `k · f^α · B̂^β` (Venkatachalam 2002, sec. III).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for invalid parameters or inputs, [`Error::NonFinite`] on
    /// overflow.
    pub fn p_v_sine(&self, f: f64, b_peak: f64) -> Result<f64> {
        let k_i = self.k_i()?;
        check_positive("frequency f (Hz)", f)?;
        check_non_negative("peak flux density b_peak (T)", b_peak)?;
        if b_peak == 0.0 {
            return Ok(0.0);
        }
        let two_pi = 2.0 * std::f64::consts::PI;
        let mean_slope_pow =
            (two_pi * f * b_peak).powf(self.alpha) * cos_abs_pow_integral(self.alpha) / two_pi;
        finite(
            "sine core-loss density (W/m³)",
            k_i * (2.0 * b_peak).powf(self.beta - self.alpha) * mean_slope_pow,
        )
    }

    /// Core-loss density in W/m³ with the iGSE for a periodic piecewise-linear flux density.
    ///
    /// The waveform has period `period` in s (> 0) and corner points `(t[j], b[j])` (t in s,
    /// strictly increasing, `t[last] − t[0] < period`; b in T, finite). It is closed by the
    /// segment from the last point back to `(t[0] + period, b[0])`. Per segment the iGSE
    /// integral is `|ΔB_j|^α · Δt_j^(1−α)` (Venkatachalam 2002, eq. (13)), so
    ///
    /// ```text
    /// P_v = k_i · ΔB^(β−α) · (1/T) · Σ_j |ΔB_j|^α · Δt_j^(1−α),   ΔB = max b − min b.
    /// ```
    ///
    /// Example: a triangle with rise time D·T gives `k_i · ΔB^β · f^α · (D^(1−α) + (1−D)^(1−α))`.
    /// A constant flux gives 0.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for invalid parameters, fewer than two points, different
    /// lengths, non-finite values or a time axis that is not strictly increasing within one
    /// period; [`Error::NonFinite`] on overflow.
    pub fn p_v_piecewise_linear(&self, period: f64, t: &[f64], b: &[f64]) -> Result<f64> {
        let k_i = self.k_i()?;
        let (segments, delta_b) = piecewise_linear_segments(period, t, b)?;
        if delta_b == 0.0 {
            return Ok(0.0);
        }
        let mut sum = 0.0;
        for (dt, db) in segments {
            if db != 0.0 {
                sum += db.abs().powf(self.alpha) * dt.powf(1.0 - self.alpha);
            }
        }
        finite(
            "piecewise-linear core-loss density (W/m³)",
            k_i * delta_b.powf(self.beta - self.alpha) * sum / period,
        )
    }

    /// Core-loss density in W/m³ with the iGSE for a triangular flux density of frequency `f`
    /// in Hz (finite, > 0), peak-to-peak swing `delta_b` in T (finite, ≥ 0) and rise fraction
    /// `duty` (dimensionless, 0 < D < 1): B rises by ΔB during D·T and falls back during
    /// (1 − D)·T, T = 1/f (e.g. a buck inductor with D = V_out/V_in).
    ///
    /// It is [`Self::p_v_piecewise_linear`] of the corner points (0, −ΔB/2) and (D·T, +ΔB/2),
    /// i.e. `k_i · ΔB^β · f^α · (D^(1−α) + (1−D)^(1−α))` (Venkatachalam 2002, eq. (13)).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for invalid parameters or inputs, [`Error::NonFinite`] on
    /// overflow.
    pub fn p_v_triangle(&self, f: f64, delta_b: f64, duty: f64) -> Result<f64> {
        check_positive("frequency f (Hz)", f)?;
        check_non_negative("flux swing delta_b (T)", delta_b)?;
        check_duty(duty)?;
        let period = 1.0 / f;
        self.p_v_piecewise_linear(
            period,
            &[0.0, duty * period],
            &[-0.5 * delta_b, 0.5 * delta_b],
        )
    }

    /// Core-loss density in W/m³ with the iGSE for a discontinuous-conduction (DCM) triangle:
    /// B rises by `delta_b` in T (finite, ≥ 0) during `d_rise`·T, falls back during
    /// `d_fall`·T and stays constant for the rest of the period T = 1/f (`f` in Hz, finite and
    /// above 0; `d_rise`, `d_fall` dimensionless, above 0, `d_rise + d_fall ≤ 1`). The idle interval
    /// has dB/dt = 0 and adds no loss (iGSE, Venkatachalam 2002 eq. (11)), so
    ///
    /// ```text
    /// P_v = k_i · ΔB^β · f^α · (D_rise^(1−α) + D_fall^(1−α))
    /// ```
    ///
    /// (eq. (13) per ramp). With `d_rise + d_fall = 1` it is [`Self::p_v_triangle`]. Relaxation
    /// losses after the ramps (i²GSE, Mühlethaler et al., IEEE TPEL 27(2) 2012) are not
    /// modelled.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for invalid parameters or inputs, [`Error::NonFinite`] on
    /// overflow.
    pub fn p_v_triangle_dcm(&self, f: f64, delta_b: f64, d_rise: f64, d_fall: f64) -> Result<f64> {
        check_positive("frequency f (Hz)", f)?;
        check_non_negative("flux swing delta_b (T)", delta_b)?;
        check_dcm_fractions(d_rise, d_fall)?;
        if d_rise + d_fall >= 1.0 {
            return self.p_v_triangle(f, delta_b, d_rise);
        }
        let period = 1.0 / f;
        self.p_v_piecewise_linear(
            period,
            &[0.0, d_rise * period, (d_rise + d_fall) * period],
            &[-0.5 * delta_b, 0.5 * delta_b, -0.5 * delta_b],
        )
    }

    /// Core loss of a sinusoidal flux ([`Self::p_v_sine`]) in a core of effective volume
    /// `v_e` in m³ (finite, ≥ 0): `P = P_v · V_e` in W.
    ///
    /// # Errors
    ///
    /// As [`Self::p_v_sine`], plus [`Error::InvalidParameter`] for an invalid `v_e`.
    pub fn core_loss_sine(&self, f: f64, b_peak: f64, v_e: f64) -> Result<CoreLoss> {
        CoreLoss::new(self.p_v_sine(f, b_peak)?, v_e)
    }

    /// Core loss of a triangular flux ([`Self::p_v_triangle`]) in a core of effective volume
    /// `v_e` in m³ (finite, ≥ 0): `P = P_v · V_e` in W.
    ///
    /// # Errors
    ///
    /// As [`Self::p_v_triangle`], plus [`Error::InvalidParameter`] for an invalid `v_e`.
    pub fn core_loss_triangle(
        &self,
        f: f64,
        delta_b: f64,
        duty: f64,
        v_e: f64,
    ) -> Result<CoreLoss> {
        CoreLoss::new(self.p_v_triangle(f, delta_b, duty)?, v_e)
    }

    /// Core loss of a piecewise-linear flux ([`Self::p_v_piecewise_linear`]) in a core of
    /// effective volume `v_e` in m³ (finite, ≥ 0): `P = P_v · V_e` in W.
    ///
    /// # Errors
    ///
    /// As [`Self::p_v_piecewise_linear`], plus [`Error::InvalidParameter`] for an invalid `v_e`.
    pub fn core_loss_piecewise_linear(
        &self,
        period: f64,
        t: &[f64],
        b: &[f64],
        v_e: f64,
    ) -> Result<CoreLoss> {
        CoreLoss::new(self.p_v_piecewise_linear(period, t, b)?, v_e)
    }

    /// Core loss in W of one closed period of a piecewise-linear flux given with its closing
    /// point: corner times `t` in s (strictly increasing, at least 3 points) and flux densities
    /// `b` in T with `b[last] = b[0]`; the period is `t[last] − t[0]`. The closing point is
    /// dropped and the rest evaluated by [`Self::core_loss_piecewise_linear`] with effective
    /// volume `v_e` in m³ (finite, ≥ 0).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for different lengths, fewer than 3 points or an open
    /// period (`b[last] ≠ b[0]`); otherwise as [`Self::core_loss_piecewise_linear`].
    pub fn core_loss_closed_period(&self, t: &[f64], b: &[f64], v_e: f64) -> Result<CoreLoss> {
        let n = check_closed_period(t, b)?;
        self.core_loss_piecewise_linear(t[n] - t[0], &t[..n], &b[..n], v_e)
    }
}

/// Linear segments `(Δt_j, ΔB_j)` (s, T) of a periodic piecewise-linear flux density and its
/// peak-to-peak swing `ΔB = max b − min b` in T, with the input rules of
/// [`SteinmetzParams::p_v_piecewise_linear`]: `period` in s (> 0), corner points `(t[j], b[j])`
/// (t in s strictly increasing and spanning less than one period, b in T finite, equal
/// lengths ≥ 2), closed by the segment from the last point back to `(t[0] + period, b[0])`.
fn piecewise_linear_segments(period: f64, t: &[f64], b: &[f64]) -> Result<(Vec<(f64, f64)>, f64)> {
    check_positive("period (s)", period)?;
    if t.len() != b.len() || t.len() < 2 {
        return Err(Error::InvalidParameter(format!(
            "piecewise-linear flux needs t and b of equal length ≥ 2, got {} and {}",
            t.len(),
            b.len()
        )));
    }
    for (&tj, &bj) in t.iter().zip(b) {
        check_finite("time point t (s)", tj)?;
        check_finite("flux density b (T)", bj)?;
    }
    if t.windows(2).any(|w| w[1] <= w[0]) || t[t.len() - 1] - t[0] >= period {
        return Err(Error::InvalidParameter(
            "time points t (s) must be strictly increasing and span less than one period".into(),
        ));
    }
    let b_max = b.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let b_min = b.iter().copied().fold(f64::INFINITY, f64::min);
    let n = t.len();
    let segments = (0..n)
        .map(|j| {
            if j + 1 < n {
                (t[j + 1] - t[j], b[j + 1] - b[j])
            } else {
                (t[0] + period - t[n - 1], b[0] - b[n - 1])
            }
        })
        .collect();
    Ok((segments, b_max - b_min))
}

/// Smallest flux reversal that starts a new ramp in [`piecewise_linear_equivalent_frequencies`],
/// as a fraction of the period's swing ΔB (dimensionless). Smaller reversals (solver noise,
/// e.g. |i| ~ 1e-6·Î in a DCM idle interval) stay inside the ramp they occur in; their iGSE loss
/// is below ~(1e-3)^α of the ramp's.
pub const RAMP_REVERSAL_FRACTION: f64 = 1e-3;

/// Segments of a ramp slower than this fraction of the ramp's flux-weighted mean slope
/// (dimensionless) do not count towards the ramp duration in
/// [`piecewise_linear_equivalent_frequencies`]: they are idle intervals (DCM zero current, a
/// flat top), whose iGSE loss share is below ~(1e-2)^α.
pub const RAMP_IDLE_SLOPE_FRACTION: f64 = 1e-2;

/// iGSE equivalent frequency in Hz of every flux ramp of a periodic piecewise-linear flux
/// density (inputs as [`SteinmetzParams::p_v_piecewise_linear`]: `period` in s, corner times
/// `t` in s, flux densities `b` in T), in the time order of the ramps' starts.
///
/// A ramp k is a monotonic run of B(t) from one turning point to the next (rise or fall);
/// reversals smaller than [`RAMP_REVERSAL_FRACTION`]·ΔB are not turning points, so sampled or
/// noisy waveforms are not split into spurious ramps. With the ramp's flux change ΔB_k in T,
/// its duration Δt_k in s (the sum of its segments, without the idle ones slower than
/// [`RAMP_IDLE_SLOPE_FRACTION`] of its flux-weighted mean slope Σ|ΔB_j|·|ΔB_j/Δt_j| / Σ|ΔB_j|)
/// and the swing ΔB of the period:
///
/// ```text
/// f_eq,k = |ΔB_k| / (2 · ΔB · Δt_k)          (Hz)
/// ```
///
/// A linear ramp spanning the full swing has `f_eq = 1/(2·Δt)`: it is half a period of the
/// symmetric triangle of frequency f_eq, and its iGSE integrand `k_i·|dB/dt|^α·ΔB^(β−α)`
/// (Venkatachalam 2002, eq. (11)) equals that triangle's, slope `2·f_eq·ΔB` (composite
/// waveform hypothesis, C. R. Sullivan, J. H. Harris, E. Herbert, "Core loss predictions for
/// general PWM waveforms from a simplified set of measured data", IEEE APEC 2010;
/// J. Mühlethaler et al., "Improved core-loss calculation for magnetic components employed in
/// power electronic systems", IEEE Trans. Power Electron. 27(2), 2012). A triangle of
/// frequency f with rise fraction D thus has f/(2D) and f/(2(1 − D)).
///
/// Why ramps and not segments: the Steinmetz fit range is measured with sines. A sine of
/// frequency f has two ramps of duration T/2 and so f_eq ≈ f (exact for coarse sampling; up to
/// +0.5 % for very fine sampling, where the idle rule drops the flat tips near the peaks),
/// whereas its single segments span 0 … (π/2)·f (flat near the peaks, steep at the zero
/// crossings) and would warn although the sine is inside the range. Segments of a DCM idle
/// interval carry no flux change and no loss; they are excluded from the duration, so the
/// ramps keep their own frequency. Limitation: a ramp whose slope changes is checked at its
/// mean slope; the iGSE loss of its steep part (∝ slope^α) is not checked separately.
///
/// These are the frequencies to compare with the frequency range of a Steinmetz fit
/// ([`super::SteinmetzFitRange::check_piecewise_linear`]). A constant flux (ΔB = 0) gives an
/// empty list.
///
/// # Errors
///
/// As [`SteinmetzParams::p_v_piecewise_linear`] for the waveform; [`Error::NonFinite`] when a
/// frequency overflows (ramp too short).
pub fn piecewise_linear_equivalent_frequencies(
    period: f64,
    t: &[f64],
    b: &[f64],
) -> Result<Vec<f64>> {
    let (segments, delta_b) = piecewise_linear_segments(period, t, b)?;
    if delta_b == 0.0 {
        return Ok(Vec::new());
    }
    let n = b.len();
    let h = RAMP_REVERSAL_FRACTION * delta_b;
    // Turning points by a zigzag with hysteresis h, starting at the (first) global maximum.
    let m = (0..n).fold(0, |a, i| if b[i] > b[a] { i } else { a });
    let mut turns = vec![m];
    let (mut rising, mut extreme, mut at) = (false, b[m], m);
    for k in 1..=n {
        let i = (m + k) % n;
        let v = b[i];
        if (rising && v > extreme) || (!rising && v < extreme) {
            (extreme, at) = (v, i);
        } else if (v - extreme).abs() > h {
            turns.push(at);
            (rising, extreme, at) = (!rising, v, i);
        }
    }
    // The walk ends at the global maximum after a rise: `turns` holds m, then alternately a
    // minimum and a maximum; the last ramp closes back to m.
    let mut ramps: Vec<(usize, f64)> = Vec::with_capacity(turns.len());
    for r in 0..turns.len() {
        let (start, end) = (turns[r], turns[(r + 1) % turns.len()]);
        let seg: Vec<(f64, f64)> = std::iter::successors(Some(start), |&j| {
            let next = (j + 1) % n;
            (next != end).then_some(next)
        })
        .map(|j| segments[j])
        .collect();
        let flux: f64 = seg.iter().map(|&(_, db)| db.abs()).sum();
        if flux == 0.0 {
            continue;
        }
        let mean_slope = seg.iter().map(|&(dt, db)| db * db / dt).sum::<f64>() / flux;
        let dt_k: f64 = seg
            .iter()
            .filter(|&&(dt, db)| db.abs() / dt >= RAMP_IDLE_SLOPE_FRACTION * mean_slope)
            .map(|&(dt, _)| dt)
            .sum();
        let f_eq = finite(
            "ramp equivalent frequency f_eq (Hz)",
            (b[end] - b[start]).abs() / (2.0 * delta_b * dt_k),
        )?;
        ramps.push((start, f_eq));
    }
    ramps.sort_by_key(|&(start, _)| start);
    Ok(ramps.into_iter().map(|(_, f)| f).collect())
}

/// As [`piecewise_linear_equivalent_frequencies`] for one closed period given with its closing
/// point, like [`SteinmetzParams::core_loss_closed_period`]: corner times `t` in s (strictly
/// increasing, at least 3 points) and flux densities `b` in T with `b[last] = b[0]`; the period
/// is `t[last] − t[0]`. Returns the segment equivalent frequencies in Hz.
///
/// # Errors
///
/// [`Error::InvalidParameter`] for different lengths, fewer than 3 points or an open period;
/// otherwise as [`piecewise_linear_equivalent_frequencies`].
pub fn closed_period_equivalent_frequencies(t: &[f64], b: &[f64]) -> Result<Vec<f64>> {
    let n = check_closed_period(t, b)?;
    piecewise_linear_equivalent_frequencies(t[n] - t[0], &t[..n], &b[..n])
}

/// Checks a closed piecewise-linear period (equal lengths ≥ 3, `b[last] = b[0]`) and returns
/// the index of the closing point.
pub(super) fn check_closed_period(t: &[f64], b: &[f64]) -> Result<usize> {
    if t.len() != b.len() || t.len() < 3 {
        return Err(Error::InvalidParameter(format!(
            "closed piecewise-linear flux needs t and b of equal length ≥ 3, got {} and {}",
            t.len(),
            b.len()
        )));
    }
    let n = t.len() - 1;
    if b[n] != b[0] {
        return Err(Error::InvalidParameter(format!(
            "piecewise-linear flux period must be closed: b[last] = {} T ≠ b[0] = {} T",
            b[n], b[0]
        )));
    }
    Ok(n)
}

/// iGSE equivalent frequencies `[f_rise, f_fall]` in Hz of a triangular flux density of
/// frequency `f` in Hz (finite, > 0) with rise fraction `duty` (dimensionless, 0 < D < 1), as
/// in [`SteinmetzParams::p_v_triangle`]: both segments span the full swing, so
/// ([`piecewise_linear_equivalent_frequencies`], Sullivan 2010, Mühlethaler 2012)
///
/// ```text
/// f_rise = 1/(2·D·T) = f/(2D),   f_fall = 1/(2·(1 − D)·T) = f/(2(1 − D)),   T = 1/f.
/// ```
///
/// A symmetric triangle (D = 0.5) gives f for both.
///
/// # Errors
///
/// [`Error::InvalidParameter`] for an invalid `f` or `duty`, [`Error::NonFinite`] on overflow.
pub fn triangle_equivalent_frequencies(f: f64, duty: f64) -> Result<[f64; 2]> {
    check_positive("frequency f (Hz)", f)?;
    check_duty(duty)?;
    Ok([
        finite("rise equivalent frequency (Hz)", f / (2.0 * duty))?,
        finite("fall equivalent frequency (Hz)", f / (2.0 * (1.0 - duty)))?,
    ])
}

/// Core loss of a magnetic core: density and total.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct CoreLoss {
    /// Time-averaged core-loss density P_v in W/m³.
    pub p_v: f64,
    /// Core loss `P = P_v · V_e` in W (V_e: effective core volume in m³, IEC 60205).
    pub p: f64,
}

impl CoreLoss {
    /// `P = P_v · V_e` from the density `p_v` in W/m³ and the effective volume `v_e` in m³
    /// (finite, ≥ 0); the effective volume is defined so that this product is the core loss
    /// (IEC 60205:2016, sec. 3).
    fn new(p_v: f64, v_e: f64) -> Result<Self> {
        check_non_negative("core volume v_e (m³)", v_e)?;
        Ok(Self {
            p_v,
            p: finite("core loss (W)", p_v * v_e)?,
        })
    }
}

/// Checks a rise fraction (duty cycle) D: finite and 0 < D < 1.
fn check_duty(duty: f64) -> Result<()> {
    if duty > 0.0 && duty < 1.0 {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "duty D must be in (0, 1), got {duty}"
        )))
    }
}

/// Checks the ramp fractions of a DCM triangle: both finite and > 0, sum ≤ 1 (+1e-12).
pub(crate) fn check_dcm_fractions(d_rise: f64, d_fall: f64) -> Result<()> {
    if d_rise.is_finite()
        && d_fall.is_finite()
        && d_rise > 0.0
        && d_fall > 0.0
        && d_rise + d_fall <= 1.0 + 1e-12
    {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "DCM ramp fractions need d_rise > 0, d_fall > 0 and d_rise + d_fall ≤ 1, got \
             {d_rise} and {d_fall}"
        )))
    }
}

/// iGSE equivalent frequencies in Hz of the two ramps of a DCM triangle
/// ([`SteinmetzParams::p_v_triangle_dcm`]): `f/(2·D_rise)` and `f/(2·D_fall)` (each ramp spans
/// the full swing; Sullivan 2010, Mühlethaler 2012), `f` in Hz.
///
/// # Errors
///
/// [`Error::InvalidParameter`] for an invalid `f` or ramp fractions, [`Error::NonFinite`] on
/// overflow.
pub fn triangle_dcm_equivalent_frequencies(f: f64, d_rise: f64, d_fall: f64) -> Result<[f64; 2]> {
    check_positive("frequency f (Hz)", f)?;
    check_dcm_fractions(d_rise, d_fall)?;
    Ok([
        finite("rise equivalent frequency (Hz)", f / (2.0 * d_rise))?,
        finite("fall equivalent frequency (Hz)", f / (2.0 * d_fall))?,
    ])
}

/// Temperature dependence of the core-loss density, `P_v(T) = P_v,fit · c_T(T)` with the
/// polynomial of the Ferroxcube / TDK loss fits
///
/// ```text
/// c_T(T) = ct0 − ct1·T + ct2·T²        (T in °C, dimensionless)
/// ```
///
/// (Ferroxcube, "Soft Ferrites and Accessories" data handbook, loss formula
/// `P_v = C_m·f^x·B̂^y·(ct0 − ct1·T + ct2·T²)`; the coefficients are normalised so that
/// c_T = 1 at the temperature the Steinmetz `k` was fitted at). Ferrites have a loss minimum
/// near their design temperature (typically 80…100 °C), which the parabola describes; powder
/// cores have a weak dependence (ct1 = ct2 = 0, ct0 = 1).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SteinmetzTemperature {
    /// Constant term ct0 (dimensionless). Range: finite.
    pub ct0: f64,
    /// Linear coefficient ct1 in 1/°C (subtracted). Range: finite.
    pub ct1: f64,
    /// Quadratic coefficient ct2 in 1/°C². Range: finite.
    pub ct2: f64,
}

impl SteinmetzTemperature {
    /// Checks that the coefficients are finite.
    pub fn validate(&self) -> Result<()> {
        check_finite("steinmetz ct0", self.ct0)?;
        check_finite("steinmetz ct1 (1/°C)", self.ct1)?;
        check_finite("steinmetz ct2 (1/°C²)", self.ct2)
    }

    /// `c_T(t)` at the core temperature `t` in °C (finite, > −273.15).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for invalid coefficients or temperature, or `c_T ≤ 0` (the
    /// parabola is used outside the range it was fitted to).
    pub fn factor(&self, t: f64) -> Result<f64> {
        self.validate()?;
        check_t_j(t)?;
        let c = self.ct0 - self.ct1 * t + self.ct2 * t * t;
        if c.is_finite() && c > 0.0 {
            Ok(c)
        } else {
            Err(Error::InvalidParameter(format!(
                "core-loss temperature factor c_T({t} °C) = {c} must be > 0: the \
                 ct0/ct1/ct2 fit is used far outside its temperature range"
            )))
        }
    }
}

/// `c_T(t)` of an optional [`SteinmetzTemperature`] (1 without one).
pub(crate) fn steinmetz_t_factor(st: Option<&SteinmetzTemperature>, t: f64) -> Result<f64> {
    match st {
        Some(st) => st.factor(t),
        None => Ok(1.0),
    }
}

/// `∫₀^{2π} |cos θ|^α dθ = 2·√π·Γ((α+1)/2)/Γ(α/2 + 1)` for α > 0 (Gradshteyn & Ryzhik 3.621.5).
fn cos_abs_pow_integral(alpha: f64) -> f64 {
    2.0 * std::f64::consts::PI.sqrt() * gamma((alpha + 1.0) / 2.0) / gamma(alpha / 2.0 + 1.0)
}

/// Γ(x) for x ≥ 0.5 by the Lanczos approximation with g = 7, n = 9 (C. Lanczos, SIAM J. Numer.
/// Anal. B 1, 1964; coefficients as in P. Godfrey's table), relative error about 1e-15.
fn gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const P: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let x = x - 1.0;
    let mut a = P[0];
    for (i, &p) in P.iter().enumerate().skip(1) {
        a += p / (x + i as f64);
    }
    let t = x + G + 0.5;
    (2.0 * std::f64::consts::PI).sqrt() * t.powf(x + 0.5) * (-t).exp() * a
}

fn finite(name: &str, x: f64) -> Result<f64> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(Error::NonFinite(name.into()))
    }
}

/// AC resistance factor table F_R(f) = R_ac(f)/R_dc, e.g. from a 2D field sweep.
///
/// Interpolated linearly in F_R over ln f between grid points (grid points are reproduced
/// exactly). Outside `[frequencies[0], frequencies[last]]` the boundary value is used and the
/// lookup is flagged as extrapolated; above the last frequency F_R keeps rising in reality, so
/// the clamped loss is a lower bound. The table is taken as independent of temperature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcFactorTable {
    /// Frequencies in Hz. Strictly increasing, at least one point, finite, > 0.
    pub frequencies: Vec<f64>,
    /// F_R = R_ac/R_dc (dimensionless) at each frequency. Same length, finite, > 0, and
    /// non-decreasing (physically ≥ 1).
    pub factors: Vec<f64>,
}

impl AcFactorTable {
    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        let (f, r) = (&self.frequencies, &self.factors);
        if f.is_empty() || f.len() != r.len() {
            return Err(Error::InvalidParameter(format!(
                "F_R table needs equal, non-zero lengths, got {} frequencies and {} factors",
                f.len(),
                r.len()
            )));
        }
        for (&fi, &ri) in f.iter().zip(r) {
            check_positive("F_R table frequency (Hz)", fi)?;
            check_positive("F_R table factor", ri)?;
        }
        if f.windows(2).any(|w| w[1] <= w[0]) {
            return Err(Error::InvalidParameter(
                "F_R table frequencies (Hz) must be strictly increasing".into(),
            ));
        }
        if r.windows(2).any(|w| w[1] < w[0]) {
            return Err(Error::InvalidParameter(
                "F_R table factors must be non-decreasing with frequency".into(),
            ));
        }
        Ok(())
    }

    /// F_R at frequency `f` in Hz (> 0) and whether `f` was outside the table (clamped).
    /// The table must be valid ([`Self::validate`]).
    fn lookup(&self, f: f64) -> (f64, bool) {
        let (fs, rs) = (&self.frequencies, &self.factors);
        let n = fs.len();
        if f <= fs[0] {
            return (rs[0], f < fs[0]);
        }
        if f >= fs[n - 1] {
            return (rs[n - 1], f > fs[n - 1]);
        }
        let k = fs.partition_point(|&x| x <= f) - 1;
        let w = (f.ln() - fs[k].ln()) / (fs[k + 1].ln() - fs[k].ln());
        (rs[k] * (1.0 - w) + rs[k + 1] * w, false)
    }
}

/// Dowell's 1D model of a winding of `layers` foil (or equivalent-foil) layers.
///
/// Reference: Dowell 1966, eq. (16); see the module documentation for φ1, φ2 and Δ.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DowellWinding {
    /// Number of layers m in one winding section (from zero MMF to peak MMF). Range: ≥ 1.
    pub layers: u32,
    /// Conductor (foil) thickness h in m. Range: finite, > 0.
    pub thickness: f64,
    /// Porosity (layer copper factor) η, dimensionless: conductor width per layer over window
    /// height; Δ = √η·h/δ. Range: (0, 1], 1 for a foil that fills the window height.
    pub porosity: f64,
    /// Conductor resistivity at 20 °C in Ω·m (copper: [`COPPER_RHO_20`]). Range: finite, > 0.
    pub rho_20: f64,
}

impl DowellWinding {
    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        if self.layers == 0 {
            return Err(Error::InvalidParameter("Dowell layers must be ≥ 1".into()));
        }
        check_positive("Dowell thickness (m)", self.thickness)?;
        check_positive("Dowell rho_20 (Ω·m)", self.rho_20)?;
        if !(self.porosity > 0.0 && self.porosity <= 1.0) {
            return Err(Error::InvalidParameter(format!(
                "Dowell porosity must be in (0, 1], got {}",
                self.porosity
            )));
        }
        Ok(())
    }

    /// Normalised thickness Δ = √η · h / δ (dimensionless) at frequency `f` in Hz with the
    /// resistivity `rho` in Ω·m, skin depth δ = √(ρ/(π·f·μ0)) in m (non-magnetic conductor).
    pub fn delta(&self, f: f64, rho: f64) -> f64 {
        let delta_skin = (rho / (std::f64::consts::PI * f * MU_0)).sqrt();
        self.porosity.sqrt() * self.thickness / delta_skin
    }
}

/// Dowell's AC resistance factor F_R = φ1(Δ) + (2/3)·(m² − 1)·φ2(Δ) (dimensionless) for `m`
/// layers and normalised conductor thickness `delta` = h/δ (Dowell 1966, eq. (16)).
///
/// Evaluated without cancellation: `cosh 2Δ − cos 2Δ = 2·(sinh²Δ + sin²Δ)`, and for Δ < 1 the
/// numerator of φ2 by its series `sinh Δ − sin Δ = 2·Σ_{n≥0} Δ^(4n+3)/(4n+3)!`. For Δ > 40 the
/// hyperbolic ratios equal 1 to machine precision (φ1 = φ2 = Δ): the ratio of φ2 differs from 1
/// by about 2·√2·e^(−Δ) (1e-17 at Δ = 40, but 6e-9 at Δ = 20), the ratio of φ1 by about
/// 2·e^(−2Δ). F_R → 1 for Δ → 0.
///
/// # Errors
///
/// [`Error::InvalidParameter`] for `m = 0` or Δ not finite and ≥ 0.
pub fn dowell_factor(m: u32, delta: f64) -> Result<f64> {
    if m == 0 {
        return Err(Error::InvalidParameter(
            "Dowell layers m must be ≥ 1".into(),
        ));
    }
    dowell_factor_real(f64::from(m), delta)
}

/// [`dowell_factor`] for a real number of layers `m` (dimensionless, finite, ≥ 1):
/// F_R = φ1(Δ) + (2/3)·(m² − 1)·φ2(Δ). Dowell's derivation (1966, eq. (16)) only uses m through
/// the MMF ratio of the layer boundaries, so the formula holds for a real m; it is needed for
/// the equivalent layer count of litz wire, m = layers·√n_s (Bartoli et al., IEEE PESC 1996),
/// which is in general not an integer. Equals [`dowell_factor`] for integer m.
///
/// # Errors
///
/// [`Error::InvalidParameter`] for `m` not finite and ≥ 1 or Δ not finite and ≥ 0.
pub fn dowell_factor_real(m: f64, delta: f64) -> Result<f64> {
    if !(m.is_finite() && m >= 1.0) {
        return Err(Error::InvalidParameter(format!(
            "Dowell layers m must be finite and ≥ 1, got {m}"
        )));
    }
    check_non_negative("Dowell Δ", delta)?;
    let (phi1, phi2) = dowell_phi(delta);
    finite("Dowell F_R", phi1 + 2.0 / 3.0 * (m * m - 1.0) * phi2)
}

/// Dowell's loss factor of one layer with the magnetomotive forces `f_a` and `f_b` (ampere
/// turns, real, same unit; in phase) on its inner and outer face at the normalised thickness
/// `delta` = Δ (finite, ≥ 0):
///
/// ```text
/// P_layer / (R_dc,layer · I_layer²) = φ1(Δ) + 2·F_a·F_b/(F_b − F_a)² · φ2(Δ)
/// ```
///
/// with I_layer·N_layer = F_b − F_a. This is the layer form of Dowell 1966 (eq. (13)–(16))
/// written for arbitrary boundary MMFs (Vandelac & Ziogas, "A novel approach for minimizing
/// high-frequency transformer copper losses", IEEE TPEL 3(3), 1988; Ferreira, IEEE TPEL 9(1),
/// 1994): with the MMF ratio m = F_b/(F_b − F_a) it is φ1 + 2m(m − 1)·φ2, whose mean over the
/// layers p = 1…M of a non-interleaved winding is Dowell's φ1 + (2/3)(M² − 1)·φ2
/// ([`dowell_factor`]). A layer at a zero crossing of an interleaved build has m = ½ and
/// φ1 − φ2/2.
///
/// A layer without current (`f_a = f_b`) has no such factor; its proximity loss in the field
/// of the other layers is [`dowell_layer_loss`].
///
/// # Errors
///
/// [`Error::InvalidParameter`] for non-finite MMFs, `f_a = f_b` (no layer current; use
/// [`dowell_layer_loss`]) or an invalid Δ.
pub fn dowell_layer_factor(f_a: f64, f_b: f64, delta: f64) -> Result<f64> {
    check_finite("layer MMF f_a (A)", f_a)?;
    check_finite("layer MMF f_b (A)", f_b)?;
    if f_a == f_b {
        return Err(Error::InvalidParameter(
            "layer without current (f_a = f_b): use dowell_layer_loss".into(),
        ));
    }
    let df = f_b - f_a;
    Ok(dowell_layer_loss(f_a, f_b, delta)? / (df * df))
}

/// `[(F_b − F_a)²·φ1(Δ) + 2·F_a·F_b·φ2(Δ)]` in A²: the loss of one layer in W per
/// `R_dc,layer / N_layer²` (Ω) for the boundary MMFs `f_a`, `f_b` in A (ampere turns, real,
/// in phase) at Δ = `delta` (finite, ≥ 0). See [`dowell_layer_factor`]; also valid for a layer
/// without current (`f_a = f_b`), whose loss `2·F²·φ2` is the proximity loss in the field of
/// the other layers.
///
/// # Errors
///
/// [`Error::InvalidParameter`] for non-finite MMFs or an invalid Δ, [`Error::NonFinite`] on
/// overflow.
pub fn dowell_layer_loss(f_a: f64, f_b: f64, delta: f64) -> Result<f64> {
    check_finite("layer MMF f_a (A)", f_a)?;
    check_finite("layer MMF f_b (A)", f_b)?;
    check_non_negative("Dowell Δ", delta)?;
    let (phi1, phi2) = dowell_phi(delta);
    let df = f_b - f_a;
    finite("Dowell layer loss", df * df * phi1 + 2.0 * f_a * f_b * phi2)
}

/// (φ1(Δ), φ2(Δ)) of Dowell 1966 for Δ ≥ 0.
fn dowell_phi(d: f64) -> (f64, f64) {
    if d == 0.0 {
        return (1.0, 0.0);
    }
    if d > 40.0 {
        return (d, d);
    }
    let (sh, s) = (d.sinh(), d.sin());
    let phi1 = d * ((2.0 * d).sinh() + (2.0 * d).sin()) / (2.0 * (sh * sh + s * s));
    let num2 = if d < 1.0 {
        // 2·(x³/3! + x⁷/7! + x¹¹/11! + …); the terms fall by more than 1/(4n+4)⁴·… per step.
        let x4 = d.powi(4);
        let mut term = d.powi(3) / 6.0;
        let mut sum: f64 = 0.0;
        let mut n = 3.0;
        while term > 1e-18 * sum.max(f64::MIN_POSITIVE) && n < 60.0 {
            sum += term;
            term *= x4 / ((n + 1.0) * (n + 2.0) * (n + 3.0) * (n + 4.0));
            n += 4.0;
        }
        2.0 * sum
    } else {
        sh - s
    };
    let phi2 = d * num2 / (d.cosh() + d.cos());
    (phi1, phi2)
}

/// Frequency dependence of the winding resistance, F_R(f) = R_ac(f)/R_dc.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AcResistanceFactor {
    /// No skin or proximity effect: F_R ≡ 1.
    None,
    /// Tabulated F_R(f), e.g. from a field-solver sweep ([`AcFactorTable`]).
    Table(AcFactorTable),
    /// Dowell's analytic factor for foil or layer windings ([`DowellWinding`]); temperature
    /// dependent through the skin depth.
    Dowell(DowellWinding),
    /// Dowell's factor with a real number of layers `layers` (dimensionless, finite, ≥ 1;
    /// [`dowell_factor_real`]), which replaces `winding.layers`; e.g. the equivalent layer
    /// count layers·√n_s of a litz winding (Bartoli et al. 1996).
    DowellEffective {
        /// Equivalent foil of the winding (thickness, porosity, ρ20; its `layers` is not used
        /// for F_R).
        winding: DowellWinding,
        /// Number of layers m (dimensionless, finite, ≥ 1).
        layers: f64,
    },
}

/// Winding resistance R(f, T) = R_dc,20 · (1 + α_T·(T − 20 °C)) · F_R(f).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WindingResistance {
    /// DC resistance at 20 °C in Ω. Range: finite, ≥ 0.
    pub r_dc_20: f64,
    /// Linear temperature coefficient of the resistivity at 20 °C in 1/K (copper:
    /// [`COPPER_TC`] = 0.00393 1/K). Range: finite.
    pub alpha_t: f64,
    /// AC resistance factor F_R(f).
    pub ac_factor: AcResistanceFactor,
}

/// Result of a winding-loss calculation.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct WindingLoss {
    /// Winding loss in W.
    pub p: f64,
    /// Part of `p` in W that was evaluated with a clamped (extrapolated) F_R table value; a
    /// lower bound for frequencies above the table. 0 when nothing was clamped.
    pub p_extrapolated: f64,
    /// `true` when any harmonic with non-zero current needed F_R outside the table range;
    /// callers should show it as a warning (weighted by `p_extrapolated / p`).
    pub extrapolated: bool,
}

/// Periodic current as DC part plus harmonics of a fundamental frequency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurrentSpectrum {
    /// Fundamental frequency f_0 in Hz. Range: finite, > 0.
    pub f_0: f64,
    /// DC component (mean) in A. Range: finite.
    pub i_dc: f64,
    /// RMS value of harmonic k at k·f_0 in A, for k = 1, 2, … (index + 1). Range: finite, ≥ 0.
    pub i_rms: Vec<f64>,
    /// Mean square in A² of all harmonics above the last listed one (k > N = `i_rms.len()`), if
    /// known; charged at F_R((N+1)·f_0), a lower bound for a non-decreasing F_R. 0 when unknown
    /// or none. Range: finite, ≥ 0.
    pub tail_rms_sq: f64,
}

impl CurrentSpectrum {
    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        check_positive("spectrum f_0 (Hz)", self.f_0)?;
        check_finite("spectrum i_dc (A)", self.i_dc)?;
        for &i in &self.i_rms {
            check_non_negative("harmonic i_rms (A)", i)?;
        }
        check_non_negative("spectrum tail_rms_sq (A²)", self.tail_rms_sq)
    }

    /// Total RMS current in A: `√(I_dc² + Σ_k I_k,rms² + tail_rms_sq)` (Parseval).
    pub fn i_rms_total(&self) -> f64 {
        let ac: f64 = self.i_rms.iter().map(|i| i * i).sum();
        (self.i_dc * self.i_dc + ac + self.tail_rms_sq).sqrt()
    }
}

/// Spectrum of a triangular current with mean `i_dc` in A (finite), peak-to-peak ripple
/// `delta_i` in A (finite, ≥ 0) and rise fraction `duty` (0 < D < 1) at the fundamental
/// frequency `f_0` in Hz (finite, > 0): the current rises by ΔI during D·T and falls back
/// during (1 − D)·T, e.g. a buck inductor in continuous conduction (D = V_out/V_in).
///
/// The derivative is a rectangular wave of height ΔI/(T·D·(1 − D)) and width D·T; its Fourier
/// coefficients divided by j·k·ω give (e.g. Erickson & Maksimović, *Fundamentals of Power
/// Electronics*, 3rd ed., appendix on Fourier series of PWM waveforms)
///
/// ```text
/// Î_k     = ΔI · |sin(k·π·D)| / (π² · k² · D · (1 − D))     (peak)
/// I_k,rms = Î_k / √2,   k = 1 … N = n_harmonics
/// ```
///
/// Check: D = 1/2 gives the symmetric triangle 4·ΔI/(π²·k²) for odd k.
///
/// `tail_rms_sq` holds the exact mean square of all higher harmonics in A², from Parseval:
/// `ΔI²/12 − Σ_{k≤N} I_k,rms²` (the RMS² of a triangle of peak-to-peak ΔI is ΔI²/12), limited
/// below by 0 against rounding; it is at most [`triangle_remainder_bound`].
///
/// # Errors
///
/// [`Error::InvalidParameter`] for inputs outside the stated ranges or `n_harmonics = 0`.
pub fn triangle_current_spectrum(
    f_0: f64,
    i_dc: f64,
    delta_i: f64,
    duty: f64,
    n_harmonics: usize,
) -> Result<CurrentSpectrum> {
    use std::f64::consts::{PI, SQRT_2};
    check_positive("triangle f_0 (Hz)", f_0)?;
    check_finite("triangle i_dc (A)", i_dc)?;
    check_triangle(delta_i, duty, n_harmonics)?;
    let d = duty;
    let i_rms: Vec<f64> = (1..=n_harmonics)
        .map(|k| {
            let k = k as f64;
            delta_i * (k * PI * d).sin().abs() / (SQRT_2 * PI * PI * k * k * d * (1.0 - d))
        })
        .collect();
    let ac: f64 = i_rms.iter().map(|i| i * i).sum();
    let tail = (delta_i * delta_i / 12.0 - ac).max(0.0);
    Ok(CurrentSpectrum {
        f_0,
        i_dc,
        i_rms,
        tail_rms_sq: tail,
    })
}

/// Upper bound in A² of the mean square of the harmonics above N = `n_harmonics` (≥ 1) of the
/// triangular current of [`triangle_current_spectrum`] with ripple `delta_i` in A (finite,
/// ≥ 0) and rise fraction `duty` (0 < D < 1):
///
/// ```text
/// Σ_{k>N} I_k,rms² ≤ ΔI² / (2·π⁴·D²·(1 − D)²) · Σ_{k>N} 1/k⁴
///                  < ΔI² / (6·π⁴·D²·(1 − D)²·N³)
/// ```
///
/// using |sin| ≤ 1 and `Σ_{k>N} k⁻⁴ < ∫_N^∞ x⁻⁴ dx = 1/(3N³)`.
///
/// # Errors
///
/// [`Error::InvalidParameter`] for inputs outside the stated ranges or `n_harmonics = 0`.
pub fn triangle_remainder_bound(delta_i: f64, duty: f64, n_harmonics: usize) -> Result<f64> {
    check_triangle(delta_i, duty, n_harmonics)?;
    let d = duty;
    let pi4 = std::f64::consts::PI.powi(4);
    let n3 = (n_harmonics as f64).powi(3);
    finite(
        "triangle remainder bound (A²)",
        delta_i * delta_i / (6.0 * pi4 * d * d * (1.0 - d) * (1.0 - d) * n3),
    )
}

fn check_triangle(delta_i: f64, duty: f64, n_harmonics: usize) -> Result<()> {
    check_non_negative("triangle ripple delta_i (A)", delta_i)?;
    check_duty(duty)?;
    if n_harmonics == 0 {
        return Err(Error::InvalidParameter("n_harmonics must be ≥ 1".into()));
    }
    Ok(())
}

/// Resistivity ρ(T) in Ω·m at temperature `t` in °C of a conductor with resistivity `rho_20`
/// in Ω·m at 20 °C (finite, > 0) and linear temperature coefficient `alpha_t` in 1/K (finite):
/// `ρ(T) = ρ20 · (1 + α_T · (T − 20 °C))` (copper: IEC 60028, [`COPPER_RHO_20`],
/// [`COPPER_TC`]).
///
/// # Errors
///
/// [`Error::InvalidParameter`] for invalid inputs, `t` not finite or not above −273.15 °C, or
/// a non-positive factor `1 + α_T·(T − 20 °C)` (coefficient extrapolated too far).
pub fn resistivity(rho_20: f64, alpha_t: f64, t: f64) -> Result<f64> {
    check_positive("resistivity rho_20 (Ω·m)", rho_20)?;
    check_finite("temperature coefficient alpha_t (1/K)", alpha_t)?;
    Ok(rho_20 * tc_factor(alpha_t, t)?)
}

/// Relative resistivity ρ(T)/ρ20 = 1 + α_T·(T − 20 °C) at temperature `t` in °C.
fn tc_factor(alpha_t: f64, t: f64) -> Result<f64> {
    check_t_j(t)?;
    let r = 1.0 + alpha_t * (t - T_REF_WINDING);
    if r.is_finite() && r > 0.0 {
        Ok(r)
    } else {
        Err(Error::InvalidParameter(format!(
            "winding resistance factor 1 + alpha_t·(T − 20 °C) = {r} at T = {t} °C must be > 0"
        )))
    }
}

impl WindingResistance {
    /// Checks the ranges stated on the fields, including the table or Dowell parameters.
    pub fn validate(&self) -> Result<()> {
        check_non_negative("winding r_dc_20 (Ω)", self.r_dc_20)?;
        check_finite("winding alpha_t (1/K)", self.alpha_t)?;
        match &self.ac_factor {
            AcResistanceFactor::None => Ok(()),
            AcResistanceFactor::Table(t) => t.validate(),
            AcResistanceFactor::Dowell(d) => d.validate(),
            AcResistanceFactor::DowellEffective { winding, layers } => {
                winding.validate()?;
                if !(layers.is_finite() && *layers >= 1.0) {
                    return Err(Error::InvalidParameter(format!(
                        "Dowell layers m must be finite and ≥ 1, got {layers}"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Relative resistivity ρ(T)/ρ20 = 1 + α_T·(T − 20 °C) at winding temperature `t` in °C.
    fn tc_factor(&self, t: f64) -> Result<f64> {
        tc_factor(self.alpha_t, t)
    }

    /// Winding of a conductor with DC resistance per length `r_dc_20_per_m` in Ω/m at 20 °C
    /// (finite, ≥ 0; e.g. R'_dc of a 2D field solution) and length `length` in m (finite and
    /// above 0): `R_dc,20 = R'_dc,20 · l` (uniform cross-section along the length, end effects
    /// neglected as in a 2D model).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for inputs outside the stated ranges or an invalid
    /// resulting winding ([`Self::validate`]); [`Error::NonFinite`] on overflow.
    pub fn from_resistance_per_length(
        r_dc_20_per_m: f64,
        length: f64,
        alpha_t: f64,
        ac_factor: AcResistanceFactor,
    ) -> Result<Self> {
        check_non_negative("resistance per length r_dc_20_per_m (Ω/m)", r_dc_20_per_m)?;
        check_positive("conductor length (m)", length)?;
        let w = Self {
            r_dc_20: finite("winding r_dc_20 (Ω)", r_dc_20_per_m * length)?,
            alpha_t,
            ac_factor,
        };
        w.validate()?;
        Ok(w)
    }

    /// AC resistance `R_ac = R_dc(T) · F_R(f, T)` in Ω at frequency `f` in Hz (> 0) and
    /// winding temperature `t` in °C, and whether a table value of F_R was clamped
    /// ([`Self::r_dc`], [`Self::f_r`]).
    ///
    /// # Errors
    ///
    /// As [`Self::f_r`]; [`Error::NonFinite`] on overflow.
    pub fn r_ac(&self, f: f64, t: f64) -> Result<(f64, bool)> {
        let (f_r, clamped) = self.f_r(f, t)?;
        let r_dc = self.r_dc(t)?;
        Ok((finite("winding R_ac (Ω)", r_dc * f_r)?, clamped))
    }

    /// DC resistance in Ω at winding temperature `t` in °C:
    /// `R_dc,20 · (1 + α_T · (T − 20 °C))` (copper: ρ(T) = ρ20·(1 + 0.00393·(T − 20 °C)),
    /// IEC 60028).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for invalid parameters, `t` not finite or not above
    /// −273.15 °C, or a non-positive resistance factor (coefficient extrapolated too far).
    pub fn r_dc(&self, t: f64) -> Result<f64> {
        self.validate()?;
        Ok(self.r_dc_20 * self.tc_factor(t)?)
    }

    /// AC factor F_R = R_ac/R_dc (dimensionless) at frequency `f` in Hz (> 0) and winding
    /// temperature `t` in °C, and whether a table value was clamped.
    ///
    /// # Errors
    ///
    /// As [`Self::r_dc`], plus [`Error::InvalidParameter`] for `f` not finite and > 0.
    pub fn f_r(&self, f: f64, t: f64) -> Result<(f64, bool)> {
        self.validate()?;
        check_positive("frequency f (Hz)", f)?;
        let tc = self.tc_factor(t)?;
        self.f_r_unchecked(f, tc)
    }

    fn f_r_unchecked(&self, f: f64, tc: f64) -> Result<(f64, bool)> {
        Ok(match &self.ac_factor {
            AcResistanceFactor::None => (1.0, false),
            AcResistanceFactor::Table(t) => t.lookup(f),
            AcResistanceFactor::Dowell(d) => {
                (dowell_factor(d.layers, d.delta(f, d.rho_20 * tc))?, false)
            }
            AcResistanceFactor::DowellEffective { winding: d, layers } => (
                dowell_factor_real(*layers, d.delta(f, d.rho_20 * tc))?,
                false,
            ),
        })
    }

    /// Winding loss in W of a periodic current at winding temperature `t` in °C:
    ///
    /// ```text
    /// P_cu = R_dc(T) · ( I_dc² + Σ_k I_k,rms² · F_R(k·f_0, T) + I_tail² · F_R((N+1)·f_0, T) )
    /// ```
    ///
    /// with RMS (not peak) harmonic amplitudes. With F_R ≡ 1 this is `I_rms² · R_dc(T)`.
    ///
    /// # Errors
    ///
    /// As [`Self::r_dc`] and [`CurrentSpectrum::validate`]; [`Error::NonFinite`] on overflow.
    pub fn loss(&self, spectrum: &CurrentSpectrum, t: f64) -> Result<WindingLoss> {
        self.validate()?;
        spectrum.validate()?;
        let tc = self.tc_factor(t)?;
        let r_dc = self.r_dc_20 * tc;
        let mut sum = spectrum.i_dc * spectrum.i_dc;
        let mut sum_extrapolated = 0.0;
        let mut extrapolated = false;
        let n = spectrum.i_rms.len();
        let terms = spectrum
            .i_rms
            .iter()
            .map(|&i| i * i)
            .chain(std::iter::once(spectrum.tail_rms_sq))
            .enumerate();
        for (idx, i_sq) in terms {
            if i_sq == 0.0 {
                continue;
            }
            let k = (idx + 1) as f64;
            debug_assert!(idx <= n);
            let (f_r, clamped) = self.f_r_unchecked(k * spectrum.f_0, tc)?;
            sum += i_sq * f_r;
            if clamped {
                extrapolated = true;
                sum_extrapolated += i_sq * f_r;
            }
        }
        Ok(WindingLoss {
            p: finite("winding loss (W)", r_dc * sum)?,
            p_extrapolated: finite("winding loss (W)", r_dc * sum_extrapolated)?,
            extrapolated,
        })
    }

    /// Winding loss of [`Self::loss`] split into its DC part, its AC part and the single
    /// harmonics, from the same superposition (Dowell 1966; module documentation):
    ///
    /// ```text
    /// p_dc   = R_dc(T) · I_dc²
    /// p_k    = R_dc(T) · I_k,rms² · F_R(k·f_0, T)          (k = 1 … N)
    /// p_tail = R_dc(T) · I_tail² · F_R((N+1)·f_0, T)
    /// p_ac   = Σ_k p_k + p_tail,     total.p = p_dc + p_ac
    /// ```
    ///
    /// `total` equals [`Self::loss`] exactly. F_R is reported for every listed harmonic, also
    /// one with zero current; only harmonics with current count for the extrapolation flag.
    ///
    /// # Errors
    ///
    /// As [`Self::loss`].
    pub fn loss_breakdown(
        &self,
        spectrum: &CurrentSpectrum,
        t: f64,
    ) -> Result<WindingLossBreakdown> {
        self.validate()?;
        spectrum.validate()?;
        let tc = self.tc_factor(t)?;
        let r_dc = self.r_dc_20 * tc;
        let i_dc_sq = spectrum.i_dc * spectrum.i_dc;
        let mut sum = i_dc_sq;
        let mut sum_ac = 0.0;
        let mut sum_extrapolated = 0.0;
        let mut extrapolated = false;
        let mut harmonics = Vec::with_capacity(spectrum.i_rms.len());
        let mut p_tail = 0.0;
        let n = spectrum.i_rms.len();
        let terms = spectrum
            .i_rms
            .iter()
            .map(|&i| i * i)
            .chain(std::iter::once(spectrum.tail_rms_sq))
            .enumerate();
        for (idx, i_sq) in terms {
            let is_tail = idx == n;
            if is_tail && i_sq == 0.0 {
                continue;
            }
            let k = idx + 1;
            let f = k as f64 * spectrum.f_0;
            let (f_r, clamped) = self.f_r_unchecked(f, tc)?;
            let p_k = if i_sq == 0.0 {
                0.0
            } else {
                let x = i_sq * f_r;
                sum += x;
                sum_ac += x;
                if clamped {
                    extrapolated = true;
                    sum_extrapolated += x;
                }
                finite("harmonic winding loss (W)", r_dc * x)?
            };
            if is_tail {
                p_tail = p_k;
            } else {
                harmonics.push(HarmonicLoss {
                    k,
                    f,
                    i_rms: spectrum.i_rms[idx],
                    f_r,
                    extrapolated: clamped && i_sq != 0.0,
                    p: p_k,
                });
            }
        }
        Ok(WindingLossBreakdown {
            total: WindingLoss {
                p: finite("winding loss (W)", r_dc * sum)?,
                p_extrapolated: finite("winding loss (W)", r_dc * sum_extrapolated)?,
                extrapolated,
            },
            r_dc,
            p_dc: finite("DC winding loss (W)", r_dc * i_dc_sq)?,
            p_ac: finite("AC winding loss (W)", r_dc * sum_ac)?,
            p_tail,
            harmonics,
        })
    }
}

/// Loss of one harmonic in a [`WindingLossBreakdown`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HarmonicLoss {
    /// Harmonic order k (≥ 1), at k·f_0.
    pub k: usize,
    /// Frequency k·f_0 in Hz.
    pub f: f64,
    /// RMS current of the harmonic in A.
    pub i_rms: f64,
    /// AC factor F_R(k·f_0, T) (dimensionless).
    pub f_r: f64,
    /// `true` when F_R was clamped outside the table and the harmonic carries current.
    pub extrapolated: bool,
    /// Loss `R_dc(T) · I_k,rms² · F_R(k·f_0, T)` in W.
    pub p: f64,
}

/// Result of [`WindingResistance::loss_breakdown`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WindingLossBreakdown {
    /// Total winding loss as [`WindingResistance::loss`] returns it.
    pub total: WindingLoss,
    /// DC resistance R_dc(T) in Ω at the winding temperature.
    pub r_dc: f64,
    /// DC part `R_dc(T) · I_dc²` in W.
    pub p_dc: f64,
    /// AC part in W: all listed harmonics plus the tail.
    pub p_ac: f64,
    /// Loss of the tail (`tail_rms_sq` charged at F_R((N+1)·f_0)) in W; 0 without tail.
    pub p_tail: f64,
    /// One entry per listed harmonic k = 1 … N, in order.
    pub harmonics: Vec<HarmonicLoss>,
}

/// Inductor (or single-winding magnetic component) description for loss calculation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InductorParams {
    /// Core material Steinmetz parameters.
    pub core: SteinmetzParams,
    /// Effective core volume V_e in m³. Range: finite, ≥ 0.
    pub v_e: f64,
    /// Effective core cross-section A_e in m². Range: finite, > 0.
    pub a_e: f64,
    /// Number of turns N. Range: ≥ 1.
    pub turns: u32,
    /// Winding resistance model.
    pub winding: WindingResistance,
    /// Temperature dependence of the core loss, evaluated at the winding temperature of the
    /// lumped inductor node; `None`: the Steinmetz parameters hold at every temperature.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steinmetz_t: Option<SteinmetzTemperature>,
}

impl InductorParams {
    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        self.core.validate()?;
        if let Some(st) = &self.steinmetz_t {
            st.validate()?;
        }
        check_non_negative("core volume v_e (m³)", self.v_e)?;
        check_positive("core cross-section a_e (m²)", self.a_e)?;
        if self.turns == 0 {
            return Err(Error::InvalidParameter("turns must be ≥ 1".into()));
        }
        self.winding.validate()
    }

    /// DC flux density `B_dc = L·I_dc/(N·A_e)` in T of a linear inductor with inductance `l`
    /// in H (finite, > 0) carrying the mean current `i_dc` in A (finite, signed), from the
    /// flux linkage λ = L·i = N·A_e·B (Erickson & Maksimović, *Fundamentals of Power
    /// Electronics*, 3rd ed., chapter "Basic Magnetics Theory"). Uses `turns` and `a_e` (m²) of `self`. The core loss
    /// models do not use it (DC bias not modelled); [`super::dc_bias_warnings`] does.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for invalid parameters ([`Self::validate`]), `l` or `i_dc`;
    /// [`Error::NonFinite`] on overflow.
    pub fn dc_flux_density(&self, l: f64, i_dc: f64) -> Result<f64> {
        self.validate()?;
        check_positive("inductance l (H)", l)?;
        check_finite("DC current i_dc (A)", i_dc)?;
        let b_dc = l * i_dc / (f64::from(self.turns) * self.a_e);
        if b_dc.is_finite() {
            Ok(b_dc)
        } else {
            Err(Error::NonFinite("DC flux density (T)".into()))
        }
    }
}

/// Losses of an inductor in W.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct InductorLosses {
    /// Core loss P_v · V_e in W.
    pub p_core: f64,
    /// Winding (copper) loss in W.
    pub p_winding: f64,
    /// Part of `p_winding` in W evaluated with a clamped F_R table value (see [`WindingLoss`]).
    pub p_winding_extrapolated: f64,
    /// `true` when the F_R table was extrapolated for a harmonic with non-zero current.
    pub winding_extrapolated: bool,
}

impl InductorLosses {
    /// Total inductor loss `p_core + p_winding` in W.
    pub fn total(&self) -> f64 {
        self.p_core + self.p_winding
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn rel(a: f64, b: f64) -> f64 {
        ((a - b) / b).abs()
    }

    #[test]
    fn gamma_known_values() {
        // Abramowitz & Stegun, table 6.1; Γ(1/2) = √π, Γ(n) = (n − 1)!.
        assert!(rel(gamma(0.5), PI.sqrt()) < 1e-14);
        assert!(rel(gamma(1.0), 1.0) < 1e-14);
        assert!(rel(gamma(5.0), 24.0) < 1e-14);
        assert!(rel(gamma(1.25), 0.906_402_477_055_477) < 1e-14);
        assert!(rel(gamma(1.75), 0.919_062_526_848_883) < 1e-14);
    }

    #[test]
    fn cos_integral_integer_alpha() {
        // ∫₀^{2π}|cos|^α: α = 1 → 4, 2 → π, 3 → 8/3, 4 → 3π/4 (elementary).
        for (a, v) in [(1.0, 4.0), (2.0, PI), (3.0, 8.0 / 3.0), (4.0, 0.75 * PI)] {
            assert!(rel(cos_abs_pow_integral(a), v) < 1e-14, "{a}");
        }
    }

    #[test]
    fn constant_flux_has_no_loss() {
        let s = SteinmetzParams {
            k: 10.0,
            alpha: 1.5,
            beta: 2.5,
        };
        assert_eq!(
            s.p_v_piecewise_linear(1e-5, &[0.0, 5e-6], &[0.1, 0.1])
                .unwrap(),
            0.0
        );
        assert_eq!(s.p_v_sine(1e5, 0.0).unwrap(), 0.0);
    }

    #[test]
    fn invalid_inputs() {
        let s = SteinmetzParams {
            k: 10.0,
            alpha: 1.5,
            beta: 2.5,
        };
        assert!(SteinmetzParams { k: 0.0, ..s }.validate().is_err());
        assert!(SteinmetzParams {
            alpha: f64::NAN,
            ..s
        }
        .validate()
        .is_err());
        assert!(s.p_v_sine(0.0, 0.1).is_err());
        assert!(s.p_v_sine(1e3, -0.1).is_err());
        assert!(s.p_v_piecewise_linear(1.0, &[0.0], &[0.0]).is_err());
        assert!(s
            .p_v_piecewise_linear(1.0, &[0.0, 1.0], &[0.0, 1.0])
            .is_err());
        assert!(s
            .p_v_piecewise_linear(1.0, &[0.5, 0.5], &[0.0, 1.0])
            .is_err());
        assert!(s
            .p_v_piecewise_linear(1.0, &[0.0, 0.5], &[0.0, f64::NAN])
            .is_err());
        assert!(dowell_factor(0, 1.0).is_err());
        assert!(dowell_factor(1, -1.0).is_err());
        let w = WindingResistance {
            r_dc_20: 0.01,
            alpha_t: COPPER_TC,
            ac_factor: AcResistanceFactor::Table(AcFactorTable {
                frequencies: vec![1e3, 1e4],
                factors: vec![2.0, 1.0],
            }),
        };
        assert!(w.validate().is_err());
        let w = WindingResistance {
            ac_factor: AcResistanceFactor::None,
            ..w
        };
        assert!(w.r_dc(-300.0).is_err());
        assert!(w.r_dc(-260.0).is_err()); // 1 + 0.00393·(−280) < 0
    }

    #[test]
    fn table_interpolation_in_log_f() {
        let w = WindingResistance {
            r_dc_20: 1.0,
            alpha_t: 0.0,
            ac_factor: AcResistanceFactor::Table(AcFactorTable {
                frequencies: vec![1e3, 1e5],
                factors: vec![1.0, 3.0],
            }),
        };
        // Geometric mid point 1e4 Hz → arithmetic mid factor 2.
        assert!(rel(w.f_r(1e4, 20.0).unwrap().0, 2.0) < 1e-12);
        assert_eq!(w.f_r(1e5, 20.0).unwrap(), (3.0, false));
        assert_eq!(w.f_r(1e6, 20.0).unwrap(), (3.0, true));
        assert_eq!(w.f_r(1e2, 20.0).unwrap(), (1.0, true));
    }

    #[test]
    fn triangle_core_loss_closed_form() {
        // α = β = 2: ∫₀^{2π} cos² = π, so k_i = k/(2π·π). Triangle D = 1/2:
        // P_v = k_i·ΔB²·f²·(2·0.5^(−1)) = 4·k_i·ΔB²·f² = 2·k·ΔB²·f²/π².
        let s = SteinmetzParams {
            k: 1.0,
            alpha: 2.0,
            beta: 2.0,
        };
        let (f, db, v_e) = (1e3, 0.1, 1e-6);
        let want = 2.0 * 0.01 * 1e6 / (PI * PI);
        assert!(rel(s.p_v_triangle(f, db, 0.5).unwrap(), want) < 1e-13);
        let c = s.core_loss_triangle(f, db, 0.5, v_e).unwrap();
        assert!(rel(c.p_v, want) < 1e-13);
        assert!(rel(c.p, want * v_e) < 1e-13);
        // Sine, Steinmetz: k·f^α·B̂^β; piecewise-linear of the same triangle.
        let c = s.core_loss_sine(f, 0.05, 2e-6).unwrap();
        assert!(rel(c.p, 1e6 * 0.0025 * 2e-6) < 1e-13);
        let c = s
            .core_loss_piecewise_linear(1e-3, &[0.0, 0.5e-3], &[-0.05, 0.05], v_e)
            .unwrap();
        assert!(rel(c.p, want * v_e) < 1e-13);
        let c = s
            .core_loss_closed_period(&[2e-3, 2.5e-3, 3e-3], &[-0.05, 0.05, -0.05], v_e)
            .unwrap();
        assert!(rel(c.p, want * v_e) < 1e-12);
        assert!(s
            .core_loss_closed_period(&[0.0, 1e-3, 2e-3], &[0.0, 0.1, 0.05], v_e)
            .is_err());
        assert!(s
            .core_loss_closed_period(&[0.0, 1e-3], &[0.0, 0.0], v_e)
            .is_err());
        // Ranges.
        assert!(s.p_v_triangle(f, db, 0.0).is_err());
        assert!(s.p_v_triangle(f, db, 1.0).is_err());
        assert!(s.p_v_triangle(0.0, db, 0.5).is_err());
        assert!(s.p_v_triangle(f, -0.1, 0.5).is_err());
        assert!(s.core_loss_sine(f, 0.05, -1e-6).is_err());
        assert!(s.core_loss_sine(f, 0.05, f64::NAN).is_err());
    }

    #[test]
    fn resistivity_r_ac_and_per_length() {
        // IEC 60028 copper at 80 °C: ρ20·(1 + 0.00393·60).
        let rho = resistivity(COPPER_RHO_20, COPPER_TC, 80.0).unwrap();
        assert!(rel(rho, 1.0 / 58.0e6 * 1.2358) < 1e-14);
        assert!(resistivity(0.0, COPPER_TC, 20.0).is_err());
        assert!(resistivity(COPPER_RHO_20, COPPER_TC, -260.0).is_err());
        // R_ac = R_dc(70 °C)·F_R = 1·(1 + 0.004·50)·3 = 3.6 Ω at a grid point.
        let w = WindingResistance {
            r_dc_20: 1.0,
            alpha_t: 0.004,
            ac_factor: AcResistanceFactor::Table(AcFactorTable {
                frequencies: vec![1e3, 1e5],
                factors: vec![1.0, 3.0],
            }),
        };
        let (r_ac, clamped) = w.r_ac(1e5, 70.0).unwrap();
        assert!(rel(r_ac, 3.6) < 1e-14 && !clamped);
        assert!(w.r_ac(1e6, 70.0).unwrap().1);
        assert!(w.r_ac(0.0, 70.0).is_err());
        // 2 mΩ/m · 0.5 m = 1 mΩ.
        let l =
            WindingResistance::from_resistance_per_length(2e-3, 0.5, 0.0, AcResistanceFactor::None)
                .unwrap();
        assert!(rel(l.r_dc_20, 1e-3) < 1e-15);
        assert!(WindingResistance::from_resistance_per_length(
            2e-3,
            0.0,
            0.0,
            AcResistanceFactor::None
        )
        .is_err());
        assert!(WindingResistance::from_resistance_per_length(
            -1.0,
            1.0,
            0.0,
            AcResistanceFactor::None
        )
        .is_err());
    }

    #[test]
    fn triangle_spectrum_closed_form() {
        use std::f64::consts::SQRT_2;
        // D = 1/2: 4·ΔI/(π²·k²) peak for odd k, 0 for even k.
        let s = triangle_current_spectrum(1e5, -2.0, 3.0, 0.5, 3).unwrap();
        assert_eq!((s.f_0, s.i_dc), (1e5, -2.0));
        assert!(rel(s.i_rms[0], 12.0 / (PI * PI * SQRT_2)) < 1e-14);
        assert!(s.i_rms[1].abs() < 1e-15);
        assert!(rel(s.i_rms[2], 12.0 / (9.0 * PI * PI * SQRT_2)) < 1e-14);
        // Parseval: listed harmonics plus tail = ΔI²/12.
        let ac: f64 = s.i_rms.iter().map(|i| i * i).sum();
        assert!(rel(ac + s.tail_rms_sq, 9.0 / 12.0) < 1e-14);
        // D = 1/4, k = 1: ΔI·sin(π/4)/(√2·π²·3/16) = ΔI·8/(3π²).
        let s = triangle_current_spectrum(1e5, 0.0, 1.0, 0.25, 1).unwrap();
        assert!(rel(s.i_rms[0], 8.0 / (3.0 * PI * PI)) < 1e-14);
        // Bound ΔI²/(6π⁴D²(1−D)²N³), D = 1/2, N = 1: 16/(6π⁴); it bounds the tail.
        let b = triangle_remainder_bound(1.0, 0.5, 1).unwrap();
        assert!(rel(b, 16.0 / (6.0 * PI.powi(4))) < 1e-14);
        let s = triangle_current_spectrum(1e5, 0.0, 1.0, 0.5, 1).unwrap();
        assert!(s.tail_rms_sq <= b);
        // Ranges.
        assert!(triangle_current_spectrum(1e5, 0.0, 1.0, 0.5, 0).is_err());
        assert!(triangle_current_spectrum(1e5, 0.0, 1.0, 1.0, 3).is_err());
        assert!(triangle_current_spectrum(0.0, 0.0, 1.0, 0.5, 3).is_err());
        assert!(triangle_current_spectrum(1e5, 0.0, -1.0, 0.5, 3).is_err());
        assert!(triangle_remainder_bound(1.0, 0.0, 3).is_err());
    }

    #[test]
    fn loss_breakdown_closed_form() {
        // F_R linear over ln f from 2 (1 kHz) to 4 (10 kHz): F_R(f) = 2 + 2·log10(f/1 kHz).
        let w = WindingResistance {
            r_dc_20: 0.1,
            alpha_t: 0.0,
            ac_factor: AcResistanceFactor::Table(AcFactorTable {
                frequencies: vec![1e3, 1e4],
                factors: vec![2.0, 4.0],
            }),
        };
        let s = CurrentSpectrum {
            f_0: 1e3,
            i_dc: 3.0,
            i_rms: vec![2.0, 0.0, 1.0],
            tail_rms_sq: 0.5,
        };
        let f_r = |k: f64| 2.0 + 2.0 * k.log10();
        let b = w.loss_breakdown(&s, 20.0).unwrap();
        assert!(rel(b.r_dc, 0.1) < 1e-15);
        assert!(rel(b.p_dc, 0.1 * 9.0) < 1e-14);
        assert!(rel(b.harmonics[0].p, 0.1 * 4.0 * 2.0) < 1e-14);
        assert_eq!(b.harmonics[1].p, 0.0);
        assert!(rel(b.harmonics[1].f_r, f_r(2.0)) < 1e-14);
        assert!(rel(b.harmonics[2].p, 0.1 * f_r(3.0)) < 1e-14);
        assert_eq!((b.harmonics[2].k, b.harmonics[2].f), (3, 3e3));
        assert!(rel(b.p_tail, 0.1 * 0.5 * f_r(4.0)) < 1e-14);
        let p_ac = 0.8 + 0.1 * f_r(3.0) + 0.05 * f_r(4.0);
        assert!(rel(b.p_ac, p_ac) < 1e-14);
        assert!(rel(b.total.p, 0.9 + p_ac) < 1e-14);
        assert_eq!(b.total, w.loss(&s, 20.0).unwrap());
        assert!(!b.total.extrapolated);
        // Table up to 2.5 kHz: harmonic 3 and the tail are clamped at F_R = 4, harmonic 2
        // (no current) is not flagged.
        let w = WindingResistance {
            ac_factor: AcResistanceFactor::Table(AcFactorTable {
                frequencies: vec![1e3, 2.5e3],
                factors: vec![2.0, 4.0],
            }),
            ..w
        };
        let b = w.loss_breakdown(&s, 20.0).unwrap();
        assert!(b.harmonics[2].extrapolated && !b.harmonics[1].extrapolated);
        assert!(rel(b.total.p_extrapolated, 0.1 * 4.0 + 0.05 * 4.0) < 1e-14);
        assert_eq!(b.total, w.loss(&s, 20.0).unwrap());
    }
}
