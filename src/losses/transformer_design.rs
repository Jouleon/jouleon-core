//! Transformer designer (v2.10.0, issue #282): several windings on one core, interleaved
//! winding builds, copper loss per winding with Dowell's 1-D field per layer, leakage
//! inductance from the field energy of the winding window, core loss from the applied
//! volt-seconds and the temperature rise of the wound component.
//!
//! # Currents and magnetomotive force
//!
//! The magnetising current is neglected (ideal transformer): every winding k carries the
//! reference current of the excitation scaled by its signed `current_ratio` a_k,
//! `i_k(t) = a_k · i_ref(t)` (a_0 = 1; e.g. a_1 = −N_0/N_1 for the secondary of a two-winding
//! transformer). The ampere turns balance, `Σ N_k·a_k = 0`. All harmonics of all windings are
//! then in phase (real multiples of the same waveform), so the magnetomotive force across the
//! window at a radial position x is `F(x) = g(x) · i_ref` with a real profile g(x) in ampere
//! turns per ampere. The sections of the build are listed from the core outwards; g rises
//! linearly by `a_k · N_layer` over each layer of winding k and is constant across insulation.
//! The non-sinusoidal currents of a flyback (windings conducting at different times) are not
//! of this form and not covered.
//!
//! # Copper loss: Dowell per layer
//!
//! Dowell 1966 (Proc. IEE 113(8)) in the layer form of Vandelac & Ziogas (IEEE TPEL 3(3), 1988)
//! and Ferreira (IEEE TPEL 9(1), 1994): a layer with the MMFs F_a, F_b on its faces and
//! N_layer turns of DC resistance R_dc,layer loses at harmonic n
//!
//! ```text
//! P_layer,n = R_dc,layer / N_layer² · [(F_b − F_a)²·φ1(Δ_n) + 2·F_a·F_b·φ2(Δ_n)]
//! ```
//!
//! ([`dowell_layer_loss`]) with Δ_n = √η·h/δ(n·f) of the layer's equivalent foil (round wire
//! of diameter d: h = (√π/2)·d, η = turns per layer · h / h_w; foil: h = t, η = w / h_w).
//! A non-interleaved winding of M layers gives Dowell's φ1 + (2/3)(M² − 1)·φ2; an interleaved
//! layer with a zero crossing of F gives φ1 − φ2/2. The DC part is `R_dc · (a_k·I_dc)²`; the
//! Parseval tail of the current spectrum is charged at the factor of the last harmonic. A
//! tabulated F_R(f) of a winding (e.g. from a field-solver sweep) replaces its layer model.
//!
//! # Leakage inductance
//!
//! Field energy of the window, H(x) = F(x)/h_w, volume element h_w·ℓ(x)·dx (Dowell 1966,
//! leakage section; McLyman, *Transformer and Inductor Design Handbook*, 3rd ed., chapter 17):
//!
//! ```text
//! ½·L_σ·i_ref² = ½·μ0 ∫ H² dV   ⇒   L_σ = μ0/h_w · ∫ g(x)²·ℓ(x) dx
//! ```
//!
//! referred to winding 0, with the turn length ℓ(x) = MLT + 2π·(x − x_c) growing with the
//! radius (x_c the middle of the build, where the mean turn length is MLT). Per conductor layer
//! with linear g from g_a to g_b over the thickness c, and ℓ linear from ℓ_a to ℓ_b, the
//! integral is exact: `c·[ℓ_a(3g_a² + 2g_a·g_b + g_b²) + ℓ_b(g_a² + 2g_a·g_b + 3g_b²)]/12`;
//! across insulation of thickness c it is `c·g²·(ℓ_a + ℓ_b)/2`. This is the low-frequency
//! leakage of a long (h_w ≫ build) coaxial winding; neither the Rogowski end correction nor the
//! reduction of the field inside thick conductors at high frequency is applied.
//!
//! # Core
//!
//! Magnetising inductance L_m = N_0²/(R_core + R_gap) (reluctance model of
//! [`super::MagneticDesign`], linear core). The flux follows the voltage applied to winding 0:
//! a sine of RMS V gives B̂ = √2·V/(2π·f·N_0·A_e); a bipolar rectangular voltage ±V applied for
//! D·T/2 in each half period (full / half bridge with duty D) gives a trapezoidal flux with
//! ΔB = V·D/(2·f·N_0·A_e) and the iGSE of its four corners
//! ([`SteinmetzParams::p_v_piecewise_linear`]). The temperature factor c_T(T) of the material
//! applies; DC bias does not occur.
//!
//! # Temperature
//!
//! McLyman's surface model as in [`super::MagneticDesign::evaluate`]:
//! `T = T_amb + 0.2235·(P_Σ/A_t)^0.826` with all copper losses at ρ(T) and the core loss at
//! c_T(T), solved as a fixed point.
//!
//! # Limitations
//!
//! The core is linear: a material's permeability roll-off (`mu_bias`) and DC-bias loss factor
//! (`bias_loss`) are not used (a transformer carries no DC flux in these converters). The DC
//! resistance of a layer uses the mean length of turn MLT, while the leakage integral uses
//! the radius-dependent ℓ(x); the difference is second order for thin builds. Current ratios
//! are ideal and in phase (no flyback), litz wire is not modelled (use an F_R override).

use serde::{Deserialize, Serialize};

use super::igbt::{check_non_negative, check_positive, check_t_j};
use super::magnetics::{
    dowell_layer_loss, resistivity, steinmetz_t_factor, AcFactorTable, AcResistanceFactor,
    CurrentSpectrum, SteinmetzParams, WindingResistance, MU_0,
};
use super::magnetics_design::{
    mclyman_surface_coefficient, AirGap, Conductor, CoreGeometry, DesignMaterial, DesignWarning,
    DESIGN_HARMONICS, MCLYMAN_DELTA_T_MAX, MCLYMAN_EXPONENT,
};
use super::validity::{saturation_warning, LossWarning, SteinmetzFitRange};
use super::waveform::periodic_current_spectrum;
use crate::passives::{magnetizing_inductance, MagneticPath};
use crate::{Error, Result};

/// Temperature above which the fixed point is reported as thermal runaway, in °C.
const T_RUNAWAY: f64 = 1000.0;

fn finite(name: &str, x: f64) -> Result<f64> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(Error::NonFinite(name.into()))
    }
}

/// One winding of a [`TransformerDesign`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TransformerWinding {
    /// Number of turns N_k. Range: ≥ 1.
    pub turns: u32,
    /// Conductor of every turn: round wire or foil (litz is not supported here; give an F_R
    /// table instead, [`TransformerOverrides::ac_factor`]).
    pub conductor: Conductor,
    /// Conductor resistivity at 20 °C in Ω·m. Range: finite, > 0.
    pub rho_20: f64,
    /// Temperature coefficient of the resistivity at 20 °C in 1/K. Range: finite.
    pub alpha_t: f64,
    /// Current of this winding per ampere of the reference current, signed (dimensionless):
    /// 1 for winding 0, −N_0/N_k for a secondary carrying the whole load (module documentation).
    /// Range: finite.
    pub current_ratio: f64,
}

/// One section of the winding build: `layers` consecutive layers of one winding. Sections are
/// listed from the core outwards.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WindingSection {
    /// Index of the winding in [`TransformerDesign::windings`].
    pub winding: usize,
    /// Turns of the winding in this section. Range: ≥ 1; the sections of a winding add up to
    /// its turns.
    pub turns: u32,
    /// Layers of this section (turns are spread evenly). Range: ≥ 1, ≤ `turns`; equal to
    /// `turns` for foil.
    pub layers: u32,
    /// Radial insulation after this section (towards the next one) in m. Range: finite, ≥ 0.
    pub insulation: f64,
}

/// Field-solver or measured values that override the analytic models.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct TransformerOverrides {
    /// F_R(f) per winding (index as [`TransformerDesign::windings`]; missing or `None`: the
    /// Dowell layer model). The winding loss is then `R_dc·Σ_n (a_k·I_n)²·F_R(n·f)`.
    #[serde(default)]
    pub ac_factor: Vec<Option<AcFactorTable>>,
    /// Leakage inductance referred to winding 0 in H (finite, > 0), e.g. from a 2D
    /// short-circuit field solution, used instead of the energy model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l_leak: Option<f64>,
}

/// Operating point of a transformer: voltage on winding 0 and the reference current.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TransformerExcitation {
    /// Sinusoidal voltage and current.
    Sine {
        /// Frequency in Hz. Range: finite, > 0.
        f: f64,
        /// RMS voltage on winding 0 in V. Range: finite, ≥ 0.
        v_rms: f64,
        /// RMS reference current (winding 0) in A. Range: finite, ≥ 0.
        i_rms: f64,
    },
    /// Bipolar rectangular voltage ±`v` on winding 0, applied for D·T/2 in each half period,
    /// with a current ±`i` flowing while the voltage is applied (full bridge with an output
    /// inductor, ripple and magnetising current neglected). The current is zero outside the
    /// voltage pulses; a phase-shifted bridge that circulates current in the freewheeling
    /// interval has up to √(1/D) more RMS current (give `duty` = 1 with `v` scaled to keep
    /// the volt-seconds, or an F_R override, until a waveform option exists).
    Rectangular {
        /// Switching frequency in Hz. Range: finite, > 0.
        f: f64,
        /// Voltage amplitude on winding 0 in V. Range: finite, ≥ 0.
        v: f64,
        /// Current amplitude of the reference winding in A. Range: finite, ≥ 0.
        i: f64,
        /// Duty D (dimensionless): fraction of the period with voltage applied. Range: (0, 1].
        duty: f64,
    },
}

impl TransformerExcitation {
    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        match *self {
            TransformerExcitation::Sine { f, v_rms, i_rms } => {
                check_positive("excitation f (Hz)", f)?;
                check_non_negative("excitation v_rms (V)", v_rms)?;
                check_non_negative("excitation i_rms (A)", i_rms)
            }
            TransformerExcitation::Rectangular { f, v, i, duty } => {
                check_positive("excitation f (Hz)", f)?;
                check_non_negative("excitation v (V)", v)?;
                check_non_negative("excitation i (A)", i)?;
                if !(duty > 0.0 && duty <= 1.0) {
                    return Err(Error::InvalidParameter(format!(
                        "excitation duty must be in (0, 1], got {duty}"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Frequency in Hz.
    pub fn f(&self) -> f64 {
        match *self {
            TransformerExcitation::Sine { f, .. }
            | TransformerExcitation::Rectangular { f, .. } => f,
        }
    }

    /// Spectrum of the reference current (module documentation): one harmonic for the sine,
    /// [`DESIGN_HARMONICS`] harmonics of the bipolar pulse train plus its Parseval tail.
    pub fn current_spectrum(&self) -> Result<CurrentSpectrum> {
        self.validate()?;
        match *self {
            TransformerExcitation::Sine { f, i_rms, .. } => Ok(CurrentSpectrum {
                f_0: f,
                i_dc: 0.0,
                i_rms: vec![i_rms],
                tail_rms_sq: 0.0,
            }),
            TransformerExcitation::Rectangular { f, i, duty, .. } => {
                let p = 1.0 / f;
                let (h, on) = (0.5 * p, 0.5 * duty * p);
                if duty >= 1.0 {
                    periodic_current_spectrum(&[0.0, h, h, p], &[i, i, -i, -i], DESIGN_HARMONICS)
                } else {
                    periodic_current_spectrum(
                        &[0.0, on, on, h, h, h + on, h + on, p],
                        &[i, i, 0.0, 0.0, -i, -i, 0.0, 0.0],
                        DESIGN_HARMONICS,
                    )
                }
            }
        }
    }
}

/// A complete transformer design.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransformerDesign {
    /// Core geometry; `h_w` is the winding height (breadth of every layer), `mlt` the mean turn
    /// length at the middle of the build.
    pub core: CoreGeometry,
    /// Core material (μ_r, B_sat(T), Steinmetz, optional c_T; roll-off and bias factor are not
    /// used, a transformer core carries no DC flux).
    pub material: DesignMaterial,
    /// Air gap (sets L_m).
    pub gap: AirGap,
    /// Windings; winding 0 is the reference (primary).
    pub windings: Vec<TransformerWinding>,
    /// Winding build from the core outwards.
    pub sections: Vec<WindingSection>,
    /// Overrides of F_R and L_σ.
    #[serde(default)]
    pub overrides: TransformerOverrides,
}

/// One layer of the build with its MMF per ampere of reference current.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LayerMmf {
    /// Winding index.
    pub winding: usize,
    /// Radial position of the inner face from the start of the build in m.
    pub x: f64,
    /// Radial conductor thickness of the layer in m (round: outer diameter, foil: thickness).
    pub thickness: f64,
    /// MMF at the inner face per ampere of reference current (ampere turns per A).
    pub mmf_inner: f64,
    /// MMF at the outer face per ampere of reference current (ampere turns per A).
    pub mmf_outer: f64,
    /// Dowell's MMF ratio m = F_b/(F_b − F_a) (dimensionless; F_R = φ1 + 2m(m − 1)·φ2).
    pub m: f64,
}

/// Losses and resistance of one winding.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TransformerWindingResult {
    /// DC resistance at the component temperature in Ω.
    pub r_dc: f64,
    /// RMS current in A.
    pub i_rms: f64,
    /// Effective F_R of the winding at the fundamental (dimensionless): fundamental loss over
    /// `R_dc · I_1²`.
    pub f_r_fundamental: f64,
    /// Copper loss in W.
    pub p: f64,
    /// `true` when a tabulated F_R was clamped for a harmonic with current.
    pub extrapolated: bool,
}

/// Result of [`TransformerDesign::evaluate`] (SI; temperatures in °C).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransformerDesignResult {
    /// Magnetising inductance seen from winding 0 in H.
    pub l_m: f64,
    /// Leakage inductance referred to winding 0 in H.
    pub l_leak: f64,
    /// Peak flux density in T.
    pub b_peak: f64,
    /// Saturation flux density at the component temperature in T.
    pub b_sat: f64,
    /// 1 − B̂/B_sat (dimensionless).
    pub saturation_margin: f64,
    /// Core-loss density in W/m³ (with c_T).
    pub p_v_core: f64,
    /// Core loss in W.
    pub p_core: f64,
    /// Core-loss temperature factor at the component temperature (dimensionless).
    pub c_t: f64,
    /// Per winding: resistance, current, F_R and loss.
    pub windings: Vec<TransformerWindingResult>,
    /// Sum of the winding losses in W.
    pub p_winding: f64,
    /// Total loss in W.
    pub p_total: f64,
    /// Temperature rise in K.
    pub delta_t: f64,
    /// Component temperature in °C.
    pub t: f64,
    /// Fixed-point iterations.
    pub iterations: usize,
    /// Radial build of the winding in m (first layer to last layer).
    pub build: f64,
    /// The layers with their MMF (module documentation).
    pub layers: Vec<LayerMmf>,
    /// Validity warnings (saturation, fit range, B_sat table, temperature-rise range).
    pub warnings: Vec<DesignWarning>,
}

/// Geometry of one layer for the loss and energy integrals.
#[derive(Debug, Clone, Copy)]
struct Layer {
    mmf: LayerMmf,
    /// Turns of the layer (real: section turns / layers).
    n: f64,
    /// Equivalent foil thickness h in m.
    h: f64,
    /// Porosity η.
    eta: f64,
    /// Conductor area of one turn in m².
    a_cu: f64,
}

impl TransformerDesign {
    /// Checks the design: core, material, gap, windings (≥ 1, round or foil, winding 0 with
    /// ratio 1), sections (valid indices, turns adding up, layers fitting the window), ampere
    /// turn balance `|Σ N_k·a_k| ≤ 1e-9·Σ N_k·|a_k|`, overrides.
    pub fn validate(&self) -> Result<()> {
        self.core.validate()?;
        self.material.validate()?;
        check_non_negative("air gap l_g (m)", self.gap.l_g)?;
        if self.gap.l_g >= self.core.l_e {
            return Err(Error::InvalidParameter(format!(
                "air gap l_g = {} m must be < l_e = {} m",
                self.gap.l_g, self.core.l_e
            )));
        }
        if self.windings.is_empty() {
            return Err(Error::InvalidParameter(
                "a transformer needs at least one winding".into(),
            ));
        }
        for (k, w) in self.windings.iter().enumerate() {
            if w.turns == 0 {
                return Err(Error::InvalidParameter(format!(
                    "winding {k}: turns must be ≥ 1"
                )));
            }
            w.conductor.validate()?;
            if matches!(w.conductor, Conductor::Litz { .. }) {
                return Err(Error::Unsupported(format!(
                    "winding {k}: litz wire in the transformer layer model (give an F_R table)"
                )));
            }
            check_positive("winding rho_20 (Ω·m)", w.rho_20)?;
            if !w.alpha_t.is_finite() || !w.current_ratio.is_finite() {
                return Err(Error::InvalidParameter(format!(
                    "winding {k}: alpha_t and current_ratio must be finite"
                )));
            }
        }
        if self.windings[0].current_ratio != 1.0 {
            return Err(Error::InvalidParameter(format!(
                "winding 0 is the reference: current_ratio must be 1, got {}",
                self.windings[0].current_ratio
            )));
        }
        let mut turns = vec![0u64; self.windings.len()];
        for (s, sec) in self.sections.iter().enumerate() {
            let Some(w) = self.windings.get(sec.winding) else {
                return Err(Error::InvalidParameter(format!(
                    "section {s}: winding {} does not exist",
                    sec.winding
                )));
            };
            if sec.turns == 0 || sec.layers == 0 || sec.layers > sec.turns {
                return Err(Error::InvalidParameter(format!(
                    "section {s}: need 1 ≤ layers ≤ turns, got {} layers of {} turns",
                    sec.layers, sec.turns
                )));
            }
            if matches!(w.conductor, Conductor::Foil { .. }) && sec.layers != sec.turns {
                return Err(Error::InvalidParameter(format!(
                    "section {s}: a foil winding has one turn per layer (layers = turns)"
                )));
            }
            check_non_negative("section insulation (m)", sec.insulation)?;
            turns[sec.winding] += u64::from(sec.turns);
        }
        for (k, w) in self.windings.iter().enumerate() {
            if turns[k] != u64::from(w.turns) {
                return Err(Error::InvalidParameter(format!(
                    "winding {k}: its sections hold {} turns, the winding has {}",
                    turns[k], w.turns
                )));
            }
        }
        let net: f64 = self
            .windings
            .iter()
            .map(|w| f64::from(w.turns) * w.current_ratio)
            .sum();
        let scale: f64 = self
            .windings
            .iter()
            .map(|w| f64::from(w.turns) * w.current_ratio.abs())
            .sum();
        if net.abs() > 1e-9 * scale {
            return Err(Error::InvalidParameter(format!(
                "the ampere turns do not balance: Σ N_k·a_k = {net} A-turns per A (the \
                 magnetising current is neglected, so the secondary ratios must be −N_0/N_k \
                 shares)"
            )));
        }
        if self.overrides.ac_factor.len() > self.windings.len() {
            return Err(Error::InvalidParameter(
                "more F_R overrides than windings".into(),
            ));
        }
        for t in self.overrides.ac_factor.iter().flatten() {
            t.validate()?;
        }
        if let Some(l) = self.overrides.l_leak {
            check_positive("override l_leak (H)", l)?;
        }
        Ok(())
    }

    /// The layers of the build with their MMF per ampere of reference current (module
    /// documentation) and the build width in m.
    fn layers(&self) -> Result<(Vec<Layer>, f64)> {
        let sqrt_pi_2 = std::f64::consts::PI.sqrt() / 2.0;
        let h_w = self.core.h_w;
        let mut out = Vec::new();
        let (mut x, mut f) = (0.0, 0.0);
        let mut build = 0.0;
        for (s, sec) in self.sections.iter().enumerate() {
            let w = &self.windings[sec.winding];
            let n = f64::from(sec.turns) / f64::from(sec.layers);
            let tpl = sec.turns.div_ceil(sec.layers);
            let (h, eta, c, gap) = match w.conductor {
                Conductor::Round { d, d_outer } => {
                    if f64::from(tpl) * d_outer > h_w {
                        return Err(Error::InvalidParameter(format!(
                            "section {s}: {tpl} turns of {d_outer} m per layer exceed the \
                             winding height h_w = {h_w} m"
                        )));
                    }
                    let h = sqrt_pi_2 * d;
                    (h, f64::from(tpl) * h / h_w, d_outer, 0.0)
                }
                Conductor::Foil {
                    thickness,
                    width,
                    insulation,
                } => {
                    if width > h_w {
                        return Err(Error::InvalidParameter(format!(
                            "section {s}: foil width {width} m exceeds h_w = {h_w} m"
                        )));
                    }
                    (thickness, width / h_w, thickness, insulation)
                }
                Conductor::Litz { .. } => unreachable!("rejected by validate"),
            };
            for j in 0..sec.layers {
                let fb = f + n * w.current_ratio;
                let m = if fb != f { fb / (fb - f) } else { f64::NAN };
                out.push(Layer {
                    mmf: LayerMmf {
                        winding: sec.winding,
                        x,
                        thickness: c,
                        mmf_inner: f,
                        mmf_outer: fb,
                        m,
                    },
                    n,
                    h,
                    eta,
                    a_cu: w.conductor.a_cu(),
                });
                x += c;
                build = x;
                if j + 1 < sec.layers {
                    x += gap;
                }
                f = fb;
            }
            x += sec.insulation;
        }
        Ok((out, build))
    }

    /// Leakage inductance referred to winding 0 in H (energy model of the module
    /// documentation), without the override.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid design.
    pub fn leakage_inductance(&self) -> Result<f64> {
        self.validate()?;
        let (layers, build) = self.layers()?;
        let x_c = 0.5 * build;
        let ell = |x: f64| self.core.mlt + 2.0 * std::f64::consts::PI * (x - x_c);
        let mut sum = 0.0;
        for (k, l) in layers.iter().enumerate() {
            let (ga, gb) = (l.mmf.mmf_inner, l.mmf.mmf_outer);
            let (x0, x1) = (l.mmf.x, l.mmf.x + l.mmf.thickness);
            let (la, lb) = (ell(x0), ell(x1));
            sum += l.mmf.thickness
                * (la * (3.0 * ga * ga + 2.0 * ga * gb + gb * gb)
                    + lb * (ga * ga + 2.0 * ga * gb + 3.0 * gb * gb))
                / 12.0;
            // Constant-MMF region up to the next layer (foil insulation or section gap).
            if let Some(next) = layers.get(k + 1) {
                let c = next.mmf.x - x1;
                if c > 0.0 {
                    sum += c * gb * gb * 0.5 * (lb + ell(next.mmf.x));
                }
            }
        }
        finite("leakage inductance (H)", MU_0 / self.core.h_w * sum)
    }

    /// Magnetising inductance seen from winding 0 in H (linear reluctance model,
    /// [`crate::passives::magnetizing_inductance`] of the core, material μ_r and gap) without
    /// evaluating the rest of the design.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid design ([`Self::validate`]);
    /// [`Error::NonFinite`] on overflow.
    pub fn magnetizing_inductance(&self) -> Result<f64> {
        self.validate()?;
        self.l_m()
    }

    /// Magnetising inductance seen from winding 0 in H (linear reluctance model).
    fn l_m(&self) -> Result<f64> {
        let path = MagneticPath::from_core(&self.core, self.material.mu_r, &self.gap);
        magnetizing_inductance(&path, self.windings[0].turns)
    }

    /// Evaluates the design at ambient `t_ambient` in °C (module documentation); `fit_range`
    /// adds the Steinmetz fit-range warnings of the material.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for invalid inputs or thermal runaway (above 1000 °C),
    /// [`Error::Unsupported`] for litz windings, [`Error::NoConvergence`] after 200 fixed-point
    /// iterations, [`Error::NonFinite`] on overflow.
    pub fn evaluate(
        &self,
        excitation: &TransformerExcitation,
        t_ambient: f64,
        fit_range: Option<&SteinmetzFitRange>,
    ) -> Result<TransformerDesignResult> {
        self.validate()?;
        excitation.validate()?;
        check_t_j(t_ambient)?;
        if let Some(r) = fit_range {
            r.validate()?;
        }
        let (layers, build) = self.layers()?;
        let l_leak = match self.overrides.l_leak {
            Some(l) => l,
            None => self.leakage_inductance()?,
        };
        let l_m = self.l_m()?;
        let core = &self.core;
        let n0_ae = f64::from(self.windings[0].turns) * core.a_e;
        let st = &self.material.steinmetz;
        let f = excitation.f();
        let (b_peak, p_v_ref, flux) = core_flux(st, excitation, n0_ae)?;
        let spectrum = excitation.current_spectrum()?;
        let coef = mclyman_surface_coefficient();
        let mut t = t_ambient;
        let mut iterations = 0;
        let windings = loop {
            iterations += 1;
            let w = self.winding_losses(&layers, &spectrum, t)?;
            let c_t = steinmetz_t_factor(self.material.steinmetz_t.as_ref(), t)?;
            let p = p_v_ref * c_t * core.v_e + w.iter().map(|r| r.p).sum::<f64>();
            let t_new = t_ambient + coef * (p / core.a_surface).powf(MCLYMAN_EXPONENT);
            if !t_new.is_finite() || t_new > T_RUNAWAY {
                return Err(Error::InvalidParameter(format!(
                    "transformer design: thermal runaway, the McLyman surface temperature \
                     exceeds {T_RUNAWAY} °C (P = {p:.4e} W on A_t = {:.4e} m²)",
                    core.a_surface
                )));
            }
            let done = (t_new - t).abs() <= 1e-9 * (1.0 + t_new.abs());
            t = t_new;
            if done {
                break self.winding_losses(&layers, &spectrum, t)?;
            }
            if iterations >= 200 {
                return Err(Error::NoConvergence { iterations });
            }
        };
        let c_t = steinmetz_t_factor(self.material.steinmetz_t.as_ref(), t)?;
        let p_v_core = finite("core-loss density (W/m³)", p_v_ref * c_t)?;
        let p_core = finite("core loss (W)", p_v_core * core.v_e)?;
        let p_winding: f64 = windings.iter().map(|w| w.p).sum();
        let b_sat = self.material.b_sat_at(t)?;
        let mut warnings: Vec<DesignWarning> = Vec::new();
        let loss = |warning: LossWarning| DesignWarning::Loss { warning };
        warnings.extend(saturation_warning(b_peak, b_sat)?.map(loss));
        if let Some(range) = fit_range {
            let fit = match flux {
                Flux::Sine => range.check(f, b_peak, t)?,
                Flux::Corners(ref ts, ref bs) => {
                    range.check_piecewise_linear(1.0 / f, ts, bs, t)?
                }
            };
            warnings.extend(fit.into_iter().map(loss));
        }
        if self.material.b_sat_outside_table(t) {
            let p = &self.material.b_sat;
            warnings.push(DesignWarning::BsatOutsideTable {
                t,
                t_min: p[0].t,
                t_max: p[p.len() - 1].t,
            });
        }
        if t - t_ambient > MCLYMAN_DELTA_T_MAX {
            warnings.push(DesignWarning::TemperatureRiseAboveModelRange {
                delta_t: t - t_ambient,
                delta_t_max: MCLYMAN_DELTA_T_MAX,
            });
        }
        Ok(TransformerDesignResult {
            l_m,
            l_leak,
            b_peak,
            b_sat,
            saturation_margin: 1.0 - b_peak / b_sat,
            p_v_core,
            p_core,
            c_t,
            windings,
            p_winding,
            p_total: p_core + p_winding,
            delta_t: t - t_ambient,
            t,
            iterations,
            build,
            layers: layers.iter().map(|l| l.mmf).collect(),
            warnings,
        })
    }

    /// Copper losses per winding at temperature `t` in °C.
    fn winding_losses(
        &self,
        layers: &[Layer],
        spectrum: &CurrentSpectrum,
        t: f64,
    ) -> Result<Vec<TransformerWindingResult>> {
        let mlt = self.core.mlt;
        let i_ac_sq: f64 = spectrum.i_rms.iter().map(|i| i * i).sum::<f64>() + spectrum.tail_rms_sq;
        let mut out = Vec::with_capacity(self.windings.len());
        for (k, w) in self.windings.iter().enumerate() {
            let rho = resistivity(w.rho_20, w.alpha_t, t)?;
            let a = w.current_ratio;
            let a_cu = w.conductor.a_cu();
            let r_dc = finite("winding R_dc (Ω)", rho * f64::from(w.turns) * mlt / a_cu)?;
            let i_1 = a.abs() * spectrum.i_rms.first().copied().unwrap_or(0.0);
            let i_rms = (a * a * (spectrum.i_dc * spectrum.i_dc + i_ac_sq)).sqrt();
            let (p, p_1, extrapolated) =
                match self.overrides.ac_factor.get(k).and_then(|t| t.as_ref()) {
                    Some(table) => {
                        let wr = WindingResistance {
                            r_dc_20: w.rho_20 * f64::from(w.turns) * mlt / a_cu,
                            alpha_t: w.alpha_t,
                            ac_factor: AcResistanceFactor::Table(table.clone()),
                        };
                        let scaled = CurrentSpectrum {
                            f_0: spectrum.f_0,
                            i_dc: a * spectrum.i_dc,
                            i_rms: spectrum.i_rms.iter().map(|i| a.abs() * i).collect(),
                            tail_rms_sq: a * a * spectrum.tail_rms_sq,
                        };
                        let l = wr.loss(&scaled, t)?;
                        let (f_r1, _) = wr.f_r(spectrum.f_0, t)?;
                        (l.p, r_dc * i_1 * i_1 * f_r1, l.extrapolated)
                    }
                    None => {
                        let mut p = r_dc * a * a * spectrum.i_dc * spectrum.i_dc;
                        let mut p_1 = 0.0;
                        let mut last = 0.0;
                        for (n, &i_n) in spectrum.i_rms.iter().enumerate() {
                            let f_n = spectrum.f_0 * (n + 1) as f64;
                            let delta_skin = (rho / (std::f64::consts::PI * f_n * MU_0)).sqrt();
                            // Loss per A² of reference current summed over this winding's layers.
                            let mut per_a2 = 0.0;
                            for l in layers.iter().filter(|l| l.mmf.winding == k) {
                                let delta = l.eta.sqrt() * l.h / delta_skin;
                                let r_l = rho * mlt / (l.a_cu * l.n);
                                per_a2 += r_l
                                    * dowell_layer_loss(l.mmf.mmf_inner, l.mmf.mmf_outer, delta)?;
                            }
                            p += per_a2 * i_n * i_n;
                            if n == 0 {
                                p_1 = per_a2 * i_n * i_n;
                            }
                            last = per_a2;
                        }
                        p += last * spectrum.tail_rms_sq;
                        (finite("winding loss (W)", p)?, p_1, false)
                    }
                };
            let f_r_fundamental = if i_1 > 0.0 {
                p_1 / (r_dc * i_1 * i_1)
            } else {
                1.0
            };
            out.push(TransformerWindingResult {
                r_dc,
                i_rms,
                f_r_fundamental,
                p,
                extrapolated,
            });
        }
        Ok(out)
    }
}

/// Flux waveform of the core-loss model.
enum Flux {
    Sine,
    /// Corner times in s and flux densities in T of the trapezoid (one period).
    Corners(Vec<f64>, Vec<f64>),
}

/// Peak flux density in T, loss density in W/m³ (without c_T) and the waveform.
fn core_flux(
    st: &SteinmetzParams,
    excitation: &TransformerExcitation,
    n0_ae: f64,
) -> Result<(f64, f64, Flux)> {
    match *excitation {
        TransformerExcitation::Sine { f, v_rms, .. } => {
            let b = std::f64::consts::SQRT_2 * v_rms / (2.0 * std::f64::consts::PI * f * n0_ae);
            let b = finite("peak flux density (T)", b)?;
            Ok((b, st.p_v_sine(f, b)?, Flux::Sine))
        }
        TransformerExcitation::Rectangular { f, v, duty, .. } => {
            let db = finite("flux swing (T)", v * duty / (2.0 * f * n0_ae))?;
            let p = 1.0 / f;
            let (h, on) = (0.5 * p, 0.5 * duty * p);
            let (ts, bs) = if duty >= 1.0 {
                (vec![0.0, h], vec![-0.5 * db, 0.5 * db])
            } else {
                (
                    vec![0.0, on, h, h + on],
                    vec![-0.5 * db, 0.5 * db, 0.5 * db, -0.5 * db],
                )
            };
            let p_v = st.p_v_piecewise_linear(p, &ts, &bs)?;
            Ok((0.5 * db, p_v, Flux::Corners(ts, bs)))
        }
    }
}
