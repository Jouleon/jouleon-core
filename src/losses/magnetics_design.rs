//! Magnetics designer (V20-CORE-02): from core shape, material and winding to inductance, flux
//! densities, losses and temperature rise of an inductor, and a turns / air-gap proposal for a
//! target inductance.
//!
//! The loss models are the ones of [`super::magnetics`]: iGSE core loss
//! ([`SteinmetzParams`]), winding loss with the copper temperature coefficient and the AC
//! factor F_R(f) from Dowell 1966 ([`dowell_factor`] through [`WindingResistance`]) or from a
//! table ([`AcFactorTable`], e.g. a 2D field sweep of `jouleon-fem2d`). This module adds the
//! geometry, the reluctance model, the winding layout and the thermal model.
//!
//! # Reluctance model
//!
//! A linear core (relative permeability μ_r) with effective length l_e, cross-section A_e and a
//! total air gap l_g in the magnetic path (Erickson & Maksimović, *Fundamentals of Power
//! Electronics*, 3rd ed., chapter "Basic Magnetics Theory", magnetic circuits):
//!
//! ```text
//! R_core = (l_e − l_g) / (μ0 · μ_r · A_e)        (gap cut out of the core path)
//! R_gap  = l_g / (μ0 · F · A_e)                  (F: fringing factor, 1 when switched off)
//! L      = N² / (R_core + R_gap),   A_L = L / N²
//! B(t)   = L · i(t) / (N · A_e)                  (flux linkage λ = L·i = N·A_e·B)
//! ```
//!
//! # Permeability roll-off (DC bias)
//!
//! With [`DesignMaterial::mu_bias`] the core is non-linear: the incremental permeability falls
//! with the core field strength, μ_Δ(H) = μ_r·ratio(|H|) ([`PermeabilityBias`]), and the
//! single-valued curve B(H) = μ0·μ_r·∫₀^H ratio dh replaces B = μ0·μ_r·H. The core field at a
//! winding current i follows from the magnetic circuit (Ampère's law with the gap)
//!
//! ```text
//! N·i = H·(l_e − l_g) + B(H)·l_g/(μ0·F)
//! ```
//!
//! solved for H by bisection (monotone). The flux densities of the result (B_dc, ΔB = B(i_max)
//! − B(i_min), B̂) come from this curve and the core loss uses ΔB. The excitation imposes the
//! current, so a lower L lowers ΔB and the core loss of that current; in a converter the
//! voltage is imposed and the ripple grows by L_0/L_secant instead, so a design whose
//! [`MagneticDesignResult::l_secant`] is below the inductance its operating point assumes
//! underestimates the core loss by about (L_secant/L)^β; the designer warns when μ at the
//! peak current falls below half of μ_r ([`DesignWarning::PermeabilityDrop`]). The proposal requires
//! `l_dc ≥ L_target` (gapped cores: the gap is re-solved). [`MagneticDesignResult::l_dc`] is the incremental
//! inductance N·A_e·dB/di at I_dc (small-signal), [`MagneticDesignResult::l_secant`] the secant
//! N·A_e·ΔB/ΔI over the swing; [`Reluctance::l`] stays the initial inductance. Limitation: the
//! curve is the anhysteretic, reversible one of the catalogue (DC bias curves are measured with
//! a small AC signal), minor loops are not modelled. An inductance override
//! ([`FieldSolverOverrides::inductance`]) keeps the design linear.
//!
//! # Core-loss temperature and bias factors
//!
//! The loss density is `P_v = P_v,iGSE · k_bias(H_dc) · c_T(T)` with the optional measured bias
//! factor [`DcBiasLossFactor`] (Mühlethaler et al., IEEE TPEL 27(2), 2012) and the temperature
//! polynomial [`SteinmetzTemperature`] evaluated at the component temperature inside the
//! temperature fixed point.
//!
//! # Fringing factor
//!
//! McLyman, *Transformer and Inductor Design Handbook*, 3rd ed. (Marcel Dekker 2004), chapter 8
//! (fringing flux of a gapped inductor):
//!
//! ```text
//! F = 1 + (l_g / √A_e) · ln(2·G / l_g)
//! ```
//!
//! with G the window length (here the window height `h_w` of [`CoreGeometry`]). McLyman states
//! it with l_g and G in cm and A_c in cm²; every term is a ratio of lengths, so the formula is
//! the same in SI (m, m²). McLyman applies F to the whole inductance; here it widens the gap
//! cross-section only (the core reluctance has no fringing), which equals McLyman's form when
//! l_e/μ_r ≪ l_g. The formula is used for 0 < l_g ≤ 2·G (F ≥ 1).
//!
//! McLyman's G is the window length of a cut core (EE, UI, C core): the height of the window
//! along the gapped leg, over which the fringing flux spreads into the winding window. A toroid
//! has no such leg; [`CoreGeometry::toroid`] stores the inner circumference 2π·r1 as `h_w`
//! (correct for the layer layout) and the fringing factor then uses G = 2π·r1, which is an
//! assumption outside McLyman's derivation and tends to overstate F (G is several times the
//! core height). Switch fringing off for a gapped toroid (or use a field-solver inductance,
//! [`FieldSolverOverrides::inductance`]).
//!
//! # Winding layout (Dowell equivalent foil)
//!
//! Dowell 1966 (IEE Proc. 113(8), sec. 5) replaces a layer of round conductors of diameter d by
//! a foil of the same copper area per turn, thickness h = (√π/2)·d, and the porosity
//! η = n_l·h / h_w (n_l turns per layer, h_w window height). Litz wire of n_s strands of
//! diameter d_s follows Bartoli, Noferi, Reatti, Kazimierczuk, "Modeling litz-wire winding
//! losses in high-frequency power inductors", IEEE PESC 1996: each bundle layer counts as
//! √n_s strand layers of h = (√π/2)·d_s with porosity η = n_l·√n_s·h / h_w (an approximation;
//! a measured or field-solver F_R table is better for litz). The equivalent layer count
//! m = layers·√n_s is used as a real number ([`dowell_factor_real`]; Dowell's eq. (16) holds
//! for real m), not rounded. A foil of thickness t and width w has h = t, η = w/h_w and one
//! turn per layer.
//!
//! # Temperature rise
//!
//! Natural convection and radiation from the surface of the wound component, McLyman 3rd ed.,
//! chapter 6 (temperature rise from the surface dissipation ψ = P_Σ/A_t, P_Σ the total loss):
//!
//! ```text
//! ΔT = 450 · ψ^0.826      (ΔT in °C (= K), ψ in W/cm²)
//! ΔT = 450 · (10⁻⁴)^0.826 · ψ_SI^0.826 ≈ 0.2235 · ψ_SI^0.826    (ψ_SI in W/m²)
//! ```
//!
//! The winding and core share one temperature T = T_amb + ΔT; the copper loss depends on it
//! through ρ(T) and the result is the fixed point of T = T_amb + ΔT(P_core + P_cu(T)).
//!
//! # Validity warnings
//!
//! [`MagneticDesign::evaluate`] computes every value and lists in
//! [`MagneticDesignResult::warnings`] where a model is used outside its validity
//! ([`DesignWarning`]): DC bias above half the AC swing and B̂ above B_sat(T)
//! ([`dc_bias_warnings`]: Steinmetz / iGSE parameters are fitted to unbiased excitation,
//! Mühlethaler et al., IEEE TPEL 27(2), 2012; not raised when the material has a measured
//! [`DcBiasLossFactor`]), a permeability drop below [`PERMEABILITY_DROP_WARNING`] at the peak, the operating point outside the material's
//! Steinmetz fit range when one is given ([`MagneticDesign::evaluate_with_fit_range`],
//! [`DesignLimits::fit_range`]), a temperature outside the B_sat(T)
//! table (the end value is held, which is not conservative for ferrite whose B_sat keeps
//! falling with T), and a temperature rise above [`MCLYMAN_DELTA_T_MAX`].

use serde::{Deserialize, Serialize};

use super::igbt::{check_finite, check_non_negative, check_positive, check_t_j};
#[cfg(doc)]
use super::magnetics::dowell_factor_real;
use super::magnetics::{
    check_dcm_fractions, steinmetz_t_factor, triangle_current_spectrum, AcFactorTable,
    AcResistanceFactor, CurrentSpectrum, DowellWinding, SteinmetzParams, SteinmetzTemperature,
    WindingResistance, MU_0,
};
use super::validity::{dc_bias_warnings, saturation_warning, LossWarning, SteinmetzFitRange};
use super::waveform::periodic_current_spectrum;
use crate::{Error, Result};

/// Number of harmonics of a triangular current in the winding-loss sum of
/// [`MagneticDesign::evaluate`]; the rest is charged as the exact Parseval tail
/// ([`triangle_current_spectrum`]).
pub const DESIGN_HARMONICS: usize = 64;

/// Coefficient of McLyman's surface temperature-rise model in SI form, K·(W/m²)^(−0.826):
/// `450 · (10⁻⁴)^0.826` (McLyman 3rd ed., chapter 6; see the module documentation).
pub fn mclyman_surface_coefficient() -> f64 {
    450.0 * 1e-4f64.powf(MCLYMAN_EXPONENT)
}

/// Exponent of McLyman's surface temperature-rise model ΔT ∝ ψ^0.826 (dimensionless).
pub const MCLYMAN_EXPONENT: f64 = 0.826;

/// Ratio μ_Δ/μ_r at the peak current below which [`DesignWarning::PermeabilityDrop`] is raised
/// (dimensionless). 0.5 is an engineering rule of thumb (powder-core makers design for
/// 50…80 % of the initial permeability at full load), not a literature limit.
pub const PERMEABILITY_DROP_WARNING: f64 = 0.5;

/// Temperature above which the fixed point of [`MagneticDesign::evaluate`] is reported as
/// thermal runaway, in °C.
const T_RUNAWAY: f64 = 1000.0;

/// Largest temperature rise in K for which [`MagneticDesign::evaluate`] reports McLyman's
/// surface model without a [`DesignWarning::TemperatureRiseAboveModelRange`].
///
/// McLyman's ΔT = 450·ψ^0.826 (3rd ed., chapter 6) is an empirical fit of natural convection
/// and radiation from wound components at the usual rises of transformers and inductors (the
/// handbook's design examples use 25 … 50 °C, its curve is drawn up to about 100 °C). Above
/// that the fit is extrapolated, and the insulation and ferrite limits are passed anyway. The
/// value 100 K is an engineering threshold (physics review of issue #201), not a literature
/// limit.
pub const MCLYMAN_DELTA_T_MAX: f64 = 100.0;

/// A validity warning of [`MagneticDesign::evaluate`]: the value was computed, but a model was
/// used outside its stated range (module documentation, "Validity warnings").
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DesignWarning {
    /// A warning of the loss models: DC bias not modelled or B̂ above B_sat
    /// ([`dc_bias_warnings`], with B_dc and ΔB = 2·[`MagneticDesignResult::b_ac`] in T and
    /// B_sat(T)), or the operating point outside the material's Steinmetz fit range
    /// ([`SteinmetzFitRange::check`] for a sine, [`SteinmetzFitRange::check_triangle`] for a
    /// triangle; temperature = component temperature in °C).
    Loss {
        /// The loss-model warning (units as documented on [`LossWarning`]).
        warning: LossWarning,
    },
    /// The component temperature `t` in °C lies outside the B_sat(T) table `t_min` … `t_max`
    /// (°C) of the material; B_sat is held at the end value ([`DesignMaterial::b_sat_at`]).
    /// Above the table this is not conservative for ferrites, whose B_sat keeps falling with T.
    BsatOutsideTable {
        /// Component temperature in °C.
        t: f64,
        /// Lowest temperature of the table in °C.
        t_min: f64,
        /// Highest temperature of the table in °C.
        t_max: f64,
    },
    /// The incremental permeability at the peak current has dropped to `ratio`·μ_r (below
    /// [`PERMEABILITY_DROP_WARNING`]): the inductance at the peak is far below its initial value
    /// and the ripple grows; check the design against saturation.
    PermeabilityDrop {
        /// μ_Δ/μ_r at the peak current (dimensionless).
        ratio: f64,
    },
    /// The temperature rise `delta_t` in K exceeds `delta_t_max` in K
    /// ([`MCLYMAN_DELTA_T_MAX`]): McLyman's surface model is extrapolated.
    TemperatureRiseAboveModelRange {
        /// Temperature rise above ambient in K.
        delta_t: f64,
        /// Validity limit of the model in K.
        delta_t_max: f64,
    },
}

fn finite(name: &str, x: f64) -> Result<f64> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(Error::NonFinite(name.into()))
    }
}

/// Geometry of a magnetic core (effective parameters after IEC 60205) and its winding window.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CoreGeometry {
    /// Effective cross-section A_e in m². Range: finite, > 0.
    pub a_e: f64,
    /// Effective magnetic path length l_e in m. Range: finite, > 0.
    pub l_e: f64,
    /// Effective volume V_e in m³ (core loss P = P_v·V_e). Range: finite, > 0.
    pub v_e: f64,
    /// Winding window area A_w in m². Range: finite, > 0.
    pub a_w: f64,
    /// Window height h_w in m: the length along which the turns of one layer are placed (bobbin
    /// breadth), also the window length G of the fringing factor. Range: finite, > 0.
    pub h_w: f64,
    /// Mean length per turn MLT in m. Range: finite, > 0.
    pub mlt: f64,
    /// Surface area A_t of the wound component in m² that dissipates heat (temperature-rise
    /// model). Range: finite, > 0.
    pub a_surface: f64,
}

impl CoreGeometry {
    /// Checks the ranges stated on the fields; [`Error::InvalidParameter`] names the first bad
    /// one.
    pub fn validate(&self) -> Result<()> {
        check_positive("core a_e (m²)", self.a_e)?;
        check_positive("core l_e (m)", self.l_e)?;
        check_positive("core v_e (m³)", self.v_e)?;
        check_positive("core a_w (m²)", self.a_w)?;
        check_positive("core h_w (m)", self.h_w)?;
        check_positive("core mlt (m)", self.mlt)?;
        check_positive("core a_surface (m²)", self.a_surface)
    }

    /// Toroid of rectangular cross-section with outer diameter `d_outer`, inner diameter
    /// `d_inner` and height `height`, all in m (finite, > 0, `d_outer > d_inner`).
    ///
    /// Effective parameters from the core constants of IEC 60205:2016 for a toroid
    /// (r1 = d_inner/2, r2 = d_outer/2, h = height):
    ///
    /// ```text
    /// C1 = Σ l/A  = 2π / (h · ln(r2/r1))
    /// C2 = Σ l/A² = 2π · (1/r1 − 1/r2) / (h² · ln³(r2/r1))
    /// l_e = C1²/C2,  A_e = C1/C2,  V_e = l_e · A_e
    /// ```
    ///
    /// Window: A_w = π·r1², h_w = 2π·r1 (inner circumference, one layer around the hole), MLT
    /// of a tight single layer = 2·h + 2·(r2 − r1) (wire build neglected), surface of the bare
    /// core A_t = 2π·(r2² − r1²) + 2π·(r1 + r2)·h.
    ///
    /// The fringing factor also takes `h_w` as McLyman's window length G, which is defined for
    /// the window along the gapped leg of a cut core, not for a toroid (module documentation,
    /// "Fringing factor"): leave fringing off ([`AirGap::fringing`] = `false`) for a gapped
    /// toroid.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for inputs outside the stated ranges.
    pub fn toroid(d_outer: f64, d_inner: f64, height: f64) -> Result<Self> {
        use std::f64::consts::PI;
        check_positive("toroid d_outer (m)", d_outer)?;
        check_positive("toroid d_inner (m)", d_inner)?;
        check_positive("toroid height (m)", height)?;
        if d_outer <= d_inner {
            return Err(Error::InvalidParameter(format!(
                "toroid d_outer = {d_outer} m must be > d_inner = {d_inner} m"
            )));
        }
        let (r1, r2, h) = (0.5 * d_inner, 0.5 * d_outer, height);
        let ln = (r2 / r1).ln();
        let c1 = 2.0 * PI / (h * ln);
        let c2 = 2.0 * PI * (1.0 / r1 - 1.0 / r2) / (h * h * ln.powi(3));
        let l_e = finite("toroid l_e (m)", c1 * c1 / c2)?;
        let a_e = finite("toroid a_e (m²)", c1 / c2)?;
        let g = Self {
            a_e,
            l_e,
            v_e: l_e * a_e,
            a_w: PI * r1 * r1,
            h_w: 2.0 * PI * r1,
            mlt: 2.0 * h + 2.0 * (r2 - r1),
            a_surface: 2.0 * PI * (r2 * r2 - r1 * r1) + 2.0 * PI * (r1 + r2) * h,
        };
        g.validate()?;
        Ok(g)
    }
}

/// One point of the saturation flux density table B_sat(T).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BsatPoint {
    /// Core temperature in °C. Range: finite, > −273.15.
    pub t: f64,
    /// Saturation flux density at `t` in T. Range: finite, > 0.
    pub b_sat: f64,
}

/// Magnetic properties of a core material for the designer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignMaterial {
    /// Initial relative permeability μ_r (dimensionless; the roll-off with DC bias is
    /// [`Self::mu_bias`]). Range: finite, ≥ 1.
    pub mu_r: f64,
    /// Saturation flux density over core temperature: at least one point, temperatures
    /// strictly increasing. Linear interpolation, constant beyond the end points.
    pub b_sat: Vec<BsatPoint>,
    /// Steinmetz parameters (k in W/m³ with f in Hz and B̂ in T).
    pub steinmetz: SteinmetzParams,
    /// Drop of the incremental permeability with the core field strength (DC bias), μ_Δ(H) =
    /// μ_r · ratio(H); `None`: linear core (μ_r at every field strength). Module
    /// documentation, "Permeability roll-off".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mu_bias: Option<PermeabilityBias>,
    /// Temperature factor of the core loss, `P_v(T) = P_v · c_T(T)`; `None`: c_T = 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steinmetz_t: Option<SteinmetzTemperature>,
    /// Measured factor of the core loss over the DC field strength (k_i·k_bias(H_dc));
    /// `None`: DC bias does not change the loss density (warned).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bias_loss: Option<DcBiasLossFactor>,
}

impl DesignMaterial {
    /// A linear material without roll-off, temperature or bias loss factor.
    pub fn linear(mu_r: f64, b_sat: Vec<BsatPoint>, steinmetz: SteinmetzParams) -> Self {
        Self {
            mu_r,
            b_sat,
            steinmetz,
            mu_bias: None,
            steinmetz_t: None,
            bias_loss: None,
        }
    }

    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        check_finite("material mu_r", self.mu_r)?;
        if self.mu_r < 1.0 {
            return Err(Error::InvalidParameter(format!(
                "material mu_r must be ≥ 1, got {}",
                self.mu_r
            )));
        }
        check_bsat_table(&self.b_sat)?;
        if let Some(b) = &self.mu_bias {
            b.validate()?;
        }
        if let Some(st) = &self.steinmetz_t {
            st.validate()?;
        }
        if let Some(k) = &self.bias_loss {
            k.validate()?;
        }
        self.steinmetz.validate()
    }

    /// `true` when the core temperature `t` in °C lies outside the temperature range of the
    /// [`Self::b_sat`] table (where [`Self::b_sat_at`] holds the end value). A one-point table
    /// covers only its own temperature.
    pub fn b_sat_outside_table(&self, t: f64) -> bool {
        match (self.b_sat.first(), self.b_sat.last()) {
            (Some(lo), Some(hi)) => t < lo.t || t > hi.t,
            _ => true,
        }
    }

    /// Saturation flux density in T at core temperature `t` in °C: linear interpolation of
    /// [`Self::b_sat`], the end value outside the table (see [`Self::b_sat_outside_table`];
    /// held constant, which is not conservative above the table for ferrite).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid material or temperature.
    pub fn b_sat_at(&self, t: f64) -> Result<f64> {
        self.validate()?;
        b_sat_at(&self.b_sat, t)
    }
}

/// Number of Simpson panels of [`PermeabilityBias::b`] for a roll-off exponent other than 2.
const ROLLOFF_SIMPSON_PANELS: usize = 512;

/// Roll-off of the incremental permeability with the core field strength H (DC bias):
/// `μ_Δ(H) = μ_r · ratio(|H|)`, `ratio(0) = 1`, non-increasing. Module documentation,
/// "Permeability roll-off".
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PermeabilityBias {
    /// `ratio(H) = 1 / (1 + (|H|/h_half)^exponent)`: the catalogue fit
    /// `%μ = 1/(a + b·H^c)` of powder-core manufacturers (e.g. Magnetics Inc., powder core
    /// catalogue, "DC bias" curve fits, H in Oe) normalised to `a = 0.01`, so
    /// `h_half = (a/b)^(1/c)` in Oe × 1000/(4π) A/m per Oe and `exponent = c`.
    Rolloff {
        /// Field strength where μ has dropped to half, in A/m. Range: finite, > 0.
        h_half: f64,
        /// Exponent c (dimensionless). Range: finite, > 0.
        exponent: f64,
    },
    /// Tabulated `ratio(H)`: field strengths `h` in A/m (finite, ≥ 0, strictly increasing,
    /// starting at 0) and ratios (finite, in (0, 1], non-increasing, `ratio[0] = 1`); linear
    /// between the points, the last ratio held above the table.
    Table {
        /// Field strengths in A/m.
        h: Vec<f64>,
        /// μ_Δ/μ_r at `h` (dimensionless).
        ratio: Vec<f64>,
    },
}

/// Points of the table of [`PermeabilityBias::from_saturation`] (count).
const SATURATION_POINTS: usize = 200;

impl PermeabilityBias {
    /// Roll-off of a material with the initial relative permeability `mu_r` (finite, > 1) that is known
    /// only by its saturation flux density `b_sat` in T (finite, > 0), e.g. a ferrite:
    /// B(H) = μ0·H + B_sat·tanh((μ_r − 1)·μ0·H/B_sat), so that
    /// ratio(H) = (1 + (μ_r − 1)/cosh²((μ_r − 1)·μ0·H/B_sat))/μ_r, down to 1/μ_r (air) in full
    /// saturation. The hyperbolic tangent is the
    /// Brillouin function of the spin ½, a common shape for a magnetisation curve without hysteresis;
    /// the bend of a real material can be softer. With an air gap the knee
    /// of the inductance depends on `b_sat` and hardly on this shape.
    ///
    /// Errors: [`Error::InvalidParameter`] for values outside these ranges.
    pub fn from_saturation(mu_r: f64, b_sat: f64) -> Result<Self> {
        check_positive("saturation flux density (T)", b_sat)?;
        if !(mu_r.is_finite() && mu_r > 1.0) {
            return Err(Error::InvalidParameter(format!(
                "relative permeability must be finite and > 1, got {mu_r}"
            )));
        }
        let chi = mu_r - 1.0;
        // At the end of the table 1/cosh² is so small that χ/cosh² is 10⁻⁶ of 1.
        let x_max = (4.0e6 * chi.max(1.0)).ln() / 2.0;
        let (mut h, mut ratio) = (Vec::new(), Vec::new());
        for k in 0..=SATURATION_POINTS {
            let x = x_max * k as f64 / SATURATION_POINTS as f64;
            h.push(x * b_sat / (chi * MU_0));
            ratio.push((1.0 + chi / x.cosh().powi(2)) / mu_r);
        }
        ratio[0] = 1.0;
        let bias = PermeabilityBias::Table { h, ratio };
        bias.validate()?;
        Ok(bias)
    }

    /// Checks the ranges stated on the variants.
    pub fn validate(&self) -> Result<()> {
        match self {
            PermeabilityBias::Rolloff { h_half, exponent } => {
                check_positive("permeability roll-off h_half (A/m)", *h_half)?;
                check_positive("permeability roll-off exponent", *exponent)
            }
            PermeabilityBias::Table { h, ratio } => {
                if h.is_empty() || h.len() != ratio.len() {
                    return Err(Error::InvalidParameter(format!(
                        "permeability table needs equal, non-zero lengths, got {} and {}",
                        h.len(),
                        ratio.len()
                    )));
                }
                if h[0] != 0.0 || ratio[0] != 1.0 {
                    return Err(Error::InvalidParameter(
                        "permeability table must start at H = 0 A/m with ratio 1".into(),
                    ));
                }
                for (&x, &r) in h.iter().zip(ratio) {
                    check_non_negative("permeability table H (A/m)", x)?;
                    if !(r.is_finite() && r > 0.0 && r <= 1.0) {
                        return Err(Error::InvalidParameter(format!(
                            "permeability table ratio must be in (0, 1], got {r}"
                        )));
                    }
                }
                if h.windows(2).any(|w| w[1] <= w[0]) || ratio.windows(2).any(|w| w[1] > w[0]) {
                    return Err(Error::InvalidParameter(
                        "permeability table: H strictly increasing, ratio non-increasing".into(),
                    ));
                }
                Ok(())
            }
        }
    }

    /// `μ_Δ/μ_r` at the field strength `h` in A/m (finite; the sign is ignored).
    pub fn ratio(&self, h: f64) -> f64 {
        let h = h.abs();
        match self {
            PermeabilityBias::Rolloff { h_half, exponent } => {
                1.0 / (1.0 + (h / h_half).powf(*exponent))
            }
            PermeabilityBias::Table { h: hs, ratio } => {
                let n = hs.len();
                if h >= hs[n - 1] {
                    return ratio[n - 1];
                }
                let k = hs.partition_point(|&x| x <= h) - 1;
                let w = (h - hs[k]) / (hs[k + 1] - hs[k]);
                ratio[k] * (1.0 - w) + ratio[k + 1] * w
            }
        }
    }

    /// Flux density in T of the single-valued curve `B(H) = μ0·μ_r·∫₀^H ratio(h) dh` for the
    /// initial relative permeability `mu_r` and the field strength `h` in A/m (odd in H).
    /// Closed form `μ0·μ_r·h_half·atan(H/h_half)` for the roll-off with exponent 2, exact
    /// trapezoids for the table, composite Simpson (512 panels) otherwise.
    pub fn b(&self, mu_r: f64, h: f64) -> f64 {
        let sign = h.signum();
        let x = h.abs();
        let integral = match self {
            PermeabilityBias::Rolloff { h_half, exponent } if *exponent == 2.0 => {
                h_half * (x / h_half).atan()
            }
            PermeabilityBias::Rolloff { .. } => {
                let n = ROLLOFF_SIMPSON_PANELS;
                let dx = x / n as f64;
                let mut sum = self.ratio(0.0) + self.ratio(x);
                for k in 1..n {
                    let w = if k % 2 == 1 { 4.0 } else { 2.0 };
                    sum += w * self.ratio(k as f64 * dx);
                }
                sum * dx / 3.0
            }
            PermeabilityBias::Table { h: hs, ratio } => {
                let mut acc = 0.0;
                let mut prev = (0.0, 1.0);
                for (&hk, &rk) in hs.iter().zip(ratio).skip(1) {
                    if hk >= x {
                        let r = self.ratio(x);
                        acc += 0.5 * (prev.1 + r) * (x - prev.0);
                        prev = (x, r);
                        break;
                    }
                    acc += 0.5 * (prev.1 + rk) * (hk - prev.0);
                    prev = (hk, rk);
                }
                if x > prev.0 {
                    acc += prev.1 * (x - prev.0);
                }
                acc
            }
        };
        sign * MU_0 * mu_r * integral
    }
}

/// Measured multiplier of the core-loss density over the DC field strength of the core
/// (Mühlethaler, Biela, Kolar, Ecklebe, "Core losses under the DC bias condition based on
/// Steinmetz parameters", IEEE TPEL 27(2), 2012: the Steinmetz premagnetisation graph). Only
/// the coefficient changes, `k_i → k_i·k_bias(H_dc)`; α and β are kept (a simplification of
/// the SPG, where β also changes). Linear between the points, end values held.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DcBiasLossFactor {
    /// DC field strengths in A/m (finite, ≥ 0, strictly increasing, at least one).
    pub h_dc: Vec<f64>,
    /// Loss factors at `h_dc` (dimensionless, finite, > 0; 1 at H_dc = 0).
    pub factor: Vec<f64>,
}

impl DcBiasLossFactor {
    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        if self.h_dc.is_empty() || self.h_dc.len() != self.factor.len() {
            return Err(Error::InvalidParameter(format!(
                "bias loss table needs equal, non-zero lengths, got {} and {}",
                self.h_dc.len(),
                self.factor.len()
            )));
        }
        for (&h, &k) in self.h_dc.iter().zip(&self.factor) {
            check_non_negative("bias loss H_dc (A/m)", h)?;
            check_positive("bias loss factor", k)?;
        }
        if self.h_dc.windows(2).any(|w| w[1] <= w[0]) {
            return Err(Error::InvalidParameter(
                "bias loss H_dc must be strictly increasing".into(),
            ));
        }
        Ok(())
    }

    /// The factor at the DC field strength `h_dc` in A/m (sign ignored).
    pub fn at(&self, h_dc: f64) -> f64 {
        let h = h_dc.abs();
        let (x, y) = (&self.h_dc, &self.factor);
        let n = x.len();
        if h <= x[0] {
            return y[0];
        }
        if h >= x[n - 1] {
            return y[n - 1];
        }
        let k = x.partition_point(|&v| v <= h) - 1;
        let w = (h - x[k]) / (x[k + 1] - x[k]);
        y[k] * (1.0 - w) + y[k + 1] * w
    }
}

/// Checks a B_sat(T) table: at least one point, temperatures in °C (> −273.15) strictly
/// increasing, B_sat in T finite and > 0.
fn check_bsat_table(b_sat: &[BsatPoint]) -> Result<()> {
    if b_sat.is_empty() {
        return Err(Error::InvalidParameter(
            "material b_sat table needs at least one point".into(),
        ));
    }
    for p in b_sat {
        check_t_j(p.t)?;
        check_positive("material b_sat (T)", p.b_sat)?;
    }
    if b_sat.windows(2).any(|w| w[1].t <= w[0].t) {
        return Err(Error::InvalidParameter(
            "material b_sat temperatures (°C) must be strictly increasing".into(),
        ));
    }
    Ok(())
}

/// Saturation flux density in T of the table `b_sat` (B_sat(T) points, T in °C ascending,
/// B_sat in T > 0; at least one point) at the core temperature `t` in °C (finite, above
/// −273.15): linear interpolation between the points, the end value held outside the
/// table (not conservative above the table for ferrites, whose B_sat keeps falling with T).
/// Used by [`DesignMaterial::b_sat_at`] and for the saturation warning of the loss model
/// ([`super::saturation_warning`]).
///
/// # Errors
///
/// [`Error::InvalidParameter`] for an empty or invalid table (non-finite or non-positive
/// value, temperatures not strictly ascending) or an invalid temperature.
pub fn b_sat_at(b_sat: &[BsatPoint], t: f64) -> Result<f64> {
    check_bsat_table(b_sat)?;
    check_t_j(t)?;
    let p = b_sat;
    let n = p.len();
    if t <= p[0].t {
        return Ok(p[0].b_sat);
    }
    if t >= p[n - 1].t {
        return Ok(p[n - 1].b_sat);
    }
    let k = p.partition_point(|q| q.t <= t) - 1;
    let w = (t - p[k].t) / (p[k + 1].t - p[k].t);
    Ok(p[k].b_sat * (1.0 - w) + p[k + 1].b_sat * w)
}

/// Fringing factor `F = 1 + (l_g/√A_e)·ln(2·G/l_g)` (McLyman 3rd ed., chapter 8; SI form, see
/// the module documentation) for a gap `l_g` in m (finite, > 0), core cross-section `a_e` in m²
/// (finite, > 0) and window length `g` in m (finite, > 0).
///
/// # Errors
///
/// [`Error::InvalidParameter`] for inputs outside the ranges or `l_g > 2·G` (F < 1, outside
/// the formula's range).
pub fn fringing_factor(l_g: f64, a_e: f64, g: f64) -> Result<f64> {
    check_positive("air gap l_g (m)", l_g)?;
    check_positive("core a_e (m²)", a_e)?;
    check_positive("window length G (m)", g)?;
    if l_g > 2.0 * g {
        return Err(Error::InvalidParameter(format!(
            "air gap l_g = {l_g} m exceeds 2·G = {} m (fringing factor below 1)",
            2.0 * g
        )));
    }
    finite(
        "fringing factor",
        1.0 + l_g / a_e.sqrt() * (2.0 * g / l_g).ln(),
    )
}

/// Air gap of a core.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AirGap {
    /// Total gap length l_g along the magnetic path in m (e.g. 2× the spacer of an E core with
    /// a spacer in all legs). Range: finite, ≥ 0 and < l_e; 0 for an ungapped core.
    pub l_g: f64,
    /// `true`: fringing factor of [`fringing_factor`] with G = `h_w`; `false`: F = 1. Use
    /// `false` for a toroid, where McLyman's window length G is not defined (module
    /// documentation, "Fringing factor").
    pub fringing: bool,
}

/// Conductor of a winding (dimensions in m).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Conductor {
    /// Solid round wire.
    Round {
        /// Bare copper diameter d in m. Range: finite, > 0.
        d: f64,
        /// Outer diameter with insulation in m. Range: finite, ≥ `d`.
        d_outer: f64,
    },
    /// Foil, one turn per layer.
    Foil {
        /// Foil thickness t in m. Range: finite, > 0.
        thickness: f64,
        /// Foil width w in m (along the window height). Range: finite, > 0, ≤ h_w.
        width: f64,
        /// Interlayer insulation thickness in m (fill-factor check only). Range: finite, ≥ 0.
        insulation: f64,
    },
    /// Litz wire of `strands` strands.
    Litz {
        /// Number of strands n_s. Range: ≥ 1.
        strands: u32,
        /// Bare strand diameter d_s in m. Range: finite, > 0.
        d_strand: f64,
        /// Outer bundle diameter with serving in m. Range: finite, > 0.
        d_outer: f64,
    },
}

impl Conductor {
    /// Checks the ranges stated on the variants.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Conductor::Round { d, d_outer } => {
                check_positive("round wire d (m)", d)?;
                check_positive("round wire d_outer (m)", d_outer)?;
                if d_outer < d {
                    return Err(Error::InvalidParameter(format!(
                        "round wire d_outer = {d_outer} m must be ≥ d = {d} m"
                    )));
                }
                Ok(())
            }
            Conductor::Foil {
                thickness,
                width,
                insulation,
            } => {
                check_positive("foil thickness (m)", thickness)?;
                check_positive("foil width (m)", width)?;
                check_non_negative("foil insulation (m)", insulation)
            }
            Conductor::Litz {
                strands,
                d_strand,
                d_outer,
            } => {
                if strands == 0 {
                    return Err(Error::InvalidParameter("litz strands must be ≥ 1".into()));
                }
                check_positive("litz d_strand (m)", d_strand)?;
                check_positive("litz d_outer (m)", d_outer)
            }
        }
    }

    /// Copper cross-section of one turn in m²: π·d²/4 (round), t·w (foil), n_s·π·d_s²/4 (litz).
    pub fn a_cu(&self) -> f64 {
        use std::f64::consts::PI;
        match *self {
            Conductor::Round { d, .. } => 0.25 * PI * d * d,
            Conductor::Foil {
                thickness, width, ..
            } => thickness * width,
            Conductor::Litz {
                strands, d_strand, ..
            } => f64::from(strands) * 0.25 * PI * d_strand * d_strand,
        }
    }

    /// Gross cross-section of one turn with insulation in m², used for the fill check:
    /// π·d_outer²/4 (round, litz), (t + insulation)·w (foil).
    pub fn a_outer(&self) -> f64 {
        use std::f64::consts::PI;
        match *self {
            Conductor::Round { d_outer, .. } | Conductor::Litz { d_outer, .. } => {
                0.25 * PI * d_outer * d_outer
            }
            Conductor::Foil {
                thickness,
                width,
                insulation,
            } => (thickness + insulation) * width,
        }
    }
}

/// Winding of a single-winding component (inductor).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WindingDesign {
    /// Number of turns N. Range: ≥ 1.
    pub turns: u32,
    /// Conductor of every turn.
    pub conductor: Conductor,
    /// Number of layers m. `None`: from the window, ceil(N / ⌊h_w/d_outer⌋) for round and litz
    /// wire, N for foil. Range: ≥ 1 and ≤ N.
    pub layers: Option<u32>,
    /// Dowell porosity η (dimensionless). `None`: from the layout (module documentation).
    /// Range: (0, 1].
    pub porosity: Option<f64>,
    /// Conductor resistivity at 20 °C in Ω·m (copper: [`super::COPPER_RHO_20`]). Range:
    /// finite, > 0.
    pub rho_20: f64,
    /// Temperature coefficient of the resistivity at 20 °C in 1/K (copper:
    /// [`super::COPPER_TC`]). Range: finite.
    pub alpha_t: f64,
}

/// Winding layout derived from a [`WindingDesign`] in a [`CoreGeometry`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WindingLayout {
    /// Number of layers m.
    pub layers: u32,
    /// Turns per layer, ceil(N/m).
    pub turns_per_layer: u32,
    /// Dowell porosity η (dimensionless).
    pub porosity: f64,
    /// Dowell model of the winding (equivalent foil thickness h in m, porosity, ρ20). Its
    /// integer `layers` is layers × √n_s rounded to the nearest integer ≥ 1 for litz (kept for
    /// compatibility); the F_R of the design uses the real [`Self::dowell_layers`].
    pub dowell: DowellWinding,
    /// Dowell layer count m used for F_R (dimensionless, ≥ 1): the layers for round wire and
    /// foil, layers·√n_s (real, not rounded) for litz (Bartoli et al. 1996).
    #[serde(default)]
    pub dowell_layers: f64,
    /// Copper cross-section of one turn in m².
    pub a_cu: f64,
    /// DC resistance at 20 °C in Ω: ρ20 · N · MLT / A_cu.
    pub r_dc_20: f64,
    /// Copper fill factor N·A_cu/A_w (dimensionless).
    pub fill_cu: f64,
    /// Gross fill factor N·A_outer/A_w with insulation (dimensionless); checked against the fill
    /// limit of [`DesignTarget`].
    pub fill_outer: f64,
}

impl WindingDesign {
    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        if self.turns == 0 {
            return Err(Error::InvalidParameter("winding turns must be ≥ 1".into()));
        }
        self.conductor.validate()?;
        if let Some(m) = self.layers {
            if m == 0 || m > self.turns {
                return Err(Error::InvalidParameter(format!(
                    "winding layers must be in 1..=N = {}, got {m}",
                    self.turns
                )));
            }
        }
        if let Some(eta) = self.porosity {
            if !(eta > 0.0 && eta <= 1.0) {
                return Err(Error::InvalidParameter(format!(
                    "winding porosity must be in (0, 1], got {eta}"
                )));
            }
        }
        check_positive("winding rho_20 (Ω·m)", self.rho_20)?;
        check_finite("winding alpha_t (1/K)", self.alpha_t)
    }

    /// Layout in the window of `core`: layers, porosity and equivalent foil (Dowell 1966,
    /// Bartoli 1996 for litz; module documentation), copper area, R_dc at 20 °C and fill.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for invalid inputs, a conductor wider than the window height,
    /// or a porosity above 1 (the turns of one layer do not fit the window height).
    pub fn layout(&self, core: &CoreGeometry) -> Result<WindingLayout> {
        self.validate()?;
        core.validate()?;
        let n = self.turns;
        let sqrt_pi_2 = std::f64::consts::PI.sqrt() / 2.0;
        // (layers, equivalent foil thickness h in m, width per turn along h_w in m,
        // Dowell layer multiplier)
        let (layers, h, width_per_turn, m_mult) = match self.conductor {
            Conductor::Round { d, d_outer } => {
                let layers = match self.layers {
                    Some(m) => m,
                    None => auto_layers(n, d_outer, core.h_w)?,
                };
                (layers, sqrt_pi_2 * d, sqrt_pi_2 * d, 1.0)
            }
            Conductor::Litz {
                strands,
                d_strand,
                d_outer,
            } => {
                let layers = match self.layers {
                    Some(m) => m,
                    None => auto_layers(n, d_outer, core.h_w)?,
                };
                let s = f64::from(strands).sqrt();
                (layers, sqrt_pi_2 * d_strand, s * sqrt_pi_2 * d_strand, s)
            }
            Conductor::Foil {
                thickness, width, ..
            } => {
                if width > core.h_w {
                    return Err(Error::InvalidParameter(format!(
                        "foil width {width} m exceeds the window height h_w = {} m",
                        core.h_w
                    )));
                }
                (self.layers.unwrap_or(n), thickness, width, 1.0)
            }
        };
        let turns_per_layer = n.div_ceil(layers);
        let porosity = match self.porosity {
            Some(eta) => eta,
            None => {
                let tpl = match self.conductor {
                    Conductor::Foil { .. } => 1.0,
                    _ => f64::from(turns_per_layer),
                };
                tpl * width_per_turn / core.h_w
            }
        };
        if !(porosity > 0.0 && porosity <= 1.0) {
            return Err(Error::InvalidParameter(format!(
                "winding porosity {porosity} > 1: {turns_per_layer} turns per layer do not fit \
                 the window height h_w = {} m",
                core.h_w
            )));
        }
        let dowell_layers_real = (f64::from(layers) * m_mult).max(1.0);
        let dowell_layers = (dowell_layers_real.round() as u32).max(1);
        let a_cu = self.conductor.a_cu();
        let nf = f64::from(n);
        let layout = WindingLayout {
            layers,
            turns_per_layer,
            porosity,
            dowell: DowellWinding {
                layers: dowell_layers,
                thickness: h,
                porosity,
                rho_20: self.rho_20,
            },
            dowell_layers: dowell_layers_real,
            a_cu,
            r_dc_20: finite("winding r_dc_20 (Ω)", self.rho_20 * nf * core.mlt / a_cu)?,
            fill_cu: finite("copper fill", nf * a_cu / core.a_w)?,
            fill_outer: finite("winding fill", nf * self.conductor.a_outer() / core.a_w)?,
        };
        layout.dowell.validate()?;
        Ok(layout)
    }
}

/// ceil(N / ⌊h_w/d_outer⌋) layers of round conductors of outer diameter `d_outer` in m.
fn auto_layers(n: u32, d_outer: f64, h_w: f64) -> Result<u32> {
    let per_layer = (h_w / d_outer).floor();
    if per_layer < 1.0 {
        return Err(Error::InvalidParameter(format!(
            "conductor outer diameter {d_outer} m exceeds the window height h_w = {h_w} m"
        )));
    }
    let per_layer = per_layer.min(f64::from(n)) as u32;
    Ok(n.div_ceil(per_layer))
}

/// Results of a field solver that override the analytic models.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct FieldSolverOverrides {
    /// F_R(f) = R_ac/R_dc from a field sweep (e.g. `jouleon-fem2d`), used instead of Dowell.
    pub ac_factor: Option<AcFactorTable>,
    /// Inductance in H (finite, > 0) from a field solution, used instead of the reluctance
    /// model for L, A_L and the flux densities.
    pub inductance: Option<f64>,
}

/// Current waveform of the winding (the converter's operating point).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Excitation {
    /// `i(t) = I_dc + Î·sin(2π·f·t)`.
    Sine {
        /// Frequency f in Hz. Range: finite, > 0.
        f: f64,
        /// DC current I_dc in A. Range: finite.
        i_dc: f64,
        /// AC peak current Î in A. Range: finite, ≥ 0.
        i_peak_ac: f64,
    },
    /// Triangular current around `i_dc` with peak-to-peak ripple ΔI, rising during D·T and
    /// falling during (1 − D)·T (e.g. a buck inductor in CCM with D = V_out/V_in).
    Triangle {
        /// Switching frequency f in Hz. Range: finite, > 0.
        f: f64,
        /// Mean current I_dc in A. Range: finite.
        i_dc: f64,
        /// Peak-to-peak ripple ΔI in A. Range: finite, ≥ 0.
        delta_i: f64,
        /// Rise fraction D (dimensionless). Range: (0, 1).
        duty: f64,
    },
    /// Discontinuous conduction: the current rises from 0 to `i_peak` during D_rise·T, falls
    /// back to 0 during D_fall·T and stays 0 for the rest of the period (e.g. the inductor of
    /// a non-synchronous buck or boost in DCM, or a flyback in DCM).
    TriangleDcm {
        /// Switching frequency f in Hz. Range: finite, > 0.
        f: f64,
        /// Peak current in A. Range: finite, ≥ 0.
        i_peak: f64,
        /// Rise fraction D_rise (dimensionless). Range: > 0.
        d_rise: f64,
        /// Fall fraction D_fall (dimensionless). Range: > 0, D_rise + D_fall ≤ 1.
        d_fall: f64,
    },
}

impl Excitation {
    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Excitation::Sine { f, i_dc, i_peak_ac } => {
                check_positive("excitation f (Hz)", f)?;
                check_finite("excitation i_dc (A)", i_dc)?;
                check_non_negative("excitation i_peak_ac (A)", i_peak_ac)
            }
            Excitation::Triangle {
                f,
                i_dc,
                delta_i,
                duty,
            } => {
                check_positive("excitation f (Hz)", f)?;
                check_finite("excitation i_dc (A)", i_dc)?;
                check_non_negative("excitation delta_i (A)", delta_i)?;
                if !(duty > 0.0 && duty < 1.0) {
                    return Err(Error::InvalidParameter(format!(
                        "excitation duty must be in (0, 1), got {duty}"
                    )));
                }
                Ok(())
            }
            Excitation::TriangleDcm {
                f,
                i_peak,
                d_rise,
                d_fall,
            } => {
                check_positive("excitation f (Hz)", f)?;
                check_non_negative("excitation i_peak (A)", i_peak)?;
                check_dcm_fractions(d_rise, d_fall)
            }
        }
    }

    /// Lowest and highest current of the period in A.
    fn current_range(&self) -> (f64, f64) {
        match *self {
            Excitation::Sine {
                i_dc, i_peak_ac, ..
            } => (i_dc - i_peak_ac, i_dc + i_peak_ac),
            Excitation::Triangle { i_dc, delta_i, .. } => {
                (i_dc - 0.5 * delta_i, i_dc + 0.5 * delta_i)
            }
            Excitation::TriangleDcm { i_peak, .. } => (0.0, i_peak),
        }
    }

    /// Frequency f in Hz.
    pub fn f(&self) -> f64 {
        match *self {
            Excitation::Sine { f, .. }
            | Excitation::Triangle { f, .. }
            | Excitation::TriangleDcm { f, .. } => f,
        }
    }

    /// Peak current magnitude |I_dc| + Î (sine) or |I_dc| + ΔI/2 (triangle) in A.
    pub fn i_peak(&self) -> f64 {
        match *self {
            Excitation::Sine {
                i_dc, i_peak_ac, ..
            } => i_dc.abs() + i_peak_ac,
            Excitation::Triangle { i_dc, delta_i, .. } => i_dc.abs() + 0.5 * delta_i,
            Excitation::TriangleDcm { i_peak, .. } => i_peak,
        }
    }

    /// Mean current I_dc in A (`i_peak·(D_rise + D_fall)/2` in DCM).
    pub fn i_dc(&self) -> f64 {
        match *self {
            Excitation::Sine { i_dc, .. } | Excitation::Triangle { i_dc, .. } => i_dc,
            Excitation::TriangleDcm {
                i_peak,
                d_rise,
                d_fall,
                ..
            } => 0.5 * i_peak * (d_rise + d_fall),
        }
    }

    /// Current spectrum for the winding loss: one harmonic Î/√2 (sine) or the triangle series
    /// with [`DESIGN_HARMONICS`] harmonics and its Parseval tail.
    fn spectrum(&self) -> Result<CurrentSpectrum> {
        match *self {
            Excitation::Sine { f, i_dc, i_peak_ac } => Ok(CurrentSpectrum {
                f_0: f,
                i_dc,
                i_rms: vec![i_peak_ac / std::f64::consts::SQRT_2],
                tail_rms_sq: 0.0,
            }),
            Excitation::Triangle {
                f,
                i_dc,
                delta_i,
                duty,
            } => triangle_current_spectrum(f, i_dc, delta_i, duty, DESIGN_HARMONICS),
            Excitation::TriangleDcm {
                f,
                i_peak,
                d_rise,
                d_fall,
            } => {
                let period = 1.0 / f;
                let t1 = d_rise * period;
                let t2 = ((d_rise + d_fall) * period).min(period);
                if t2 < period {
                    periodic_current_spectrum(
                        &[0.0, t1, t2, period],
                        &[0.0, i_peak, 0.0, 0.0],
                        DESIGN_HARMONICS,
                    )
                } else {
                    periodic_current_spectrum(
                        &[0.0, t1, period],
                        &[0.0, i_peak, 0.0],
                        DESIGN_HARMONICS,
                    )
                }
            }
        }
    }
}

/// A complete inductor design: core, material, gap and winding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MagneticDesign {
    /// Core geometry.
    pub core: CoreGeometry,
    /// Core material.
    pub material: DesignMaterial,
    /// Air gap.
    pub gap: AirGap,
    /// Winding.
    pub winding: WindingDesign,
    /// Field-solver results overriding L and/or F_R(f).
    #[serde(default)]
    pub overrides: FieldSolverOverrides,
}

/// Reluctances, fringing factor and inductance of a [`MagneticDesign`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Reluctance {
    /// Core reluctance (l_e − l_g)/(μ0·μ_r·A_e) in 1/H.
    pub r_core: f64,
    /// Gap reluctance l_g/(μ0·F·A_e) in 1/H (0 without gap).
    pub r_gap: f64,
    /// Fringing factor F (dimensionless; 1 without gap or with fringing switched off).
    pub fringing_factor: f64,
    /// Inductance in H: N²/(R_core + R_gap), or the field-solver override.
    pub l: f64,
    /// Inductance factor A_L = L/N² in H (per turn squared).
    pub a_l: f64,
}

/// Result of [`MagneticDesign::evaluate`] (SI; temperatures in °C).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MagneticDesignResult {
    /// Reluctance model and inductance.
    pub reluctance: Reluctance,
    /// Winding layout.
    pub layout: WindingLayout,
    /// Peak current |I_dc| + AC peak in A.
    pub i_peak: f64,
    /// RMS current of the winding in A.
    pub i_rms: f64,
    /// Peak flux density B̂ = L·I_peak/(N·A_e) in T.
    pub b_peak: f64,
    /// DC flux density B_dc = L·I_dc/(N·A_e) in T (signed).
    pub b_dc: f64,
    /// AC flux amplitude in T: B̂_ac of the sine or ΔB/2 of the triangle.
    pub b_ac: f64,
    /// Saturation flux density at the component temperature `t` in T.
    pub b_sat: f64,
    /// Saturation margin 1 − B̂/B_sat (dimensionless; < 0 means saturated).
    pub saturation_margin: f64,
    /// Core-loss density in W/m³ (Steinmetz for sine, iGSE for triangle).
    pub p_v_core: f64,
    /// Core loss P_v·V_e in W.
    pub p_core: f64,
    /// Winding loss in W at the temperature `t`.
    pub p_winding: f64,
    /// `true` when the F_R table override was clamped for a harmonic with current.
    pub winding_extrapolated: bool,
    /// Total loss p_core + p_winding in W.
    pub p_total: f64,
    /// DC resistance of the winding at `t` in Ω.
    pub r_dc: f64,
    /// F_R at the fundamental frequency and `t` (dimensionless).
    pub f_r_fundamental: f64,
    /// RMS current density I_rms/A_cu in A/m².
    pub j_rms: f64,
    /// Temperature rise ΔT above ambient in K (McLyman surface model).
    pub delta_t: f64,
    /// Component (winding and core) temperature T_amb + ΔT in °C.
    pub t: f64,
    /// Fixed-point iterations used for the temperature.
    pub iterations: usize,
    /// Validity warnings (module documentation, "Validity warnings"); empty when every model
    /// is used inside its range.
    #[serde(default)]
    pub warnings: Vec<DesignWarning>,
    /// Incremental inductance at the mean current, `N·A_e·dB/dI` at I_dc, in H (equals
    /// `reluctance.l` for a linear core).
    #[serde(default)]
    pub l_dc: f64,
    /// Secant inductance over the current swing, `N·A_e·ΔB/ΔI`, in H (the inductance that sets
    /// the ripple; `l_dc` without swing).
    #[serde(default)]
    pub l_secant: f64,
    /// Core field strength at the mean current in A/m.
    #[serde(default)]
    pub h_dc: f64,
    /// μ_Δ/μ_r at the peak current (dimensionless; 1 for a linear core).
    #[serde(default)]
    pub mu_ratio_peak: f64,
    /// Core-loss factor of the DC bias, k_bias(H_dc) (dimensionless; 1 without a table).
    #[serde(default)]
    pub k_bias: f64,
    /// Core-loss temperature factor c_T at the component temperature (dimensionless; 1
    /// without [`DesignMaterial::steinmetz_t`]).
    #[serde(default)]
    pub c_t: f64,
}

impl MagneticDesign {
    /// Checks every part of the design and the gap (`0 ≤ l_g < l_e`, and `l_g ≤ 2·h_w` with
    /// fringing switched on).
    pub fn validate(&self) -> Result<()> {
        self.core.validate()?;
        self.material.validate()?;
        self.winding.validate()?;
        check_non_negative("air gap l_g (m)", self.gap.l_g)?;
        if self.gap.l_g >= self.core.l_e {
            return Err(Error::InvalidParameter(format!(
                "air gap l_g = {} m must be < l_e = {} m",
                self.gap.l_g, self.core.l_e
            )));
        }
        if let Some(t) = &self.overrides.ac_factor {
            t.validate()?;
        }
        if let Some(l) = self.overrides.inductance {
            check_positive("override inductance (H)", l)?;
        }
        Ok(())
    }

    /// Reluctance model (module documentation), or the field-solver inductance override.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid design; [`Error::NonFinite`] on overflow.
    pub fn reluctance(&self) -> Result<Reluctance> {
        self.validate()?;
        let (c, g) = (&self.core, &self.gap);
        let r_core = (c.l_e - g.l_g) / (MU_0 * self.material.mu_r * c.a_e);
        let f = if g.l_g > 0.0 && g.fringing {
            fringing_factor(g.l_g, c.a_e, c.h_w)?
        } else {
            1.0
        };
        let r_gap = g.l_g / (MU_0 * f * c.a_e);
        let n2 = f64::from(self.winding.turns).powi(2);
        let l = match self.overrides.inductance {
            Some(l) => l,
            None => finite("inductance (H)", n2 / (r_core + r_gap))?,
        };
        Ok(Reluctance {
            r_core: finite("core reluctance (1/H)", r_core)?,
            r_gap: finite("gap reluctance (1/H)", r_gap)?,
            fringing_factor: f,
            l,
            a_l: l / n2,
        })
    }

    /// Winding resistance model of the design: R_dc,20 of the layout, the winding's
    /// temperature coefficient, and F_R from the table override or Dowell.
    ///
    /// # Errors
    ///
    /// As [`WindingDesign::layout`].
    pub fn winding_resistance(&self) -> Result<WindingResistance> {
        let layout = self.winding.layout(&self.core)?;
        self.winding_resistance_of(&layout)
    }

    fn winding_resistance_of(&self, layout: &WindingLayout) -> Result<WindingResistance> {
        let w = WindingResistance {
            r_dc_20: layout.r_dc_20,
            alpha_t: self.winding.alpha_t,
            ac_factor: match &self.overrides.ac_factor {
                Some(t) => AcResistanceFactor::Table(t.clone()),
                None if matches!(self.winding.conductor, Conductor::Litz { .. }) => {
                    AcResistanceFactor::DowellEffective {
                        winding: layout.dowell,
                        layers: layout.dowell_layers,
                    }
                }
                None => AcResistanceFactor::Dowell(layout.dowell),
            },
        };
        w.validate()?;
        Ok(w)
    }

    /// Evaluates the design for the current `excitation` at ambient temperature `t_ambient` in
    /// °C: inductance, flux densities, core loss (Steinmetz for sine, iGSE for triangle; the
    /// flux follows the current linearly, B = L·i/(N·A_e)), winding loss with F_R and ρ(T),
    /// and the temperature T = T_amb + ΔT from McLyman's surface model as a fixed point (module
    /// documentation). The saturation margin uses B_sat(T). Models used outside their range
    /// are listed in [`MagneticDesignResult::warnings`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for invalid inputs and for thermal runaway (the McLyman
    /// temperature fixed point exceeds 1000 °C; the message says "thermal runaway" and names
    /// the loss and surface — a magnetic component is not a circuit device, so
    /// [`Error::ThermalRunaway`] is not used), [`Error::NoConvergence`] when the fixed point
    /// does not converge in 200 iterations, [`Error::NonFinite`] on overflow.
    pub fn evaluate(
        &self,
        excitation: &Excitation,
        t_ambient: f64,
    ) -> Result<MagneticDesignResult> {
        self.evaluate_with_fit_range(excitation, t_ambient, None)
    }

    /// [`Self::evaluate`] that also checks the operating point against the Steinmetz fit range
    /// `fit_range` of the material (f in Hz, B̂ in T, T in °C; `None`: no fit-range check):
    /// [`SteinmetzFitRange::check`] with B̂_ac for a sine, [`SteinmetzFitRange::check_triangle`]
    /// for a triangle, both at the component temperature; each bound outside gives a
    /// [`DesignWarning::Loss`].
    ///
    /// # Errors
    ///
    /// As [`Self::evaluate`], plus [`Error::InvalidParameter`] for an invalid `fit_range`.
    pub fn evaluate_with_fit_range(
        &self,
        excitation: &Excitation,
        t_ambient: f64,
        fit_range: Option<&SteinmetzFitRange>,
    ) -> Result<MagneticDesignResult> {
        self.evaluate_or_runaway(excitation, t_ambient, fit_range)?
            .map_err(|r| {
                Error::InvalidParameter(format!(
                    "magnetics design: thermal runaway, the McLyman surface temperature exceeds \
                     {T_RUNAWAY} °C (T = {:.4e} °C with P = {:.4e} W on A_t = {:.4e} m² at \
                     T_amb = {t_ambient} °C); reduce the losses or enlarge the cooling surface",
                    r.t, r.p, self.core.a_surface
                ))
            })
    }

    /// [`Self::evaluate`] with the thermal runaway as an inner `Err` (temperature in °C and
    /// total loss in W of the iterate above the limit).
    fn evaluate_or_runaway(
        &self,
        excitation: &Excitation,
        t_ambient: f64,
        fit_range: Option<&SteinmetzFitRange>,
    ) -> Result<std::result::Result<MagneticDesignResult, Runaway>> {
        self.validate()?;
        if let Some(r) = fit_range {
            r.validate()?;
        }
        excitation.validate()?;
        check_t_j(t_ambient)?;
        let rel = self.reluctance()?;
        let layout = self.winding.layout(&self.core)?;
        let winding = self.winding_resistance_of(&layout)?;
        let n_ae = f64::from(self.winding.turns) * self.core.a_e;
        let curve = self.flux_curve(&rel);
        let (i_lo, i_hi) = excitation.current_range();
        let (b_lo, _) = curve.at(i_lo)?;
        let (b_hi, _) = curve.at(i_hi)?;
        let i_dc = excitation.i_dc();
        let (b_dc, h_dc) = curve.at(i_dc)?;
        let b_dc = finite("DC flux density (T)", b_dc)?;
        let delta_b = finite("flux swing (T)", b_hi - b_lo)?;
        let b_peak = finite("peak flux density (T)", b_hi.abs().max(b_lo.abs()))?;
        let i_peak = excitation.i_peak();
        let l_dc = finite("incremental inductance (H)", curve.l_incremental(i_dc)?)?;
        let l_secant = if i_hi > i_lo {
            finite("secant inductance (H)", n_ae * delta_b / (i_hi - i_lo))?
        } else {
            l_dc
        };
        let mu_ratio_peak = curve.mu_ratio(if i_hi.abs() >= i_lo.abs() { i_hi } else { i_lo })?;
        let steinmetz = &self.material.steinmetz;
        let (b_ac, p_v_ref) = match *excitation {
            Excitation::Sine { f, .. } => {
                let b_ac = 0.5 * delta_b;
                (b_ac, steinmetz.p_v_sine(f, b_ac)?)
            }
            Excitation::Triangle { f, duty, .. } => {
                (0.5 * delta_b, steinmetz.p_v_triangle(f, delta_b, duty)?)
            }
            Excitation::TriangleDcm {
                f, d_rise, d_fall, ..
            } => (
                0.5 * delta_b,
                steinmetz.p_v_triangle_dcm(f, delta_b, d_rise, d_fall)?,
            ),
        };
        let k_bias = self.material.bias_loss.as_ref().map_or(1.0, |k| k.at(h_dc));
        let p_v_ref = finite("core-loss density (W/m³)", p_v_ref * k_bias)?;
        let st = self.material.steinmetz_t.as_ref();
        let p_core_at = |t: f64| -> Result<(f64, f64)> {
            let c_t = steinmetz_t_factor(st, t)?;
            Ok((finite("core loss (W)", p_v_ref * c_t * self.core.v_e)?, c_t))
        };
        let spectrum = excitation.spectrum()?;
        let coef = mclyman_surface_coefficient();
        let mut t = t_ambient;
        let mut iterations = 0;
        let (p_core, c_t, p_winding, extrapolated) = loop {
            iterations += 1;
            let wl = winding.loss(&spectrum, t)?;
            let (p_core, _) = p_core_at(t)?;
            let p = p_core + wl.p;
            let t_new = t_ambient + coef * (p / self.core.a_surface).powf(MCLYMAN_EXPONENT);
            if !t_new.is_finite() || t_new > T_RUNAWAY {
                return Ok(Err(Runaway { t: t_new, p }));
            }
            let done = (t_new - t).abs() <= 1e-9 * (1.0 + t_new.abs());
            t = t_new;
            if done {
                let wl = winding.loss(&spectrum, t)?;
                let (p_core, c_t) = p_core_at(t)?;
                break (p_core, c_t, wl.p, wl.extrapolated);
            }
            if iterations >= 200 {
                return Err(Error::NoConvergence { iterations });
            }
        };
        let p_v_core = p_v_ref * c_t;
        let b_sat = self.material.b_sat_at(t)?;
        let i_rms = spectrum.i_rms_total();
        let (f_r_fundamental, _) = winding.f_r(excitation.f(), t)?;
        let b_ac = finite("AC flux density (T)", b_ac)?;
        let mut loss_warnings = dc_bias_warnings(b_dc, delta_b, None)?;
        if self.material.bias_loss.is_some() {
            loss_warnings.retain(|w| !matches!(w, LossWarning::DcBiasNotModelled { .. }));
        }
        loss_warnings.extend(saturation_warning(b_peak, b_sat)?);
        let mut warnings: Vec<DesignWarning> = loss_warnings
            .into_iter()
            .map(|warning| DesignWarning::Loss { warning })
            .collect();
        if let Some(range) = fit_range {
            let fit = match *excitation {
                Excitation::Sine { f, .. } => range.check(f, b_ac, t)?,
                Excitation::Triangle { f, duty, .. } => {
                    range.check_triangle(f, delta_b, duty, t)?
                }
                Excitation::TriangleDcm {
                    f, d_rise, d_fall, ..
                } => range.check_triangle_dcm(f, delta_b, d_rise, d_fall, t)?,
            };
            warnings.extend(
                fit.into_iter()
                    .map(|warning| DesignWarning::Loss { warning }),
            );
        }
        if mu_ratio_peak < PERMEABILITY_DROP_WARNING {
            warnings.push(DesignWarning::PermeabilityDrop {
                ratio: mu_ratio_peak,
            });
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
        Ok(Ok(MagneticDesignResult {
            reluctance: rel,
            layout,
            i_peak,
            i_rms,
            b_peak,
            b_dc,
            b_ac,
            b_sat,
            saturation_margin: 1.0 - b_peak / b_sat,
            p_v_core,
            p_core,
            p_winding,
            winding_extrapolated: extrapolated,
            p_total: p_core + p_winding,
            r_dc: winding.r_dc(t)?,
            f_r_fundamental,
            j_rms: i_rms / layout.a_cu,
            delta_t: t - t_ambient,
            t,
            iterations,
            warnings,
            l_dc,
            l_secant,
            h_dc,
            mu_ratio_peak,
            k_bias,
            c_t,
        }))
    }

    /// The B(i) relation of the design: linear (`B = L·i/(N·A_e)`) without roll-off or with
    /// an inductance override, otherwise the magnetic circuit with μ_Δ(H).
    fn flux_curve<'a>(&'a self, rel: &Reluctance) -> FluxCurve<'a> {
        FluxCurve {
            design: self,
            l_linear: rel.l,
            fringing: rel.fringing_factor,
            nonlinear: if self.overrides.inductance.is_none() {
                self.material.mu_bias.as_ref()
            } else {
                None
            },
        }
    }
}

/// B(i) of a [`MagneticDesign`] (module documentation, "Permeability roll-off").
struct FluxCurve<'a> {
    design: &'a MagneticDesign,
    l_linear: f64,
    fringing: f64,
    nonlinear: Option<&'a PermeabilityBias>,
}

impl FluxCurve<'_> {
    fn n_ae(&self) -> f64 {
        f64::from(self.design.winding.turns) * self.design.core.a_e
    }

    /// Core flux density in T and core field strength in A/m at the winding current `i` in A.
    fn at(&self, i: f64) -> Result<(f64, f64)> {
        let d = self.design;
        let mu_r = d.material.mu_r;
        let Some(bias) = self.nonlinear else {
            let b = self.l_linear * i / self.n_ae();
            return Ok((b, b / (MU_0 * mu_r)));
        };
        let l_core = d.core.l_e - d.gap.l_g;
        let gap = d.gap.l_g / (MU_0 * self.fringing);
        let nis = f64::from(d.winding.turns) * i.abs();
        let h = core_field_strength(bias, mu_r, l_core, gap, nis) * i.signum();
        Ok((
            finite("flux density (T)", bias.b(mu_r, h))?,
            finite("core field strength (A/m)", h)?,
        ))
    }

    /// μ_Δ/μ_r at the current `i` in A (1 for a linear curve).
    fn mu_ratio(&self, i: f64) -> Result<f64> {
        match self.nonlinear {
            None => Ok(1.0),
            Some(bias) => Ok(bias.ratio(self.at(i)?.1)),
        }
    }

    /// Incremental inductance `N·A_e·dB/di` in H at the current `i` in A: from
    /// `N·di = l_core·dH + l_g/(μ0·F)·dB` and `dB = μ0·μ_r·ratio(H)·dH`.
    fn l_incremental(&self, i: f64) -> Result<f64> {
        let Some(bias) = self.nonlinear else {
            return Ok(self.l_linear);
        };
        let d = self.design;
        let (_, h) = self.at(i)?;
        let mu = MU_0 * d.material.mu_r * bias.ratio(h);
        let n = f64::from(d.winding.turns);
        let l_core = d.core.l_e - d.gap.l_g;
        let dh_di = n / (l_core + d.gap.l_g * mu / (MU_0 * self.fringing));
        Ok(self.n_ae() * mu * dh_di)
    }
}

/// Core field strength H ≥ 0 in A/m of a gapped core with roll-off at the magnetomotive force
/// `nis` = N·|i| ≥ 0 in A: the root of `N·|i| = H·l_core + B(H)·gap` (module documentation,
/// "Permeability roll-off") by bisection, with the core path `l_core` = l_e − l_g in m (> 0)
/// and `gap` = l_g/(μ0·F) in m²/H (B·gap is the gap's share of the ampere turns).
pub(crate) fn core_field_strength(
    bias: &PermeabilityBias,
    mu_r: f64,
    l_core: f64,
    gap: f64,
    nis: f64,
) -> f64 {
    let mmf = |h: f64| h * l_core + bias.b(mu_r, h) * gap;
    // mmf is strictly increasing in h ≥ 0 and mmf(h) ≥ h·l_core, so h ∈ [0, NI/l_core].
    let (mut lo, mut hi) = (0.0, nis / l_core);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if mmf(mid) > nis {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Thermal runaway of the McLyman fixed point: temperature `t` in °C and total loss `p` in W of
/// the iterate above the limit.
#[derive(Debug, Clone, Copy)]
struct Runaway {
    t: f64,
    p: f64,
}

/// Requirements of a design proposal ([`propose_design`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DesignTarget {
    /// Target inductance L_target in H. Range: finite, > 0.
    pub l_target: f64,
    /// Saturation factor k: B̂ < k·B_sat(T) (dimensionless). Range: (0, 1].
    pub k_sat: f64,
    /// Fill limit for [`WindingLayout::fill_outer`] (dimensionless). Range: (0, 1].
    pub fill_limit: f64,
    /// Largest number of turns tried. Range: ≥ 1.
    pub n_max: u32,
    /// `true`: the gap is solved so that L = L_target exactly; `false`: ungapped core
    /// (L ≥ L_target with the smallest N).
    pub gapped: bool,
    /// Ambient temperature in °C. Range: finite, > −273.15.
    pub t_ambient: f64,
}

impl DesignTarget {
    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        check_positive("target l_target (H)", self.l_target)?;
        for (name, x) in [
            ("target k_sat", self.k_sat),
            ("fill_limit", self.fill_limit),
        ] {
            if !(x > 0.0 && x <= 1.0) {
                return Err(Error::InvalidParameter(format!(
                    "{name} must be in (0, 1], got {x}"
                )));
            }
        }
        if self.n_max == 0 {
            return Err(Error::InvalidParameter("target n_max must be ≥ 1".into()));
        }
        check_t_j(self.t_ambient)
    }
}

/// Further requirements and model ranges of a design proposal
/// ([`propose_design_with_limits`]); the default sets none of them.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct DesignLimits {
    /// Highest allowed component temperature in °C (e.g. the insulation class or the ferrite's
    /// loss / Curie limit): candidates with T > t_max are rejected. `None`: no limit (only
    /// candidates whose temperature fixed point fails, i.e. runs away above 1000 °C or does
    /// not converge, are rejected). Range: finite, > −273.15.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_max: Option<f64>,
    /// Steinmetz fit range of the material (f in Hz, B̂ in T, T in °C) for the validity
    /// warnings of every candidate ([`MagneticDesign::evaluate_with_fit_range`]); `None`: no
    /// fit-range check. Warnings do not reject a candidate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_range: Option<SteinmetzFitRange>,
}

impl DesignLimits {
    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        if let Some(t_max) = self.t_max {
            check_t_j(t_max)?;
        }
        if let Some(r) = &self.fit_range {
            r.validate()?;
        }
        Ok(())
    }
}

/// One feasible design of a [`DesignProposal`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignCandidate {
    /// Number of turns N.
    pub turns: u32,
    /// Air gap l_g in m (0 for an ungapped core).
    pub l_g: f64,
    /// Evaluation of the design.
    pub result: MagneticDesignResult,
}

/// Result of [`propose_design`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignProposal {
    /// Smallest N meeting all requirements, `None` when no N ≤ n_max does.
    pub smallest_turns: Option<u32>,
    /// All feasible designs sorted by total loss (ascending; equal loss: fewer turns first).
    pub candidates: Vec<DesignCandidate>,
}

/// Turns / gap proposal: for N = 1 … `target.n_max` with the conductor, layer and porosity
/// settings of `winding` (its `turns` is ignored), find the gap with L(N, l_g) = L_target by
/// bisection on 0 < l_g < min(l_e, 2·h_w) (`target.gapped`; the gap sets L only through the
/// reluctance model) or take the ungapped core with L ≥ L_target, evaluate the design
/// ([`MagneticDesign::evaluate`]) and keep it when B̂ < k·B_sat(T), the gross fill is below
/// the limit (no temperature limit and no fit-range check: [`propose_design_with_limits`] with
/// [`DesignLimits::default`]). Designs whose winding does not fit or whose
/// temperature fixed point runs away or does not converge are skipped. The validity warnings
/// of each candidate are in its [`MagneticDesignResult::warnings`].
///
/// With L fixed, B̂ = L·I_peak/(N·A_e) falls with N and the fill rises with N, so the
/// feasible N form a range: the smallest N meets the saturation limit, the largest the fill.
///
/// # Errors
///
/// [`Error::InvalidParameter`] for invalid inputs (incl. an inductance override, which cannot
/// be scaled with N); other errors of [`MagneticDesign::evaluate`].
pub fn propose_design(
    core: &CoreGeometry,
    material: &DesignMaterial,
    winding: &WindingDesign,
    fringing: bool,
    ac_factor: Option<AcFactorTable>,
    excitation: &Excitation,
    target: &DesignTarget,
) -> Result<DesignProposal> {
    propose_design_with_limits(
        core,
        material,
        winding,
        fringing,
        ac_factor,
        excitation,
        target,
        &DesignLimits::default(),
    )
}

/// [`propose_design`] with the further requirements `limits`: candidates whose temperature
/// exceeds `limits.t_max` (°C) are rejected, and every candidate's validity warnings include
/// the Steinmetz fit range `limits.fit_range`.
///
/// # Errors
///
/// As [`propose_design`], plus [`Error::InvalidParameter`] for invalid `limits`.
#[allow(clippy::too_many_arguments)]
pub fn propose_design_with_limits(
    core: &CoreGeometry,
    material: &DesignMaterial,
    winding: &WindingDesign,
    fringing: bool,
    ac_factor: Option<AcFactorTable>,
    excitation: &Excitation,
    target: &DesignTarget,
    limits: &DesignLimits,
) -> Result<DesignProposal> {
    limits.validate()?;
    core.validate()?;
    material.validate()?;
    excitation.validate()?;
    target.validate()?;
    WindingDesign {
        turns: 1,
        layers: None,
        ..*winding
    }
    .validate()?;
    let mut candidates = Vec::new();
    for n in 1..=target.n_max {
        let w = WindingDesign {
            turns: n,
            layers: winding.layers.map(|m| m.min(n)),
            ..*winding
        };
        let layout = match w.layout(core) {
            Ok(l) => l,
            Err(Error::InvalidParameter(_)) => continue,
            Err(e) => return Err(e),
        };
        if layout.fill_outer > target.fill_limit {
            break;
        }
        let mut design = MagneticDesign {
            core: *core,
            material: material.clone(),
            gap: AirGap { l_g: 0.0, fringing },
            winding: w,
            overrides: FieldSolverOverrides {
                ac_factor: ac_factor.clone(),
                inductance: None,
            },
        };
        let l0 = design.reluctance()?.l;
        if l0 < target.l_target {
            continue;
        }
        if target.gapped && l0 > target.l_target {
            match solve_gap(&mut design, target.l_target)? {
                Some(l_g) => design.gap.l_g = l_g,
                None => continue,
            }
        }
        let mut result = match design.evaluate_or_runaway(
            excitation,
            target.t_ambient,
            limits.fit_range.as_ref(),
        ) {
            Ok(Ok(r)) => r,
            Ok(Err(_)) | Err(Error::NoConvergence { .. }) => continue,
            Err(e) => return Err(e),
        };
        // With a permeability roll-off a gapped design is re-solved until its incremental
        // inductance at I_dc reaches L_target (the gap was solved for L(0) = L_target):
        // fixed point on the zero-current target L_t ← L_t·L_target/L_dc.
        if target.gapped && material.mu_bias.is_some() && design.gap.l_g > 0.0 {
            let mut l_t = target.l_target;
            for _ in 0..20 {
                if result.l_dc >= target.l_target * (1.0 - 1e-4) || l_t >= l0 {
                    break;
                }
                l_t = (l_t * target.l_target / result.l_dc).min(l0);
                match solve_gap(&mut design, l_t)? {
                    Some(l_g) => design.gap.l_g = l_g,
                    None => break,
                }
                result = match design.evaluate_or_runaway(
                    excitation,
                    target.t_ambient,
                    limits.fit_range.as_ref(),
                ) {
                    Ok(Ok(r)) => r,
                    Ok(Err(_)) | Err(Error::NoConvergence { .. }) => break,
                    Err(e) => return Err(e),
                };
            }
        }
        // With a permeability roll-off the design must reach L_target at its operating point
        // (incremental inductance at I_dc), not only at zero current.
        if material.mu_bias.is_some() && result.l_dc < target.l_target * (1.0 - 1e-4) {
            continue;
        }
        if result.b_peak >= target.k_sat * result.b_sat {
            continue;
        }
        if limits.t_max.is_some_and(|t_max| result.t > t_max) {
            continue;
        }
        candidates.push(DesignCandidate {
            turns: n,
            l_g: design.gap.l_g,
            result,
        });
    }
    let smallest_turns = candidates.first().map(|c| c.turns);
    candidates.sort_by(|a, b| {
        a.result
            .p_total
            .total_cmp(&b.result.p_total)
            .then(a.turns.cmp(&b.turns))
    });
    Ok(DesignProposal {
        smallest_turns,
        candidates,
    })
}

/// Gap l_g in m with L(l_g) = `l_target` by bisection on (0, l_max), l_max = min(l_e, 2·h_w)
/// (slightly inside), or `None` when even l_max leaves L above the target. L(0) > L_target is
/// the caller's precondition; L(l_g) is continuous, so a root lies in the bracket.
fn solve_gap(design: &mut MagneticDesign, l_target: f64) -> Result<Option<f64>> {
    let l_max = design.core.l_e.min(2.0 * design.core.h_w) * (1.0 - 1e-9);
    design.gap.l_g = l_max;
    if design.reluctance()?.l > l_target {
        return Ok(None);
    }
    let (mut lo, mut hi) = (0.0, l_max);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        design.gap.l_g = mid;
        if design.reluctance()?.l > l_target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(Some(0.5 * (lo + hi)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::losses::{COPPER_RHO_20, COPPER_TC};

    fn core() -> CoreGeometry {
        CoreGeometry {
            a_e: 1e-4,
            l_e: 0.08,
            v_e: 8e-6,
            a_w: 1.5e-4,
            h_w: 0.02,
            mlt: 0.06,
            a_surface: 0.006,
        }
    }

    fn material() -> DesignMaterial {
        DesignMaterial {
            mu_r: 2000.0,
            b_sat: vec![
                BsatPoint {
                    t: 25.0,
                    b_sat: 0.5,
                },
                BsatPoint {
                    t: 100.0,
                    b_sat: 0.4,
                },
            ],
            steinmetz: SteinmetzParams {
                k: 1.5,
                alpha: 1.4,
                beta: 2.5,
            },
            mu_bias: None,
            steinmetz_t: None,
            bias_loss: None,
        }
    }

    fn round(turns: u32) -> WindingDesign {
        WindingDesign {
            turns,
            conductor: Conductor::Round {
                d: 1e-3,
                d_outer: 1.1e-3,
            },
            layers: None,
            porosity: None,
            rho_20: COPPER_RHO_20,
            alpha_t: COPPER_TC,
        }
    }

    #[test]
    fn b_sat_interpolates_and_clamps() {
        let m = material();
        assert_eq!(m.b_sat_at(0.0).unwrap(), 0.5);
        assert_eq!(m.b_sat_at(150.0).unwrap(), 0.4);
        assert!((m.b_sat_at(62.5).unwrap() - 0.45).abs() < 1e-15);
        let mut bad = material();
        bad.b_sat.reverse();
        assert!(bad.validate().is_err());
        assert!(b_sat_at(&bad.b_sat, 50.0).is_err());
        bad.b_sat.clear();
        assert!(bad.validate().is_err());
        assert!(b_sat_at(&bad.b_sat, 50.0).is_err());
        // The free function on the table gives the same values as the material method.
        assert_eq!(b_sat_at(&m.b_sat, 62.5).unwrap(), m.b_sat_at(62.5).unwrap());
        assert!(b_sat_at(&m.b_sat, f64::NAN).is_err());
    }

    #[test]
    fn round_wire_layout() {
        // 18 turns of 1.1 mm per 20 mm layer; 30 turns → 2 layers, 15 per layer.
        let l = round(30).layout(&core()).unwrap();
        assert_eq!((l.layers, l.turns_per_layer), (2, 15));
        let h = std::f64::consts::PI.sqrt() / 2.0 * 1e-3;
        assert!((l.porosity - 15.0 * h / 0.02).abs() < 1e-15);
        assert!((l.dowell.thickness - h).abs() < 1e-18);
        let a_cu = std::f64::consts::PI * 0.25e-6;
        assert!((l.r_dc_20 / (COPPER_RHO_20 * 30.0 * 0.06 / a_cu) - 1.0).abs() < 1e-12);
        assert!((l.fill_cu - 30.0 * a_cu / 1.5e-4).abs() < 1e-15);
    }

    #[test]
    fn layout_rejects_what_does_not_fit() {
        let mut w = round(5);
        w.conductor = Conductor::Round {
            d: 0.02,
            d_outer: 0.021,
        };
        assert!(w.layout(&core()).is_err());
        let foil = WindingDesign {
            conductor: Conductor::Foil {
                thickness: 1e-4,
                width: 0.03,
                insulation: 0.0,
            },
            ..round(5)
        };
        assert!(foil.layout(&core()).is_err());
        // Forced single layer of 30 turns: porosity > 1.
        let w = WindingDesign {
            layers: Some(1),
            ..round(30)
        };
        assert!(w.layout(&core()).is_err());
    }

    #[test]
    fn litz_uses_bartoli_equivalent_layers() {
        let w = WindingDesign {
            conductor: Conductor::Litz {
                strands: 100,
                d_strand: 0.1e-3,
                d_outer: 1.4e-3,
            },
            ..round(20)
        };
        let l = w.layout(&core()).unwrap();
        // ⌊20/1.4⌋ = 14 per layer → 2 layers, 10 turns per layer, 2·√100 = 20 Dowell layers.
        assert_eq!((l.layers, l.turns_per_layer, l.dowell.layers), (2, 10, 20));
        assert_eq!(l.dowell_layers, 20.0);
        let h = std::f64::consts::PI.sqrt() / 2.0 * 0.1e-3;
        assert!((l.porosity - 10.0 * 10.0 * h / 0.02).abs() < 1e-15);
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let d = MagneticDesign {
            core: core(),
            material: material(),
            gap: AirGap {
                l_g: 0.08,
                fringing: false,
            },
            winding: round(10),
            overrides: FieldSolverOverrides::default(),
        };
        assert!(d.reluctance().is_err());
        assert!(fringing_factor(0.05, 1e-4, 0.02).is_err());
        assert!(CoreGeometry::toroid(0.01, 0.02, 0.01).is_err());
        let exc = Excitation::Triangle {
            f: 1e5,
            i_dc: 1.0,
            delta_i: 1.0,
            duty: 1.0,
        };
        assert!(exc.validate().is_err());
    }

    #[test]
    fn evaluate_reports_runaway_instead_of_nan() {
        let d = MagneticDesign {
            core: core(),
            material: material(),
            gap: AirGap {
                l_g: 1e-3,
                fringing: true,
            },
            winding: round(10),
            overrides: FieldSolverOverrides::default(),
        };
        let exc = Excitation::Sine {
            f: 1e5,
            i_dc: 5000.0,
            i_peak_ac: 1.0,
        };
        // Review #201 finding 4: a designer-specific message instead of ThermalRunaway with a
        // meaningless device index 0 (the expected variant changed on purpose).
        match d.evaluate(&exc, 25.0) {
            Err(Error::InvalidParameter(m)) => {
                assert!(
                    m.contains("thermal runaway") && m.contains("magnetics"),
                    "{m}"
                )
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn b_sat_outside_table_flag() {
        let m = material();
        for (t, out) in [
            (24.9, true),
            (25.0, false),
            (62.5, false),
            (100.0, false),
            (100.1, true),
        ] {
            assert_eq!(m.b_sat_outside_table(t), out, "{t}");
        }
        // The value outside the table is still the end value.
        assert_eq!(m.b_sat_at(130.0).unwrap(), 0.4);
    }

    /// The table against its closed form, and the two limits of a gapped core that do not depend on the
    /// shape of the knee: the reluctance formula at low current, air alone in full saturation.
    #[test]
    fn roll_off_from_the_saturation_flux_density() {
        let (mu_r, b_sat) = (2200.0, 0.39);
        let bias = PermeabilityBias::from_saturation(mu_r, b_sat).unwrap();
        for h in [0.0, 10.0, 60.0, 150.0, 400.0, 1200.0, 1e5] {
            let want = MU_0 * h + b_sat * ((mu_r - 1.0) * MU_0 * h / b_sat).tanh();
            let got = bias.b(mu_r, h);
            assert!((got - want).abs() <= 1e-3 * want, "{h}: {got} {want}");
        }
        let path = crate::passives::MagneticPath {
            a_e: 100e-6,
            l_e: 0.08,
            mu_r,
            l_g: 1e-3,
            fringing_window: None,
        };
        let n = 20u32;
        let l = |i: f64| path.inductance_at_current(n, &bias, i).unwrap();
        let k = f64::from(n).powi(2) * MU_0 * path.a_e;
        let l_0 = k / (0.079 / mu_r + 1e-3);
        // The core reaches B_sat at i = B_sat·A_e·N/L (the gap takes almost all ampere-turns).
        let i_sat = b_sat * path.a_e * f64::from(n) / l_0;
        assert!((l(0.0).l_incremental / l_0 - 1.0).abs() < 1e-9);
        assert!((l(0.5 * i_sat).l_incremental / l_0 - 1.0).abs() < 0.02);
        assert!((l(i_sat).b / b_sat - 1.0).abs() < 0.05);
        assert!((l(20.0 * i_sat).l_incremental / (k / 0.08) - 1.0).abs() < 1e-3);
        for (mu_r, b_sat) in [(1.0, 0.4), (f64::NAN, 0.4), (2000.0, 0.0)] {
            assert!(PermeabilityBias::from_saturation(mu_r, b_sat).is_err());
        }
    }

    #[test]
    fn inductance_override_replaces_reluctance_model() {
        let d = MagneticDesign {
            core: core(),
            material: material(),
            gap: AirGap {
                l_g: 1e-3,
                fringing: false,
            },
            winding: round(10),
            overrides: FieldSolverOverrides {
                ac_factor: None,
                inductance: Some(33e-6),
            },
        };
        let r = d.reluctance().unwrap();
        assert_eq!(r.l, 33e-6);
        assert!((r.a_l - 33e-8).abs() < 1e-20);
    }
}
