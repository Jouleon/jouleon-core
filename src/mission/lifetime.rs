//! Lifetime (power-cycling) models on rainflow cycles of the junction temperature and the
//! Palmgren–Miner damage sum.
//!
//! - **LESIT** (Held, Jacob, Nicoletti, Scacco, Poech, "Fast power cycling test for IGBT
//!   modules in traction application", PEDS 1997):
//!   `N_f = A · ΔT_j^α · exp(E_a / (k_B · T_m))` with `T_m` the mean junction temperature in K.
//!   Published fit: `A = 302 500`, `α = −5.039`, `E_a = 9.89·10⁻²⁰ J` (0.617 eV). Validity of
//!   the test data: ΔT_j 30…80 K, T_m 60…100 °C.
//! - **Bayerer / CIPS 2008** (Bayerer, Herrmann, Licht, Lutz, Feller, "Model for power cycling
//!   lifetime of IGBT modules – various factors influencing lifetime", CIPS 2008):
//!   `N_f = K · ΔT_j^β1 · exp(β2 / (T_j,min + 273 K)) · t_on^β3 · I^β4 · V^β5 · D^β6` with
//!   ΔT_j in K, T_j,min in °C, heating time `t_on` in s, current per bond foot `I` in A,
//!   blocking voltage class `V` in units of 100 V and bond wire diameter `D` in µm. Published
//!   coefficients: `K = 9.30·10¹⁴`, `β1 = −4.416`, `β2 = 1285`, `β3 = −0.463`, `β4 = −0.716`,
//!   `β5 = −0.761`, `β6 = −0.5`. Validity of the test data: ΔT_j 45…150 K, T_j,min 20…120 °C,
//!   t_on 1…15 s, I 3…23 A, V 6…33 (600…3300 V), D 75…500 µm. The API takes the voltage in V
//!   and the diameter in m and converts to the fit units inside.
//!
//! **Miner sum:** `D = Σ n_i / N_f,i` over the counted cycles (half cycles count 0.5). Per
//! cycle `T_m` is the cycle mean and `T_j,min = mean − range/2`. The profile is consumed when
//! `D = 1`, so the profile can be repeated `1/D` times (time to failure `duration/D`). Cycles outside the validity range are
//! still evaluated (extrapolated) and counted in [`LifetimeResult::cycles_outside_range`].
//! Cycles with a zero range cause no damage.

use serde::{Deserialize, Serialize};

use super::RainflowCycle;
use crate::{Error, Result};

/// Boltzmann constant in J/K (CODATA 2018, exact).
pub const K_BOLTZMANN: f64 = 1.380_649e-23;

/// A power-cycling lifetime model `N_f(ΔT_j, T_j)` (module docs).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case")]
pub enum LifetimeModel {
    /// LESIT: `N_f = a · ΔT^alpha · exp(e_a / (k_B · T_m))`. A missing coefficient takes
    /// the published value ([`LifetimeModel::lesit`]).
    Lesit {
        /// Scale factor `A` (cycles · K^−α).
        #[serde(default = "lesit_a")]
        a: f64,
        /// Exponent `α` of ΔT_j (dimensionless, < 0).
        #[serde(default = "lesit_alpha")]
        alpha: f64,
        /// Activation energy `E_a` in J.
        #[serde(default = "lesit_e_a")]
        e_a: f64,
    },
    /// Bayerer / CIPS 2008 with the published coefficients and these test conditions. One
    /// `t_on` applies to every counted cycle; rainflow cycles of a mission have their own
    /// heating times, so their N_f is an extrapolation in t_on (flagged only through the fit
    /// range of the other quantities).
    Bayerer {
        /// Heating time per cycle `t_on` in s (> 0; fit range 1…15 s).
        t_on: f64,
        /// Current per bond foot in A (> 0; fit range 3…23 A).
        i_bond: f64,
        /// Blocking voltage class of the chip in V (> 0; fit range 600…3300 V).
        v_block: f64,
        /// Bond wire diameter in m (> 0; fit range 75…500 µm).
        d_bond: f64,
    },
}

/// Published LESIT scale factor (cycles · K^−α).
fn lesit_a() -> f64 {
    302_500.0
}
/// Published LESIT exponent (dimensionless).
fn lesit_alpha() -> f64 {
    -5.039
}
/// Published LESIT activation energy in J (0.617 eV).
fn lesit_e_a() -> f64 {
    9.89e-20
}

impl LifetimeModel {
    /// LESIT with the published coefficients (module docs).
    pub fn lesit() -> Self {
        LifetimeModel::Lesit {
            a: lesit_a(),
            alpha: lesit_alpha(),
            e_a: lesit_e_a(),
        }
    }

    /// Bayerer / CIPS 2008 for the given test conditions (SI units, see the fields).
    pub fn bayerer(t_on: f64, i_bond: f64, v_block: f64, d_bond: f64) -> Self {
        LifetimeModel::Bayerer {
            t_on,
            i_bond,
            v_block,
            d_bond,
        }
    }

    /// Checks the parameters (all finite and > 0; LESIT `alpha` finite).
    pub fn validate(&self) -> Result<()> {
        let bad = |name: &str, v: f64| {
            Err(Error::InvalidParameter(format!(
                "lifetime model: {name} = {v} must be finite and > 0"
            )))
        };
        match *self {
            LifetimeModel::Lesit { a, alpha, e_a } => {
                if !(a.is_finite() && a > 0.0) {
                    return bad("A", a);
                }
                if !alpha.is_finite() {
                    return Err(Error::InvalidParameter(format!(
                        "lifetime model: alpha = {alpha} must be finite"
                    )));
                }
                if !(e_a.is_finite() && e_a >= 0.0) {
                    return Err(Error::InvalidParameter(format!(
                        "lifetime model: E_a = {e_a} J must be finite and >= 0"
                    )));
                }
            }
            LifetimeModel::Bayerer {
                t_on,
                i_bond,
                v_block,
                d_bond,
            } => {
                for (n, v) in [
                    ("t_on", t_on),
                    ("i_bond", i_bond),
                    ("v_block", v_block),
                    ("d_bond", d_bond),
                ] {
                    if !(v.is_finite() && v > 0.0) {
                        return bad(n, v);
                    }
                }
            }
        }
        Ok(())
    }

    /// Cycles to failure for a cycle with junction temperature swing `range` in K (> 0) and
    /// mean `mean` in °C. Returns `f64::INFINITY` for `range = 0`.
    pub fn cycles_to_failure(&self, range: f64, mean: f64) -> Result<f64> {
        self.validate()?;
        if !(range.is_finite() && range >= 0.0 && mean.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "lifetime: cycle range {range} K / mean {mean} °C must be finite (range >= 0)"
            )));
        }
        if range == 0.0 {
            return Ok(f64::INFINITY);
        }
        let n = match *self {
            LifetimeModel::Lesit { a, alpha, e_a } => {
                let t_m = mean + 273.15;
                if t_m <= 0.0 {
                    return Err(Error::InvalidParameter(format!(
                        "lifetime: mean temperature {mean} °C below absolute zero"
                    )));
                }
                a * range.powf(alpha) * (e_a / (K_BOLTZMANN * t_m)).exp()
            }
            LifetimeModel::Bayerer {
                t_on,
                i_bond,
                v_block,
                d_bond,
            } => {
                let t_min = mean - 0.5 * range;
                // The published fit uses T_j,min + 273 (not 273.15).
                let t_k = t_min + 273.0;
                if t_k <= 0.0 {
                    return Err(Error::InvalidParameter(format!(
                        "lifetime: T_j,min {t_min} °C below absolute zero"
                    )));
                }
                BAYERER_K
                    * range.powf(BAYERER_BETA[0])
                    * (BAYERER_BETA[1] / t_k).exp()
                    * t_on.powf(BAYERER_BETA[2])
                    * i_bond.powf(BAYERER_BETA[3])
                    * (v_block / 100.0).powf(BAYERER_BETA[4])
                    * (d_bond * 1e6).powf(BAYERER_BETA[5])
            }
        };
        if !n.is_finite() {
            return Err(Error::NonFinite(format!(
                "cycles to failure for ΔT = {range} K, T_m = {mean} °C"
            )));
        }
        Ok(n)
    }

    /// Whether a cycle lies inside the test range of the fit (module docs).
    pub fn in_range(&self, range: f64, mean: f64) -> bool {
        match *self {
            LifetimeModel::Lesit { .. } => {
                (30.0..=80.0).contains(&range) && (60.0..=100.0).contains(&mean)
            }
            LifetimeModel::Bayerer {
                t_on,
                i_bond,
                v_block,
                d_bond,
            } => {
                let t_min = mean - 0.5 * range;
                (45.0..=150.0).contains(&range)
                    && (20.0..=120.0).contains(&t_min)
                    && (1.0..=15.0).contains(&t_on)
                    && (3.0..=23.0).contains(&i_bond)
                    && (600.0..=3300.0).contains(&v_block)
                    && (75e-6..=500e-6).contains(&d_bond)
            }
        }
    }

    /// Palmgren–Miner damage of one pass of `cycles` (module docs) that lasts `duration` s
    /// (finite, > 0; the mission duration including its repetitions).
    pub fn miner_damage(&self, cycles: &[RainflowCycle], duration: f64) -> Result<LifetimeResult> {
        self.validate()?;
        if !(duration.is_finite() && duration > 0.0) {
            return Err(Error::InvalidParameter(format!(
                "lifetime: duration = {duration} s must be finite and > 0"
            )));
        }
        let mut damage = 0.0;
        let mut outside = 0.0;
        let mut counted = 0.0;
        for c in cycles {
            if c.range == 0.0 {
                continue;
            }
            let n_f = self.cycles_to_failure(c.range, c.mean)?;
            damage += c.count / n_f;
            counted += c.count;
            if !self.in_range(c.range, c.mean) {
                outside += c.count;
            }
        }
        let repetitions = (damage > 0.0).then_some(1.0 / damage);
        Ok(LifetimeResult {
            damage,
            repetitions,
            life: repetitions.map(|r| r * duration),
            cycles: counted,
            cycles_outside_range: outside,
        })
    }
}

/// Miner damage per heat source of a mission result ([`super::MissionResult::cycles_repeating`]: one pass of the mission repeated until failure; `cycles` when that is empty) over
/// the mission duration `duration` in s: one [`LifetimeResult`] per entry of `sources` (indices
/// into the result's sources, e.g. only the semiconductors).
///
/// # Errors
///
/// [`Error::InvalidParameter`] for an invalid model or duration or a source index out of
/// range; the errors of [`LifetimeModel::miner_damage`].
pub fn mission_lifetime(
    model: &LifetimeModel,
    result: &super::MissionResult,
    sources: &[usize],
    duration: f64,
) -> Result<Vec<LifetimeResult>> {
    sources
        .iter()
        .map(|&k| {
            // Life = repetitions of the mission: count one pass of the repeated history
            // (residue closed), not the half cycles of a single pass.
            let cycles = if result.cycles_repeating.is_empty() {
                &result.cycles
            } else {
                &result.cycles_repeating
            };
            let c = cycles.get(k).ok_or_else(|| {
                Error::InvalidParameter(format!(
                    "lifetime: source {k} out of range ({} sources)",
                    result.cycles.len()
                ))
            })?;
            model.miner_damage(c, duration)
        })
        .collect()
}

/// Scale factor `K` of Bayerer / CIPS 2008 (cycles).
const BAYERER_K: f64 = 9.30e14;
/// Exponents β1…β6 of Bayerer / CIPS 2008.
const BAYERER_BETA: [f64; 6] = [-4.416, 1285.0, -0.463, -0.716, -0.761, -0.5];

/// Damage of one pass of a cycle list (see [`LifetimeModel::miner_damage`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LifetimeResult {
    /// Miner damage sum `D = Σ n_i / N_f,i` of one pass (dimensionless, ≥ 0).
    pub damage: f64,
    /// Passes to failure `1 / D`; `None` when `D = 0` (no damaging cycle).
    pub repetitions: Option<f64>,
    /// Time to failure `duration / D` in s; `None` when `D = 0`.
    pub life: Option<f64>,
    /// Number of counted cycles with a non-zero range (half cycles count 0.5).
    pub cycles: f64,
    /// Cycles (half cycles count 0.5) outside the test range of the fit (extrapolated).
    pub cycles_outside_range: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel(a: f64, b: f64) -> f64 {
        ((a - b) / b).abs()
    }

    /// LESIT at ΔT = 60 K, T_m = 80 °C by hand: E_a/(k_B·353.15 K) = 20.284009,
    /// −5.039·ln 60 = −20.631402, so N_f = 302 500 · e^(−0.347393) = 302 500 · 0.7065276
    /// = 213 724.6.
    #[test]
    fn lesit_hand_value() {
        let n = LifetimeModel::lesit()
            .cycles_to_failure(60.0, 80.0)
            .unwrap();
        assert!(rel(n, 213_724.6) < 1e-6, "{n}");
        assert!(LifetimeModel::lesit().in_range(60.0, 80.0));
        assert!(!LifetimeModel::lesit().in_range(90.0, 80.0));
    }

    /// Bayerer at ΔT = 80 K, T_j,min = 40 °C, t_on = 2 s, I = 10 A, 1200 V, 300 µm: product of
    /// the factors 9.30e14 · 80^−4.416 (3.944161e-9) · e^(1285/313) (60.66891) · 2^−0.463
    /// (0.7254761) · 10^−0.716 (0.1923092) · 12^−0.761 (0.1509187) · 300^−0.5 (0.05773503)
    /// = 270 526.17.
    #[test]
    fn bayerer_hand_value_and_miner() {
        let m = LifetimeModel::bayerer(2.0, 10.0, 1200.0, 300e-6);
        let n80 = m.cycles_to_failure(80.0, 80.0).unwrap();
        assert!(rel(n80, 270_526.17) < 1e-7, "{n80}");
        let n50 = m.cycles_to_failure(50.0, 65.0).unwrap();
        assert!(rel(n50, 2_155_773.50) < 1e-7, "{n50}");
        let cycles = [
            RainflowCycle {
                range: 80.0,
                mean: 80.0,
                count: 1000.0,
            },
            RainflowCycle {
                range: 80.0,
                mean: 80.0,
                count: 0.5,
            },
            RainflowCycle {
                range: 50.0,
                mean: 65.0,
                count: 5000.0,
            },
            RainflowCycle {
                range: 0.0,
                mean: 65.0,
                count: 1.0,
            },
        ];
        let r = m.miner_damage(&cycles, 3600.0).unwrap();
        // D = 1000.5/270526.17 + 5000/2155773.50 = 3.698359e-3 + 2.319342e-3.
        assert!(rel(r.damage, 6.017701e-3) < 1e-6, "{}", r.damage);
        assert!(rel(r.repetitions.unwrap(), 166.1764) < 1e-6);
        assert!(rel(r.life.unwrap(), 166.1764 * 3600.0) < 1e-6);
        assert_eq!(r.cycles, 6000.5);
        assert_eq!(r.cycles_outside_range, 0.0);
    }

    #[test]
    fn invalid_parameters_are_rejected() {
        assert!(LifetimeModel::bayerer(0.0, 10.0, 1200.0, 300e-6)
            .cycles_to_failure(50.0, 60.0)
            .is_err());
        assert!(LifetimeModel::lesit()
            .cycles_to_failure(-1.0, 60.0)
            .is_err());
        assert_eq!(
            LifetimeModel::lesit().cycles_to_failure(0.0, 60.0).unwrap(),
            f64::INFINITY
        );
        let r = LifetimeModel::lesit().miner_damage(&[], 1.0).unwrap();
        assert_eq!(r.damage, 0.0);
        assert_eq!(r.repetitions, None);
        assert!(LifetimeModel::lesit().miner_damage(&[], 0.0).is_err());
    }
}
