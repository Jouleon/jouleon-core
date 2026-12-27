//! Common-mode choke: two coupled windings on a core with a complex permeability.
//!
//! **Model.** Both windings have N turns, are wound so that the common-mode currents add up in the
//! core, and carry the line currents i_1 and i_2 (into the dots, i.e. in the same direction for a
//! common-mode current):
//!
//! ```text
//! v_1 = R·i_1 + L_σ·di_1/dt + L_m·d(i_1 + i_2)/dt,     v_2 likewise
//! ```
//!
//! A differential-mode current (i_2 = −i_1) sees only the leakage, 2·L_σ along both lines. A
//! common-mode current, half in each line, sees L_m + L_σ/2 for the sum of both currents.
//!
//! **Permeability.** The permeability of a ferrite falls with the frequency and gets an imaginary
//! part, the core loss: µ(f) = µ'(f) − j·µ''(f). The magnetizing branch is then
//! Z_m = jω·L_m·µ(f)/µ_i = ω·L_m·(µ'' + j·µ')/µ_i (E. C. Snelling, *Soft Ferrites*, 2nd ed.,
//! ch. 2 and 4), µ_i the value at low frequency. The leakage flux runs mostly through air and is
//! taken as independent of the frequency.
//!
//! **In a circuit** of R, L and C, which the time-domain solver needs, the branch is a network of
//! the second Foster form in parallel with L_m ([`ChokeNetwork`]): with Y_m = µ_i/(µ·jωL_m),
//!
//! ```text
//! µ_i/µ(ω) = 1 + jω·L_m/R_p − ω²·L_m·C_p + Σ_k (L_m/L_k)·jx_k/(1 + jx_k),   x_k = ω·L_k/R_k
//! ```
//!
//! with fixed corner frequencies and values ≥ 0 from a least-squares fit (C. L. Lawson and
//! R. J. Hanson, *Solving Least Squares Problems*, 1974, ch. 23, algorithm NNLS), so that the
//! network is passive for every permeability curve.
//!
//! **Small signals.** The permeability and its losses hold for a small flux density.
//! [`CommonModeChoke::flux_density`] tells how far the core is driven.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use super::harmonics;
use crate::circuit::{Circuit, Complex, NodeId, TransformerWinding};
use crate::losses::magnetics::MU_0;
use crate::losses::{periodic_current_spectrum, WindingResistance};
use crate::passives::{check_non_negative, check_positive, finite};
use crate::{Error, Result};

/// Leakage of the auxiliary winding of [`CommonModeChoke::add_to`] as a part of L_m
/// (dimensionless).
const AUX_LEAKAGE: f64 = 1e-5;

/// One point of a permeability curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PermeabilityPoint {
    /// Frequency in Hz ([`PERMEABILITY_F`]).
    pub f: f64,
    /// Real part µ' of the relative permeability (series form, dimensionless; finite).
    pub mu_re: f64,
    /// Imaginary part µ'' (loss) of the relative permeability (dimensionless; finite, ≥ 0).
    pub mu_im: f64,
}

/// Frequencies in Hz that a permeability curve may have. Ferrites and iron powders lose their
/// permeability far below the upper end; the range bounds the size of the fitted network.
pub const PERMEABILITY_F: std::ops::RangeInclusive<f64> = 1.0..=1e11;

/// Checks a permeability curve: at least one point, ascending frequencies in [`PERMEABILITY_F`],
/// µ' > 0 at the first point, µ'' ≥ 0 and µ ≠ 0 everywhere ([`Error::InvalidParameter`]).
pub fn check_permeability(curve: &[PermeabilityPoint]) -> Result<()> {
    let ok = |p: &PermeabilityPoint| {
        PERMEABILITY_F.contains(&p.f)
            && p.mu_re.is_finite()
            && p.mu_im.is_finite()
            && p.mu_im >= 0.0
            && p.mu_re.hypot(p.mu_im) > 0.0
    };
    if curve.first().is_some_and(|p| p.mu_re > 0.0)
        && curve.iter().all(ok)
        && curve.windows(2).all(|w| w[0].f < w[1].f)
    {
        Ok(())
    } else {
        Err(Error::InvalidParameter(
            "permeability curve: needs points with ascending f from 1 Hz to 1e11 Hz, mu_re > 0 \
             at the first one and mu_im >= 0"
                .into(),
        ))
    }
}

/// Relative permeability µ' − j·µ'' (dimensionless) at `f` in Hz (> 0): linear in lg f between the
/// points of the checked curve. Below the first point µ' is constant and µ'' ∝ f; above the last
/// one its values are held, which says nothing about the material there.
pub fn permeability_at(curve: &[PermeabilityPoint], f: f64) -> Complex {
    let k = curve.partition_point(|p| p.f <= f);
    let (re, im) = if k == 0 {
        (curve[0].mu_re, curve[0].mu_im * f / curve[0].f)
    } else if k == curve.len() {
        (curve[k - 1].mu_re, curve[k - 1].mu_im)
    } else {
        let (a, b) = (curve[k - 1], curve[k]);
        let w = (f / a.f).ln() / (b.f / a.f).ln();
        (
            a.mu_re + w * (b.mu_re - a.mu_re),
            a.mu_im + w * (b.mu_im - a.mu_im),
        )
    };
    Complex::new(re, -im)
}

/// Common-mode choke with two equal windings (module `choke`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommonModeChoke {
    /// Magnetizing inductance L_m at low frequency in H (finite, > 0), referred to one winding.
    pub l_m: f64,
    /// Leakage inductance L_σ of each winding in H (finite, > 0).
    pub l_leak: f64,
    /// DC resistance R of each winding in Ω (finite, ≥ 0).
    pub r: f64,
    /// Capacitance across each winding in F (finite, ≥ 0).
    pub c_par: f64,
    /// Permeability curve; its first µ' belongs to `l_m`. Empty: constant and without loss.
    pub permeability: Vec<PermeabilityPoint>,
}

/// Network of R, L and C for the magnetizing branch of a choke, all parts in parallel with L_m
/// (module `choke`). Without parts for a choke with a constant permeability.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ChokeNetwork {
    /// Resistance R_p in Ω, if any.
    pub r_p: Option<f64>,
    /// Capacitance C_p in F, if any. It stands for the resonance of the material, not for the
    /// winding.
    pub c_p: Option<f64>,
    /// Series circuits (R_k in Ω, L_k in H).
    pub branches: Vec<(f64, f64)>,
    /// Largest deviation of the impedance from the permeability curve, |Z_network/Z_curve − 1|
    /// (dimensionless), over the points of the fit.
    pub error_max: f64,
}

/// Losses of a common-mode choke in W, see [`CommonModeChoke::losses`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct ChokeLosses {
    /// Core loss from the imaginary part of the permeability.
    pub p_core: f64,
    /// Winding losses of both windings.
    pub p_winding: f64,
}

impl ChokeLosses {
    /// Sum in W.
    pub fn total(&self) -> f64 {
        self.p_core + self.p_winding
    }
}

impl CommonModeChoke {
    /// Choke from the values of a data sheet: `l_cm` in H, inductance of one winding with the other
    /// one open; `l_dm` in H, inductance of both windings in series opposition (the stray
    /// inductance, 0 < `l_dm` < 2·`l_cm`); `r` in Ω, resistance of each winding.
    /// L_σ = l_dm/2, L_m = l_cm − l_dm/2. No capacitance, constant permeability.
    ///
    /// Errors: [`Error::InvalidParameter`] outside these ranges.
    pub fn from_data_sheet(l_cm: f64, l_dm: f64, r: f64) -> Result<Self> {
        check_positive("choke l_cm (H)", l_cm)?;
        check_positive("choke l_dm (H)", l_dm)?;
        let c = Self {
            l_m: l_cm - 0.5 * l_dm,
            l_leak: 0.5 * l_dm,
            r,
            c_par: 0.0,
            permeability: Vec::new(),
        };
        c.validate()?;
        Ok(c)
    }

    /// Magnetizing inductance in H of `turns` (≥ 1) on an ungapped core with the cross-section
    /// `a_e` in m² and the path length `l_e` in m: L_m = µ_0·µ_i·N²·A_e/l_e, with µ_i the first µ'
    /// of `curve`.
    ///
    /// Errors: [`Error::InvalidParameter`] for invalid values.
    pub fn l_m_from_core(
        curve: &[PermeabilityPoint],
        turns: u32,
        a_e: f64,
        l_e: f64,
    ) -> Result<f64> {
        check_permeability(curve)?;
        check_positive("choke turns", f64::from(turns))?;
        check_positive("core a_e (m²)", a_e)?;
        check_positive("core l_e (m)", l_e)?;
        finite(
            "magnetizing inductance (H)",
            MU_0 * curve[0].mu_re * f64::from(turns).powi(2) * a_e / l_e,
        )
    }

    /// Checks the ranges documented on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        check_positive("choke l_m (H)", self.l_m)?;
        check_positive("choke l_leak (H)", self.l_leak)?;
        check_non_negative("choke r (Ω)", self.r)?;
        check_non_negative("choke c_par (F)", self.c_par)?;
        if self.permeability.is_empty() {
            Ok(())
        } else {
            check_permeability(&self.permeability)
        }
    }

    /// Impedance of the magnetizing branch, jω·L_m·µ(f)/µ_i, in Ω.
    fn z_m(&self, f: f64) -> Complex {
        let mu = match self.permeability.first() {
            Some(p) => permeability_at(&self.permeability, f) * (1.0 / p.mu_re),
            None => Complex::ONE,
        };
        mu * Complex::new(0.0, 2.0 * PI * f * self.l_m)
    }

    /// `z` in Ω with the capacitance `c` in F in parallel at `f` in Hz.
    fn with_capacitance(z: Complex, c: f64, f: f64) -> Complex {
        (z.recip() + Complex::new(0.0, 2.0 * PI * f * c)).recip()
    }

    /// Impedance in Ω of one winding with the other one open at `f` in Hz (finite, > 0): the curve
    /// "impedance over frequency" of data sheets, R + jω·L_σ + Z_m in parallel with the winding
    /// capacitance. The capacitance of the open winding is taken as acting on the core like the
    /// one of the driven winding, so it counts twice. Above the last point of the curve
    /// ([`permeability_at`]) the value says nothing about the choke.
    ///
    /// Errors: [`Error::InvalidParameter`] for invalid values.
    pub fn impedance(&self, f: f64) -> Result<Complex> {
        self.validate()?;
        check_positive("frequency (Hz)", f)?;
        let w = 2.0 * PI * f;
        // The open winding: its capacitance over its leakage and resistance, parallel to Z_m.
        let z_m = if self.c_par > 0.0 {
            let other = Complex::new(self.r, w * self.l_leak - 1.0 / (w * self.c_par));
            (self.z_m(f).recip() + other.recip()).recip()
        } else {
            self.z_m(f)
        };
        let z = z_m + Complex::new(self.r, w * self.l_leak);
        let z = Self::with_capacitance(z, self.c_par, f);
        if z.is_finite() {
            Ok(z)
        } else {
            Err(Error::NonFinite("choke impedance (Ω)".into()))
        }
    }

    /// Network for the magnetizing branch from the permeability curve, fitted from the first
    /// point to the last one with two corner frequencies per decade and equal weight of the
    /// relative error at every frequency.
    ///
    /// Errors: [`Error::InvalidParameter`] for invalid values.
    pub fn network(&self) -> Result<ChokeNetwork> {
        self.validate()?;
        let curve = &self.permeability;
        let (Some(first), Some(last)) = (curve.first(), curve.last()) else {
            return Ok(ChokeNetwork::default());
        };
        if curve.len() == 1 {
            // One point: only the loss at its frequency is known.
            if first.mu_im == 0.0 {
                return Ok(ChokeNetwork::default());
            }
        }
        let decades = (last.f / first.f).log10();
        let grid = |per_decade: f64| -> Vec<f64> {
            let n = (decades * per_decade).ceil().max(0.0) as usize;
            (0..=n)
                .map(|k| first.f * (last.f / first.f).powf(k as f64 / n.max(1) as f64))
                .collect()
        };
        let f = grid(12.0);
        let corners = if decades > 0.0 { grid(2.0) } else { Vec::new() };
        // Target ν = µ_i/µ, columns relative to |ν|.
        let nu: Vec<Complex> = f
            .iter()
            .map(|&f| permeability_at(curve, f).recip() * first.mu_re)
            .collect();
        let n = corners.len() + 2;
        let w_0 = 2.0 * PI * last.f;
        let basis = |j: usize, f: f64| -> Complex {
            let x = 2.0 * PI * f / w_0;
            match j {
                0 => Complex::new(0.0, x),
                1 => Complex::new(-x * x, 0.0),
                _ => {
                    let y = f / corners[j - 2];
                    Complex::new(y * y, y) * (1.0 / (1.0 + y * y))
                }
            }
        };
        let mut a = vec![vec![0.0; n]; 2 * f.len()];
        let mut b = vec![0.0; 2 * f.len()];
        for (k, (&f, nu)) in f.iter().zip(&nu).enumerate() {
            let scale = 1.0 / nu.abs();
            let rest = (*nu - Complex::ONE) * scale;
            b[2 * k] = rest.re;
            b[2 * k + 1] = rest.im;
            for j in 0..n {
                let z = basis(j, f) * scale;
                a[2 * k][j] = z.re;
                a[2 * k + 1][j] = z.im;
            }
        }
        let x = nnls(&a, &b);
        let error_max = f
            .iter()
            .zip(&nu)
            .map(|(&f, nu)| {
                let fit = (0..n).fold(Complex::ONE, |s, j| s + basis(j, f) * x[j]);
                (*nu / fit - Complex::ONE).abs()
            })
            .fold(0.0, f64::max);
        Ok(ChokeNetwork {
            r_p: (x[0] > 0.0).then(|| self.l_m * w_0 / x[0]),
            c_p: (x[1] > 0.0).then(|| x[1] / (w_0 * w_0 * self.l_m)),
            branches: corners
                .iter()
                .zip(&x[2..])
                .filter(|(_, x)| **x > 0.0)
                .map(|(f_k, x)| {
                    let l = self.l_m / x;
                    (2.0 * PI * f_k * l, l)
                })
                .collect(),
            error_max: finite("choke network", error_max)?,
        })
    }

    /// Adds the choke to the circuit `c`: the transformer `{name}` (winding 1, a → b) and
    /// `{name}.2`, and as far as they exist `{name}.C1`, `{name}.C2` (winding capacitance) and
    /// the parts of `network` ([`Self::network`]) at the auxiliary winding `{name}.3`:
    /// `{name}.RP`, `{name}.CP`, `{name}.R{k}`, `{name}.L{k}`. `lines` are the terminals
    /// (dot, other end) of the windings of line 1 and line 2. All start values are 0.
    ///
    /// Errors: [`Error::InvalidParameter`] for invalid values.
    pub fn add_to(
        &self,
        c: &mut Circuit,
        name: &str,
        lines: [(NodeId, NodeId); 2],
        network: &ChokeNetwork,
    ) -> Result<()> {
        self.validate()?;
        let gnd = NodeId::GROUND;
        let mut windings: Vec<TransformerWinding> = lines
            .iter()
            .map(|&(a, b)| TransformerWinding::new(a, b, 1.0, self.r, self.l_leak))
            .collect();
        let has_network =
            network.r_p.is_some() || network.c_p.is_some() || !network.branches.is_empty();
        let aux = if has_network {
            let aux = c.add_node(&format!("{name}.core"));
            let leak = AUX_LEAKAGE * self.l_m;
            windings.push(TransformerWinding::new(aux, gnd, 1.0, 0.0, leak));
            aux
        } else {
            gnd
        };
        c.transformer(name, self.l_m, &windings, None);
        if self.c_par > 0.0 {
            for (k, (a, b)) in lines.into_iter().enumerate() {
                c.capacitor(&format!("{name}.C{}", k + 1), a, b, self.c_par, 0.0);
            }
        }
        if let Some(r) = network.r_p {
            c.resistor(&format!("{name}.RP"), aux, gnd, r);
        }
        if let Some(cap) = network.c_p {
            c.capacitor(&format!("{name}.CP"), aux, gnd, cap, 0.0);
        }
        for (k, &(r, l)) in network.branches.iter().enumerate() {
            let k = k + 1;
            let m = c.add_node(&format!("{name}.m{k}"));
            c.resistor(&format!("{name}.R{k}"), aux, m, r).inductor(
                &format!("{name}.L{k}"),
                m,
                gnd,
                l,
                0.0,
            );
        }
        Ok(())
    }

    /// Flux density in T in the core under winding 1 and under winding 2 for the winding currents
    /// `i` in A (into the dots), `turns` per winding and the core cross-section `a_e` in m²:
    ///
    /// ```text
    /// B_k = (L_m·(i_1 + i_2) + L_σ·i_k)/(N·A_e)
    /// ```
    ///
    /// from the flux linkage of the winding, ψ_k = N·A_e·B_k. The whole leakage flux counts as if
    /// it ran through the core, so the part of the differential current is an upper bound.
    /// The inductances are those at low flux density.
    ///
    /// Errors: [`Error::InvalidParameter`] for invalid values.
    pub fn flux_density(&self, i: [f64; 2], turns: u32, a_e: f64) -> Result<[f64; 2]> {
        self.validate()?;
        check_positive("choke turns", f64::from(turns))?;
        check_positive("core a_e (m²)", a_e)?;
        let area = f64::from(turns) * a_e;
        let b = i.map(|i_k| (self.l_m * (i[0] + i[1]) + self.l_leak * i_k) / area);
        for b in b {
            finite("choke flux density (T)", b)?;
        }
        Ok(b)
    }

    /// Losses for one period of the winding currents `i_1` and `i_2` in A (into the dots) at the
    /// times `t` in s (as for [`harmonics`]), with `n_harmonics` (≥ 1) harmonics.
    ///
    /// - Winding, each: `winding` at the temperature `t_winding` in °C
    ///   ([`WindingResistance::loss`]); without it `r`·I_rms².
    /// - Core: Σ_k I_cm,k²·Re Z_m(k·f_0), I_cm,k the RMS value of harmonic k of i_1 + i_2 and
    ///   Re Z_m = ω·L_m·µ''/µ_i. This is the small-signal loss: at a large flux density the
    ///   hysteresis loss is higher.
    ///
    /// Errors: [`Error::InvalidParameter`] for invalid values.
    pub fn losses(
        &self,
        t: &[f64],
        i_1: &[f64],
        i_2: &[f64],
        n_harmonics: usize,
        winding: Option<(&WindingResistance, f64)>,
    ) -> Result<ChokeLosses> {
        self.validate()?;
        if i_1.len() != i_2.len() {
            return Err(Error::InvalidParameter(
                "choke losses: both currents need the same number of points".into(),
            ));
        }
        let mut p_winding = 0.0;
        for i in [i_1, i_2] {
            let s = periodic_current_spectrum(t, i, n_harmonics)?;
            p_winding += match winding {
                Some((w, temp)) => w.loss(&s, temp)?.p,
                None => self.r * s.i_rms_total().powi(2),
            };
        }
        let sum: Vec<f64> = i_1.iter().zip(i_2).map(|(a, b)| a + b).collect();
        let h = harmonics(t, &sum, n_harmonics)?;
        let p_core = (1..=n_harmonics)
            .map(|k| h.rms[k - 1].powi(2) * self.z_m(h.frequency(k)).re)
            .sum();
        Ok(ChokeLosses {
            p_core: finite("choke core loss (W)", p_core)?,
            p_winding: finite("choke winding loss (W)", p_winding)?,
        })
    }
}

/// min ‖A·x − b‖ with x ≥ 0 (Lawson and Hanson, algorithm NNLS) for a small, dense A given by rows.
/// The inner problems are solved through the normal equations; the columns are scaled to 1.
fn nnls(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = a[0].len();
    let scale: Vec<f64> = (0..n)
        .map(|j| a.iter().map(|r| r[j] * r[j]).sum::<f64>().sqrt())
        .map(|s| if s > 0.0 { s } else { 1.0 })
        .collect();
    let g: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| a.iter().map(|r| r[i] * r[j]).sum::<f64>() / (scale[i] * scale[j]))
                .collect()
        })
        .collect();
    let h: Vec<f64> = (0..n)
        .map(|j| a.iter().zip(b).map(|(r, b)| r[j] * b).sum::<f64>() / scale[j])
        .collect();
    let mut x = vec![0.0; n];
    let mut free = vec![false; n];
    for _ in 0..10 * n {
        let grad = |j: usize| h[j] - (0..n).map(|i| g[j][i] * x[i]).sum::<f64>();
        let next = (0..n)
            .filter(|&j| !free[j])
            .map(|j| (j, grad(j)))
            .max_by(|p, q| p.1.total_cmp(&q.1));
        match next {
            Some((j, w)) if w > 1e-10 => free[j] = true,
            _ => break,
        }
        loop {
            let set: Vec<usize> = (0..n).filter(|&j| free[j]).collect();
            let Some(z) = solve_spd(&g, &h, &set) else {
                // Columns that cannot be told apart: keep the solution so far.
                return x.iter().zip(&scale).map(|(x, s)| x / s).collect();
            };
            if z.iter().all(|z| *z > 0.0) {
                for (&j, z) in set.iter().zip(&z) {
                    x[j] = *z;
                }
                break;
            }
            let step = set
                .iter()
                .zip(&z)
                .filter(|(_, z)| **z <= 0.0)
                .map(|(&j, z)| x[j] / (x[j] - z))
                .fold(1.0, f64::min);
            for (&j, z) in set.iter().zip(&z) {
                x[j] += step * (z - x[j]);
                if x[j] <= 1e-14 {
                    x[j] = 0.0;
                    free[j] = false;
                }
            }
        }
    }
    x.iter().zip(&scale).map(|(x, s)| x / s).collect()
}

/// Solves the rows and columns `set` of the symmetric positive definite G·x = h by a Cholesky
/// factorisation; `None` if they are not independent.
fn solve_spd(g: &[Vec<f64>], h: &[f64], set: &[usize]) -> Option<Vec<f64>> {
    let n = set.len();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let s = g[set[i]][set[j]] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            if i == j {
                if s < 1e-13 {
                    return None;
                }
                l[i][i] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        y[i] = (h[set[i]] - (0..i).map(|k| l[i][k] * y[k]).sum::<f64>()) / l[i][i];
    }
    for i in (0..n).rev() {
        y[i] = (y[i] - (i + 1..n).map(|k| l[k][i] * y[k]).sum::<f64>()) / l[i][i];
    }
    Some(y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::{AcSource, Waveform};
    use crate::losses::AcResistanceFactor;

    const GND: NodeId = NodeId::GROUND;

    /// Relaxation (Debye) of a material: µ = µ_i/(1 + jf/f_r).
    fn relaxation(mu_i: f64, f_r: f64, to: f64) -> Vec<PermeabilityPoint> {
        (0..=240)
            .map(|k| {
                let f = 1e4 * (to / 1e4).powf(k as f64 / 240.0);
                let mu = Complex::new(1.0, f / f_r).recip() * mu_i;
                PermeabilityPoint {
                    f,
                    mu_re: mu.re,
                    mu_im: -mu.im,
                }
            })
            .collect()
    }

    fn choke(permeability: Vec<PermeabilityPoint>) -> CommonModeChoke {
        CommonModeChoke {
            permeability,
            ..CommonModeChoke::from_data_sheet(2e-3, 20e-6, 0.03).unwrap()
        }
    }

    #[test]
    fn data_sheet_values() {
        let c = choke(Vec::new());
        assert!((c.l_leak - 10e-6).abs() < 1e-18);
        assert!((c.l_m - 1.99e-3).abs() < 1e-15);
        // Constant permeability: R + jω·l_cm.
        let z = c.impedance(1e5).unwrap();
        assert!((z.re - 0.03).abs() < 1e-9);
        assert!((z.im - 2.0 * PI * 1e5 * 2e-3).abs() < 1e-6);
        assert_eq!(c.network().unwrap(), ChokeNetwork::default());
        assert!(CommonModeChoke::from_data_sheet(1e-3, 2.1e-3, 0.0).is_err());
        assert!(CommonModeChoke::from_data_sheet(1e-3, 0.0, 0.0).is_err());
    }

    /// Relaxation: Z_m = jωL_m/(1 + jf/f_r), i.e. L_m in parallel with R_p = 2π·f_r·L_m.
    #[test]
    fn relaxation_is_a_parallel_resistor() {
        let c = choke(relaxation(5000.0, 1.5e6, 30e6));
        let r_p = 2.0 * PI * 1.5e6 * c.l_m;
        let n = c.network().unwrap();
        assert!(n.error_max < 1e-3, "{n:?}");
        assert!((n.r_p.unwrap() / r_p - 1.0).abs() < 1e-3, "{n:?} {r_p}");
        for f in [1e4, 1e5, 1.5e6, 2e7] {
            let w = 2.0 * PI * f;
            let par = (Complex::new(1.0 / r_p, -1.0 / (w * c.l_m))).recip();
            let z = par + Complex::new(c.r, w * c.l_leak);
            assert!((c.impedance(f).unwrap() - z).abs() < 2e-3 * z.abs(), "{f}");
        }
    }

    /// Two relaxations in series cannot be a single resistor; the network must still follow, and
    /// the circuit with the network must have the impedance of the curve (one winding, other open).
    #[test]
    fn circuit_has_the_impedance_of_the_curve() {
        let curve: Vec<PermeabilityPoint> = (0..=60)
            .map(|k| {
                let f = 1e4 * 3e3f64.powf(k as f64 / 60.0);
                let mu = Complex::new(1.0, f / 3e5).recip() * 4000.0
                    + Complex::new(1.0, f / 6e6).recip() * 1500.0;
                PermeabilityPoint {
                    f,
                    mu_re: mu.re,
                    mu_im: -mu.im,
                }
            })
            .collect();
        let c = CommonModeChoke {
            c_par: 15e-12,
            ..choke(curve)
        };
        let n = c.network().unwrap();
        assert!(n.error_max < 0.02, "{}", n.error_max);
        let mut net = Circuit::new();
        let (a, b) = (net.add_node("a"), net.add_node("b"));
        net.current_source("I", GND, a, Waveform::Dc { value: 0.0 });
        c.add_to(&mut net, "L", [(a, GND), (b, GND)], &n).unwrap();
        let f = [1e4, 1e5, 1e6, 3e6, 1e7, 2.9e7];
        let src = AcSource {
            element: "I".into(),
            value: Complex::ONE,
        };
        let x = net.ac_analysis(&[src], &f).unwrap();
        for (k, &f) in f.iter().enumerate() {
            let z = c.impedance(f).unwrap();
            let e = (x.voltage(a, k) - z).abs() / z.abs();
            assert!(e < 0.03, "{f} Hz: {e}");
        }
    }

    /// N = 12, A_e = 1 cm², L_m = 1.99 mH, L_σ = 10 µH; i_cm = 20 mA, i_dm = 10 A:
    /// B_1 = (1.99 mH·20 mA + 10 µH·10.01 A)/(12·1 cm²) = (39.8 + 100.1) µVs/1.2e-3 m² = 116.6 mT,
    /// B_2 = (39.8 − 99.9) µVs/1.2e-3 m² = −50.1 mT.
    /// A curve that no material has is an error, not a network without end.
    #[test]
    fn curves_outside_the_range_are_errors() {
        let point = |f, mu_re| PermeabilityPoint {
            f,
            mu_re,
            mu_im: 1.0,
        };
        let mut choke = CommonModeChoke::from_data_sheet(1e-3, 1e-5, 0.01).unwrap();
        for (a, b) in [(1e-200, 1e200), (0.9, 1e6), (1e4, 1.1e11)] {
            choke.permeability = vec![point(a, 5000.0), point(b, 1.0)];
            assert!(matches!(choke.network(), Err(Error::InvalidParameter(_))));
        }
        choke.permeability = vec![point(1.0, 5000.0), point(1e11, 1.0)];
        assert!(choke.network().is_ok());
    }

    #[test]
    fn flux_density_matches_the_hand_calculation() {
        let b = choke(Vec::new())
            .flux_density([10.01, -9.99], 12, 1e-4)
            .unwrap();
        assert!((b[0] - 139.9e-6 / 1.2e-3).abs() < 1e-9);
        assert!((b[1] + 60.1e-6 / 1.2e-3).abs() < 1e-9);
    }

    /// Sine of 100 mA peak at 100 kHz in both lines on 10 A of line current: the winding loss is
    /// 2·R·(10² + 0.1²/2), the core loss (0.2²/2)·ωL_m·µ''/µ_i with µ''/µ_i = 0.1.
    #[test]
    fn losses_match_the_hand_calculation() {
        let point = |f| PermeabilityPoint {
            f,
            mu_re: 5000.0,
            mu_im: 500.0,
        };
        let c = choke(vec![point(5e4), point(2e5)]);
        let n = 4000;
        let t: Vec<f64> = (0..=n).map(|k| 1e-5 * k as f64 / n as f64).collect();
        let cm: Vec<f64> = t.iter().map(|t| 0.1 * (2e5 * PI * t).sin()).collect();
        let i_1: Vec<f64> = cm.iter().map(|x| 10.0 + x).collect();
        let i_2: Vec<f64> = cm.iter().map(|x| -10.0 + x).collect();
        let p = c.losses(&t, &i_1, &i_2, 20, None).unwrap();
        let winding = 2.0 * 0.03 * (100.0 + 0.005);
        let core = 0.02 * 2.0 * PI * 1e5 * c.l_m * 0.1;
        assert!((p.p_winding / winding - 1.0).abs() < 1e-6);
        assert!((p.p_core / core - 1.0).abs() < 1e-4);
        assert!((p.total() - winding - core).abs() < 1e-3);
        // A winding with a table of R_ac takes the place of r.
        let w = WindingResistance {
            r_dc_20: 0.03,
            alpha_t: 0.0,
            ac_factor: AcResistanceFactor::None,
        };
        let q = c.losses(&t, &i_1, &i_2, 20, Some((&w, 80.0))).unwrap();
        assert!((q.p_winding / p.p_winding - 1.0).abs() < 1e-9);
        assert!(c.losses(&t, &i_1, &i_2[1..], 20, None).is_err());
    }

    /// Toroid with µ_i = 5000, N = 10, A_e = 100 mm², l_e = 100 mm:
    /// L = 4π·10⁻⁷·5000·100·10⁻⁴/0.1 = 628.3 µH.
    #[test]
    fn inductance_from_the_core() {
        let curve = relaxation(5000.0, 1.5e6, 30e6);
        let l = CommonModeChoke::l_m_from_core(&curve, 10, 1e-4, 0.1).unwrap();
        assert!((l / 628.3e-6 - 1.0).abs() < 1e-3, "{l}");
        assert!(CommonModeChoke::l_m_from_core(&[], 10, 1e-4, 0.1).is_err());
    }

    #[test]
    fn bad_curves_are_errors() {
        let p = |f, mu_re, mu_im| PermeabilityPoint { f, mu_re, mu_im };
        for curve in [
            vec![p(1e5, 0.0, 1.0)],
            vec![p(1e5, 10.0, -1.0)],
            vec![p(1e5, 10.0, 1.0), p(1e5, 9.0, 1.0)],
            vec![p(1e5, 10.0, 1.0), p(2e5, 0.0, 0.0)],
            vec![p(f64::NAN, 10.0, 1.0)],
        ] {
            assert!(choke(curve).validate().is_err());
        }
    }
}
