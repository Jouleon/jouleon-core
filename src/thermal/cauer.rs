//! Cauer (ladder) thermal networks and the Foster ↔ Cauer conversion.
//!
//! # Topology
//!
//! A Cauer network of `n` stages is the ladder
//!
//! ```text
//!  P ─▶ node 1 ──R_1── node 2 ──R_2── … ── node n ──R_n── ambient
//!         │             │                    │
//!        C_1           C_2                  C_n
//!         │             │                    │
//!      ambient       ambient              ambient
//! ```
//!
//! with the power `P` injected at node 1 (the junction). Its driving-point impedance is the
//! continued fraction
//!
//! `Z(s) = 1 / (s·C_1 + 1 / (R_1 + 1 / (s·C_2 + 1 / (R_2 + … + 1 / (s·C_n + 1 / R_n)))))`.
//!
//! Unlike a Foster network, the nodes of a Cauer ladder are physical temperatures, so a Cauer
//! model of the device can be continued with the interface material and the heat sink
//! ([`Cauer::chain`]). Reference: Infineon AN2008-03 "Thermal equivalent circuit models"
//! (Foster vs. Cauer, and why only the Cauer form may be extended by further elements).
//!
//! # Conversion algorithm
//!
//! Both networks are linear RC one-ports, `Z(s) = e₁ᵀ (s·C + G)⁻¹ e₁` with the diagonal
//! capacitance matrix `C` and the conductance matrix `G`. For the Cauer ladder `G` is
//! tridiagonal; with `D = C^{1/2}` the symmetric matrix `J = D⁻¹ G D⁻¹` is a Jacobi matrix
//! (symmetric tridiagonal) and `Z(s) = (1/C_1) · q₁ᵀ (s·I + J)⁻¹ q₁` with `q₁ = e₁`.
//!
//! A Foster network `Z(s) = Σ R_i / (1 + s·τ_i) = Σ w_i² / (s + λ_i)` with `λ_i = 1/τ_i` and
//! `w_i² = R_i / τ_i` is the same expression in the eigenbasis of `J`: the eigenvalues of `J` are
//! `λ_i` and the first components of the normalised eigenvectors are `w_i / ‖w‖`, with
//! `1/C_1 = ‖w‖²`.
//!
//! - **Foster → Cauer** reconstructs `J` from these spectral data with the Lanczos process
//!   (full re-orthogonalisation) started from `w / ‖w‖` on `diag(λ)`, then reads `R_k`, `C_k`
//!   off `J` stage by stage. This is the numerically stable alternative to the polynomial
//!   continued-fraction expansion of Gerstenmaier/Infineon AN2008-03, which is mathematically
//!   identical (both give the unique Cauer I realisation). References: G. H. Golub, C. F. Van
//!   Loan, "Matrix Computations", 4th ed., §10.1 (Lanczos); W. B. Gragg, W. J. Harrod, "The
//!   numerically stable reconstruction of Jacobi matrices from spectral data", Numer. Math. 44
//!   (1984) 317–335.
//! - **Cauer → Foster** diagonalises `J` with the cyclic Jacobi eigenvalue method
//!   (Golub/Van Loan §8.5), which computes the small eigenvalues of graded positive definite
//!   matrices to high relative accuracy (Demmel, Veselić, SIAM J. Matrix Anal. Appl. 13 (1992)).
//!
//! Stage extraction from `J` (diagonal `α_k`, off-diagonal magnitude `β_k`, 1-based):
//!
//! - `C_1 = 1 / ‖w‖²`, `R_1 = 1 / (α_1·C_1)`,
//! - `C_{k+1} = 1 / (β_k² · R_k² · C_k)`,
//! - `1/R_{k+1} = α_{k+1}·C_{k+1} − 1/R_k`,
//!
//! which follows from `G_kk = 1/R_{k−1} + 1/R_k`, `G_{k,k+1} = −1/R_k` and `J = D⁻¹ G D⁻¹`.

use serde::{Deserialize, Serialize};

use super::{Foster, FosterElement};
use crate::{Error, Result};

/// One stage of a Cauer ladder: capacitance `c` from the stage's node to ambient and the
/// resistance `r` from that node to the next node (or to ambient for the last stage).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CauerElement {
    /// Thermal resistance to the next node in K/W, `r > 0`.
    pub r: f64,
    /// Thermal capacitance of the node in J/K, `c > 0`.
    pub c: f64,
}

/// A Cauer (ladder) thermal network, power injected at the first node. See the module docs
/// for the topology.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Cauer {
    /// Stages from the junction (first) towards ambient (last).
    pub elements: Vec<CauerElement>,
}

impl Cauer {
    /// Creates a Cauer ladder. Every stage needs finite `r > 0` (K/W) and `c > 0` (J/K).
    pub fn new(elements: Vec<CauerElement>) -> Result<Self> {
        let cauer = Self { elements };
        cauer.validate()?;
        Ok(cauer)
    }

    /// Checks that every stage has finite `r > 0` (K/W) and `c > 0` (J/K).
    pub fn validate(&self) -> Result<()> {
        for (k, e) in self.elements.iter().enumerate() {
            if !(e.r.is_finite() && e.r > 0.0 && e.c.is_finite() && e.c > 0.0) {
                return Err(Error::InvalidParameter(format!(
                    "Cauer stage {k}: r = {} K/W and c = {} J/K must be finite and > 0",
                    e.r, e.c
                )));
            }
        }
        Ok(())
    }

    /// Steady-state thermal resistance R_th = Σ R_k in K/W (DC limit of the ladder).
    pub fn r_th(&self) -> f64 {
        self.elements.iter().map(|e| e.r).sum()
    }

    /// Continues this ladder with `other`: the last resistance of `self` then ends at the first
    /// node of `other` instead of at ambient (series connection, e.g. junction–case model
    /// followed by interface and heat sink). Both ladders keep their element values.
    pub fn chain(&self, other: &Cauer) -> Cauer {
        let mut elements = self.elements.clone();
        elements.extend_from_slice(&other.elements);
        Cauer { elements }
    }

    /// Laplace-domain thermal impedance Z(s) in K/W for a real `s ≥ 0` in 1/s, evaluated as the
    /// continued fraction of the module docs (from the ambient end). `Z(0) = R_th`.
    pub fn impedance(&self, s: f64) -> Result<f64> {
        self.validate()?;
        if !(s.is_finite() && s >= 0.0) {
            return Err(Error::InvalidParameter(format!(
                "Laplace variable s = {s} 1/s must be finite and >= 0"
            )));
        }
        let mut z = 0.0; // impedance seen to the right of the current stage's resistance
        for e in self.elements.iter().rev() {
            // admittance at the node: s·C_k + 1/(R_k + Z_rest)
            let y = s * e.c + 1.0 / (e.r + z);
            z = 1.0 / y;
        }
        finite(z, "Cauer impedance")
    }

    /// Converts the ladder to the equivalent Foster network (same Z(s) and Z_th(t)).
    ///
    /// Elements are sorted by ascending τ. See the module docs for the algorithm.
    pub fn to_foster(&self) -> Result<Foster> {
        self.validate()?;
        let n = self.elements.len();
        if n == 0 {
            return Ok(Foster::default());
        }
        // J = D⁻¹ G D⁻¹ (symmetric tridiagonal, positive definite).
        let el = &self.elements;
        let mut a = vec![vec![0.0; n]; n];
        for k in 0..n {
            let g_left = if k > 0 { 1.0 / el[k - 1].r } else { 0.0 };
            a[k][k] = (g_left + 1.0 / el[k].r) / el[k].c;
            if k + 1 < n {
                let off = -1.0 / (el[k].r * (el[k].c * el[k + 1].c).sqrt());
                a[k][k + 1] = off;
                a[k + 1][k] = off;
            }
        }
        let (lambda, v) = jacobi_eigen(a)?;
        let c1 = el[0].c;
        let mut out: Vec<FosterElement> = (0..n)
            .map(|i| {
                let q = v[0][i];
                FosterElement {
                    // w_i² = q_i² / C_1, R_i = w_i² · τ_i = q_i² / (C_1 · λ_i)
                    r: q * q / (c1 * lambda[i]),
                    tau: 1.0 / lambda[i],
                }
            })
            .collect();
        for e in &out {
            if !(e.r.is_finite() && e.r >= 0.0 && e.tau.is_finite() && e.tau > 0.0) {
                return Err(Error::SingularMatrix);
            }
        }
        out.sort_by(|x, y| x.tau.total_cmp(&y.tau));
        Foster::new(out)
    }

    /// Transient thermal impedance Z_th(t) in K/W for a power step at t = 0, `t` in s.
    ///
    /// Computed through the equivalent Foster network (exact modal solution of the ladder):
    /// `Z_th(t) = Σ R_i·(1 − exp(−t/τ_i))`. For many time points call [`Cauer::to_foster`]
    /// once and use [`Foster::z_th`].
    pub fn z_th(&self, t: f64) -> Result<f64> {
        if !t.is_finite() {
            return Err(Error::InvalidParameter(format!("time t = {t} s")));
        }
        Ok(self.to_foster()?.z_th(t))
    }
}

impl Foster {
    /// Laplace-domain thermal impedance `Z(s) = Σ R_i / (1 + s·τ_i)` in K/W for a real
    /// `s ≥ 0` in 1/s. `Z(0) = R_th`.
    pub fn impedance(&self, s: f64) -> Result<f64> {
        if !(s.is_finite() && s >= 0.0) {
            return Err(Error::InvalidParameter(format!(
                "Laplace variable s = {s} 1/s must be finite and >= 0"
            )));
        }
        finite(
            self.elements.iter().map(|e| e.r / (1.0 + s * e.tau)).sum(),
            "Foster impedance",
        )
    }

    /// Converts this Foster network to the equivalent Cauer ladder (same Z(s), Z_th(t) and
    /// R_th; the unique Cauer I realisation).
    ///
    /// Elements with `r = 0` are dropped and elements with exactly equal `τ` are merged
    /// (their resistances add), because they do not add a pole. The ladder has one stage per
    /// remaining element. Time constants so close that the Lanczos process breaks down give
    /// [`Error::InvalidParameter`]; a non-positive or non-finite stage gives
    /// [`Error::SingularMatrix`]. See the module docs for the algorithm and sources.
    ///
    /// Accuracy: for well separated time constants the stages are exact to a few ε
    /// (≤ 1.2e-13 relative against an exact rational continued fraction over 12 decades of τ,
    /// physics review of PR #39). Two time constants with a small relative gap `Δτ/τ` make the
    /// conversion ill conditioned: the error grows like `ε·τ/Δτ` (about 2.6e-9 at
    /// `Δτ/τ = 1e-7`) and the extra stage becomes physically meaningless (tiny R, huge C).
    /// The breakdown guard only catches nearly exact equality. Merge Foster elements with
    /// `Δτ/τ < 1e-6` before converting when the Cauer stages are used as physical values.
    pub fn to_cauer(&self) -> Result<Cauer> {
        // Validate (the fields are public, so the struct may bypass `Foster::new`).
        for e in &self.elements {
            if !(e.r.is_finite() && e.r >= 0.0 && e.tau.is_finite() && e.tau > 0.0) {
                return Err(Error::InvalidParameter(format!(
                    "Foster element r = {} K/W, tau = {} s (need r >= 0, tau > 0)",
                    e.r, e.tau
                )));
            }
        }
        // Merge equal time constants, drop zero resistances. Sorted by τ for determinism.
        let mut el: Vec<FosterElement> = self
            .elements
            .iter()
            .copied()
            .filter(|e| e.r > 0.0)
            .collect();
        el.sort_by(|x, y| x.tau.total_cmp(&y.tau));
        let mut merged: Vec<FosterElement> = Vec::with_capacity(el.len());
        for e in el {
            match merged.last_mut() {
                Some(last) if last.tau == e.tau => last.r += e.r,
                _ => merged.push(e),
            }
        }
        let m = merged.len();
        if m == 0 {
            return Ok(Cauer::default());
        }

        let lam: Vec<f64> = merged.iter().map(|e| 1.0 / e.tau).collect();
        let w2: Vec<f64> = merged.iter().map(|e| e.r / e.tau).collect();
        let norm2: f64 = w2.iter().sum();
        let lam_max = lam.iter().copied().fold(0.0, f64::max);

        // Lanczos on diag(λ) from q₁ = w/‖w‖, full re-orthogonalisation (twice).
        let mut q: Vec<Vec<f64>> = vec![w2.iter().map(|x| (x / norm2).sqrt()).collect()];
        let mut alpha = Vec::with_capacity(m);
        let mut beta: Vec<f64> = Vec::with_capacity(m.saturating_sub(1));
        for k in 0..m {
            let mut v: Vec<f64> = lam.iter().zip(&q[k]).map(|(l, x)| l * x).collect();
            let a_k = dot(&q[k], &v);
            alpha.push(a_k);
            if k + 1 == m {
                break;
            }
            for _ in 0..2 {
                for qj in &q {
                    let h = dot(qj, &v);
                    v.iter_mut().zip(qj).for_each(|(x, y)| *x -= h * y);
                }
            }
            let b_k = dot(&v, &v).sqrt();
            if b_k.is_nan() || b_k <= 1e-13 * lam_max {
                return Err(Error::InvalidParameter(format!(
                    "Foster time constants too close for a Cauer conversion (Lanczos breakdown at stage {})",
                    k + 1
                )));
            }
            beta.push(b_k);
            q.push(v.iter().map(|x| x / b_k).collect());
        }

        // Stage extraction (module docs).
        let mut out = Vec::with_capacity(m);
        let mut c = 1.0 / norm2;
        let mut r = 1.0 / (alpha[0] * c);
        out.push(CauerElement { r, c });
        for k in 1..m {
            let c_next = 1.0 / (beta[k - 1] * beta[k - 1] * r * r * c);
            let g_next = alpha[k] * c_next - 1.0 / r;
            c = c_next;
            r = 1.0 / g_next;
            out.push(CauerElement { r, c });
        }
        for e in &out {
            if !(e.r.is_finite() && e.r > 0.0 && e.c.is_finite() && e.c > 0.0) {
                return Err(Error::SingularMatrix);
            }
        }
        Ok(Cauer { elements: out })
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn finite(x: f64, what: &str) -> Result<f64> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(Error::InvalidParameter(format!("{what} is not finite")))
    }
}

/// Cyclic Jacobi eigenvalue method for a small symmetric matrix (Golub/Van Loan §8.5.3).
///
/// Returns the eigenvalues and the eigenvector matrix `V` (eigenvector `i` is column `i`).
/// Stops when every off-diagonal entry satisfies `|a_pq| ≤ ε·√(|a_pp·a_qq|)` (relative
/// criterion of Demmel/Veselić), so small eigenvalues of graded matrices stay accurate.
pub(super) fn jacobi_eigen(mut a: Vec<Vec<f64>>) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let n = a.len();
    let mut v = vec![vec![0.0; n]; n];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    const MAX_SWEEPS: usize = 100;
    for _ in 0..MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for qi in p + 1..n {
                let apq = a[p][qi];
                if apq == 0.0 || apq.abs() <= f64::EPSILON * (a[p][p] * a[qi][qi]).abs().sqrt() {
                    continue;
                }
                rotated = true;
                // symSchur2: t = tan θ for the rotation that zeroes a_pq.
                let theta = (a[qi][qi] - a[p][p]) / (2.0 * apq);
                let t = if theta >= 0.0 {
                    1.0 / (theta + theta.hypot(1.0))
                } else {
                    -1.0 / (-theta + theta.hypot(1.0))
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                // A ← A·J (columns p, q)
                for row in a.iter_mut() {
                    let (xp, xq) = (row[p], row[qi]);
                    row[p] = c * xp - s * xq;
                    row[qi] = s * xp + c * xq;
                }
                // A ← Jᵀ·A (rows p, q)
                let (top, bottom) = a.split_at_mut(qi);
                for (xp, xq) in top[p].iter_mut().zip(bottom[0].iter_mut()) {
                    let (yp, yq) = (*xp, *xq);
                    *xp = c * yp - s * yq;
                    *xq = s * yp + c * yq;
                }
                // V ← V·J
                for row in v.iter_mut() {
                    let (xp, xq) = (row[p], row[qi]);
                    row[p] = c * xp - s * xq;
                    row[qi] = s * xp + c * xq;
                }
            }
        }
        if !rotated {
            let lambda: Vec<f64> = (0..n).map(|i| a[i][i]).collect();
            if lambda.iter().all(|l| l.is_finite() && *l > 0.0) {
                return Ok((lambda, v));
            }
            return Err(Error::SingularMatrix);
        }
    }
    Err(Error::NoConvergence {
        iterations: MAX_SWEEPS,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel(a: f64, b: f64) -> f64 {
        (a - b).abs() / b.abs()
    }

    #[test]
    fn single_stage_is_identity() {
        // One RC: Foster (R, τ) ≡ Cauer (R, C = τ/R).
        let f = Foster::new(vec![FosterElement { r: 2.0, tau: 0.5 }]).unwrap();
        let c = f.to_cauer().unwrap();
        assert_eq!(c.elements.len(), 1);
        assert!(rel(c.elements[0].r, 2.0) < 1e-14);
        assert!(rel(c.elements[0].c, 0.25) < 1e-14);
    }

    #[test]
    fn jacobi_eigen_2x2() {
        // [[2, 1], [1, 2]] has eigenvalues 1 and 3.
        let (l, v) = jacobi_eigen(vec![vec![2.0, 1.0], vec![1.0, 2.0]]).unwrap();
        let mut l2 = l.clone();
        l2.sort_by(f64::total_cmp);
        assert!((l2[0] - 1.0).abs() < 1e-14 && (l2[1] - 3.0).abs() < 1e-14);
        for x in &v[0] {
            assert!((x.abs() - 0.5f64.sqrt()).abs() < 1e-14);
        }
    }

    #[test]
    fn equal_time_constants_are_merged_and_zero_r_dropped() {
        let f = Foster {
            elements: vec![
                FosterElement { r: 1.0, tau: 1.0 },
                FosterElement { r: 0.0, tau: 3.0 },
                FosterElement { r: 1.0, tau: 1.0 },
            ],
        };
        let c = f.to_cauer().unwrap();
        assert_eq!(c.elements.len(), 1);
        assert!(rel(c.elements[0].r, 2.0) < 1e-14);
        assert!(rel(c.elements[0].c, 0.5) < 1e-14);
    }

    #[test]
    fn empty_networks() {
        assert_eq!(Foster::default().to_cauer().unwrap(), Cauer::default());
        assert_eq!(Cauer::default().to_foster().unwrap(), Foster::default());
        assert_eq!(Cauer::default().z_th(1.0).unwrap(), 0.0);
    }

    #[test]
    fn invalid_inputs_are_errors() {
        assert!(Cauer::new(vec![CauerElement { r: 1.0, c: 0.0 }]).is_err());
        assert!(Cauer::new(vec![CauerElement {
            r: f64::NAN,
            c: 1.0
        }])
        .is_err());
        let bad = Foster {
            elements: vec![FosterElement { r: 1.0, tau: 0.0 }],
        };
        assert!(bad.to_cauer().is_err());
        let ok = Foster::new(vec![FosterElement { r: 1.0, tau: 1.0 }]).unwrap();
        assert!(ok.impedance(-1.0).is_err());
        assert!(ok.to_cauer().unwrap().impedance(f64::NAN).is_err());
        assert!(ok.to_cauer().unwrap().z_th(f64::INFINITY).is_err());
    }

    #[test]
    fn chain_concatenates_and_adds_r_th() {
        let a = Cauer::new(vec![CauerElement { r: 1.0, c: 1.0 }]).unwrap();
        let b = Cauer::new(vec![CauerElement { r: 2.0, c: 3.0 }]).unwrap();
        let ab = a.chain(&b);
        assert_eq!(ab.elements.len(), 2);
        assert_eq!(ab.r_th(), 3.0);
        assert!((ab.impedance(0.0).unwrap() - 3.0).abs() < 1e-14);
    }
}
