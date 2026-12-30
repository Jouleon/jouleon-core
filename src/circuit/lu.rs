//! LU factorisation of MNA and nodal systems: dense for small systems, sparse otherwise.
//!
//! [`Lu::factor`] takes an assembled [`SparseMatrix`]. Systems below [`DENSE_MAX_DIM`]
//! unknowns use the dense factorisation of this module, larger ones the sparse left-looking LU
//! of [`super::sparse`] (KLU-style, symbolic analysis cached per pattern). Both equilibrate the
//! matrix the same way and apply the same singularity test, so the choice changes results only
//! in the rounding.
//!
//! Dense algorithm: Doolittle elimination with partial pivoting, P·A = L·U (Golub & Van Loan,
//! *Matrix Computations*, 4th ed., Alg. 3.4.1). The factors are kept so that several right-hand
//! sides can be solved with one factorisation (transient steps with unchanged step size and
//! topology).
//!
//! MNA entries mix units (S, dimensionless ±1 couplings, Ω for inductor companions), so the
//! matrix is first equilibrated: D_r·A·D_c with row scales D_r = 1/max_j|a_ij| and then column
//! scales D_c = 1/max_i|(D_r·A)_ij| (Golub & Van Loan, §3.5.2). The scales are rounded to powers
//! of two, so scaling adds no round-off. The singularity test then compares each pivot with
//! `n · ε` times the largest scaled entry (≤ 2), which no longer depends on the units.

use super::sparse::{SparseLu, SparseMatrix};
use crate::{Error, Result};

/// Systems with fewer unknowns than this are factorised dense. Measured crossover (K1, #248;
/// factor + solve, release build, RC-ladder MNA matrices): 5 unknowns dense 0.5–0.8 µs vs
/// sparse 0.8–1.2 µs, 7 about equal (0.8–1.2 µs), 10 dense 1.5–2.4 µs vs sparse 1.1–2.0 µs,
/// 22 dense 10–12 µs vs sparse 2–4 µs (the 21-unknown full-bridge step matrix: dense 7.0 µs,
/// sparse 2.6 µs).
pub(crate) const DENSE_MAX_DIM: usize = 8;

/// LU factors of a square system, dense or sparse.
#[derive(Debug, Clone)]
pub(crate) enum Lu {
    Dense(DenseLu),
    Sparse(SparseLu),
}

impl Lu {
    /// Factorises the assembled matrix `a`: dense below [`DENSE_MAX_DIM`] unknowns, sparse
    /// otherwise (the sparse symbolic analysis is cached in `a`).
    ///
    /// Errors as [`DenseLu::factor`].
    pub(crate) fn factor(a: &mut SparseMatrix) -> Result<Self> {
        if a.dim() < DENSE_MAX_DIM {
            Ok(Self::Dense(DenseLu::factor(a.to_dense(), a.dim())?))
        } else {
            Ok(Self::Sparse(SparseLu::factor(a)?))
        }
    }

    /// Numerically refactorises `a` in place reusing existing storage (and pivot sequence for
    /// sparse LU). Returns `Ok(true)` if `self` now holds the factors of `a`, or `Ok(false)` if
    /// the caller should fall back to [`Self::factor`].
    ///
    /// On `Ok(false)` or `Err`, `self` may hold partially overwritten state and must be replaced
    /// via [`Self::factor`] before solving.
    pub(crate) fn refactor(&mut self, a: &mut SparseMatrix) -> Result<bool> {
        match self {
            Self::Dense(f) if a.dim() == f.n && a.dim() < DENSE_MAX_DIM => {
                f.refactor_from_sparse(a)?;
                Ok(true)
            }
            Self::Sparse(f) if a.dim() >= DENSE_MAX_DIM => f.refactor(a),
            _ => Ok(false),
        }
    }

    /// Factorises the row-major dense `n × n` matrix `a` (errors as [`DenseLu::factor`]).
    pub(crate) fn factor_dense(a: Vec<f64>, n: usize) -> Result<Self> {
        Ok(Self::Dense(DenseLu::factor(a, n)?))
    }

    /// Stored entries of the factors L and U (count): n² for the dense factorisation, the
    /// entries of L (unit diagonal included) and U for the sparse one.
    pub(crate) fn nnz(&self) -> usize {
        match self {
            Self::Dense(f) => f.n * f.n,
            Self::Sparse(f) => f.factor_nnz(),
        }
    }

    /// Solves A·x = b with the stored factors. Non-finite results give [`Error::NonFinite`].
    pub(crate) fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let (mut work, mut x) = (Vec::new(), Vec::new());
        self.solve_into(b, &mut work, &mut x)?;
        Ok(x)
    }

    /// [`Self::solve`] into `x`, with the buffer `work`; both keep their memory between calls.
    pub(crate) fn solve_into(
        &self,
        b: &[f64],
        work: &mut Vec<f64>,
        x: &mut Vec<f64>,
    ) -> Result<()> {
        match self {
            Self::Dense(f) => f.solve_into(b, x)?,
            Self::Sparse(f) => f.solve_into(b, work, x)?,
        }
        #[cfg(test)]
        roundoff::apply(x);
        Ok(())
    }
}

/// Test hook (#359): perturbs every solution of [`Lu::solve`] by a few ulp, as a different but
/// equally backward-stable factorisation would (another summation order, a fused multiply-add).
/// Unit tests only; the product has no such state.
#[cfg(test)]
pub(crate) mod roundoff {
    use std::cell::Cell;

    thread_local! {
        /// (xorshift64 state, largest perturbation in units of ε·|x|); state 0 = off.
        static STATE: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
    }

    /// Runs `f` with every LU solution on this thread perturbed: each component x becomes
    /// x·(1 + k·ε) with k uniform in −`ulps`..=`ulps`, drawn from a generator seeded with
    /// `seed` (reproducible).
    pub(crate) fn with<R>(seed: u64, ulps: u64, f: impl FnOnce() -> R) -> R {
        STATE.with(|s| s.set((seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, ulps)));
        let r = f();
        STATE.with(|s| s.set((0, 0)));
        r
    }

    pub(crate) fn apply(x: &mut [f64]) {
        STATE.with(|s| {
            let (mut st, ulps) = s.get();
            if st == 0 {
                return;
            }
            for v in x.iter_mut() {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                let k = (st % (2 * ulps + 1)) as f64 - ulps as f64;
                *v += k * f64::EPSILON * *v;
            }
            s.set((st, ulps));
        });
    }
}

/// Dense LU factors of a square matrix (dimensionless storage; units are those of the system).
#[derive(Debug, Clone)]
pub(crate) struct DenseLu {
    n: usize,
    /// Row-major packed L (unit diagonal, below) and U (on and above the diagonal).
    lu: Vec<f64>,
    /// Row permutation: row `k` of P·A is row `perm[k]` of A.
    perm: Vec<usize>,
    /// Row scales D_r (powers of two).
    row_scale: Vec<f64>,
    /// Column scales D_c (powers of two).
    col_scale: Vec<f64>,
    /// Reciprocal of U's diagonal (1 / U(i, i)).
    u_diag_inv: Vec<f64>,
}

/// 1/m rounded to a power of two (m > 0, finite): 2^−round(log2 m).
pub(crate) fn inv_pow2(m: f64) -> f64 {
    const FRACTION: u64 = (1 << 52) - 1;
    let bits = m.to_bits();
    let exponent = (bits >> 52) as i64 - 1023;
    // Every matrix entry of a circuit lies here; the calls below cost as much as a division each.
    if (-1000..1000).contains(&exponent) {
        // m = f·2^exponent with 1 ≤ f < 2; log2 f rounds up from √2 on.
        let f = f64::from_bits(bits & FRACTION | 1023 << 52);
        let k = exponent + i64::from(f > std::f64::consts::SQRT_2);
        return f64::from_bits(((1023 - k) as u64) << 52);
    }
    2f64.powi(-(m.log2().round() as i32))
}

impl DenseLu {
    /// Factorises the row-major `n × n` matrix `a`.
    ///
    /// Returns [`Error::NonFinite`] for a non-finite entry and [`Error::SingularMatrix`] for a
    /// zero row or column, or when a pivot of the equilibrated matrix is below
    /// `n · ε · max|scaled a_ij|` (ε = machine epsilon).
    pub(crate) fn factor(a: Vec<f64>, n: usize) -> Result<Self> {
        debug_assert_eq!(a.len(), n * n);
        let mut out = Self {
            n,
            lu: a,
            perm: Vec::with_capacity(n),
            row_scale: Vec::with_capacity(n),
            col_scale: Vec::with_capacity(n),
            u_diag_inv: Vec::with_capacity(n),
        };
        out.factor_in_place()?;
        Ok(out)
    }

    /// Copies `a` into `self.lu` and factorises in place with zero heap allocations.
    fn refactor_from_sparse(&mut self, a: &SparseMatrix) -> Result<()> {
        a.write_dense(&mut self.lu);
        self.factor_in_place()
    }

    fn factor_in_place(&mut self) -> Result<()> {
        let n = self.n;
        let a = &mut self.lu;
        if a.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite("MNA matrix entry".into()));
        }
        let max_abs = |it: &mut dyn Iterator<Item = f64>| it.fold(0.0_f64, |m, v| m.max(v.abs()));
        self.row_scale.clear();
        for i in 0..n {
            let m = max_abs(&mut a[i * n..(i + 1) * n].iter().copied());
            if m == 0.0 {
                return Err(Error::SingularMatrix);
            }
            let r = inv_pow2(m);
            a[i * n..(i + 1) * n].iter_mut().for_each(|v| *v *= r);
            self.row_scale.push(r);
        }
        self.col_scale.clear();
        for j in 0..n {
            let m = max_abs(&mut (0..n).map(|i| a[i * n + j]));
            if m == 0.0 {
                return Err(Error::SingularMatrix);
            }
            let c = inv_pow2(m);
            (0..n).for_each(|i| a[i * n + j] *= c);
            self.col_scale.push(c);
        }
        let scale = max_abs(&mut a.iter().copied());
        let tol = scale * f64::EPSILON * n as f64;
        self.perm.clear();
        self.perm.extend(0..n);
        self.u_diag_inv.clear();
        for k in 0..n {
            // Pivot: largest |a_ik| for i >= k; the first one wins on ties (deterministic).
            let mut p = k;
            for i in k + 1..n {
                if a[i * n + k].abs() > a[p * n + k].abs() {
                    p = i;
                }
            }
            if a[p * n + k].abs() <= tol {
                return Err(Error::SingularMatrix);
            }
            if p != k {
                for j in 0..n {
                    a.swap(k * n + j, p * n + j);
                }
                self.perm.swap(k, p);
            }
            let pivot = a[k * n + k];
            self.u_diag_inv.push(1.0 / pivot);
            for i in k + 1..n {
                let m = a[i * n + k] / pivot;
                a[i * n + k] = m;
                if m != 0.0 {
                    for j in k + 1..n {
                        a[i * n + j] -= m * a[k * n + j];
                    }
                }
            }
        }
        Ok(())
    }

    /// Solves A·x = b with the stored factors. Non-finite results give [`Error::NonFinite`].
    #[cfg(test)]
    pub(crate) fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let mut x = Vec::new();
        self.solve_into(b, &mut x)?;
        Ok(x)
    }

    /// Solves A·x = b into `x`, whose memory is reused. Errors as [`Self::solve`].
    fn solve_into(&self, b: &[f64], x: &mut Vec<f64>) -> Result<()> {
        let n = self.n;
        // D_r·A·D_c·y = D_r·b, x = D_c·y.
        x.resize(n, 0.0);
        for (xi, &p) in x.iter_mut().zip(&self.perm) {
            *xi = b[p] * self.row_scale[p];
        }
        for i in 0..n {
            let mut s = 0.0;
            let row = i * n;
            for j in 0..i {
                s += self.lu[row + j] * x[j];
            }
            x[i] -= s;
        }
        for i in (0..n).rev() {
            let mut s = 0.0;
            let row = i * n;
            for j in i + 1..n {
                s += self.lu[row + j] * x[j];
            }
            x[i] = (x[i] - s) * self.u_diag_inv[i];
        }
        x.iter_mut().zip(&self.col_scale).for_each(|(v, c)| *v *= c);
        if x.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite("MNA solution".into()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_with_pivoting() {
        // [0 1; 2 3] x = [1; 8] -> x = [2.5, 1] (needs a row swap).
        let lu = DenseLu::factor(vec![0.0, 1.0, 2.0, 3.0], 2).unwrap();
        assert_eq!(lu.solve(&[1.0, 8.0]).unwrap(), vec![2.5, 1.0]);
        // Factor reuse with a second right-hand side: [1; 2] -> x = [-0.5, 1].
        assert_eq!(lu.solve(&[1.0, 2.0]).unwrap(), vec![-0.5, 1.0]);
    }

    #[test]
    fn scales_are_the_nearest_powers_of_two() {
        for (m, expected) in [
            (1.0, 1.0),
            (1.41, 1.0),
            (1.42, 0.5),
            (2.0, 0.5),
            (0.71, 1.0),
            (0.70, 2.0),
            (3e-9, 268_435_456.0), // log2(3e-9) = −28.31
            (1e9, 2f64.powi(-30)), // log2(1e9) = 29.90
            (1e305, 2f64.powi(-1013)),
            (1e-305, 2f64.powi(1013)),
        ] {
            assert_eq!(inv_pow2(m), expected, "{m}");
        }
    }

    #[test]
    fn badly_scaled_but_regular() {
        // diag(1e-7, 2e9) with a unit coupling: [1e-7 0; 1 -2e9] x = [1e-7; 1 - 2e9]
        // -> x = [1, 1]. A global n·ε·max|a| test (8.9e-7) would reject the 1e-7 pivot.
        let lu = DenseLu::factor(vec![1e-7, 0.0, 1.0, -2e9], 2).unwrap();
        let x = lu.solve(&[1e-7, 1.0 - 2e9]).unwrap();
        assert!(
            (x[0] - 1.0).abs() < 1e-12 && (x[1] - 1.0).abs() < 1e-12,
            "{x:?}"
        );
    }

    #[test]
    fn singular_and_non_finite() {
        assert_eq!(
            DenseLu::factor(vec![1.0, 0.0, 0.0, 0.0], 2).unwrap_err(),
            Error::SingularMatrix
        );
        assert_eq!(
            DenseLu::factor(vec![1.0, 2.0, 2.0, 4.0], 2).unwrap_err(),
            Error::SingularMatrix
        );
        assert!(matches!(
            DenseLu::factor(vec![f64::NAN, 0.0, 0.0, 1.0], 2),
            Err(Error::NonFinite(_))
        ));
    }

    #[test]
    fn dense_lu_refactor_matches_factor_and_reports_errors() {
        let mut a = SparseMatrix::new(3);
        for (r, c, v) in [
            (0, 0, 4.0),
            (0, 1, -1.0),
            (1, 0, -1.0),
            (1, 1, 5.0),
            (1, 2, -2.0),
            (2, 1, -2.0),
            (2, 2, 6.0),
        ] {
            a.set(r, c, v);
        }
        let mut lu = Lu::factor(&mut a).unwrap();
        a.set(0, 0, 9.0);
        a.set(1, 1, 11.0);
        a.set(2, 2, 13.0);
        assert!(lu.refactor(&mut a).unwrap());
        let fresh = Lu::factor(&mut a).unwrap();
        let b = [1.0, -2.0, 3.0];
        let x_got = lu.solve(&b).unwrap();
        let x_ref = fresh.solve(&b).unwrap();
        for (g, e) in x_got.iter().zip(&x_ref) {
            assert!((g - e).abs() < 1e-13, "{g} vs {e}");
        }

        // Singular update returns SingularMatrix.
        a.clear_values();
        a.set(0, 0, 1.0);
        assert_eq!(lu.refactor(&mut a).unwrap_err(), Error::SingularMatrix);
    }
}
