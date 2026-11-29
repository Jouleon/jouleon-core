//! Dense LU factorisation with partial (row) pivoting.
//!
//! Algorithm: Doolittle elimination with partial pivoting, P·A = L·U (Golub & Van Loan,
//! *Matrix Computations*, 4th ed., Alg. 3.4.1). The factors are kept so that several right-hand
//! sides can be solved with one factorisation (transient steps with unchanged step size and
//! topology).

use crate::{Error, Result};

/// LU factors of a square matrix (dimensionless storage; units are those of the system).
#[derive(Debug, Clone)]
pub(crate) struct Lu {
    n: usize,
    /// Row-major packed L (unit diagonal, below) and U (on and above the diagonal).
    lu: Vec<f64>,
    /// Row permutation: row `k` of P·A is row `perm[k]` of A.
    perm: Vec<usize>,
}

impl Lu {
    /// Factorises the row-major `n × n` matrix `a`.
    ///
    /// Returns [`Error::NonFinite`] for a non-finite entry and [`Error::SingularMatrix`] when a
    /// pivot is below `n · ε · max|a_ij|` (scale-relative test, ε = machine epsilon).
    pub(crate) fn factor(mut a: Vec<f64>, n: usize) -> Result<Self> {
        debug_assert_eq!(a.len(), n * n);
        if a.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite("MNA matrix entry".into()));
        }
        let scale = a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let tol = scale * f64::EPSILON * n as f64;
        let mut perm: Vec<usize> = (0..n).collect();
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
                perm.swap(k, p);
            }
            let pivot = a[k * n + k];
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
        Ok(Self { n, lu: a, perm })
    }

    /// Solves A·x = b with the stored factors. Non-finite results give [`Error::NonFinite`].
    pub(crate) fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let n = self.n;
        let mut x: Vec<f64> = self.perm.iter().map(|&p| b[p]).collect();
        for i in 0..n {
            let s: f64 = (0..i).map(|j| self.lu[i * n + j] * x[j]).sum();
            x[i] -= s;
        }
        for i in (0..n).rev() {
            let s: f64 = (i + 1..n).map(|j| self.lu[i * n + j] * x[j]).sum();
            x[i] = (x[i] - s) / self.lu[i * n + i];
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite("MNA solution".into()));
        }
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_with_pivoting() {
        // [0 1; 2 3] x = [1; 8] -> x = [2.5, 1] (needs a row swap).
        let lu = Lu::factor(vec![0.0, 1.0, 2.0, 3.0], 2).unwrap();
        assert_eq!(lu.solve(&[1.0, 8.0]).unwrap(), vec![2.5, 1.0]);
        // Factor reuse with a second right-hand side: [1; 2] -> x = [-0.5, 1].
        assert_eq!(lu.solve(&[1.0, 2.0]).unwrap(), vec![-0.5, 1.0]);
    }

    #[test]
    fn singular_and_non_finite() {
        assert_eq!(
            Lu::factor(vec![1.0, 2.0, 2.0, 4.0], 2).unwrap_err(),
            Error::SingularMatrix
        );
        assert!(matches!(
            Lu::factor(vec![f64::NAN, 0.0, 0.0, 1.0], 2),
            Err(Error::NonFinite(_))
        ));
    }
}
