//! Linear network solver based on nodal analysis.
//!
//! A network has `n` nodes plus the implicit reference node (ground, index `None`).
//! Branches are conductances between nodes; sources inject a current into a node.
//!
//! The same solver is used for electrical circuits (G in S, I in A, potential in V) and for
//! thermal networks (G = 1/R_th in W/K, I = power in W, potential = temperature rise in K).
//!
//! [`Network::solve`] assembles `G` as a sparse matrix and factorises it with the LU of the
//! circuit solver (dense below a few nodes, sparse left-looking LU with a fill-reducing
//! ordering above, both equilibrated; see `circuit::lu` and `circuit::sparse`), so large
//! thermal networks cost O(nnz) per solve instead of O(n³). [`solve_dense`] stays as the
//! independent dense reference.

use crate::circuit::lu::Lu;
use crate::circuit::sparse::SparseMatrix;
use crate::{Error, Result};

/// A node index. `None` is the reference node (ground / ambient).
pub type Node = Option<usize>;

/// A linear network for nodal analysis.
#[derive(Debug, Clone, Default)]
pub struct Network {
    nodes: usize,
    conductances: Vec<(Node, Node, f64)>,
    sources: Vec<(Node, f64)>,
}

impl Network {
    /// Creates a network with `nodes` non-reference nodes.
    pub fn new(nodes: usize) -> Self {
        Self {
            nodes,
            ..Default::default()
        }
    }

    /// Number of non-reference nodes.
    pub fn node_count(&self) -> usize {
        self.nodes
    }

    /// Adds a conductance `g` between nodes `a` and `b`.
    pub fn add_conductance(&mut self, a: Node, b: Node, g: f64) -> &mut Self {
        self.conductances.push((a, b, g));
        self
    }

    /// Adds a resistance `r` between nodes `a` and `b`.
    pub fn add_resistance(&mut self, a: Node, b: Node, r: f64) -> &mut Self {
        self.add_conductance(a, b, 1.0 / r)
    }

    /// Injects current (or, in a thermal network, power) `i` into node `n`.
    pub fn add_current_source(&mut self, n: Node, i: f64) -> &mut Self {
        self.sources.push((n, i));
        self
    }

    /// Checks that node `n` is the reference node or an index below [`Network::node_count`].
    fn check_node(&self, n: Node) -> Result<()> {
        match n {
            Some(k) if k >= self.nodes => Err(Error::InvalidParameter(format!(
                "node {k} out of range (network has {} nodes)",
                self.nodes
            ))),
            _ => Ok(()),
        }
    }

    /// Solves `G · v = i` and returns the node potentials.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for a node index ≥ [`Network::node_count`], a non-finite
    /// conductance or a non-finite source; [`Error::SingularMatrix`] for a singular system
    /// (e.g. a floating node) or a non-finite solution. Never NaN, never a panic.
    pub fn solve(&self) -> Result<Vec<f64>> {
        let n = self.nodes;
        for &(a, b, cond) in &self.conductances {
            self.check_node(a)?;
            self.check_node(b)?;
            if !cond.is_finite() {
                return Err(Error::InvalidParameter(format!("conductance {cond}")));
            }
        }
        for &(node, i) in &self.sources {
            self.check_node(node)?;
            if !i.is_finite() {
                return Err(Error::InvalidParameter(format!(
                    "current source {i} must be finite"
                )));
            }
        }
        let mut g = SparseMatrix::new(n);
        let mut rhs = vec![0.0; n];
        for &(a, b, cond) in &self.conductances {
            if let Some(a) = a {
                g.add(a, a, cond);
            }
            if let Some(b) = b {
                g.add(b, b, cond);
            }
            if let (Some(a), Some(b)) = (a, b) {
                g.add(a, b, -cond);
                g.add(b, a, -cond);
            }
        }
        for &(node, i) in &self.sources {
            if let Some(node) = node {
                rhs[node] += i;
            }
        }
        // A non-finite solution means a numerically singular G (documented above).
        Lu::factor(&mut g)
            .and_then(|lu| lu.solve(&rhs))
            .map_err(|e| match e {
                Error::NonFinite(_) => Error::SingularMatrix,
                e => e,
            })
    }
}

/// Solves a dense linear system with Gaussian elimination and partial pivoting.
///
/// [`Network::solve`] no longer uses it (sparse LU); it is kept as a small independent dense
/// solver and as the reference of the property tests.
///
/// `a` must be square with `b.len()` rows and columns, otherwise [`Error::InvalidParameter`].
/// A (numerically) singular matrix or a non-finite solution gives [`Error::SingularMatrix`].
pub fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>> {
    let n = b.len();
    if a.len() != n || a.iter().any(|row| row.len() != n) {
        return Err(Error::InvalidParameter(format!(
            "dense system: matrix is not {n} × {n} for a right-hand side of length {n}"
        )));
    }
    // Singularity test relative to the size of the entries (as in `circuit::lu`): an absolute
    // threshold would call a system of very small conductances singular and miss a singular
    // system of very large ones.
    let scale = a.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
    let tol = scale * f64::EPSILON * n as f64;
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
            .ok_or(Error::SingularMatrix)?;
        let p = a[pivot][col].abs();
        if p.is_nan() || p <= tol {
            return Err(Error::SingularMatrix);
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in col + 1..n {
            let f = a[row][col] / a[col][col];
            if f != 0.0 {
                let (upper, lower) = a.split_at_mut(row);
                for (x, p) in lower[0][col..].iter_mut().zip(&upper[col][col..]) {
                    *x -= f * p;
                }
                b[row] -= f * b[col];
            }
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let s: f64 = (row + 1..n).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - s) / a[row][row];
    }
    if x.iter().all(|v| v.is_finite()) {
        Ok(x)
    } else {
        Err(Error::SingularMatrix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voltage_divider_by_current_source() {
        // 1 A into node 0; 2 Ω from node 0 to node 1; 3 Ω from node 1 to ground.
        let mut net = Network::new(2);
        net.add_resistance(Some(0), Some(1), 2.0)
            .add_resistance(Some(1), None, 3.0)
            .add_current_source(Some(0), 1.0);
        let v = net.solve().unwrap();
        assert!((v[0] - 5.0).abs() < 1e-12);
        assert!((v[1] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn floating_node_is_singular() {
        let mut net = Network::new(2);
        net.add_resistance(Some(0), None, 1.0);
        assert_eq!(net.solve(), Err(Error::SingularMatrix));
    }

    #[test]
    fn invalid_nodes_and_sources_are_errors() {
        let mut net = Network::new(1);
        net.add_resistance(Some(0), None, 1.0)
            .add_resistance(Some(1), None, 1.0);
        assert!(matches!(net.solve(), Err(Error::InvalidParameter(_))));
        let mut net = Network::new(1);
        net.add_resistance(Some(0), None, 1.0)
            .add_current_source(Some(3), 1.0);
        assert!(matches!(net.solve(), Err(Error::InvalidParameter(_))));
        for i in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut net = Network::new(1);
            net.add_resistance(Some(0), None, 1.0)
                .add_current_source(Some(0), i);
            assert!(matches!(net.solve(), Err(Error::InvalidParameter(_))));
        }
        // A current source into the reference node is valid and has no effect.
        let mut net = Network::new(1);
        net.add_resistance(Some(0), None, 2.0)
            .add_current_source(None, f64::MAX)
            .add_current_source(Some(0), 1.0);
        assert_eq!(net.solve(), Ok(vec![2.0]));
    }

    #[test]
    fn small_and_large_conductances_scale_correctly() {
        // Same divider as above with every resistance scaled by k: node voltages scale by k
        // (V = I·R), independent of the size of the matrix entries. k = 1e16 gives
        // conductances of 1e-16 S, which the former absolute pivot threshold 1e-15 called
        // singular.
        for k in [1e-12, 1.0, 1e16] {
            let mut net = Network::new(2);
            net.add_resistance(Some(0), Some(1), 2.0 * k)
                .add_resistance(Some(1), None, 3.0 * k)
                .add_current_source(Some(0), 1.0);
            let v = net.solve().unwrap();
            assert!((v[0] / k - 5.0).abs() < 1e-12, "k = {k}: {v:?}");
            assert!((v[1] / k - 3.0).abs() < 1e-12, "k = {k}: {v:?}");
        }
        // A floating node stays singular at any scale.
        for k in [1e-12, 1e16] {
            let mut net = Network::new(2);
            net.add_resistance(Some(0), None, k);
            assert_eq!(net.solve(), Err(Error::SingularMatrix), "k = {k}");
        }
    }

    #[test]
    fn solve_dense_rejects_mismatched_dimensions() {
        assert!(solve_dense(vec![vec![1.0]], vec![1.0, 2.0]).is_err());
        assert!(solve_dense(vec![vec![1.0, 0.0], vec![0.0]], vec![1.0, 2.0]).is_err());
    }
}
