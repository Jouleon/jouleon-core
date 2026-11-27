//! Linear network solver based on nodal analysis.
//!
//! A network has `n` nodes plus the implicit reference node (ground, index `None`).
//! Branches are conductances between nodes; sources inject a current into a node.
//!
//! The same solver is used for electrical circuits (G in S, I in A, potential in V) and for
//! thermal networks (G = 1/R_th in W/K, I = power in W, potential = temperature rise in K).
//!
//! Phase 0 uses dense Gaussian elimination with partial pivoting, which is enough for small
//! networks. It will be replaced by sparse LU (`faer`) and extended to full MNA with voltage
//! sources and transient integration in phase 4.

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

    /// Solves `G · v = i` and returns the node potentials.
    pub fn solve(&self) -> Result<Vec<f64>> {
        let n = self.nodes;
        let mut g = vec![vec![0.0; n]; n];
        let mut rhs = vec![0.0; n];
        for &(a, b, cond) in &self.conductances {
            if !cond.is_finite() {
                return Err(Error::InvalidParameter(format!("conductance {cond}")));
            }
            if let Some(a) = a {
                g[a][a] += cond;
            }
            if let Some(b) = b {
                g[b][b] += cond;
            }
            if let (Some(a), Some(b)) = (a, b) {
                g[a][b] -= cond;
                g[b][a] -= cond;
            }
        }
        for &(node, i) in &self.sources {
            if let Some(node) = node {
                rhs[node] += i;
            }
        }
        solve_dense(g, rhs)
    }
}

/// Solves a dense linear system with Gaussian elimination and partial pivoting.
pub fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
            .ok_or(Error::SingularMatrix)?;
        if a[pivot][col].abs() < 1e-15 {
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
    Ok(x)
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
}
