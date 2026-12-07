//! Sparse matrix assembly and sparse LU factorisation (MNA systems and nodal networks).
//!
//! Algorithm, as in KLU (Davis & Palamadai Natarajan, "Algorithm 907: KLU, a direct sparse
//! solver for circuit simulation problems", ACM TOMS 37(3), 2010):
//!
//! 1. **Symbolic analysis**, once per sparsity pattern ([`SparseMatrix`] caches it): a
//!    fill-reducing symmetric ordering Q of the pattern of A + Aᵀ by minimum degree (Tinney &
//!    Walker 1967, scheme 2; George & Liu, "The evolution of the minimum degree ordering
//!    algorithm", SIAM Review 31(1), 1989; KLU uses its approximation AMD) and the map from the
//!    stamped entries to compressed-column (CSC) storage.
//! 2. **Numeric factorisation**, for every new set of values: left-looking LU after Gilbert &
//!    Peierls ("Sparse partial pivoting in time proportional to arithmetic operations", SIAM J.
//!    Sci. Stat. Comput. 9(5), 1988), in the formulation of Davis, *Direct Methods for Sparse
//!    Linear Systems*, SIAM 2006, §6.3 (`cs_lu`, `cs_spsolve`, `cs_reach`): column k of
//!    P·A·Q is a sparse triangular solve with the finished columns of L, whose non-zero pattern
//!    is found by a depth-first search in the graph of L. Rows are chosen by threshold partial
//!    pivoting with preference for the diagonal of the symmetric ordering, so the fill stays
//!    close to the one predicted by the ordering; the pivot sequence is recomputed every time,
//!    so a switch going from r_on to r_off cannot spoil the pivots of an earlier factorisation.
//!
//! If the fill-reducing order meets a pivot below the singularity tolerance, the matrix is
//! factorised once more in the natural order with plain partial pivoting, which is the pivot
//! sequence of the dense LU, so that "singular" means the same for both (see
//! [`SparseLu::factor`]).
//!
//! The matrix is equilibrated first, D_r·A·D_c with power-of-two scales exactly as the dense
//! [`super::lu`] (Golub & Van Loan, *Matrix Computations*, 4th ed., §3.5.2), and the
//! singularity test is the same: the largest pivot candidate of a column at or below
//! `n · ε · max|scaled a_ij|` means [`Error::SingularMatrix`].

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::lu::inv_pow2;
use crate::{Error, Result};

/// Threshold of the partial pivoting (1): the diagonal of the ordering is kept as pivot when
/// its magnitude is at least this fraction of the largest candidate in its column. 0.1 is the
/// UMFPACK default (Davis, ACM TOMS 30(2), 2004); it bounds the element growth per step to 10
/// while keeping the predicted fill. KLU uses 0.001.
const PIVOT_TOL: f64 = 0.1;

/// Square sparse matrix assembled by element stamps (units are those of the system).
///
/// Entries are stored per row and sorted by column. Once an entry exists it stays in the
/// pattern (with value 0 after [`SparseMatrix::clear_values`]), so re-stamping the same circuit
/// keeps the pattern and the cached symbolic analysis.
#[derive(Debug, Clone)]
pub(crate) struct SparseMatrix {
    n: usize,
    /// Row i: (column, value), sorted by column.
    rows: Vec<Vec<(usize, f64)>>,
    /// Symbolic analysis of the current pattern; dropped when an entry is added.
    symbolic: Option<Symbolic>,
}

impl SparseMatrix {
    /// Empty `n × n` matrix.
    pub fn new(n: usize) -> Self {
        Self {
            n,
            rows: vec![Vec::new(); n],
            symbolic: None,
        }
    }

    /// Dimension n.
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Number of stored entries (structural non-zeros).
    #[cfg(test)]
    pub fn nnz(&self) -> usize {
        self.rows.iter().map(Vec::len).sum()
    }

    /// Mutable reference to entry (r, c), inserted with value 0 if it is not stored yet.
    fn entry(&mut self, r: usize, c: usize) -> &mut f64 {
        let row = &mut self.rows[r];
        let pos = match row.binary_search_by_key(&c, |&(j, _)| j) {
            Ok(pos) => pos,
            Err(pos) => {
                assert!(c < self.n, "sparse entry column out of range");
                row.insert(pos, (c, 0.0));
                self.symbolic = None;
                pos
            }
        };
        &mut row[pos].1
    }

    /// Adds `v` to entry (r, c).
    pub fn add(&mut self, r: usize, c: usize, v: f64) {
        *self.entry(r, c) += v;
    }

    /// Sets entry (r, c) to `v`.
    pub fn set(&mut self, r: usize, c: usize, v: f64) {
        *self.entry(r, c) = v;
    }

    /// Value of entry (r, c) (0 if not stored).
    #[cfg(test)]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.rows[r]
            .binary_search_by_key(&c, |&(j, _)| j)
            .map_or(0.0, |p| self.rows[r][p].1)
    }

    /// Sets every stored value to 0 and keeps the pattern.
    pub fn clear_values(&mut self) {
        for row in &mut self.rows {
            row.iter_mut().for_each(|e| e.1 = 0.0);
        }
    }

    /// Row-major dense copy (n² values).
    pub fn to_dense(&self) -> Vec<f64> {
        let n = self.n;
        let mut a = vec![0.0; n * n];
        for (i, row) in self.rows.iter().enumerate() {
            for &(j, v) in row {
                a[i * n + j] = v;
            }
        }
        a
    }
}

/// Symbolic analysis of a pattern: fill-reducing ordering and the CSC layout of A.
#[derive(Debug, Clone)]
struct Symbolic {
    /// Column order: pivot step k eliminates column `q[k]`.
    q: Vec<usize>,
    /// CSC column pointers of A (n + 1).
    col_ptr: Vec<usize>,
    /// CSC row indices of A, ascending within a column.
    row_idx: Vec<usize>,
    /// CSC slot of every stored entry, in row-major storage order.
    slot: Vec<usize>,
    /// Entries of L and U in the last factorisation (capacity hints).
    lnz: usize,
    unz: usize,
}

impl Symbolic {
    fn analyze(a: &SparseMatrix) -> Self {
        let n = a.n;
        let mut col_ptr = vec![0; n + 1];
        for row in &a.rows {
            for &(j, _) in row {
                col_ptr[j + 1] += 1;
            }
        }
        for j in 0..n {
            col_ptr[j + 1] += col_ptr[j];
        }
        let nnz = col_ptr[n];
        let mut next = col_ptr[..n].to_vec();
        let mut row_idx = vec![0; nnz];
        let mut slot = Vec::with_capacity(nnz);
        for (i, row) in a.rows.iter().enumerate() {
            for &(j, _) in row {
                row_idx[next[j]] = i;
                slot.push(next[j]);
                next[j] += 1;
            }
        }
        Self {
            q: min_degree_order(a),
            col_ptr,
            row_idx,
            slot,
            lnz: nnz,
            unz: nnz,
        }
    }
}

/// Minimum degree ordering of the graph of A + Aᵀ (diagonal ignored), on the explicit
/// elimination graph: repeatedly eliminate a node of least degree and join its neighbours to a
/// clique (Tinney & Walker 1967, scheme 2; George & Liu 1989, §2). Ties go to the lowest
/// index, so the order is deterministic.
fn min_degree_order(a: &SparseMatrix) -> Vec<usize> {
    let n = a.n;
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, row) in a.rows.iter().enumerate() {
        for &(j, _) in row {
            if i != j {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> =
        (0..n).map(|i| Reverse((adj[i].len(), i))).collect();
    let mut done = vec![false; n];
    let mut order = Vec::with_capacity(n);
    while let Some(Reverse((d, p))) = heap.pop() {
        // Lazy deletion: skip eliminated nodes and outdated degrees.
        if done[p] || d != adj[p].len() {
            continue;
        }
        done[p] = true;
        order.push(p);
        let nbrs = std::mem::take(&mut adj[p]);
        for &u in &nbrs {
            let list = &mut adj[u];
            if let Ok(pos) = list.binary_search(&p) {
                list.remove(pos);
            }
            for &w in &nbrs {
                if w != u {
                    if let Err(pos) = list.binary_search(&w) {
                        list.insert(pos, w);
                    }
                }
            }
            heap.push(Reverse((list.len(), u)));
        }
    }
    order
}

/// Sparse LU factors P·(D_r·A·D_c)·Q = L·U (dimensionless storage).
#[derive(Debug, Clone)]
pub(crate) struct SparseLu {
    n: usize,
    /// Column order of the factorisation (see [`Symbolic::q`]).
    q: Vec<usize>,
    /// Row of A that is pivot row k.
    p: Vec<usize>,
    /// L in CSC, unit diagonal stored first in each column, row indices in pivot order.
    l_ptr: Vec<usize>,
    l_idx: Vec<usize>,
    l_val: Vec<f64>,
    /// U in CSC, diagonal stored last in each column, row indices in pivot order.
    u_ptr: Vec<usize>,
    u_idx: Vec<usize>,
    u_val: Vec<f64>,
    /// Row scales D_r (powers of two).
    row_scale: Vec<f64>,
    /// Column scales D_c (powers of two).
    col_scale: Vec<f64>,
}

/// Equilibration D_r·A·D_c with power-of-two scales, as in the dense LU: returns D_r, D_c,
/// the scaled values in the CSC order of `sym` and the singularity tolerance
/// `n · ε · max|scaled a_ij|`. A zero row or column gives [`Error::SingularMatrix`].
#[allow(clippy::type_complexity)]
fn equilibrate(a: &SparseMatrix, sym: &Symbolic) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, f64)> {
    let n = a.n;
    let mut row_scale = Vec::with_capacity(n);
    for row in &a.rows {
        let m = row.iter().fold(0.0_f64, |m, e| m.max(e.1.abs()));
        if m == 0.0 {
            return Err(Error::SingularMatrix);
        }
        row_scale.push(inv_pow2(m));
    }
    let mut col_max = vec![0.0_f64; n];
    for (row, r) in a.rows.iter().zip(&row_scale) {
        for &(j, v) in row {
            col_max[j] = col_max[j].max((v * r).abs());
        }
    }
    let mut col_scale = Vec::with_capacity(n);
    for &m in &col_max {
        if m == 0.0 {
            return Err(Error::SingularMatrix);
        }
        col_scale.push(inv_pow2(m));
    }
    let mut vals = vec![0.0; sym.row_idx.len()];
    let mut scale = 0.0_f64;
    let mut e = 0;
    for (row, r) in a.rows.iter().zip(&row_scale) {
        for &(j, v) in row {
            let s = v * r * col_scale[j];
            scale = scale.max(s.abs());
            vals[sym.slot[e]] = s;
            e += 1;
        }
    }
    let tol = scale * f64::EPSILON * n as f64;
    Ok((row_scale, col_scale, vals, tol))
}

/// Read-only CSC view of the equilibrated matrix.
#[derive(Clone, Copy)]
struct Csc<'a> {
    col_ptr: &'a [usize],
    row_idx: &'a [usize],
    vals: &'a [f64],
}

/// Left-looking LU of the CSC matrix `a` with column order `q` (Gilbert & Peierls 1988; Davis
/// 2006, `cs_lu`). Pivot rule: the diagonal of the ordering if its magnitude is at least
/// `pivot_tol` times the largest candidate, else the largest candidate (first on ties);
/// [`Error::SingularMatrix`] when the largest candidate is at or below `tol`. `hint` are the
/// expected entries of L and U. The scales of the result are left empty.
fn gilbert_peierls(
    a: Csc<'_>,
    q: &[usize],
    pivot_tol: f64,
    tol: f64,
    hint: (usize, usize),
) -> Result<SparseLu> {
    const NONE: usize = usize::MAX;
    let n = q.len();
    let mut pinv = vec![NONE; n];
    let mut l_ptr = Vec::with_capacity(n + 1);
    let mut l_idx = Vec::with_capacity(hint.0);
    let mut l_val = Vec::with_capacity(hint.0);
    let mut u_ptr = Vec::with_capacity(n + 1);
    let mut u_idx = Vec::with_capacity(hint.1);
    let mut u_val = Vec::with_capacity(hint.1);
    let mut x = vec![0.0; n];
    let mut xi = vec![0; n];
    let mut stack = vec![0; n];
    let mut pstack = vec![0; n];
    let mut mark = vec![NONE; n];
    for (k, &col) in q.iter().enumerate() {
        l_ptr.push(l_idx.len());
        u_ptr.push(u_idx.len());
        let (c0, c1) = (a.col_ptr[col], a.col_ptr[col + 1]);
        let a_rows = &a.row_idx[c0..c1];
        // l_ptr holds the start of columns 0..=k, so every finished column has its end.
        let top = reach(
            a_rows,
            &l_ptr,
            &l_idx,
            &pinv,
            &mut mark,
            k,
            &mut xi,
            &mut stack,
            &mut pstack,
        );
        // x = L \ A(:, col) on the pattern xi[top..n].
        for &i in &xi[top..] {
            x[i] = 0.0;
        }
        for (&i, &v) in a_rows.iter().zip(&a.vals[c0..c1]) {
            x[i] = v;
        }
        for &j in &xi[top..] {
            let jc = pinv[j];
            if jc == NONE {
                continue;
            }
            let xj = x[j];
            if xj != 0.0 {
                for p in l_ptr[jc] + 1..l_ptr[jc + 1] {
                    x[l_idx[p]] -= l_val[p] * xj;
                }
            }
        }
        // Pivot: largest candidate (first one on ties); U gets the pivotal rows.
        let mut ipiv = NONE;
        let mut amax = -1.0;
        for &i in &xi[top..] {
            if pinv[i] == NONE {
                let t = x[i].abs();
                if t > amax {
                    amax = t;
                    ipiv = i;
                }
            } else {
                u_idx.push(pinv[i]);
                u_val.push(x[i]);
            }
        }
        if ipiv == NONE || amax <= tol {
            return Err(Error::SingularMatrix);
        }
        if pinv[col] == NONE && x[col].abs() >= pivot_tol * amax && x[col].abs() > tol {
            ipiv = col;
        }
        let pivot = x[ipiv];
        u_idx.push(k);
        u_val.push(pivot);
        pinv[ipiv] = k;
        l_idx.push(ipiv);
        l_val.push(1.0);
        for &i in &xi[top..] {
            if pinv[i] == NONE {
                l_idx.push(i);
                l_val.push(x[i] / pivot);
            }
            x[i] = 0.0;
        }
    }
    l_ptr.push(l_idx.len());
    u_ptr.push(u_idx.len());
    // L row indices from rows of A to pivot order.
    l_idx.iter_mut().for_each(|i| *i = pinv[*i]);
    let mut p = vec![0; n];
    for (i, &k) in pinv.iter().enumerate() {
        p[k] = i;
    }
    Ok(SparseLu {
        n,
        q: q.to_vec(),
        p,
        l_ptr,
        l_idx,
        l_val,
        u_ptr,
        u_idx,
        u_val,
        row_scale: Vec::new(),
        col_scale: Vec::new(),
    })
}

/// Pattern of x = L \ A(:, col): the rows reachable from the non-zeros of A(:, col) in the
/// graph of the finished columns of L, written to `xi[top..n]` in topological order. Returns
/// `top`. Non-recursive depth-first search (Davis 2006, `cs_reach` and `cs_dfs`).
#[allow(clippy::too_many_arguments)]
fn reach(
    a_rows: &[usize],
    l_ptr: &[usize],
    l_idx: &[usize],
    pinv: &[usize],
    mark: &mut [usize],
    gen: usize,
    xi: &mut [usize],
    stack: &mut [usize],
    pstack: &mut [usize],
) -> usize {
    let n = xi.len();
    let mut top = n;
    for &start in a_rows {
        if mark[start] == gen {
            continue;
        }
        let mut head = 0;
        stack[0] = start;
        loop {
            let j = stack[head];
            let col = pinv[j];
            if mark[j] != gen {
                mark[j] = gen;
                pstack[head] = if col == usize::MAX { 0 } else { l_ptr[col] };
            }
            let end = if col == usize::MAX { 0 } else { l_ptr[col + 1] };
            let mut descended = false;
            let mut p = pstack[head];
            while p < end {
                let i = l_idx[p];
                p += 1;
                if mark[i] != gen {
                    pstack[head] = p;
                    head += 1;
                    stack[head] = i;
                    descended = true;
                    break;
                }
            }
            if !descended {
                top -= 1;
                xi[top] = j;
                if head == 0 {
                    break;
                }
                head -= 1;
            }
        }
    }
    top
}

impl SparseLu {
    /// Factorises `a`, reusing (or computing and caching) its symbolic analysis.
    ///
    /// Errors: [`Error::NonFinite`] for a non-finite entry; [`Error::SingularMatrix`] for a
    /// zero row or column, or when the largest pivot candidate of a column of the equilibrated
    /// matrix is at or below `n · ε · max|scaled a_ij|` both in the fill-reducing order and
    /// in the natural order with plain partial pivoting (the pivot sequence of the dense LU,
    /// tried only when the first order fails).
    pub fn factor(a: &mut SparseMatrix) -> Result<Self> {
        let n = a.n;
        if a.rows.iter().flatten().any(|e| !e.1.is_finite()) {
            return Err(Error::NonFinite("MNA matrix entry".into()));
        }
        if a.symbolic.is_none() {
            a.symbolic = Some(Symbolic::analyze(a));
        }
        let sym = a.symbolic.as_ref().expect("analysed above");

        let (row_scale, col_scale, vals, tol) = equilibrate(a, sym)?;

        let csc = Csc {
            col_ptr: &sym.col_ptr,
            row_idx: &sym.row_idx,
            vals: &vals,
        };
        let hint = (sym.lnz, sym.unz);
        let res = match gilbert_peierls(csc, &sym.q, PIVOT_TOL, tol, hint) {
            Err(Error::SingularMatrix) => {
                // The fill-reducing order met a pivot at or below the tolerance. LU with
                // partial pivoting is not rank revealing (Golub & Van Loan §3.4.5): for a
                // matrix with cond ≈ 1/ε (e.g. a transformer with k → 1 at a tiny step) the
                // test depends on the order. Decide with the order of the dense LU (natural
                // column order, largest pivot), so singularity means the same as before.
                let natural: Vec<usize> = (0..n).collect();
                gilbert_peierls(csc, &natural, 1.0, tol, hint)
            }
            r => r,
        };
        let f = res?;
        if let Some(s) = a.symbolic.as_mut() {
            s.lnz = f.l_idx.len();
            s.unz = f.u_idx.len();
        }
        Ok(Self {
            n,
            row_scale,
            col_scale,
            ..f
        })
    }

    /// Solves A·x = b with the stored factors. Non-finite results give [`Error::NonFinite`].
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let n = self.n;
        // D_r·A·D_c·y = D_r·b, x = D_c·y; P·(D_r·A·D_c)·Q = L·U.
        let mut y: Vec<f64> = self.p.iter().map(|&i| b[i] * self.row_scale[i]).collect();
        for j in 0..n {
            let yj = y[j];
            if yj != 0.0 {
                for p in self.l_ptr[j] + 1..self.l_ptr[j + 1] {
                    y[self.l_idx[p]] -= self.l_val[p] * yj;
                }
            }
        }
        for j in (0..n).rev() {
            let d = self.u_ptr[j + 1] - 1;
            let yj = y[j] / self.u_val[d];
            y[j] = yj;
            if yj != 0.0 {
                for p in self.u_ptr[j]..d {
                    y[self.u_idx[p]] -= self.u_val[p] * yj;
                }
            }
        }
        let mut x = vec![0.0; n];
        for (k, &j) in self.q.iter().enumerate() {
            x[j] = y[k] * self.col_scale[j];
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite("MNA solution".into()));
        }
        Ok(x)
    }

    /// Entries of L and U together (count; unit diagonal of L included).
    pub fn factor_nnz(&self) -> usize {
        self.l_idx.len() + self.u_idx.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::lu::{DenseLu, Lu, DENSE_MAX_DIM};
    use proptest::prelude::*;

    /// MNA of an RC ladder companion system: a 1 V source (branch row n + 1) into node 0, then
    /// `n` sections of series conductance g = 0.1 S and shunt conductance g_c = 2 S.
    fn ladder(n: usize) -> SparseMatrix {
        let mut a = SparseMatrix::new(n + 2);
        let (g, g_c) = (0.1, 2.0);
        for k in 1..=n {
            let (p, q) = (k - 1, k);
            a.add(p, p, g);
            a.add(q, q, g + g_c);
            a.add(p, q, -g);
            a.add(q, p, -g);
        }
        a.add(0, n + 1, 1.0);
        a.add(n + 1, 0, 1.0);
        a
    }

    #[test]
    fn assembly_adds_sets_and_keeps_the_pattern() {
        let mut a = SparseMatrix::new(3);
        a.add(0, 2, 1.5);
        a.add(0, 2, 0.5);
        a.set(1, 1, 4.0);
        a.add(2, 0, -1.0);
        assert_eq!(a.get(0, 2), 2.0);
        assert_eq!(a.get(1, 1), 4.0);
        assert_eq!(a.get(1, 0), 0.0);
        assert_eq!(
            a.to_dense(),
            vec![0.0, 0.0, 2.0, 0.0, 4.0, 0.0, -1.0, 0.0, 0.0]
        );
        // Clearing keeps the entries (and the symbolic analysis), only adding one drops it.
        a.add(2, 2, 1.0);
        SparseLu::factor(&mut a).unwrap();
        assert!(a.symbolic.is_some());
        a.clear_values();
        assert_eq!((a.nnz(), a.get(0, 2)), (4, 0.0));
        a.add(0, 2, 1.0);
        assert!(a.symbolic.is_some());
        a.add(0, 0, 1.0);
        assert!(a.symbolic.is_none());
    }

    #[test]
    fn rc_ladder_matches_closed_form_with_linear_fill() {
        // Node voltages of the ladder from the input conductance recursion (no matrix):
        // G_in(k) = g_c + g·G_in(k+1)/(g + G_in(k+1)) seen at node k, G_in(n) = g + g_c... and
        // v_k = v_(k−1)·g/(g + G_in(k)), v_0 = 1 V.
        let n = 1000;
        let (g, g_c) = (0.1, 2.0);
        let mut g_in = vec![0.0; n + 1];
        g_in[n] = g_c;
        for k in (1..n).rev() {
            g_in[k] = g_c + g * g_in[k + 1] / (g + g_in[k + 1]);
        }
        let mut v = vec![1.0; n + 1];
        for k in 1..=n {
            v[k] = v[k - 1] * g / (g + g_in[k]);
        }
        let mut a = ladder(n);
        let mut b = vec![0.0; n + 2];
        b[n + 1] = 1.0;
        let lu = SparseLu::factor(&mut a).unwrap();
        let x = lu.solve(&b).unwrap();
        for k in 0..=n {
            assert!((x[k] - v[k]).abs() <= 1e-12 * v[k].abs() + 1e-300, "v_{k}");
        }
        // Source current i = −(v_0 − v_1)·g (into the source's + terminal).
        assert!((x[n + 1] + (v[0] - v[1]) * g).abs() < 1e-12);
        // The minimum degree order keeps a tridiagonal ladder free of fill: L + U hold the
        // 3n + 3 stored entries plus the unit diagonal of L (n + 2), no O(n²) growth.
        assert!(lu.factor_nnz() <= a.nnz() + a.dim(), "{}", lu.factor_nnz());
    }

    #[test]
    fn floating_node_is_singular_sparse_and_dense() {
        // Ladder (sparse path) plus two nodes joined by 1 S without a path to ground: G has
        // full structural rank but is singular (the pair can float together).
        let n = 30;
        let mut a = ladder(n);
        let dim = a.dim();
        let mut big = SparseMatrix::new(dim + 2);
        for (i, row) in a.rows.iter().enumerate() {
            for &(j, v) in row {
                big.add(i, j, v);
            }
        }
        let (p, q) = (dim, dim + 1);
        big.add(p, p, 1.0);
        big.add(q, q, 1.0);
        big.add(p, q, -1.0);
        big.add(q, p, -1.0);
        assert!(big.dim() >= DENSE_MAX_DIM);
        assert_eq!(
            SparseLu::factor(&mut big).unwrap_err(),
            Error::SingularMatrix
        );
        assert_eq!(
            DenseLu::factor(big.to_dense(), big.dim()).unwrap_err(),
            Error::SingularMatrix
        );
        // Also at any unit scale of the floating pair (equilibrated test).
        for s in [1e-12, 1e12] {
            let mut m = big.clone();
            m.set(p, p, s);
            m.set(q, q, s);
            m.set(p, q, -s);
            m.set(q, p, -s);
            assert_eq!(SparseLu::factor(&mut m).unwrap_err(), Error::SingularMatrix);
        }
        // A zero row (node with no element at all) and a non-finite entry.
        let mut z = ladder(n);
        z.clear_values();
        z.add(0, 0, 1.0);
        assert_eq!(SparseLu::factor(&mut z).unwrap_err(), Error::SingularMatrix);
        a.add(3, 3, f64::NAN);
        assert!(matches!(SparseLu::factor(&mut a), Err(Error::NonFinite(_))));
    }

    /// Switch chain: 1 V source into node 0; stage k = 1..=n is a switch from node k − 1 to
    /// node k, alternately on (r_on = 1e-9 Ω) and off (r_off = 1e9 Ω), and a shunt resistor
    /// R = 1 Ω from node k to ground. The switch rows are the stamps of
    /// `Element::stamp_switched`: on: v_a − v_b − r_on·i = 0, off: (v_a − v_b)/r_off − i = 0.
    /// The matrix holds entries from 1e-9 to 1e9 and zero diagonals.
    fn switch_chain(n: usize) -> (SparseMatrix, Vec<f64>, Vec<f64>) {
        let (r_on, r_off, r) = (1e-9, 1e9, 1.0);
        let res = |k: usize| if k % 2 == 1 { r_on } else { r_off };
        // Unknowns: v_0..v_n, i_src, i_1..i_n.
        let dim = 2 * n + 2;
        let src = n + 1;
        let br = |k: usize| n + 1 + k;
        let mut a = SparseMatrix::new(dim);
        a.add(0, src, 1.0);
        a.add(src, 0, 1.0);
        for k in 1..=n {
            let (p, q, b) = (k - 1, k, br(k));
            a.add(q, q, 1.0 / r);
            a.add(p, b, 1.0);
            a.add(q, b, -1.0);
            if res(k) == r_on {
                a.add(b, p, 1.0);
                a.add(b, q, -1.0);
                a.add(b, b, -r_on);
            } else {
                a.add(b, p, 1.0 / r_off);
                a.add(b, q, -1.0 / r_off);
                a.add(b, b, -1.0);
            }
        }
        let mut rhs = vec![0.0; dim];
        rhs[src] = 1.0;
        // Closed form: Z(k) seen into node k = R ∥ (r_(k+1) + Z(k+1)), Z(n) = R; then the
        // divider v_k = v_(k−1)·Z(k)/(r_k + Z(k)) and i_k = v_(k−1)/(r_k + Z(k)) (not
        // (v_(k−1) − v_k)/r_k, which cancels for r_k = r_on).
        let mut z = vec![r; n + 1];
        for k in (1..n).rev() {
            let s = res(k + 1) + z[k + 1];
            z[k] = r * s / (r + s);
        }
        let mut x = vec![0.0; dim];
        x[0] = 1.0;
        for k in 1..=n {
            x[br(k)] = x[k - 1] / (res(k) + z[k]);
            x[k] = x[k - 1] * z[k] / (res(k) + z[k]);
        }
        x[src] = -x[br(1)];
        (a, rhs, x)
    }

    #[test]
    fn pivoting_with_entries_from_1e_minus_9_to_1e9() {
        for n in [1, 3, 10, 40] {
            let (mut a, b, expect) = switch_chain(n);
            let lu = Lu::factor(&mut a).unwrap();
            let x = lu.solve(&b).unwrap();
            for (i, (xs, xe)) in x.iter().zip(&expect).enumerate() {
                assert!(
                    (xs - xe).abs() <= 1e-9 * xe.abs() + 1e-15,
                    "n = {n}, unknown {i}: {xs} vs {xe}"
                );
            }
            // The sparse factors agree with the dense LU as well.
            let xs = SparseLu::factor(&mut a).unwrap().solve(&b).unwrap();
            let xd = DenseLu::factor(a.to_dense(), a.dim())
                .unwrap()
                .solve(&b)
                .unwrap();
            for (s, d) in xs.iter().zip(&xd) {
                assert!((s - d).abs() <= 1e-10 * d.abs() + 1e-15, "{s} vs {d}");
            }
        }
    }

    /// Step matrix of the full-bridge reference (tests/full_bridge_reference.rs: transformer
    /// with L_m = 1e5·L_lk at a step of a few fs, off switches with r_off = 1e9 Ω), 21
    /// unknowns. After equilibration cond ≈ 7e15 ≈ 1/ε (σ_min/σ_max from an SVD, numpy). The
    /// dense LU (natural order) accepts it, the minimum degree order meets a pivot below the
    /// tolerance; the sparse LU then decides with the natural order, so it accepts the matrix
    /// as before and stays backward stable.
    #[test]
    fn ill_conditioned_matrix_falls_back_to_the_dense_pivot_order() {
        let entries = [
            (0, 9, 1.0),
            (0, 10, 1.0),
            (0, 12, 1.0),
            (1, 10, -1.0),
            (1, 11, 1.0),
            (1, 14, 1.0),
            (2, 12, -1.0),
            (2, 13, 1.0),
            (2, 14, -1.0),
            (3, 3, 1.0),
            (3, 15, 1.0),
            (3, 16, 1.0),
            (3, 17, -1.0),
            (4, 15, -1.0),
            (4, 18, 1.0),
            (4, 19, -1.0),
            (5, 5, 0.00848826363156775),
            (5, 7, -0.00848826363156775),
            (5, 16, -1.0),
            (5, 18, -1.0),
            (5, 20, 1.0),
            (6, 6, 6994657249154.364),
            (6, 7, -1209526.321674479),
            (6, 8, -6994656039628.043),
            (6, 17, 1.0),
            (6, 19, 1.0),
            (7, 5, -0.00848826363156775),
            (7, 6, -1209526.321674479),
            (7, 7, 1209526.3301627426),
            (8, 6, -6994656039628.043),
            (8, 8, 6994656039628.043),
            (8, 20, -1.0),
            (9, 0, 1.0),
            (10, 0, 1e-09),
            (10, 1, -1e-09),
            (10, 10, -1.0),
            (11, 1, 1.0),
            (11, 11, -0.027000000000000003),
            (12, 0, 1e-09),
            (12, 2, -1e-09),
            (12, 12, -1.0),
            (13, 2, 1.0),
            (13, 13, -0.027000000000000003),
            (14, 1, 1.0),
            (14, 2, -1.0),
            (14, 14, -6714903372391912.0),
            (14, 15, -1678717449510730.2),
            (15, 3, 1.0),
            (15, 4, -1.0),
            (15, 14, -1678717449510730.2),
            (15, 15, -419681460774494.5),
            (16, 3, 1.0),
            (16, 5, -1.0),
            (16, 16, -0.0027),
            (17, 3, -1e-09),
            (17, 6, 1e-09),
            (17, 17, -1.0),
            (18, 4, 1e-09),
            (18, 5, -1e-09),
            (18, 18, -1.0),
            (19, 4, -1.0),
            (19, 6, 1.0),
            (19, 19, -0.0027),
            (20, 5, 1.0),
            (20, 8, -1.0),
            (20, 20, -414906905891.95374),
        ];
        let n = 21;
        let mut a = SparseMatrix::new(n);
        for &(i, j, v) in &entries {
            a.add(i, j, v);
        }
        let b: Vec<f64> = (0..n).map(|i| 1.0 + i as f64).collect();
        assert!(DenseLu::factor(a.to_dense(), n).is_ok());
        let lu = SparseLu::factor(&mut a).unwrap();
        // The fallback is what this test is about: the fill-reducing order alone fails.
        let sym = a.symbolic.clone().unwrap();
        let (_, _, vals, tol) = equilibrate(&a, &sym).unwrap();
        let csc = Csc {
            col_ptr: &sym.col_ptr,
            row_idx: &sym.row_idx,
            vals: &vals,
        };
        assert_eq!(
            gilbert_peierls(csc, &sym.q, PIVOT_TOL, tol, (0, 0)).unwrap_err(),
            Error::SingularMatrix
        );
        assert!(gilbert_peierls(csc, &(0..n).collect::<Vec<_>>(), 1.0, tol, (0, 0)).is_ok());
        let x = lu.solve(&b).unwrap();
        // Backward error row by row: |b − A·x| against Σ_j |a_ij·x_j| + |b_i|.
        for (i, (row, &b_i)) in a.rows.iter().zip(&b).enumerate() {
            let (mut r, mut s) = (b_i, b_i.abs());
            for &(j, v) in row {
                r -= v * x[j];
                s += (v * x[j]).abs();
            }
            // 1e-9: the dense LU leaves the same 2.1e-10 in row 20 (an inductor row whose
            // −4.1e11 Ω companion cancels against its ±1 couplings); the other rows are at ε.
            assert!(r.abs() <= 1e-9 * s, "row {i}: residual {r} of {s}");
        }
    }

    /// Random system A = D_r·P·(D + E)·D_c: D diagonal with |d| in [2, 4], E sparse with
    /// |e| ≤ 0.3 and at most 3 entries per row (so D + E is strictly diagonally dominant,
    /// cond ≤ 4.9/1.1), P a row permutation (zero diagonals, pivoting needed), row scales D_r
    /// from 1e-9 to 1e9 (undone by the row equilibration) and column scales D_c from 0.1 to
    /// 10. Wide column scales are left out on purpose: row-then-column equilibration does not
    /// undo them in general, the scaled matrix becomes ill-conditioned and both LUs are then
    /// only as accurate as its condition allows (different pivot orders, different rounding).
    /// Returns A, b = A·x and x = D_c⁻¹·x_true (|x_true| ≤ 1), and
    /// D_c.
    #[allow(clippy::type_complexity)]
    fn random_system() -> impl Strategy<Value = (SparseMatrix, Vec<f64>, Vec<f64>, Vec<f64>)> {
        (1usize..60).prop_flat_map(|n| {
            (
                prop::collection::vec((2.0f64..4.0, any::<bool>()), n),
                prop::collection::vec(prop::collection::vec((0..n, -0.3f64..0.3), 0..4), n),
                Just((0..n).collect::<Vec<usize>>()).prop_shuffle(),
                prop::collection::vec(-9.0f64..9.0, n),
                prop::collection::vec(-1.0f64..1.0, n),
                prop::collection::vec(-1.0f64..1.0, n),
            )
                .prop_map(move |(d, e, perm, sr, sc, x_true)| {
                    let mut m = vec![0.0; n * n];
                    for i in 0..n {
                        m[i * n + i] = if d[i].1 { d[i].0 } else { -d[i].0 };
                        for &(j, v) in &e[i] {
                            if j != i {
                                m[i * n + j] = v;
                            }
                        }
                    }
                    let mut a = SparseMatrix::new(n);
                    for i in 0..n {
                        let (src, r) = (perm[i], 10f64.powf(sr[i]));
                        for j in 0..n {
                            let v = m[src * n + j];
                            if v != 0.0 {
                                a.add(i, j, r * v * 10f64.powf(sc[j]));
                            }
                        }
                    }
                    // x = D_c⁻¹·x_true, so that b has the magnitude of the rows.
                    let x: Vec<f64> = (0..n).map(|j| x_true[j] / 10f64.powf(sc[j])).collect();
                    let dense = a.to_dense();
                    let b = (0..n)
                        .map(|i| (0..n).map(|j| dense[i * n + j] * x[j]).sum())
                        .collect();
                    let d_c = sc.iter().map(|s| 10f64.powf(*s)).collect();
                    (a, b, x, d_c)
                })
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 256,
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        #[test]
        fn sparse_equals_dense_lu_on_random_matrices((mut a, b, x, d_c) in random_system()) {
            let n = a.dim();
            let xs = SparseLu::factor(&mut a).unwrap().solve(&b).unwrap();
            let xd = DenseLu::factor(a.to_dense(), n).unwrap().solve(&b).unwrap();
            // Compare D_c·x (the well-conditioned unknowns x_true, |x_true| ≤ 1) relative to
            // max|x_true|: rel 1e-10, against the dense LU and against the constructed x.
            let x_max = x.iter().zip(&d_c).fold(0.0_f64, |m, (v, c)| m.max((v * c).abs()));
            for j in 0..n {
                let tol = 1e-10 * x_max;
                prop_assert!(((xs[j] - xd[j]) * d_c[j]).abs() <= tol, "j = {}: {} vs {}", j, xs[j], xd[j]);
                prop_assert!(((xs[j] - x[j]) * d_c[j]).abs() <= tol, "j = {}: {} vs {}", j, xs[j], x[j]);
            }
        }
    }
}
