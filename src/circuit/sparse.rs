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
//!    Sci. Stat. Comput. 9(5), 1988). Column k of L and U is one sparse lower triangular
//!    solve with the k finished columns of L. Its non-zero pattern comes first, from a
//!    depth-first search (explicit stack, no recursion) in the graph that joins every pivot
//!    row to the rows of its column of L, started at the non-zero rows of the column of A;
//!    the search finishes a row only after all rows it reaches, so its finishing order read
//!    backwards is a topological order. The column is then scattered into a dense work
//!    vector, the finished columns of L are applied in that order on the reached rows only
//!    (each update one fused multiply-add), and the work vector is cleared on the same rows.
//!    A step therefore costs time proportional to its floating-point operations, and the
//!    O(n) work arrays are allocated once per factorisation. L is kept with rows of A as
//!    indices while it grows (the rows below a pivot have no pivot number yet) and
//!    renumbered by pivot step at the end.
//!    Rows are chosen by threshold partial pivoting with preference for the diagonal of the
//!    symmetric ordering, so the fill stays close to the one predicted by the ordering; the
//!    pivot sequence is recomputed every time, so a switch going from r_on to r_off cannot
//!    spoil the pivots of an earlier factorisation.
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

/// Value of the row → pivot step map for a row of A that has not been chosen as a pivot row.
const NOT_PIVOTAL: usize = usize::MAX;

/// One open node of the depth-first search of [`ReachSearch`]: a row of A and the part of its
/// out-edge list that is still to be followed. The out-edges of a row that became pivot row in
/// step s are the positions `l_ptr[s] + 1 .. l_ptr[s + 1]` of the row index array of L (the
/// sub-diagonal entries of column s); a row that is not pivotal yet has an empty range.
struct Frame {
    /// Row of A that is being expanded.
    row: usize,
    /// Next position in the row index array of L to follow.
    next: usize,
    /// One past the last out-edge position of `row`.
    end: usize,
}

/// Non-recursive depth-first search that finds the non-zero pattern of the sparse triangular
/// solve of one column (Gilbert & Peierls 1988).
///
/// The graph: its nodes are the rows of A. A row that was chosen as pivot row in an earlier
/// step s has an edge to every row i with a stored entry L(i, s). Its entry x_r of the solution
/// is final once the columns before it are applied, and applying column s subtracts
/// x_r·L(i, s) from every x_i of that column. So a row can be (structurally) non-zero in x
/// exactly when it is reachable from a non-zero row of the right-hand side. Rows that are not
/// pivotal yet have no out-edges: they only collect updates.
///
/// The graph is acyclic: an edge from the pivot row of step s goes to a row that was not
/// pivotal in step s, i.e. one that is chosen in a later step or not yet at all. In a
/// depth-first search of an acyclic graph a node finishes only after everything reachable from
/// it has finished, so for every edge u → v, v finishes before u: the finishing order read
/// backwards is a topological order, the order in which the solve must use the columns.
///
/// Every row is opened at most once per search and every edge followed at most once, so one
/// search costs O(reached rows + their edges), which the numeric solve of the same column pays
/// anyway. The explicit stack replaces recursion: the search depth can reach n (a chain of
/// elements gives a path through all rows).
struct ReachSearch {
    /// Step in which the row was last reached (`usize::MAX`: never). Comparing with the
    /// current step marks a row as visited without clearing the array between steps.
    stamp: Vec<usize>,
    /// Open nodes, deepest last (at most n frames).
    stack: Vec<Frame>,
    /// Reached rows in the order in which they finished (post-order of the search).
    finished: Vec<usize>,
}

impl ReachSearch {
    /// Work arrays for an n × n matrix (O(n) memory, allocated once per factorisation).
    fn new(n: usize) -> Self {
        Self {
            stamp: vec![usize::MAX; n],
            stack: Vec::with_capacity(n),
            finished: Vec::with_capacity(n),
        }
    }

    /// Fills `finished` with every row reachable from `seeds` in the graph of the finished
    /// columns of L, in post-order, for step `k`.
    ///
    /// `seeds`: rows of A of the non-zeros of the right-hand side. `step_of_row`: pivot step of
    /// each row of A, or [`NOT_PIVOTAL`]. `l_ptr`, `l_idx`: the columns 0..k of L finished so
    /// far, row indices still as rows of A.
    fn run(
        &mut self,
        k: usize,
        seeds: &[usize],
        step_of_row: &[usize],
        l_ptr: &[usize],
        l_idx: &[usize],
    ) {
        self.finished.clear();
        for &seed in seeds {
            if self.stamp[seed] != k {
                self.open(seed, k, step_of_row, l_ptr);
            }
            while let Some(top) = self.stack.last_mut() {
                if top.next == top.end {
                    // All successors are finished: this row finishes now.
                    let row = top.row;
                    self.stack.pop();
                    self.finished.push(row);
                } else {
                    let child = l_idx[top.next];
                    top.next += 1;
                    if self.stamp[child] != k {
                        self.open(child, k, step_of_row, l_ptr);
                    }
                }
            }
        }
    }

    /// Marks `row` as reached in step `k` and pushes it with its out-edge range.
    fn open(&mut self, row: usize, k: usize, step_of_row: &[usize], l_ptr: &[usize]) {
        self.stamp[row] = k;
        let (next, end) = match step_of_row[row] {
            NOT_PIVOTAL => (0, 0),
            s => (l_ptr[s] + 1, l_ptr[s + 1]),
        };
        self.stack.push(Frame { row, next, end });
    }
}

/// Pivot row of one step from the updated column `x` (dense, indexed by row of A) on the
/// reached rows `pattern`.
///
/// Candidates are the reached rows that are not pivotal yet. With `amax` their largest |x_i|:
/// the diagonal row `diag_row` is taken when it is a candidate with |x| ≥ `pivot_tol`·amax and
/// |x| > `tol` (threshold partial pivoting with preference for the diagonal of the column
/// order); otherwise the candidate with |x_i| = amax, the lowest row index on ties.
///
/// Errors: [`Error::NonFinite`] if any reached value is NaN or infinite (overflow of the
/// elimination); [`Error::SingularMatrix`] if there is no candidate or amax ≤ `tol`.
fn choose_pivot(
    pattern: &[usize],
    x: &[f64],
    step_of_row: &[usize],
    diag_row: usize,
    pivot_tol: f64,
    tol: f64,
) -> Result<usize> {
    // (row, |x_row|) of the largest candidate so far.
    let mut largest: Option<(usize, f64)> = None;
    let mut diag_abs: Option<f64> = None;
    for &row in pattern {
        let v = x[row];
        if !v.is_finite() {
            return Err(Error::NonFinite("sparse LU column update".into()));
        }
        if step_of_row[row] != NOT_PIVOTAL {
            continue;
        }
        let m = v.abs();
        if row == diag_row {
            diag_abs = Some(m);
        }
        largest = match largest {
            Some((r, best)) if best > m || (best == m && r < row) => Some((r, best)),
            _ => Some((row, m)),
        };
    }
    let Some((amax_row, amax)) = largest else {
        return Err(Error::SingularMatrix);
    };
    if amax <= tol {
        return Err(Error::SingularMatrix);
    }
    match diag_abs {
        Some(d) if d >= pivot_tol * amax && d > tol => Ok(diag_row),
        _ => Ok(amax_row),
    }
}

/// Numeric LU factorisation P·A·Q = L·U of the square CSC matrix `a`, left-looking with
/// threshold partial pivoting (Gilbert & Peierls, "Sparse partial pivoting in time proportional
/// to arithmetic operations", SIAM J. Sci. Stat. Comput. 9(5), 862–874, 1988).
///
/// Inputs: `a` with finite values (dimensionless, the equilibrated matrix); `q` the column
/// order, a permutation of 0..n (step k eliminates column `q[k]`); `pivot_tol` in (0, 1], the
/// fraction of the largest candidate the diagonal of the order must reach to stay pivot; `tol`
/// ≥ 0, the singularity threshold on the magnitude of the pivot candidates; `hint` the expected
/// numbers of stored entries of L and U (capacity only).
///
/// Step k solves L_k·x = A(:, q[k]) with the k finished columns of L (unit diagonal), only on
/// the rows that [`ReachSearch`] finds, in its topological order: the column is scattered into
/// a dense work vector, then each reached pivot row r of step s subtracts x_r·L(:, s). The
/// reached pivot rows give U(:, k); among the other reached rows [`choose_pivot`] picks the
/// pivot row, which gives U(k, k) = x_pivot and L(i, k) = x_i / x_pivot for the remaining ones.
/// The work vector is cleared on the reached rows only, so the cost of a step is proportional
/// to its floating-point operations plus the number of entries of A(:, q[k]).
///
/// Rounding: the seeds are taken in ascending row order and the edges in storage order, and
/// each update is a plain multiply and subtract, so the summation order, and with it the
/// result bits, is fixed on every platform. Any other topological order gives the same factors
/// in exact arithmetic but different last bits. The adaptive transient does not depend on
/// those bits beyond its tolerances (#359): `circuit::roundoff_tests` perturbs every LU
/// solution by a few ulp and checks the push-pull and CLLC runs that once passed or failed
/// with the summation order.
///
/// Output: factors with `p[k]` the row of A that is pivot row k; L column k stores its unit
/// diagonal first, U column k its diagonal last; all indices are pivot steps. Every entry of
/// the pattern found by the search is stored, also when it is numerically zero. The scales are
/// left empty (the caller fills them).
///
/// Errors: [`Error::SingularMatrix`] when a step has no candidate row or its largest candidate
/// is at or below `tol`; [`Error::NonFinite`] when the elimination overflows.
fn gilbert_peierls(
    a: Csc<'_>,
    q: &[usize],
    pivot_tol: f64,
    tol: f64,
    hint: (usize, usize),
) -> Result<SparseLu> {
    let n = q.len();
    let (l_hint, u_hint) = (hint.0.max(n), hint.1.max(n));

    // L is built with row indices as rows of A (the rows below the pivot are not numbered
    // yet) and renumbered to pivot steps at the end; U refers only to pivot rows of earlier
    // steps, so it is numbered by step from the start.
    let mut l_ptr = Vec::with_capacity(n + 1);
    let mut l_idx = Vec::with_capacity(l_hint);
    let mut l_val: Vec<f64> = Vec::with_capacity(l_hint);
    let mut u_ptr = Vec::with_capacity(n + 1);
    let mut u_idx = Vec::with_capacity(u_hint);
    let mut u_val = Vec::with_capacity(u_hint);
    l_ptr.push(0);
    u_ptr.push(0);

    let mut p = Vec::with_capacity(n);
    let mut step_of_row = vec![NOT_PIVOTAL; n];
    let mut search = ReachSearch::new(n);
    // Dense work vector indexed by row of A; zero outside the rows of the current step.
    let mut x = vec![0.0_f64; n];

    for (k, &col) in q.iter().enumerate() {
        let entries = a.col_ptr[col]..a.col_ptr[col + 1];

        // 1. Pattern of x: rows reachable from the non-zeros of A(:, q[k]).
        search.run(k, &a.row_idx[entries.clone()], &step_of_row, &l_ptr, &l_idx);

        // 2. Values: x = A(:, q[k]), then forward substitution in topological order. When a
        //    pivot row is reached, no column still to be applied can change it, so x_r is
        //    final and becomes U(s, k). Each update is x_i − L(i, s)·x_r with two roundings
        //    (Rust never contracts it to a fused multiply-add, so the bits do not depend on the
        //    platform; `mul_add` would be a library call on baseline x86_64 and wasm32).
        for e in entries {
            x[a.row_idx[e]] = a.vals[e];
        }
        for &row in search.finished.iter().rev() {
            let s = step_of_row[row];
            if s == NOT_PIVOTAL {
                continue;
            }
            let x_r = x[row];
            if x_r == 0.0 {
                continue;
            }
            for e in l_ptr[s] + 1..l_ptr[s + 1] {
                let i = l_idx[e];
                x[i] -= l_val[e] * x_r;
            }
        }

        // 3. Pivot row among the reached rows that are not pivotal yet.
        let pivot_row = choose_pivot(&search.finished, &x, &step_of_row, col, pivot_tol, tol)?;
        let pivot = x[pivot_row];

        // 4. Store column k of L (unit diagonal first) and of U (diagonal last), and clear
        //    the work vector on the reached rows.
        l_idx.push(pivot_row);
        l_val.push(1.0);
        for &row in &search.finished {
            let v = std::mem::replace(&mut x[row], 0.0);
            match step_of_row[row] {
                NOT_PIVOTAL if row == pivot_row => {}
                NOT_PIVOTAL => {
                    l_idx.push(row);
                    l_val.push(v / pivot);
                }
                s => {
                    u_idx.push(s);
                    u_val.push(v);
                }
            }
        }
        u_idx.push(k);
        u_val.push(pivot);
        step_of_row[pivot_row] = k;
        p.push(pivot_row);
        l_ptr.push(l_idx.len());
        u_ptr.push(u_idx.len());
    }

    // Every row has been pivot row of exactly one step now: renumber L by pivot step.
    for r in &mut l_idx {
        *r = step_of_row[*r];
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
    #[cfg(test)]
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let (mut y, mut x) = (Vec::new(), Vec::new());
        self.solve_into(b, &mut y, &mut x)?;
        Ok(x)
    }

    /// Solves A·x = b into `x` with the buffer `y`; both keep their memory between calls. Errors as
    /// [`Self::solve`].
    pub fn solve_into(&self, b: &[f64], y: &mut Vec<f64>, x: &mut Vec<f64>) -> Result<()> {
        let n = self.n;
        // D_r·A·D_c·y = D_r·b, x = D_c·y; P·(D_r·A·D_c)·Q = L·U.
        y.clear();
        y.extend(self.p.iter().map(|&i| b[i] * self.row_scale[i]));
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
        x.resize(n, 0.0);
        for (k, &j) in self.q.iter().enumerate() {
            x[j] = y[k] * self.col_scale[j];
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite("MNA solution".into()));
        }
        Ok(())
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

    /// CSC arrays (column pointers, ascending row indices, values) of an n × n matrix from
    /// distinct (row, column, value) triplets; explicit zeros stay stored entries.
    fn csc_from_triplets(
        n: usize,
        triplets: &[(usize, usize, f64)],
    ) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let mut t = triplets.to_vec();
        t.sort_by_key(|&(i, j, _)| (j, i));
        let mut col_ptr = vec![0; n + 1];
        for &(_, j, _) in &t {
            col_ptr[j + 1] += 1;
        }
        for j in 0..n {
            col_ptr[j + 1] += col_ptr[j];
        }
        (
            col_ptr,
            t.iter().map(|e| e.0).collect(),
            t.iter().map(|e| e.2).collect(),
        )
    }

    /// Factorises the triplet matrix directly (no equilibration, no fallback).
    fn factor_triplets(
        n: usize,
        triplets: &[(usize, usize, f64)],
        q: &[usize],
        pivot_tol: f64,
        tol: f64,
    ) -> Result<SparseLu> {
        let (col_ptr, row_idx, vals) = csc_from_triplets(n, triplets);
        let csc = Csc {
            col_ptr: &col_ptr,
            row_idx: &row_idx,
            vals: &vals,
        };
        gilbert_peierls(csc, q, pivot_tol, tol, (0, 0))
    }

    /// Dense row-major L and U (pivot numbering) of the factors, after checking the storage
    /// layout: p is a permutation, column k of L starts with (k, 1.0) and holds only rows
    /// > k after it, column k of U ends with row k and holds only rows < k before it.
    fn dense_factors(f: &SparseLu) -> (Vec<f64>, Vec<f64>) {
        let n = f.n;
        let mut seen = vec![false; n];
        for &r in &f.p {
            assert!(!seen[r], "p is not a permutation: {:?}", f.p);
            seen[r] = true;
        }
        assert_eq!((f.l_ptr.len(), f.u_ptr.len()), (n + 1, n + 1));
        let (mut l, mut u) = (vec![0.0; n * n], vec![0.0; n * n]);
        for k in 0..n {
            let (l0, l1) = (f.l_ptr[k], f.l_ptr[k + 1]);
            assert!(l1 > l0, "L column {k} is empty");
            assert_eq!((f.l_idx[l0], f.l_val[l0]), (k, 1.0), "L diagonal {k} first");
            for e in l0..l1 {
                assert!(
                    e == l0 || f.l_idx[e] > k,
                    "L({}, {k}) above diagonal",
                    f.l_idx[e]
                );
                l[f.l_idx[e] * n + k] = f.l_val[e];
            }
            let (u0, u1) = (f.u_ptr[k], f.u_ptr[k + 1]);
            assert!(u1 > u0, "U column {k} is empty");
            assert_eq!(f.u_idx[u1 - 1], k, "U diagonal {k} last");
            for e in u0..u1 {
                assert!(
                    e == u1 - 1 || f.u_idx[e] < k,
                    "U({}, {k}) below diagonal",
                    f.u_idx[e]
                );
                u[f.u_idx[e] * n + k] = f.u_val[e];
            }
        }
        (l, u)
    }

    #[test]
    fn factors_of_a_3x3_match_hand_elimination() {
        // A = [[0, 2, 1], [1, 1, 0], [2, 0, 3]] with structural zeros (0,0), (1,2), (2,1).
        // Elimination by hand, natural column order:
        // pivot_tol 0.1: step 0 candidates rows 1 (1), 2 (2), diagonal row 0 not stored →
        //   row 2, L(row 1) = 0.5. Step 1: column (2, 1, ·), no pivot row reached; diagonal
        //   row 1: |1| ≥ 0.1·2 → kept, L(row 0) = 2. Step 2: column (1, ·, 3) reaches row 2
        //   → row 1 → row 0: x_2 = 3, x_1 = 0 − 0.5·3 = −1.5, x_0 = 1 − 2·(−1.5) = 4.
        //   p = [2, 1, 0], L = [[1,0,0],[0.5,1,0],[0,2,1]], U = [[2,0,3],[0,1,−1.5],[0,0,4]].
        // pivot_tol 1.0: step 1 takes row 0 (|2| > |1|), L(row 1) = 0.5. Step 2: x_2 = 3,
        //   x_0 = 1, x_1 = 0 − 0.5·3 − 0.5·1 = −2.
        //   p = [2, 0, 1], L = [[1,0,0],[0,1,0],[0.5,0.5,1]], U = [[2,0,3],[0,2,1],[0,0,−2]].
        let a = [
            (0, 1, 2.0),
            (0, 2, 1.0),
            (1, 0, 1.0),
            (1, 1, 1.0),
            (2, 0, 2.0),
            (2, 2, 3.0),
        ];
        let cases = [
            (
                0.1,
                [2, 1, 0],
                [1.0, 0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 2.0, 1.0],
                [2.0, 0.0, 3.0, 0.0, 1.0, -1.5, 0.0, 0.0, 4.0],
            ),
            (
                1.0,
                [2, 0, 1],
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.5, 1.0],
                [2.0, 0.0, 3.0, 0.0, 2.0, 1.0, 0.0, 0.0, -2.0],
            ),
        ];
        for (pivot_tol, p, l_hand, u_hand) in cases {
            let f = factor_triplets(3, &a, &[0, 1, 2], pivot_tol, 0.0).unwrap();
            assert_eq!(f.p, p, "pivot_tol {pivot_tol}");
            let (l, u) = dense_factors(&f);
            assert_eq!(l, l_hand, "L, pivot_tol {pivot_tol}");
            assert_eq!(u, u_hand, "U, pivot_tol {pivot_tol}");
            assert!(f.row_scale.is_empty() && f.col_scale.is_empty());
        }
    }

    #[test]
    fn factors_rebuild_p_a_q_with_forced_row_exchanges() {
        // A = rows of B shifted by two (A(i, :) = B((i + 2) mod 6, :)), B strictly diagonally
        // dominant (so A is regular), plus an explicit zero at (0, 0) and (4, 4) and a tiny
        // 1e-30 at (2, 2). Most diagonals of A are zero or tiny, so the diagonal preference
        // must give way to row exchanges; in step 0 of both orders below the diagonal
        // candidate is 0 resp. 1e-30, so the exchange is forced there.
        let b_diag = [4.0, -5.0, 3.0, 6.0, -4.0, 5.0];
        let b_off = [
            (0, 3, 1.0),
            (1, 0, -2.0),
            (1, 4, 1.0),
            (2, 5, -1.0),
            (3, 1, 2.0),
            (3, 2, -1.0),
            (4, 0, 1.0),
            (5, 3, 2.0),
            (5, 4, -1.0),
        ];
        let n = 6;
        let mut dense = vec![0.0; n * n];
        for (r, &d) in b_diag.iter().enumerate() {
            dense[((r + n - 2) % n) * n + r] = d;
        }
        for &(r, c, v) in &b_off {
            dense[((r + n - 2) % n) * n + c] = v;
        }
        dense[2 * n + 2] = 1e-30;
        let mut triplets: Vec<(usize, usize, f64)> = (0..n * n)
            .filter(|&e| dense[e] != 0.0)
            .map(|e| (e / n, e % n, dense[e]))
            .collect();
        triplets.push((0, 0, 0.0));
        triplets.push((4, 4, 0.0));
        let a_max = dense.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let tol = n as f64 * f64::EPSILON * a_max;

        for (q, pivot_tol) in [
            (vec![0, 1, 2, 3, 4, 5], 0.1),
            (vec![0, 1, 2, 3, 4, 5], 1.0),
            (vec![2, 5, 0, 3, 1, 4], 0.1),
            (vec![2, 5, 0, 3, 1, 4], 1.0),
        ] {
            let f = factor_triplets(n, &triplets, &q, pivot_tol, tol).unwrap();
            assert_ne!(f.p[0], q[0], "row exchange in step 0, q = {q:?}");
            let (l, u) = dense_factors(&f);
            // Threshold pivoting bounds |L(i, k)| = |x_i|/|x_pivot| by 1/pivot_tol (slack
            // 1e-12 for the rounding of pivot_tol·amax and of the division).
            for &v in &l {
                assert!(v.abs() <= (1.0 + 1e-12) / pivot_tol, "|L| = {v}");
            }
            // L·U against P·A·Q, (P·A·Q)(i, k) = A(p[i], q[k]), relative to max|a_ij|.
            for i in 0..n {
                for k in 0..n {
                    let lu: f64 = (0..n).map(|m| l[i * n + m] * u[m * n + k]).sum();
                    let paq = dense[f.p[i] * n + q[k]];
                    assert!(
                        (lu - paq).abs() <= 1e-14 * a_max,
                        "q = {q:?}, pivot_tol {pivot_tol}, ({i}, {k}): {lu} vs {paq}"
                    );
                }
            }
            // All structural entries are kept: no step drops a stored entry of A.
            assert!(f.factor_nnz() >= triplets.len());
        }
    }

    #[test]
    fn deep_chain_is_searched_without_recursion() {
        // A = I − (sub-diagonal of ones) + e_0·e_(n−1)ᵀ. Natural order: steps 0..n−2 keep the
        // diagonal (|1| against the candidate −1 below it), L(k + 1, k) = −1. The last column
        // (1 in rows 0 and n − 1) reaches row 0 → 1 → … → n − 1, a search of depth n, and
        // forward substitution gives x_k = 1 for k < n − 1 and x_(n−1) = 1 + 1 = 2, so
        // U(:, n − 1) = (1, …, 1, 2). A recursive search would overflow the stack here.
        let n = 200_000;
        let mut triplets = Vec::with_capacity(2 * n);
        for k in 0..n {
            triplets.push((k, k, 1.0));
            if k + 1 < n {
                triplets.push((k + 1, k, -1.0));
            }
        }
        triplets.push((0, n - 1, 1.0));
        let q: Vec<usize> = (0..n).collect();
        let f = factor_triplets(n, &triplets, &q, 0.1, 0.0).unwrap();
        assert_eq!(f.p, q);
        assert_eq!(f.factor_nnz(), 4 * n - 2);
        let last = f.u_ptr[n - 1]..f.u_ptr[n];
        assert_eq!(last.len(), n);
        for e in last {
            let expect = if f.u_idx[e] == n - 1 { 2.0 } else { 1.0 };
            assert_eq!(f.u_val[e], expect, "U({}, n − 1)", f.u_idx[e]);
        }
        assert_eq!(f.u_idx[f.u_ptr[n] - 1], n - 1);
    }

    #[test]
    fn trivial_singular_and_overflowing_inputs() {
        // n = 0: empty factors.
        let f = factor_triplets(0, &[], &[], 0.1, 0.0).unwrap();
        assert_eq!(
            (f.l_ptr.clone(), f.u_ptr.clone(), f.factor_nnz()),
            (vec![0], vec![0], 0)
        );
        // n = 1.
        let f = factor_triplets(1, &[(0, 0, -3.0)], &[0], 0.1, 0.0).unwrap();
        assert_eq!(
            (f.l_val.clone(), f.u_val.clone(), f.p.clone()),
            (vec![1.0], vec![-3.0], vec![0])
        );
        assert_eq!(
            factor_triplets(1, &[(0, 0, 0.0)], &[0], 0.1, 0.0).unwrap_err(),
            Error::SingularMatrix
        );
        // An empty column: no candidate.
        assert_eq!(
            factor_triplets(2, &[(0, 0, 1.0), (1, 0, 1.0)], &[0, 1], 0.1, 0.0).unwrap_err(),
            Error::SingularMatrix
        );
        // Rank one [[1, 2], [2, 4]]: step 1 leaves 2 − 0.5·4 = 0 exactly.
        let rank1 = [(0, 0, 1.0), (0, 1, 2.0), (1, 0, 2.0), (1, 1, 4.0)];
        assert_eq!(
            factor_triplets(2, &rank1, &[0, 1], 0.1, 0.0).unwrap_err(),
            Error::SingularMatrix
        );
        // Candidate at the tolerance (≤ tol is singular): [[1, 0], [0, 1e-12]], tol 1e-12.
        let tiny = [(0, 0, 1.0), (1, 1, 1e-12)];
        assert_eq!(
            factor_triplets(2, &tiny, &[0, 1], 0.1, 1e-12).unwrap_err(),
            Error::SingularMatrix
        );
        assert!(factor_triplets(2, &tiny, &[0, 1], 0.1, 0.9e-12).is_ok());
        // pivot_tol 1e-300 keeps the 1e-300 diagonal, L(1, 0) = 1e300, and step 1 overflows:
        // 1 − 1e300·1e10 = −inf. That is an error, not an infinite factor.
        let blow_up = [(0, 0, 1e-300), (1, 0, 1.0), (0, 1, 1e10), (1, 1, 1.0)];
        assert!(matches!(
            factor_triplets(2, &blow_up, &[0, 1], 1e-300, 0.0),
            Err(Error::NonFinite(_))
        ));
    }
}
